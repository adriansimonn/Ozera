"""
Stored generations (STORAGE_PLAN.md): a generation with visualizations is a run whose result is
its capture, kept as parts (core/runs/codec.py): `core`, and one part per layer of attention.

Writing. The row comes first (store.open_stream, before the GPU, under the ID the generation is
read by), and the capture's parts are written where the capture is made: a GPU worker puts each
to a presigned URL and holds no credentials; with a store that signs nothing (a local folder,
tests) or when a worker's write fails, the parts come back inline and the backend writes them,
within what the generation's charge pays to write. `plan` is what the row holds from the start,
`job` what the worker is passed, `keep` makes sure the parts are in the store once the
generation is back, and store.finalize_generation then turns the row into a stored run. A
capture that couldn't be kept stays in this process's memory for a few hours under the same ID
(services/runs/cache.py), so its views still open: a storage failure never fails a paid run.

Reading. `open` gives a Capture: the read methods the in-memory activation store had, behind
the /activations/{id}/... routes, the figure exports and the assistant. Everything but
attention is in `core`, read once and held in the cache; a layer's attention is read when a
view asks for it. Reading starts no GPU and writes no ledger transaction.
"""

import asyncio
import gzip
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
from sqlalchemy.orm import Session

from core.runs import codec
from core.tensor_codec import is_tensor_entry, slice_last_dim, to_float32, wire_entry
from services.blobstore import BlobNotFound, get_blobstore
from services.credit_service import BACKEND_WRITE_BYTES_PER_USD, calculate_inference_cost
from services.runs import cache, kinds, store

logger = logging.getLogger(__name__)

# What a capture serves by name besides its flow and attention
TENSOR_NAMES = ("top_k_logits", "logit_lens", "logit_attribution")
# Attention URLs signed for a model whose layer count isn't known (an uploaded model whose file couldn't be read)
MAX_SIGNED_LAYERS = 64
# A worker's write URLs outlast a cold start, a queue and the longest generation
PUT_URL_SECONDS = 3600


class TextOnly(store.RunNotFound):
    """The ID is a text-only generation's: it has no capture (its document is read as a run's result)."""


# Writing

@dataclass
class Job:
    """A generation whose capture is to be stored: its row, and what its worker is passed."""

    run_id: str
    user_id: int
    model: str
    plan: dict
    # The worker's `capture` argument (core.runs.capture)
    spec: dict


@dataclass
class Kept:
    """What became of a generation's capture once it was back (see keep)."""

    # What store.finalize_generation takes, when the capture's parts are in the store
    outcome: Optional[dict] = None
    # A capture was made (False: the generation was stopped before generating anything)
    captured: bool = False
    # Why a capture that was made isn't in the store: "error", "too_large"
    reason: Optional[str] = None

    @property
    def held(self) -> bool:
        """The capture isn't in the store but is in this process's memory: readable by its ID for a few hours."""
        return self.captured and self.outcome is None


def plan(model, body: Any) -> dict:
    """
    What a generation's row holds from the start: its request (the prompt in the row when it
    fits; a longer one is read from the capture, which always has it), the model with its
    version, and the start of the prompt for lists.

    Args:
        model: The request's resolved ModelRef
        body: The request (prompt, model and sampling settings; a pydantic model)
    """
    inputs = body.model_dump(mode="json", exclude={"generation_id"})
    if len(store._dump(inputs)) > store.INPUTS_MAX_BYTES:
        inputs["prompt"] = {"$part": codec.CORE}
    return {
        "inputs": inputs,
        "models": [kinds.model_entry("model", model)],
        "summary": kinds.generation_opening(body.prompt),
    }


def _signed_parts(user_id: int, run_id: str, num_layers: Optional[int]) -> Optional[dict]:
    """{part: {"url", "headers"}} for a worker to write a capture's parts to, or None when the store signs nothing."""
    blobstore = get_blobstore()
    presign = getattr(blobstore, "presign_put", None)
    if presign is None or not getattr(blobstore, "presign", True):
        return None
    prefix = store.run_prefix(user_id, run_id)
    names = [codec.CORE] + [codec.attention_part(layer) for layer in range(num_layers or MAX_SIGNED_LAYERS)]
    return {name: presign(prefix + codec.part_file(name), codec.part_type(name), codec.ENCODING, expires=PUT_URL_SECONDS) for name in names}


async def job(user_id: int, run_id: str, model_id: str, plan: dict, num_layers: Optional[int]) -> Job:
    """
    The job for a generation whose pending row was just written: where its worker writes the
    capture. Signing is local (no request to the store); a failure to sign only means the
    parts come back inline.
    """
    spec: dict = {"format": codec.FORMAT, "run": run_id, "sink": "inline"}
    try:
        parts = await asyncio.to_thread(_signed_parts, user_id, run_id, num_layers)
        if parts:
            spec.update(sink="put", parts=parts)
    except Exception:
        logger.exception("Couldn't sign write URLs for run %s; its capture will come back inline", run_id)
    return Job(run_id, user_id, model_id, plan, spec)


def _unkept_info(job: Job, outcome: dict, cost: float) -> dict:
    summary = kinds.generation_summary(job.plan["summary"], outcome["prompt_tokens"], outcome["generated_tokens"], outcome.get("finish_reason"))
    return {
        "id": job.run_id, "kind": "generation", "view": None, "page": kinds.KINDS["generation"].page, "label": kinds.label("generation", None),
        "title": kinds.generation_title(job.model), "model": job.model, "models": job.plan["models"], "summary": summary,
        "status": "unkept", "saved": False, "bytes": 0, "cost": float(cost), "created_at": store._iso(datetime.utcnow()),
        "expires_at": None, "attention": "kept", "attention_expires_at": None, "model_changed": False,
    }


async def keep(job: Job, result: dict) -> Kept:
    """
    Make sure a finished generation's capture is in the store, taking it out of the result.
    A worker that wrote the parts itself has said so; parts that came back inline are written
    here, if they fit what the generation's charge pays to write. A capture that can't be kept
    is held in memory under the run's ID. Never raises: the generation was paid for.
    """
    capture = result.pop("capture", None)
    if not isinstance(capture, dict):
        return Kept()
    try:
        outcome = {
            "prompt_tokens": int(result.get("prompt_tokens") or 0),
            "generated_tokens": int(result.get("generated_tokens") or 0),
            "finish_reason": result.get("finish_reason"),
            "sizes": {name: int(size) for name, size in (capture.get("sizes") or {}).items()},
        }
        if capture.get("stored"):
            return Kept(outcome, captured=True)

        parts: dict[str, bytes] = capture.get("parts") or {}
        cost = calculate_inference_cost(outcome["prompt_tokens"], outcome["generated_tokens"], model_id=job.model)
        total = sum(len(data) for data in parts.values())
        if codec.CORE not in parts:
            raise ValueError("A capture came back without its core")
        if total > cost * BACKEND_WRITE_BYTES_PER_USD:
            logger.info("Not keeping generation %s of user %s: %d bytes is over what $%.4f pays to write", job.run_id, job.user_id, total, cost)
            reason = "too_large"
        else:
            reason = await _write(job, parts)
        if reason is None:
            return Kept(outcome, captured=True)
        held = await asyncio.to_thread(_hold, job, parts, _unkept_info(job, outcome, cost))
        return Kept(captured=held, reason=reason)
    except Exception:
        logger.exception("Couldn't keep the capture of generation %s of user %s", job.run_id, job.user_id)
        return Kept(captured=False, reason="error")


async def _write(job: Job, parts: dict[str, bytes]) -> Optional[str]:
    """Write a capture's parts to the store; "error" when that fails (what was written is removed), else None."""
    blobstore = get_blobstore()
    prefix = store.run_prefix(job.user_id, job.run_id)
    try:
        for name, data in parts.items():
            await blobstore.put(prefix + codec.part_file(name), data, codec.part_type(name), codec.ENCODING)
        return None
    except Exception:
        logger.exception("Couldn't write the capture of generation %s of user %s", job.run_id, job.user_id)
        await store.delete_prefix(job.user_id, job.run_id)
        return "error"


def _hold(job: Job, parts: dict[str, bytes], info: dict) -> bool:
    """Keep a capture that isn't in the store in this process's memory, under its run's ID. False: it didn't fit."""
    doc = {"core": codec.unpack_core(parts[codec.CORE]), "parts": {name: data for name, data in parts.items() if name != codec.CORE}}
    size = 4 * len(parts[codec.CORE]) + sum(len(data) for data in doc["parts"].values())
    return cache.put(cache.Entry(job.user_id, job.run_id, "generation", None, doc, job.plan["inputs"], info, kept=False, size=size))


# Reading

class AttentionDropped(Exception):
    """The capture's attention is no longer kept (its time passed before the rest of the run's)."""


@dataclass
class Capture:
    """A user's stored generation, read (see open)."""

    id: str
    info: dict  # What lists show of it; status "unkept" for one that is only in memory
    core: dict
    inputs: dict
    # Its attention parts in the store by name, {key, bytes}; empty for one held in memory
    parts: dict[str, dict] = field(default_factory=dict)
    store_name: Optional[str] = None
    # A capture held in memory: its attention parts' bytes
    held: Optional[dict[str, bytes]] = None

    @property
    def kept(self) -> bool:
        return self.held is None

    @property
    def attention_state(self) -> Optional[str]:
        """ "kept", "dropped", or None for a capture that never had attention."""
        if self.held is not None:
            return "kept" if self.held else None
        return self.info.get("attention")

    @property
    def tokens(self) -> list[str]:
        return self.core["metadata"].get("decoded_tokens") or []

    def summary(self) -> dict:
        """Its metadata without tensors: what the page builds its views from, and what decides what it fetches."""
        core = self.core
        metadata = dict(core.get("metadata") or {})
        # What was asked for, from the run's request (a probe's ID is only there)
        for key in ("max_tokens", "stop_at_eos", "probe_id"):
            if isinstance(self.inputs, dict) and self.inputs.get(key) is not None:
                metadata.setdefault(key, self.inputs[key])
        return {
            "id": self.id,
            "prompt": core.get("prompt"),
            "model": core.get("model"),
            "timestamp": core.get("timestamp"),
            "tokens": core.get("tokens") or [],
            "num_tokens": len(core.get("tokens") or []),
            "num_layers": core.get("num_layers") or 0,
            "metadata": metadata,
            "layer_info": core.get("layer_info") or [],
            "tensor_info": core.get("tensor_info") or {},
            "probe": core.get("probe"),
        }

    def flow(self, dims: int) -> dict:
        """The first dims hidden dimensions (at most those stored) of each layer's residual stream and of the embeddings."""
        flow = self.core.get("flow") or {}

        def cut(entries: dict) -> dict:
            return {
                name: slice_last_dim(entry, dims) if entry["shape"][-1] > dims else entry
                for name, entry in entries.items() if is_tensor_entry(entry)
            }

        return {"layers": [cut(layer) for layer in flow.get("layers") or []], **cut(flow)}

    def tensor(self, name: str) -> Optional[dict]:
        """The top-k logits or a logit readout as the page reads it, or None when the capture has none."""
        if name not in TENSOR_NAMES or self.core.get(name) is None:
            return None
        return {"tensor_name": name, "data": self.core[name]}

    def readout(self, name: str) -> Optional[dict]:
        """The logit lens or logit attribution with its tensors as float32 arrays (figure export, the assistant)."""
        readout = self.core.get(name) if name in ("logit_lens", "logit_attribution") else None
        if not isinstance(readout, dict):
            return None
        return {key: to_float32(value) if is_tensor_entry(value) else value for key, value in readout.items()}

    def top_k(self, k: int) -> Optional[dict]:
        """The top-k next-token predictions at every position: {"tokens": [[str]], "probabilities": [[float]]}."""
        top = self.core.get("top_k_logits")
        if not isinstance(top, dict) or "decoded_tokens" not in top:
            return None
        return {"tokens": [row[:k] for row in top["decoded_tokens"]], "probabilities": [row[:k] for row in top["probabilities"]]}

    def _attention_info(self, layer: int) -> Optional[dict]:
        layers = self.core.get("layer_info") or []
        if not 0 <= layer < len(layers):
            return None
        return layers[layer].get("attn_weights")

    async def attention(self, layer: int) -> Optional[np.ndarray]:
        """
        A layer's attention weights as a float32 array of their shape, or None when the capture
        has no such layer. Read from the store (one object) when a view asks.

        Raises:
            AttentionDropped: its attention is no longer kept
            RunGone: the part is missing from the store
        """
        info = self._attention_info(layer)
        if info is None:
            return None
        name = codec.attention_part(layer)
        if self.held is not None:
            data = self.held.get(name)
        elif name in self.parts:
            try:
                data = await store._store_named(self.store_name).get(self.parts[name]["key"])
            except BlobNotFound:
                logger.error("Generation %s is stored but its part %s is missing", self.id, name)
                raise store.RunGone("lost", self.info) from None
        elif self.attention_state == "dropped":
            raise AttentionDropped()
        else:
            data = None
        if data is None:
            return None
        weights = await asyncio.to_thread(codec.unpack_attention, data)
        shape = info.get("shape") or []
        return weights.reshape(shape) if int(np.prod(shape or [0])) == weights.size else weights

    async def layer(self, layer: int) -> Optional[dict]:
        """A layer as the page reads it: its attention weights (all of a layer that is stored)."""
        weights = await self.attention(layer)
        if weights is None:
            return None
        return {"layer_idx": layer, "activations": {"attn_weights": wire_entry(weights, self._attention_info(layer))}}

    def attention_parts(self) -> list[dict]:
        """
        Each layer's attention part as the browser reads it: {"layer", "name", "bytes", "url"},
        with a signed URL when the store signs one (the same URL while it is valid, so the
        browser's cache hits). Without a URL the page reads the layer through the backend.
        """
        if self.held is not None or not self.parts:
            return []
        blobstore = get_blobstore()
        out = []
        for name in sorted(self.parts):
            part = self.parts[name]
            url = None
            try:
                url = blobstore.presign_get(part["key"]) if self.store_name == blobstore.name else None
            except Exception:
                logger.exception("Couldn't sign a URL for generation %s's part %s", self.id, name)
            out.append({"layer": codec.attention_layer(name), "name": name, "bytes": int(part.get("bytes") or 0), "url": url})
        return out


def _read_core(data: bytes) -> tuple[dict, int]:
    return codec.unpack_core(data), len(gzip.decompress(data))


async def open(db: Session, user_id: int, activation_id: str) -> Capture:
    """
    A user's stored generation by its ID. Its core comes from memory when it was read lately,
    else from the store (one small object). No GPU, no charge.

    Raises:
        RunNotFound: no such generation of this user
        RunGone: it expired, or its parts are missing
    """
    activation_id = (activation_id or "").strip()
    held = cache.get(user_id, activation_id)
    if held is not None and held.kind == "generation" and held.view == kinds.TEXT:
        raise TextOnly()
    if held is not None and held.kind != "generation":
        raise store.RunNotFound()
    if held is not None and not held.kept:
        return Capture(activation_id, held.info, held.doc["core"], held.inputs or {}, held=held.doc["parts"])

    row = store._check_readable(store._row(db, user_id, activation_id), "generation")
    if row.view == kinds.TEXT:
        raise TextOnly()
    info, inputs, store_name = store.info(row), row.inputs or {}, row.store
    parts = store._part_entries(row.parts)
    store._end_read(db)

    if held is not None:
        core = held.doc["core"]
    else:
        if codec.CORE not in parts:
            raise store.RunGone("lost", info)
        try:
            data = await store._store_named(store_name).get(parts[codec.CORE]["key"])
        except BlobNotFound:
            logger.error("Generation %s of user %s is stored but its core is missing", activation_id, user_id)
            raise store.RunGone("lost", info) from None
        core, size = await asyncio.to_thread(_read_core, data)
        cache.put(cache.Entry(user_id, activation_id, "generation", None, {"core": core}, inputs, info, kept=True, size=size))
    attention = {name: part for name, part in parts.items() if codec.attention_layer(name) is not None}
    return Capture(activation_id, info, core, inputs, parts=attention, store_name=store_name)


def forget(user_id: int, activation_id: str) -> bool:
    """Drop a capture that is only in memory (deleting one that couldn't be kept). True when there was one."""
    held = cache.get(user_id, activation_id)
    if held is None or held.kept or held.kind != "generation":
        return False
    cache.drop(user_id, activation_id)
    return True
