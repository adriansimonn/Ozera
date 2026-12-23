"""
A generation's capture pass packed into its stored parts (core.runs.codec), and the parts handed
to their sink. Runs where the capture is made: on the GPU workers, and in the backend's own
process in local mode.

The backend asks for a stored capture by passing the worker `capture`:

    {"format": 2, "run": "<run ID>", "sink": "inline"}
    {"format": 2, "run": "<run ID>", "sink": "put", "parts": {"core": {"url", "headers"}, "attn-000": {...}, ...}}

With "put" the worker writes each part to its presigned URL, with exactly the headers that were
signed, and holds no credentials. With "inline", or when a write fails, the parts go back in the
result and the backend writes them. Either way the result's "capture" says what happened:

    {"format": 2, "stored": True, "sizes": {name: bytes}}
    {"format": 2, "stored": False, "sizes": {name: bytes}, "parts": {name: bytes}}

A worker that isn't passed `capture` returns the inline payload it always did.
"""

import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

import torch

from core import deadline
from core.runs import codec
from core.tensor_codec import tensor_stats, to_wire_deep, wire_entry

# Leading hidden dimensions the generation flow view reads of the embeddings and of each layer
FLOW_DIMS = 10
# Layers are packed side by side: zlib releases the GIL, and one thread took 5.6 s for the
# largest capture (STORAGE_PLAN.md, Phase 0)
PACK_THREADS = 8
# Parts go up side by side: a write takes about a second whatever its size, so eight at a time
# took 4 to 5 s for a 30-layer model's 31 parts (measured on an L4, 2026-12-16)
UPLOAD_THREADS = 32
UPLOAD_ATTEMPTS = 3
UPLOAD_TIMEOUT_SECONDS = 60

READOUTS = ("logit_lens", "logit_attribution")
# Next-token predictions kept per position
TOP_K = 20


def wanted(capture: Optional[dict]) -> bool:
    """Whether the caller asked for a stored capture, in a format this code writes."""
    if not capture:
        return False
    if capture.get("format") != codec.FORMAT:
        raise ValueError(f"This worker writes captures of format {codec.FORMAT}, not {capture.get('format')}")
    return True


def _attention_values(attn: torch.Tensor) -> tuple:
    """(float16 values, heads, rows, cols, triangle) of a layer's attention, as codec.pack_attention takes them."""
    a = attn.detach()
    while a.dim() > 3:
        a = a[0]
    if a.dim() == 2:
        a = a[None]
    a = a.float()
    heads, rows, cols = a.shape
    # A causal model attends to nothing after a token: stored as the triangle only if that holds
    triangle = rows == cols and not bool(torch.triu(a, diagonal=1).any())
    if triangle:
        i, j = torch.tril_indices(rows, cols, device=a.device)
        a = a[:, i, j]
    return a.to(torch.float16).cpu().numpy(), heads, rows, cols, triangle


def _flow_entry(tensor: torch.Tensor, dims: int) -> dict:
    """The first dims hidden dimensions of a tensor, with the full tensor's statistics (the flow view divides by them)."""
    return wire_entry(tensor.detach()[..., :dims].float().cpu().numpy(), tensor_stats(tensor))


def _pick(source: dict, *names: str) -> tuple[Optional[str], Optional[torch.Tensor]]:
    for name in names:
        if isinstance(source.get(name), torch.Tensor):
            return name, source[name]
    return None, None


@dataclass
class Packed:
    """A capture before its core is sealed: whoever ran the generation may still add what only it knows."""

    core: dict
    attention: dict[str, bytes]  # By part name


def pack(result: dict, activations: dict, *, model_family: str) -> Packed:
    """
    A capture pass packed: its core document, and each layer's attention as its stored part.

    Args:
        result: The generation: "text", "prompt", "prompt_tokens", "generated_tokens",
            "total_tokens", "finish_reason", "tokens", "decoded_tokens", and when known "model",
            "temperature", "top_k", "top_p"
        activations: The capture pass: "layers" (each a dict with "attn_weights" and "post_ff"
            or "post_attn" tensors), "combined_embeddings" or "token_embeddings", "top_k_logits",
            and the logit readouts when they were computed (core.lens)
        model_family: "ozera", or the open-weight model's family
    """
    layers = activations.get("layers") or []
    layer_info, attention, flow_layers = [], {}, []
    for index, layer in enumerate(layers):
        info = {}
        attn = layer.get("attn_weights")
        if isinstance(attn, torch.Tensor):
            info["attn_weights"] = {"shape": list(attn.shape), **tensor_stats(attn)}
            attention[index] = _attention_values(attn)
        layer_info.append(info)
        name, hidden = _pick(layer, "post_ff", "post_attn")
        flow_layers.append({name: _flow_entry(hidden, FLOW_DIMS)} if name else {})

    flow: dict[str, Any] = {"dims": FLOW_DIMS, "layers": flow_layers}
    tensor_info: dict[str, Any] = {}
    name, embeddings = _pick(activations, "combined_embeddings", "token_embeddings")
    if name:
        flow[name] = _flow_entry(embeddings, FLOW_DIMS)
        tensor_info[name] = {"shape": list(embeddings.shape), **tensor_stats(embeddings)}

    core: dict[str, Any] = {
        "format": codec.FORMAT,
        "prompt": result["prompt"],
        "model": result.get("model"),
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "tokens": [int(t) for t in result.get("tokens", [])],
        "num_layers": len(layers),
        "metadata": {
            "temperature": result.get("temperature"),
            "top_k": result.get("top_k"),
            "top_p": result.get("top_p"),
            "prompt_tokens": result.get("prompt_tokens"),
            "generated_tokens": result.get("generated_tokens"),
            "total_tokens": result.get("total_tokens"),
            "generated_text": result.get("text"),
            "decoded_tokens": result.get("decoded_tokens", []),
            "finish_reason": result.get("finish_reason"),
            "model_family": model_family,
        },
        "layer_info": layer_info,
        "flow": flow,
    }

    top_k = activations.get("top_k_logits")
    if isinstance(top_k, dict) and "k" in top_k:
        core["top_k_logits"] = top_k
        tensor_info["top_k_logits"] = {"k": top_k["k"], "seq_len": top_k["seq_len"]}
    for readout in READOUTS:
        value = activations.get(readout)
        if isinstance(value, dict) and "seq_len" in value:
            core[readout] = to_wire_deep(value)
            tensor_info[readout] = {key: value[key] for key in ("seq_len", "rows", "k", "num_layers", "num_heads") if key in value}
    core["tensor_info"] = tensor_info

    parts: dict[str, bytes] = {}
    if attention:
        with ThreadPoolExecutor(max_workers=min(PACK_THREADS, len(attention))) as pool:
            packed = pool.map(lambda values: codec.pack_attention(*values), attention.values())
            for index, data in zip(attention, packed):
                parts[codec.attention_part(index)] = data
    return Packed(core, parts)


def top_k_logits(logits: torch.Tensor, token_text: Callable[[int], str], k: int = TOP_K) -> dict:
    """
    The top-k next-token predictions at every position, in place of the full logits:
    {"indices", "values", "probabilities", "decoded_tokens" (each [seq, k]), "k", "seq_len"}.
    Ties are in token ID order, as the logit lens's rows are.
    """
    from core.lens import top_k_table

    values = logits.detach()
    if values.dim() == 3:
        values = values[0]
    seq_len, vocab_size = values.shape
    k = min(k, vocab_size)
    indices, top_values, probabilities = top_k_table(values, k)
    ids = indices.cpu().tolist()
    texts = {token_id: token_text(token_id) for token_id in {i for row in ids for i in row}}
    return {
        "indices": ids,
        "values": top_values.cpu().tolist(),
        "probabilities": probabilities.cpu().tolist(),
        "decoded_tokens": [[texts[i] for i in row] for row in ids],
        "k": k,
        "seq_len": seq_len,
    }


def pack_ozera(model, tokenizer, activations: dict, token_ids: list[int], result: dict) -> Packed:
    """
    An Ozera model's capture pass packed, with its top-k logits and logit readouts.

    Args:
        model: The TransformerLM
        activations: What its forward(capture_activations=True) returned (its "logits" are
            read here and not stored)
        token_ids: The sequence
        result: As for pack
    """
    from core.lens import ozera_readouts

    activations = dict(activations)
    logits = activations.pop("logits", None)
    if logits is not None:
        activations["top_k_logits"] = top_k_logits(logits, lambda token_id: tokenizer.decode([token_id]))
        activations.update(ozera_readouts(model, tokenizer, activations, logits, token_ids))
    return pack(result, activations, model_family="ozera")


def seal(packed: Packed, *, model: Optional[str] = None, metadata: Optional[dict] = None, probe: Optional[dict] = None) -> dict[str, bytes]:
    """
    A packed capture's parts by name ("core", and "attn-NNN" for each layer with attention),
    after adding what the caller knows of the request.

    Args:
        model: The model's ID, when the capture pass didn't know it
        metadata: Settings to record with the capture ("temperature", "top_k", "top_p",
            "max_tokens", "stop_at_eos")
        probe: A monitoring probe's trace (core.probes.monitor.ProbeMonitor.trace)
    """
    core = packed.core
    if model is not None:
        core["model"] = model
    core["metadata"].update(metadata or {})
    if probe:
        core["probe"] = probe
    return {codec.CORE: codec.pack_core(core), **packed.attention}


def _put(url: str, headers: dict, data: bytes, ends: float) -> None:
    """
    Write one part to its presigned URL, with the headers that were signed; a few attempts, as long
    as the worker's request has time (ends: time.monotonic()).
    """
    for attempt in range(UPLOAD_ATTEMPTS):
        seconds = min(UPLOAD_TIMEOUT_SECONDS, ends - time.monotonic())
        if seconds <= 0:
            raise TimeoutError("the request's time is up")
        try:
            request = urllib.request.Request(url, data=data, method="PUT", headers=dict(headers))
            with urllib.request.urlopen(request, timeout=seconds) as response:
                response.read()
            return
        except urllib.error.HTTPError as e:
            # A refused signature (403) or a bad request won't pass the next time either
            if e.code < 500 and e.code != 429 or attempt == UPLOAD_ATTEMPTS - 1:
                raise
        except Exception:
            if attempt == UPLOAD_ATTEMPTS - 1:
                raise
        time.sleep(0.5 * 3 ** attempt)


def deliver(parts: dict[str, bytes], capture: dict) -> dict:
    """
    Hand a capture's parts to the sink the backend named; returns the result's "capture".

    A failed write never fails the generation, which the user has paid for: the parts then go
    back to the backend inline, as they do when it asked for that.
    """
    sizes = {name: len(data) for name, data in parts.items()}
    targets = capture.get("parts") or {}
    if capture.get("sink") == "put" and all(name in targets for name in parts):
        ends = time.monotonic() + deadline.left()
        pool = ThreadPoolExecutor(max_workers=min(UPLOAD_THREADS, len(parts)))
        try:
            writes = [pool.submit(_put, targets[name]["url"], targets[name]["headers"], data, ends) for name, data in parts.items()]
            for write in writes:
                write.result(timeout=None if ends == float("inf") else max(ends - time.monotonic(), 0))
            return {"format": codec.FORMAT, "stored": True, "sizes": sizes}
        except Exception as e:
            print(f"Couldn't write the capture to its store ({type(e).__name__}: {e}); returning it inline")
        finally:
            # A write that is still under way isn't waited for: its own time limits are for each step of it, not for all
            pool.shutdown(wait=False, cancel_futures=True)
    elif capture.get("sink") == "put":
        print("The capture has parts the backend signed no URL for; returning it inline")
    return {"format": codec.FORMAT, "stored": False, "sizes": sizes, "parts": parts}


def outcome(result: dict, delivered: Optional[dict]) -> dict:
    """
    What a worker records of a finished generation under its run ID, so the backend can settle
    it even if the process that asked for it has died: the token counts it is charged by, why
    it ended, and whether its capture is in the store, with each part's size.
    """
    return {
        "prompt_tokens": int(result.get("prompt_tokens") or 0),
        "generated_tokens": int(result.get("generated_tokens") or 0),
        "total_tokens": int(result.get("total_tokens") or 0),
        "finish_reason": result.get("finish_reason"),
        "stored": bool(delivered and delivered.get("stored")),
        "sizes": dict(delivered["sizes"]) if delivered else {},
        "at": time.time(),
    }
