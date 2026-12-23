"""
Stored generations (core/runs/, services/runs/captures.py, the /activations routes;
STORAGE_PLAN.md's Phase 3): a generation with visualizations is kept as a run whose capture is
written where it is made and read piece by piece. Over the inference worker's own methods on
the CPU, as test_runs.py runs the labs.

What is held here: each endpoint answers from the store what the capture pass computed
(attention within half precision); the lens's last row is still the model's own top-k; the
four exports draw from the store; a capture without readouts round-trips; a stream is settled
to its tokens with its row, once; a stream whose process died is settled from its worker's
outcome or refunded, and never taken while alive; attention expires on its own; a store that
is down never fails or refunds a paid generation; and reading starts no GPU and writes no
transaction. Run from backend/: python -m pytest tests/test_generation_store.py
"""

import asyncio
import copy
import dataclasses
import gzip
import http.server
import json
import os
import sys
import threading
from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.runs import capture as run_capture, codec  # noqa: E402
from core.tensor_codec import to_float32  # noqa: E402
from core.transformer.model_torch import TransformerLM  # noqa: E402
from tests.test_diff import CUSTOM  # noqa: E402
from tests.test_runs import _balance, _row, _transactions, app  # noqa: E402,F401

PROMPT = "The ferry left the harbor a little after six"
PNG = b"\x89PNG"


class _Stops:
    """The workers' stop signals, never set (the real ones are a Modal Dict)."""

    def contains(self, key):
        return False

    def pop(self, key, default=None):
        return default


@pytest.fixture()
def gen(app, monkeypatch):  # noqa: F811
    """
    The app with Generate served by the inference worker's own methods on the CPU, as the
    backend reaches a deployed worker: a random nano, and the first user's custom model. Adds
    to the app's namespace: worker, calls (the worker methods called), main.
    """
    import api.main as main
    import services.inference_router as router_module
    import services.modal_inference as mi
    from services.model_specs import BASE_MODEL_CONFIGS

    worker = object.__new__(mi._InferenceWorker)
    mi._InferenceWorker.__dict__["setup"]._get_raw_f()(worker)
    torch.manual_seed(0)
    config = BASE_MODEL_CONFIGS["nano"]
    base = TransformerLM(config).eval()
    custom = copy.deepcopy(base)
    with torch.no_grad():
        custom.blocks[2].feed_forward.fc2.weight += 0.2 * torch.randn(custom.blocks[2].feed_forward.fc2.weight.shape)
    worker._models[("nano", None, None)] = (base, config)
    worker._models[(CUSTOM, app.users[0], "job-1")] = (custom, dataclasses.replace(config, max_seq_len=64))
    calls: list[str] = []

    class Worker:
        def __getattr__(self, name):
            raw = mi._InferenceWorker.__dict__[name]._get_raw_f()

            async def aio(**kwargs):
                calls.append(name)
                return await asyncio.to_thread(raw, worker, **kwargs)

            async def stream(**kwargs):
                from starlette.concurrency import iterate_in_threadpool

                calls.append(name)
                async for item in iterate_in_threadpool(raw(worker, **kwargs)):
                    yield item

            return SimpleNamespace(remote=SimpleNamespace(aio=aio), remote_gen=SimpleNamespace(aio=stream))

    monkeypatch.setattr(router_module, "INFERENCE_MODE", "modal")
    monkeypatch.setattr(mi, "get_inference_worker", lambda tier="l4": Worker)
    monkeypatch.setattr(mi, "stop_signals", _Stops())
    # The worker's code names its device
    real_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: real_to(self, *("cpu" if x == "cuda" else x for x in a), **k))

    app.worker, app.calls, app.main = worker, calls, main
    return app


def _stream(app, **body) -> list[dict]:
    """A generation with visualizations through its streaming route; the stream's events."""
    request = {"prompt": PROMPT, "model": "nano", "max_tokens": 6, "temperature": 0.0, **body}
    response = app.client.post("/generate/with-activations/stream", json=request)
    assert response.status_code == 200, response.text
    return [json.loads(block[len("data: "):]) for block in response.text.split("\n\n") if block.startswith("data: ")]


def _generate_at_once(app, **body) -> dict:
    """A generation with visualizations without a stream, as the assistant's generate tool runs it: its result."""
    from models.database import User

    request = app.main.GenerateRequest(**{"prompt": PROMPT, "model": "nano", "max_tokens": 6, "temperature": 0.0, **body})
    with app.Session() as db:
        return asyncio.run(app.main.generate_with_activations_for(db, db.get(User, app.users[0]), request))


def _generate(app, **body) -> tuple[str, dict]:
    """(the activation ID, the stream's last event) of a generation that was kept."""
    done = _stream(app, **body)[-1]
    assert done["type"] == "done" and done["stored"]["kept"], done
    return done["activation_id"], done


def _get(app, path: str) -> dict:
    response = app.client.get(path)
    assert response.status_code == 200, response.text
    return response.json()


def _reference(app, tokens: list[int], model=("nano", None, None)):
    """The capture pass again, on the model itself: (logits [seq, vocab], its activations)."""
    with torch.no_grad():
        logits, _, activations = app.worker._models[model][0].forward(torch.tensor([tokens]), return_attention=True, capture_activations=True)
    return logits[0].float(), activations


def _half(values: torch.Tensor) -> np.ndarray:
    """What half precision keeps of float32 values."""
    return values.numpy().astype(np.float16).astype(np.float32)


# Reading: each endpoint from the store

def test_each_endpoint_answers_from_the_store_what_the_capture_computed(gen):
    from core.lens import ozera_readouts, top_tokens

    activation_id, done = _generate(gen)
    assert done["charged"] and done["prompt_tokens"] + done["generated_tokens"] == 6 + done["prompt_tokens"]

    summary = _get(gen, f"/activations/{activation_id}/summary")
    tokens = summary["tokens"]
    logits, reference = _reference(gen, tokens)
    assert summary["id"] == activation_id and summary["prompt"] == PROMPT and summary["model"] == "nano"
    assert summary["num_tokens"] == len(tokens) == done["prompt_tokens"] + 6 and summary["num_layers"] == 6
    metadata = summary["metadata"]
    assert (metadata["prompt_tokens"], metadata["generated_tokens"], metadata["finish_reason"]) == (done["prompt_tokens"], 6, "length")
    assert (metadata["max_tokens"], metadata["stop_at_eos"], metadata["temperature"], metadata["model_family"]) == (6, False, 0.0, "ozera")
    assert len(metadata["decoded_tokens"]) == len(tokens) and "".join(metadata["decoded_tokens"]).startswith(PROMPT)
    assert set(summary["tensor_info"]) == {"combined_embeddings", "top_k_logits", "logit_lens", "logit_attribution"}
    # The page reads the head count from the first layer's attention shape
    assert summary["layer_info"][0]["attn_weights"]["shape"] == [1, 6, len(tokens), len(tokens)]
    assert summary["run"]["id"] == activation_id and summary["run"]["status"] == "stored" and not summary["run"]["saved"]
    assert summary["attention"]["state"] == "kept" and [p["layer"] for p in summary["attention"]["parts"]] == list(range(6))
    assert all(p["url"] is None for p in summary["attention"]["parts"]), "the memory store signs nothing"

    # Attention: every layer, within half precision, nothing above the diagonal
    for layer in range(6):
        served = _get(gen, f"/activations/{activation_id}/layer/{layer}")
        assert list(served["activations"]) == ["attn_weights"], "attention is all that is stored of a layer"
        entry = served["activations"]["attn_weights"]
        weights, exact = to_float32(entry), reference["layers"][layer]["attn_weights"]
        assert weights.shape == tuple(exact.shape)
        assert np.array_equal(weights, _half(exact)) and np.abs(weights - exact.numpy()).max() < 2 ** -12
        assert not np.triu(weights[0], 1).any()
        # Statistics are the full-precision tensor's
        assert entry["mean"] == pytest.approx(float(exact.mean()), abs=1e-6) and entry["max"] == pytest.approx(float(exact.max()), abs=1e-6)
    assert gen.client.get(f"/activations/{activation_id}/layer/6").status_code == 404

    # The flow view's slice: exact, with the full tensors' statistics
    flow = _get(gen, f"/activations/{activation_id}/flow?dims=10")
    for layer in range(6):
        exact = reference["layers"][layer]["post_ff"]
        entry = flow["layers"][layer]["post_ff"]
        assert np.array_equal(to_float32(entry), exact[..., :10].numpy())
        assert entry["std"] == pytest.approx(float(exact.std(correction=0)), rel=1e-5)
    assert np.array_equal(to_float32(flow["combined_embeddings"]), reference["combined_embeddings"][..., :10].numpy())
    assert to_float32(_get(gen, f"/activations/{activation_id}/flow?dims=4")["layers"][0]["post_ff"]).shape[-1] == 4
    assert to_float32(_get(gen, f"/activations/{activation_id}/flow?dims=64")["layers"][0]["post_ff"]).shape[-1] == 10, "ten are stored"

    # The top-k logits and both readouts are what the pass gives
    top = _get(gen, f"/activations/{activation_id}/tensor/top_k_logits")["data"]
    ids = top_tokens(logits, 20)
    assert top["indices"] == ids.tolist() and top["k"] == 20 and top["seq_len"] == len(tokens)
    assert np.allclose(top["probabilities"], torch.softmax(logits, dim=-1).gather(1, ids).numpy(), atol=1e-6)
    model = gen.worker._models[("nano", None, None)][0]
    expected = ozera_readouts(model, gen.worker._tokenizer, reference, reference["logits"], tokens)
    lens = _get(gen, f"/activations/{activation_id}/tensor/logit_lens")["data"]
    k = lens["k"]
    # The lens's last row is the model's own top-k, at every position
    assert to_float32(lens["top_ids"])[-1].astype(int).tolist() == [row[:k] for row in top["indices"]]
    assert np.allclose(to_float32(lens["top_probs"])[-1], np.array(top["probabilities"])[:, :k], atol=1e-6)
    for key in ("top_ids", "top_probs", "target_prob", "target_rank", "final_prob", "final_rank"):
        assert np.array_equal(to_float32(lens[key]), to_float32(expected["logit_lens"][key]))
    assert lens["target_ids"] == expected["logit_lens"]["target_ids"] and lens["tokens"] == expected["logit_lens"]["tokens"]
    attribution = _get(gen, f"/activations/{activation_id}/tensor/logit_attribution")["data"]
    parts = {key: to_float32(attribution[key]) for key in ("embed", "attn", "mlp", "heads", "attn_bias", "bias", "logit")}
    assert np.abs(parts["embed"] + parts["attn"].sum(1) + parts["mlp"].sum(1) + parts["bias"] - parts["logit"]).max() < 1e-4
    assert np.array_equal(parts["heads"], to_float32(expected["logit_attribution"]["heads"]))

    # What isn't stored isn't served
    assert gen.client.get(f"/activations/{activation_id}/tensor/logits").status_code == 400
    assert gen.client.get(f"/activations/{activation_id}").status_code == 404 and gen.client.get("/activations").status_code == 404


def test_the_run_is_the_generation_with_its_request_and_its_parts(gen):
    from models.database import StorageUsage, TransactionType
    from services.credit_service import RECENT_DAYS, calculate_inference_cost
    from services.runs import usage

    activation_id, done = _generate(gen, stop_at_eos=True, top_k=12)
    actual = calculate_inference_cost(done["prompt_tokens"], done["generated_tokens"], model_id="nano")
    assert done["charged_usd"] == pytest.approx(actual, abs=1e-4)
    assert _balance(gen) == Decimal("10") - Decimal(str(round(actual, 4)))
    kinds_charged = [t.transaction_type for t in _transactions(gen)]
    assert kinds_charged[0] == TransactionType.INFERENCE_CHARGE and len(kinds_charged) <= 2, "charged up front, settled once"

    row = _row(gen, activation_id)
    assert (row.id, row.kind, row.status, row.format, row.store) == (activation_id, "generation", "stored", 2, "memory")
    assert row.hold_usd is None and float(row.cost_usd) == pytest.approx(actual, abs=1e-4)
    assert row.inputs == {"prompt": PROMPT, "model": "nano", "max_tokens": 6, "temperature": 0.0, "top_k": 12, "top_p": None,
                          "stop_at_eos": True, "probe_id": None}
    assert row.models == [{"role": "model", "id": "nano", "kind": "ozera", "version": None, "revision": None}]
    assert row.title == "Generation · nano" and row.summary["finish_reason"] == done["finish_reason"]
    assert row.summary["tokens"] == done["prompt_tokens"] + done["generated_tokens"] and PROMPT in row.summary["line"]
    assert row.expires_at - row.finalized_at == timedelta(days=RECENT_DAYS) and row.attention_expires_at is None
    assert done["stored"] == {"kept": True, "run_id": activation_id, "bytes": row.bytes,
                              "expires_at": row.expires_at.isoformat(timespec="seconds") + "Z", "attention_expires_at": None}

    # Its parts are the objects under its prefix, and its bytes theirs
    prefix = f"u/{gen.users[0]}/r/{activation_id}/"
    objects = {key: value for key, value in gen.blobs.objects.items() if key.startswith(prefix)}
    assert sorted(key[len(prefix):] for key in objects) == ["attn/000.bin", "attn/001.bin", "attn/002.bin", "attn/003.bin", "attn/004.bin",
                                                            "attn/005.bin", "core.json.gz"]
    assert row.bytes == sum(len(value[0]) for value in objects.values())
    assert objects[prefix + "core.json.gz"][1:3] == ("application/json", "gzip") and objects[prefix + "attn/000.bin"][1:3] == ("application/octet-stream", "gzip")
    assert {name: part["key"] for name, part in row.parts.items()} == {
        "core": prefix + "core.json.gz", **{f"attn-{i:03d}": f"{prefix}attn/{i:03d}.bin" for i in range(6)},
    }
    gen.db.expire_all()
    assert gen.db.get(StorageUsage, gen.users[0]).recent_bytes == row.bytes and usage.recount(gen.db, gen.users[0]) == {}

    # Listed as a run of the Generate page, and read part by part like any run
    listed = _get(gen, "/runs?page=generate")
    assert listed["total"] == 1 and listed["runs"][0]["id"] == activation_id and listed["runs"][0]["attention"] == "kept"
    run = _get(gen, f"/runs/{activation_id}")
    assert [p["name"] for p in run["parts"]] == ["core"] + [f"attn-{i:03d}" for i in range(6)]
    core = _get(gen, f"/runs/{activation_id}/parts/core")
    assert core["format"] == 2 and core["prompt"] == PROMPT and "top_k_logits" in core and "flow" in core
    part = gen.client.get(f"/runs/{activation_id}/parts/attn-003")
    assert part.status_code == 200 and part.headers["content-type"] == "application/octet-stream" and "immutable" in part.headers["cache-control"]
    # The client inflated it, as a browser does: the bytes its decoder reads
    weights = codec.read_attention(part.content)
    _, reference = _reference(gen, core["tokens"])
    assert np.array_equal(weights, _half(reference["layers"][3]["attn_weights"][0]))

    # One conditional update: a second caller matches nothing
    from services.runs import store

    assert store.finalize_generation(gen.db, activation_id, {"sizes": {"core": 1}}, charged_usd=1.0) is None
    gen.db.rollback()
    assert _balance(gen) == Decimal("10") - Decimal(str(round(actual, 4)))


def test_the_custom_models_version_and_a_probes_trace_are_recorded(gen):
    from models.database import Probe
    from services.runs import captures

    torch.manual_seed(1)
    probe = Probe(user_id=gen.users[0], name="Tense", model_id=CUSTOM, model_version="job-1", layer=2, pooling="last", method="logreg",
                  hidden_dim=192, weights=torch.randn(192).numpy().astype("<f4").tobytes(), bias=0.25)
    gen.db.add(probe)
    gen.db.commit()
    events = _stream(gen, model=CUSTOM, probe_id=probe.id)
    done = events[-1]
    assert done["type"] == "done" and done["stored"]["kept"]
    streamed = [score for event in events if event["type"] == "probe" for score in event["scores"]]
    total = done["prompt_tokens"] + done["generated_tokens"]
    assert len(streamed) == total

    row = _row(gen, done["activation_id"])
    assert row.models == [{"role": "model", "id": CUSTOM, "kind": "custom", "version": "job-1", "revision": None}]
    assert row.inputs["probe_id"] == probe.id and row.model == CUSTOM
    capture = asyncio.run(captures.open(gen.db, gen.users[0], done["activation_id"]))
    trace = capture.core["probe"]
    assert trace["layer"] == 2 and trace["prompt_tokens"] == done["prompt_tokens"] and len(trace["tokens"]) == total
    assert trace["scores"] == pytest.approx(streamed), "every position's score, as it was streamed"
    summary = capture.summary()
    assert summary["probe"] == trace and summary["metadata"]["probe_id"] == probe.id


def test_the_four_exports_draw_from_the_store(gen):
    activation_id, done = _generate(gen)
    config = {"format": "png"}
    for path, body in (
        ("/export/attention-heatmap", {"layer": 1, "head": 2}),
        ("/export/attention-heatmap/multi-head", {"layer": 0}),
        ("/export/logit-lens", {}),
        ("/export/logit-attribution", {"position": done["prompt_tokens"] - 1}),
    ):
        response = gen.client.post(path, json={"activation_id": activation_id, "config": config, **body})
        assert response.status_code == 200, f"{path}: {response.text}"
        assert response.content[:4] == PNG and len(response.content) > 2000
        missing = gen.client.post(path, json={"activation_id": "00000000-0000-0000-0000-000000000000", "config": config, **body})
        assert missing.status_code == 404
    assert gen.client.post("/export/attention-heatmap", json={"activation_id": activation_id, "layer": 9, "head": 0}).status_code == 404


def test_a_capture_without_readouts_round_trips(gen, monkeypatch):
    import core.lens

    monkeypatch.setattr(core.lens, "ozera_readouts", lambda *args, **kwargs: {})
    activation_id, done = _generate(gen)
    summary = _get(gen, f"/activations/{activation_id}/summary")
    assert set(summary["tensor_info"]) == {"combined_embeddings", "top_k_logits"}
    for name in ("logit_lens", "logit_attribution"):
        assert gen.client.get(f"/activations/{activation_id}/tensor/{name}").status_code == 404
    lens = gen.client.post("/export/logit-lens", json={"activation_id": activation_id})
    assert lens.status_code == 404 and "captured without it" in lens.json()["detail"]
    # Everything else is there
    assert _get(gen, f"/activations/{activation_id}/tensor/top_k_logits")["data"]["seq_len"] == summary["num_tokens"]
    assert len(_get(gen, f"/activations/{activation_id}/flow")["layers"]) == 6
    assert to_float32(_get(gen, f"/activations/{activation_id}/layer/5")["activations"]["attn_weights"]).shape[1] == 6
    assert gen.client.post("/export/attention-heatmap", json={"activation_id": activation_id, "layer": 0, "head": 0}).content[:4] == PNG


def test_reading_starts_no_gpu_and_adds_no_transaction(gen):
    from services.runs import cache

    activation_id, done = _generate(gen)
    charged, calls = len(_transactions(gen)), list(gen.calls)
    assert calls == ["generate_with_activations_stream"]
    # A fresh process: nothing in memory, and the workers unreachable
    cache.clear()
    gets = gen.blobs.gets
    for path in ("summary", "flow", "tensor/top_k_logits", "tensor/logit_lens", "tensor/logit_attribution", "layer/0", "summary"):
        _get(gen, f"/activations/{activation_id}/{path}")
    assert gen.client.post("/export/logit-lens", json={"activation_id": activation_id}).status_code == 200
    assert gen.calls == calls and len(_transactions(gen)) == charged
    # The core was read from the store once and held; a layer's attention is read when asked for
    assert gen.blobs.gets == gets + 2

    # Someone else's ID doesn't exist
    gen.current["user"] = gen.users[1]
    for path in ("summary", "flow", "tensor/top_k_logits", "layer/0"):
        assert gen.client.get(f"/activations/{activation_id}/{path}").status_code == 404
    assert gen.client.post("/export/logit-lens", json={"activation_id": activation_id}).status_code == 404
    assert gen.client.delete(f"/runs/{activation_id}").status_code == 404
    gen.current["user"] = gen.users[0]
    assert _get(gen, f"/activations/{activation_id}/summary")["id"] == activation_id


def test_a_generation_charged_after_success_is_stored_and_charged_in_one_step(gen):
    from fastapi import HTTPException

    from models.database import Run, TransactionType
    from services.credit_service import calculate_inference_cost

    result = _generate_at_once(gen, max_tokens=5)
    assert "capture" not in result and "activations" not in result and result["charged"]
    actual = calculate_inference_cost(result["prompt_tokens"], result["generated_tokens"], model_id="nano")
    charges = _transactions(gen)
    assert [t.transaction_type for t in charges] == [TransactionType.INFERENCE_CHARGE] and float(-charges[0].amount_usd) == pytest.approx(actual, abs=1e-4)
    row = _row(gen, result["activation_id"])
    assert row.status == "stored" and row.hold_usd is None and float(row.cost_usd) == pytest.approx(actual, abs=1e-4)
    assert result["stored"]["kept"] and result["stored"]["bytes"] == row.bytes
    assert _get(gen, f"/activations/{result['activation_id']}/summary")["num_tokens"] == result["total_tokens"]

    # A request the model can't visualize leaves nothing behind
    with pytest.raises(HTTPException) as refused:
        _generate_at_once(gen, max_tokens=2000)
    assert refused.value.status_code == 400 and gen.db.query(Run).count() == 1 and len(_transactions(gen)) == 1

    # If the process dies mid-request nothing was charged: the sweeper only removes the row and what the worker wrote
    from services import maintenance
    from services.runs import captures, store
    from services.custom_models import resolve_model

    body = gen.main.GenerateRequest(prompt=PROMPT, model="nano", max_tokens=5, temperature=0.0)
    plan = captures.plan(resolve_model(gen.db, gen.users[0], "nano"), body)
    run_id = store.open_stream(gen.db, gen.users[0], "nano", None, capture=plan)
    gen.db.commit()
    asyncio.run(gen.blobs.put(f"u/{gen.users[0]}/r/{run_id}/core.json.gz", b"half written", "application/json", "gzip"))
    before = _balance(gen)
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=121))) == 1
    assert _row(gen, run_id).status == "failed" and _balance(gen) == before and len(_transactions(gen)) == 1
    assert not [key for key in gen.blobs.objects if run_id in key]


# A store that is down, or too small a charge: the generation is still the user's

def test_a_failing_store_never_fails_or_refunds_a_paid_generation(gen):
    from models.database import Run, TransactionType
    from services.credit_service import calculate_inference_cost

    gen.blobs.fail_puts = True
    done = _stream(gen)[-1]
    assert done["type"] == "done" and done["stored"] == {"kept": False, "reason": "error"}
    actual = calculate_inference_cost(done["prompt_tokens"], done["generated_tokens"], model_id="nano")
    assert done["charged_usd"] == pytest.approx(actual, abs=1e-4) and _balance(gen) == Decimal("10") - Decimal(str(round(actual, 4)))
    assert TransactionType.INFERENCE_CHARGE in [t.transaction_type for t in _transactions(gen)]
    assert gen.db.query(Run).count() == 0 and not gen.blobs.objects, "no row and no object: it is only in memory"

    # Its views open all the same, for as long as this process holds it
    activation_id = done["activation_id"]
    summary = _get(gen, f"/activations/{activation_id}/summary")
    assert summary["run"]["status"] == "unkept" and summary["attention"] == {"state": "kept", "parts": []}
    assert to_float32(_get(gen, f"/activations/{activation_id}/layer/2")["activations"]["attn_weights"]).shape[1] == 6
    assert _get(gen, f"/activations/{activation_id}/tensor/logit_lens")["data"]["seq_len"] == summary["num_tokens"]
    assert gen.client.post("/export/attention-heatmap", json={"activation_id": activation_id, "layer": 0, "head": 0}).content[:4] == PNG
    assert _get(gen, "/runs")["total"] == 0


def test_a_generation_nobody_can_pay_for_is_refused_before_its_prompt_is_tokenized(gen, monkeypatch):
    from fastapi import HTTPException

    from models.database import CreditBalance, Run
    from services import tokenization

    counted = []
    monkeypatch.setattr(tokenization, "ozera_counts", lambda db, texts: counted.append(texts))
    gen.db.query(CreditBalance).update({"balance_usd": 0})
    gen.db.commit()
    with pytest.raises(HTTPException) as refused:
        _generate_at_once(gen, max_tokens=5)
    assert refused.value.status_code == 402 and not counted and gen.db.query(Run).count() == 0


def test_a_capture_over_what_its_charge_pays_to_write_is_not_kept(gen, monkeypatch):
    from services.runs import captures

    monkeypatch.setattr(captures, "BACKEND_WRITE_BYTES_PER_USD", 1000)
    done = _stream(gen)[-1]
    assert done["stored"] == {"kept": False, "reason": "too_large"} and not gen.blobs.objects
    assert _get(gen, f"/activations/{done['activation_id']}/summary")["num_layers"] == 6

    result = _generate_at_once(gen, max_tokens=4)
    assert result["stored"] == {"kept": False, "reason": "too_large"} and result["charged"]
    assert _get(gen, f"/activations/{result['activation_id']}/summary")["num_tokens"] == result["total_tokens"]
    assert len(_transactions(gen)) >= 2 and _get(gen, "/runs")["total"] == 0


def test_a_generation_stopped_before_it_starts_has_nothing_to_keep(gen, monkeypatch):
    from models.database import Run

    class Stopped(_Stops):
        def contains(self, key):
            return True

    import services.modal_inference as mi

    monkeypatch.setattr(mi, "stop_signals", Stopped())
    # (its first look at the signals is over before the first token)
    init = mi._StopWatcher.__init__
    monkeypatch.setattr(mi._StopWatcher, "__init__", lambda self, *args: (init(self, *args), self._stopped.wait(5))[0])
    done = _stream(gen)[-1]
    assert done["type"] == "done" and done["finish_reason"] == "stop" and done["generated_tokens"] == 0
    assert done["activation_id"] is None and "stored" not in done
    assert gen.db.query(Run).count() == 0 and not gen.blobs.objects


# A process that dies mid-stream

class _SigningStore:
    """
    The memory store with write URLs a worker can PUT to: a local server that takes a part
    only with exactly the headers that were signed for it, as the bucket does.
    """

    def __init__(self, store):
        from services.blobstore import CACHE_CONTROL

        self.store, self.signed, outer = store, {}, self
        store.presign = True

        def presign_put(key, content_type, content_encoding=None, expires=900):
            headers = {"Content-Type": content_type, "Cache-Control": CACHE_CONTROL}
            if content_encoding:
                headers["Content-Encoding"] = content_encoding
            outer.signed[key] = headers
            return {"url": f"http://127.0.0.1:{outer.server.server_address[1]}/{key}", "headers": headers}

        store.presign_put = presign_put

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_PUT(self):
                key = self.path.lstrip("/")
                data = self.rfile.read(int(self.headers["Content-Length"]))
                signed = outer.signed.get(key)
                if signed is None or any(self.headers.get(name) != value for name, value in signed.items()):
                    self.send_response(403)
                else:
                    store.objects[key] = (data, signed["Content-Type"], signed.get("Content-Encoding"), datetime.utcnow())
                    self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def signing(gen):
    signer = _SigningStore(gen.blobs)
    yield signer
    signer.close()


def _abandoned_stream(gen, **request) -> tuple[str, float]:
    """
    A stream whose backend process died once its worker was running: charged, its row written
    and its worker run to its end (a Modal call does, whoever is listening), with nobody
    there for the result. Returns (the run's ID, what was charged up front).
    """
    from api.streaming import charge_up_front
    from services.custom_models import resolve_model
    from services.runs import captures

    body = gen.main.GenerateRequest(**{"prompt": PROMPT, "model": "nano", "max_tokens": 6, "temperature": 0.0, **request})
    model = resolve_model(gen.db, gen.users[0], body.model)
    plan = captures.plan(model, body)
    # Charged for more tokens than it will use, so that settling it gives some back
    charged, run_id = charge_up_front(gen.db, gen.users[0], body.model, body.prompt, 2000, capture=plan)

    async def run():
        job = await captures.job(gen.users[0], run_id, body.model, plan, 6)
        async for _ in gen.main.inference_router.generate_with_activations_stream(
            model=model, prompt=body.prompt, max_tokens=body.max_tokens, temperature=body.temperature, top_k=body.top_k, top_p=None,
            capture=job.spec,
        ):
            pass
        return job

    job = asyncio.run(run())
    return run_id, charged, job


def test_a_stream_whose_process_died_after_its_worker_finished_is_charged_for_its_tokens_and_kept(gen, signing):
    from models.database import StorageUsage, TransactionType
    from services import maintenance
    from services.credit_service import calculate_inference_cost
    from services.runs import outcomes, store, usage

    run_id, charged, job = _abandoned_stream(gen)
    assert job.spec["sink"] == "put" and set(job.spec["parts"]) == {"core"} | {f"attn-{i:03d}" for i in range(6)}
    # The worker wrote every part itself, with the signed headers, and recorded what happened
    prefix = f"u/{gen.users[0]}/r/{run_id}/"
    assert len([key for key in gen.blobs.objects if key.startswith(prefix)]) == 7 and gen.blobs.puts == 0, "the backend wrote nothing"
    outcome = asyncio.run(outcomes.read(run_id))
    assert outcome["stored"] and outcome["generated_tokens"] == 6 and outcome["finish_reason"] == "length"
    assert outcome["sizes"] == {key[len(prefix):].replace("core.json.gz", "core").replace("attn/", "attn-").replace(".bin", ""): len(value[0])
                                for key, value in gen.blobs.objects.items()}
    assert _row(gen, run_id).status == "pending" and _balance(gen) == Decimal("10") - Decimal(str(charged))

    # While its stream is alive (its row's time is pushed forward) it is never taken
    now = datetime.utcnow()
    assert asyncio.run(maintenance.recover_streams(now + timedelta(seconds=60))) == 0
    store.beat_stream(gen.db, run_id)
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=100))) == 0 and _row(gen, run_id).status == "pending"

    # Dead: settled to its tokens and kept (decision 11), once
    late = datetime.utcnow() + timedelta(seconds=121)
    assert asyncio.run(maintenance.recover_streams(late)) == 1
    actual = calculate_inference_cost(outcome["prompt_tokens"], 6, model_id="nano")
    assert _balance(gen) == Decimal("10") - Decimal(str(round(actual, 4)))
    settlement = _transactions(gen)[-1]
    assert settlement.transaction_type == TransactionType.INFERENCE_REFUND and "after an interruption" in settlement.description
    row = _row(gen, run_id)
    assert (row.status, row.store, row.bytes) == ("stored", "memory", sum(outcome["sizes"].values()))
    assert float(row.cost_usd) == pytest.approx(actual, abs=1e-4) and row.hold_usd is None and row.summary["tokens"] == outcome["prompt_tokens"] + 6
    assert asyncio.run(maintenance.recover_streams(late + timedelta(days=1))) == 0 and len(_transactions(gen)) == 2
    assert asyncio.run(outcomes.read(run_id)) is None, "the outcome has done its work"
    gen.db.expire_all()
    assert gen.db.get(StorageUsage, gen.users[0]).recent_bytes == row.bytes and usage.recount(gen.db, gen.users[0]) == {}

    # It is in the account: listed, and every view reads
    assert _get(gen, "/runs?page=generate")["runs"][0]["id"] == run_id
    summary = _get(gen, f"/activations/{run_id}/summary")
    assert summary["prompt"] == PROMPT and summary["num_tokens"] == outcome["prompt_tokens"] + 6
    _, reference = _reference(gen, summary["tokens"])
    served = to_float32(_get(gen, f"/activations/{run_id}/layer/4")["activations"]["attn_weights"])
    assert np.array_equal(served, _half(reference["layers"][4]["attn_weights"]))


def test_a_stream_whose_process_died_without_an_outcome_is_refunded(gen, signing):
    from api.streaming import charge_up_front
    from models.database import TransactionType
    from services import maintenance
    from services.custom_models import resolve_model
    from services.runs import captures, outcomes

    # The worker never finished: a row, a charge, and half of its parts
    body = gen.main.GenerateRequest(prompt=PROMPT, model="nano", max_tokens=6)
    plan = captures.plan(resolve_model(gen.db, gen.users[0], "nano"), body)
    charged, run_id = charge_up_front(gen.db, gen.users[0], "nano", PROMPT, 6, capture=plan)
    gen.blobs.objects[f"u/{gen.users[0]}/r/{run_id}/attn/000.bin"] = (b"x", "application/octet-stream", "gzip", datetime.utcnow())
    late = datetime.utcnow() + timedelta(seconds=121)
    assert asyncio.run(maintenance.recover_streams(late)) == 1
    assert _balance(gen) == Decimal("10") and _row(gen, run_id).status == "failed" and not gen.blobs.objects
    refund = _transactions(gen)[-1]
    assert refund.transaction_type == TransactionType.INFERENCE_REFUND and "interrupted" in refund.description

    # An outcome that names a part the store doesn't have is not trusted
    run_id, charged, _ = _abandoned_stream(gen)
    del gen.blobs.objects[f"u/{gen.users[0]}/r/{run_id}/attn/002.bin"]
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=121))) == 1
    assert _balance(gen) == Decimal("10") and _row(gen, run_id).status == "failed" and not gen.blobs.objects

    # The record can't be reached: left for the next pass, then refunded like one that left none
    run_id, charged, _ = _abandoned_stream(gen)

    async def unreachable(_):
        raise ConnectionError("Modal is unreachable")

    gen.monkeypatch.setattr(outcomes, "read", unreachable)
    soon = datetime.utcnow() + timedelta(seconds=121)
    assert asyncio.run(maintenance.recover_streams(soon)) == 0 and _row(gen, run_id).status == "pending"
    assert asyncio.run(maintenance.recover_streams(soon + maintenance.OUTCOME_RETRY)) == 1
    assert _balance(gen) == Decimal("10") and _row(gen, run_id).status == "failed"


def test_a_worker_whose_write_fails_returns_the_capture_and_the_backend_keeps_it(gen, signing):
    # The URLs the worker is given are refused (signed for other headers): its parts come back inline
    for headers in signing.signed.values():
        headers.clear()
    real = gen.blobs.presign_put
    gen.blobs.presign_put = lambda *args, **kwargs: {**real(*args, **kwargs), "headers": {"Content-Type": "text/plain"}}
    activation_id, done = _generate(gen)
    assert gen.blobs.puts == 7, "written by the backend instead"
    assert _row(gen, activation_id).status == "stored" and _get(gen, f"/activations/{activation_id}/summary")["num_layers"] == 6


def test_a_stream_the_sweeper_took_for_dead_is_not_settled_again(gen):
    import api.streaming as streaming
    import services.modal_inference as mi
    from services import maintenance
    from services.custom_models import resolve_model
    from services.runs import captures, store

    body = gen.main.GenerateRequest(prompt=PROMPT, model="nano", max_tokens=5, temperature=0.0)
    plan = captures.plan(resolve_model(gen.db, gen.users[0], "nano"), body)
    charged, run_id = streaming.charge_up_front(gen.db, gen.users[0], "nano", PROMPT, 2000, capture=plan)
    job = asyncio.run(captures.job(gen.users[0], run_id, "nano", plan, 6))
    # Its heartbeat stalls, and the sweeper refunds it (the worker has recorded nothing yet)
    gen.monkeypatch.setattr(store, "STREAM_HEARTBEAT_SECONDS", 3600)
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=121))) == 1 and _balance(gen) == Decimal("10")

    raw = mi._InferenceWorker.__dict__["generate_with_activations"]._get_raw_f()

    async def chunks():
        yield "text"
        yield raw(gen.worker, model_id="nano", prompt=PROMPT, max_tokens=5, temperature=0.0, capture=job.spec)

    async def stream() -> list[dict]:
        events = []
        async for event in streaming.billed_generation_stream(chunks(), PROMPT, gen.users[0], "nano", charged, "gen-1", hold_id=run_id, capture=job):
            events.append(json.loads(event.decode()[len("data: "):]))
        # The cleanup it leaves running
        await asyncio.gather(*streaming._background_tasks, return_exceptions=True)
        return events

    done = asyncio.run(stream())[-1]
    # Then it ends after all: nothing more is charged, and it names no generation, since none can be read
    assert done["type"] == "done" and done["charged_usd"] == 0 and done["activation_id"] is None and done["stored"] == {"kept": False, "reason": "error"}
    assert _balance(gen) == Decimal("10") and _row(gen, run_id).status == "failed" and not gen.blobs.objects


def test_a_stream_that_fails_is_refunded_and_leaves_nothing(gen, monkeypatch):
    from models.database import Run

    def broken(*args, **kwargs):
        raise RuntimeError("the capture pass failed")

    monkeypatch.setattr(run_capture, "pack_ozera", broken)
    done = _stream(gen)[-1]
    assert done["type"] == "error" and done["refunded_usd"] > 0
    assert _balance(gen) == Decimal("10") and gen.db.query(Run).count() == 0 and not gen.blobs.objects


# Expiry: attention on its own, then the run

def test_attention_expires_on_its_own_and_the_rest_stays(gen):
    from models.database import Run, StorageUsage
    from services import maintenance
    from services.runs import cache, store, usage

    # What a charge pays to keep: a capture over it keeps its attention for the days that are left
    assert store.attention_days(0.12, 300_000, 3_300_000) is None, "fits: everything goes together"
    assert store.attention_days(0.12, 1_000_000, 124_500_000) == pytest.approx(22.9, abs=0.05), "the longest SmolLM2-135M capture"
    assert store.attention_days(0.43, 1_000_000, 73_700_000) is None and store.attention_days(0.0001, 10, 10_000_000) == store.ATTENTION_MIN_DAYS

    activation_id, done = _generate(gen)
    row = _row(gen, activation_id)
    whole, attention = row.bytes, sum(part["bytes"] for name, part in row.parts.items() if name.startswith("attn-"))
    gen.db.query(Run).filter(Run.id == activation_id).update({"attention_expires_at": datetime.utcnow() + timedelta(days=3)})
    gen.db.commit()
    assert asyncio.run(maintenance.expire_runs()) == (0, 0) and _row(gen, activation_id).bytes == whole, "not yet"

    # Saving keeps it; unsaving gives it its own time back
    assert gen.client.patch(f"/runs/{activation_id}", json={"saved": True}).json()["attention_expires_at"] is None
    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=40))) == (0, 0)
    assert _row(gen, activation_id).parts.keys() >= {"attn-000"}
    gen.client.patch(f"/runs/{activation_id}", json={"saved": False})

    gen.db.query(Run).filter(Run.id == activation_id).update({"attention_expires_at": datetime.utcnow() - timedelta(minutes=1)})
    gen.db.commit()
    cache.clear()
    assert asyncio.run(maintenance.expire_runs()) == (0, 0), "the run itself has not expired"
    row = _row(gen, activation_id)
    assert row.status == "stored" and row.parts == {"core": row.parts["core"], "attention": "dropped"} and row.attention_expires_at is None
    assert row.bytes == whole - attention == row.parts["core"]["bytes"]
    assert [key.rsplit("/", 1)[-1] for key in gen.blobs.objects] == ["core.json.gz"]
    gen.db.expire_all()
    assert gen.db.get(StorageUsage, gen.users[0]).recent_bytes == row.bytes and usage.recount(gen.db, gen.users[0]) == {}

    # The page is told, and everything but attention still reads
    summary = _get(gen, f"/activations/{activation_id}/summary")
    assert summary["attention"] == {"state": "dropped", "parts": []} and summary["run"]["attention"] == "dropped"
    gone = gen.client.get(f"/activations/{activation_id}/layer/0")
    assert gone.status_code == 410 and gone.json()["code"] == "part_dropped" and gone.json()["detail"] == "Attention not kept"
    assert gen.client.get(f"/runs/{activation_id}/parts/attn-000").json()["code"] == "part_dropped"
    assert gen.client.post("/export/attention-heatmap", json={"activation_id": activation_id, "layer": 0, "head": 0}).status_code == 410
    assert _get(gen, f"/activations/{activation_id}/tensor/logit_lens")["data"]["seq_len"] == summary["num_tokens"]
    assert gen.client.post("/export/logit-lens", json={"activation_id": activation_id}).content[:4] == PNG
    assert [p["name"] for p in _get(gen, f"/runs/{activation_id}")["parts"]] == ["core"]

    # A drop cut short after its mark is finished the next time
    other, _ = _generate(gen)
    gen.db.query(Run).filter(Run.id == other).update({"attention_expires_at": datetime.utcnow() - timedelta(minutes=1)})
    gen.db.commit()
    gen.blobs.delete, real_delete = None, gen.blobs.delete
    asyncio.run(maintenance.expire_runs())
    assert _row(gen, other).parts["attention"] == "dropping" and len([key for key in gen.blobs.objects if other in key]) == 7
    gen.blobs.delete = real_delete
    asyncio.run(maintenance.expire_runs())
    assert _row(gen, other).parts["attention"] == "dropped" and len([key for key in gen.blobs.objects if other in key]) == 1


def test_an_expired_generation_is_gone_with_its_record(gen):
    from models.database import Run
    from services import maintenance
    from services.runs import cache

    activation_id, done = _generate(gen)
    gen.db.query(Run).filter(Run.id == activation_id).update({"expires_at": datetime.utcnow() - timedelta(minutes=1)})
    gen.db.commit()
    assert asyncio.run(maintenance.expire_runs())[0] == 1 and not gen.blobs.objects
    cache.clear()
    for path in ("summary", "flow", "tensor/top_k_logits", "layer/0"):
        gone = gen.client.get(f"/activations/{activation_id}/{path}")
        assert gone.status_code == 410 and gone.json()["code"] == "expired" and gone.json()["detail"].startswith("Expired ")
    record = gen.client.get(f"/activations/{activation_id}/summary").json()["run"]
    # What a record keeps: settings and counts, none of the user's text
    assert record["status"] == "expired" and record["title"] == "Generation · nano" and record["bytes"] == 0
    assert record["summary"]["line"] == f"{done['prompt_tokens'] + 6} tokens" and "prompt" not in record["summary"]
    row = _row(gen, activation_id)
    assert row.inputs["prompt"] is None and row.inputs["max_tokens"] == 6 and PROMPT not in json.dumps(row.summary)
    assert gen.client.post("/export/logit-lens", json={"activation_id": activation_id}).status_code == 410


def test_a_long_prompt_is_read_from_the_capture_not_the_row(gen):
    from services.custom_models import resolve_model
    from services.runs import captures, store

    body = gen.main.GenerateRequest(prompt="word " * 1200, model="nano", max_tokens=4)
    plan = captures.plan(resolve_model(gen.db, gen.users[0], "nano"), body)
    assert plan["inputs"]["prompt"] == {"$part": "core"} and len(store._dump(plan["inputs"])) < store.INPUTS_MAX_BYTES
    assert plan["summary"]["prompt"].endswith("…") and len(plan["summary"]["prompt"]) == 81


# The worker's two sides

def test_a_worker_that_is_not_passed_capture_returns_the_inline_payload_it_always_did(gen):
    import services.modal_inference as mi

    raw = mi._InferenceWorker.__dict__["generate_with_activations"]._get_raw_f()
    result = raw(gen.worker, model_id="nano", prompt=PROMPT, max_tokens=4, temperature=0.0)
    assert "capture" not in result
    activations = result["activations"]
    assert set(activations["layers"][0]) == {"attn_input", "attn_output", "attn_weights", "post_attn", "ff_input", "ff_output", "post_ff"}
    assert activations["layers"][0]["post_ff"]["encoding"] == "raw" and {"top_k_logits", "logit_lens", "logit_attribution", "final_layer_norm"} <= set(activations)

    # With it: the capture, without the hidden states, and nothing else changes
    packed = raw(gen.worker, model_id="nano", prompt=PROMPT, max_tokens=4, temperature=0.0, capture={"format": 2, "run": "r-1", "sink": "inline"})
    assert "activations" not in packed and packed["text"] == result["text"] and packed["tokens"] == result["tokens"]
    capture = packed["capture"]
    assert capture["format"] == 2 and not capture["stored"] and set(capture["parts"]) == {"core"} | {f"attn-{i:03d}" for i in range(6)}
    assert capture["sizes"] == {name: len(data) for name, data in capture["parts"].items()}
    inline = sum(len(t["data"]) for layer in activations["layers"] for t in layer.values())
    assert sum(capture["sizes"].values()) < inline / 5
    with pytest.raises(ValueError, match="format 2"):
        raw(gen.worker, model_id="nano", prompt=PROMPT, max_tokens=4, capture={"format": 3, "sink": "inline"})


def test_attention_parts_round_trip_exactly():
    rng = np.random.default_rng(0)
    heads, n = 3, 17
    causal = np.tril(rng.random((heads, n, n), dtype=np.float32))
    causal /= causal.sum(-1, keepdims=True)
    half = causal.astype(np.float16)
    i, j = np.tril_indices(n)
    packed = codec.pack_attention(half[:, i, j], heads, n, n, triangle=True)
    assert np.array_equal(codec.unpack_attention(packed), half.astype(np.float32))
    body = gzip.decompress(packed)
    assert body[:4] == b"OZAT" and len(body) == codec.HEADER_BYTES + 2 * heads * n * (n + 1) // 2
    # A model that attends ahead is stored whole, under the other layout
    full = rng.random((heads, n, n), dtype=np.float32).astype(np.float16)
    whole = codec.pack_attention(full, heads, n, n, triangle=False)
    assert np.array_equal(codec.unpack_attention(whole), full.astype(np.float32)) and gzip.decompress(whole)[5] == codec.LAYOUT_FULL
    values, h, rows, cols, triangle = run_capture._attention_values(torch.from_numpy(full.astype(np.float32))[None])
    assert not triangle and (h, rows, cols) == (heads, n, n)
    values, h, rows, cols, triangle = run_capture._attention_values(torch.from_numpy(causal)[None].to(torch.bfloat16))
    assert triangle and values.dtype == np.float16 and values.shape == (heads, n * (n + 1) // 2)
    with pytest.raises(ValueError):
        codec.pack_attention(half, heads, n, n, triangle=True)
    with pytest.raises(ValueError):
        codec.read_attention(b"OZAT" + body[4:-1])
    assert (codec.part_file("core"), codec.part_file("attn-012"), codec.attention_layer("attn-012"), codec.attention_layer("core")) == (
        "core.json.gz", "attn/012.bin", 12, None)


# A part as format 2 stores it, written out: this must keep reading whatever the code becomes
FORMAT_2_ATTENTION = (
    "4f5a4154" "01" "00" "01" "00" "02000000" "02000000" "02000000"  # OZAT, version 1, triangle, float16, 2 heads, 2 by 2
    "00" "00" "00" "00" "00" "00"  # low bytes: 1.0, 0.5, 0.5 | 1.0, 0.25, 0.75
    "3c" "38" "38" "3c" "34" "3a"  # high bytes
)
FORMAT_2_CORE = {
    "format": 2, "prompt": "Hi", "model": "nano", "timestamp": "2026-12-16T00:00:00Z", "tokens": [1, 2], "num_layers": 1,
    "metadata": {"prompt_tokens": 1, "generated_tokens": 1, "total_tokens": 2, "generated_text": "Hi there", "decoded_tokens": ["Hi", " there"],
                 "finish_reason": "length", "model_family": "ozera", "temperature": 0.8, "top_k": 40, "top_p": None, "max_tokens": 1, "stop_at_eos": False},
    "layer_info": [{"attn_weights": {"shape": [1, 2, 2, 2], "mean": 0.5, "std": 0.4, "min": 0.0, "max": 1.0}}],
    "flow": {"dims": 10, "layers": [{}]},
    "top_k_logits": {"indices": [[2], [1]], "values": [[1.0], [2.0]], "probabilities": [[0.9], [0.8]], "decoded_tokens": [[" there"], ["Hi"]], "k": 1, "seq_len": 2},
    "tensor_info": {"top_k_logits": {"k": 1, "seq_len": 2}},
}


def test_a_format_2_capture_still_loads():
    from services.runs.captures import Capture

    weights = codec.read_attention(bytes.fromhex(FORMAT_2_ATTENTION))
    assert weights.tolist() == [[[1.0, 0.0], [0.5, 0.5]], [[1.0, 0.0], [0.25, 0.75]]]
    core = codec.unpack_core(codec.pack_core(FORMAT_2_CORE))
    assert core == FORMAT_2_CORE
    stored = Capture("fixture", {"id": "fixture"}, core, {}, held={"attn-000": gzip.compress(bytes.fromhex(FORMAT_2_ATTENTION))})
    assert stored.summary()["num_tokens"] == 2 and stored.top_k(5) == {"tokens": [[" there"], ["Hi"]], "probabilities": [[0.9], [0.8]]}
    assert asyncio.run(stored.attention(0)).shape == (1, 2, 2, 2) and stored.flow(10) == {"layers": [{}]} and stored.readout("logit_lens") is None
    with pytest.raises(ValueError):
        codec.unpack_core(gzip.compress(json.dumps({**FORMAT_2_CORE, "format": 1}).encode()))
    # A model that produced NaNs is still stored
    assert codec.unpack_core(codec.pack_core({"format": 2, "probe": {"scores": [0.5, float("nan")]}}))["probe"]["scores"] == [0.5, None]


def test_a_worker_delivers_to_the_urls_it_is_given_or_inline(gen, signing):
    parts = {"core": codec.pack_core({"format": 2}), "attn-000": b"\x1f\x8bpart"}
    spec = {"format": 2, "sink": "put", "parts": {
        name: gen.blobs.presign_put(f"u/1/r/x/{codec.part_file(name)}", codec.part_type(name), "gzip") for name in parts}}
    delivered = run_capture.deliver(parts, spec)
    assert delivered == {"format": 2, "stored": True, "sizes": {"core": len(parts["core"]), "attn-000": 6}}
    assert gen.blobs.objects["u/1/r/x/attn/000.bin"][:3] == (b"\x1f\x8bpart", "application/octet-stream", "gzip")
    # A part the backend signed no URL for, or a store that refuses the write: back inline
    assert run_capture.deliver({**parts, "attn-001": b"x"}, spec)["parts"]["attn-001"] == b"x"
    spec["parts"]["core"]["headers"] = {"Content-Type": "text/plain"}
    assert run_capture.deliver(parts, spec)["stored"] is False
    assert run_capture.deliver(parts, {"format": 2, "sink": "inline"}) == {"format": 2, "stored": False, "sizes": delivered["sizes"], "parts": parts}
    assert run_capture.outcome({"prompt_tokens": 3, "generated_tokens": 4, "total_tokens": 7, "finish_reason": "eos"}, delivered) | {"at": 0} == {
        "prompt_tokens": 3, "generated_tokens": 4, "total_tokens": 7, "finish_reason": "eos", "stored": True, "sizes": delivered["sizes"], "at": 0}


# Open-weight loaders, on small random models (transformers is only in the Modal images)

@pytest.mark.parametrize("family", ["llama", "qwen", "gemma"])
def test_an_open_weight_capture_packs_what_the_inline_payload_held(family):
    from tests.test_logit_readouts import _open_source_loader

    loader = _open_source_loader(family)
    # As the loaders load a model: attention weights only come out of eager attention
    loader.model.set_attn_implementation("eager")
    kwargs = dict(max_new_tokens=6, temperature=0.0, do_sample=False, stop_at_eos=False)
    inline = loader.generate_with_activations("hello there world", **kwargs)
    packed = loader.generate_with_activations("hello there world", pack=True, **kwargs)
    assert "activations" not in packed and packed["tokens"] == inline["tokens"] and not loader._activations and not loader._hooks

    parts = run_capture.seal(packed["capture"], metadata={"temperature": 0.0, "max_tokens": 6, "stop_at_eos": False})
    core = codec.unpack_core(parts["core"])
    layers = loader.config.num_layers
    assert core["model"] == loader.model_id and core["metadata"]["model_family"] == loader.config.family.value
    assert core["num_layers"] == layers and sorted(parts) == sorted(["core"] + [codec.attention_part(i) for i in range(layers)])
    assert core["tokens"] == inline["tokens"] and core["metadata"]["decoded_tokens"] == inline["decoded_tokens"]
    activations = inline["activations"]
    for layer in range(layers):
        exact = to_float32(activations["layers"][layer]["attn_weights"])
        assert core["layer_info"][layer]["attn_weights"]["shape"] == list(exact.shape)
        assert not np.triu(exact[0], 1).any(), "causal: nothing above the diagonal"
        stored = codec.unpack_attention(parts[codec.attention_part(layer)])
        assert np.array_equal(stored, exact[0].astype(np.float16).astype(np.float32))
        assert gzip.decompress(parts[codec.attention_part(layer)])[5] == codec.LAYOUT_TRIANGLE
        flow = core["flow"]["layers"][layer]["post_ff"]
        assert np.array_equal(to_float32(flow), to_float32(activations["layers"][layer]["post_ff"])[..., :10])
        assert flow["std"] == pytest.approx(activations["layers"][layer]["post_ff"]["std"])
    assert core["top_k_logits"] == activations["top_k_logits"]
    for name in ("logit_lens", "logit_attribution"):
        for key, value in activations[name].items():
            stored = core[name][key]
            if isinstance(value, dict) and "encoding" in value:
                assert np.array_equal(to_float32(stored), to_float32(value))
            else:
                assert stored == value
    assert set(core["tensor_info"]) >= {"top_k_logits", "logit_lens", "logit_attribution"}
