"""
The kinds of run the store keeps besides the four lab sweeps and captures (STORAGE_PLAN.md's
Phase 4): the labs' follow-ups, kept with the run they follow; continuations; circuit graphs,
moved off the SAE volume when their job settles and by the reconciler for older jobs, and
interventions on them; SAE analyses and comparisons, stored as they arrive; and text-only
generations. Each through its own route, read back as the route returned it.
Run from backend/: python -m pytest tests/test_run_kinds.py

On SQLite by default; with RUNS_TEST_DATABASE_URL set, on that scratch Postgres (see test_runs.py).
"""

import asyncio
import gc
import json
import os
import re
import sys
from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_assistant_lab_tools import _FakeGeometryWorker, _Method  # noqa: E402
from tests.test_circuits import FakeWorker as CircuitWorker  # noqa: E402
from tests.test_diff import CUSTOM  # noqa: E402
from tests.test_runs import (  # noqa: E402, F401
    MODEL,
    _balance,
    _counted,
    _covers,
    _geometry_request,
    _read_back,
    _row,
    _run,
    _set_limit,
    _sweep_request,
    _transactions,
    _usage,
    app,
)


# The workers a test stands in for

def _sae_result(direction: list, **kwargs) -> dict:
    """The inference worker's sae_probe result, of the real one's shape."""
    def feature(index: int = 7, example: int = 2) -> dict:
        return {"feature": index, "cos": 0.6, "contribution": 0.4, "mean_pos": 1.2, "mean_neg": 0.3, "freq_pos": 0.9, "freq_neg": 0.2,
                "top_example": example, "top_activation": 3.5}

    return {
        "num_layers": 6, "hidden_dim": len(direction), "total_tokens": 600,
        "sae": {"tokens": 500, "width": 1536, "l0": 40.0, "fvu": 0.2},
        "alignment": {
            "features": [feature(), feature(9, 0)], "captured": [{"k": 1, "fraction": 0.3}],
            "random_max_cos": 0.1, "control_max_cos": [0.12, 0.09],
            "contributions": {"features": [feature()], "gap": 1.0, "reconstructed": 0.9, "cumulative": [{"k": 1, "share": 0.4}]},
        },
        "sparse": {"ks": [1], "metrics": {"test_auroc": [0.7], "test_acc": [0.6], "train_acc": [0.65]}, "l2": [1.0], "features": [feature()]},
        "dense": {"test_auroc": 0.8, "test_acc": 0.7, "train_acc": 0.9},
    }


class _SaeClient:
    """The SAE service as api/sae.py reaches it (httpx.AsyncClient): each path answers with a response of the real one's shape."""

    RESPONSES = {
        "/sae/analyze": {"num_tokens": 5, "tokens": ["The", " cat", " sat", " down", "."], "metrics": {"total_features": 1536, "l0": 900.0},
                         "top_features": [{"feature_idx": 3, "activation": 2.5}], "feature_activations": [[0.0, 1.5, 0.0]] * 5},
        "/sae/external/analyze": {"num_tokens": 4, "tokens": ["A", " b", " c", "."], "metrics": {"total_features": 16384, "l0": 60.0},
                                  "top_features": [{"feature_idx": 11, "activation": 4.0}]},
        "/sae/compare": {"num_tokens": 5, "similarity_matrix": [[0.9, 0.1], [0.2, 0.8]], "feature_indices_a": [1, 2], "feature_indices_b": [3, 4]},
        "/sae/compare-layers": {"num_tokens": 5, "layers": [{"layer": 0, "similarity": 0.4}, {"layer": 1, "similarity": 0.6}]},
    }

    def __init__(self):
        self.calls: list[str] = []
        self.down = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url: str, json=None):  # noqa: A002
        if self.down:
            raise AssertionError("reading a stored run must not reach the SAE service")
        path = url[url.index("/sae/"):]
        self.calls.append(path)
        content = __import__("json").dumps(self.RESPONSES[path], separators=(", ", ": ")).encode()
        return SimpleNamespace(content=content, json=lambda: __import__("json").loads(content), raise_for_status=lambda: None)


@pytest.fixture()
def labs(app, sae_volume):
    """
    The app of test_runs.py with every instrument's worker stood in for: the inference worker's
    own methods on the CPU, except the two SAE follow-ups and the Geometry Lab's steering
    (results of the real ones' shapes); the circuits worker; and the SAE service.
    """
    import api.attribution
    import api.circuits
    import api.geometry
    import api.patching
    import api.probes
    import api.sae
    from services import circuit_jobs

    real = api.probes._get_inference_worker("nano")
    state = SimpleNamespace(down=False)

    class Probes:
        def __getattr__(self, name):
            if state.down:
                raise AssertionError("reading a stored run must not reach a GPU worker")
            if name == "sae_probe":
                async def sae_probe(**kwargs):
                    return _sae_result(**kwargs)

                return _Method(sae_probe)
            return getattr(real(), name)

    geometry_fake = _FakeGeometryWorker()

    class Geometry:
        def __getattr__(self, name):
            if state.down:
                raise AssertionError("reading a stored run must not reach a GPU worker")
            return getattr(geometry_fake, name) if name in ("steer_manifold", "sae_geometry") else getattr(real(), name)

    app.monkeypatch.setattr(api.probes, "_get_inference_worker", lambda model_id: Probes)
    app.monkeypatch.setattr(api.geometry, "_get_inference_worker", lambda model_id: Geometry)
    app.monkeypatch.setattr(api.attribution, "_get_inference_worker", lambda model_id: Probes)
    app.monkeypatch.setattr(api.patching, "_get_inference_worker", lambda model_id: Probes)

    circuits = CircuitWorker(sae_volume)
    circuits.auto_finish = True
    app.monkeypatch.setattr(api.circuits, "_get_circuit_worker", lambda model_id: circuits)
    app.monkeypatch.setattr(circuit_jobs, "_worker", lambda model_id: circuits)

    async def call_outcome(call_id):
        return circuits.calls[call_id]["outcome"]

    async def progress(job_id):
        return {"stage": "Tracing", "fraction": 0.5}

    app.monkeypatch.setattr(circuit_jobs, "call_outcome", call_outcome)
    app.monkeypatch.setattr(circuit_jobs, "progress", progress)
    app.monkeypatch.setattr(circuit_jobs, "SessionLocal", app.Session)

    sae = _SaeClient()
    app.monkeypatch.setattr(api.sae, "_sae_client", lambda timeout, follow_redirects=False: sae)
    app.monkeypatch.setattr(api.sae, "SAE_API_URL", "http://sae.test")

    def down():
        """Every worker and the SAE service are unreachable from here on."""
        state.down = True
        sae.down = True
        circuits.intervene_error = "unreachable"
        circuits.fail_spawn = True

    app.volume, app.circuits, app.sae, app.down = sae_volume, circuits, sae, down
    yield app
    # The classes above hold the worker and its models (200 MB) in reference cycles, which only the
    # collector frees: without this the models of several tests are in memory at once
    gc.collect()


def _post(app, path: str, body: dict, status: int = 200) -> dict:
    response = app.client.post(path, json=body)
    assert response.status_code == status, response.text
    return response.json()


def _probe(sweep: dict, position: int = 3, pooling: str = "mean", method: str = "diff_means") -> dict:
    """A sweep's probe at a position, inline, as the Probe Lab's other views send it."""
    from core.tensor_codec import to_float32

    result = sweep["poolings"][pooling]["methods"][method]
    weights = to_float32(result["weights"])[position].astype(np.float64)
    mean_diff = to_float32(sweep["poolings"][pooling]["methods"]["diff_means"]["weights"])[position].astype(np.float64)
    return {
        "layer": position - 1, "pooling": pooling, "method": method, "weights": weights.tolist(), "bias": float(result["biases"][position] or 0.0),
        "chat_template": False, "read_span": "text", "class_gap": float(weights @ mean_diff / np.linalg.norm(weights)),
    }


def _rows(n: int, a: str, b: str) -> list[dict]:
    return [{"text": f"Note {i}: the door was {a if i % 2 else b} when we left.", "label": i % 2} for i in range(n)]


# Each follow-up: (the kind of run it follows, its route, its request given that run's response)
FOLLOW_UPS = {
    "probe_score": ("sweep", "/probes/score", lambda run: {
        "model": "nano", "texts": ["The glass bridge was open.", "The stone bridge was closed."], "probe": _probe(run)}),
    "probe_steer": ("sweep", "/probes/steer", lambda run: {
        "model": "nano", "probe": _probe(run), "prompt": "The bridge over the river was", "alphas": [2.0], "max_tokens": 4, "controls": 1}),
    "probe_ablate": ("sweep", "/probes/ablate", lambda run: {
        "model": "nano", "probe": _probe(run), "dataset": _sweep_request()["dataset"], "test_fraction": 0.25, "seed": 3}),
    "probe_sae": ("sweep", "/probes/sae", lambda run: {
        "model": "nano", "probe": _probe(run), "sae": {"kind": "ozera", "model": "nano", "layer": 2},
        "dataset": _sweep_request()["dataset"], "test_fraction": 0.25, "seed": 3}),
    "probe_generalize": ("sweep", "/probes/generalize", lambda run: {
        "model": "nano", "pooling": "mean", "test_fraction": 0.3, "seed": 1, "datasets": [
            {"rows": _rows(40, "open", "shut"), "name": "Doors", "label_names": ["shut", "open"]},
            {"rows": _rows(40, "locked", "ajar"), "name": "Locks", "label_names": ["ajar", "locked"]},
        ]}),
    "geometry_steer": ("geometry", "/geometry/steer", lambda run: {
        **{k: v for k, v in _geometry_request().items() if k != "seed"}, "position": 3, "dims": 2, "source": 0, "target": 2, "steps": 4, "eval_template": "After {x} comes"}),
    "geometry_sae": ("geometry", "/geometry/sae", lambda run: {**_geometry_request(), "sae": {"kind": "ozera", "model": "nano", "layer": 2}}),
    "attribution_verify": ("attribution", "/attribution/verify", lambda run: {
        "model": "nano", "pairs": {"task": "ioi", "n": 8, "seed": 0}, "pairs_key": run["pairs_key"],
        "cells": [{"kind": "head", "layer": 0, "head": 0, "estimate": 0.1}, {"kind": "mlp", "layer": 1, "estimate": -0.2}]}),
    "attribution_ablate": ("attribution", "/attribution/ablate", lambda run: {
        "model": "nano", "pairs": {"task": "ioi", "n": 8, "seed": 0}, "pairs_key": run["pairs_key"],
        "components": [{"kind": "head", "layer": 0, "head": 1}], "methods": ["zero", "mean"], "seed": 2}),
}


def _follow(app, kind: str, root: dict, status: int = 200, **extra) -> tuple[dict, dict]:
    """Run a follow-up of a root run through its route; (its request, the route's response)."""
    _, path, build = FOLLOW_UPS[kind]
    request = {**build(root), "parent_run_id": root["run_id"], **extra}
    return request, _post(app, path, request, status)


def _stored_exactly(app, response: dict, kind: str) -> tuple[dict, dict]:
    """The run a response says was kept, read back: (the run, its request with input blobs resolved); its result is the response."""
    response = dict(response)
    stored = response.pop("stored")
    assert stored["kept"] and stored["run_id"] == response["run_id"], stored
    run, result, inputs = _read_back(app, response["run_id"])
    assert result == response, "the stored result is the route's response, whole"
    assert (run["kind"], run["status"], run["bytes"]) == (kind, "stored", stored["bytes"]) and run["title"] and run["summary"]["line"]
    assert run["cost"] == pytest.approx(response["cost"]) if "cost" in response else run["cost"] > 0
    return run, inputs


# Follow-ups, kept with the run they follow

@pytest.mark.parametrize("kind", list(FOLLOW_UPS))
def test_a_follow_up_is_kept_with_its_run_and_read_back_as_its_route_returned_it(labs, kind):
    from models.database import Run
    from services.runs import kinds, usage

    app = labs
    root_kind = FOLLOW_UPS[kind][0]
    _, root = _run(app, root_kind)
    # The root is ten days old: a follow-up restarts its tree's 30 days (its own charge pays for them)
    app.db.query(Run).filter(Run.public_id == root["run_id"]).update(
        {"created_at": datetime.utcnow() - timedelta(days=10), "expires_at": datetime.utcnow() + timedelta(days=20)})
    app.db.commit()

    request, response = _follow(app, kind, root)
    assert response["run_id"].startswith(f"{kind}-") and response["stored"]["saved"] is False
    run, inputs = _stored_exactly(app, response, kind)
    assert _covers(inputs, {k: v for k, v in request.items() if k != "probe"}), inputs
    if "probe" in request:
        assert inputs["probe"]["weights"] == pytest.approx(request["probe"]["weights"]), "the probe it ran with, weights and all"
    assert (run["parent"], run["page"], run["saved"]) == (root["run_id"], kinds.KINDS[root_kind].page, False)
    assert run["models"][0] == {"role": "model", "id": "nano", "kind": "ozera", "version": None, "revision": None}

    row, parent = _row(app, response["run_id"]), _row(app, root["run_id"])
    assert (row.parent_id, row.root_id) == (parent.id, parent.id) and row.format == 1 and len(json.dumps(row.inputs)) <= 4096
    until = datetime.utcnow() + timedelta(days=30)
    assert abs((row.expires_at - until).total_seconds()) < 60 and parent.expires_at == row.expires_at, "the tree's time starts again"
    assert _usage(app).recent_bytes == row.bytes + parent.bytes and usage.recount(app.db, app.users[0]) == {}

    # Lists show roots; a root lists its follow-ups
    listed = app.client.get("/runs", params={"page": run["page"]}).json()
    assert listed["total"] == 1 and listed["runs"][0]["id"] == root["run_id"]
    children = app.client.get("/runs", params={"parent": root["run_id"]}).json()
    assert children["total"] == 1 and children["runs"][0]["id"] == response["run_id"] and children["runs"][0]["parent"] == root["run_id"]
    detail = app.client.get(f"/runs/{root['run_id']}").json()
    assert [f["id"] for f in detail["follow_ups"]] == [response["run_id"]] and detail["parent"] is None
    assert app.client.patch(f"/runs/{response['run_id']}", json={"saved": True}).status_code == 404, "only a root is saved"

    # Reading it back starts no GPU and writes no transaction
    before = len(_transactions(app))
    app.down()
    from services.runs import cache

    cache.clear()
    _stored_exactly(app, response, kind)
    assert len(_transactions(app)) == before == 2

    # Its record, once expired, holds none of the user's text
    from services.runs import store

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    gone = app.client.get(f"/runs/{response['run_id']}")
    assert gone.status_code == 410 and gone.json()["code"] == "expired"
    record = json.dumps(gone.json()["run"])
    for text in ("The glass bridge", "bridge over the river", "Statement 1", "Note 1", "It is {x}", "After {x} comes"):
        assert text not in record, record
    assert not app.blobs.objects, "its objects and inputs are gone with it"


def test_a_follow_ups_parent_must_be_the_users_own_run_of_the_right_kind(labs):
    app = labs
    _, sweep = _run(app, "sweep")
    _, geometry = _run(app, "geometry")
    path, build = FOLLOW_UPS["probe_score"][1], FOLLOW_UPS["probe_score"][2]

    # A run of another kind, an ID that isn't a run, no ID at all: each is kept on its own
    for parent in (geometry["run_id"], "sweep-00000000", None, ""):
        response = _post(app, path, {**build(sweep), "parent_run_id": parent})
        run, _ = _stored_exactly(app, response, "probe_score")
        row = _row(app, response["run_id"])
        assert run["parent"] is None and row.parent_id is None and row.root_id == row.id
    assert app.client.get("/runs", params={"page": "probes"}).json()["total"] == 5, "the sweep and four runs of their own"
    assert app.client.get(f"/runs/{sweep['run_id']}").json()["follow_ups"] == []

    # Another user's run: ignored, and nothing of it shown
    app.current["user"] = app.users[1]
    response = _post(app, path, {**build(sweep), "parent_run_id": sweep["run_id"]})
    row = _row(app, response["run_id"])
    assert row.user_id == app.users[1] and row.parent_id is None and response["stored"]["kept"]
    app.current["user"] = app.users[0]
    assert app.client.get(f"/runs/{sweep['run_id']}").json()["follow_ups"] == []
    assert app.client.get("/runs", params={"parent": response["run_id"]}).json()["total"] == 0

    # A run on another model than its parent's isn't its follow-up
    from services.runs import store

    assert store.find_parent(app.db, app.users[0], sweep["run_id"], ("sweep",)).kept
    from api.runs import parent_of

    assert parent_of(app.db, app.users[0], sweep["run_id"], "probe_score", "nano") is not None
    assert parent_of(app.db, app.users[0], sweep["run_id"], "probe_score", "mini") is None
    assert parent_of(app.db, app.users[0], sweep["run_id"], "geometry_steer", "nano") is None


def test_a_follow_up_of_a_run_that_was_not_kept_is_not_kept(labs):
    from services.runs import store

    app = labs
    app.blobs.fail_puts = True
    _, sweep = _run(app, "sweep")
    assert sweep["stored"] == {"kept": False, "reason": "error"}
    app.blobs.fail_puts = False

    _, response = _follow(app, "probe_score", sweep)
    assert response["stored"] == {"kept": False, "reason": "parent"} and response["results"], "returned whole, and charged"
    assert len(_transactions(app)) == 2 and _row(app, response["run_id"]) is None and not app.blobs.objects
    assert app.client.get("/runs").json()["total"] == 0
    # Held in memory under its ID, like the run it follows
    held = asyncio.run(store.load(app.db, app.users[0], response["run_id"]))
    assert held.kept is False and held.info["parent"] == sweep["run_id"] and held.doc["results"]


def test_a_follow_up_of_a_saved_run_is_saved_with_it_when_it_fits(labs):
    from services.runs import usage

    app = labs
    _, sweep = _run(app, "sweep")
    assert app.client.patch(f"/runs/{sweep['run_id']}", json={"saved": True}).status_code == 200
    root_counted = _counted(app, sweep["run_id"])

    _, score = _follow(app, "probe_score", sweep)
    assert score["stored"]["saved"] is True and score["stored"]["expires_at"] is None and "note" not in score["stored"]
    row = _row(app, score["run_id"])
    assert row.pinned and row.expires_at is None
    counters = _usage(app)
    assert (counters.counted_bytes, counters.saved_items, counters.recent_bytes) == (MODEL + root_counted + usage.run_counted(row), 2, 0)

    # The limit is full: the next follow-up is kept all the same, unsaved for its own 30 days, and says so
    _set_limit(app, counters.counted_bytes)
    _, steer = _follow(app, "probe_steer", sweep)
    assert steer["stored"]["kept"] and steer["stored"]["saved"] is False and steer["stored"]["note"] == "storage_full"
    late = _row(app, steer["run_id"])
    assert not late.pinned and abs((late.expires_at - datetime.utcnow() - timedelta(days=30)).total_seconds()) < 60
    assert _row(app, sweep["run_id"]).pinned and _row(app, sweep["run_id"]).expires_at is None, "the saved run is untouched"
    counters = _usage(app)
    assert (counters.saved_items, counters.recent_bytes) == (2, late.bytes) and counters.counted_bytes == counters.limit_bytes
    limit = counters.limit_bytes
    assert usage.recount(app.db, app.users[0]) == {"limit_bytes": (limit, 100_000_000)}, "the counters are what a recount gives"

    # Deleting the unsaved follow-up leaves the saved run it follows, and its other follow-up
    assert app.client.delete(f"/runs/{steer['run_id']}").status_code == 200
    assert _row(app, steer["run_id"]) is None and _row(app, sweep["run_id"]).pinned and _row(app, score["run_id"]).pinned

    # Unsaved, the tree has one time, counted from its newest run
    assert app.client.patch(f"/runs/{sweep['run_id']}", json={"saved": False}).status_code == 200
    rows = [_row(app, sweep["run_id"]), _row(app, score["run_id"])]
    assert rows[0].expires_at == rows[1].expires_at and not rows[0].pinned and not rows[1].pinned
    assert abs((rows[0].expires_at - rows[1].created_at - timedelta(days=30)).total_seconds()) < 1
    assert usage.recount(app.db, app.users[0]) == {}


def test_a_follow_up_is_deleted_alone_and_a_run_with_its_follow_ups(labs):
    from models.database import Run
    from services.runs import usage

    app = labs
    _, sweep = _run(app, "attribution")
    _, verify = _follow(app, "attribution_verify", sweep)
    _, ablate = _follow(app, "attribution_ablate", sweep)
    assert [f["kind"] for f in app.client.get(f"/runs/{sweep['run_id']}").json()["follow_ups"]] == ["attribution_ablate", "attribution_verify"]

    assert app.client.delete(f"/runs/{verify['run_id']}").status_code == 200
    assert _row(app, verify["run_id"]) is None and _row(app, sweep["run_id"]).status == "stored" and _row(app, ablate["run_id"]).status == "stored"
    assert usage.recount(app.db, app.users[0]) == {}

    # A follow-up kept while its run was being deleted goes with it (the row it points to can't go first)
    from services.runs import store

    root = _row(app, sweep["run_id"])
    assert store._mark(app.db, root.id, "deleting", store.REMOVABLE)
    assert asyncio.run(store.finish_marked(app.db)) >= 1
    assert app.db.query(Run).count() == 0 and not app.blobs.objects

    # And a run deleted by its ID takes its follow-ups
    _, sweep = _run(app, "attribution")
    _follow(app, "attribution_verify", sweep)
    assert app.client.delete(f"/runs/{sweep['run_id']}").status_code == 200
    assert app.db.query(Run).count() == 0 and not app.blobs.objects
    counters = _usage(app)
    assert (counters.recent_bytes, counters.saved_items, counters.counted_bytes) == (0, 0, MODEL)


def test_a_follow_up_from_a_run_whose_custom_model_changed_is_refused(labs):
    from models.database import JobStatus, TrainingJob

    app = labs
    request = {**_sweep_request(), "model": CUSTOM}
    sweep = _post(app, "/probes/train", request)
    assert sweep["stored"]["kept"] and app.client.get(f"/runs/{sweep['run_id']}").json()["models"][0]["version"] == "job-1"
    # The user trains the model again: the same name, new weights
    app.db.add(TrainingJob(
        job_id="job-2", user_id=app.users[0], dataset_id="d", model_config="nano", model_name=CUSTOM, epochs=1, batch_size=8,
        learning_rate=1e-3, seq_len=64, status=JobStatus.COMPLETED, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=0,
        completed_at=datetime.utcnow() + timedelta(seconds=5),
    ))
    app.db.commit()

    before, balance = len(_transactions(app)), _balance(app)
    for kind in ("probe_score", "probe_steer", "probe_ablate", "probe_sae"):
        _, path, build = FOLLOW_UPS[kind]
        refused = app.client.post(path, json={**build(sweep), "model": CUSTOM, "parent_run_id": sweep["run_id"]})
        assert refused.status_code == 409 and refused.json()["code"] == "MODEL_CHANGED" and "retrained" in refused.json()["detail"], refused.text
    assert len(_transactions(app)) == before and _balance(app) == balance, "refused before any GPU or charge"
    assert app.client.get(f"/runs/{sweep['run_id']}").status_code == 200, "the run itself still opens"


# Continuations

def test_a_continuation_is_kept_with_its_prompts_and_patches(labs):
    app = labs
    request = {
        "model": "nano", "source_prompt": "The ferry left the harbor at dawn", "target_prompt": "The train left the station at dusk",
        "patches": [{"layer": 2, "patch_type": "residual", "positions": [1]}], "max_tokens": 4, "temperature": 0,
    }
    response = _post(app, "/patching/run", request)
    assert response["run_id"].startswith("continuation-")
    run, inputs = _stored_exactly(app, response, "continuation")
    assert _covers(inputs, request) and (run["page"], run["parent"], run["model"], run["title"]) == ("attribution", None, "nano", "Continuation · nano")
    assert run["summary"]["line"].startswith("“The train left the station at dusk” · 1 patch · ")
    assert app.client.get("/runs", params={"page": "attribution"}).json()["total"] == 1

    # Its prompts are limited in length now that they are stored
    long = app.client.post("/patching/run", json={**request, "target_prompt": "x" * 20_001})
    assert long.status_code == 422

    from services.runs import store

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    record = app.client.get(f"/runs/{response['run_id']}").json()["run"]
    assert record["summary"]["line"].startswith("1 patch · ") and "ferry" not in json.dumps(record) and "train" not in json.dumps(record)
    assert record["inputs"]["patches"] == inputs["patches"] and record["inputs"]["target_prompt"] is None


# Circuit graphs

def _job(app, job_id: str):
    from models.database import CircuitJob

    app.db.expire_all()
    return app.db.query(CircuitJob).filter(CircuitJob.job_id == job_id).one()


def _graph_file(job_id: str) -> str:
    from core.circuits.store import graph_path
    from services import atlas_store

    return atlas_store.volume_path(graph_path(job_id))


def test_a_graph_becomes_a_stored_run_when_its_job_settles(labs):
    app = labs
    body = {"model": "gemma-3-270m", "prompt": "The capital of France is", "target": " Paris"}
    job = _post(app, "/circuits/jobs", body)
    job_id = job["job_id"]
    assert job["status"] == "running" and job["graph"] is None and app.client.get("/runs").json()["total"] == 0
    written = json.loads(app.volume.files[_graph_file(job_id)])

    settled = app.client.get(f"/circuits/jobs/{job_id}").json()
    assert (settled["status"], settled["graph"]) == ("completed", "stored")
    assert _graph_file(job_id) not in app.volume.files and app.volume.removed == [_graph_file(job_id).rsplit("/", 1)[0]], "moved, not copied"
    row = _job(app, job_id)
    assert row.graph_moved and not row.predates_runs

    # The run's ID is the job's; it is kept 30 days like every run, with the worker's graph as it was written
    run, result, inputs = _read_back(app, job_id)
    assert result == written and run["id"] == job_id and (run["kind"], run["page"], run["saved"], run["parent"]) == ("circuit", "circuits", False, None)
    assert inputs == {"model": "gemma-3-270m", "transcoders": row.transcoders, "prompt": body["prompt"], "target": " Paris"}
    assert run["title"] == "Circuit · gemma-3-270m" and run["summary"]["line"].startswith("“The capital of France is” · 4 feature nodes")
    assert run["cost"] == pytest.approx(job["cost"]) and run["models"][0]["kind"] == "open"
    expires = datetime.fromisoformat(run["expires_at"].rstrip("Z"))
    assert timedelta(days=29, hours=23) < expires - datetime.utcnow() <= timedelta(days=30)
    assert app.client.get(f"/circuits/jobs/{job_id}/graph").json() == written

    # Settling again, and the reconciler, change nothing
    from services import circuit_graphs, circuit_jobs

    assert asyncio.run(circuit_graphs.move(app.db, job_id)) == "stored"
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert app.client.get("/runs", params={"page": "circuits"}).json()["total"] == 1 and len(_transactions(app)) == 1

    # An intervention is kept with its graph's run
    nodes = [node["id"] for node in written["nodes"] if node["kind"] == "feature"][:2]
    intervention = _post(app, "/circuits/intervene", {"job_id": job_id, "nodes": nodes, "scale": 0, "seed": 1})
    assert intervention["run_id"].startswith("circuit_intervene-")
    child, child_inputs = _stored_exactly(app, intervention, "circuit_intervene")
    assert child["parent"] == job_id and child["page"] == "circuits" and _covers(child_inputs, {"job_id": job_id, "nodes": nodes, "scale": 0.0})
    assert [f["id"] for f in app.client.get(f"/runs/{job_id}").json()["follow_ups"]] == [intervention["run_id"]]

    # Renamed, saved, and read again with the worker gone: no charge
    assert app.client.patch(f"/runs/{job_id}", json={"title": "Paris", "saved": True}).json()["title"] == "Paris"
    assert _row(app, intervention["run_id"]).pinned, "saved with its graph"
    before = len(_transactions(app))
    app.down()
    from services.runs import cache

    cache.clear()
    assert app.client.get(f"/circuits/jobs/{job_id}/graph").status_code == 200 and _read_back(app, job_id)[1] == written
    assert len(_transactions(app)) == before

    # Deleted: nothing of it is left, the job stays as the billing record, and nothing brings the graph back
    assert app.client.delete(f"/runs/{job_id}").status_code == 200
    assert _row(app, job_id) is None and _row(app, intervention["run_id"]) is None and not app.blobs.objects
    assert app.client.get(f"/circuits/jobs/{job_id}").json()["graph"] == "deleted"
    assert app.client.get(f"/circuits/jobs/{job_id}/graph").status_code == 404
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert _row(app, job_id) is None


def _old_job(app, job_id: str, prompt: str, user_id=None, created: datetime = None, predates: bool = True) -> dict:
    """A completed job from before graphs were stored runs: its row, and its graph on the SAE volume."""
    from core.circuits import graph as graphs
    from models.database import CircuitJob
    from tests.test_circuits import stored_graph

    graph = stored_graph(job_id, "gemma-3-270m", "gemma-scope-2-16k-small", prompt, None)
    app.volume.files[_graph_file(job_id)] = json.dumps(graph).encode()
    created = created or datetime(2026, 11, 20, 12, 0, 0)
    app.db.add(CircuitJob(
        job_id=job_id, user_id=user_id or app.users[0], model_id="gemma-3-270m", transcoders="gemma-scope-2-16k-small", prompt=prompt, target=None,
        status="completed", cost_usd=Decimal("0.1500"), estimated_seconds=30, summary=graphs.summary(graph), created_at=created,
        started_at=created, finished_at=created + timedelta(seconds=40), predates_runs=predates,
    ))
    app.db.commit()
    return graph


def test_graphs_from_before_are_registered_saved_whatever_the_limit(labs):
    from services import circuit_jobs
    from services.runs import usage

    app = labs
    ids = [f"circuit_202611201200{i:02d}_0000000{i}" for i in range(3)]
    graphs = [_old_job(app, job_id, f"Prompt number {i} is", created=datetime(2026, 11, 20, 12, 0, i)) for i, job_id in enumerate(ids)]
    _old_job(app, "circuit_20261121090000_aaaaaaaa", "Someone else's prompt is", user_id=app.users[1])
    # The first user's limit is already full: registering must not fail, refuse or lose a graph
    _set_limit(app, MODEL)
    assert app.client.get("/circuits/jobs").json()["jobs"][0]["graph"] == "volume", "readable from the volume until it is moved"
    assert app.client.get(f"/circuits/jobs/{ids[0]}/graph").json() == graphs[0]

    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert not app.volume.files and len(app.volume.removed) == 4
    listed = app.client.get("/runs", params={"page": "circuits"}).json()
    assert listed["total"] == 3 and [r["id"] for r in listed["runs"]] == ids[::-1], "newest first, by when each was built"
    for job_id, graph in zip(ids, graphs):
        run, result, _ = _read_back(app, job_id)
        assert result == graph and run["saved"] is True and run["expires_at"] is None and run["created_at"].startswith("2026-11-20T12:00:0")
        assert _job(app, job_id).graph_moved
    counters = _usage(app)
    rows = [_row(app, job_id) for job_id in ids]
    assert counters.saved_items == 3 and counters.recent_bytes == 0
    assert counters.counted_bytes == MODEL + sum(usage.run_counted(r) for r in rows) > counters.limit_bytes, "counted, past the limit"
    assert usage.recount(app.db, app.users[0]) == {"limit_bytes": (MODEL, 100_000_000)}
    _set_limit(app, MODEL)
    assert len(_transactions(app)) == 0, "registering charges nothing"
    # Another user's graph is theirs alone
    assert app.client.get("/runs/circuit_20261121090000_aaaaaaaa").status_code == 404
    assert _row(app, "circuit_20261121090000_aaaaaaaa").user_id == app.users[1]

    # A graph from before the change can be renamed and deleted
    assert app.client.patch(f"/runs/{ids[0]}", json={"title": "Old graph"}).json()["title"] == "Old graph"
    assert app.client.delete(f"/runs/{ids[0]}").status_code == 200
    assert _row(app, ids[0]) is None and _usage(app).saved_items == 2
    # Over the limit, nothing more can be saved; what is there stays
    _post(app, "/circuits/jobs", {"model": "gemma-3-270m", "prompt": "A new prompt is"})
    new_id = _job_ids(app)[0]
    assert app.client.get(f"/circuits/jobs/{new_id}").json()["graph"] == "stored" and _row(app, new_id).pinned is False
    refused = app.client.patch(f"/runs/{new_id}", json={"saved": True})
    assert refused.status_code == 409 and refused.json()["code"] == "STORAGE_FULL"

    # The list of jobs is paged, with how many there are
    page = app.client.get("/circuits/jobs", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 4 and [j["job_id"] for j in page["jobs"]] == [ids[2], ids[1]]
    assert {j["job_id"]: j["graph"] for j in app.client.get("/circuits/jobs").json()["jobs"]} == {
        new_id: "stored", ids[2]: "stored", ids[1]: "stored", ids[0]: "deleted"}


def _job_ids(app) -> list[str]:
    from models.database import CircuitJob

    app.db.expire_all()
    return [j for (j,) in app.db.query(CircuitJob.job_id).filter(CircuitJob.user_id == app.users[0]).order_by(CircuitJob.created_at.desc())]


def test_a_graph_stays_on_the_volume_until_its_run_is_written(labs):
    from services import circuit_graphs, circuit_jobs

    app = labs
    job_id = "circuit_20261120120000_0000000a"
    graph = _old_job(app, job_id, "The store is down and", predates=False)

    # The store is down: the graph is not moved, not lost, and still read from the volume
    app.blobs.fail_puts = True
    app.monkeypatch.setattr("services.runs.store.INLINE_MAX_BYTES", 0)
    assert asyncio.run(circuit_graphs.move(app.db, job_id)) == "volume"
    assert _graph_file(job_id) in app.volume.files and not _job(app, job_id).graph_moved and _row(app, job_id) is None
    assert app.client.get(f"/circuits/jobs/{job_id}/graph").json() == graph
    app.blobs.fail_puts = False

    # The run is written but the volume can't be reached: the copy there waits, and isn't registered twice
    app.volume.fail_remove = True
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert _row(app, job_id).status == "stored" and _graph_file(job_id) in app.volume.files and not _job(app, job_id).graph_moved
    assert app.client.get(f"/circuits/jobs/{job_id}").json()["graph"] == "stored"
    assert _row(app, job_id).pinned is False, "a graph built after the change is kept 30 days unless saved"
    app.volume.fail_remove = False
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert _graph_file(job_id) not in app.volume.files and _job(app, job_id).graph_moved
    from models.database import Run

    assert app.db.query(Run).count() == 1 and len(app.blobs.objects) == 1

    # Expired: the job says so, and the graph answers 410
    from services.runs import store

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    assert app.client.get(f"/circuits/jobs/{job_id}").json()["graph"] == "expired"
    assert app.client.get(f"/circuits/jobs/{job_id}/graph").status_code == 410

    # A completed job whose file was already missing has nothing to move
    lost = "circuit_20261120120000_0000000b"
    _old_job(app, lost, "Lost")
    del app.volume.files[_graph_file(lost)]
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert _job(app, lost).graph_moved and _row(app, lost) is None
    assert app.client.get(f"/circuits/jobs/{lost}/graph").status_code == 404


# SAE analyses and comparisons

SAE_RUNS = {
    "analyze": ("/sae/analyze", "sae_analyze", None, {"model": "nano", "layer": 2, "activation_type": "residual", "text": "The cat sat down.", "top_k": 20}),
    "external": ("/sae/external/analyze", "sae_analyze", None, {"sae_id": "gemma-scope-res-12", "text": "A b c.", "top_k": 20}),
    "compare": ("/sae/compare", "sae_compare", "features", {
        "model_a": "nano", "layer_a": 1, "activation_type_a": "residual", "model_b": "mini", "layer_b": 2, "activation_type_b": "mlp_output",
        "text": "The cat sat down.", "top_k": 50}),
    "layers": ("/sae/compare-layers", "sae_compare", "layers", {"model_a": "nano", "activation_type_a": "residual", "text": "The cat sat down."}),
}


@pytest.mark.parametrize("name", list(SAE_RUNS))
def test_an_sae_run_is_kept_as_the_service_returned_it(labs, name):
    from models.database import UserExternalSAE

    app = labs
    path, kind, view, request = SAE_RUNS[name]
    if "sae_id" in request:
        app.db.add(UserExternalSAE(user_id=app.users[0], sae_id=request["sae_id"], source="gemma_scope", source_id="x", display_name="Gemma Scope"))
        app.db.commit()
    response = _post(app, path, request)
    served = _SaeClient.RESPONSES[path[path.index("/sae/"):]]
    assert {k: v for k, v in response.items() if k not in ("run_id", "stored")} == served
    assert response["run_id"].startswith(f"{kind}-") and response["stored"]["kept"]

    run, result, inputs = _read_back(app, response["run_id"])
    assert result == served, "the service's response, as it arrived"
    assert _covers(inputs, request) and (run["kind"], run["view"], run["page"], run["parent"]) == (kind, view, "sae", None)
    assert run["cost"] > 0 and float(-_transactions(app)[0].amount_usd) == pytest.approx(run["cost"])
    assert run["summary"]["line"].startswith(f"“{request['text']}” · ")
    assert app.client.get("/runs", params={"page": "sae"}).json()["total"] == 1
    if name == "analyze":
        assert run["title"] == "Analyze · nano L2 residual" and run["model"] == "nano"
    if name == "compare":
        assert run["title"] == "Compare · nano L1 residual vs mini L2 mlp_output" and [m["id"] for m in run["models"]] == ["nano", "mini"]

    # Read back with the service down: no request to it, no transaction
    app.down()
    from services.runs import cache

    cache.clear()
    assert _read_back(app, response["run_id"])[1] == served and len(_transactions(app)) == 1 and app.sae.calls == [path[path.index("/sae/"):]]

    # A text is limited in length now that it is stored
    assert app.client.post(path, json={**request, "text": "x" * 20_001}).status_code == 422

    from services.runs import store

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    record = app.client.get(f"/runs/{response['run_id']}").json()["run"]
    assert request["text"] not in json.dumps(record) and record["inputs"]["text"] is None


def test_a_failing_store_never_fails_an_sae_run(labs):
    app = labs
    app.blobs.fail_puts = True
    app.monkeypatch.setattr("services.runs.store.INLINE_MAX_BYTES", 0)
    response = _post(app, "/sae/analyze", SAE_RUNS["analyze"][3])
    assert response["stored"] == {"kept": False, "reason": "error"} and response["top_features"], "returned, charged, not kept"
    assert len(_transactions(app)) == 1 and app.client.get("/runs").json()["total"] == 0


# Text-only generations

def _stream_events(response) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


@pytest.fixture()
def text_gen(app):
    """The app with a text generation standing in for the model: the stream's own pieces, and a probe's scores when asked."""
    import api.main as main

    state = SimpleNamespace(pieces=["Once", " upon", " a", " time"], fail=False, calls=[])

    async def generate_stream(model, prompt, probe=None, outcome_key=None, **kwargs):
        state.calls.append({"prompt": prompt, "outcome_key": outcome_key, **kwargs})
        for i, piece in enumerate(state.pieces):
            yield piece
            if probe is not None:
                yield {"event": "probe", "start": 4 + i, "tokens": [piece], "scores": [0.5 * i if i else float("nan")], "prompt_tokens": 4}
        if state.fail:
            raise RuntimeError("the worker went away")
        yield {"prompt_tokens": 4, "generated_tokens": len(state.pieces), "finish_reason": "length"}

    app.monkeypatch.setattr(main.inference_router, "generate_stream", generate_stream)
    app.gen = state
    return app


def test_a_text_only_generation_is_kept_as_one_small_document(text_gen):
    from services.credit_service import calculate_inference_cost
    from services.runs import usage

    app = text_gen
    request = {"model": "nano", "prompt": "Tell me a story.", "max_tokens": 2000, "temperature": 0.7, "top_k": 20, "stop_at_eos": True}
    events = _stream_events(app.client.post("/generate/stream", json=request))
    done = events[-1]
    actual = calculate_inference_cost(4, 4, model_id="nano")
    assert done["type"] == "done" and done["charged_usd"] == pytest.approx(actual, abs=1e-4) and "activation_id" not in done
    run_id = done["run_id"]
    assert done["stored"]["kept"] and done["stored"]["run_id"] == run_id and app.gen.calls[0]["outcome_key"] == run_id

    run, result, inputs = _read_back(app, run_id)
    assert result == {
        "text": "Once upon a time", "prompt": "Tell me a story.", "model": "nano", "prompt_tokens": 4, "generated_tokens": 4, "total_tokens": 8,
        "finish_reason": "length", "max_tokens": 2000, "temperature": 0.7, "top_k": 20, "top_p": None, "stop_at_eos": True, "probe_id": None,
    }
    assert _covers(inputs, request) and (run["kind"], run["view"], run["page"], run["title"]) == ("generation", "text", "generate", "Generation · nano")
    assert run["summary"]["line"] == "“Tell me a story.” · 8 tokens" and run["cost"] == pytest.approx(actual, abs=1e-4) and "attention" not in run
    row = _row(app, run_id)
    assert row.result is not None and not row.parts and row.hold_usd is None and row.format == 1 and row.bytes == len(row.result)
    assert _usage(app).recent_bytes == row.bytes and usage.recount(app.db, app.users[0]) == {}
    assert _balance(app) == Decimal("10") - Decimal(str(round(actual, 4)))
    listed = app.client.get("/runs", params={"page": "generate"}).json()
    assert listed["total"] == 1 and listed["runs"][0]["id"] == run_id
    # It has no capture: the visualizations' routes say so, and the page reads its text instead
    no_views = app.client.get(f"/activations/{run_id}/summary")
    assert no_views.status_code == 404 and no_views.json()["code"] == "text"
    assert app.client.get(f"/activations/{run_id}/flow").status_code == 404

    # Saved, then expired once unsaved: its record keeps the counts, not the prompt
    assert app.client.patch(f"/runs/{run_id}", json={"saved": True}).json()["saved"] is True
    assert app.client.patch(f"/runs/{run_id}", json={"saved": False}).status_code == 200
    from services.runs import store

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    record = app.client.get(f"/runs/{run_id}").json()["run"]
    assert record["summary"]["line"] == "8 tokens" and "story" not in json.dumps(record)


def test_a_long_text_generation_and_its_probe_trace_are_kept_whole(text_gen):
    from models.database import Probe

    app = text_gen
    app.db.add(Probe(user_id=app.users[0], name="P", model_id="nano", layer=2, pooling="mean", method="logreg", hidden_dim=192,
                     weights=np.ones(192, dtype="<f4").tobytes(), bias=0.0, chat_template=False, read_span="text", normalization={}, metrics={}, dataset={}))
    app.db.commit()
    probe_id = app.db.query(Probe.id).scalar()
    app.gen.pieces = [f" word{i}" for i in range(900)]
    prompt = "A prompt far too long for a row. " * 200
    events = _stream_events(app.client.post("/generate/stream", json={"model": "nano", "prompt": prompt, "max_tokens": 900, "probe_id": probe_id}))
    run_id = events[-1]["run_id"]
    assert events[-1]["stored"]["kept"] and sum(e["type"] == "probe" for e in events) == 900

    run, result, inputs = _read_back(app, run_id)
    assert result["text"] == "".join(app.gen.pieces) and result["prompt"] == prompt
    assert inputs["prompt"] == {"$part": "result"}, "a prompt too long for the row is read from the document"
    row = _row(app, run_id)
    assert row.result is None and row.parts["result"]["bytes"] == row.bytes > 2048, "too large for the row: an object"
    # The probe's scores, by position (a position not read has none)
    probe = result["probe"]
    assert probe["prompt_tokens"] == 4 and probe["tokens"][4:6] == [" word0", " word1"] and probe["scores"][:6] == [None] * 5 + [0.5]
    assert len(probe["scores"]) == 904 and result["probe_id"] == probe_id


def test_a_text_generation_the_store_cannot_keep_is_charged_and_held(text_gen):
    from services.runs import store

    app = text_gen
    app.gen.pieces = [f" word{i}" for i in range(900)]
    app.blobs.fail_puts = True
    app.monkeypatch.setattr(store, "INLINE_MAX_BYTES", 0)
    events = _stream_events(app.client.post("/generate/stream", json={"model": "nano", "prompt": "Count.", "max_tokens": 900}))
    done = events[-1]
    assert done["type"] == "done" and done["stored"] == {"kept": False, "reason": "error"} and done["charged_usd"] > 0
    assert len(_transactions(app)) == 2 and _balance(app) == Decimal("10") - Decimal(str(done["charged_usd"])), "settled to its tokens all the same"
    assert _row(app, done["run_id"]) is None and app.client.get("/runs").json()["total"] == 0
    held = asyncio.run(store.load(app.db, app.users[0], done["run_id"]))
    assert held.kept is False and held.doc["text"].endswith(" word899")

    # A stream that fails is refunded and leaves nothing
    app.blobs.fail_puts = False
    app.gen.fail = True
    before = _balance(app)
    events = _stream_events(app.client.post("/generate/stream", json={"model": "nano", "prompt": "Count.", "max_tokens": 50}))
    assert events[-1]["type"] == "error" and _balance(app) == before
    from models.database import Run

    assert app.db.query(Run).count() == 0


def test_a_text_stream_whose_backend_died_is_settled_from_what_its_worker_recorded(app, worker_outcomes):
    import api.streaming as streaming
    from models.database import TransactionType
    from services import maintenance
    from services.credit_service import calculate_inference_cost
    from services.runs import store

    user_id = app.users[0]
    body = SimpleNamespace(prompt="Once upon a time", model="nano")
    plan = {"inputs": {"prompt": body.prompt, "model": "nano", "max_tokens": 200, "temperature": 0.8, "top_k": 40, "top_p": None, "stop_at_eos": False, "probe_id": None},
            "models": [{"role": "model", "id": "nano", "kind": "ozera", "version": None, "revision": None}], "summary": {"prompt": body.prompt}}
    # Charged for 2000 tokens up front, so settling to its tokens gives some back
    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", body.prompt, 2000, text=plan)
    row = _row(app, hold_id)
    assert (row.status, row.view, row.format, float(row.hold_usd)) == ("pending", "text", 1, charged) and row.inputs["prompt"] == body.prompt

    # The backend dies; the worker finishes and records the generation under the run's ID
    import services.modal_inference as mi

    mi._InferenceWorker._record_text(hold_id, body.prompt, {
        "prompt_tokens": 4, "generated_tokens": 30, "finish_reason": "length", "text": " there was a fox.", "probe": None})
    now = datetime.utcnow()
    assert asyncio.run(maintenance.recover_streams(now + timedelta(seconds=60))) == 0, "it may still be alive"
    assert asyncio.run(maintenance.recover_streams(now + timedelta(seconds=121))) == 1

    actual = calculate_inference_cost(4, 30, model_id="nano")
    assert _balance(app) == Decimal("10") - Decimal(str(round(actual, 4))), "charged for its tokens, not refunded"
    settlement = _transactions(app)[-1]
    assert settlement.transaction_type == TransactionType.INFERENCE_REFUND and "settled after an interruption" in settlement.description
    run, result, _ = _read_back(app, hold_id)
    assert result["text"] == " there was a fox." and result["prompt"] == body.prompt and result["generated_tokens"] == 30
    assert (run["status"], run["view"], run["cost"]) == ("stored", "text", pytest.approx(actual, abs=1e-4))
    assert asyncio.run(maintenance.recover_streams(now + timedelta(days=1))) == 0, "settled once"
    assert asyncio.run(worker_outcomes.read(hold_id)) is None, "its record has done its work"

    # One whose worker recorded nothing is refunded in full, as before
    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", body.prompt, 200, text=plan)
    before = _balance(app)
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=121))) == 1
    assert _balance(app) == before + Decimal(str(charged)) and _row(app, hold_id).status == "failed"


def test_the_worker_records_a_text_stream_under_its_run(app, worker_outcomes):
    """The inference worker's own generate_stream on the CPU: the text it streamed is what it records."""
    import services.modal_inference as mi
    from tests.test_diff import _local_worker

    import torch

    real_to = torch.Tensor.to
    app.monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: real_to(self, *("cpu" if x == "cuda" else x for x in a), **k))
    worker = _local_worker(app.users[0], "job-1")
    raw = mi._InferenceWorker.__dict__["generate_stream"]._get_raw_f()
    # The stand-in runs the worker's methods on an instance it holds: this test calls a generator method on it directly
    target = next(c.cell_contents for c in worker().score_probe.remote.aio.__closure__ if isinstance(c.cell_contents, mi._InferenceWorker))

    items = list(raw(target, model_id="nano", prompt="The bridge", max_tokens=6, temperature=0.0, report_usage=True, outcome_key="run-1"))
    usage = items[-1]
    assert set(usage) == {"prompt_tokens", "generated_tokens", "finish_reason"} and usage["generated_tokens"] == 6
    recorded = asyncio.run(worker_outcomes.read("run-1"))
    assert recorded["kind"] == "text" and recorded["text"] == "".join(items[:-1]) and recorded["prompt"] == "The bridge"
    assert (recorded["prompt_tokens"], recorded["generated_tokens"], recorded["finish_reason"]) == (usage["prompt_tokens"], 6, usage["finish_reason"])
    # Without a key it records nothing, and without report_usage it yields only text
    assert all(isinstance(item, str) for item in raw(target, model_id="nano", prompt="The bridge", max_tokens=3, temperature=0.0))
    assert asyncio.run(worker_outcomes.read("run-1")) == recorded and len(worker_outcomes._local) == 1


# Every kind

def test_every_kind_is_kept_by_a_route_and_described():
    from services.runs import kinds

    follow_ups = {"probe_score", "probe_steer", "probe_ablate", "probe_sae", "probe_generalize", "geometry_steer", "geometry_sae",
                  "attribution_verify", "attribution_ablate", "circuit_intervene"}
    assert set(kinds.KINDS) == follow_ups | {"sweep", "geometry", "attribution", "diff", "generation", "continuation", "circuit", "sae_analyze", "sae_compare"}
    assert {k.id for k in kinds.KINDS.values() if k.follows} == follow_ups
    assert {k.page for k in kinds.KINDS.values()} == {"probes", "geometry", "attribution", "diff", "generate", "circuits", "sae"}
    for kind in kinds.KINDS.values():
        # What a run follows is a kind of the same page that follows nothing itself
        assert all(kinds.KINDS[parent].page == kind.page and not kinds.KINDS[parent].follows for parent in kind.follows), kind.id
        if kind.raw or kind.id == "generation":
            continue
        for view in kind.views or (None,):
            model = kinds._response_model(kind.id, view)
            assert {"run_id", "stored"} <= set(model.model_fields), f"{kind.id}'s response says whether it was kept"
    # A text-only generation is a document; a capture is parts
    assert kinds.has_document("generation", "text") and not kinds.has_document("generation") and kinds.has_document("sweep")
    assert (kinds.format_of("generation", "text"), kinds.format_of("generation", None), kinds.format_of("circuit", None)) == (1, 2, 1)
    assert kinds.label("generation", "text") == kinds.label("generation", None) == "Generation"
    assert kinds.label("sae_compare", "layers") == "SAE comparison · Layers" and kinds.label("probe_steer", None) == "Probe steering"

    # Every route that charges for one records it: its module calls the store with the kind's name
    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sources = ""
    for name in ("api/probes.py", "api/geometry.py", "api/attribution.py", "api/diff.py", "api/patching.py", "api/circuits.py", "api/sae.py",
                 "api/main.py", "services/circuit_graphs.py", "services/runs/store.py"):
        with open(os.path.join(backend, name)) as f:
            sources += f.read()
    for kind in kinds.KINDS:
        assert re.search(rf'"{kind}"', sources), f"no route records a {kind} run"

    # A request's fields that hold the user's text, in lists too; a record keeps none of them
    request = {"model": "nano", "datasets": [{"rows": [{"text": "secret", "label": 1}], "name": "Mine"}, {"builtin_id": "truth", "rows": None}]}
    assert [holder["name"] for holder, key in kinds.text_fields("probe_generalize", request)] == ["Mine"]
    assert kinds.record_inputs("probe_generalize", request) == {"model": "nano", "datasets": [{"rows": None, "name": "Mine"}, {"builtin_id": "truth", "rows": None}]}
    assert kinds.record_inputs("probe_steer", {"prompt": "secret", "probe": {"layer": 2, "weights": [0.1]}, "alphas": [2]}) == {
        "prompt": None, "probe": {"layer": 2, "weights": None}, "alphas": [2]}
    summary = kinds.describe("continuation", None, {"effect_summary": {"token_changes": 3}, "patches_applied": [1, 2]}, {"model": "nano", "target_prompt": "secret words"})[2]
    assert summary["line"] == "“secret words” · 2 patches · 3 tokens changed"
    assert kinds.record_summary("continuation", summary) == {"patches": 2, "token_changes": 3, "line": "2 patches · 3 tokens changed"}


# The assistant's runs

def test_an_assistant_follow_up_is_kept_with_its_run_and_named_on_its_chip(labs):
    from core.assistant.loop import _finish_chip, kept_run
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    app = labs
    _, sweep = _run(app, "attribution")
    ctx = ToolContext(app.users[0])
    outcome = asyncio.run(assistant_runs.run("verify_attribution", ctx, {"run_id": sweep["run_id"], "cells": "top", "count": 2, "layers": [], "pair": 0}))
    assert not outcome.error, outcome.content
    child = outcome.result["data"]["response"]
    assert child["stored"]["kept"] and _row(app, child["run_id"]).parent_id == _row(app, sweep["run_id"]).id, "kept under the sweep it verified"

    # Its chip names the stored run and its page, so it opens after a reload and on a later day
    events = []
    chip = _finish_chip({"id": "toolu_1", "name": "verify_attribution", "kind": "run", "chip": "Verify"}, outcome, events.append)
    assert (chip["run_id"], chip["run_page"]) == (child["run_id"], "attribution") and events[0]["run_id"] == child["run_id"]
    assert kept_run({"page": "probes", "data": {"run": {"run_id": "sweep-1", "stored": {"kept": False, "reason": "error"}}}}) is None
    assert kept_run({"page": "generate", "data": {"activation_id": "a", "run_id": "a", "stored": {"kept": True, "run_id": "a"}}}) == {"id": "a", "page": "generate"}
    assert kept_run({"page": "circuits", "data": {"job": {"job_id": "circuit_1", "graph": "stored"}}}) == {"id": "circuit_1", "page": "circuits"}
    assert kept_run({"page": "circuits", "data": {"job": {"job_id": "circuit_1", "graph": "volume"}}}) is None
    assert kept_run({"page": None, "labels": "ozera:nano:2", "data": None}) is None and kept_run(None) is None


def test_every_kind_opens_on_its_page():
    """The frontend's lib/runs.ts has an opener for every kind the store holds (and each of its views), and a path for its page."""
    from services.runs import kinds

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "frontend", "src", "lib", "runs.ts")
    if not os.path.exists(path):
        pytest.skip("needs the frontend next to the backend")
    with open(path) as f:
        source = f.read()
    openers = source[source.index("export const OPENERS"):]
    openers = openers[: openers.index("\n}\n")]
    assert set(re.findall(r"^  ([a-z_]+): \(read, loaders(?:, focus(?:, root)?)?\) =>", openers, re.M)) == set(kinds.KINDS)
    for kind in kinds.KINDS.values():
        for view in kind.views:
            assert f"read.run.view === '{view}'" in openers, f"no opener for a {kind.id} run's {view} view"
    pages = source[source.index("export const RUN_PAGES"):]
    assert set(re.findall(r"^  ([a-z]+): \{ path: '/", pages[: pages.index("\n}\n")], re.M)) == {k.page for k in kinds.KINDS.values()}


# Whose store it is: a backend with another store than the database's runs are in removes, settles and moves nothing

def _as_development(app) -> None:
    """A backend that isn't production and wasn't told its store is the database's own (backend/.env as it is)."""
    app.monkeypatch.delenv("RUNS_MAINTENANCE", raising=False)
    app.monkeypatch.setenv("APP_ENV", "development")


def test_only_the_backend_whose_store_is_the_databases_is_authoritative(app):
    from services import blobstore

    assert blobstore.authoritative(), "the tests say so outright: their database, store and volume are their own"
    _as_development(app)
    # Whatever store a development backend has: the default local folder, or a test prefix of the bucket
    for store_env in ({}, {"BLOB_STORE": "local"}, {"BLOB_STORE": "s3", "BLOB_S3_PREFIX": "phase4-test/ui"}):
        for key, value in store_env.items():
            app.monkeypatch.setenv(key, value)
        assert blobstore.authoritative() is False, store_env
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    assert blobstore.authoritative() is True, "said outright"
    app.monkeypatch.delenv("RUNS_MAINTENANCE")
    app.monkeypatch.setenv("APP_ENV", "production")
    assert blobstore.authoritative() is True
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "off")
    assert blobstore.authoritative() is False, "and turned off anywhere"


def test_a_development_backend_moves_no_graph_off_the_volume(labs):
    from models.database import Run
    from services import circuit_graphs, circuit_jobs

    app = labs
    _as_development(app)
    old = "circuit_20261120120000_0000000a"
    graph = _old_job(app, old, "A graph from before is")
    made = _post(app, "/circuits/jobs", {"model": "gemma-3-270m", "prompt": "The capital of France is"})["job_id"]

    # Both paths: a job settling through its route, and the reconciler
    settled = app.client.get(f"/circuits/jobs/{made}").json()
    assert (settled["status"], settled["graph"]) == ("completed", "volume")
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert asyncio.run(circuit_graphs.move(app.db, old)) == "volume" and asyncio.run(circuit_graphs.move_pending(app.db)) == 0

    assert app.volume.removed == [] and {_graph_file(old), _graph_file(made)} <= set(app.volume.files), "nothing left the volume"
    assert app.db.query(Run).count() == 0 and not app.blobs.objects, "no run row, nothing written to this backend's store"
    assert not _job(app, old).graph_moved and not _job(app, made).graph_moved
    # The graphs still open, read from the volume
    assert app.client.get(f"/circuits/jobs/{old}/graph").json() == graph
    assert app.client.get(f"/circuits/jobs/{made}/graph").status_code == 200
    assert {j["job_id"]: j["graph"] for j in app.client.get("/circuits/jobs").json()["jobs"]} == {made: "volume", old: "volume"}

    # On the backend whose store it is: moved, as before
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    asyncio.run(circuit_jobs.reconcile_circuit_jobs())
    assert not app.volume.files and len(app.volume.removed) == 2
    assert _row(app, old).pinned and not _row(app, made).pinned and _job(app, old).graph_moved and _job(app, made).graph_moved
    assert app.client.get(f"/circuits/jobs/{old}/graph").json() == graph


def test_a_development_backend_leaves_storage_maintenance_alone(app):
    import dataclasses

    import api.streaming as streaming
    from models.database import MaintenanceTask, Run
    from services import maintenance
    from services.runs import store

    user_id = app.users[0]
    app.monkeypatch.setattr(store, "INLINE_MAX_BYTES", 0)
    # What production holds: a run past its time, a deletion that was marked, and a stream whose backend died
    _, due = _run(app, "diff-patch")
    _, doomed = _run(app, "diff-patch")
    app.db.query(Run).filter(Run.public_id == due["run_id"]).update({"expires_at": datetime.utcnow() - timedelta(minutes=5)})
    app.db.commit()
    assert store._mark(app.db, _row(app, doomed["run_id"]).id, "deleting", store.REMOVABLE)
    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", "Once upon a time", 2000)
    app.db.query(Run).filter(Run.id == hold_id).update({"expires_at": datetime.utcnow() - timedelta(minutes=5)})
    app.db.commit()
    balance, objects = _balance(app), dict(app.blobs.objects)
    assert len(objects) == 2

    ran = []

    async def reconcile():
        ran.append("jobs")

    def due_now(task):
        # Due at once; the job reconcilers stood in for (they reach Modal)
        return dataclasses.replace(task, every=0, **({"run": reconcile} if task.name == "jobs" else {}))

    _as_development(app)
    results = {task.name: asyncio.run(maintenance.run_task(due_now(task))) for task in maintenance.TASKS}
    assert results == {"recover": False, "finish": False, "expire": False, "jobs": True, "recount": False, "audit": False, "collect": False, "accounts": False}
    assert ran == ["jobs"], "jobs are settled by every backend, as before there were stored runs"
    app.db.expire_all()
    assert {t.name for t in app.db.query(MaintenanceTask)} == {"jobs"}, "it takes no lease on storage work either"
    assert _balance(app) == balance and _row(app, hold_id).status == "pending", "the stream is production's to settle"
    assert _row(app, due["run_id"]).status == "stored" and _row(app, doomed["run_id"]).status == "deleting"
    assert app.blobs.objects == objects

    # The backend whose store it is does all of it
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    results = {task.name: asyncio.run(maintenance.run_task(due_now(task))) for task in maintenance.TASKS}
    assert all(results.values()), results
    assert _balance(app) == balance + Decimal(str(charged)) and _row(app, hold_id).status == "failed", "no outcome was recorded: refunded"
    assert _row(app, due["run_id"]).status == "expired" and _row(app, doomed["run_id"]) is None and not app.blobs.objects


def test_the_audit_marks_nothing_lost_when_most_runs_look_lost(app):
    from services import maintenance
    from services.runs import store

    app.monkeypatch.setattr(store, "INLINE_MAX_BYTES", 0)
    runs = [_run(app, "diff-patch")[1]["run_id"] for _ in range(12)]
    tomorrow = datetime.utcnow() + timedelta(days=1, minutes=1)
    # One run's object is gone: that run is lost
    del app.blobs.objects[_row(app, runs[0]).parts["result"]["key"]]
    assert asyncio.run(maintenance.audit(tomorrow))["lost"] == 1 and _row(app, runs[0]).status == "lost"
    # Every run's object is gone: this backend is reading another bucket or prefix than the runs are in
    app.blobs.objects.clear()
    assert asyncio.run(maintenance.audit(tomorrow))["lost"] == 0
    assert all(_row(app, run_id).status == "stored" for run_id in runs[1:]), "none is marked: a person looks first"
