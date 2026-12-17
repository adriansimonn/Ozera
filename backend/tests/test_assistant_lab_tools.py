"""
The assistant's lab tools: sweeps and geometry runs read by their run_id (services/runs/), a
sweep's probe saved as the Probe Lab's Save button saves it, two kept runs compared, the user's
own rows and concepts, steering a kept run's concept, and estimate pricing a run from its own
input. Run from backend/: python -m pytest tests/test_assistant_lab_tools.py
"""

import asyncio
import base64
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant.loop import RunQuote, ToolOutcome  # noqa: E402
from core.assistant.pages import check_labels, check_rows  # noqa: E402
from services.assistant_tools import ToolContext  # noqa: E402
from services.runs import cache as run_cache  # noqa: E402
from services.runs import store as run_store  # noqa: E402

USER = SimpleNamespace(id=7)


def _keep(user_id: int, kind: str, run: dict, **inputs) -> str:
    """A run held in memory under a run_id, as the store holds one it couldn't keep (the tools read it the same way)."""
    return run_store.keep_in_memory(user_id, kind, run, inputs)


@pytest.fixture()
def runs_db():
    """An empty database for the store to look runs up in."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from models.database import Base

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False)()
    yield db
    db.close()


def _wire(array: np.ndarray) -> dict:
    array = np.ascontiguousarray(array, dtype=np.float32)
    return {"encoding": "base64_float32", "values": base64.b64encode(array.tobytes()).decode(), "shape": list(array.shape)}


# Kept runs

def test_runs_in_memory_are_per_user_and_kind(monkeypatch, runs_db):
    first = _keep(1, "sweep", {"n": 1}, test_fraction=0.3)
    assert first.startswith("sweep-")
    held = asyncio.run(run_store.load(runs_db, 1, first, kind="sweep"))
    assert (held.doc, held.inputs, held.kept) == ({"n": 1}, {"test_fraction": 0.3}, False)
    for user_id, kind in ((2, "sweep"), (1, "geometry")):
        with pytest.raises(run_store.RunNotFound):
            asyncio.run(run_store.load(runs_db, user_id, first, kind=kind))
    # A run that is only in memory is forgotten after its time
    import time

    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + run_cache.UNKEPT_SECONDS + 1)
    with pytest.raises(run_store.RunNotFound):
        asyncio.run(run_store.load(runs_db, 1, first))


# Rows and labels

def test_rows_are_checked():
    rows = [{"text": f"t{i}", "label": i % 2} for i in range(20)]
    checked, problem = check_rows(rows)
    assert problem is None and len(checked) == 20
    assert check_rows(rows[:19])[1].startswith("Each label needs at least 10")
    assert check_rows([*rows, {"text": "x", "label": 2}])[1] == "Row 21's label is 0 or 1"
    assert check_rows([*rows, {"text": " ", "label": 0}])[1] == "Row 21 needs a text"
    assert check_rows("not json")[1]
    assert check_labels("false, true") == (["false", "true"], None)
    assert check_labels(["a"])[1]


def test_dataset_specs():
    from services.assistant_runs import _dataset_size, _dataset_spec

    rows = [{"text": f"text {i}", "label": i % 2} for i in range(20)]
    spec = _dataset_spec({"dataset": "", "rows": rows, "label_names": ["no", "yes"], "dataset_name": " My  set "})
    assert spec.builtin_id is None and len(spec.rows) == 20 and spec.label_names == ["no", "yes"] and spec.name == "My set"
    assert _dataset_size(spec) == (20, sum(len(r["text"]) for r in rows), "My set")
    with pytest.raises(HTTPException) as e:
        _dataset_spec({"dataset": "truth", "rows": rows})
    assert "not both" in e.value.detail
    with pytest.raises(HTTPException):
        _dataset_spec({"dataset": "", "rows": []})
    assert _dataset_spec({"dataset": "", "rows": []}, required=False) is None


# Saving a sweep's probe

def _sweep(positions: int = 3, d: int = 4) -> tuple[dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    logreg, means = rng.normal(size=(positions, d)), rng.normal(size=(positions, d))
    metrics = {k: [0.5 + 0.1 * p for p in range(positions)] for k in ("test_auroc", "control_test_auroc", "score_std", "score_mean")}

    def method(weights):
        return {"weights": _wire(weights), "biases": [0.1 * p for p in range(positions)], "metrics": metrics}

    run = {
        "model": "nano", "num_layers": positions - 1, "chat_template": False, "read_span": "text", "seed": 3,
        "dataset": {"name": "Truth", "builtin_id": "truth", "label_names": ["false", "true"], "n_train": 8, "n_test": 2,
                    "n_ood": 0, "ood_name": None},
        "poolings": {"mean": {"methods": {"logreg": {**method(logreg), "l2": [1.0] * positions}, "diff_means": method(means)},
                              "act_norms": [2.0] * positions}},
    }
    return run, logreg, means


def test_a_sweeps_probe_is_saved_as_the_page_saves_it(runs_db):
    from services.assistant_runs import _save_request

    def _save_request_of(user, args):
        return asyncio.run(_save_request(runs_db, user, args))

    run, logreg, means = _sweep()
    run_id = _keep(USER.id, "sweep", run, test_fraction=0.3)
    body = _save_request_of(USER, {"run_id": run_id, "layer": 2, "pooling": "mean", "method": "logreg", "name": ""})
    assert body.layer == 1, "the decoder layer is the sweep position minus 1"
    assert np.allclose(body.weights, logreg[2], atol=1e-6)
    expected_gap = float(logreg[2] @ means[2] / np.linalg.norm(logreg[2]))
    assert body.normalization["class_gap"] == pytest.approx(expected_gap, rel=1e-5)
    assert body.name == "Truth · position 2 (L1) mean LR"
    assert body.metrics["test_auroc"] == pytest.approx(0.7) and body.metrics["embedding_test_auroc"] == pytest.approx(0.5)
    assert body.dataset["seed"] == 3 and body.dataset["test_fraction"] == 0.3
    with pytest.raises(HTTPException) as e:
        _save_request_of(USER, {"run_id": run_id, "layer": 0, "pooling": "mean", "method": "logreg", "name": ""})
    assert e.value.status_code == 400, "the embeddings can't be saved"
    with pytest.raises(HTTPException) as e:
        _save_request_of(SimpleNamespace(id=8), {"run_id": run_id, "layer": 1, "pooling": "mean", "method": "logreg", "name": ""})
    assert e.value.status_code == 404, "another user's sweep"


# Geometry: comparing and steering kept runs

def _geometry_run(values: list[str], structure: str = "cyclic", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "model": "nano", "num_layers": 2, "read": "value_last", "chat_template": False, "seed": 0,
        "concept": {"builtin_id": None, "name": "Seasons", "structure": structure, "values": values,
                    "templates": ["It is {x}.", "We met in {x}.", "Back in {x}.", "During {x} it rained."],
                    "eval_templates": ["After {x} comes"], "positions": None, "groups": None, "helix_periods": []},
        "means": _wire(rng.normal(size=(3, len(values), 4))),
    }


VALUES = ["spring", "summer", "autumn", "winter", "monsoon"]


def test_two_kept_runs_are_compared(runs_db):
    from services.assistant_tools import compare_geometry

    a = _keep(USER.id, "geometry", _geometry_run(VALUES))
    ctx = ToolContext(USER.id)
    out = asyncio.run(compare_geometry(runs_db, USER, ctx, {"run_id": a, "layer": 2, "other_run_id": a, "dims": 0}))
    assert not out.error
    assert out.content["best_aligned"]["position"] == 2 and out.content["best_aligned"]["r2"] == pytest.approx(1.0, abs=1e-3)
    assert len(out.content["by_position"]["r2"]) == 3 and len(out.content["by_position"]["shuffled_max_cka"]) == 3
    assert out.result["page"] == "geometry" and out.result["data"]["other_run_id"] == a
    other = _keep(USER.id, "geometry", _geometry_run(["a", "b", "c", "d", "e"], seed=1))
    assert asyncio.run(compare_geometry(runs_db, USER, ctx, {"run_id": a, "layer": 1, "other_run_id": other, "dims": 0})).error
    missing = asyncio.run(compare_geometry(runs_db, USER, ctx, {"run_id": "geometry-0", "layer": 1, "other_run_id": a, "dims": 0}))
    assert missing.error and "No stored Geometry Lab run" in missing.content["error"]


def test_a_kept_runs_concept_is_steered(runs_db):
    from services import assistant_runs

    def _geometry_steer_request(user, args):
        return asyncio.run(assistant_runs._geometry_steer_request(runs_db, user, args))

    run_id = _keep(USER.id, "geometry", _geometry_run(VALUES))
    args = {"run_id": run_id, "layer": 1, "dims": 3, "source": "Summer", "target": "winter", "steps": 8, "eval_template": ""}
    _, _, body = _geometry_steer_request(USER, args)
    assert (body.source, body.target, body.position, body.steps) == (1, 3, 1, 8)
    assert body.eval_template == "After {x} comes", "the concept's first eval prompt by default"
    assert body.concept.custom is not None and body.concept.custom.values == VALUES
    with pytest.raises(HTTPException):
        _geometry_steer_request(USER, {**args, "source": "never"})
    categorical = _keep(USER.id, "geometry", _geometry_run(VALUES, "categorical"))
    with pytest.raises(HTTPException) as e:
        _geometry_steer_request(USER, {**args, "run_id": categorical})
    assert "categorical" in e.value.detail


def test_custom_concepts_are_checked_before_pricing():
    from api.geometry import _concept
    from services.assistant_runs import _concept_spec

    custom = {"name": "Seasons", "structure": "cyclic", "values": VALUES, "groups": [],
              "templates": ["It is {x}.", "We met in {x}.", "Back in {x}.", "During {x} it rained."], "eval_templates": []}
    spec = _concept_spec({"concept": "", "custom": custom})
    assert spec.custom.values == VALUES and spec.custom.groups is None
    concept, builtin = _concept(spec)
    assert builtin is None and concept["values"] == VALUES
    with pytest.raises(HTTPException):
        _concept(_concept_spec({"concept": "", "custom": {**custom, "values": VALUES[:4]}}))
    with pytest.raises(HTTPException):
        _concept_spec({"concept": "", "custom": {**custom, "groups": ["a"]}})
    with pytest.raises(HTTPException):
        _concept_spec({"concept": "days", "custom": custom})


def test_atlas_corpora_match():
    from core.assistant.tools import ATLAS_CORPORA
    from core.geometry.atlas import CORPORA

    assert set(ATLAS_CORPORA) == set(CORPORA)


# Estimates: a run's own quote

def test_estimate_prices_a_run_from_its_input(monkeypatch):
    import json

    from services import assistant_runs
    from services.assistant_tools import estimate

    seen = {}

    async def fake_quote(name, ctx, args):
        seen.update(name=name, args=args)
        return RunQuote("Concept geometry", [["Model", "Ozera Nano"]], 0.0123, hold=0.05, note="n")

    monkeypatch.setattr(assistant_runs, "quote", fake_quote)
    from services import assistant_tools

    balance = {"usd": 10.0}
    monkeypatch.setattr(assistant_tools, "_available", lambda db, user: balance["usd"])
    ctx = ToolContext(USER.id)
    good = {"model": "nano", "concept": "", "custom": {"name": "S", "structure": "cyclic", "values": VALUES, "groups": [],
                                                      "templates": ["{x}"] * 4, "eval_templates": []},
            "read": "value_last", "chat_template": False, "seed": 0}
    def price(*runs):
        return asyncio.run(estimate(None, USER, ctx, {"runs": [{"action": action, "input": given} for action, given in runs]}))

    out = price(("run_geometry", good))
    assert not out.error and seen["name"] == "run_geometry" and seen["args"] == good
    first = out.content["estimates"][0]
    assert "over_balance" not in first
    # A run the balance doesn't cover says so (what it needs is its hold)
    balance["usd"] = 0.04
    assert price(("run_geometry", good)).content["estimates"][0]["over_balance"].startswith("It needs $0.05 and the balance is $0.04")
    balance["usd"] = 10.0
    assert first["estimate_usd"] == 0.0123 and first["hold_usd"] == 0.05 and first["details"] == {"Model": "Ozera Nano"}
    assert "total_usd" not in out.content and "defaults_used" not in first
    # Fields left out are priced as the page starts out, and the result says which
    partial = price(("run_geometry", {"model": "nano", "concept": "days"}))
    assert not partial.error and seen["args"]["read"] == "value_last" and seen["args"]["seed"] == 0
    assert partial.content["estimates"][0]["defaults_used"] == {"read": "value_last"}
    # Several runs come back with their total; one that can't be priced doesn't fail the others
    both = price(("run_geometry", good), ("list_models", {}), ("run_geometry", good))
    assert not both.error and both.content["total_usd"] == pytest.approx(0.0246)
    assert both.content["estimates"][1]["error"] == "list_models isn't a run tool"
    assert asyncio.run(estimate(None, USER, ctx, {"runs": []})).error
    assert price(("run_geometry", {"model": 3})).content["error"] == "model must be text"

    async def failing_quote(name, ctx, args):
        return ToolOutcome({"error": "Unknown built-in concept"}, error=True)

    monkeypatch.setattr(assistant_runs, "quote", failing_quote)
    failed = price(("run_geometry", good))
    assert failed.error and failed.chip == "Estimate · 1 runs" and failed.content["error"] == "Unknown built-in concept"


# The Probe Lab's runs end to end: quoted, run (on a fake GPU worker) and charged, on a database

class _Remote:
    def __init__(self, fn):
        self.aio = fn


class _Method:
    def __init__(self, fn):
        self.remote = _Remote(fn)


class _FakeWorker:
    """The inference worker's probe methods, returning results of the shapes the real ones do."""

    def __init__(self):
        self.score_probe = _Method(self._score)
        self.steer_probe = _Method(self._steer)
        self.ablate_probe = _Method(self._ablate)
        self.generalize_probes = _Method(self._generalize)

    async def _score(self, texts, **kwargs):
        return [{"tokens": ["a", " b", " c"], "scores": [0.2, -1.5, 0.9], "span": [0, 3], "score": 0.4} for _ in texts]

    async def _steer(self, alphas, ablate, **kwargs):
        def gen(kind, alpha):
            return {"kind": kind, "alpha": alpha, "text": f"{kind} {alpha}", "generated_tokens": 5, "perplexity": 12.0,
                    "probe_score": alpha or 0.0, "scored": None, "first_divergence": None if kind == "baseline" else 1,
                    "tokens_changed": 0 if kind == "baseline" else 3}
        generations = [gen("baseline", 0.0)] + [gen("steer", a) for a in alphas] + ([gen("ablate", None)] if ablate else [])
        controls = [{**{k: v for k, v in gen("control", a).items() if k not in ("kind", "scored")}, "probe_score": a / 10, "control": c}
                    for c in range(kwargs.get("controls", 0)) for a in alphas]
        return {"prompt_tokens": 3, "generations": generations, "controls": controls}

    async def _ablate(self, texts, **kwargs):
        curve = [0.5, 0.7, 0.9, 0.8, 0.8, 0.7, 0.7]
        return {"num_layers": 6, "hidden_dim": 192, "total_tokens": 10 * len(texts), "compared_tokens": 8 * len(texts),
                "curves": {k: curve for k in ("clean", "probe_frozen", "probe_retrained", "control_frozen", "control_retrained")},
                "behaviour": {"probe": {"kl": 0.2, "top1_agreement": 0.8, "energy_fraction": 0.05},
                              "control": {"kl": 0.01, "top1_agreement": 0.99, "energy_fraction": 0.05, "kl_range": [0.0, 0.02]}}}

    async def _generalize(self, datasets, transfer_model_id, **kwargs):
        n = len(datasets) * (2 if transfer_model_id else 1)
        matrix = [[[0.5 + 0.05 * p if i == j else 0.55 for p in range(7)] for j in range(n)] for i in range(n)]
        return {"num_layers": 6, "hidden_dim": 192, "auroc": {"logreg": matrix, "diff_means": matrix},
                "acc": {"logreg": matrix, "diff_means": matrix}, "total_tokens": 1000}


@pytest.fixture()
def lab_db(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    import api.probes
    from models.database import Base, CreditBalance, User
    from services import assistant_runs, credit_service

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    monkeypatch.setattr(assistant_runs, "SessionLocal", Session)
    # SQLite has no row locks (Postgres's FOR UPDATE and lock_timeout)
    monkeypatch.setattr(credit_service, "get_credit_balance_for_update",
                        lambda db, user_id: db.query(CreditBalance).filter(CreditBalance.user_id == user_id).first())
    monkeypatch.setattr(api.probes, "_get_inference_worker", lambda model_id: _FakeWorker)
    db = Session()
    user = User(email="labs@example.com", is_active=True)
    db.add(user)
    db.commit()
    db.add(CreditBalance(user_id=user.id, balance_usd=10, reserved_usd=0))
    db.commit()
    yield user.id
    db.close()


def _quote_and_run(name: str, user_id: int, args: dict) -> tuple[RunQuote, ToolOutcome]:
    from services import assistant_runs

    ctx = ToolContext(user_id)
    quoted = asyncio.run(assistant_runs.quote(name, ctx, args))
    assert isinstance(quoted, RunQuote), getattr(quoted, "content", quoted)
    outcome = asyncio.run(assistant_runs.run(name, ctx, args))
    assert not outcome.error, outcome.content
    return quoted, outcome


def test_probe_runs_end_to_end(lab_db):
    user_id = lab_db
    run, _, _ = _sweep(positions=7, d=192)
    run["model"], run["num_layers"] = "nano", 6
    # The class means apart along the probe's direction (a positive class gap, so it can steer)
    methods = run["poolings"]["mean"]["methods"]
    methods["diff_means"]["weights"] = methods["logreg"]["weights"]
    run_id = _keep(user_id, "sweep", run, test_fraction=0.2)

    quoted, saved = _quote_and_run("save_probe", user_id, {"run_id": run_id, "layer": 3, "pooling": "mean", "method": "logreg", "name": "Mine"})
    assert quoted.estimate == 0.0 and saved.charged == 0.0
    probe_id = saved.content["probe_id"]
    assert saved.content["layer"] == 2 and saved.result["data"]["probe"]["id"] == probe_id

    _, scored = _quote_and_run("score_probe", user_id, {"probe_id": probe_id, "texts": ["It is true.", "It is false."]})
    assert scored.charged > 0 and scored.content["texts"][0]["reads_as"] == "true"
    assert scored.content["texts"][0]["strongest_tokens"][0]["token"] == " b"
    assert scored.result["data"]["labels"] == ["false", "true"]

    args = {"probe_id": probe_id, "prompt": "The sky is", "alphas": [-2, 0, 2], "ablate": True, "controls": 2, "generated_only": False,
            "max_tokens": 10, "temperature": 0}
    quoted, steered = _quote_and_run("steer_probe", user_id, args)
    assert "+2" in dict(quoted.details)["Strengths"] and steered.charged > 0
    assert [g["kind"] for g in steered.content["generations"]] == ["steer", "baseline", "steer", "ablate"]
    # The probe's direction moved its score by ±2, the two control directions by ±0.2: it beats them at both strengths
    against = steered.content["against_controls"]
    assert [c["alpha"] for c in against] == [-2.0, 2.0] and all(c["beats_every_control"] for c in against)
    assert against[1]["probe_score_change"] == 2.0 and against[1]["control_score_changes"] == [0.2, 0.2]
    # Changes are compared the way alpha points: a control that swung the score the other way, however far, isn't ahead
    from services.assistant_runs import _beats_controls

    assert _beats_controls(-293.0, [12144.0, -100.0], -8) and not _beats_controls(-293.0, [-400.0, 5.0], -8)
    assert not _beats_controls(5.0, [1.0], -8) and not _beats_controls(-5.0, [], -8)

    _, ablated = _quote_and_run("ablate_probe", user_id, {"probe_id": probe_id, "dataset": "", "rows": [], "label_names": [],
                                                          "dataset_name": "", "test_fraction": 0, "seed": -1})
    from core.probes.datasets import builtin_datasets

    # The probe's own built-in dataset
    assert ablated.content["dataset"] == builtin_datasets()["truth"]["name"] and ablated.content["behaviour"]["probe"]["kl"] == 0.2
    assert ablated.content["at_probe_position"]["position"] == 3 and ablated.content["at_probe_position"]["clean"] == 0.8
    assert len(ablated.content["test_auroc_by_position"]["probe_retrained"]) == 7, "every position's AUROC, as the tool says"
    assert ablated.content["kl_above_every_control"] and ablated.content["behaviour"]["probe"]["energy_fraction"] == 0.05

    datasets = [{"dataset": d, "part": "main", "rows": [], "label_names": [], "name": ""} for d in ("truth", "negation")]
    _, matrix = _quote_and_run("generalize_probes", user_id, {"model": "nano", "datasets": datasets, "transfer": False,
                                                              "pooling": "mean", "chat_template": False, "test_fraction": 0.3, "seed": 0})
    logreg = matrix.content["by_method"]["logreg"]
    assert logreg["position"] == 6 and logreg["auroc_train_by_test"][0] == [0.8, 0.55]


class _FakeGeometryWorker:
    """The inference worker's geometry steering and SAE methods, with results of the real ones' shapes."""

    def __init__(self):
        self.steer_manifold = _Method(self._steer)
        self.sae_geometry = _Method(self._sae)

    async def _steer(self, concept, steps, source, target_value, **kwargs):
        k, n = len(concept["values"]), steps + 1
        path = [source + (target_value - source) * i / steps for i in range(n)]
        nearest = [round(p) for p in path]

        def method():
            return {"probs": [[0.1] * k] * n, "mass": [0.5] * n, "hellinger": [0.1] * n, "nearest": nearest,
                    "to_target": [0.9 - 0.8 * i / steps for i in range(n)], "top": [[{"token": "x", "prob": 0.3}]] * n,
                    "edit_size": [0.1 * i for i in range(n)]}

        return {
            "num_layers": 6, "prompt": "After summer comes", "edited_tokens": ["After"], "prefix": [], "readable": list(range(k)),
            "tokens": concept["values"], "path": path, "explained": 0.8, "eval_decoding": 0.6,
            "reference": {"probs": [[0.2] * k] * k, "mass": [0.6] * k, "top": [[{"token": "x", "prob": 0.3}]] * k, "nearest_other": [0.4] * k},
            "methods": {"manifold": method(), "linear": method()},
            "plot": {"means": [[0.0, 0.0]] * k, "eval": [[0.0, 0.0]] * k, "curve": [[0.0, 0.0]] * 10, "manifold": [[0.0, 0.0]] * n, "linear": [[0.0, 0.0]] * n},
            "total_tokens": 200, "concept_tokens": 150, "eval_tokens": 50,
        }

    async def _sae(self, concept, **kwargs):
        k = len(concept["values"])
        fit = {"dims": 3, "variance": 0.9, "ceiling": 0.95, "order": [4, 2, 9], "r2": [0.5, 0.8, 0.92], "cos": [0.6, 0.5, 0.4],
               "random": {"mean": [0.1, 0.2, 0.3], "max": [0.2, 0.3, 0.4]}, "cosine_order": [4, 9, 2], "cosine_r2": [0.5, 0.7, 0.9],
               "n90": 3, "spans": 3, "compact": 4, "fields": {"width": 0.3, "coverage": 1.0, "contiguous": 0.8, "coactive": 1.5},
               "verdict": "capture"}
        return {
            "num_layers": 6, "hidden_dim": 192, "sae": {"tokens": 40, "width": 1536, "l0": 30.0, "fvu": 0.2},
            "active_features": 300, "varying_features": 120,
            "features": {"ids": [4, 2, 9], "tuning": _wire(np.zeros((3, k))), "active": _wire(np.zeros((3, k))),
                         "top_example": [0, 1, 2], "top_activation": [1.0, 0.5, 0.2]},
            "fits": [fit, {**fit, "dims": None}], "total_tokens": 200,
        }


def test_geometry_runs_end_to_end(lab_db, monkeypatch):
    import api.geometry

    monkeypatch.setattr(api.geometry, "_get_inference_worker", lambda model_id: _FakeGeometryWorker)
    user_id = lab_db
    run_id = _keep(user_id, "geometry", {**_geometry_run(VALUES), "num_layers": 6})

    args = {"run_id": run_id, "layer": 3, "dims": 3, "source": "summer", "target": "winter", "steps": 4, "eval_template": ""}
    quoted, steered = _quote_and_run("steer_geometry", user_id, args)
    assert dict(quoted.details)["Walk"] == "summer → winter, 4 steps" and steered.charged > 0
    assert steered.content["manifold"]["nearest_value_by_step"] == ["summer", "autumn", "autumn", "autumn", "winter"]
    assert steered.content["manifold"]["reaches_target_at_step"] == 4
    assert steered.result["data"]["run_id"] == run_id

    quoted, read = _quote_and_run("geometry_sae", user_id, {"run_id": run_id, "sae": "ozera:nano:2"})
    assert read.content["fits"][0]["verdict"] == "capture" and read.content["fits"][1]["dims"] == "all"
    assert read.content["density"] == pytest.approx(30 / 1536, abs=1e-4)
    assert read.content["fits"][0]["top_features"][0]["link"].startswith("ozera:feature?sae=ozera:nano:2&n=4")


def test_an_analysis_carries_stored_explanations_with_their_scores(monkeypatch):
    from collections import namedtuple

    from services import assistant_runs, autointerp

    # autointerp.labels gives the label columns only (not whole rows)
    Label = namedtuple("Label", "feature explanation status score detection fuzzing token_detection explainer_model scorer_model")
    rows = [Label(26, "apostrophes in contractions", "scored", 0.71, 0.53, 0.89, 0.6, "claude-sonnet-5-5", "claude-haiku-4-5"),
            Label(31, None, "scored", None, None, None, None, None, None)]

    async def atlas(db, user, model, key, corpus=None):
        return SimpleNamespace(name="An SAE"), SimpleNamespace(directory="atlases/x", corpus="openwebtext")

    monkeypatch.setattr(assistant_runs, "_atlas", atlas)
    monkeypatch.setattr(autointerp, "labels", lambda db, key, features: rows)
    monkeypatch.setattr(autointerp, "control_percentile", lambda db, key, score, explainer, scorer: (64.0, 20))
    labels, corpus = asyncio.run(assistant_runs._analysis_labels(None, USER, "gemma-3-270m", "external:x", [26, 31]))
    assert corpus == "openwebtext" and list(labels) == [26]
    assert labels[26]["score"] == 0.71 and labels[26]["score_pm"] == 0.076 and labels[26]["control_percentile"] == 64.0
    # Detection within ±0.076 of 0.5 with fuzzing well over it: the reading says how to present it
    assert labels[26]["reading"].startswith("Detection is at chance (0.53")


def test_a_run_that_breaks_reports_what_it_was_charged(lab_db, monkeypatch):
    from services import assistant_runs
    from models.database import TransactionType
    from services.credit_service import charge_flat

    async def broken(db, user, ctx, args):
        charge_flat(db, user.id, 0.05, TransactionType.SAE_CHARGE, "SAE analysis")
        raise RuntimeError("after the charge")

    monkeypatch.setitem(assistant_runs.RUNS, "analyze_sae", (assistant_runs.RUNS["analyze_sae"][0], broken))
    outcome = asyncio.run(assistant_runs.run("analyze_sae", ToolContext(lab_db), {}))
    assert outcome.error and outcome.content["error"].startswith("This run failed on Ozera's side")
    assert outcome.content["charged_usd"] == 0.05 and "opened" not in outcome.content
