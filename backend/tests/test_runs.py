"""
Stored runs (services/runs/, api/runs.py, services/maintenance.py; STORAGE_PLAN.md's Phase 1):
each of the four lab kinds kept by its route and read back as the route returned it, over the
inference worker's own methods on the CPU; ownership, expiry, deletion and a store that is
down; the money a restart leaves in flight (an assistant turn's hold, a stream's up-front
charge); the leases the periodic work runs under; and the storage constants' checks.
Run from backend/: python -m pytest tests/test_runs.py

On SQLite by default. With RUNS_TEST_DATABASE_URL set to an empty scratch Postgres database
(never a real one: its tables are dropped and made again for every test), the same tests run
there, with Postgres's own row locks, jsonb and conflict handling.
"""

import asyncio
import gzip
import json
import os
import sys
from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_diff import CUSTOM, _local_worker  # noqa: E402

# The first test user's custom model (a trained nano) holds their model slot: its parameters as float32
MODEL = 49_668_864


@pytest.fixture()
def app(monkeypatch, blobs):
    """
    The real app over SQLite and the memory blob store, with the inference worker's own methods
    on the CPU behind the four lab routes. Yields a namespace: client, db, Session, users, blobs.
    """
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    import api.attribution
    import api.diff
    import api.geometry
    import api.main as main
    import api.probes
    import api.streaming
    from db import get_db
    from middleware.auth_middleware import get_current_user
    from models.database import Base, CreditBalance, JobStatus, TrainingJob, User
    from services import assistant, assistant_runs, assistant_tools, credit_service, maintenance

    postgres = os.getenv("RUNS_TEST_DATABASE_URL")
    if postgres:
        engine = create_engine(postgres)
        Base.metadata.drop_all(engine)
    else:
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    for module in (assistant, assistant_runs, assistant_tools, maintenance, api.streaming):
        monkeypatch.setattr(module, "SessionLocal", Session)
    if not postgres:
        # SQLite has no row locks (Postgres's FOR UPDATE and lock_timeout)
        monkeypatch.setattr(credit_service, "get_credit_balance_for_update",
                            lambda db, user_id: db.query(CreditBalance).filter(CreditBalance.user_id == user_id).first())

    db = Session()
    users = [User(email="runs@example.com", is_active=True), User(email="other@example.com", is_active=True)]
    db.add_all(users)
    db.commit()
    for user in users:
        db.add(CreditBalance(user_id=user.id, balance_usd=10, reserved_usd=0))
    # The first user's custom model: nano trained on their own text (Model Diff's other model)
    db.add(TrainingJob(
        job_id="job-1", user_id=users[0].id, dataset_id="d", model_config="nano", model_name=CUSTOM, epochs=1, batch_size=8,
        learning_rate=1e-3, seq_len=64, status=JobStatus.COMPLETED, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=0,
        completed_at=datetime.utcnow(),
    ))
    db.commit()
    ids = [u.id for u in users]
    # Counted, as when the job completed
    from services.runs import usage as run_usage

    run_usage.sync_model(db, ids[0])
    db.commit()

    worker = _local_worker(ids[0], "job-1")
    for module in (api.probes, api.geometry, api.attribution, api.diff):
        monkeypatch.setattr(module, "_get_inference_worker", lambda model_id: worker)

    current = {"user": ids[0]}

    def override_db():
        session = Session()
        try:
            yield session
        finally:
            session.close()

    def override_user(db=__import__("fastapi").Depends(override_db)):
        return db.get(User, current["user"])

    main.app.dependency_overrides[get_db] = override_db
    main.app.dependency_overrides[get_current_user] = override_user
    monkeypatch.setattr(main.limiter, "enabled", False)
    # Without `with`: the app's lifespan (the periodic work) doesn't start
    client = TestClient(main.app)
    yield SimpleNamespace(client=client, db=db, Session=Session, users=ids, current=current, blobs=blobs, monkeypatch=monkeypatch)
    main.app.dependency_overrides.clear()
    db.close()
    engine.dispose()


def _transactions(app, user_id=None) -> list:
    from models.database import Transaction

    app.db.expire_all()
    return app.db.query(Transaction).filter(Transaction.user_id == (user_id or app.users[0])).order_by(Transaction.id).all()


def _balance(app, user_id=None) -> Decimal:
    from models.database import CreditBalance

    app.db.expire_all()
    return Decimal(str(app.db.query(CreditBalance).filter(CreditBalance.user_id == (user_id or app.users[0])).one().balance_usd))


def _row(app, public_id):
    from models.database import Run

    app.db.expire_all()
    return app.db.query(Run).filter(Run.public_id == public_id).first()


def _read_back(app, run_id: str) -> tuple[dict, dict, dict]:
    """(the run as GET /runs/{id} gives it, its result read part by part, its request with input blobs resolved)."""
    got = app.client.get(f"/runs/{run_id}")
    assert got.status_code == 200, got.text
    run = got.json()
    parts = {}
    for part in run["parts"]:
        assert part["url"] is None, "the memory store signs nothing: parts are read through the backend"
        response = app.client.get(f"/runs/{run_id}/parts/{part['name']}")
        assert response.status_code == 200, response.text
        assert "immutable" in response.headers["cache-control"]
        parts[part["name"]] = response.json()

    def resolve(value):
        if isinstance(value, dict):
            return parts[f"in-{value['$blob']}"] if set(value) == {"$blob"} else {k: resolve(v) for k, v in value.items()}
        return [resolve(v) for v in value] if isinstance(value, list) else value

    return run, parts["result"], resolve(run["inputs"])


# Requests: the user's own rows, concept, pairs and texts, so every kind carries inputs to keep

def _sweep_request() -> dict:
    rows = [
        {"text": f"Statement {i}: the {'glass' if i % 2 else 'stone'} bridge over the river was {'open' if i % 2 else 'closed'} that morning.", "label": i % 2}
        for i in range(60)
    ]
    return {"model": "nano", "dataset": {"rows": rows, "name": "Bridges", "label_names": ["closed", "open"]}, "seed": 3, "test_fraction": 0.25}


def _geometry_request() -> dict:
    return {"model": "nano", "seed": 1, "read": "value_last", "concept": {"custom": {
        "name": "Seasons", "structure": "cyclic", "values": ["spring", "summer", "autumn", "winter", "monsoon"],
        "templates": ["It is {x}.", "We met in {x}.", "Back in {x}.", "During {x} it rained."], "eval_templates": ["After {x} comes"],
    }}}


REQUESTS = {
    "sweep": ("/probes/train", None, _sweep_request),
    "geometry": ("/geometry/run", None, _geometry_request),
    "attribution": ("/attribution/run", None, lambda: {"model": "nano", "pairs": {"task": "ioi", "n": 8, "seed": 0}}),
    "diff-layers": ("/diff/layers", "layers", lambda: {"base": "nano", "other": CUSTOM, "texts": {
        "texts": ["One two three.", "Four five six seven.", "Eight nine.", "Ten eleven twelve thirteen."], "name": "Mine"}}),
    "diff-directions": ("/diff/directions", "directions", lambda: {"base": "nano", "other": CUSTOM, "layer": 3, "seed": 7,
                                                                   "texts": {"sample": "prose", "n": 8, "seed": 0}}),
    "diff-patch": ("/diff/patch", "patch", lambda: {"base": "nano", "other": CUSTOM, "prompt": "The ferry left the harbor a little after six",
                                                    "donor": "base", "kind": "attn"}),
}


def _covers(stored, sent) -> bool:
    """Whether a stored request holds everything that was sent (it also holds the defaults the route filled in)."""
    if isinstance(sent, dict):
        return isinstance(stored, dict) and all(key in stored and _covers(stored[key], value) for key, value in sent.items())
    if isinstance(sent, list):
        return isinstance(stored, list) and len(stored) == len(sent) and all(_covers(a, b) for a, b in zip(stored, sent))
    return stored == sent


def _run(app, name: str) -> tuple[dict, dict]:
    """Run one of REQUESTS through its route; (the request, the route's response)."""
    path, _, build = REQUESTS[name]
    request = build()
    response = app.client.post(path, json=request)
    assert response.status_code == 200, response.text
    return request, response.json()


# Each kind, kept by its route and read back

@pytest.mark.parametrize("name", list(REQUESTS))
def test_a_run_read_back_is_what_its_route_returned(app, name):
    from models.database import Run, StorageUsage

    request, response = _run(app, name)
    kind, view = name.partition("-")[0], REQUESTS[name][1]
    stored = response.pop("stored")
    assert stored["kept"] and stored["run_id"] == response["run_id"] and response["run_id"].startswith(f"{kind}-")
    expires = datetime.fromisoformat(stored["expires_at"].rstrip("Z"))
    assert timedelta(days=29, hours=23) < expires - datetime.utcnow() <= timedelta(days=30)

    run, result, inputs = _read_back(app, response["run_id"])
    assert result == response, "the stored result is the route's response, whole"
    if kind == "attribution":
        assert result["attention"]["patterns"] and len(result["attention"]["patterns"]) == len(result["attention"]["pairs"])
    if view == "layers":
        assert result["token_distance"]["encoding"] == "base64_float32" and result["token_distance"]["values"]

    # Its request, as the route validated it: what the user sent, defaults filled in
    assert _covers(inputs, request), inputs
    assert (run["kind"], run["view"], run["status"], run["saved"]) == (kind, view, "stored", False)
    assert run["page"] == {"sweep": "probes"}.get(kind, kind) and run["title"] and run["summary"]["line"]
    assert run["cost"] == pytest.approx(response["cost"]) and run["bytes"] == stored["bytes"] > 0

    # The model's version is recorded: the custom model's, none for a shared one
    models = {m["role"]: m for m in run["models"]}
    if kind == "diff":
        assert models["other"] == {"role": "other", "id": CUSTOM, "kind": "custom", "version": "job-1", "revision": None}
        assert models["base"]["kind"] == "ozera" and models["base"]["version"] is None
    else:
        assert models["model"] == {"role": "model", "id": "nano", "kind": "ozera", "version": None, "revision": None}

    row = app.db.query(Run).filter(Run.public_id == response["run_id"]).one()
    assert row.user_id == app.users[0] and row.root_id == row.id and row.parent_id is None and row.store == "memory" and row.format == 1
    assert len(json.dumps(row.inputs)) <= 4096 and len(json.dumps(row.summary)) <= 2048
    usage = app.db.get(StorageUsage, app.users[0])
    assert usage.recent_bytes == row.bytes and usage.counted_bytes == MODEL and usage.limit_bytes == 100_000_000

    listed = app.client.get("/runs", params={"page": run["page"]}).json()
    assert listed["total"] == 1 and listed["runs"][0]["id"] == response["run_id"] and listed["usage"]["runs"] == 1
    assert listed["usage"]["bytes"] == row.bytes
    assert app.client.get("/runs", params={"page": "generate"}).json()["total"] == 0


def test_large_inputs_are_stored_once_per_user(app):
    from models.database import RunBlob, RunInputRef

    request, first = _run(app, "sweep")
    _, second = _run(app, "sweep")
    run = app.client.get(f"/runs/{first['run_id']}").json()
    # The uploaded rows are too large for the row: they are a blob, and the row points to it
    marker = run["inputs"]["dataset"]["rows"]
    assert set(marker) == {"$blob"} and run["inputs"]["dataset"]["name"] == "Bridges"
    blob = app.db.query(RunBlob).one()
    assert blob.sha256 == marker["$blob"] and blob.user_id == app.users[0] and blob.key.startswith(f"u/{app.users[0]}/in/{blob.sha256}-")
    assert app.db.query(RunInputRef).count() == 2, "both sweeps refer to the one copy"
    assert sum(key.startswith(f"u/{app.users[0]}/in/") for key in app.blobs.objects) == 1
    assert json.loads(gzip.decompress(app.blobs.objects[blob.key][0])) == [
        {"group": None, **row} for row in request["dataset"]["rows"]
    ]

    # Deleting one run leaves the copy the other still uses; deleting both removes it
    assert app.client.delete(f"/runs/{first['run_id']}").status_code == 200
    assert blob.key in app.blobs.objects and app.db.query(RunInputRef).count() == 1
    assert app.client.delete(f"/runs/{second['run_id']}").status_code == 200
    assert not app.blobs.objects and app.db.query(RunBlob).count() == 0 and app.db.query(RunInputRef).count() == 0


def test_a_small_result_is_kept_in_its_row(app):
    from services.runs import store

    app.monkeypatch.setattr(store, "INLINE_MAX_BYTES", 10_000_000)
    _, response = _run(app, "diff-patch")
    stored = response.pop("stored")
    row = _row(app, response["run_id"])
    assert stored["kept"] and row.result is not None and not row.parts and not app.blobs.objects
    run, result, _ = _read_back(app, response["run_id"])
    assert result == response and [p["name"] for p in run["parts"]] == ["result"]


def test_another_users_run_is_not_found(app):
    _, response = _run(app, "attribution")
    run_id = response["run_id"]
    app.current["user"] = app.users[1]
    assert app.client.get(f"/runs/{run_id}").status_code == 404
    assert app.client.get(f"/runs/{run_id}/parts/result").status_code == 404
    assert app.client.patch(f"/runs/{run_id}", json={"title": "Mine now"}).status_code == 404
    assert app.client.delete(f"/runs/{run_id}").status_code == 404
    assert app.client.post("/runs/delete", json={"ids": [run_id]}).json()["deleted"] == 0
    assert app.client.post("/runs/delete", json={"unsaved": True}).json()["deleted"] == 0
    listed = app.client.get("/runs").json()
    assert (listed["runs"], listed["total"]) == ([], 0)
    assert {k: v for k, v in listed["usage"].items() if k != "lines"} == {
        "runs": 0, "bytes": 0, "recent_bytes": 0, "saved_bytes": 0, "saved_runs": 0, "used_bytes": 0, "limit_bytes": 100_000_000,
        "bytes_per_usd": 50_000_000, "recent_days": 30}
    # And the assistant's tools, as the other user
    from services.assistant_tools import ToolContext, execute

    outcome = asyncio.run(execute("get_run", ToolContext(app.users[1]), {"run_id": run_id}))
    assert outcome.error and outcome.content["kept"] is False

    app.current["user"] = app.users[0]
    assert app.client.get(f"/runs/{run_id}").status_code == 200, "untouched for its owner"
    renamed = app.client.patch(f"/runs/{run_id}", json={"title": "  Indirect   object, first try "})
    assert renamed.status_code == 200 and renamed.json()["title"] == "Indirect object, first try"
    assert app.client.patch(f"/runs/{run_id}", json={}).status_code == 400
    assert app.client.patch(f"/runs/{run_id}", json={"pinned": True}).status_code == 422


def test_an_expired_run_is_gone_with_its_record_and_its_objects(app):
    from models.database import RunBlob, StorageUsage
    from services import maintenance

    _, sweep = _run(app, "sweep")
    _, patch = _run(app, "diff-patch")
    assert len(app.blobs.objects) == 2, "the sweep's result and its rows; the patch's result is small enough for its row"
    later = datetime.utcnow() + timedelta(days=30, minutes=1)
    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=29))) == (0, 0), "not before its 30 days"
    assert asyncio.run(maintenance.expire_runs(later)) == (2, 0)

    assert not app.blobs.objects, "results and input blobs are deleted"
    assert app.db.query(RunBlob).count() == 0 and app.db.get(StorageUsage, app.users[0]).recent_bytes == 0
    for response, kind in ((sweep, "sweep"), (patch, "diff")):
        gone = app.client.get(f"/runs/{response['run_id']}")
        assert gone.status_code == 410 and gone.json()["code"] == "expired"
        assert gone.json()["detail"] == f"Expired {(later - timedelta(minutes=1)).day} {later - timedelta(minutes=1):%b}"
        record = gone.json()["run"]
        assert (record["kind"], record["status"], record["bytes"]) == (kind, "expired", 0) and record["title"] and record["summary"]["line"]
        assert app.client.get(f"/runs/{response['run_id']}/parts/result").status_code == 410
    # The record keeps settings, never the user's rows or prompts
    record = app.client.get(f"/runs/{sweep['run_id']}").json()["run"]
    assert record["inputs"]["seed"] == 3 and record["inputs"]["dataset"]["rows"] is None and record["inputs"]["dataset"]["name"] == "Bridges"
    record = app.client.get(f"/runs/{patch['run_id']}").json()["run"]
    assert record["inputs"]["prompt"] is None and record["inputs"]["donor"] == "base"
    assert "ferry" not in json.dumps(record)
    row = _row(app, sweep["run_id"])
    assert row.status == "expired" and row.result is None and row.parts is None

    listed = app.client.get("/runs").json()
    assert listed["total"] == 2 and {r["status"] for r in listed["runs"]} == {"expired"} and listed["usage"]["runs"] == 0
    # The assistant is told what is left, and that the result is gone
    from services.assistant_tools import ToolContext, execute

    outcome = asyncio.run(execute("get_run", ToolContext(app.users[0]), {"run_id": sweep["run_id"]}))
    assert outcome.error and "expired" in outcome.content["error"] and outcome.content["record"]["title"] == record_title(app, sweep["run_id"])

    # The record is purged 90 days after it expired; a record can also be deleted before that
    assert app.client.delete(f"/runs/{patch['run_id']}").status_code == 200 and _row(app, patch["run_id"]) is None
    assert asyncio.run(maintenance.expire_runs(later + timedelta(days=89))) == (0, 0)
    assert asyncio.run(maintenance.expire_runs(later + timedelta(days=91))) == (0, 1)
    assert _row(app, sweep["run_id"]) is None and app.client.get(f"/runs/{sweep['run_id']}").status_code == 404


def record_title(app, run_id: str) -> str:
    return _row(app, run_id).title


def test_an_expiry_cut_short_is_finished_later(app):
    from services import maintenance
    from services.runs import store

    _, response = _run(app, "attribution")
    row = _row(app, response["run_id"])
    # Marked, then the process died before its objects were removed
    assert store._mark(app.db, row.id, "expiring", ("stored",))
    assert app.blobs.objects and app.client.get(f"/runs/{response['run_id']}").status_code == 410
    assert not store._mark(app.db, row.id, "expiring", ("stored",)), "a second mark matches nothing"
    assert asyncio.run(maintenance.finish_removals()) == 1
    assert not app.blobs.objects and _row(app, response["run_id"]).status == "expired"
    assert asyncio.run(maintenance.finish_removals()) == 0


def test_a_failing_store_returns_the_run_charged_and_unkept(app):
    from services.assistant_tools import ToolContext, execute

    app.blobs.fail_puts = True
    request, response = _run(app, "attribution")
    assert response["stored"] == {"kept": False, "reason": "error"}
    assert response["run_id"].startswith("attribution-") and response["heads"]["values"], "the run is returned whole"
    charges = _transactions(app)
    assert len(charges) == 1 and float(-charges[0].amount_usd) == pytest.approx(response["cost"]), "charged, not refunded"
    assert _row(app, response["run_id"]) is None and not app.blobs.objects
    assert app.client.get(f"/runs/{response['run_id']}").status_code == 404 and app.client.get("/runs").json()["total"] == 0

    # Its run_id still resolves from memory: the assistant reads it, and verifies what it found
    ctx = ToolContext(app.users[0])
    read = asyncio.run(execute("get_run", ctx, {"run_id": response["run_id"]}))
    assert not read.error and read.content["kept"] is False and len(read.content["top_heads"]) == 10
    from services import assistant_runs

    args = {"run_id": response["run_id"], "cells": "top", "count": 4, "layers": [], "pair": 0}
    verified = asyncio.run(assistant_runs.run("verify_attribution", ctx, args))
    assert not verified.error and verified.content["cells_patched"] == 4

    # The store is back: the next run is kept
    app.blobs.fail_puts = False
    assert _run(app, "attribution")[1]["stored"]["kept"]


def test_a_result_over_what_its_charge_pays_to_write_is_not_kept(app):
    from services.runs import store

    app.monkeypatch.setattr(store, "BACKEND_WRITE_BYTES_PER_USD", 1000)
    _, response = _run(app, "attribution")
    assert response["stored"] == {"kept": False, "reason": "too_large"} and not app.blobs.objects
    assert len(_transactions(app)) == 1 and _row(app, response["run_id"]) is None


def test_reading_back_starts_no_gpu_and_adds_no_transaction(app):
    import api.attribution
    import api.diff
    import api.geometry
    import api.probes
    from services import assistant_runs
    from services.assistant_tools import ToolContext, execute
    from services.runs import cache

    runs = {name: _run(app, name)[1] for name in REQUESTS}
    before = len(_transactions(app))
    assert before == len(REQUESTS)

    def unreachable(model_id):
        raise AssertionError("a GPU was started")

    for module in (api.probes, api.geometry, api.attribution, api.diff):
        app.monkeypatch.setattr(module, "_get_inference_worker", unreachable)
    # As after a restart: nothing in this process's memory
    cache.clear()
    gets = app.blobs.gets
    ctx = ToolContext(app.users[0])
    for name, response in runs.items():
        _, result, _ = _read_back(app, response["run_id"])
        assert result["run_id"] == response["run_id"]
        read = asyncio.run(execute("get_run", ctx, {"run_id": response["run_id"]}))
        assert not read.error and read.content["kept"] is True and read.content["kept_until"], (name, read.content)
    assert app.blobs.gets > gets, "read from the store, not from memory"

    # The tools that take a run_id build their requests from the stored runs
    probe = asyncio.run(assistant_runs.run("save_probe", ctx, {
        "run_id": runs["sweep"]["run_id"], "layer": 3, "pooling": "mean", "method": "logreg", "name": "Kept"}))
    assert not probe.error and probe.content["probe_id"] and probe.charged == 0.0
    quote = asyncio.run(assistant_runs.quote("verify_attribution", ctx, {
        "run_id": runs["attribution"]["run_id"], "cells": "top", "count": 4, "layers": [], "pair": 0}))
    assert quote.estimate > 0, getattr(quote, "content", quote)
    compared = asyncio.run(execute("compare_geometry", ctx, {
        "run_id": runs["geometry"]["run_id"], "other_run_id": runs["geometry"]["run_id"], "layer": 2, "dims": 0}))
    assert not compared.error and compared.content["best_aligned"]["position"] == 2
    assert len(_transactions(app)) == before, "no transaction for any of it"

    # A second read comes from memory
    gets = app.blobs.gets
    asyncio.run(execute("get_run", ctx, {"run_id": runs["attribution"]["run_id"]}))
    assert app.blobs.gets == gets


def test_deleting_leaves_nothing(app):
    from models.database import Run, RunBlob, RunInputRef, StorageUsage
    from services.runs import cache

    runs = [_run(app, name)[1] for name in ("sweep", "attribution", "diff-layers")]
    assert cache.get(app.users[0], runs[0]["run_id"]) is not None
    assert app.client.delete(f"/runs/{runs[0]['run_id']}").json() == {"status": "deleted", "id": runs[0]["run_id"]}
    assert app.client.get(f"/runs/{runs[0]['run_id']}").status_code == 404
    assert cache.get(app.users[0], runs[0]["run_id"]) is None and app.db.query(RunBlob).count() == 0
    assert app.client.delete(f"/runs/{runs[0]['run_id']}").status_code == 404
    assert app.client.post("/runs/delete", json={}).status_code == 400
    assert app.client.post("/runs/delete", json={"unsaved": True}).json() == {"status": "deleted", "deleted": 2}
    assert not app.blobs.objects and app.db.query(Run).count() == 0 and app.db.query(RunInputRef).count() == 0
    assert app.db.get(StorageUsage, app.users[0]).recent_bytes == 0


def test_reads_through_the_backend_are_metered_by_the_day(app):
    from models.database import StorageUsage
    from services.runs import usage

    _, response = _run(app, "attribution")
    size = _row(app, response["run_id"]).bytes
    assert app.client.get(f"/runs/{response['run_id']}/parts/result").status_code == 200
    assert app.db.get(StorageUsage, app.users[0]).egress_bytes == size
    app.monkeypatch.setattr(usage, "BACKEND_READ_BYTES_PER_DAY", 2 * size)
    assert app.client.get(f"/runs/{response['run_id']}/parts/result").status_code == 200
    over = app.client.get(f"/runs/{response['run_id']}/parts/result")
    assert over.status_code == 429 and over.json()["code"] == "read_limit"
    app.db.expire_all()
    assert app.db.get(StorageUsage, app.users[0]).egress_bytes == 2 * size, "a refused read isn't counted"
    # A new day starts the count again
    assert not usage.charge_read(app.db, app.users[0], size)
    assert usage.charge_read(app.db, app.users[0], size, today=datetime.utcnow().date() + timedelta(days=1))


def test_a_purchase_raises_the_limit_and_a_recount_corrects_drift(app):
    from models.database import StorageUsage
    from services import credit_service, maintenance
    from services.runs import usage

    assert usage.limit_for(0) == 100_000_000 and usage.limit_for(1) == 100_000_000 and usage.limit_for(5) == 250_000_000
    assert usage.limit_for(2000) == 50_000_000_000 and usage.limit_for(5, bonus_bytes=7) == 250_000_007
    credit_service.add_credits(app.db, app.users[0], 20.0, stripe_payment_intent_id="pi_1")
    assert app.db.get(StorageUsage, app.users[0]).limit_bytes == 1_000_000_000
    assert credit_service.add_credits(app.db, app.users[0], 20.0, stripe_payment_intent_id="pi_1") is None, "credited once"
    app.db.expire_all()
    assert app.db.get(StorageUsage, app.users[0]).limit_bytes == 1_000_000_000

    _, response = _run(app, "attribution")
    size = _row(app, response["run_id"]).bytes
    app.db.query(StorageUsage).filter(StorageUsage.user_id == app.users[0]).update({"recent_bytes": 5, "limit_bytes": 1})
    app.db.commit()
    assert asyncio.run(maintenance.recount()) == 1
    app.db.expire_all()
    row = app.db.get(StorageUsage, app.users[0])
    assert (row.recent_bytes, row.limit_bytes) == (size, 1_000_000_000)
    assert asyncio.run(maintenance.recount()) == 0


# The audit: objects against rows

def test_the_audit_reports_an_orphan_then_deletes_it_and_marks_a_missing_run_lost(app):
    from services import maintenance

    _, kept = _run(app, "attribution")
    _, broken = _run(app, "sweep")
    orphan = f"u/{app.users[0]}/r/00000000-0000-0000-0000-000000000000/result.json.gz"
    asyncio.run(app.blobs.put(orphan, b"x", "application/json", "gzip"))
    del app.blobs.objects[_row(app, broken["run_id"]).parts["result"]["key"]]

    # Nothing is judged before it is a day old (the objects: a result, the sweep's rows, the orphan)
    assert asyncio.run(maintenance.audit()) == {"objects": 3, "orphans": 0, "deleted": 0, "lost": 0}
    tomorrow = datetime.utcnow() + timedelta(days=1, minutes=1)
    assert asyncio.run(maintenance.audit(tomorrow)) == {"objects": 3, "orphans": 1, "deleted": 0, "lost": 1}
    assert orphan in app.blobs.objects, "reported first"
    assert len(app.blobs.objects) == 2, "the lost run's rows, which nothing else uses, went with it"
    assert asyncio.run(maintenance.audit(tomorrow + timedelta(days=7))) == {"objects": 2, "orphans": 0, "deleted": 1, "lost": 0}
    assert orphan not in app.blobs.objects and len(app.blobs.objects) == 1

    assert _row(app, broken["run_id"]).status == "lost"
    lost = app.client.get(f"/runs/{broken['run_id']}")
    assert lost.status_code == 410 and lost.json()["code"] == "lost"
    assert app.client.get(f"/runs/{kept['run_id']}/parts/result").status_code == 200, "the run with its object is untouched"


# Leases

def test_a_task_runs_under_one_lease_at_a_time(app):
    from models.database import MaintenanceTask
    from services import maintenance

    ran = []

    async def work():
        ran.append(1)

    task = maintenance.Task("test", every=600, lease=120, delay=0, run=work)
    assert maintenance._acquire(task)
    app.monkeypatch.setattr(maintenance, "HOLDER", "another-replica")
    assert not maintenance._acquire(task), "held by the first"
    assert asyncio.run(maintenance.run_task(task)) is False and not ran
    # The first holder died: its lease runs out, and another replica takes the task
    assert maintenance._acquire(task, datetime.utcnow() + timedelta(seconds=121))
    row = app.db.get(MaintenanceTask, "test")
    assert row.holder == "another-replica" and row.last_ok_at is None
    maintenance._release(task, ok=True)
    assert not maintenance._acquire(task), "not due again yet"
    assert maintenance._acquire(task, datetime.utcnow() + timedelta(seconds=600))
    maintenance._release(task, ok=False)
    assert asyncio.run(maintenance.run_task(dataclass_replace(task, every=0))) is True and ran == [1]

    async def broken():
        raise RuntimeError("boom")

    failing = maintenance.Task("failing", every=600, lease=120, delay=0, run=broken)
    assert asyncio.run(maintenance.run_task(failing)) is False
    assert app.db.get(MaintenanceTask, "failing").last_ok_at is None and maintenance._acquire(failing), "a failed run is due at once"
    assert {t.name for t in maintenance.TASKS} == {"recover", "finish", "expire", "recount", "audit"}


def dataclass_replace(task, **changes):
    import dataclasses

    return dataclasses.replace(task, **changes)


# Money in flight on a restart

def test_a_dead_turns_hold_is_refunded_and_its_chat_freed(app):
    from models.database import AssistantChat, AssistantMessage, TransactionType
    from services import assistant, maintenance
    from services import assistant_billing as billing

    user_id = app.users[0]
    chat = assistant.create_chat(app.db, user_id, "claude-sonnet-5-5")
    assistant.claim_turn(app.db, chat)
    app.db.add(AssistantMessage(chat_id=chat.id, seq=0, turn=1, role="user", content=[], meta={"text": "hello", "status": "running"}))
    app.db.commit()
    with pytest.raises(assistant.ChatBusy):
        assistant.claim_turn(app.db, chat)

    # A call's hold is open on its chat from the commit that charges it, and closed by its settlement
    first = billing.hold(app.db, user_id, 0.20, "Assistant (hold)", chat_id=chat.id)
    app.db.refresh(chat)
    assert chat.open_hold_usd == Decimal("0.2000") and _balance(app) == Decimal("9.8000")
    assert billing.settle(app.db, user_id, first, 0.05, "Assistant (unused hold)") == pytest.approx(0.05)
    app.db.refresh(chat)
    assert chat.open_hold_usd == 0 and _balance(app) == Decimal("9.9500")

    # The next call is in flight when the process dies: its hold is out, the chat says running
    billing.hold(app.db, user_id, 0.30, "Assistant (hold)", chat_id=chat.id)
    assert _balance(app) == Decimal("9.6500")
    now = datetime.utcnow()
    assert maintenance.recover_turns(now + timedelta(seconds=100)) == 0, "its heartbeat is recent: the turn may be alive"
    app.db.refresh(chat)
    assert chat.status == "running"
    assert maintenance.recover_turns(now + timedelta(seconds=121)) == 1, "within two minutes of its last heartbeat"

    app.db.refresh(chat)
    assert (chat.status, chat.open_hold_usd, chat.heartbeat_at) == ("idle", 0, None)
    assert _balance(app) == Decimal("9.9500"), "the hold is back; what the finished call cost stays charged"
    refund = _transactions(app)[-1]
    assert refund.transaction_type == TransactionType.ASSISTANT and refund.amount_usd == Decimal("0.3000") and "interrupted" in refund.description
    turn = assistant.turns(app.db, chat)[-1]
    assert turn["status"] == "error" and "restart" in turn["detail"]["message"]
    assert maintenance.recover_turns(now + timedelta(days=1)) == 0 and _balance(app) == Decimal("9.9500"), "released once"

    # The user's next message frees a dead chat itself, without waiting for the sweeper
    app.db.query(AssistantChat).filter(AssistantChat.id == chat.id).update(
        {"status": "running", "heartbeat_at": now - timedelta(seconds=300), "open_hold_usd": Decimal("0.1000")})
    app.db.commit()
    app.db.refresh(chat)
    assistant.claim_turn(app.db, chat)
    app.db.refresh(chat)
    assert chat.status == "running" and chat.open_hold_usd == 0 and _balance(app) == Decimal("10.0500")
    # Stop reaches a turn wherever it runs, by the chat's row; a dead one is released instead
    assert assistant.stop_turn(app.db, chat) is True
    app.db.refresh(chat)
    assert chat.stop_requested_at is not None and chat.status == "running"
    app.db.query(AssistantChat).filter(AssistantChat.id == chat.id).update({"heartbeat_at": None})
    app.db.commit()
    app.db.refresh(chat)
    assert assistant.stop_turn(app.db, chat) is False
    app.db.refresh(chat)
    assert chat.status == "idle"


def test_a_running_turn_writes_its_heartbeat_and_hears_a_stop_written_on_its_chat(app):
    from core.assistant import models as am
    from services import assistant

    chat = assistant.create_chat(app.db, app.users[0], "claude-sonnet-5-5")
    assistant.claim_turn(app.db, chat)
    app.db.query(type(chat)).filter(type(chat).id == chat.id).update({"heartbeat_at": datetime.utcnow() - timedelta(seconds=90)})
    app.db.commit()
    app.monkeypatch.setattr(am, "TURN_STOP_POLL_SECONDS", 0.01)

    async def turn():
        stop = asyncio.Event()
        beat = asyncio.create_task(assistant._heartbeat(chat.id, stop))
        await asyncio.sleep(0.05)
        app.db.refresh(chat)
        fresh = chat.heartbeat_at
        # Stop arrives on another replica: only the chat's row says so
        app.db.query(type(chat)).filter(type(chat).id == chat.id).update({"stop_requested_at": datetime.utcnow()})
        app.db.commit()
        await asyncio.wait_for(stop.wait(), timeout=2)
        beat.cancel()
        return fresh

    fresh = asyncio.run(turn())
    assert datetime.utcnow() - fresh < timedelta(seconds=5)


def test_a_stream_whose_process_died_is_refunded(app):
    from models.database import Run, TransactionType
    from api.streaming import charge_up_front
    from services import maintenance

    user_id = app.users[0]
    charged, hold_id = charge_up_front(app.db, user_id, "nano", "Once upon a time", 200)
    assert charged > 0 and _balance(app) == Decimal("10") - Decimal(str(charged))
    row = app.db.get(Run, hold_id)
    assert (row.kind, row.status, float(row.hold_usd), row.inputs) == ("generation", "pending", charged, None)
    assert app.client.get("/runs").json()["total"] == 0, "a stream in flight is not a stored run"

    # The process dies here: nothing settles the charge, and nothing pushes the row's time forward
    now = datetime.utcnow()
    assert asyncio.run(maintenance.recover_streams(now + timedelta(seconds=60))) == 0, "it may still be alive"
    assert asyncio.run(maintenance.recover_streams(now + timedelta(seconds=121))) == 1
    assert _balance(app) == Decimal("10")
    refund = _transactions(app)[-1]
    assert refund.transaction_type == TransactionType.INFERENCE_REFUND and float(refund.amount_usd) == pytest.approx(charged)
    assert "interrupted" in refund.description
    app.db.expire_all()
    assert app.db.get(Run, hold_id).status == "failed"
    assert asyncio.run(maintenance.recover_streams(now + timedelta(days=1))) == 0 and _balance(app) == Decimal("10"), "refunded once"
    # Its row goes a day later
    assert asyncio.run(maintenance.expire_runs(now + timedelta(days=1, minutes=5))) == (0, 1)
    app.db.expire_all()
    assert app.db.get(Run, hold_id) is None

    # A balance too short is refused, and nothing is left behind
    from fastapi import HTTPException
    from models.database import CreditBalance

    app.db.query(CreditBalance).filter(CreditBalance.user_id == user_id).update({"balance_usd": 0})
    app.db.commit()
    with pytest.raises(HTTPException) as e:
        charge_up_front(app.db, user_id, "nano", "Once upon a time", 200)
    assert e.value.status_code == 402 and app.db.query(Run).count() == 0


def test_a_stream_that_ends_is_settled_once_and_never_taken_while_alive(app):
    import api.streaming as streaming
    from models.database import Run, TransactionType
    from services import maintenance
    from services.credit_service import calculate_inference_cost
    from services.runs import store

    user_id = app.users[0]
    app.monkeypatch.setattr(store, "STREAM_HEARTBEAT_SECONDS", 0.02)

    async def generation(tokens: int, seen: list):
        yield "Once"
        # Long enough for the stream to push its row's time forward
        await asyncio.sleep(0.2)
        app.db.expire_all()
        seen.append(app.db.get(Run, seen[0]).expires_at)
        yield {"prompt_tokens": 4, "generated_tokens": tokens, "finish_reason": "length"}

    async def stream(hold_id: str, charged: float, chunks) -> list[dict]:
        events = []
        async for event in streaming.billed_generation_stream(chunks, "Once upon a time", user_id, "nano", charged, "gen-1", hold_id=hold_id):
            events.append(json.loads(event.decode()[len("data: "):]))
        return events

    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", "Once upon a time", 2000)
    opened = app.db.get(Run, hold_id).expires_at
    seen = [hold_id]
    events = asyncio.run(stream(hold_id, charged, generation(10, seen)))
    assert seen[1] > opened, "alive: its row's time moved forward"
    actual = calculate_inference_cost(4, 10, model_id="nano")
    assert events[-1]["type"] == "done" and events[-1]["charged_usd"] == pytest.approx(actual, abs=1e-4)
    app.db.expire_all()
    assert app.db.get(Run, hold_id) is None, "settled: the pending row is gone, in the settlement's transaction"
    assert _balance(app) == Decimal("10") - Decimal(str(round(actual, 4)))
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(days=1))) == 0, "nothing left to refund"

    # The sweeper took a stream for dead (its heartbeat stalled), then it ended after all: it is not settled again
    before = _balance(app)
    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", "Once upon a time", 2000)
    app.monkeypatch.setattr(store, "STREAM_HEARTBEAT_SECONDS", 3600)
    assert asyncio.run(maintenance.recover_streams(datetime.utcnow() + timedelta(seconds=121))) == 1 and _balance(app) == before
    events = asyncio.run(stream(hold_id, charged, generation(10, [hold_id])))
    assert events[-1]["type"] == "done" and events[-1]["charged_usd"] == 0
    assert _balance(app) == before
    kinds = [t.transaction_type for t in _transactions(app)]
    assert kinds == [TransactionType.INFERENCE_CHARGE, TransactionType.INFERENCE_REFUND] * 2

    # A stream that fails is refunded by its own error path, and its row removed with it
    async def failing():
        yield "Once"
        raise RuntimeError("the worker went away")

    charged, hold_id = streaming.charge_up_front(app.db, user_id, "nano", "Once upon a time", 200)
    events = asyncio.run(stream(hold_id, charged, failing()))
    assert events[-1]["type"] == "error" and events[-1]["refunded_usd"] == pytest.approx(charged)
    app.db.expire_all()
    assert app.db.get(Run, hold_id) is None and _balance(app) == before


# The pieces underneath

def test_the_cache_keeps_unkept_runs_longest_and_one_users_share(monkeypatch):
    from services.runs import cache

    monkeypatch.setenv("RUN_CACHE_MB", "1")
    mb = 1 << 20

    def entry(user_id, name, size, kept=True):
        return cache.Entry(user_id, name, "sweep", None, {"n": name}, {}, {"id": name}, kept=kept, size=size)

    assert not cache.put(entry(1, "huge", mb // 2)), "a stored copy over a user's quarter isn't held"
    assert cache.put(entry(1, "unkept", mb // 2, kept=False)), "a run that is nowhere else is"
    assert cache.put(entry(1, "a", mb // 8)) and cache.put(entry(2, "b", mb // 8))
    # More of user 1's stored copies than a quarter: their oldest goes, never their unkept run or another user's
    assert cache.put(entry(1, "c", mb // 8)) and cache.put(entry(1, "d", mb // 8))
    assert cache.get(1, "a") is None and cache.get(1, "c") is not None and cache.get(1, "d") is not None
    assert cache.get(1, "unkept") is not None and cache.get(2, "b") is not None
    assert [e.public_id for e in cache.unkept(1)] == ["unkept"] and cache.unkept(2) == []
    # The cache is full of what can't be dropped for a stored copy: the copy isn't held
    assert cache.put(entry(3, "unkept-3", mb // 2 - mb // 8, kept=False))
    assert not cache.put(entry(4, "e", mb // 4)) and cache.get(1, "unkept") is not None and cache.get(3, "unkept-3") is not None
    assert cache.get(2, "b") is None, "stored copies went first"
    # Another unkept run does take the oldest unkept run's place
    assert cache.put(entry(4, "unkept-4", mb // 2, kept=False)) and cache.get(1, "unkept") is None
    cache.drop(4, "unkept-4")
    assert cache.get(4, "unkept-4") is None and cache.stats()["bytes"] == mb // 2 - mb // 8


def test_the_local_store_reads_what_it_wrote(tmp_path):
    from services.blobstore import BlobNotFound
    from services.blobstore.local import LocalBlobStore

    store = LocalBlobStore(tmp_path / "runs")

    async def use():
        assert await store.list("u/") == []
        await store.put("u/1/r/abc/result.json.gz", b"one", "application/json", "gzip")
        await store.put("u/1/in/def-0001.json.gz", b"three", "application/json", "gzip")
        assert await store.get("u/1/r/abc/result.json.gz") == b"one"
        listed = await store.list("u/1/r/")
        assert [(b.key, b.bytes) for b in listed] == [("u/1/r/abc/result.json.gz", 3)]
        assert datetime.utcnow() - listed[0].modified < timedelta(minutes=1)
        assert len(await store.list("u/")) == 2 and store.presign_get("u/1/r/abc/result.json.gz") is None
        await store.delete(["u/1/r/abc/result.json.gz", "u/1/r/never/there"])
        with pytest.raises(BlobNotFound):
            await store.get("u/1/r/abc/result.json.gz")
        assert not (tmp_path / "runs" / "u" / "1" / "r").exists(), "no empty folders are left"
        with pytest.raises(ValueError):
            await store.put("../outside", b"x", "text/plain")

    asyncio.run(use())


def test_a_signed_url_is_handed_out_again_while_it_is_valid(monkeypatch):
    pytest.importorskip("boto3")
    import time

    from services.blobstore import s3

    store = s3.S3BlobStore("https://example.invalid", "bucket", "key-id", "secret")
    first = store.presign_get("u/1/r/abc/result.json.gz")
    assert first.startswith("https://example.invalid/bucket/u/1/r/abc/result.json.gz?") and "X-Amz-Signature=" in first
    assert store.presign_get("u/1/r/abc/result.json.gz") == first, "the same URL, so the browser's cache hits"
    assert store.presign_get("u/1/r/other/result.json.gz") != first
    # Once it has under five minutes left a new one is signed
    signed = []
    sign = store._client.generate_presigned_url
    monkeypatch.setattr(store._client, "generate_presigned_url", lambda *a, **k: signed.append(1) or sign(*a, **k))
    assert store.presign_get("u/1/r/abc/result.json.gz") == first and not signed
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + s3.PRESIGN_SECONDS - s3.PRESIGN_MIN_LEFT_SECONDS + 1)
    assert store.presign_get("u/1/r/abc/result.json.gz") and signed == [1]
    # A writer without credentials must send exactly the headers that were signed
    put = store.presign_put("u/1/r/abc/attn/000.bin", "application/octet-stream", "gzip")
    assert put["headers"] == {"Content-Type": "application/octet-stream", "Content-Encoding": "gzip",
                              "Cache-Control": "private, max-age=31536000, immutable"}
    assert "content-encoding" in put["url"] and "cache-control" in put["url"]
    assert s3.S3BlobStore("https://example.invalid", "bucket", "key-id", "secret", presign=False).presign_get("k") is None
    # Under a prefix of the bucket, when one is set
    under = s3.S3BlobStore("https://example.invalid", "bucket", "key-id", "secret", prefix="/staging/")
    assert under.presign_get("u/1/r/abc/result.json.gz").startswith("https://example.invalid/bucket/staging/u/1/r/abc/result.json.gz?")


def test_the_store_must_be_configured(monkeypatch):
    from services import blobstore

    blobstore.set_blobstore(None)
    monkeypatch.setenv("BLOB_STORE", "s3")
    for name in ("BLOB_S3_ENDPOINT", "BLOB_S3_BUCKET", "BLOB_S3_ACCESS_KEY_ID", "BLOB_S3_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="BLOB_S3_ENDPOINT"):
        blobstore.check_configured()
    monkeypatch.setenv("BLOB_STORE", "floppy")
    with pytest.raises(RuntimeError, match="s3, local or memory"):
        blobstore.check_configured()
    # Unset: a bucket in production, a directory anywhere else, so a development backend never writes to the bucket
    monkeypatch.delenv("BLOB_STORE")
    monkeypatch.setenv("APP_ENV", "production")
    assert blobstore._configured() == "s3"
    monkeypatch.setenv("APP_ENV", "development")
    assert blobstore._configured() == "local"


def test_every_kind_is_described():
    from services.runs import kinds

    assert set(kinds.KINDS) == {"sweep", "geometry", "attribution", "diff", "generation"}
    assert {k.page for k in kinds.KINDS.values()} == {"probes", "geometry", "attribution", "diff", "generate"}
    for kind in ("sweep", "geometry", "attribution"):
        assert kinds._response_model(kind, None) is not None and "stored" in kinds._response_model(kind, None).model_fields
    for view in kinds.KINDS["diff"].views:
        assert "stored" in kinds._response_model("diff", view).model_fields and kinds.label("diff", view).startswith("Model diff · ")
    with pytest.raises(ValueError):
        kinds._response_model("diff", "nope")
    # A generation's result is its capture (core/runs/): parts, not one response document
    with pytest.raises(ValueError):
        kinds._response_model("generation", None)
    assert kinds.KINDS["generation"].format == 2 and kinds.generation_title("nano") == "Generation · nano"
    summary = kinds.generation_summary(kinds.generation_opening("  Once upon\na time  "), 4, 6, "length")
    assert summary["line"] == "“Once upon a time” · 10 tokens" and summary["tokens"] == 10
    # Its record keeps the counts, not the user's text; other kinds' summaries hold none
    assert kinds.record_summary("generation", summary) == {"prompt_tokens": 4, "generated_tokens": 6, "tokens": 10, "finish_reason": "length", "line": "10 tokens"}
    assert kinds.record_summary("sweep", {"line": "x"}) == {"line": "x"}
    assert kinds.record_inputs("generation", {"prompt": "secret", "model": "nano", "max_tokens": 5}) == {"prompt": None, "model": "nano", "max_tokens": 5}
    # What a record keeps of a request: settings and names, never the user's own text
    record = kinds.record_inputs("diff", {"base": "nano", "prompt": "secret", "texts": {"sample": None, "texts": {"$blob": "abc"}, "name": "Mine", "seed": 2}})
    assert record == {"base": "nano", "prompt": None, "texts": {"sample": None, "texts": None, "name": "Mine", "seed": 2}}
    assert kinds.record_inputs("geometry", {"model": "nano", "concept": {"builtin_id": "months", "custom": None}})["concept"]["builtin_id"] == "months"
    assert kinds.record_inputs("sweep", {"$blob": "abc"}) is None


def test_every_kind_with_a_stored_result_opens_on_its_page():
    """The frontend's lib/runs.ts has an opener for each kind whose result is stored (and each of its views), and a path for its page."""
    import re

    from services.runs import kinds

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "frontend", "src", "lib", "runs.ts")
    if not os.path.exists(path):
        pytest.skip("needs the frontend next to the backend")
    with open(path) as f:
        source = f.read()
    openers = source[source.index("export const OPENERS"):]
    openers = openers[: openers.index("\n}\n")]
    stored = set()
    for kind in kinds.KINDS.values():
        try:
            kinds._response_model(kind.id, kind.views[0] if kind.views else None)
        except ValueError:
            # A generation is stored as its capture's parts, and opens by its ID
            if kind.id != "generation":
                continue
        stored.add(kind.id)
        for view in kind.views:
            assert f"read.run.view === '{view}'" in openers, f"no opener for a {kind.id} run's {view} view"
    assert set(re.findall(r"^  ([a-z_]+): \(read, loaders\) =>", openers, re.M)) == stored
    pages = source[source.index("export const RUN_PAGES"):]
    assert set(re.findall(r"^  ([a-z]+): \{ path: '/", pages[: pages.index("\n}\n")], re.M)) == {kinds.KINDS[k].page for k in stored}


def test_the_storage_constants_keep_every_class_inside_the_margin():
    from services import credit_service as c

    assert c.NET_MARGIN_FLOOR == pytest.approx(0.1268, abs=1e-4)
    classes = {name: (cost, share) for name, cost, share in c.STORAGE_CLASSES}
    assert set(classes) == {"recent runs", "backend writes", "recent runs' rows", "saved, object", "saved, volume", "saved, postgres"}
    assert all(cost <= share * c.NET_MARGIN_FLOOR for cost, share in classes.values())
    assert classes["recent runs"][0] == pytest.approx(0.012) and classes["backend writes"][0] == pytest.approx(0.0125)
    # A byte in Postgres counts 12.5 times, so the limit bounds the same cost there as in the bucket
    assert classes["saved, postgres"][0] == pytest.approx(classes["saved, object"][0]) == pytest.approx(0.027)
    assert sum(classes[name][0] for name in ("recent runs", "backend writes", "saved, object")) / c.NET_MARGIN_FLOOR == pytest.approx(0.406, abs=1e-3)
    assert c.UPLOAD_PRICE_PER_GB >= c.BACKEND_EGRESS_PER_GB * c.PRICE_MARKUP
    assert (c.RECENT_DAYS, c.RECORD_DAYS, c.SAVED_BYTES_PER_USD, c.FREE_ACCOUNT_BYTES) == (30, 90, 50_000_000, 100_000_000)


def test_modals_costs_were_read_lately():
    """Fails when the cost table is over 120 days old: read https://modal.com/pricing again and update MODAL_COST and its date."""
    from services import credit_service as c

    age = (date.today() - date.fromisoformat(c.MODAL_COST_CHECKED)).days
    assert 0 <= age <= 120, f"MODAL_COST was last checked {age} days ago"
    assert set(c.MODAL_COST["gpu"]) == set(c.MODAL_GPU_PRICE_PER_SEC)
    # Every training rate is above what Modal charges now, with the markup (the import checks it too)
    for gpu, info in c.GPU_PRICING.items():
        cost = c.current_container_cost_per_second(gpu, c.TRAINING_CPU_CORES, c.TRAINING_MEMORY_GIB) * 3600
        assert info["rate_per_hour"] >= cost * c.PRICE_MARKUP, gpu
    # Prices still come from the table they were set from: none moved when the costs were refreshed
    assert c.MODAL_GPU_PRICE_PER_SEC == {"t4": 0.000164, "l4": 0.000222, "a10g": 0.000306, "a100": 0.000583}


def test_shared_weights_are_for_administrators(monkeypatch):
    from fastapi import HTTPException
    from types import SimpleNamespace

    from api.sae import _own_upload
    from middleware.auth_middleware import admin_user_ids, require_admin

    monkeypatch.delenv("ADMIN_USER_IDS", raising=False)
    with pytest.raises(HTTPException) as e:
        require_admin(SimpleNamespace(id=1))
    assert e.value.status_code == 403
    monkeypatch.setenv("ADMIN_USER_IDS", "1, 12,x")
    assert admin_user_ids() == {1, 12}
    require_admin(SimpleNamespace(id=12))
    with pytest.raises(HTTPException):
        require_admin(SimpleNamespace(id=2))
    # Only a user's own uploaded SAE folder is ever removed from the shared volume
    assert _own_upload(1, "upload__u1-mine") and not _own_upload(1, "upload__u12-theirs") and not _own_upload(1, "gemma-scope-2b")
    assert not _own_upload(1, "upload__u1-../../models")


# Save and the limit

def _usage(app, user_id=None):
    from models.database import StorageUsage

    app.db.expire_all()
    return app.db.get(StorageUsage, user_id or app.users[0])


def _set_limit(app, limit: int, user_id=None) -> None:
    from models.database import StorageUsage
    from services.runs import usage

    usage.ensure(app.db, user_id or app.users[0])
    app.db.query(StorageUsage).filter(StorageUsage.user_id == (user_id or app.users[0])).update({"limit_bytes": limit})
    app.db.commit()


def _counted(app, run_id: str) -> int:
    from services.runs import usage

    return usage.run_counted(_row(app, run_id))


def test_a_saved_run_counts_against_the_limit_and_never_expires(app):
    from services import maintenance

    _, response = _run(app, "attribution")
    run_id = response["run_id"]
    size = _row(app, run_id).bytes
    saved = app.client.patch(f"/runs/{run_id}", json={"saved": True})
    assert saved.status_code == 200 and saved.json()["saved"] is True and saved.json()["expires_at"] is None
    usage = _usage(app)
    counted = _counted(app, run_id)
    # Its object counts once, and what its row holds (its request and summary) 12.5 times
    assert counted > size and (usage.counted_bytes, usage.saved_items, usage.recent_bytes) == (MODEL + counted, 1, 0)
    assert app.client.patch(f"/runs/{run_id}", json={"saved": True}).status_code == 200 and _usage(app).counted_bytes == MODEL + counted, "saved once"

    listed = app.client.get("/runs", params={"saved": True}).json()
    assert listed["total"] == 1 and listed["usage"]["used_bytes"] == MODEL + counted and listed["usage"]["saved_bytes"] == counted
    assert listed["usage"]["saved_runs"] == 1 and app.client.get("/runs", params={"saved": False}).json()["total"] == 0
    me = app.client.get("/auth/me").json()
    assert (me["storage_used_bytes"], me["storage_limit_bytes"]) == (MODEL + counted, 100_000_000)

    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=400))) == (0, 0), "a saved run never expires"
    assert _row(app, run_id).status == "stored" and app.client.get(f"/runs/{run_id}/parts/result").status_code == 200
    assert app.client.post("/runs/delete", json={"unsaved": True}).json()["deleted"] == 0, "deleting the unsaved leaves it"

    # Deleted: it stops counting
    assert app.client.delete(f"/runs/{run_id}").status_code == 200
    usage = _usage(app)
    assert (usage.counted_bytes, usage.saved_items, usage.recent_bytes) == (MODEL, 0, 0) and not app.blobs.objects


def test_a_save_that_does_not_fit_is_refused_and_says_why(app):
    _, first = _run(app, "attribution")
    _, second = _run(app, "attribution")
    a, b = _counted(app, first["run_id"]), _counted(app, second["run_id"])
    _set_limit(app, MODEL + a + b - 1)
    assert app.client.patch(f"/runs/{first['run_id']}", json={"saved": True}).status_code == 200
    refused = app.client.patch(f"/runs/{second['run_id']}", json={"saved": True})
    assert refused.status_code == 409
    body = refused.json()
    assert (body["code"], body["used_bytes"], body["limit_bytes"]) == ("STORAGE_FULL", MODEL + a, MODEL + a + b - 1)
    assert "Delete saved runs" in body["detail"] and "add credits" in body["detail"], "the two ways out"
    row = _row(app, second["run_id"])
    assert not row.pinned and row.expires_at is not None, "it stays an unsaved run, kept its 30 days"
    usage = _usage(app)
    assert (usage.counted_bytes, usage.saved_items, usage.recent_bytes) == (MODEL + a, 1, row.bytes)
    # Nothing is deleted to make room; a purchase makes it
    from services import credit_service

    credit_service.add_credits(app.db, app.users[0], 5.0, stripe_payment_intent_id="pi_room")
    assert _usage(app).limit_bytes == 250_000_000
    assert app.client.patch(f"/runs/{second['run_id']}", json={"saved": True}).status_code == 200
    assert _usage(app).counted_bytes == MODEL + a + b
    # An account over its limit keeps everything, and can't save more
    _set_limit(app, 10)
    _, third = _run(app, "attribution")
    assert third["stored"]["kept"], "a run is never refused for storage"
    assert app.client.patch(f"/runs/{third['run_id']}", json={"saved": True}).status_code == 409
    assert _row(app, first["run_id"]).pinned and app.client.get(f"/runs/{first['run_id']}/parts/result").status_code == 200


def test_two_saves_racing_at_the_limit_leave_usage_right(app):
    import threading

    from services.runs import store, usage

    _, first = _run(app, "attribution")
    _, second = _run(app, "attribution")
    a, b = _counted(app, first["run_id"]), _counted(app, second["run_id"])
    _set_limit(app, MODEL + max(a, b))
    outcomes = {}

    def save(run_id: str, barrier=None) -> None:
        db = app.Session()
        try:
            if barrier is not None:
                barrier.wait()
            store.save(db, app.users[0], run_id)
            outcomes[run_id] = "saved"
        except usage.StorageFull:
            outcomes[run_id] = "full"
        finally:
            db.close()

    if os.getenv("RUNS_TEST_DATABASE_URL"):
        # Truly at once, each in a connection of its own: the conditional update lets one through
        barrier = threading.Barrier(2)
        threads = [threading.Thread(target=save, args=(run["run_id"], barrier)) for run in (first, second)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        save(first["run_id"])
        save(second["run_id"])
    assert sorted(outcomes.values()) == ["full", "saved"], outcomes
    winner = next(run_id for run_id, outcome in outcomes.items() if outcome == "saved")
    usage_row = _usage(app)
    assert (usage_row.counted_bytes, usage_row.saved_items) == (MODEL + _counted(app, winner), 1)
    assert [_row(app, r["run_id"]).pinned for r in (first, second)] == [r["run_id"] == winner for r in (first, second)]
    # The counters are what a recount of the rows gives (it also puts back the limit this test lowered)
    assert set(usage.recount(app.db, app.users[0])) == {"limit_bytes"}


def test_unsaving_does_not_extend_the_thirty_days(app):
    from services.runs import store

    _, response = _run(app, "attribution")
    run_id = response["run_id"]
    row = _row(app, run_id)
    created, size = row.created_at, row.bytes
    app.client.patch(f"/runs/{run_id}", json={"saved": True})
    # Unsaved the same day: back to its own 30 days
    unsaved = app.client.patch(f"/runs/{run_id}", json={"saved": False})
    assert unsaved.status_code == 200 and unsaved.json()["saved"] is False
    assert _row(app, run_id).expires_at == created + timedelta(days=30)
    usage = _usage(app)
    assert (usage.counted_bytes, usage.saved_items, usage.recent_bytes) == (MODEL, 0, size)
    # Saved for a year, then unsaved: a day to save it again or download it, no more
    store.save(app.db, app.users[0], run_id)
    later = created + timedelta(days=365)
    store.unsave(app.db, app.users[0], run_id, now=later)
    assert _row(app, run_id).expires_at == later + timedelta(hours=24)
    assert app.client.patch(f"/runs/{run_id}", json={"saved": False}).status_code == 200 and _usage(app).recent_bytes == size, "unsaved once"


def test_a_tree_is_saved_and_deleted_as_one(app):
    import uuid

    from models.database import Run
    from services.runs import store, usage

    _, response = _run(app, "attribution")
    root = _row(app, response["run_id"])
    # A follow-up of it, as a later phase will record them: its own row and object under the same root
    child_id = str(uuid.uuid4())
    key = f"u/{app.users[0]}/r/{child_id}/result.json.gz"
    asyncio.run(app.blobs.put(key, gzip.compress(b'{"cells": []}'), "application/json", "gzip"))
    app.db.add(Run(
        id=child_id, user_id=app.users[0], public_id="attribution_verify-0000aaaa", kind="attribution", status="stored", parent_id=root.id,
        root_id=root.id, title="Verify", inputs={"cells": "top"}, summary={"line": "4 cells"}, parts={"result": {"key": key, "bytes": 33}},
        store="memory", bytes=33, created_at=datetime.utcnow(), expires_at=datetime.utcnow() + timedelta(days=30),
    ))
    usage.add_recent(app.db, app.users[0], 33)
    app.db.commit()
    assert app.client.get("/runs").json()["total"] == 1, "lists show roots"
    assert app.client.patch("/runs/attribution_verify-0000aaaa", json={"saved": True}).status_code == 404, "only a root is saved"

    assert app.client.patch(f"/runs/{response['run_id']}", json={"saved": True}).status_code == 200
    child = _row(app, "attribution_verify-0000aaaa")
    assert child.pinned and child.expires_at is None
    row = _usage(app)
    assert (row.counted_bytes, row.saved_items, row.recent_bytes) == (MODEL + _counted(app, response["run_id"]) + usage.run_counted(child), 2, 0)
    assert usage.recount(app.db, app.users[0]) == {}

    assert app.client.delete(f"/runs/{response['run_id']}").status_code == 200
    assert app.db.query(Run).count() == 0 and not app.blobs.objects
    row = _usage(app)
    assert (row.counted_bytes, row.saved_items, row.recent_bytes) == (MODEL, 0, 0)
    assert store.list_runs(app.db, app.users[0]) == ([], 0)


def test_bytes_in_postgres_count_twelve_and_a_half_times(app):
    from models.database import Probe
    from services import assistant
    from services.runs import store, usage

    assert usage.weighted_postgres(1000) == 12_500 and usage.weighted_postgres(3) == 37 and usage.weighted_volume(1000) == 1000
    # A saved run whose result is in its row: all of it at Postgres's weight
    app.monkeypatch.setattr(store, "INLINE_MAX_BYTES", 10_000_000)
    _, response = _run(app, "diff-patch")
    row = _row(app, response["run_id"])
    in_row = len(row.result) + usage.RUN_ROW_OVERHEAD + sum(len(json.dumps(v, separators=(",", ":"), ensure_ascii=False).encode()) for v in (row.inputs, row.summary))
    assert row.bytes == len(row.result) and usage.run_counted(row) == usage.weighted_postgres(in_row)
    assert app.client.patch(f"/runs/{response['run_id']}", json={"saved": True}).status_code == 200
    saved_run = _usage(app).counted_bytes - MODEL
    assert saved_run == usage.weighted_postgres(in_row)

    # A saved probe: its weights and JSON, 12.5 times; saved from a stored sweep, it names it
    _, sweep = _run(app, "sweep")
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    outcome = asyncio.run(assistant_runs.run("save_probe", ToolContext(app.users[0]), {
        "run_id": sweep["run_id"], "layer": 3, "pooling": "mean", "method": "logreg", "name": "Counted"}))
    assert not outcome.error, outcome.content
    probe = app.db.query(Probe).one()
    assert probe.bytes > 192 * 4 and probe.source_run_id == sweep["run_id"]
    row = _usage(app)
    assert row.probe_bytes == probe.bytes and row.counted_bytes == MODEL + saved_run + usage.weighted_postgres(probe.bytes)

    # A chat's messages, as they are stored
    chat = assistant.create_chat(app.db, app.users[0], "claude-sonnet-5-5")
    assistant.claim_turn(app.db, chat)
    assistant.start_turn(app.db, chat, app.users[0], "What does this sweep show?", {"route": "/probes"})
    messages = app.db.query(type(chat).messages.property.mapper.class_).all()
    row = _usage(app)
    assert row.chat_bytes == sum(m.bytes for m in messages) > 0
    assert row.counted_bytes == MODEL + saved_run + usage.weighted_postgres(row.probe_bytes + row.chat_bytes), "weighted on the total, in whole bytes"
    lines = {line["id"]: line for line in app.client.get("/runs/usage").json()["lines"]}
    assert lines["chats"] == {"id": "chats", "label": "Chats", "bytes": row.chat_bytes, "counted_bytes": usage.weighted_postgres(row.chat_bytes)}
    assert lines["probes"]["bytes"] == probe.bytes and lines["model"] == {"id": "model", "label": "Custom model", "bytes": MODEL, "counted_bytes": MODEL}
    # What the Storage tab shows is what a recount gives
    assert usage.recount(app.db, app.users[0]) == {}
    total = app.client.get("/runs/usage").json()
    assert total["used_bytes"] == _usage(app).counted_bytes == total["saved_bytes"] + sum(line["counted_bytes"] for line in total["lines"])

    # Deleting the probe and the chat takes them off
    assert app.client.delete(f"/probes/{probe.id}").status_code == 200
    assistant.delete_chat(app.db, app.db.get(type(chat), chat.id))
    row = _usage(app)
    assert (row.probe_bytes, row.chat_bytes) == (0, 0) and row.counted_bytes == saved_run + MODEL


def test_probes_and_chats_are_refused_at_the_limit_never_a_message(app):
    from fastapi import HTTPException

    from models.database import AssistantMessage, Probe
    from services import assistant, assistant_runs
    from services.assistant_tools import ToolContext
    from services.runs import usage

    _, sweep = _run(app, "sweep")
    chat = assistant.create_chat(app.db, app.users[0], "claude-sonnet-5-5")
    _set_limit(app, 1000)
    ctx = ToolContext(app.users[0])
    args = {"run_id": sweep["run_id"], "layer": 3, "pooling": "mean", "method": "logreg", "name": "Too much"}
    refused = asyncio.run(assistant_runs.run("save_probe", ctx, args))
    assert refused.error and "doesn't fit your storage" in json.dumps(refused.content) and app.db.query(Probe).count() == 0
    assert _usage(app).probe_bytes == 0, "a refused claim changes nothing"

    # A chat that exists keeps going: its messages are counted, not refused
    assistant.claim_turn(app.db, chat)
    assistant.start_turn(app.db, chat, app.users[0], "Still here?", {"route": "/probes"})
    row = _usage(app)
    assert row.chat_bytes > 0 and row.counted_bytes > row.limit_bytes, "over the limit now"
    assert app.db.query(AssistantMessage).count() == 1
    # A new chat is refused, with the code and the numbers
    with pytest.raises(usage.StorageFull) as e:
        assistant.create_chat(app.db, app.users[0], "claude-sonnet-5-5")
    assert e.value.status_code == 409 and e.value.limit_bytes == 1000
    response = app.client.post("/assistant/chats", json={})
    assert response.status_code == 409 and response.json()["code"] == "STORAGE_FULL" and "A new chat" in response.json()["detail"]
    # With room again, chats that count for the most chats may also refuse a new one
    _set_limit(app, 10**12)
    assert app.client.post("/assistant/chats", json={}).status_code == 200
    from models.database import StorageUsage

    app.db.query(StorageUsage).filter(StorageUsage.user_id == app.users[0]).update({"chat_bytes": 8_000_000})
    app.db.commit()
    refusal = usage.chats_refused(app.db, app.users[0])
    assert isinstance(refusal, HTTPException) and "Delete a chat" in refusal.detail


def test_a_model_sae_or_dataset_that_does_not_fit_is_refused_before_any_charge(app):
    from models.database import JobStatus, TrainingJob
    from services import credit_service as c
    from services.runs import usage

    user_id = app.users[1]
    nano, mini = usage.TRAINED_MODEL_BYTES["nano"], usage.TRAINED_MODEL_BYTES["mini"]
    # A free account: 100 MB. Nano fits, mini doesn't; a full 50 MB dataset next to nano fits
    assert usage.slot_fits(app.db, user_id, "model", nano) and not usage.slot_fits(app.db, user_id, "model", mini)
    usage.set_slot(app.db, user_id, "model", nano)
    usage.set_slot(app.db, user_id, "dataset", 50 * 1024 * 1024)
    app.db.commit()
    row = _usage(app, user_id)
    assert (row.model_bytes, row.dataset_bytes, row.counted_bytes) == (nano, 50 * 1024 * 1024, nano + 50 * 1024 * 1024)
    assert not usage.slot_fits(app.db, user_id, "sae", 1_000_000), "full: a megabyte more is refused"
    # A file replaces what its slot held: a smaller one always fits, even over the limit
    _set_limit(app, 10, user_id)
    assert usage.slot_fits(app.db, user_id, "model", nano) and usage.slot_fits(app.db, user_id, "dataset", 1000)
    assert not usage.slot_fits(app.db, user_id, "model", nano + 1)
    usage.set_slot(app.db, user_id, "dataset", 0)
    app.db.commit()
    assert _usage(app, user_id).counted_bytes == nano

    # The model slot follows the rows: a trained model's parameters as float32, an upload's file size
    owner = app.users[0]
    assert _usage(app, owner).model_bytes == nano == MODEL
    app.db.query(TrainingJob).filter(TrainingJob.user_id == owner).update({"status": JobStatus.FAILED})
    usage.sync_model(app.db, owner)
    app.db.commit()
    assert (_usage(app, owner).model_bytes, _usage(app, owner).counted_bytes) == (0, 0)

    # What an upload costs: 7 cents a GB, up to the cent, a cent at least; an SAE upload 10 cents
    assert [c.upload_fee(n) for n in (1, 100_000_000, 500 * 1024 * 1024)] == [0.01, 0.01, 0.04]
    assert c.SAE_UPLOAD_CHARGE == 0.10 >= c.MIN_SAE_CHARGE + c.upload_fee(c.SAE_UPLOAD_MAX_BYTES * 4 // 3)
    assert {t.value for t in __import__("models.database", fromlist=["TransactionType"]).TransactionType} >= {"storage_charge", "storage_refund"}


def test_a_run_whose_custom_model_changed_says_so_and_refuses_follow_ups(app):
    from models.database import JobStatus, TrainingJob
    from services import assistant_runs
    from services.assistant_tools import ToolContext, execute

    _, response = _run(app, "diff-layers")
    run_id = response["run_id"]
    assert app.client.get("/runs").json()["runs"][0]["model_changed"] is False
    # The user trains the model again: the same name, new weights
    app.db.add(TrainingJob(
        job_id="job-2", user_id=app.users[0], dataset_id="d", model_config="nano", model_name=CUSTOM, epochs=1, batch_size=8,
        learning_rate=1e-3, seq_len=64, status=JobStatus.COMPLETED, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=0,
        completed_at=datetime.utcnow() + timedelta(seconds=5),
    ))
    app.db.commit()
    assert app.client.get("/runs").json()["runs"][0]["model_changed"] is True
    detail = app.client.get(f"/runs/{run_id}")
    assert detail.status_code == 200 and detail.json()["model_changed"] is True, "reopening is unaffected"
    assert app.client.get(f"/runs/{run_id}/parts/result").status_code == 200
    read = asyncio.run(execute("get_run", ToolContext(app.users[0]), {"run_id": run_id}))
    assert not read.error, "and so is reading it"
    with pytest.raises(__import__("fastapi").HTTPException) as e:
        asyncio.run(assistant_runs.stored_run(app.db, app.db.get(__import__("models.database", fromlist=["User"]).User, app.users[0]), run_id, "diff", "model diff", "run it again"))
    assert e.value.status_code == 409 and "has since been retrained" in e.value.detail
