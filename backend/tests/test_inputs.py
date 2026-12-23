"""
Saved inputs (services/runs/inputs.py, api/inputs.py; STORAGE_PLAN.md's "named inputs"): an
input a run used saved under a name from that run, listed, renamed and deleted; run with again
on each of the four pages without being sent again; outliving its runs, the expiry and the
audit; counted against the limit; and the user's own only.
Run from backend/: python -m pytest tests/test_inputs.py

On SQLite by default; with RUNS_TEST_DATABASE_URL (an empty scratch Postgres database) there.
"""

import asyncio
import gzip
import json
import os
import sys
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_diff import CUSTOM  # noqa: E402
from tests.test_runs import (  # noqa: E402, F401
    MODEL,
    _counted,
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

COUNTRIES = ["France", "Spain", "Italy", "Japan", "Peru", "Cuba", "Kenya", "Egypt"]
PAIRS = [{"clean": f"The capital of {a} is", "corrupted": f"The capital of {COUNTRIES[(i + 3) % 8]} is"} for i, a in enumerate(COUNTRIES[:6])]
TEXTS = ["One two three.", "Four five six seven.", "Eight nine.", "Ten eleven twelve thirteen."]

# For each kind of input: the route that runs with one, a request with the user's own (small
# enough to stay in the run's row, but for the dataset), and where the request holds it
OWN = {
    "dataset": ("/probes/train", _sweep_request, ("dataset", "rows")),
    "pairs": ("/attribution/run", lambda: {"model": "nano", "pairs": {"rows": PAIRS, "name": "Capital pairs"}}, ("pairs", "rows")),
    "texts": ("/diff/layers", lambda: {"base": "nano", "other": CUSTOM, "texts": {"texts": TEXTS, "name": "Counting"}}, ("texts", "texts")),
    "concept": ("/geometry/run", _geometry_request, ("concept", "custom")),
}
NAMES = {"dataset": "Bridges", "pairs": "Capital pairs", "texts": "Counting", "concept": "Seasons"}


def _own_run(app, kind: str) -> tuple[dict, dict]:
    path, build, _ = OWN[kind]
    request = build()
    response = app.client.post(path, json=request)
    assert response.status_code == 200, response.text
    return request, response.json()


def _save(app, run_id: str, name=None):
    return app.client.post("/inputs", json={"run_id": run_id, **({"name": name} if name is not None else {})})


def _saved(app, kind: str, name=None) -> tuple[dict, dict, dict]:
    """A run of the user's own input of this kind, and that input saved: (the request, the run's response, the saved input)."""
    request, response = _own_run(app, kind)
    saved = _save(app, response["run_id"], name)
    assert saved.status_code == 200, saved.text
    return request, response, saved.json()


def _input_objects(app, user_id=None) -> list[str]:
    return sorted(key for key in app.blobs.objects if key.startswith(f"u/{user_id or app.users[0]}/in/"))


def _blobs(app):
    from models.database import RunBlob

    app.db.expire_all()
    return app.db.query(RunBlob).order_by(RunBlob.id).all()


def _refs(app) -> int:
    from models.database import RunInputRef

    app.db.expire_all()
    return app.db.query(RunInputRef).count()


def _with_saved(kind: str, request: dict, input_id: int) -> dict:
    """The request with its own input replaced by the saved one's ID."""
    holder = OWN[kind][2][0]
    kept = {key: value for key, value in request[holder].items() if key in ("ood_rows", "ood_name")}
    return {**request, holder: {**kept, "saved": input_id}}


def _field(inputs: dict, path: tuple) -> object:
    for key in path:
        inputs = inputs[key]
    return inputs


def test_an_input_is_saved_from_its_run_listed_renamed_and_deleted(app):
    from services.runs import usage

    request, sweep = _own_run(app, "dataset")
    assert app.client.get(f"/runs/{sweep['run_id']}").json()["input"] == "dataset"
    assert app.client.get("/runs").json()["runs"][0]["input"] == "dataset", "a list says which runs have an input to save"
    objects = dict(app.blobs.objects)
    before = len(_transactions(app))

    saved = _save(app, sweep["run_id"], "  Bridges,   first  cut ")
    assert saved.status_code == 200, saved.text
    body = saved.json()
    blob = _blobs(app)[0]
    assert body == {
        "id": blob.id, "kind": "dataset", "page": "probes", "name": "Bridges, first cut", "existing": False,
        "meta": {"rows": 60, "positive": 30, "chars": sum(len(r["text"]) for r in request["dataset"]["rows"]), "label_names": ["closed", "open"]},
        "bytes": blob.bytes, "counted_bytes": blob.bytes + 3200, "created_at": body["created_at"],
    }
    assert app.blobs.objects == objects, "the rows its run stored are the saved input: nothing is written again"
    assert usage.input_counted(blob.bytes) == blob.bytes + 3200, "its object once, and 256 bytes of row at Postgres's weight"

    listed = app.client.get("/inputs").json()["inputs"]
    assert [i["id"] for i in listed] == [blob.id] and "existing" not in listed[0]
    assert app.client.get("/inputs", params={"kind": "dataset"}).json()["inputs"] == listed
    assert app.client.get("/inputs", params={"kind": "pairs"}).json()["inputs"] == []
    assert app.client.get("/inputs", params={"kind": "nope"}).status_code == 422
    read = app.client.get(f"/inputs/{blob.id}").json()
    assert read["content"] == [{"group": None, **row} for row in request["dataset"]["rows"]] and read["name"] == "Bridges, first cut"

    renamed = app.client.patch(f"/inputs/{blob.id}", json={"name": " Bridges  v2 "})
    assert renamed.status_code == 200 and renamed.json()["name"] == "Bridges v2" and renamed.json()["id"] == blob.id
    assert app.client.patch(f"/inputs/{blob.id}", json={}).status_code == 422
    assert app.client.patch(f"/inputs/{blob.id}", json={"name": ""}).status_code == 422
    assert app.client.patch(f"/inputs/{blob.id}", json={"name": "x", "kind": "pairs"}).status_code == 422
    assert app.client.post("/inputs", json={"run_id": sweep["run_id"], "rows": []}).status_code == 422, "saved from a run, never from a body"

    assert app.client.delete(f"/inputs/{blob.id}").json() == {"status": "deleted", "id": blob.id}
    assert app.client.get("/inputs").json()["inputs"] == []
    for call in (app.client.get, app.client.delete):
        gone = call(f"/inputs/{blob.id}")
        assert gone.status_code == 404 and gone.json()["code"] == "INPUT_NOT_FOUND"
    assert len(_transactions(app)) == before, "nothing here is charged"


@pytest.mark.parametrize("kind", list(OWN))
def test_a_run_with_a_saved_input_sends_nothing_again_and_is_recorded_as_an_upload(app, kind):
    request, first, saved = _saved(app, kind)
    assert (saved["kind"], saved["name"], saved["existing"]) == (kind, NAMES[kind], False), "named as its run named it"
    own = _field(app.client.get(f"/inputs/{saved['id']}").json(), ("content",))
    objects, blobs = _input_objects(app), len(_blobs(app))
    assert len(objects) == 1 and blobs == 1

    again = _with_saved(kind, request, saved["id"])
    assert len(json.dumps(again)) < 200, "the request names the input; it doesn't carry it"
    response = app.client.post(OWN[kind][0], json={**again, **({"model": CUSTOM} if kind == "dataset" else {})})
    assert response.status_code == 200, response.text
    second = response.json()
    assert second["stored"]["kept"] and second["run_id"] != first["run_id"]

    # Recorded as the run that uploaded it was: the same content in its request, no `saved`
    run, result, inputs = _read_back(app, second["run_id"])
    assert _field(inputs, OWN[kind][2]) == own and _field(inputs, OWN[kind][2][:1])["saved"] is None
    assert run["input"] == kind
    # It goes by the saved input's name where a run names its input (a model diff is named for its models)
    assert result["texts_name"] == "Counting" if kind == "texts" else run["title"].startswith(NAMES[kind])
    assert _input_objects(app) == objects and len(_blobs(app)) == blobs, "no second copy of the input"
    stored_first = app.client.get(f"/runs/{first['run_id']}").json()["inputs"]
    assert _field(run["inputs"], OWN[kind][2]) == _field(stored_first, OWN[kind][2]), "blob or row, as the first run kept it"
    if kind == "dataset":
        assert set(_field(run["inputs"], OWN[kind][2])) == {"$blob"} and _refs(app) == 2, "both sweeps refer to the one copy"
        assert result["model"] == CUSTOM and result["dataset"]["label_names"] == ["closed", "open"]
    # Saving from the second run finds the input it already is
    assert _save(app, second["run_id"], "Another name").json() == {**saved, "existing": True}

    before = len(_transactions(app))
    for path in ("/inputs", f"/inputs/{saved['id']}", f"/runs/{second['run_id']}"):
        assert app.client.get(path).status_code == 200
    assert len(_transactions(app)) == before, "reading writes no transaction"


def test_a_dataset_uploaded_once_trains_sweeps_on_two_models_on_two_days(app):
    from services import maintenance

    request, first, saved = _saved(app, "dataset", "Bridges")
    key = _blobs(app)[0].key
    uploaded = app.blobs.objects[key]

    # A month later the first sweep has expired; the dataset is still there, the same object
    later = datetime.utcnow() + timedelta(days=30, minutes=1)
    assert asyncio.run(maintenance.expire_runs(later)) == (1, 0)
    assert app.client.get(f"/runs/{first['run_id']}").status_code == 410 and _refs(app) == 0
    assert _input_objects(app) == [key] and app.blobs.objects[key] is uploaded
    assert [i["name"] for i in app.client.get("/inputs", params={"kind": "dataset"}).json()["inputs"]] == ["Bridges"]

    puts = []
    put = app.blobs.put

    async def counting(key, *args, **kwargs):
        puts.append(key)
        return await put(key, *args, **kwargs)

    app.monkeypatch.setattr(app.blobs, "put", counting)
    second = app.client.post("/probes/train", json={"model": CUSTOM, "dataset": {"saved": saved["id"]}, "seed": 3, "test_fraction": 0.25})
    assert second.status_code == 200, second.text
    sweep = second.json()
    assert sweep["model"] == CUSTOM and sweep["dataset"]["name"] == "Bridges" and sweep["stored"]["kept"]
    assert sweep["dataset"]["n_train"] + sweep["dataset"]["n_test"] == 60
    assert all("/in/" not in key for key in puts) and len(puts) == 1, "its result was written; its rows were not sent or stored again"
    _, _, inputs = _read_back(app, sweep["run_id"])
    assert inputs["dataset"]["rows"] == [{"group": None, **row} for row in request["dataset"]["rows"]]


def test_a_saved_input_outlives_its_runs_and_the_audit(app):
    from services import maintenance

    _, first, saved = _saved(app, "dataset")
    key = _blobs(app)[0].key
    second = app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"]}}).json()
    assert _refs(app) == 2

    # One run deleted, the other expired: no run refers to it any more
    assert app.client.delete(f"/runs/{first['run_id']}").status_code == 200
    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=31))) == (1, 0)
    assert _refs(app) == 0 and app.client.get(f"/runs/{second['run_id']}").status_code == 410
    assert _input_objects(app) == [key] and len(app.blobs.objects) == 1, "only the saved input is left"
    assert asyncio.run(maintenance.finish_removals()) is not None and _input_objects(app) == [key]

    # The audit knows its row: it is no orphan, this week or next
    tomorrow = datetime.utcnow() + timedelta(days=1, minutes=1)
    assert asyncio.run(maintenance.audit(tomorrow)) == {"objects": 1, "orphans": 0, "deleted": 0, "lost": 0}
    assert asyncio.run(maintenance.audit(tomorrow + timedelta(days=7))) == {"objects": 1, "orphans": 0, "deleted": 0, "lost": 0}
    assert app.client.delete(f"/runs/{second['run_id']}").status_code == 200, "the expired run's record"
    assert app.client.get(f"/inputs/{saved['id']}").json()["meta"]["rows"] == 60
    third = app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"]}})
    assert third.status_code == 200

    # Deleted with nothing referring to it: the blob goes, row and object
    assert app.client.delete(f"/runs/{third.json()['run_id']}").status_code == 200
    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 200
    assert not app.blobs.objects and _blobs(app) == []


def test_deleting_a_saved_input_leaves_the_runs_that_used_it(app):
    request, sweep, saved = _saved(app, "dataset")
    key = _blobs(app)[0].key
    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 200
    blob = _blobs(app)[0]
    assert (blob.name, blob.kind, blob.meta, blob.named_at) == (None, None, None, None) and blob.key == key and key in app.blobs.objects
    _, _, inputs = _read_back(app, sweep["run_id"])
    assert inputs["dataset"]["rows"] == [{"group": None, **row} for row in request["dataset"]["rows"]], "its run still opens whole"
    refused = app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"]}})
    assert refused.status_code == 404 and refused.json()["detail"] == "Saved dataset not found"
    # Saved again from the run: the same row and object, named anew
    again = _save(app, sweep["run_id"], "Bridges again").json()
    assert (again["id"], again["existing"]) == (saved["id"], False) and _input_objects(app) == [key]
    # And without its name it goes with its last run, as before
    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 200
    assert app.client.delete(f"/runs/{sweep['run_id']}").status_code == 200
    assert not app.blobs.objects and _blobs(app) == []


def test_the_runs_made_from_a_run_take_the_saved_input_too(app):
    from tests.test_run_kinds import _probe

    # A probe ablation re-sends its sweep's dataset: by its saved ID, it reads the same rows and is kept with the sweep
    request, _, saved = _saved(app, "dataset")
    sweep = app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"]}, "seed": 3, "test_fraction": 0.25}).json()
    sent = {"model": "nano", "probe": _probe(sweep), "dataset": {"saved": saved["id"]}, "test_fraction": 0.25, "seed": 3, "parent_run_id": sweep["run_id"]}
    ablated = app.client.post("/probes/ablate", json=sent)
    assert ablated.status_code == 200, ablated.text
    run, _, inputs = _read_back(app, ablated.json()["run_id"])
    assert run["parent"] == sweep["run_id"] and ablated.json()["dataset"]["name"] == "Bridges"
    assert inputs["dataset"]["rows"] == [{"group": None, **row} for row in request["dataset"]["rows"]]
    marker = app.client.get(f"/runs/{sweep['run_id']}").json()["inputs"]["dataset"]["rows"]
    assert run["inputs"]["dataset"]["rows"] == marker and set(marker) == {"$blob"}, "the one copy of the rows"
    assert len(_input_objects(app)) == 2, "the rows, and the probe's weights (an input of the ablation's own)"

    # An exact-patching run names its sweep's pairs: the saved ones are the same pairs, by the sweep's own key
    _, _, pairs = _saved(app, "pairs")
    swept = app.client.post("/attribution/run", json={"model": "nano", "pairs": {"saved": pairs["id"]}}).json()
    verified = app.client.post("/attribution/verify", json={
        "model": "nano", "pairs": {"saved": pairs["id"]}, "pairs_key": swept["pairs_key"], "parent_run_id": swept["run_id"],
        "cells": [{"kind": "head", "layer": 0, "head": 0, "estimate": 0.1}, {"kind": "mlp", "layer": 1, "estimate": -0.2}],
    })
    assert verified.status_code == 200, verified.text
    other = app.client.post("/attribution/verify", json={
        "model": "nano", "pairs": {"task": "ioi", "n": 8, "seed": 0}, "pairs_key": swept["pairs_key"],
        "cells": [{"kind": "head", "layer": 0, "head": 0, "estimate": 0.1}],
    })
    assert other.status_code == 400, "other pairs than the sweep's are refused, as before"
    assert app.client.get(f"/runs/{verified.json()['run_id']}").json()["parent"] == swept["run_id"]


def test_a_small_input_kept_in_its_run_row_is_saved(app):
    request, run = _own_run(app, "concept")
    stored = app.client.get(f"/runs/{run['run_id']}").json()
    assert stored["inputs"]["concept"]["custom"]["values"] == request["concept"]["custom"]["values"], "small enough for its row: no blob"
    assert _blobs(app) == [] and _input_objects(app) == []

    saved = _save(app, run["run_id"])
    assert saved.status_code == 200, saved.text
    body = saved.json()
    blob = _blobs(app)[0]
    assert (body["name"], body["kind"], body["existing"]) == ("Seasons", "concept", False)
    assert body["meta"] == {"values": 5, "templates": 4, "structure": "cyclic"}
    assert _input_objects(app) == [blob.key] and blob.bytes == len(app.blobs.objects[blob.key][0]) and _refs(app) == 0
    concept = json.loads(gzip.decompress(app.blobs.objects[blob.key][0]))
    assert concept == stored["inputs"]["concept"]["custom"]

    # Saved again, from this run or from another with the same concept: the input it already is
    assert _save(app, run["run_id"], "Other").json() == {**body, "existing": True}
    _, twin = _own_run(app, "concept")
    assert _save(app, twin["run_id"]).json() == {**body, "existing": True}
    assert len(_blobs(app)) == 1 and len(_input_objects(app)) == 1
    # Both runs gone, the saved concept stays and runs
    assert all(app.client.delete(f"/runs/{made['run_id']}").status_code == 200 for made in (run, twin))
    assert _input_objects(app) == [blob.key]
    again = app.client.post("/geometry/run", json={"model": "nano", "seed": 1, "read": "value_last", "concept": {"saved": body["id"]}})
    assert again.status_code == 200 and again.json()["concept"]["values"] == request["concept"]["custom"]["values"]


def test_a_saved_input_counts_against_the_limit_until_deleted(app):
    from services.runs import usage

    _, sweep, saved = _saved(app, "dataset")
    counted = saved["counted_bytes"]
    row = _usage(app)
    assert (row.counted_bytes, row.saved_items, row.recent_bytes) == (MODEL + counted, 0, _row(app, sweep["run_id"]).bytes)
    summary = app.client.get("/runs/usage").json()
    line = summary["lines"][0]
    assert line == {"id": "inputs", "label": "Saved inputs", "bytes": saved["bytes"], "counted_bytes": counted, "items": 1}
    assert summary["used_bytes"] == MODEL + counted and summary["saved_bytes"] == 0, "saved runs' share is the rest"
    assert usage.recount(app.db, app.users[0]) == {}, "the recount counts it too"

    # Its run saved as well: the run counts its rows as every saved run does, and the name counts them by itself
    assert app.client.patch(f"/runs/{sweep['run_id']}", json={"saved": True}).status_code == 200
    run = _counted(app, sweep["run_id"])
    assert run > saved["bytes"] and _usage(app).counted_bytes == MODEL + counted + run
    assert usage.recount(app.db, app.users[0]) == {}
    assert app.client.get("/runs/usage").json()["saved_bytes"] == run

    # It never expires
    from services import maintenance

    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=400))) == (0, 0)
    assert app.client.patch(f"/runs/{sweep['run_id']}", json={"saved": False}).status_code == 200
    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=400)))[0] == 1
    assert app.client.get(f"/inputs/{saved['id']}").status_code == 200 and _usage(app).counted_bytes == MODEL + counted

    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 200
    row = _usage(app)
    assert (row.counted_bytes, row.recent_bytes) == (MODEL, 0) and usage.recount(app.db, app.users[0]) == {}
    assert app.client.get("/runs/usage").json()["lines"][0] == {"id": "inputs", "label": "Saved inputs", "bytes": 0, "counted_bytes": 0, "items": 0}


@pytest.mark.parametrize("kind", ["dataset", "concept"])
def test_an_input_that_does_not_fit_is_refused_with_nothing_saved(app, kind):
    from services.runs import usage

    _, run = _own_run(app, kind)
    objects = dict(app.blobs.objects)
    _set_limit(app, MODEL + 3000)
    refused = _save(app, run["run_id"], "Too much")
    assert refused.status_code == 409, refused.text
    body = refused.json()
    assert (body["code"], body["used_bytes"], body["limit_bytes"]) == ("STORAGE_FULL", MODEL, MODEL + 3000)
    assert body["detail"].startswith(f"This {kind} doesn't fit your storage") and "Delete saved runs, inputs" in body["detail"] and "add credits" in body["detail"]
    assert app.blobs.objects == objects and all(b.name is None for b in _blobs(app)) and _usage(app).counted_bytes == MODEL
    assert app.client.get("/inputs").json()["inputs"] == []

    # The claim itself refuses, whatever was read before it: nothing stays written
    with app.monkeypatch.context() as patch:
        patch.setattr(usage, "used_and_limit", lambda db, user_id: (0, 10**12))
        assert _save(app, run["run_id"], "Too much").status_code == 409
    assert app.blobs.objects == objects and all(b.name is None for b in _blobs(app)) and _usage(app).counted_bytes == MODEL

    # Room made, it fits; an account over its limit keeps what it has
    _set_limit(app, 100_000_000)
    saved = _save(app, run["run_id"], "Fits")
    assert saved.status_code == 200 and _usage(app).counted_bytes == MODEL + saved.json()["counted_bytes"]
    _set_limit(app, 10)
    assert app.client.get(f"/inputs/{saved.json()['id']}").status_code == 200
    assert app.client.post(OWN[kind][0], json=_with_saved(kind, OWN[kind][1](), saved.json()["id"])).status_code == 200, "a run is never refused for storage"


def test_two_saves_racing_at_the_limit_leave_usage_right(app):
    import threading

    from services.runs import inputs, usage

    _, a = _own_run(app, "concept")
    _, b = _own_run(app, "texts")
    _set_limit(app, MODEL + 3200 + 400)
    outcomes = {}

    def save(run_id: str, barrier=None) -> None:
        db = app.Session()
        try:
            if barrier is not None:
                barrier.wait()
            asyncio.run(inputs.save_from_run(db, app.users[0], run_id))
            outcomes[run_id] = "saved"
        except usage.StorageFull:
            outcomes[run_id] = "full"
        finally:
            db.close()

    if os.getenv("RUNS_TEST_DATABASE_URL"):
        barrier = threading.Barrier(2)
        threads = [threading.Thread(target=save, args=(run["run_id"], barrier)) for run in (a, b)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        save(a["run_id"])
        save(b["run_id"])
    assert sorted(outcomes.values()) == ["full", "saved"], outcomes
    named = [blob for blob in _blobs(app) if blob.name is not None]
    assert len(named) == 1 and _usage(app).counted_bytes == MODEL + usage.input_counted(named[0].bytes)
    assert _input_objects(app) == [named[0].key], "the one refused left no object"
    assert set(usage.recount(app.db, app.users[0])) == {"limit_bytes"}


def test_one_name_per_content_and_one_content_per_name(app):
    from services.runs import inputs

    request, sweep, saved = _saved(app, "dataset", "Bridges")
    # The same content under a second name: it keeps the name it has
    assert _save(app, sweep["run_id"], "Bridges two").json() == {**saved, "existing": True}
    # The same content uploaded again: the run refers to the saved copy, and saving from it says so
    _, twin = _own_run(app, "dataset")
    assert len(_blobs(app)) == 1 and _refs(app) == 2 and _save(app, twin["run_id"]).json() == {**saved, "existing": True}

    # Another dataset can't take its name, whatever the case; another kind can
    other = {**request, "dataset": {**request["dataset"], "rows": request["dataset"]["rows"][:40], "name": "Short"}}
    short = app.client.post("/probes/train", json=other).json()
    taken = _save(app, short["run_id"], "bRIDGES")
    assert taken.status_code == 409 and taken.json() == {"detail": "You already have a dataset named “bRIDGES”", "code": "NAME_TAKEN"}
    assert len([b for b in _blobs(app) if b.name]) == 1 and _usage(app).counted_bytes == MODEL + saved["counted_bytes"]
    _, pairs = _own_run(app, "pairs")
    assert _save(app, pairs["run_id"], "Bridges").json()["kind"] == "pairs"
    # A built-in's ID is no name for one of the user's own (a name picks one input, for the assistant too)
    builtin = _save(app, short["run_id"], "Truth")
    assert builtin.status_code == 409 and builtin.json() == {"detail": "“Truth” is a built-in dataset", "code": "NAME_TAKEN"}
    kept = _save(app, short["run_id"])
    assert kept.status_code == 200 and kept.json()["name"] == "Short"
    renamed = app.client.patch(f"/inputs/{kept.json()['id']}", json={"name": "bridges"})
    assert renamed.status_code == 409 and renamed.json()["code"] == "NAME_TAKEN"
    assert app.client.patch(f"/inputs/{kept.json()['id']}", json={"name": "ioi"}).status_code == 200, "a task's ID is no dataset's"
    assert app.client.patch(f"/inputs/{kept.json()['id']}", json={"name": "SHORT"}).json()["name"] == "SHORT", "its own name in another case"
    assert inputs.find_by_name(app.db, app.users[0], "dataset", " bridges ")["id"] == saved["id"]
    assert inputs.find_by_name(app.db, app.users[0], "texts", "Bridges") is None

    # At most MAX_SAVED_INPUTS
    app.monkeypatch.setattr(inputs, "MAX_SAVED_INPUTS", 3)
    _, concept = _own_run(app, "concept")
    full = _save(app, concept["run_id"])
    assert full.status_code == 409 and full.json()["code"] == "INPUT_LIMIT" and _input_objects(app) == sorted(b.key for b in _blobs(app))


def test_another_users_saved_input_is_not_found(app):
    _, sweep, saved = _saved(app, "dataset")
    _, concept_run, concept = _saved(app, "concept")
    mine = _usage(app).counted_bytes

    app.current["user"] = app.users[1]
    before = len(_transactions(app, app.users[1]))
    assert app.client.get("/inputs").json()["inputs"] == []
    assert app.client.get(f"/inputs/{saved['id']}").status_code == 404
    assert app.client.patch(f"/inputs/{saved['id']}", json={"name": "Mine now"}).status_code == 404
    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 404
    assert _save(app, sweep["run_id"], "Mine now").status_code == 404, "nor saved from another user's run"
    for kind, path, body in (
        ("dataset", "/probes/train", {"model": "nano", "dataset": {"saved": saved["id"]}}),
        ("concept", "/geometry/run", {"model": "nano", "concept": {"saved": concept["id"]}}),
        ("concept", "/geometry/estimate", {"model": "nano", "concept": {"saved": concept["id"]}}),
    ):
        refused = app.client.post(path, json=body)
        assert refused.status_code == 404 and refused.json() == {"detail": f"Saved {kind} not found", "code": "INPUT_NOT_FOUND"}
    # A saved input of one kind isn't one of another
    app.current["user"] = app.users[0]
    assert app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": concept["id"]}}).status_code == 404
    assert app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"], "builtin_id": "truth"}}).status_code == 400

    # The other user's own copy of the same content is theirs alone
    app.current["user"] = app.users[1]
    assert len(_transactions(app, app.users[1])) == before, "nothing ran"
    _, theirs, theirs_saved = _saved(app, "dataset")
    assert theirs_saved["id"] != saved["id"] and len(_input_objects(app, app.users[1])) == 1 and len(_input_objects(app)) == 2
    assert app.client.delete(f"/inputs/{theirs_saved['id']}").status_code == 200
    assert app.client.delete(f"/runs/{theirs['run_id']}").status_code == 200
    assert _input_objects(app, app.users[1]) == []

    app.current["user"] = app.users[0]
    assert sorted(i["id"] for i in app.client.get("/inputs").json()["inputs"]) == sorted([saved["id"], concept["id"]])
    assert _usage(app).counted_bytes == mine and app.client.get(f"/inputs/{saved['id']}").json()["meta"]["rows"] == 60


def test_what_has_no_input_to_save(app):
    from services import maintenance

    _, builtin = _run(app, "attribution")
    assert app.client.get(f"/runs/{builtin['run_id']}").json()["input"] is None
    refused = _save(app, builtin["run_id"], "ioi pairs")
    assert refused.status_code == 400 and refused.json() == {"detail": "This run has no input of your own to save", "code": "NO_INPUT"}
    _, patch = _run(app, "diff-patch")
    assert _save(app, patch["run_id"]).status_code == 400
    assert _save(app, "sweep-00000000").status_code == 404

    _, sweep = _own_run(app, "dataset")
    assert asyncio.run(maintenance.expire_runs(datetime.utcnow() + timedelta(days=31))) == (3, 0)
    expired = _save(app, sweep["run_id"], "Too late")
    assert expired.status_code == 410 and expired.json()["code"] == "expired"
    assert app.client.get("/runs").json()["runs"][0]["input"] is None, "an expired run's record has no input"
    assert _blobs(app) == [] and not app.blobs.objects


def test_a_backend_whose_store_is_not_the_databases_removes_nothing(app):
    request, sweep, saved = _saved(app, "dataset")
    key = _blobs(app)[0].key
    assert app.client.delete(f"/runs/{sweep['run_id']}").status_code == 200

    # A development backend on this database, with another store: it can't read the object, and marks nothing
    held = app.blobs.objects.pop(key)
    from services.runs import cache

    cache.clear()
    unreadable = app.client.post("/probes/train", json={"model": "nano", "dataset": {"saved": saved["id"]}})
    assert unreadable.status_code == 503 and unreadable.json() == {"detail": "This saved dataset can't be read right now", "code": "INPUT_UNREADABLE"}
    assert app.client.get(f"/inputs/{saved['id']}").status_code == 503
    assert _blobs(app)[0].name == "Bridges" and app.client.get("/inputs").json()["inputs"][0]["id"] == saved["id"]
    # Nor can it save an input whose object it can't read: nothing is named, nothing counted
    short = app.client.post("/probes/train", json={**request, "dataset": {**request["dataset"], "rows": request["dataset"]["rows"][:40], "name": "Short"}}).json()
    theirs = next(b for b in _blobs(app) if b.name is None)
    elsewhere = app.blobs.objects.pop(theirs.key)
    cache.clear()
    counted = _usage(app).counted_bytes
    unsaved = _save(app, short["run_id"], "Short")
    assert unsaved.status_code == 503 and unsaved.json()["code"] == "INPUT_UNREADABLE"
    assert [b.name for b in _blobs(app)] == ["Bridges", None] and _usage(app).counted_bytes == counted
    app.blobs.objects[theirs.key] = elsewhere
    assert app.client.delete(f"/runs/{short['run_id']}").status_code == 200

    # Deleting there takes the name off and stops counting; the row and its object are left for the backend whose store it is
    app.blobs.objects[key] = held
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "off")
    assert app.client.delete(f"/inputs/{saved['id']}").status_code == 200
    blob = _blobs(app)[0]
    assert blob.name is None and key in app.blobs.objects and _usage(app).counted_bytes == MODEL
    app.monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    # That backend collects it with the user's next deleted or expired run
    _, other = _run(app, "attribution")
    assert app.client.delete(f"/runs/{other['run_id']}").status_code == 200
    assert _blobs(app) == [] and key not in app.blobs.objects


# The assistant: a saved input's name where a built-in's ID goes

EMPTY_CONCEPT = {"name": "", "structure": "", "values": [], "groups": [], "templates": [], "eval_templates": []}
TOOLS = {
    "dataset": ("train_probe", lambda name: {"model": CUSTOM, "dataset": name, "rows": [], "label_names": [], "dataset_name": "",
                                             "chat_template": False, "test_fraction": 0.2, "seed": 3}),
    "pairs": ("run_attribution", lambda name: {"model": "nano", "task": name, "pairs": 0, "rows": [], "seed": 0, "metric": "auto"}),
    "texts": ("diff_layers", lambda name: {"model": CUSTOM, "sample": name, "count": 0, "texts": [], "seed": 0, "chat_template": False}),
    "concept": ("run_geometry", lambda name: {"model": "nano", "concept": name, "custom": EMPTY_CONCEPT, "read": "value_last",
                                              "chat_template": False, "seed": 1}),
}
CONTROLS = {"dataset": ("probes", "dataset"), "pairs": ("attribution", "task"), "texts": ("diff", "sample"), "concept": ("geometry", "concept")}


def _quote(app, name: str, args: dict, user_id=None):
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    return asyncio.run(assistant_runs.quote(name, ToolContext(user_id or app.users[0]), args))


def _tool_run(app, name: str, args: dict, user_id=None):
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    return asyncio.run(assistant_runs.run(name, ToolContext(user_id or app.users[0]), args))


def _fill(app, page: str, control: str, value: str, user_id=None, **more):
    from services.assistant_tools import ToolContext, execute

    fields = [{"control": control, "value": value}, *({"control": c, "value": v} for c, v in more.items())]
    return asyncio.run(execute("set_inputs", ToolContext(user_id or app.users[0]), {"page": page, "fields": fields}))


@pytest.mark.parametrize("kind", list(OWN))
def test_the_assistant_runs_with_a_saved_input_by_its_name(app, kind):
    from core.assistant.loop import RunQuote
    from core.assistant.tools import check_input, tool

    request, first, saved = _saved(app, kind)
    own = app.client.get(f"/inputs/{saved['id']}").json()["content"]
    objects, blobs = _input_objects(app), len(_blobs(app))
    name, build = TOOLS[kind]
    args = build(f"  {NAMES[kind].upper()} ")
    assert check_input(tool(name), args) is None, "a name is what the tool's schema takes"

    quoted = _quote(app, name, args)
    assert isinstance(quoted, RunQuote) and quoted.estimate > 0, getattr(quoted, "content", None)
    if kind != "texts":
        assert NAMES[kind] in str(quoted.details), "its card names the saved input"
    before = len(_transactions(app))
    outcome = _tool_run(app, name, args)
    assert not outcome.error, outcome.content
    assert len(_transactions(app)) == before + 1, "one charge: the run's"

    # The run it made is recorded as an upload of the same content, and nothing was stored again
    run_id = (outcome.result["data"].get("run") or outcome.result["data"].get("response") or {}).get("run_id") or outcome.content.get("run_id")
    _, _, inputs = _read_back(app, run_id)
    assert _field(inputs, OWN[kind][2]) == own
    assert _input_objects(app) == objects and len(_blobs(app)) == blobs
    if kind == "dataset":
        # Its rows are what the page shows as the upload, groups and all
        assert outcome.result["data"]["upload"]["rows"] == [{"group": None, **row} for row in request["dataset"]["rows"]]
        assert outcome.result["data"]["upload"]["label_names"] == ["closed", "open"] and outcome.content["dataset"] == "Bridges"

    # Another user has no such input, and is told what they have
    other = _quote(app, name, {**args, "model": "nano"}, app.users[1])
    assert other.error, "the diff's other model is the first user's own, and refused before its texts are looked for"
    if kind != "texts":
        assert "No built-in or saved" in other.content["error"] and "has saved no" in other.content["error"]
    # A name that is nobody's lists the ones there are
    missing = _quote(app, name, build("no such thing"))
    assert missing.error and f"saved: {NAMES[kind]})" in missing.content["error"]
    assert len(_transactions(app)) == before + 1


@pytest.mark.parametrize("kind", list(OWN))
def test_the_assistant_fills_a_picker_with_a_saved_input(app, kind):
    _, _, saved = _saved(app, kind)
    page, control = CONTROLS[kind]
    model = CUSTOM if kind == "texts" else "nano"
    filled = _fill(app, page, control, NAMES[kind].lower(), model=model)
    assert not filled.error, filled.content
    assert filled.content["set"] == {control: NAMES[kind], "model": model}, "the result names it as the user does"
    assert filled.ui == {"type": "set_inputs", "page": page, "fields": {control: f"saved:{saved['id']}", "model": model}}, "the page gets its ID"
    assert filled.content["run_price"]["estimate_usd"] > 0, filled.content["run_price"]

    # A built-in's ID is still itself; a name that is neither says what there is
    builtin = {"dataset": "truth", "pairs": "ioi", "texts": "prose", "concept": "months"}[kind]
    plain = _fill(app, page, control, builtin)
    assert not plain.error and plain.ui["fields"] == {control: builtin}
    refused = _fill(app, page, control, "nothing of mine")
    assert refused.error and f"({NAMES[kind]})" in refused.content["error"] and builtin in refused.content["error"]
    theirs = _fill(app, page, control, NAMES[kind], app.users[1])
    assert theirs.error and "the user has saved none" in theirs.content["error"], "another user's name is no name"


def test_the_assistant_has_no_tool_that_saves_renames_or_deletes_an_input():
    from core.assistant.tools import TOOLS as ALL

    assert [t.name for t in ALL if "input" in t.name] == ["set_inputs"]
