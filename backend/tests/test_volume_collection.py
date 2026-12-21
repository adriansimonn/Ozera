"""
The volume collector (services/volume_collection.py; STORAGE_PLAN.md's Phase 6): what each rule
calls an orphan and what it leaves, that a pass alone removes nothing, and that with the switch
set it removes exactly what an earlier report listed, unless a guard says no.
Run from backend/: python -m pytest tests/test_volume_collection.py

Every volume is a stand-in in memory (tests/conftest.py). On SQLite by default; with
RUNS_TEST_DATABASE_URL set, on that scratch Postgres (see test_runs.py).
"""

import asyncio
import dataclasses
import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

WEEK = timedelta(days=7, minutes=1)
UPLOAD = "external/upload__u1-mine"
SHARED = "external/google--gemma-scope-2-270m-pt__resid_post-layer_12_width_16k_l0_small"
ATLAS = "atlas/gemma-3-270m--openwebtext"
JOB = "autointerp_20261001120000_0a1b2c3d"


@pytest.fixture()
def world(monkeypatch, file_volumes, sae_volume):
    """A database of its own and the stand-in volumes. Yields a namespace: db, Session, models, saes, users, monkeypatch."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from models.database import Base, User
    from services import maintenance, volume_collection

    postgres = os.getenv("RUNS_TEST_DATABASE_URL")
    if postgres:
        engine = create_engine(postgres)
        Base.metadata.drop_all(engine)
    else:
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    for module in (maintenance, volume_collection):
        monkeypatch.setattr(module, "SessionLocal", Session)
    monkeypatch.delenv(volume_collection.DELETE_ENV, raising=False)
    db = Session()
    users = [User(email=f"user{i}@example.com", is_active=True) for i in (1, 2, 3)]
    db.add_all(users)
    db.commit()
    assert [u.id for u in users] == [1, 2, 3]
    yield SimpleNamespace(db=db, Session=Session, models=file_volumes.models, saes=sae_volume, users=[1, 2, 3], monkeypatch=monkeypatch)
    db.close()
    engine.dispose()


def _collect(now=None, **kwargs) -> dict:
    from services import volume_collection

    return asyncio.run(volume_collection.collect(now, **kwargs))


def _model(world, user_id: int, name: str, age_days: float = 60) -> str:
    world.models.put(f"{user_id}/{name}/model.safetensors", b"w" * 1000, age_days)
    world.models.put(f"{user_id}/{name}/metadata.json", b"{}", age_days)
    return f"{user_id}/{name}"


def _training_job(world, user_id: int, name: str, status, job_id: str = None):
    from models.database import TrainingJob

    job = TrainingJob(
        job_id=job_id or f"job-{user_id}-{name}-{status.value}", user_id=user_id, dataset_id="d", model_config="nano", model_name=name, epochs=1,
        batch_size=8, learning_rate=1e-3, seq_len=64, status=status, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=0,
        completed_at=datetime.utcnow() - timedelta(days=30),
    )
    world.db.add(job)
    world.db.commit()
    return job


def _uploaded_model(world, user_id: int, name: str) -> None:
    from models.database import UploadedModel

    world.db.add(UploadedModel(model_id=name, user_id=user_id, name=name, file_size_bytes=1000))
    world.db.commit()


def _sae(world, folder: str, age_days: float = 60, files=("model.safetensors", "config.json", "metadata.json")) -> str:
    for name in files:
        world.saes.put(f"{folder}/{name}", b"s" * 500, age_days)
    return folder


def _sae_row(world, user_id: int, sae_id: str, source: str = "user_upload") -> None:
    from models.database import UserExternalSAE

    world.db.add(UserExternalSAE(user_id=user_id, sae_id=sae_id, source=source, display_name=sae_id))
    world.db.commit()


def _atlas_job(world, sae_folder: str, status: str = "running", atlas: str = ATLAS) -> None:
    from models.database import AtlasJob

    world.db.add(AtlasJob(
        job_id=f"atlas_{status}_{abs(hash((sae_folder, atlas))) % 10**8}", user_id=1, model_id="gemma-3-270m", sae={"kind": "external", "sae_id": "x"},
        sae_name="x", atlas_key=f"/saes/{sae_folder}/{atlas}", corpus="openwebtext", tokens=1000, status=status, cost_usd=1, estimated_seconds=60,
    ))
    world.db.commit()


def _autointerp_job(world, sae_folder: str, job_id: str = JOB, status: str = "completed", finished_days_ago: float = 45) -> str:
    from models.database import AutointerpJob

    world.db.add(AutointerpJob(
        job_id=job_id, user_id=1, model_id="gemma-3-270m", sae={"kind": "external", "sae_id": "x"}, sae_name="x",
        atlas_key=f"/saes/{sae_folder}/{ATLAS}", corpus="openwebtext", explainer_model="m", scorer_model="m", selection={}, features=1, scored=1,
        controls=0, status=status, cost_usd=1,
        finished_at=None if status in ("queued", "running") else datetime.utcnow() - timedelta(days=finished_days_ago),
    ))
    world.db.commit()
    return f"{sae_folder}/autointerp_jobs/{job_id}"


def _explanation(world, sae_folder: str, feature: int = 1, sae_key: str = None) -> None:
    """A stored feature explanation on an SAE (what every user of that SAE reads)."""
    from models.database import FeatureExplanation

    world.db.add(FeatureExplanation(
        atlas_key=f"/saes/{sae_folder}/{ATLAS}", sae_key=sae_key or f"/saes/{sae_folder}", model_id="gemma-3-270m", corpus="openwebtext",
        feature=feature, explainer_model="m", scorer_model="m", prompt_version=1, examples_version=1, status="scored",
    ))
    world.db.commit()


def _community_name(world, sae_folder: str) -> None:
    from models.database import CommunityName

    world.db.add(CommunityName(
        atlas_key=f"/saes/{sae_folder}/{ATLAS}", sae_key=f"/saes/{sae_folder}", model_id="gemma-3-270m", corpus="openwebtext",
        atlas_created_at="2026-10-01T00:00:00", community=3, name="Numbers", namer_model="m", prompt_version=1, explained=4, size=9,
    ))
    world.db.commit()


def _orphans(report: dict, rule: str) -> dict:
    return {entry["path"]: entry for entry in report["rules"][rule]["orphans"]}


def _switch(world, value: str) -> None:
    from services import volume_collection

    world.monkeypatch.setenv(volume_collection.DELETE_ENV, value)


# Where a path counts

def test_every_path_is_one_rules_or_kept_or_unknown():
    from services.volume_collection import KEPT, MODELS_VOLUME, SAES_VOLUME, UNKNOWN, place

    models = {
        "2": [],
        "2/my-model": [("models", "2/my-model")],
        "2/my-model/model.safetensors": [("models", "2/my-model")],
        "2/my-model/checkpoints/a/b.pt": [("models", "2/my-model")],
        "base": [(KEPT, "base")],
        "base/ozera-nano/model.pt": [(KEPT, "base")],
        "2/bad name/x": [(UNKNOWN, "2/bad name")],
        "02/model/x": [(UNKNOWN, "02")],
        "generic/tinystories/raw.txt": [(UNKNOWN, "generic")],
        "tmp/x": [(UNKNOWN, "tmp")],
    }
    for path, expected in models.items():
        assert place(MODELS_VOLUME, path) == expected, path
    assert place(MODELS_VOLUME, "2", is_file=True) == [(UNKNOWN, "2")], "a file where a user's directory would be"

    saes = {
        "nano": [],
        "nano/layer_3_residual": [(KEPT, "nano")],
        "mini/layer_7_mlp_output/model.safetensors": [(KEPT, "mini")],
        "nano/layer_3_residual/atlas/nano--openwebtext/meta.json": [(KEPT, "nano")],
        "nano/layer_3_residual/atlas/nano--openwebtext.tmp/meta.json": [(KEPT, "nano"), ("atlas_tmp", "nano/layer_3_residual/atlas/nano--openwebtext.tmp")],
        f"nano/layer_3_residual/autointerp_jobs/{JOB}/plan.json": [(KEPT, "nano"), ("autointerp_jobs", f"nano/layer_3_residual/autointerp_jobs/{JOB}")],
        "nano/other": [(UNKNOWN, "nano/other")],
        "external": [],
        UPLOAD: [("sae_uploads", UPLOAD)],
        f"{UPLOAD}/model.safetensors": [("sae_uploads", UPLOAD)],
        f"{SHARED}/config.json": [("shared_saes", SHARED)],
        f"{SHARED}/{ATLAS}/communities/3.json": [("shared_saes", SHARED)],
        f"{SHARED}/{ATLAS}.tmp/communities/3.json": [("shared_saes", SHARED), ("atlas_tmp", f"{SHARED}/{ATLAS}.tmp")],
        f"{SHARED}/atlas/odd.tmp/x": [("shared_saes", SHARED), (UNKNOWN, f"{SHARED}/atlas/odd.tmp")],
        f"{SHARED}/autointerp_jobs/{JOB}/results/0.jsonl": [("shared_saes", SHARED), ("autointerp_jobs", f"{SHARED}/autointerp_jobs/{JOB}")],
        f"{SHARED}/autointerp_jobs/calibration/x": [("shared_saes", SHARED), (UNKNOWN, f"{SHARED}/autointerp_jobs/calibration")],
        # An upload from before names carried the user's ID is nobody's by the upload rule: reported with the shared ones
        "external/upload__old-name/model.safetensors": [("shared_saes", "external/upload__old-name")],
        "external/.hidden/x": [(UNKNOWN, "external/.hidden")],
        "circuits/graphs/circuit_20261119000000_ab12cd34/graph.json": [(KEPT, "circuits/graphs")],
        "circuits/transcoders/set/layer_0.safetensors": [(KEPT, "circuits/transcoders")],
        "circuits/else/x": [(UNKNOWN, "circuits/else")],
        "scratch/x": [(UNKNOWN, "scratch")],
    }
    for path, expected in saes.items():
        assert place(SAES_VOLUME, path) == expected, path


# Models

def test_model_folders_without_a_row_are_orphans_and_the_rest_are_left(world):
    from models.database import JobStatus

    live = _model(world, 1, "trained")
    _training_job(world, 1, "trained", JobStatus.COMPLETED)
    uploaded = _model(world, 2, "uploaded")
    _uploaded_model(world, 2, "uploaded")
    replaced = _model(world, 1, "old-one")
    failed = _model(world, 2, "broke")
    _training_job(world, 2, "broke", JobStatus.FAILED)
    running = _model(world, 3, "in-flight")
    _training_job(world, 3, "in-flight", JobStatus.RUNNING)
    queued = _model(world, 3, "waiting")
    _training_job(world, 3, "waiting", JobStatus.QUEUED)
    young = _model(world, 3, "just-now", age_days=1)
    gone_user = _model(world, 9, "nobodys")
    world.models.put("base/ozera-nano/model.pt", b"b" * 5000, 300)
    world.models.put("3/bad name/model.safetensors", b"?", 300)
    world.models.put("notes.txt", b"?", 300)
    before = dict(world.models.files)

    report = _collect()
    rule = report["rules"]["models"]
    assert (rule["live"], rule["busy"], rule["young"], rule["removed"], rule["blocked"]) == (2, 2, 1, 0, None)
    found = _orphans(report, "models")
    assert set(found) == {replaced, failed, gone_user}
    assert found[replaced]["files"] == 2 and found[replaced]["bytes"] == 1002 and 59.9 < found[replaced]["age_days"] < 60.1
    assert "no completed training job and no uploaded model named old-one" in found[replaced]["reason"]
    assert "their model now is trained" in found[replaced]["reason"], "what replaced it"
    assert "job-2-broke-failed failed on" in found[failed]["reason"]
    assert found[gone_user]["reason"] == "no account has the ID 9"
    assert all(entry["state"] == "reported" for entry in found.values())
    assert report["kept"]["ozera-models"] == {"base": {"files": 1, "bytes": 5000}}
    assert {u["path"] for u in report["unknown"]} == {"3/bad name", "notes.txt"}
    assert world.models.files == before and world.models.removed == [], "a pass with the switch unset removes nothing"
    assert not any(path in found for path in (live, uploaded, running, queued, young))


def test_report_only_never_removes_however_many_passes(world):
    orphan = _model(world, 1, "old-one")
    start = datetime.utcnow()
    states = [_orphans(_collect(start + n * WEEK), "models")[orphan]["state"] for n in range(4)]
    assert states == ["reported", "confirmed", "confirmed", "confirmed"]
    assert world.models.removed == [] and len(world.models.files) == 2
    assert _collect(start + 4 * WEEK)["removing"] == []


def test_the_switch_removes_exactly_what_an_earlier_report_listed(world):
    from models.database import JobStatus, MaintenanceTask

    _switch(world, "models")
    live = _model(world, 1, "trained")
    _training_job(world, 1, "trained", JobStatus.COMPLETED)
    running = _model(world, 3, "in-flight")
    _training_job(world, 3, "in-flight", JobStatus.RUNNING)
    young = _model(world, 3, "just-now", age_days=1)
    reported = {_model(world, 1, "old-one"), _model(world, 2, "broke")}
    world.models.put("base/ozera-nano/model.pt", b"b", 300)

    start = datetime.utcnow()
    first = _collect(start)
    assert first["removing"] == ["models"] and set(_orphans(first, "models")) == reported
    assert world.models.removed == [], "the pass that first reports a folder never removes it"
    assert world.db.get(MaintenanceTask, "collect").cursor["rules"]["models"]["orphans"][0]["state"] == "reported", "the report is the task's cursor"

    # Before the next pass a new orphan appears: it wasn't in the report a person read
    late = _model(world, 2, "appeared-later", age_days=30)
    # A pass too soon after the report removes nothing either
    assert _orphans(_collect(start + timedelta(days=3)), "models")[sorted(reported)[0]]["state"] == "reported"
    assert world.models.removed == []

    second = _collect(start + WEEK)
    found = _orphans(second, "models")
    assert {path for path, entry in found.items() if entry["state"] == "removed"} == reported and second["rules"]["models"]["removed"] == 2
    assert sorted(world.models.removed) == sorted("/" + path for path in reported)
    assert found[late]["state"] == "reported" and found[young]["state"] == "reported", "now old enough to report, and only that"
    remaining = {path.rsplit("/", 1)[0] for path in world.models.files}
    assert remaining == {live, running, young, late, "base/ozera-nano"}

    third = _collect(start + 2 * WEEK)
    assert {path for path, entry in _orphans(third, "models").items() if entry["state"] == "removed"} == {late, young}
    assert {path.rsplit("/", 1)[0] for path in world.models.files} == {live, running, "base/ozera-nano"}


def test_a_folder_that_changed_or_got_its_row_back_is_not_removed(world):
    _switch(world, "models")
    changed, claimed, vanished = _model(world, 1, "changed"), _model(world, 2, "claimed"), _model(world, 3, "vanished")
    start = datetime.utcnow()
    _collect(start)

    # Written to since the report: reported again as it is now, and waited on again
    world.models.put(f"{changed}/extra.bin", b"new" * 10, age_days=20)
    # Uploaded again under the same name
    _uploaded_model(world, 2, "claimed")
    del world.models.files[f"{vanished}/model.safetensors"], world.models.files[f"{vanished}/metadata.json"]
    second = _collect(start + WEEK)
    found = _orphans(second, "models")
    assert world.models.removed == [] and set(found) == {changed}
    assert found[changed]["state"] == "reported" and found[changed]["files"] == 3
    assert second["rules"]["models"]["live"] == 1

    third = _orphans(_collect(start + 2 * WEEK), "models")
    assert third[changed]["state"] == "removed" and world.models.removed == ["/" + changed]


def test_a_row_or_a_write_that_arrives_during_the_pass_stops_the_removal(world):
    from services import volume_collection

    _switch(world, "models")
    raced, written = _model(world, 1, "raced"), _model(world, 2, "written")
    start = datetime.utcnow()
    _collect(start)

    read_facts, calls = volume_collection.read_facts, []

    def facts_with_a_new_row():
        calls.append(1)
        if len(calls) == 2:
            # Between the pass's listing and the removal, the user uploads a model of that name
            _uploaded_model(world, 1, "raced")
        return read_facts()

    relist = volume_collection._relist

    async def relist_after_a_write(volume, path):
        if path == written:
            world.models.put(f"{written}/model.safetensors", b"n" * 2000, age_days=0)
        return await relist(volume, path)

    world.monkeypatch.setattr(volume_collection, "read_facts", facts_with_a_new_row)
    world.monkeypatch.setattr(volume_collection, "_relist", relist_after_a_write)
    found = _orphans(_collect(start + WEEK), "models")
    assert world.models.removed == [] and len(world.models.files) == 4
    assert found[raced]["state"] == "reported" and "no longer an orphan" in found[raced]["note"]
    assert found[written]["state"] == "reported" and found[written]["note"] == "changed since it was listed" and found[written]["bytes"] == 2002


# The SAE volume

def test_an_uploaded_sae_without_a_row_is_an_orphan_and_shared_weights_are_only_reported(world):
    _switch(world, "sae_uploads")
    mine = _sae(world, UPLOAD)
    _sae_row(world, 1, "upload__u1-mine")
    orphan = _sae(world, "external/upload__u2-replaced")
    world.saes.put(f"{orphan}/{ATLAS}/meta.json", b"{}", 60)
    busy = _sae(world, "external/upload__u3-atlas-running")
    _atlas_job(world, busy)
    explaining = _sae(world, "external/upload__u3-explaining")
    _autointerp_job(world, explaining, status="running")
    young = _sae(world, "external/upload__u3-new", age_days=2)
    shared = _sae(world, SHARED)
    _sae_row(world, 2, SHARED.split("/")[1], source="gemma_scope")
    unreferenced = _sae(world, "external/EleutherAI--sae-SmolLM2-135M-64x__layers_3_mlp")
    legacy = _sae(world, "external/upload__old-name")
    world.saes.put("nano/layer_3_residual/model.safetensors", b"n" * 100, 300)
    world.saes.put("circuits/transcoders/set/layer_0.safetensors", b"t" * 100, 300)
    world.saes.put("circuits/graphs/circuit_20261119000000_ab12cd34/graph.json", b"{}", 300)
    world.saes.put("scratch/file", b"?", 300)

    start = datetime.utcnow()
    first = _collect(start)
    uploads, shared_rule = first["rules"]["sae_uploads"], first["rules"]["shared_saes"]
    assert set(_orphans(first, "sae_uploads")) == {orphan} and (uploads["live"], uploads["busy"], uploads["young"]) == (1, 2, 1)
    assert _orphans(first, "sae_uploads")[orphan]["files"] == 4 and _orphans(first, "sae_uploads")[orphan]["reason"] == "no user's SAE list has it and no stored result reads it"
    assert set(_orphans(first, "shared_saes")) == {unreferenced, legacy} and shared_rule["live"] == 1 and shared_rule["removes"] is False
    assert set(first["kept"]["ozera-saes"]) == {"nano", "circuits/transcoders", "circuits/graphs"}
    assert [u["path"] for u in first["unknown"]] == ["scratch"]
    assert world.saes.removed == []

    second = _collect(start + WEEK)
    assert world.saes.removed == ["/" + orphan], "the upload nobody has; never the shared weights nobody has"
    assert {e["state"] for e in _orphans(second, "shared_saes").values()} == {"reported"}
    for kept in (mine, busy, explaining, young, shared, unreferenced, legacy):
        assert f"{kept}/model.safetensors" in world.saes.files, kept
    assert "nano/layer_3_residual/model.safetensors" in world.saes.files and "scratch/file" in world.saes.files


def test_shared_weights_are_never_removed_whatever_the_switch_says(world):
    from services import volume_collection

    orphan_upload = _sae(world, "external/upload__u2-replaced")
    unreferenced = _sae(world, SHARED)
    start = datetime.utcnow()
    for value in ("shared_saes", "sae_uploads,shared_saes", "all", "on", "true", "sae_uploads, modls"):
        _switch(world, value)
        assert volume_collection.delete_switch()[0] == frozenset()
        report = _collect(start)
        assert report["removing"] == [] and "nothing is removed" in report["errors"][0]
    report = _collect(start + WEEK)
    assert world.saes.removed == [] and _orphans(report, "sae_uploads")[orphan_upload]["state"] == "confirmed"
    assert _orphans(report, "shared_saes")[unreferenced]["state"] == "reported"
    with pytest.raises(RuntimeError):
        asyncio.run(volume_collection._remove(world.saes, volume_collection.RULES["shared_saes"], unreferenced))
    assert world.saes.removed == []


def test_shared_weights_nobody_lists_raise_no_alarm(world):
    """Shared weights are often in nobody's list: with no removal to guard, six of six without a row is no "wrong database" error."""
    shared = [_sae(world, f"external/EleutherAI--sae-SmolLM2-135M-64x__layers_{i}_mlp") for i in range(6)]
    report = _collect(datetime.utcnow())
    rule = report["rules"]["shared_saes"]
    assert report["errors"] == [] and rule["blocked"] is None
    assert set(_orphans(report, "shared_saes")) == set(shared) and rule["removes"] is False


def test_an_sae_that_stored_results_read_is_in_use(world):
    """An SAE in nobody's list that explanations, community names or a finished atlas read is live, shared or uploaded; the upload nothing reads goes."""
    _switch(world, "sae_uploads")
    shared = _sae(world, SHARED)
    for feature in (1, 2):
        _explanation(world, shared, feature)
    named = _sae(world, "external/upload__u2-named")
    _community_name(world, named)
    atlas = _sae(world, "external/upload__u2-atlas")
    _atlas_job(world, atlas, status="completed")
    plain = _sae(world, "external/upload__u2-plain")
    lonely = _sae(world, "external/EleutherAI--sae-SmolLM2-135M-64x__layers_3_mlp")

    start = datetime.utcnow()
    first = _collect(start)
    assert set(_orphans(first, "shared_saes")) == {lonely} and first["rules"]["shared_saes"]["live"] == 1
    assert set(_orphans(first, "sae_uploads")) == {plain} and first["rules"]["sae_uploads"]["live"] == 2
    from services import volume_collection

    facts = volume_collection.read_facts()
    assert facts.results == {shared: "2 feature explanations", named: "a community name", atlas: "a finished atlas"}
    assert volume_collection.judge(volume_collection.RULES["shared_saes"], shared, facts, start) == (
        volume_collection.LIVE, "in no user's SAE list, but 2 feature explanations read it")

    _collect(start + WEEK)
    assert world.saes.removed == ["/" + plain]
    for kept in (shared, named, atlas, lonely):
        assert f"{kept}/model.safetensors" in world.saes.files, kept


def test_a_stored_result_whose_sae_cannot_be_placed_removes_nothing(world):
    """A result row naming its SAE somewhere other than the SAE volume: which folder it reads is unknown, so nothing is removed."""
    _switch(world, "sae_uploads")
    plain = _sae(world, "external/upload__u2-plain")
    start = datetime.utcnow()
    _collect(start)
    _explanation(world, plain, sae_key="s3://elsewhere/sae")
    with pytest.raises(RuntimeError):
        _collect(start + WEEK)
    assert world.saes.removed == []


def test_an_unfinished_atlas_is_an_orphan_once_no_job_is_computing_it(world):
    _switch(world, "atlas_tmp")
    _sae(world, SHARED)
    _sae_row(world, 1, SHARED.split("/")[1], source="gemma_scope")
    world.saes.put(f"{SHARED}/{ATLAS}/meta.json", b"{}", 60)
    stale = f"{SHARED}/atlas/gemma-3-270m--wikitext.tmp"
    world.saes.put(f"{stale}/features/0.json", b"f" * 300, 10)
    world.saes.put(f"{stale}/communities/0.json", b"c" * 200, 10)
    computing = f"{SHARED}/{ATLAS}.tmp"
    world.saes.put(f"{computing}/features/0.json", b"f", 10)
    _atlas_job(world, SHARED, "running")
    fresh = "nano/layer_3_residual/atlas/nano--openwebtext.tmp"
    world.saes.put(f"{fresh}/features/0.json", b"f", 0.1)
    builtin = "mini/layer_7_residual/atlas/mini--tinystories.tmp"
    world.saes.put(f"{builtin}/features/0.json", b"f", 40)
    world.saes.put("mini/layer_7_residual/model.safetensors", b"m", 300)
    odd = f"{SHARED}/atlas/odd.tmp"
    world.saes.put(f"{odd}/x", b"?", 300)

    start = datetime.utcnow()
    first = _collect(start)
    rule = first["rules"]["atlas_tmp"]
    assert set(_orphans(first, "atlas_tmp")) == {stale, builtin} and (rule["busy"], rule["young"]) == (1, 1)
    assert _orphans(first, "atlas_tmp")[stale]["bytes"] == 500
    assert [u["path"] for u in first["unknown"]] == [odd]

    _collect(start + WEEK)
    assert sorted(world.saes.removed) == sorted(["/" + stale, "/" + builtin])
    for kept in (f"{SHARED}/{ATLAS}/meta.json", f"{computing}/features/0.json", f"{fresh}/features/0.json", f"{odd}/x",
                 "mini/layer_7_residual/model.safetensors", f"{SHARED}/model.safetensors"):
        assert kept in world.saes.files, kept


def test_an_autointerp_jobs_folder_goes_thirty_days_after_its_job_ended(world):
    _switch(world, "autointerp_jobs")
    _sae(world, SHARED)
    _sae_row(world, 1, SHARED.split("/")[1], source="gemma_scope")
    ids = [f"autointerp_2026100112000{i}_0a1b2c3d" for i in range(6)]
    old = _autointerp_job(world, SHARED, ids[0], "completed", 45)
    failed = _autointerp_job(world, "nano/layer_3_residual", ids[1], "failed", 31)
    recent = _autointerp_job(world, SHARED, ids[2], "completed", 10)
    running = _autointerp_job(world, SHARED, ids[3], "running")
    no_row = f"{SHARED}/autointerp_jobs/{ids[4]}"
    # Its job ended long ago, but something wrote to the folder since
    touched = _autointerp_job(world, SHARED, ids[5], "completed", 45)
    for folder in (old, failed, recent, running, no_row):
        world.saes.put(f"{folder}/plan.json", b"{}", 50)
        world.saes.put(f"{folder}/results/0.jsonl", b"r" * 100, 50)
    world.saes.put(f"{touched}/plan.json", b"{}", 3)
    calibration = f"{SHARED}/autointerp_jobs/calibration"
    world.saes.put(f"{calibration}/plan.json", b"{}", 300)

    start = datetime.utcnow()
    first = _collect(start)
    rule = first["rules"]["autointerp_jobs"]
    assert set(_orphans(first, "autointerp_jobs")) == {old, failed}
    # The six orphans-by-design of a busy month would trip a share guard: this rule has none, each orphan has its own row
    assert (rule["live"], rule["busy"], rule["left"], rule["young"], rule["blocked"]) == (1, 1, 1, 1, None)
    assert f"job {ids[0]} completed on" in _orphans(first, "autointerp_jobs")[old]["reason"]
    assert [u["path"] for u in first["unknown"]] == [calibration]

    _collect(start + WEEK)
    assert sorted(world.saes.removed) == sorted(["/" + old, "/" + failed])
    for kept in (recent, running, no_row, touched, calibration):
        assert f"{kept}/plan.json" in world.saes.files, kept


def test_what_is_inside_a_removed_upload_goes_with_it(world):
    _switch(world, "sae_uploads,atlas_tmp,autointerp_jobs")
    orphan = _sae(world, "external/upload__u2-replaced")
    world.saes.put(f"{orphan}/{ATLAS}.tmp/features/0.json", b"f", 60)
    job = _autointerp_job(world, orphan, finished_days_ago=45)
    world.saes.put(f"{job}/plan.json", b"{}", 60)
    start = datetime.utcnow()
    _collect(start)
    report = _collect(start + WEEK)
    assert world.saes.removed == ["/" + orphan] and not world.saes.files
    assert _orphans(report, "atlas_tmp")[f"{orphan}/{ATLAS}.tmp"]["note"] == "with the SAE's folder it was in"
    assert report["rules"]["sae_uploads"]["removed"] == 1 and report["rules"]["atlas_tmp"]["removed"] == 0


# The guards

def test_nothing_is_removed_when_most_folders_look_like_orphans(world):
    from models.database import JobStatus

    _switch(world, "models,sae_uploads")
    # Another database than the volume's: one model it knows, five it doesn't
    known = _model(world, 1, "known")
    _training_job(world, 1, "known", JobStatus.COMPLETED)
    strangers = [_model(world, 2, f"model-{i}") for i in range(5)]
    uploads = [_sae(world, f"external/upload__u{i}-x") for i in range(1, 7)]
    start = datetime.utcnow()
    for n in range(3):
        report = _collect(start + n * WEEK)
        assert report["rules"]["models"]["blocked"] == "mass" and report["rules"]["sae_uploads"]["blocked"] == "mass"
        assert len(report["errors"]) == 2 and "wrong database" in report["errors"][0]
    assert set(_orphans(report, "models")) == set(strangers), "listed, so a person can look"
    assert world.models.removed == [] and world.saes.removed == []
    assert len(world.models.files) == 12 and len(world.saes.files) == 18

    # Under the floor, or under the share, it is ordinary garbage: four of five, then five of eleven
    for volume in (world.models, world.saes):
        volume.files.clear()
        volume.times.clear()
    world.db.execute(__import__("sqlalchemy").text("DELETE FROM maintenance_tasks"))
    world.db.commit()
    few = [_model(world, 2, f"model-{i}") for i in range(4)]
    _model(world, 1, "known")
    _collect(start)
    assert _collect(start + WEEK)["rules"]["models"]["removed"] == 4 and sorted(world.models.removed) == sorted("/" + p for p in few)
    world.models.removed.clear()
    many = [_model(world, 3, f"gone-{i}") for i in range(5)]
    for i in range(5):
        _model(world, 1, f"kept-{i}")
        _training_job(world, 1, f"kept-{i}", JobStatus.COMPLETED)
    _collect(start + 2 * WEEK)
    report = _collect(start + 3 * WEEK)
    assert report["rules"]["models"]["blocked"] is None and sorted(world.models.removed) == sorted("/" + p for p in many)


def test_a_database_that_cannot_be_read_removes_nothing(world):
    from services import volume_collection

    _switch(world, "models,sae_uploads,atlas_tmp,autointerp_jobs")
    orphan = _model(world, 1, "old-one")
    upload = _sae(world, "external/upload__u2-replaced")
    start = datetime.utcnow()
    _collect(start)

    def broken():
        raise RuntimeError("the database can't be reached")

    read_facts = volume_collection.read_facts
    world.monkeypatch.setattr(volume_collection, "read_facts", broken)
    with pytest.raises(RuntimeError, match="finished with errors"):
        _collect(start + WEEK)
    from models.database import MaintenanceTask

    world.db.expire_all()
    report = world.db.get(MaintenanceTask, "collect").cursor
    assert {rule["blocked"] for rule in report["rules"].values()} == {"database"} and "Couldn't read the database" in report["errors"][0]
    assert world.models.removed == [] and world.saes.removed == []
    assert _orphans(report, "models")[orphan]["first_seen"] == start.isoformat(), "what was reported stays reported"

    # Read for the pass, then unreadable at the last check before a removal
    calls = []

    def breaks_at_the_recheck():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the database can't be reached")
        return read_facts()

    world.monkeypatch.setattr(volume_collection, "read_facts", breaks_at_the_recheck)
    with pytest.raises(RuntimeError, match="finished with errors"):
        _collect(start + 2 * WEEK)
    assert world.models.removed == [] and world.saes.removed == [] and len(calls) == 3

    world.monkeypatch.setattr(volume_collection, "read_facts", read_facts)
    _collect(start + 3 * WEEK)
    assert world.models.removed == ["/" + orphan] and world.saes.removed == ["/" + upload]


def test_a_job_row_that_cannot_be_placed_blocks_the_pass(world):
    from models.database import AtlasJob

    _switch(world, "sae_uploads")
    _sae(world, "external/upload__u2-replaced")
    world.db.add(AtlasJob(
        job_id="atlas_odd", user_id=1, model_id="m", sae={}, sae_name="x", atlas_key="somewhere/else", corpus="c", tokens=1,
        status="running", cost_usd=1, estimated_seconds=1,
    ))
    world.db.commit()
    start = datetime.utcnow()
    for n in range(2):
        with pytest.raises(RuntimeError):
            _collect(start + n * WEEK)
    assert world.saes.removed == [], "a running job it can't place might be working in any folder"


def test_a_volume_that_cannot_be_listed_or_written_fails_the_pass_and_removes_nothing_else(world):
    _switch(world, "models,sae_uploads")
    orphan = _model(world, 1, "old-one")
    upload = _sae(world, "external/upload__u2-replaced")
    start = datetime.utcnow()
    _collect(start)

    world.saes.fail_list = True
    world.models.fail_remove = True
    with pytest.raises(RuntimeError, match="Couldn't list ozera-saes"):
        _collect(start + WEEK)
    from models.database import MaintenanceTask

    world.db.expire_all()
    report = world.db.get(MaintenanceTask, "collect").cursor
    assert report["rules"]["sae_uploads"]["blocked"] == "listing" and set(_orphans(report, "sae_uploads")) == {upload}
    assert _orphans(report, "models")[orphan]["note"].startswith("couldn't be removed")
    assert world.models.removed == [] and world.saes.removed == []

    world.saes.fail_list = world.models.fail_remove = False
    _collect(start + 2 * WEEK)
    assert world.models.removed == ["/" + orphan] and world.saes.removed == ["/" + upload]


def test_a_pass_removes_a_bounded_number_of_folders(world):
    from services import volume_collection

    _switch(world, "models")
    world.monkeypatch.setattr(volume_collection, "MAX_DELETES", 2)
    for i in range(4):
        _model(world, i + 1, "gone")
    for i in range(5):
        from models.database import JobStatus

        _model(world, 1, f"kept-{i}")
        _training_job(world, 1, f"kept-{i}", JobStatus.COMPLETED)
    start = datetime.utcnow()
    _collect(start)
    report = _collect(start + WEEK)
    assert len(world.models.removed) == 2 and report["rules"]["models"]["removed"] == 2
    waiting = [e for e in _orphans(report, "models").values() if e["state"] == "confirmed"]
    assert len(waiting) == 2 and all("next time" in e["note"] for e in waiting)
    _collect(start + 2 * WEEK)
    assert len(world.models.removed) == 4


def test_only_a_rules_own_folders_can_be_removed(world):
    from services.volume_collection import RULES, _remove

    world.models.put("base/ozera-nano/model.pt", b"b", 300)
    world.saes.put("nano/layer_3_residual/model.safetensors", b"n", 300)
    refused = [
        ("models", "base/ozera-nano"), ("models", "base"), ("models", "2"), ("models", "2/name/model.safetensors"), ("models", "/2/name"),
        ("models", "2/name/"), ("models", "2/../3"), ("models", "2/.."), ("models", ""), ("models", "generic/tinystories"),
        ("sae_uploads", "external"), ("sae_uploads", SHARED), ("sae_uploads", "external/upload__u1-x/../.."), ("sae_uploads", "nano/layer_3_residual"),
        ("sae_uploads", "external/upload__old-name"), ("atlas_tmp", f"{SHARED}/{ATLAS}"), ("atlas_tmp", "nano/layer_3_residual"),
        ("atlas_tmp", f"{SHARED}/atlas"), ("autointerp_jobs", f"{SHARED}/autointerp_jobs"), ("autointerp_jobs", f"{SHARED}/autointerp_jobs/calibration"),
        ("autointerp_jobs", "circuits/graphs/circuit_20261119000000_ab12cd34"), ("shared_saes", SHARED),
    ]
    for rule, path in refused:
        for volume in (world.models, world.saes):
            with pytest.raises(RuntimeError, match="Refusing"):
                asyncio.run(_remove(volume, RULES[rule], path))
    assert world.models.removed == [] and world.saes.removed == []
    assert len(world.models.files) == 1 and len(world.saes.files) == 1


# Whose volumes they are

def test_a_development_backend_takes_no_lease_and_lists_nothing(world):
    from models.database import MaintenanceTask
    from services import maintenance, volume_collection

    _switch(world, "models,sae_uploads,atlas_tmp,autointerp_jobs")
    _model(world, 1, "old-one")
    _sae(world, "external/upload__u2-replaced")
    task = dataclasses.replace(next(t for t in maintenance.TASKS if t.name == "collect"), every=0)
    assert task.storage, "gated like every task that removes stored things"

    # backend/.env as it is: not production, and not told its store is the database's own
    world.monkeypatch.delenv("RUNS_MAINTENANCE", raising=False)
    world.monkeypatch.setenv("APP_ENV", "development")
    assert asyncio.run(maintenance.run_task(task)) is False
    assert _collect() == {"skipped": "this backend's store isn't the database's own"}, "called outright, it still does nothing"
    assert world.db.query(MaintenanceTask).count() == 0
    assert world.models.listed == [] and world.saes.listed == [] and world.models.removed == [] and world.saes.removed == []

    # The backend whose volumes they are: the task runs under its lease, and its report is the cursor
    world.monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    assert asyncio.run(maintenance.run_task(task)) is True
    row = world.db.query(MaintenanceTask).one()
    assert row.name == "collect" and row.last_ok_at is not None and set(row.cursor["rules"]) == set(volume_collection.RULES)
    assert world.models.listed == ["/"] and world.saes.listed == ["/"] and world.models.removed == []


def test_a_pass_walks_only_the_volumes_it_is_given(world):
    _switch(world, "models")
    _model(world, 1, "old-one")
    _sae(world, "external/upload__u2-replaced")
    start = datetime.utcnow()
    report = _collect(start, volumes={"models": world.models})
    assert world.saes.listed == [] and report["rules"]["sae_uploads"]["blocked"] == "not walked"
    assert set(_orphans(report, "models")) == {"1/old-one"}


def test_the_tests_volumes_are_stand_ins():
    """No test can list or remove a folder of a real volume: every handle the backend's own code reaches is in memory."""
    from services import atlas_store, modal_volumes, volume_collection

    def stand_in(volume) -> bool:
        return type(volume).__name__ == "FakeVolume" and type(volume).__module__.endswith("conftest")

    assert stand_in(modal_volumes.models_volume) and stand_in(modal_volumes.datasets_volume) and stand_in(atlas_store._saes_volume())
    assert set(volume_collection._volumes()) == {"models", "saes"} and all(stand_in(volume) for volume in volume_collection._volumes().values())
