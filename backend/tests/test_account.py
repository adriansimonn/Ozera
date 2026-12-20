"""
Account deletion (services/account.py, api/account.py, the `accounts` maintenance task;
STORAGE_PLAN.md's Phase 7): after it, no row, no object and no folder of the account remains
but the ledger; shared results stay with no author; another account is untouched, whatever its
ID starts with; a token of the deleted login is refused at every moment and never makes a row;
the same email signing up again gets a new, empty account; nothing reports success early.
Run from backend/: python -m pytest tests/test_account.py

On SQLite by default; with RUNS_TEST_DATABASE_URL set to an empty scratch Postgres database the
same tests run there (see tests/test_runs.py).

No test reaches Supabase: its admin API is tests/conftest.py's stand-in, and the real client is
only ever given a transport that answers in this process.
"""

import asyncio
import os
import sys
import uuid
from datetime import datetime, timedelta
from decimal import Decimal

from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_assistant_stored_runs import _every_kind  # noqa: E402
from tests.test_generation_store import gen  # noqa: E402, F401
from tests.test_run_kinds import labs  # noqa: E402, F401
from tests.test_runs import _run, app  # noqa: E402, F401
from tests.test_diff import CUSTOM  # noqa: E402

SHARED_SAE = "EleutherAI--sae-pythia__layers_6"
SHARED_DIR = f"/saes/external/{SHARED_SAE}"
ATLAS = "atlas/gemma-3-270m--openwebtext"
# Every table that holds a user's rows, and what becomes of them
LEDGER = {"credit_balances", "transactions"}
SHARED = {"feature_explanations", "community_names", "generation_tests", "atlas_jobs", "autointerp_jobs"}


@pytest.fixture()
def world(labs, gen, supabase_logins, file_volumes, monkeypatch):  # noqa: F811
    """
    The app with every instrument stood in for (tests/test_run_kinds.py's labs) and Generate
    (gen), each user with a Supabase login in the stand-in. Adds to the namespace: logins (the
    stand-in admin API), models, datasets and saes (the stand-in volumes), tokens.
    """
    from middleware import auth_middleware
    from models.database import User

    world = labs
    world.logins, world.models, world.datasets, world.saes = supabase_logins, file_volumes.models, file_volumes.datasets, world.volume
    world.tokens = {}
    monkeypatch.setattr(auth_middleware, "verify_supabase_token", lambda token: world.tokens.get(token))
    for user in world.db.query(User).all():
        _login(world, user.id)
    return world


def _login(world, user_id: int = None, email: str = None) -> str:
    """A Supabase login (a new ID) and a token of it: linked to the user's row when one is given. Returns the token."""
    from models.database import User

    sub = str(uuid.uuid4())
    if user_id is not None:
        user = world.db.get(User, user_id)
        user.supabase_user_id = sub
        email = user.email
        world.db.commit()
    world.logins.logins.add(sub)
    token = f"token-{sub}"
    world.tokens[token] = {"sub": sub, "email": email, "user_metadata": {"full_name": "Someone"}}
    return token


def _real_sign_in(world) -> None:
    """Requests are signed in by their token from here on (the fixture's stand-in user is dropped)."""
    import api.main as main
    from middleware.auth_middleware import get_current_user

    main.app.dependency_overrides.pop(get_current_user, None)


def _as(world, user_id: int) -> None:
    world.current["user"] = user_id


def _add_user(world, user_id: int, email: str) -> None:
    from models.database import CreditBalance, User

    world.db.add(User(id=user_id, email=email, is_active=True))
    world.db.commit()
    world.db.add(CreditBalance(user_id=user_id, balance_usd=10, reserved_usd=0))
    world.db.commit()
    _login(world, user_id)


def _job_id(user_id: int) -> str:
    return f"circuit_{20261201000000 + user_id}_{user_id:08x}"


def _fill(world, user_id: int) -> dict:
    """
    Everything an account can hold besides runs made through the routes: files on the three
    volumes, a graph still on the SAE volume, and a row in every table. Returns what was made.
    """
    from models.database import (
        AssistantChat, AssistantFreeUsage, AssistantMessage, AtlasJob, AutointerpJob, CircuitJob, CommunityName, FeatureExplanation,
        FeatureHypothesis, GenerationTest, JobStatus, Probe, TrainingJob, Transaction, TransactionType, UploadedModel, UserExternalSAE,
    )
    from services.runs import usage

    db = world.db
    upload = f"upload__u{user_id}-mine"
    own_dir = f"/saes/external/{upload}"
    for path in (f"{user_id}/my-model/model.pt", f"{user_id}/my-model/config.json", f"{user_id}/uploaded/model.safetensors"):
        world.models.put(path, b"m" * 100)
    for path in (f"{user_id}/ds-{user_id}/raw.txt", f"{user_id}/ds-{user_id}/metadata.json"):
        world.datasets.put(path, b"d" * 100)
    for path in ("model.safetensors", "config.json", f"{ATLAS}/meta.json", f"autointerp_jobs/autointerp_20261201000000_{user_id:08x}/plan.json"):
        world.saes.put(f"external/{upload}/{path}", b"s" * 100)
    world.saes.put(f"circuits/graphs/{_job_id(user_id)}/graph.json", b"{}")

    job = TrainingJob(
        job_id=f"job-fill-{user_id}", user_id=user_id, dataset_id=f"ds-{user_id}", dataset_name="my diary", model_config="nano", model_name="my-model",
        epochs=1, batch_size=8, learning_rate=1e-3, seq_len=64, status=JobStatus.COMPLETED, estimated_cost_usd=1, estimated_minutes=1,
        reserved_credits_usd=0, completed_at=datetime.utcnow(),
    )
    db.add(job)
    db.commit()
    db.add_all([
        Transaction(user_id=user_id, amount_usd=20, transaction_type=TransactionType.CREDIT_PURCHASE, description="Credit purchase: $20.00",
                    stripe_payment_intent_id=f"pi_{user_id}"),
        Transaction(user_id=user_id, amount_usd=Decimal("-0.05"), transaction_type=TransactionType.CIRCUIT_CHARGE,
                    description="Circuit graph (gemma-3-270m): my secret plan for the harbor"),
        Transaction(user_id=user_id, amount_usd=Decimal("-1.25"), transaction_type=TransactionType.TRAINING_CHARGE,
                    description=f"Training job job-fill-{user_id} on A10G - 1.0 min", training_job_id=job.job_id),
        Transaction(user_id=user_id, amount_usd=Decimal("-0.10"), transaction_type=TransactionType.SAE_CHARGE, description=f"SAE upload ({upload})"),
        UploadedModel(model_id="uploaded", user_id=user_id, name="uploaded", file_size_bytes=100),
        UserExternalSAE(user_id=user_id, sae_id=upload, source="user_upload", display_name="mine"),
        UserExternalSAE(user_id=user_id, sae_id=SHARED_SAE, source="huggingface", display_name="Pythia"),
        Probe(user_id=user_id, name="my probe", model_id="nano", layer=2, pooling="last", method="logreg", hidden_dim=4, weights=b"\x00" * 16, bias=0.0, bytes=300),
        AssistantFreeUsage(user_id=user_id, day=datetime.utcnow().date(), count=3),
        CircuitJob(job_id=_job_id(user_id), user_id=user_id, model_id="gemma-3-270m", transcoders="set", prompt="my secret plan for the harbor",
                   status="completed", cost_usd=Decimal("0.05"), estimated_seconds=30, graph_moved=False),
    ])
    chat = AssistantChat(user_id=user_id, title="My chat", model="claude-haiku-5-5")
    db.add(chat)
    db.commit()
    db.add_all([
        AssistantMessage(chat_id=chat.id, seq=0, turn=0, role="user", content=[{"type": "text", "text": "hello"}], bytes=40),
        AssistantMessage(chat_id=chat.id, seq=1, turn=0, role="assistant", content=[{"type": "text", "text": "hi"}], bytes=40),
    ])

    def explanation(directory: str, feature: int) -> FeatureExplanation:
        return FeatureExplanation(
            atlas_key=f"{directory}/{ATLAS}", sae_key=directory, model_id="gemma-3-270m", corpus="openwebtext", feature=feature,
            explanation="fires on harbors", explainer_model="e", scorer_model="s", prompt_version=1, examples_version=1, status="scored", user_id=user_id,
        )

    shared_explanation, own_explanation = explanation(SHARED_DIR, 1000 + user_id), explanation(own_dir, 7)
    hypothesis = FeatureHypothesis(
        user_id=user_id, atlas_key=f"{SHARED_DIR}/{ATLAS}", sae_key=SHARED_DIR, model_id="gemma-3-270m", corpus="openwebtext", feature=5,
        text="my own guess", scorer_model="s", prompt_version=1, examples_version=1, status="scored",
    )
    db.add_all([shared_explanation, own_explanation, hypothesis])
    db.commit()

    def test(directory: str, **of) -> GenerationTest:
        return GenerationTest(
            user_id=user_id, atlas_key=f"{directory}/{ATLAS}", sae_key=directory, model_id="gemma-3-270m", corpus="openwebtext", feature=5,
            text="tested text", generator_model="g", prompt_version=1, threshold=0.5, maximum=1.0, texts=[], **of,
        )

    def name(directory: str) -> CommunityName:
        return CommunityName(
            atlas_key=f"{directory}/{ATLAS}", sae_key=directory, model_id="gemma-3-270m", corpus="openwebtext", atlas_created_at="2026-12-01",
            community=user_id, name="harbors", namer_model="n", prompt_version=1, explained=3, size=5, user_id=user_id,
        )

    def atlas_job(directory: str, tag: str) -> AtlasJob:
        return AtlasJob(
            job_id=f"atlas_{tag}_{user_id}", user_id=user_id, model_id="gemma-3-270m", sae={"kind": "external", "sae_id": directory.split("/")[-1]},
            sae_name="an SAE", atlas_key=f"{directory}/{ATLAS}", corpus="openwebtext", tokens=1000, status="completed", cost_usd=1, estimated_seconds=60,
        )

    def autointerp_job(directory: str, tag: str) -> AutointerpJob:
        return AutointerpJob(
            job_id=f"autointerp_{tag}_{user_id}", user_id=user_id, model_id="gemma-3-270m", sae={"kind": "external", "sae_id": directory.split("/")[-1]},
            sae_name="an SAE", atlas_key=f"{directory}/{ATLAS}", corpus="openwebtext", explainer_model="e", scorer_model="s", selection={},
            features=10, scored=5, controls=2, status="completed", cost_usd=1,
        )

    db.add_all([
        test(SHARED_DIR, hypothesis_id=hypothesis.id), test(SHARED_DIR, explanation_id=shared_explanation.id), test(own_dir, explanation_id=own_explanation.id),
        name(SHARED_DIR), name(own_dir), atlas_job(SHARED_DIR, "shared"), atlas_job(own_dir, "own"),
        autointerp_job(SHARED_DIR, "shared"), autointerp_job(own_dir, "own"),
    ])
    db.commit()
    usage.ensure(db, user_id)
    usage.set_slot(db, user_id, "sae", 200)
    usage.set_slot(db, user_id, "dataset", 200)
    db.commit()
    return {"upload": upload, "shared_explanation": shared_explanation.id, "own_explanation": own_explanation.id, "chat": chat.id}


def _rows(world, user_id: int) -> dict[str, int]:
    """How many rows each table holds of a user (every table that has a user_id column)."""
    from sqlalchemy import func, select

    from models.database import Base

    world.db.expire_all()
    counts = {}
    for table in Base.metadata.sorted_tables:
        if "user_id" in table.c:
            counts[table.name] = world.db.execute(select(func.count()).select_from(table).where(table.c.user_id == user_id)).scalar()
    world.db.commit()
    return counts


def _keys(world, user_id: int) -> set[str]:
    return {key for key in world.blobs.objects if key.startswith(f"u/{user_id}/")}


def _files(volume, start: str) -> set[str]:
    return {path for path in volume.files if path.lstrip("/").startswith(start)}


def _user(world, user_id: int):
    from models.database import User

    world.db.expire_all()
    return world.db.get(User, user_id)


def _email(world, user_id: int) -> str:
    return _user(world, user_id).email


def _delete(world, user_id: int, email: str = None, status: int = 200, token: str = None) -> dict:
    _as(world, user_id)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = world.client.request("DELETE", "/account", json={"email": email if email is not None else _email(world, user_id)}, headers=headers)
    assert response.status_code == status, response.text
    return response.json()


def _sweep(world, after: timedelta = timedelta(0), fails: bool = False):
    from services import account

    now = datetime.utcnow() + after
    if fails:
        with pytest.raises(RuntimeError):
            asyncio.run(account.sweep(now))
        return None
    return asyncio.run(account.sweep(now))


def _settled():
    from services import account

    return account.SETTLE + timedelta(minutes=1)


# The whole of it

def test_deleting_an_account_leaves_nothing_of_it_but_the_ledger_and_everything_of_another(world):
    from models.database import (
        AtlasJob, AutointerpJob, CommunityName, CreditBalance, FeatureExplanation, GenerationTest, Run, RunInputRef, Transaction, TransactionType,
    )
    from services.runs import cache

    first, second = world.users
    # The second account's custom model, so it can run what the first can
    from models.database import JobStatus, TrainingJob

    world.db.add(TrainingJob(
        job_id="job-2", user_id=second, dataset_id="d", model_config="nano", model_name=CUSTOM, epochs=1, batch_size=8, learning_rate=1e-3,
        seq_len=64, status=JobStatus.COMPLETED, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=0, completed_at=datetime.utcnow(),
    ))
    world.db.commit()
    for models in _worker_models(world):
        models[(CUSTOM, second, "job-2")] = models[(CUSTOM, first, "job-1")]

    made = {}
    for user_id in (first, second):
        _as(world, user_id)
        runs = _every_kind(world)
        # One saved, so a pinned tree goes too; the rest are recent
        assert world.client.patch(f"/runs/{runs['sweep']}", json={"saved": True}).status_code == 200
        # Saved inputs: the rows that sweep uses, and a concept whose run is gone, kept by its name alone
        rows = world.client.post("/inputs", json={"run_id": runs["sweep"], "name": "My rows"})
        lone = _run(world, "geometry")[1]["run_id"]
        concept = world.client.post("/inputs", json={"run_id": lone, "name": "My concept"})
        assert rows.status_code == 200 and concept.status_code == 200 and world.client.delete(f"/runs/{lone}").status_code == 200
        made[user_id] = {"runs": runs, "inputs": [rows.json()["id"], concept.json()["id"]], **_fill(world, user_id)}
    # A run that wasn't kept lives in this process's memory
    cache.put(cache.Entry(first, "sweep-unkept00", "sweep", None, {"x": 1}, {}, {}, kept=False, size=10))
    world.saes.put(f"external/{SHARED_SAE}/model.safetensors", b"shared")
    world.saes.put("nano/layer_3_residual/model.pt", b"builtin")
    world.models.put("base/nano/model.pt", b"base")
    world.datasets.put("generic/tinystories/raw.txt", b"generic")

    before = {
        "rows": _rows(world, second), "keys": _keys(world, second), "models": dict(world.models.files), "datasets": dict(world.datasets.files),
        "saes": dict(world.saes.files), "transactions": [(t.id, t.amount_usd, t.transaction_type, t.created_at, t.stripe_payment_intent_id)
                                                         for t in world.db.query(Transaction).filter(Transaction.user_id == first).order_by(Transaction.id)],
        "balance": world.db.query(CreditBalance).filter(CreditBalance.user_id == first).one().balance_usd,
    }
    assert _keys(world, first) and all(n > 0 for n in _rows(world, first).values()), "the account holds a row in every table, and objects"
    from models.database import RunBlob

    def named(user_id: int) -> list[int]:
        world.db.expire_all()
        return sorted(i for (i,) in world.db.query(RunBlob.id).filter(RunBlob.user_id == user_id, RunBlob.name.isnot(None)))

    assert named(first) == sorted(made[first]["inputs"]) and named(second) == sorted(made[second]["inputs"])
    assert sum("/in/" in key for key in _keys(world, first)) >= 2, "each saved input is an object under the account's prefix"
    email = _email(world, first)
    supabase_id = _user(world, first).supabase_user_id

    # The request: a tombstone at once, nothing removed yet
    _as(world, first)
    status = world.client.get("/account/deletion").json()
    assert status == {"available": True, "running": [], "balance_usd": float(before["balance"])}
    _delete(world, first, email=f"  {email.upper()} ")
    tombstone = _user(world, first)
    assert (tombstone.is_active, tombstone.email, tombstone.full_name, tombstone.settings, tombstone.supabase_user_id) == (False, f"deleted-{first}", None, {}, supabase_id)
    assert tombstone.deletion_requested_at is not None and tombstone.deleted_at is None
    assert _keys(world, first), "the sweeper removes; the request only closes the account"

    # The first pass removes everything, and doesn't call it finished: a request in flight could still write
    report = _sweep(world)
    assert report == {"accounts": 1, "done": 0, "waiting": 0, "failed": 0}
    assert _user(world, first).deleted_at is None
    left = _rows(world, first)
    assert {name for name, n in left.items() if n} == LEDGER, left
    assert not _keys(world, first) and supabase_id not in world.logins.logins and world.logins.deleted == [supabase_id]
    assert cache.get(first, "sweep-unkept00") is None

    # The pass after the settling time finishes it
    assert _sweep(world, _settled()) == {"accounts": 1, "done": 1, "waiting": 0, "failed": 0}
    assert _user(world, first).deleted_at is not None
    assert _sweep(world, _settled() * 2) == {"accounts": 0, "done": 0, "waiting": 0, "failed": 0}, "a finished account is never swept again"

    # Nothing of the account is left anywhere
    assert {name for name, n in _rows(world, first).items() if n} == LEDGER
    assert world.db.query(Run).filter(Run.user_id == first).count() == 0
    assert world.db.query(RunInputRef).filter(RunInputRef.run_id.in_(list(made[first]["runs"].values()))).count() == 0
    assert world.db.query(RunBlob).filter(RunBlob.user_id == first).count() == 0, "saved inputs go too, the one no run referred to included"
    from models.database import AssistantMessage

    assert world.db.query(AssistantMessage).filter(AssistantMessage.chat_id == made[first]["chat"]).count() == 0
    assert not _keys(world, first)
    assert not _files(world.models, f"{first}/") and not _files(world.datasets, f"{first}/")
    assert not _files(world.saes, f"external/upload__u{first}-") and not _files(world.saes, f"circuits/graphs/{_job_id(first)}")

    # Shared results stay, with no author; what was on the account's own uploaded SAE went with it
    shared = world.db.get(FeatureExplanation, made[first]["shared_explanation"])
    assert shared is not None and shared.user_id is None and shared.explanation == "fires on harbors"
    assert world.db.get(FeatureExplanation, made[first]["own_explanation"]) is None
    for model, key in ((GenerationTest, "sae_key"), (CommunityName, "sae_key"), (AtlasJob, "atlas_key"), (AutointerpJob, "atlas_key")):
        own = world.db.query(model).filter(getattr(model, key).startswith(f"/saes/external/upload__u{first}-", autoescape=True)).count()
        kept = world.db.query(model).filter(getattr(model, key).startswith(SHARED_DIR), model.user_id.is_(None)).count()
        assert (own, kept) == (0, 1), model.__tablename__
    assert world.db.query(GenerationTest).filter(GenerationTest.hypothesis_id.isnot(None), GenerationTest.user_id.is_(None)).count() == 0
    assert world.saes.files[f"external/{SHARED_SAE}/model.safetensors"] == b"shared"

    # The ledger: every row with its amount, type, date and payment; charges' words are gone
    ledger = world.db.query(Transaction).filter(Transaction.user_id == first).order_by(Transaction.id).all()
    assert [(t.id, t.amount_usd, t.transaction_type, t.created_at, t.stripe_payment_intent_id) for t in ledger] == before["transactions"]
    assert all(t.training_job_id is None for t in ledger)
    words = " ".join(t.description or "" for t in ledger)
    assert "secret" not in words and "upload__" not in words and "job-fill" not in words
    assert {t.description for t in ledger if t.transaction_type == TransactionType.CREDIT_PURCHASE} == {"Credit purchase: $20.00"}
    assert {t.description for t in ledger if t.transaction_type == TransactionType.CIRCUIT_CHARGE} == {"Circuit charge"}
    balance = world.db.query(CreditBalance).filter(CreditBalance.user_id == first).one()
    assert balance.balance_usd == before["balance"], "the forfeited amount stays on the balance row, as the record"

    # The other account: every row, object and file as it was, and still read
    assert _rows(world, second) == before["rows"] and _keys(world, second) == before["keys"]
    assert named(second) == sorted(made[second]["inputs"])
    _as(world, second)
    assert [i["name"] for i in world.client.get("/inputs").json()["inputs"]] == ["My concept", "My rows"]
    assert all(world.client.get(f"/inputs/{i}").json()["content"] for i in made[second]["inputs"]), "and still read"
    assert {p: d for p, d in world.models.files.items() if not p.startswith(f"{first}/")} == {p: d for p, d in before["models"].items() if not p.startswith(f"{first}/")}
    assert {p: d for p, d in world.datasets.files.items() if not p.startswith(f"{first}/")} == {p: d for p, d in before["datasets"].items() if not p.startswith(f"{first}/")}
    mine = (f"external/upload__u{first}-", f"circuits/graphs/{_job_id(first)}/")
    assert {p: d for p, d in world.saes.files.items()} == {p: d for p, d in before["saes"].items() if not p.startswith(mine)}
    assert second and world.logins.logins == {_user(world, second).supabase_user_id}
    _as(world, second)
    for name, run_id in made[second]["runs"].items():
        assert world.client.get(f"/runs/{run_id}").status_code == 200, name
    assert world.client.get("/auth/me").json()["email"] == "other@example.com"


def _worker_models(world) -> list[dict]:
    """The model tables of the stand-in workers (the lab routes' and Generate's)."""
    import api.diff

    local = api.diff._get_inference_worker("nano")
    found = [cell.cell_contents._models for cell in local.__getattr__.__closure__ if hasattr(cell.cell_contents, "_models")]
    return found + [world.worker._models]


# Neighbours: user 1 beside 10, 12 and 100

def test_user_1_goes_and_users_10_12_and_100_keep_everything(world):
    from models.database import Run

    first = world.users[0]
    assert first == 1
    for user_id in (10, 12, 100):
        _add_user(world, user_id, f"user{user_id}@example.com")
    everyone = (1, 10, 12, 100)
    for user_id in everyone:
        _as(world, user_id)
        _run(world, "sweep")  # A result object, and its uploaded rows as an input blob
        _run(world, "attribution")
        _fill(world, user_id)
        # What no row names: a part of a run that was never registered
        asyncio.run(world.blobs.put(f"u/{user_id}/r/{uuid.uuid4()}/attn/000.bin", b"stray", "application/octet-stream"))
    for user_id in everyone:
        assert any("/in/" in key for key in _keys(world, user_id)) and any("/r/" in key for key in _keys(world, user_id))

    def state(user_id: int) -> tuple:
        return (
            _rows(world, user_id), _keys(world, user_id), _files(world.models, f"{user_id}/"), _files(world.datasets, f"{user_id}/"),
            _files(world.saes, f"external/upload__u{user_id}-"), _files(world.saes, f"circuits/graphs/{_job_id(user_id)}/"),
        )

    before = {user_id: state(user_id) for user_id in everyone}
    _delete(world, 1)
    _sweep(world)
    assert _sweep(world, _settled())["done"] == 1
    assert state(1)[1:] == (set(), set(), set(), set(), set()) and {name for name, n in state(1)[0].items() if n} == LEDGER
    for user_id in (10, 12, 100):
        assert state(user_id) == before[user_id], f"user {user_id} lost something to user 1's deletion"

    # And the other way: 10 goes, 1's ledger and 100 stay
    ledger = _rows(world, 1)
    _delete(world, 10)
    _sweep(world)
    assert _sweep(world, _settled())["done"] == 1
    assert state(10)[1:] == (set(), set(), set(), set(), set())
    assert _rows(world, 1) == ledger and state(12) == before[12] and state(100) == before[100]
    assert world.db.query(Run).filter(Run.user_id.in_((12, 100))).count() == 4


def test_paths_are_built_from_a_whole_user_id(world):
    from services import account
    from services.runs import store

    assert store.user_prefix(1) == "u/1/" and store.run_prefix(1, "r") == "u/1/r/r/"
    assert not store.user_prefix(10).startswith(store.user_prefix(1))
    assert account.user_folder(12) == "/12"
    for bad in (0, -1, "1", 1.0, True, None, "1/../2"):
        for build in (store.user_prefix, account.user_folder, account._own_upload_prefix):
            with pytest.raises(ValueError):
                build(bad)
    assert account.own_upload(1, "upload__u1-mine") and account.own_upload(1, "upload__u1-a-b_c")
    for theirs in ("upload__u10-mine", "upload__u12-mine", "upload__u1", "upload__u1-", "upload__u1-../../models", "upload__u1-a/b", "upload__mine",
                   "EleutherAI--sae__layers_6", "upload__u1-a.b"):
        assert not account.own_upload(1, theirs), theirs
    assert "@" not in account.tombstone_email(7), "no login's email can equal a tombstone's"


def test_an_upload_another_row_claims_or_a_legacy_one_is_left_on_the_volume(world):
    from models.database import UserExternalSAE

    first, second = world.users
    # A folder named like the first user's upload that the second user lists as a shared SAE
    claimed, legacy = f"upload__u{first}-claimed", "upload__old-name"
    for folder in (claimed, legacy, f"upload__u{first}-mine"):
        world.saes.put(f"external/{folder}/model.safetensors", b"w")
    world.db.add_all([
        UserExternalSAE(user_id=second, sae_id=claimed, source="huggingface", display_name="x"),
        UserExternalSAE(user_id=first, sae_id=legacy, source="user_upload", display_name="old"),
        UserExternalSAE(user_id=first, sae_id=f"upload__u{first}-mine", source="user_upload", display_name="mine"),
    ])
    world.db.commit()
    _delete(world, first)
    _sweep(world)
    assert set(world.saes.files) == {f"external/{claimed}/model.safetensors", f"external/{legacy}/model.safetensors"}
    assert world.db.query(UserExternalSAE).filter(UserExternalSAE.user_id == first).count() == 0
    assert world.db.query(UserExternalSAE).filter(UserExternalSAE.user_id == second).count() == 1


# Signing in: the token of a deleted login, at each moment

def _me(world, token: str):
    return world.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})


def test_a_deleted_accounts_token_is_refused_at_every_moment_and_never_makes_a_row(world):
    from models.database import CreditBalance, Run, User

    first = world.users[0]
    token = _login(world, first)
    supabase_id, email = _user(world, first).supabase_user_id, _email(world, first)
    _as(world, first)
    _run(world, "attribution")
    _real_sign_in(world)
    users = world.db.query(User).count()
    assert _me(world, token).json()["id"] == first

    def refused(when: str, accounts: int = users) -> None:
        for response in (_me(world, token), world.client.get("/runs", headers={"Authorization": f"Bearer {token}"})):
            assert response.status_code == 403 and response.json() == {"detail": "This account was deleted", "code": "ACCOUNT_DELETED"}, (when, response.text)
        # A route that takes a visitor or a user takes the token for a visitor's, and makes no row either
        world.client.get("/attribution/models", headers={"Authorization": f"Bearer {token}"})
        world.db.expire_all()
        assert world.db.query(User).count() == accounts, f"{when}: a request with the old token made a new account"

    # The request itself is the last thing the token does
    deleted = world.client.request("DELETE", "/account", json={"email": email}, headers={"Authorization": f"Bearer {token}"})
    assert deleted.status_code == 200, deleted.text
    refused("after the request, before the sweeper")
    # The login still exists at Supabase: signing in again there gives a new token of the same login
    again = f"again-{supabase_id}"
    world.tokens[again] = {"sub": supabase_id, "email": email}
    assert _me(world, again).status_code == 403 and world.db.query(User).count() == users

    _sweep(world)
    assert supabase_id not in world.logins.logins
    # The login is gone, and the token is a signed JWT that is still valid for up to an hour
    refused("after the login was removed")
    assert _sweep(world, _settled())["done"] == 1
    refused("after the account was finished")
    assert _user(world, first).supabase_user_id == supabase_id, "the tombstone keeps the ID, which is what stops the old token"

    # A second deletion with the old token changes nothing, and neither does its email typed again
    assert world.client.request("DELETE", "/account", json={"email": email}, headers={"Authorization": f"Bearer {token}"}).status_code == 403

    # Signing up again with the same email is a new login, with a new ID: a new, empty account
    fresh = _login(world, email=email)
    me = _me(world, fresh)
    assert me.status_code == 200, me.text
    new = me.json()
    assert new["id"] not in (first, world.users[1]) and new["email"] == email and new["balance_usd"] == 0 and new["storage_used_bytes"] == 0
    world.db.expire_all()
    assert world.db.query(User).count() == users + 1
    assert world.db.query(Run).filter(Run.user_id == new["id"]).count() == 0
    assert world.client.get("/runs", headers={"Authorization": f"Bearer {fresh}"}).json()["total"] == 0
    assert world.db.query(CreditBalance).filter(CreditBalance.user_id == new["id"]).one().balance_usd == 0
    tombstone = _user(world, first)
    assert tombstone.email == f"deleted-{first}" and not tombstone.is_active and tombstone.deleted_at is not None, "the new account is not the old row relinked"
    refused("after the same email signed up again", accounts=users + 1)


def test_a_tombstone_is_never_relinked_by_email(world):
    from middleware.auth_middleware import _get_or_create_user
    from models.database import User

    first = world.users[0]
    email, supabase_id = _email(world, first), _user(world, first).supabase_user_id
    _delete(world, first)
    # Even a row that still had the address (it doesn't) would not be matched: the query leaves deleted accounts out
    row = _user(world, first)
    row.email = email
    world.db.commit()
    with pytest.raises(Exception):
        # Its email is taken by the tombstone here, so no second row can be made with it: what matters is that the tombstone isn't handed out
        _get_or_create_user(world.db, str(uuid.uuid4()), email)
    world.db.rollback()
    assert _user(world, first).supabase_user_id == supabase_id and world.db.query(User).count() == 2


# Refusals: nothing changes

def test_the_wrong_email_is_refused_and_changes_nothing(world):
    first = world.users[0]
    email = _email(world, first)
    for typed in ("", "someone@else.com", "other@example.com", f"{email}x", f"deleted-{first}"):
        refused = _delete(world, first, email=typed, status=400)
        assert refused["code"] == "EMAIL_MISMATCH", refused
    row = _user(world, first)
    assert row.is_active and row.email == email and row.deletion_requested_at is None
    assert _sweep(world)["accounts"] == 0 and not world.logins.deleted


def _running_things(world, user_id: int) -> dict:
    """One of each thing that runs, as its row: {what the refusal names: the row}."""
    from models.database import AssistantChat, AtlasJob, AutointerpJob, CircuitJob, FeatureExplanation, JobStatus, Run, TrainingJob

    def training(status):
        return TrainingJob(
            job_id=f"job-{status.value}", user_id=user_id, dataset_id="d", model_config="nano", model_name="m", epochs=1, batch_size=8, learning_rate=1e-3,
            seq_len=64, status=status, estimated_cost_usd=1, estimated_minutes=1, reserved_credits_usd=1,
        )

    return {
        "pending training": ("a training job", training(JobStatus.PENDING)),
        "queued training": ("a training job", training(JobStatus.QUEUED)),
        "running training": ("a training job", training(JobStatus.RUNNING)),
        "atlas": ("an atlas job", AtlasJob(
            job_id="atlas_r", user_id=user_id, model_id="m", sae={}, sae_name="s", atlas_key=f"{SHARED_DIR}/{ATLAS}", corpus="c", tokens=1,
            status="running", cost_usd=1, estimated_seconds=1)),
        "autointerp": ("an autointerp job", AutointerpJob(
            job_id="autointerp_r", user_id=user_id, model_id="m", sae={}, sae_name="s", atlas_key=f"{SHARED_DIR}/{ATLAS}", corpus="c",
            explainer_model="e", scorer_model="s", selection={}, features=1, scored=1, controls=0, status="queued", cost_usd=1)),
        "circuit": ("a circuit graph", CircuitJob(
            job_id=_job_id(999), user_id=user_id, model_id="m", transcoders="t", prompt="p", status="queued", cost_usd=1, estimated_seconds=1)),
        "explanation": ("an explanation", FeatureExplanation(
            atlas_key=f"{SHARED_DIR}/{ATLAS}", sae_key=SHARED_DIR, model_id="m", corpus="c", feature=1, explainer_model="e", scorer_model="s",
            prompt_version=1, examples_version=1, status="running", user_id=user_id)),
        "assistant turn": ("an assistant turn", AssistantChat(user_id=user_id, title="t", model="m", status="running", heartbeat_at=datetime.utcnow())),
        "generation": ("a generation", Run(
            id=str(uuid.uuid4()), user_id=user_id, public_id="gen-pending", kind="generation", status="pending", root_id="r",
            expires_at=datetime.utcnow() + timedelta(minutes=2), hold_usd=Decimal("0.01"))),
    }


@pytest.mark.parametrize("what", ["pending training", "queued training", "running training", "atlas", "autointerp", "circuit", "explanation", "assistant turn", "generation"])
def test_something_running_refuses_and_changes_nothing(world, what):
    first = world.users[0]
    email = _email(world, first)
    named, row = _running_things(world, first)[what]
    world.db.add(row)
    world.db.commit()
    _as(world, first)
    assert world.client.get("/account/deletion").json()["running"] == [named]
    refused = _delete(world, first, status=409)
    assert refused["code"] == "ACCOUNT_BUSY" and refused["running"] == [named] and named in refused["detail"]
    after = _user(world, first)
    assert after.is_active and after.email == email and after.deletion_requested_at is None and after.settings is not None
    assert _sweep(world)["accounts"] == 0 and not world.logins.deleted

    # The same thing of another user's is no reason to refuse
    world.db.delete(row)
    world.db.commit()
    other_named, other = _running_things(world, world.users[1])[what]
    world.db.add(other)
    world.db.commit()
    _delete(world, first)


def test_without_the_key_deletion_is_unavailable_and_nothing_is_tombstoned(world):
    from services import account, supabase_admin

    first = world.users[0]
    email = _email(world, first)
    supabase_admin.set_admin(None)
    assert not supabase_admin.configured() and supabase_admin.KEY_ENV in account.unavailable()
    _as(world, first)
    assert world.client.get("/account/deletion").json()["available"] is False
    refused = _delete(world, first, email=email, status=503)
    assert refused == {"detail": "Account deletion isn't available right now", "code": "DELETION_UNAVAILABLE"}
    row = _user(world, first)
    assert row.is_active and row.email == email and row.deletion_requested_at is None
    # A backend whose key was taken away after an account was deleted says so every pass, and removes nothing
    supabase_admin.set_admin(world.logins)
    _run(world, "attribution")
    _delete(world, first)
    supabase_admin.set_admin(None)
    _sweep(world, fails=True)
    assert _keys(world, first) and _user(world, first).deleted_at is None and not world.logins.deleted


def test_the_key_is_read_from_the_environment_only_when_nothing_replaced_the_client(monkeypatch):
    from services import supabase_admin

    assert os.environ.get(supabase_admin.KEY_ENV) == "", "no test has a key"
    monkeypatch.setattr(supabase_admin, "_admin", None)
    monkeypatch.setattr(supabase_admin, "_replaced", False)
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.test")
    assert supabase_admin.get_admin() is None and not supabase_admin.configured(), "an empty key is no key"
    monkeypatch.setenv(supabase_admin.KEY_ENV, "a-made-up-key")
    assert supabase_admin.configured()
    monkeypatch.setattr(supabase_admin, "_admin", None)
    monkeypatch.delenv("SUPABASE_URL")
    assert not supabase_admin.configured(), "nor is a key without the project's address"


def test_a_development_backend_deletes_no_account_and_runs_no_sweep(world, monkeypatch):
    from services import account, maintenance

    first = world.users[0]
    email = _email(world, first)
    # backend/.env's case: the production database, a store that isn't its own
    monkeypatch.setenv("RUNS_MAINTENANCE", "")
    monkeypatch.setenv("APP_ENV", "development")
    assert "store" in account.unavailable()
    _as(world, first)
    assert world.client.get("/account/deletion").json()["available"] is False
    assert _delete(world, first, status=503)["code"] == "DELETION_UNAVAILABLE"
    assert _user(world, first).is_active and _email(world, first) == email

    # An account production tombstoned is not this backend's to remove
    monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    _run(world, "attribution")
    _delete(world, first)
    monkeypatch.setenv("RUNS_MAINTENANCE", "")
    task = next(t for t in maintenance.TASKS if t.name == "accounts")
    assert task.storage and asyncio.run(maintenance.run_task(task)) is False
    assert _keys(world, first) and not world.logins.deleted and _user(world, first).deleted_at is None
    from models.database import MaintenanceTask

    assert world.db.get(MaintenanceTask, "accounts") is None, "it takes no lease"
    monkeypatch.setenv("RUNS_MAINTENANCE", "on")
    assert asyncio.run(maintenance.run_task(task)) is True
    assert not _keys(world, first) and world.logins.deleted


# The sweeper: nothing reports success early

def test_a_step_that_fails_is_tried_again_and_the_account_is_not_called_deleted(world):
    from models.database import MaintenanceTask, Probe
    from services import maintenance

    first = world.users[0]
    _as(world, first)
    _run(world, "sweep")
    _fill(world, first)
    supabase_id = _user(world, first).supabase_user_id
    _delete(world, first)
    task = next(t for t in maintenance.TASKS if t.name == "accounts")

    def unfinished(why: str) -> None:
        row = _user(world, first)
        assert row.deleted_at is None and not row.is_active, why

    # Supabase can't be reached: the login stays, so do the rows that say what is left to do
    world.logins.fail = True
    assert asyncio.run(maintenance.run_task(task)) is False, "the task itself fails, so its row shows it"
    assert world.db.get(MaintenanceTask, "accounts").last_ok_at is None
    unfinished("the login couldn't be removed")
    assert supabase_id in world.logins.logins and world.db.query(Probe).filter(Probe.user_id == first).count() == 1
    assert not _keys(world, first), "the other steps ran: one that fails doesn't hold them up"
    world.logins.fail = False

    # A volume can't be reached
    _fill_files(world, first)
    for volume in (world.models, world.saes):
        volume.fail_remove = True
        _sweep(world, _settled(), fails=True)
        unfinished("a folder couldn't be removed")
        assert world.db.query(Probe).filter(Probe.user_id == first).count() == 1
        volume.fail_remove = False
    world.saes.fail_list = True
    _sweep(world, _settled(), fails=True)
    unfinished("the SAE volume couldn't be listed")
    world.saes.fail_list = False

    # A removal that answers and leaves the folder there
    real_remove = world.models.remove_file

    async def removes_nothing(path, recursive=False):
        return None

    world.models.put(f"{first}/my-model/model.pt", b"m")
    world.models.remove_file = SimpleNamespace(aio=removes_nothing)
    _sweep(world, _settled(), fails=True)
    unfinished("the folder is still on the models volume")
    assert _files(world.models, f"{first}/") and world.db.query(Probe).filter(Probe.user_id == first).count() == 1
    world.models.remove_file = real_remove

    # The blob store can't delete
    asyncio.run(world.blobs.put(f"u/{first}/r/{uuid.uuid4()}/result.json.gz", b"late", "application/json"))
    real_delete = world.blobs.delete

    async def broken(keys):
        raise ConnectionError("The blob store is unreachable")

    world.blobs.delete = broken
    _sweep(world, _settled(), fails=True)
    unfinished("an object couldn't be deleted")
    assert _keys(world, first) and world.db.query(Probe).filter(Probe.user_id == first).count() == 1
    world.blobs.delete = real_delete

    assert _sweep(world, _settled()) == {"accounts": 1, "done": 1, "waiting": 0, "failed": 0}
    assert _user(world, first).deleted_at is not None and not _keys(world, first)
    assert {name for name, n in _rows(world, first).items() if n} == LEDGER
    assert not _files(world.models, f"{first}/") and not _files(world.saes, f"external/upload__u{first}-")


def _fill_files(world, user_id: int) -> None:
    world.models.put(f"{user_id}/my-model/model.pt", b"m")
    world.saes.put(f"external/upload__u{user_id}-mine/model.safetensors", b"s")


def test_the_sweeper_waits_for_what_is_still_running_then_removes_what_it_left(world):
    from models.database import CircuitJob

    first = world.users[0]
    _as(world, first)
    _run(world, "attribution")
    supabase_id = _user(world, first).supabase_user_id
    _delete(world, first)
    # A job whose charge committed just as the account was deleted (the request's check came a moment before)
    world.db.add(CircuitJob(job_id=_job_id(first), user_id=first, model_id="m", transcoders="t", prompt="p", status="running", cost_usd=1, estimated_seconds=1))
    world.db.commit()
    world.models.put(f"{first}/late/model.pt", b"m")

    report = _sweep(world, _settled())
    assert report == {"accounts": 1, "done": 0, "waiting": 1, "failed": 0}
    assert supabase_id not in world.logins.logins, "the login goes at once, whatever is running"
    assert _keys(world, first) and _files(world.models, f"{first}/"), "nothing else is removed while a job can still write"

    # It settles (and left its graph on the volume)
    world.db.query(CircuitJob).filter(CircuitJob.job_id == _job_id(first)).update({"status": "completed"})
    world.db.commit()
    world.saes.put(f"circuits/graphs/{_job_id(first)}/graph.json", b"{}")
    assert _sweep(world, _settled())["done"] == 1
    assert not _keys(world, first) and not _files(world.models, f"{first}/") and not world.saes.files
    assert {name for name, n in _rows(world, first).items() if n} == LEDGER


def test_what_a_request_in_flight_writes_after_the_first_pass_goes_with_the_next(world):
    from models.database import Probe, Run

    first, second = world.users
    _as(world, first)
    _run(world, "attribution")
    _delete(world, first)
    assert _sweep(world)["done"] == 0
    assert not _keys(world, first) and world.db.query(Run).filter(Run.user_id == first).count() == 0

    # A run that was already on the GPU when the account was deleted finishes now, and its route keeps it
    _as(world, first)
    late = _run(world, "attribution")[1]["run_id"]
    world.db.add(Probe(user_id=first, name="late", model_id="nano", layer=1, pooling="last", method="logreg", hidden_dim=4, weights=b"\x00" * 16, bias=0.0))
    world.db.commit()
    world.models.put(f"{first}/late/model.safetensors", b"m")
    assert world.db.query(Run).filter(Run.public_id == late).count() == 1 and _user(world, first).deleted_at is None

    # Before the settling time has passed a pass still doesn't call it finished, though it removes
    assert _sweep(world, timedelta(minutes=5))["done"] == 0
    assert _user(world, first).deleted_at is None
    world.models.put(f"{first}/later/model.safetensors", b"m")
    assert _sweep(world, _settled())["done"] == 1
    assert not _keys(world, first) and not _files(world.models, f"{first}/")
    assert {name for name, n in _rows(world, first).items() if n} == LEDGER


def test_a_write_that_lands_while_a_pass_runs_keeps_the_account_unfinished(world, monkeypatch):
    from models.database import Probe, Run
    from services import account

    first = world.users[0]
    _as(world, first)
    _run(world, "attribution")
    _delete(world, first)
    real = account._forget_in_memory
    landed = []

    def lands_now(db, user_id):
        # A request that was signed in before the account was deleted keeps its run just as the pass reaches the rows
        real(db, user_id)
        if not landed:
            _as(world, first)
            landed.append(_run(world, "attribution")[1]["run_id"])

    monkeypatch.setattr(account, "_forget_in_memory", lands_now)
    world.db.add(Probe(user_id=first, name="mine", model_id="nano", layer=1, pooling="last", method="logreg", hidden_dim=4, weights=b"\x00" * 16, bias=0.0))
    world.db.commit()
    report = _sweep(world, _settled())
    assert report == {"accounts": 1, "done": 0, "waiting": 1, "failed": 0}, "the settling time has passed, and still it isn't finished"
    assert _user(world, first).deleted_at is None and world.db.query(Run).filter(Run.public_id == landed[0]).count() == 1
    assert world.db.query(Probe).filter(Probe.user_id == first).count() == 1, "the pass's row deletions were rolled back with it"
    assert _sweep(world, _settled())["done"] == 1
    assert not _keys(world, first) and {name for name, n in _rows(world, first).items() if n} == LEDGER


def test_a_run_kept_in_another_store_loses_its_row_and_stops_nothing(world):
    from models.database import Run

    first = world.users[0]
    _as(world, first)
    here = _run(world, "sweep")[1]["run_id"]
    there = _run(world, "attribution")[1]["run_id"]
    # As a development backend on this database keeps one: in its own folder
    world.db.query(Run).filter(Run.public_id == there).update({"store": "local"})
    world.db.commit()
    _delete(world, first)
    _sweep(world)
    assert _sweep(world, _settled())["done"] == 1
    assert world.db.query(Run).filter(Run.public_id.in_((here, there))).count() == 0 and not _keys(world, first)


def test_background_work_leaves_a_deleted_account_alone(world):
    from models.database import CircuitJob, Run, StorageUsage
    from services import circuit_graphs, maintenance

    first, second = world.users
    for user_id in (first, second):
        world.db.add(CircuitJob(
            job_id=_job_id(user_id), user_id=user_id, model_id="gemma-3-270m", transcoders="set", prompt="p", status="completed", cost_usd=Decimal("0.05"),
            estimated_seconds=30, graph_moved=False, finished_at=datetime.utcnow(),
        ))
        world.saes.put(f"circuits/graphs/{_job_id(user_id)}/graph.json", b'{"nodes": [], "links": []}')
    world.db.commit()
    _delete(world, first)
    # The daily recount sets every user's counters from their rows: a deleted account's are on their way out
    from services.runs import usage

    for user_id in (first, second):
        usage.ensure(world.db, user_id)
    world.db.commit()
    recounted = []
    real_recount = usage.recount
    world.monkeypatch.setattr(usage, "recount", lambda db, user_id: recounted.append(user_id) or real_recount(db, user_id))
    asyncio.run(maintenance.recount())
    assert first not in recounted and second in recounted
    # The reconciler moves graphs into the store: never a deleted account's
    assert asyncio.run(circuit_graphs.move_pending(world.db)) == 1
    assert world.db.query(Run).filter(Run.user_id == first).count() == 0 and world.db.query(Run).filter(Run.user_id == second).count() == 1
    assert f"circuits/graphs/{_job_id(first)}/graph.json" in world.saes.files
    _sweep(world)
    assert _sweep(world, _settled())["done"] == 1
    assert sorted(world.saes.files) == [] and world.db.query(CircuitJob).filter(CircuitJob.user_id == first).count() == 0
    # The daily recount writes a counter row for every user it finds: not for one that is deleted
    asyncio.run(maintenance.recount())
    assert world.db.query(StorageUsage).filter(StorageUsage.user_id == first).count() == 0
    assert world.db.query(StorageUsage).filter(StorageUsage.user_id == second).count() == 1


# The admin API's client

def test_the_admin_client_removes_one_login_and_never_says_the_key():
    import httpx

    from services.supabase_admin import AdminError, SupabaseAdmin

    seen = []
    answers = {"11111111-1111-4111-8111-111111111111": 200, "22222222-2222-4222-8222-222222222222": 404, "33333333-3333-4333-8333-333333333333": 500}

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.headers.get("apikey"), request.headers.get("authorization")))
        return httpx.Response(answers[request.url.path.rsplit("/", 1)[-1]], json={})

    admin = SupabaseAdmin("https://project.supabase.test/", "the-key", transport=httpx.MockTransport(answer))
    removed, gone = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
    assert asyncio.run(admin.delete_user(removed)) is True
    assert asyncio.run(admin.delete_user(gone)) is False, "a login that is already gone is no error: the step is safe to repeat"
    assert seen == [
        ("DELETE", f"https://project.supabase.test/auth/v1/admin/users/{removed}", "the-key", "Bearer the-key"),
        ("DELETE", f"https://project.supabase.test/auth/v1/admin/users/{gone}", "the-key", "Bearer the-key"),
    ]
    with pytest.raises(AdminError) as refused:
        asyncio.run(admin.delete_user("33333333-3333-4333-8333-333333333333"))
    assert "500" in str(refused.value) and "the-key" not in str(refused.value)

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to the-key.example")

    down = SupabaseAdmin("https://project.supabase.test", "the-key", transport=httpx.MockTransport(unreachable))
    with pytest.raises(AdminError) as failed:
        asyncio.run(down.delete_user(removed))
    assert "the-key" not in str(failed.value)
    # Only ever a Supabase user ID in the address
    before = len(seen)
    for bad in ("", "1", "../../admin/users", "11111111-1111-4111-8111-111111111111/../x", None):
        with pytest.raises(AdminError):
            asyncio.run(admin.delete_user(bad))
    assert len(seen) == before, "nothing was sent"
