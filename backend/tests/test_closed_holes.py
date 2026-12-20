"""
The holes STORAGE_PLAN.md's Phase 6 closes: PATCH /settings takes a closed set of keys, at a
limited rate; a dataset is replaced only once the new one is stored; and deleting a user row
doesn't take the ledger (the balance and the transactions) with it.
Run from backend/: python -m pytest tests/test_closed_holes.py
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_runs import app  # noqa: E402, F401

FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "frontend", "src")


def _stored(app, user_id=None):
    from models.database import User

    app.db.expire_all()
    return app.db.get(User, user_id or app.users[0]).settings


# Settings

def test_every_setting_the_page_saves_is_saved(app):
    from api.schemas.settings import LANDING_PAGES

    assert app.client.get("/settings").json() == {
        "credits": {"low_balance_alert": 5.0, "show_balance_in_navbar": True}, "ui": {"background": "system", "default_page": "/generate"},
    }
    # Each control of the page sends one key, as these do
    for section, key, values in (
        ("credits", "low_balance_alert", (0, 2.5, 100)),
        ("credits", "show_balance_in_navbar", (False, True)),
        ("ui", "background", ("dark", "light", "system")),
        ("ui", "default_page", LANDING_PAGES),
    ):
        for value in values:
            response = app.client.patch("/settings", json={"settings": {section: {key: value}}})
            assert response.status_code == 200, response.text
            assert response.json()[section][key] == value and app.client.get("/settings").json()[section][key] == value
    # And several at once
    both = {"credits": {"low_balance_alert": 7, "show_balance_in_navbar": False}, "ui": {"background": "dark", "default_page": "/probes"}}
    assert app.client.patch("/settings", json={"settings": both}).json() == {
        "credits": {"low_balance_alert": 7.0, "show_balance_in_navbar": False}, "ui": {"background": "dark", "default_page": "/probes"},
    }
    assert _stored(app) == {"credits": {"low_balance_alert": 7.0, "show_balance_in_navbar": False}, "ui": {"background": "dark", "default_page": "/probes"}}
    # Nothing to change changes nothing, and stores no empty section
    assert app.client.patch("/settings", json={"settings": {}}).status_code == 200
    assert app.client.patch("/settings", json={"settings": {"ui": {}}}).status_code == 200 and "ui" in _stored(app)
    assert app.client.post("/settings/reset").json()["ui"]["background"] == "system" and _stored(app) == {}
    assert app.client.patch("/settings", json={"settings": {"ui": {}, "credits": {}}}).status_code == 200 and _stored(app) == {}


def test_an_unknown_key_or_value_is_refused_and_saves_nothing(app):
    app.client.patch("/settings", json={"settings": {"ui": {"background": "dark"}}})
    before = _stored(app)
    refused = [
        {"settings": {"ui": {"interface": "glass"}}},
        {"settings": {"ui": {"default_view_mode": "single"}}},
        {"settings": {"ui": {"theme": "dark"}}},
        {"settings": {"notes": {"anything": "x" * 1000}}},
        {"settings": {"ui": {"background": "glow"}}},
        {"settings": {"ui": {"default_page": "/"}}},
        {"settings": {"ui": {"default_page": "/settings"}}},
        {"settings": {"ui": {"default_page": "https://example.com"}}},
        {"settings": {"credits": {"low_balance_alert": -1}}},
        {"settings": {"credits": {"low_balance_alert": "5"}}},
        {"settings": {"credits": {"low_balance_alert": True}}},
        {"settings": {"credits": {"low_balance_alert": None}}},
        {"settings": {"credits": {"low_balance_alert": 1e9}}},
        {"settings": {"credits": {"show_balance_in_navbar": "yes"}}},
        {"settings": {"credits": {"show_balance_in_navbar": 1}}},
        {"settings": {"credits": {"balance_usd": 1000}}},
        {"settings": {"ui": "dark"}},
        {"settings": {"ui": None}},
        {"settings": ["ui"]},
        {"settings": {}, "is_admin": True},
        {},
        # A known key beside an unknown one isn't saved either: the request is refused whole
        {"settings": {"ui": {"background": "light", "interface": "glass"}}},
        {"settings": {"ui": {"background": "light"}, "credits": {"low_balance_alert": -5}}},
    ]
    for body in refused:
        response = app.client.patch("/settings", json=body)
        assert response.status_code == 422, (body, response.status_code, response.text)
    assert _stored(app) == before == {"ui": {"background": "dark"}}


def test_what_a_row_held_from_before_is_neither_read_nor_written_back(app):
    from models.database import User

    # From when any dict was accepted: retired keys, a stranger's keys, values the keys no longer take
    old = {
        "ui": {"background": "glow", "interface": "glass", "default_view_mode": "single", "default_page": "/", "theme": "dark"},
        "credits": {"low_balance_alert": "soon", "show_balance_in_navbar": False, "extra": [1, 2]},
        "notes": {"a": 1}, "junk": "x",
    }
    app.db.get(User, app.users[0]).settings = old
    app.db.commit()
    assert app.client.get("/settings").json() == {
        "credits": {"low_balance_alert": 5.0, "show_balance_in_navbar": False}, "ui": {"background": "system", "default_page": "/generate"},
    }
    assert _stored(app) == old, "reading changes nothing: migration 034 strips the rows"
    saved = app.client.patch("/settings", json={"settings": {"ui": {"default_page": "/diff"}}})
    assert saved.json()["ui"] == {"background": "system", "default_page": "/diff"}
    assert _stored(app) == {"credits": {"show_balance_in_navbar": False}, "ui": {"default_page": "/diff"}}
    # A row that isn't an object at all
    for broken in ([], "x", {"ui": "dark", "credits": None}):
        app.db.get(User, app.users[0]).settings = broken
        app.db.commit()
        assert app.client.get("/settings").json()["ui"] == {"background": "system", "default_page": "/generate"}


def test_the_schema_has_what_the_frontend_sends():
    from api.schemas.settings import LANDING_PAGES, SECTIONS

    with open(os.path.join(FRONTEND, "lib", "appPages.ts")) as f:
        pages = re.findall(r"\{ path: '(/[a-z-]+)'", f.read())
    assert tuple(pages) == LANDING_PAGES, "the landing pages a user can pick are the app's pages"

    with open(os.path.join(FRONTEND, "pages", "SettingsPage.tsx")) as f:
        page = f.read()
    sent = {("credits", key) for key in re.findall(r"handleCreditsSetting\('(\w+)'", page)} | {("ui", key) for key in re.findall(r"handleUISetting\('(\w+)'", page)}
    assert sent == {(section, key) for section, model in SECTIONS.items() for key in model.model_fields}
    assert len(re.findall(r"updateSettings\(", page)) == 3, "the two handlers and the debounced one: no other caller sends a key"
    with open(os.path.join(FRONTEND, "stores", "settingsStore.ts")) as f:
        assert "apiClient.patch('/settings', { settings: updates })" in f.read()


def test_saving_settings_is_rate_limited(app):
    import api.main as main

    app.monkeypatch.setattr(main.limiter, "enabled", True)
    main.limiter.reset()
    try:
        statuses = [app.client.patch("/settings", json={"settings": {"ui": {"background": "dark"}}}).status_code for _ in range(62)]
        assert statuses[:60] == [200] * 60 and statuses[60:] == [429, 429]
    finally:
        main.limiter.reset()


# Datasets

TEXT = ("The quick brown fox jumps over the lazy dog. " * 400).encode()


def _upload(app, text: bytes = TEXT, name: str = "mine.txt"):
    return app.client.post("/datasets/upload", files={"file": (name, text, "text/plain")})


def _folders(volume, user_id: int) -> set:
    return {path.strip("/").split("/")[1] for path in volume.files if path.strip("/").startswith(f"{user_id}/")}


def _dataset_bytes(app) -> int:
    from models.database import StorageUsage

    app.db.expire_all()
    return int(app.db.query(StorageUsage.dataset_bytes).filter(StorageUsage.user_id == app.users[0]).scalar() or 0)


def test_a_dataset_is_replaced_only_once_the_new_one_is_stored(app, file_volumes):
    volume, user_id = file_volumes.datasets, app.users[0]
    assert app.client.get("/datasets/current").json() == {"dataset": None}
    first = _upload(app)
    assert first.status_code == 200, first.text
    first = first.json()
    assert _folders(volume, user_id) == {first["dataset_id"]} and volume.files[f"/{user_id}/{first['dataset_id']}/raw.txt"] == TEXT
    assert app.client.get("/datasets/current").json()["dataset"]["dataset_id"] == first["dataset_id"] and _dataset_bytes(app) == len(TEXT)

    # What is on the volume at the moment the old one is removed: the new one, whole
    seen = []
    remove = volume.remove_file.aio

    async def watched(path, recursive=False):
        seen.append(_folders(volume, user_id))
        return await remove(path, recursive=recursive)

    volume.remove_file.aio = watched
    longer = TEXT + b"More text. " * 100
    second = _upload(app, longer, "second.txt").json()
    assert seen == [{first["dataset_id"], second["dataset_id"]}], "uploaded before the old one is removed"
    assert _folders(volume, user_id) == {second["dataset_id"]} and volume.removed == [f"/{user_id}/{first['dataset_id']}"]
    assert app.client.get("/datasets/current").json()["dataset"]["name"] == "second.txt" and _dataset_bytes(app) == len(longer)

    # The upload fails: the dataset the user had is still theirs, and still counted
    volume.fail_upload = True
    failed = _upload(app, TEXT, "third.txt")
    assert failed.status_code == 500 and _folders(volume, user_id) == {second["dataset_id"]}
    assert app.client.get("/datasets/current").json()["dataset"]["dataset_id"] == second["dataset_id"] and _dataset_bytes(app) == len(longer)
    volume.fail_upload = False

    # The old one can't be removed: the new one is the dataset all the same, and the next upload clears both
    volume.fail_remove = True
    fourth = _upload(app, TEXT, "fourth.txt")
    assert fourth.status_code == 200 and _folders(volume, user_id) == {second["dataset_id"], fourth.json()["dataset_id"]}
    assert app.client.get("/datasets/current").json()["dataset"]["name"] == "fourth.txt" and _dataset_bytes(app) == len(TEXT)
    volume.fail_remove = False
    fifth = _upload(app, TEXT, "fifth.txt").json()
    assert _folders(volume, user_id) == {fifth["dataset_id"]}

    # Another user's dataset is never touched
    volume.put(f"/{app.users[1]}/abcd1234/raw.txt", b"theirs")
    _upload(app, TEXT, "sixth.txt")
    assert _folders(volume, app.users[1]) == {"abcd1234"}

    # A volume that can't be read says so, and the slot isn't counted as empty
    volume.fail_list = True
    assert app.client.get("/datasets/current").status_code == 503 and _dataset_bytes(app) == len(TEXT)


def test_a_model_whose_folder_is_already_gone_counts_as_deleted(file_volumes):
    import asyncio

    from services.modal_volumes import delete_model_from_volume, is_missing

    class InvalidError(Exception):
        """As modal.exception.InvalidError: what these volumes answer a removal of a missing path with."""

    async def missing(path, recursive=False):
        raise InvalidError("No such file or directory.")

    file_volumes.models.remove_file.aio = missing
    assert asyncio.run(delete_model_from_volume(1, "gone")) is True
    assert is_missing(FileNotFoundError("x")) and not is_missing(InvalidError("Read-only Volume can not be written to")) and not is_missing(RuntimeError("down"))
    file_volumes.models.fail_remove = True
    file_volumes.models.remove_file.aio = file_volumes.models._remove
    assert asyncio.run(delete_model_from_volume(1, "unreachable")) is False


# The ledger

def test_deleting_a_user_row_does_not_take_the_ledger(app):
    from sqlalchemy.exc import IntegrityError

    from models.database import CreditBalance, Transaction, TransactionType, User

    def delete_fails(user_id: int) -> None:
        app.db.delete(app.db.get(User, user_id))
        with pytest.raises(IntegrityError):
            app.db.commit()
        app.db.rollback()
        assert app.db.get(User, user_id) is not None

    # Transactions alone hold the row (this user has no balance row)
    with_transactions = app.users[1]
    app.db.query(CreditBalance).filter(CreditBalance.user_id == with_transactions).delete()
    app.db.add(Transaction(user_id=with_transactions, amount_usd=5, transaction_type=TransactionType.CREDIT_PURCHASE, description="bought"))
    app.db.commit()
    delete_fails(with_transactions)
    assert app.db.query(Transaction).filter(Transaction.user_id == with_transactions).count() == 1

    # And so does a balance alone
    with_balance = User(email="balance@example.com", is_active=True)
    app.db.add(with_balance)
    app.db.commit()
    app.db.add(CreditBalance(user_id=with_balance.id, balance_usd=3, reserved_usd=0))
    app.db.commit()
    assert app.db.query(Transaction).filter(Transaction.user_id == with_balance.id).count() == 0
    delete_fails(with_balance.id)
    assert app.db.query(CreditBalance).filter(CreditBalance.user_id == with_balance.id).count() == 1

    # A row with neither can go
    bare = User(email="bare@example.com", is_active=True)
    app.db.add(bare)
    app.db.commit()
    app.db.delete(bare)
    app.db.commit()


# The datasets table is gone: the volume's metadata says whether a user has a dataset

def test_the_assistant_reads_the_users_dataset_from_the_volume(app, file_volumes):
    import asyncio

    import models.database as models
    from services import assistant_tools
    from services.assistant_tools import ToolContext

    assert not hasattr(models, "Dataset") and "datasets" not in models.Base.metadata.tables
    ctx = ToolContext(app.users[0])
    fill = {"page": "training", "fields": [{"control": "dataset", "value": "uploaded"}]}

    def note() -> str:
        outcome = asyncio.run(assistant_tools.execute("set_inputs", ctx, fill))
        assert not outcome.error, outcome.content
        return outcome.content.get("dataset_note", "")

    assert "has no uploaded dataset" in note()
    assert _upload(app).status_code == 200
    assert note() == "", "the user has one: nothing to say"
    # Unknown isn't none
    file_volumes.datasets.fail_list = True
    assert note() == ""
    file_volumes.datasets.fail_list = False
    # Another user's dataset isn't this user's
    ctx_other = ToolContext(app.users[1])
    assert "has no uploaded dataset" in asyncio.run(assistant_tools.execute("set_inputs", ctx_other, fill)).content["dataset_note"]
