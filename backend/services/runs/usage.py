"""
What each user stores, in bytes, and their limit: one storage_usage row per user (STORAGE_PLAN.md).

recent_bytes counts unsaved runs, kept 30 days outside any limit. counted_bytes is everything
that is kept until its owner deletes it, each byte counted at what it costs to keep
(credit_service.STORAGE_WEIGHT): saved runs (their objects once, their rows 12.5 times), saved
inputs (the same way), chats and saved probes (Postgres: 12.5 times), and the custom model,
uploaded SAE and dataset (files: once). limit_bytes is what the user's purchases give: SAVED_BYTES_PER_USD for every purchased
dollar, at least FREE_ACCOUNT_BYTES, at most SAVED_BYTES_MAX, plus the user's bonus.

What the limit refuses: saving a run, an input or a probe, starting a chat, and a model, SAE or
dataset that wouldn't fit (before any charge). It never refuses or fails a run, and nothing is
ever deleted to make room: an account over its limit keeps everything, and is told why a save
is refused and the two ways out (delete something, or buy credits).

A claim is one conditional update (`... WHERE counted_bytes + n <= limit_bytes`): no row
matched means refused. It commits with the row it pays for, and no lock is held across an
await. Weights are applied in whole bytes on the totals, so the counters never drift from
what a recount of the rows gives (services/maintenance.py runs one daily and corrects any
difference a crash left).
"""

from datetime import date, datetime
from fractions import Fraction
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import Date, bindparam, func, text
from sqlalchemy.orm import Session

from models.database import (
    AssistantChat,
    AssistantMessage,
    JobStatus,
    Probe,
    Run,
    RunBlob,
    StorageUsage,
    TrainingJob,
    Transaction,
    TransactionType,
    UploadedModel,
    User,
)
from services.credit_service import (
    BACKEND_READ_BYTES_PER_DAY,
    CHAT_COUNTED_MAX,
    FREE_ACCOUNT_BYTES,
    MAX_SAVED_RUNS,
    RECENT_DAYS,
    SAVED_BYTES_MAX,
    SAVED_BYTES_PER_USD,
    STORAGE_WEIGHT,
)

# Runs whose bytes are in the store
HELD = ("stored",)

# The weights as whole-number ratios, for SQL in integers: Postgres bytes 25/2, volume files 1/1
_PG = Fraction(STORAGE_WEIGHT["postgres"]).limit_denominator(100)
_VOLUME = Fraction(STORAGE_WEIGHT["volume"]).limit_denominator(100)
_OBJECT = Fraction(STORAGE_WEIGHT["object"]).limit_denominator(100)
if _OBJECT != 1:
    raise RuntimeError("Run objects are counted at their size; a weight other than 1 for the object store isn't handled")

# A trained model's file: its parameters as float32
TRAINED_MODEL_BYTES = {"nano": 49_668_864, "mini": 204_855_296}
# The files a user has one slot of each for
SLOTS = {"model": "model_bytes", "sae": "sae_bytes", "dataset": "dataset_bytes"}
# What a run's row takes besides its request, summary and inline result
RUN_ROW_OVERHEAD = 512
# What a saved input's row takes: its name, its description and its columns
INPUT_ROW_OVERHEAD = 256


def weighted_postgres(n: int) -> int:
    """What n bytes in Postgres count for against the limit."""
    return int(n) * _PG.numerator // _PG.denominator


def weighted_volume(n: int) -> int:
    """What n bytes of volume files count for against the limit."""
    return int(n) * _VOLUME.numerator // _VOLUME.denominator


class StorageFull(HTTPException):
    """
    A save that doesn't fit the user's storage limit: 409 with code STORAGE_FULL, what is used
    and the limit (api/main.py renders `code`, `used_bytes` and `limit_bytes` beside `detail`).
    """

    def __init__(self, used_bytes: int, limit_bytes: int, what: str = "This"):
        self.used_bytes = int(used_bytes)
        self.limit_bytes = int(limit_bytes)
        super().__init__(
            status_code=409,
            detail=f"{what} doesn't fit your storage ({_mb(used_bytes)} of {_mb(limit_bytes)} used). "
                   "Delete saved runs, inputs, probes or chats, or add credits: every $1 adds 50 MB.",
        )


def _mb(n: int) -> str:
    return f"{n / 1_000_000:,.1f} MB" if n < 1_000_000_000 else f"{n / 1_000_000_000:,.2f} GB"


def limit_for(purchased_usd: float, bonus_bytes: int = 0) -> int:
    """A user's storage limit from the credits they have bought (granted credits add none)."""
    earned = int(SAVED_BYTES_PER_USD * max(0.0, float(purchased_usd)))
    return min(SAVED_BYTES_MAX, max(FREE_ACCOUNT_BYTES, earned)) + int(bonus_bytes or 0)


def _limit(db: Session, user_id: int) -> int:
    purchased = (
        db.query(func.coalesce(func.sum(Transaction.amount_usd), 0))
        .filter(Transaction.user_id == user_id, Transaction.transaction_type == TransactionType.CREDIT_PURCHASE)
        .scalar()
    )
    bonus = db.query(User.storage_bonus_bytes).filter(User.id == user_id).scalar()
    return limit_for(float(purchased or 0), bonus or 0)


def ensure(db: Session, user_id: int) -> None:
    """The user's row, created with their limit if it isn't there (not committed)."""
    if db.query(StorageUsage.user_id).filter(StorageUsage.user_id == user_id).first() is None:
        db.execute(
            text("INSERT INTO storage_usage (user_id, limit_bytes) VALUES (:user_id, :limit) ON CONFLICT (user_id) DO NOTHING"),
            {"user_id": user_id, "limit": _limit(db, user_id)},
        )


def _row(db: Session, user_id: int) -> StorageUsage:
    ensure(db, user_id)
    db.flush()
    row = db.query(StorageUsage).filter(StorageUsage.user_id == user_id).populate_existing().first()
    return row


def full(db: Session, user_id: int, what: str = "This") -> StorageFull:
    """The refusal for this user as things stand (the caller rolls back and raises it)."""
    row = db.query(StorageUsage.counted_bytes, StorageUsage.limit_bytes).filter(StorageUsage.user_id == user_id).first()
    used, limit = (int(row.counted_bytes or 0), int(row.limit_bytes or 0)) if row else (0, limit_for(0))
    return StorageFull(used, limit, what)


# Unsaved runs

def add_recent(db: Session, user_id: int, n: int) -> None:
    """Count n more bytes of unsaved runs (not committed: it commits with the run's row)."""
    ensure(db, user_id)
    db.execute(
        text("UPDATE storage_usage SET recent_bytes = recent_bytes + :n WHERE user_id = :user_id"),
        {"n": int(n), "user_id": user_id},
    )


def release_recent(db: Session, user_id: int, n: int) -> None:
    """Stop counting n bytes of unsaved runs (not committed: it commits with the mark that releases them)."""
    db.execute(
        text(
            "UPDATE storage_usage SET recent_bytes = CASE WHEN recent_bytes > :n THEN recent_bytes - :n ELSE 0 END "
            "WHERE user_id = :user_id"
        ),
        {"n": int(n), "user_id": user_id},
    )


# Saved runs

def claim_saved(db: Session, user_id: int, counted: int, items: int, recent: int) -> bool:
    """
    Claim room for runs being saved: `counted` more bytes against the limit and `items` more
    saved runs, if both fit, and `recent` bytes no longer unsaved. One conditional update (not
    committed: it commits with the runs it saves). False: refused, nothing changed.
    """
    ensure(db, user_id)
    claimed = db.execute(
        text(
            "UPDATE storage_usage SET counted_bytes = counted_bytes + :counted, saved_items = saved_items + :items, "
            "recent_bytes = CASE WHEN recent_bytes > :recent THEN recent_bytes - :recent ELSE 0 END "
            "WHERE user_id = :user_id AND counted_bytes + :counted <= limit_bytes AND saved_items + :items <= :max_items"
        ),
        {"counted": int(counted), "items": int(items), "recent": int(recent), "user_id": user_id, "max_items": MAX_SAVED_RUNS},
    ).rowcount
    return claimed == 1


def add_saved(db: Session, user_id: int, counted: int, items: int) -> None:
    """
    Count runs that are saved whatever the limit says (a circuit graph from before graphs were
    stored runs: nothing an account already had is refused). Not committed.
    """
    ensure(db, user_id)
    db.execute(
        text("UPDATE storage_usage SET counted_bytes = counted_bytes + :counted, saved_items = saved_items + :items WHERE user_id = :user_id"),
        {"counted": int(counted), "items": int(items), "user_id": user_id},
    )


def release_saved(db: Session, user_id: int, counted: int, items: int, recent: int = 0) -> None:
    """
    Saved runs stop counting (unsaved, or deleted): `counted` bytes and `items` runs off, and
    `recent` bytes back among the unsaved (0 when they are deleted). Not committed.
    """
    db.execute(
        text(
            "UPDATE storage_usage SET "
            "counted_bytes = CASE WHEN counted_bytes > :counted THEN counted_bytes - :counted ELSE 0 END, "
            "saved_items = CASE WHEN saved_items > :items THEN saved_items - :items ELSE 0 END, "
            "recent_bytes = recent_bytes + :recent WHERE user_id = :user_id"
        ),
        {"counted": int(counted), "items": int(items), "recent": int(recent), "user_id": user_id},
    )


# Saved inputs

def input_counted(n: int) -> int:
    """
    What a saved input of n stored bytes counts for: its object at its size and its row at
    Postgres's weight. From its size alone, which never changes, so naming and deleting it move
    the total by the same amount. It is counted by itself: a saved run that uses the same input
    counts it too, as two saved runs that share an upload each do.
    """
    return int(n) + weighted_postgres(INPUT_ROW_OVERHEAD)


def claim_input(db: Session, user_id: int, counted: int) -> bool:
    """
    Claim room for an input being saved under a name: `counted` more bytes against the limit,
    if they fit. One conditional update (not committed: it commits with the name). False:
    refused, nothing changed.
    """
    ensure(db, user_id)
    claimed = db.execute(
        text("UPDATE storage_usage SET counted_bytes = counted_bytes + :counted WHERE user_id = :user_id AND counted_bytes + :counted <= limit_bytes"),
        {"counted": int(counted), "user_id": user_id},
    ).rowcount
    return claimed == 1


def release_input(db: Session, user_id: int, counted: int) -> None:
    """A saved input stops counting (its name was deleted). Not committed: it commits with the row that says so."""
    db.execute(
        text(
            "UPDATE storage_usage SET counted_bytes = CASE WHEN counted_bytes > :counted THEN counted_bytes - :counted ELSE 0 END "
            "WHERE user_id = :user_id"
        ),
        {"counted": int(counted), "user_id": user_id},
    )


def inputs_held(db: Session, user_id: int) -> tuple[int, int]:
    """(how many inputs the user has saved, their stored bytes)."""
    count, held = (
        db.query(func.count(RunBlob.id), func.coalesce(func.sum(RunBlob.bytes), 0))
        .filter(RunBlob.user_id == user_id, RunBlob.name.isnot(None))
        .one()
    )
    return int(count or 0), int(held or 0)


def _inputs_counted(count: int, held: int) -> int:
    return held + count * weighted_postgres(INPUT_ROW_OVERHEAD)


# Chats and saved probes (Postgres)

_PG_COLUMNS = {"chat": "chat_bytes", "probe": "probe_bytes"}


def add_postgres(db: Session, user_id: int, what: str, n: int, claim: bool = False) -> bool:
    """
    Count n more (or with a negative n, fewer) bytes of chats or saved probes. The counted
    total moves by the weight applied to the new sum less the weight applied to the old, in
    whole bytes, so many small additions never drift from a recount. With claim, only if it
    fits the limit: False then means refused. Not committed.
    """
    column = _PG_COLUMNS[what]
    ensure(db, user_id)
    num, den = _PG.numerator, _PG.denominator
    old = f"((chat_bytes + probe_bytes) * {num} / {den})"
    new = f"((chat_bytes + probe_bytes + :n) * {num} / {den})"
    condition = f" AND counted_bytes + {new} - {old} <= limit_bytes" if claim else ""
    changed = db.execute(
        text(
            f"UPDATE storage_usage SET counted_bytes = CASE WHEN counted_bytes + {new} - {old} > 0 THEN counted_bytes + {new} - {old} ELSE 0 END, "
            f"{column} = CASE WHEN {column} + :n > 0 THEN {column} + :n ELSE 0 END "
            f"WHERE user_id = :user_id{condition}"
        ),
        {"n": int(n), "user_id": user_id},
    ).rowcount
    return changed == 1


def chats_refused(db: Session, user_id: int) -> Optional[StorageFull]:
    """
    Why a new chat is refused, if it is: the account is over its limit, or its chats already
    count for CHAT_COUNTED_MAX. A chat that exists keeps going whatever the limit: its
    messages are counted, never refused.
    """
    row = db.query(StorageUsage.counted_bytes, StorageUsage.limit_bytes, StorageUsage.chat_bytes).filter(StorageUsage.user_id == user_id).first()
    if row is None:
        return None
    if int(row.counted_bytes or 0) >= int(row.limit_bytes or 0):
        return StorageFull(row.counted_bytes, row.limit_bytes, "A new chat")
    if weighted_postgres(row.chat_bytes or 0) >= CHAT_COUNTED_MAX:
        refusal = StorageFull(row.counted_bytes, row.limit_bytes, "A new chat")
        refusal.detail = f"Your chats already use {_mb(weighted_postgres(row.chat_bytes))} of storage, the most chats may. Delete a chat to start another."
        return refusal
    return None


# The custom model, the uploaded SAE and the dataset: one slot each (volume files)

def slot_fits(db: Session, user_id: int, slot: str, n: int) -> bool:
    """
    Whether a file of n bytes fits in a slot, in place of what the slot holds: it fits the
    limit, or it is no larger than what it replaces (an account over its limit may still
    replace a file with a smaller one). A read; refuse before any charge when False.
    """
    column = SLOTS[slot]
    row = _row(db, user_id)
    old = int(getattr(row, column) or 0)
    return int(n) <= old or int(row.counted_bytes or 0) - weighted_volume(old) + weighted_volume(n) <= int(row.limit_bytes or 0)


def set_slot(db: Session, user_id: int, slot: str, n: int) -> None:
    """A slot now holds a file of n bytes (0: nothing). Not committed: it commits with the row that says so."""
    column = SLOTS[slot]
    ensure(db, user_id)
    num, den = _VOLUME.numerator, _VOLUME.denominator
    delta = f"(:n * {num} / {den}) - ({column} * {num} / {den})"
    db.execute(
        text(
            f"UPDATE storage_usage SET counted_bytes = CASE WHEN counted_bytes + {delta} > 0 THEN counted_bytes + {delta} ELSE 0 END, "
            f"{column} = :n WHERE user_id = :user_id"
        ),
        {"n": max(0, int(n)), "user_id": user_id},
    )


def model_bytes(db: Session, user_id: int) -> int:
    """The size of the user's custom model as its rows say: an upload's file, or a trained model's parameters as float32."""
    uploaded = db.query(func.coalesce(func.sum(UploadedModel.file_size_bytes), 0)).filter(UploadedModel.user_id == user_id).scalar()
    trained = [
        TRAINED_MODEL_BYTES.get(config, TRAINED_MODEL_BYTES["nano"])
        for (config,) in db.query(TrainingJob.model_config).filter(TrainingJob.user_id == user_id, TrainingJob.status == JobStatus.COMPLETED)
    ]
    return int(uploaded or 0) + (max(trained) if trained else 0)


def sync_model(db: Session, user_id: int) -> None:
    """Set the model slot from the user's rows, after one was added, replaced or deleted. Not committed."""
    db.flush()
    set_slot(db, user_id, "model", model_bytes(db, user_id))


# Purchases, recounts, and what the Storage tab shows

def on_purchase(db: Session, user_id: int) -> None:
    """Raise the user's limit to what their purchases now give, in the purchase's own transaction (not committed)."""
    db.flush()
    ensure(db, user_id)
    db.execute(
        text("UPDATE storage_usage SET limit_bytes = :limit WHERE user_id = :user_id"),
        {"limit": _limit(db, user_id), "user_id": user_id},
    )


def run_counted(row: Run) -> int:
    """
    What a saved run counts for: its objects at their size, and what is in its row (an inline
    result, its request and its summary) at Postgres's weight. From fields that never change
    after it is kept, so saving, unsaving and deleting move the total by the same amount.
    """
    import json

    inline = len(row.result) if row.result is not None else 0
    in_row = inline + RUN_ROW_OVERHEAD + sum(
        len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) for value in (row.inputs, row.summary) if value is not None
    )
    return max(0, int(row.bytes or 0) - inline) + weighted_postgres(in_row)


def recount(db: Session, user_id: int) -> dict:
    """Set the user's counters from their rows; returns what changed ({} when nothing did). Commits."""
    recent = (
        db.query(func.coalesce(func.sum(Run.bytes), 0))
        .filter(Run.user_id == user_id, Run.status.in_(HELD), Run.pinned.is_(False))
        .scalar()
    )
    saved = db.query(Run).filter(Run.user_id == user_id, Run.status.in_(HELD), Run.pinned.is_(True)).all()
    chats = (
        db.query(func.coalesce(func.sum(AssistantMessage.bytes), 0))
        .join(AssistantChat, AssistantChat.id == AssistantMessage.chat_id)
        .filter(AssistantChat.user_id == user_id)
        .scalar()
    )
    probes = db.query(func.coalesce(func.sum(Probe.bytes), 0)).filter(Probe.user_id == user_id).scalar()
    inputs = _inputs_counted(*inputs_held(db, user_id))
    model = model_bytes(db, user_id)
    limit = _limit(db, user_id)
    row = _row(db, user_id)
    if row is None:
        db.commit()
        return {}
    # The SAE and dataset slots have no rows to be recounted from: they are what was recorded at upload
    truth = {
        "recent_bytes": int(recent or 0), "saved_items": len(saved), "limit_bytes": limit, "chat_bytes": int(chats or 0),
        "probe_bytes": int(probes or 0), "model_bytes": model,
    }
    truth["counted_bytes"] = (
        sum(run_counted(r) for r in saved) + inputs + weighted_postgres(truth["chat_bytes"] + truth["probe_bytes"])
        + weighted_volume(model) + weighted_volume(int(row.sae_bytes or 0)) + weighted_volume(int(row.dataset_bytes or 0))
    )
    changed = {}
    for column, value in truth.items():
        if int(getattr(row, column) or 0) != value:
            changed[column] = (int(getattr(row, column) or 0), value)
            setattr(row, column, value)
    db.commit()
    return changed


def summary(db: Session, user_id: int) -> dict:
    """
    What the Storage tab shows: used of the limit, and what it is made of. `lines` are the
    things besides runs (saved inputs first, with how many), each with its real size and what it counts for; `bytes` and `runs`
    are every stored run's size and count, saved or not.
    """
    row = db.query(StorageUsage).filter(StorageUsage.user_id == user_id).first()
    runs, held = (
        db.query(func.count(Run.id), func.coalesce(func.sum(Run.bytes), 0))
        .filter(Run.user_id == user_id, Run.status.in_(HELD), Run.parent_id.is_(None))
        .one()
    )

    def column(name: str) -> int:
        return int(getattr(row, name) or 0) if row is not None else 0

    saved_inputs, input_bytes = inputs_held(db, user_id)
    lines = [
        {"id": "inputs", "label": "Saved inputs", "bytes": input_bytes, "counted_bytes": _inputs_counted(saved_inputs, input_bytes), "items": saved_inputs},
        {"id": "chats", "label": "Chats", "bytes": column("chat_bytes"), "counted_bytes": weighted_postgres(column("chat_bytes"))},
        {"id": "probes", "label": "Saved probes", "bytes": column("probe_bytes"), "counted_bytes": weighted_postgres(column("probe_bytes"))},
        {"id": "model", "label": "Custom model", "bytes": column("model_bytes"), "counted_bytes": weighted_volume(column("model_bytes"))},
        {"id": "dataset", "label": "Dataset", "bytes": column("dataset_bytes"), "counted_bytes": weighted_volume(column("dataset_bytes"))},
        {"id": "sae", "label": "Uploaded SAE", "bytes": column("sae_bytes"), "counted_bytes": weighted_volume(column("sae_bytes"))},
    ]
    used = column("counted_bytes")
    return {
        "runs": int(runs or 0),
        "bytes": int(held or 0),
        "recent_bytes": column("recent_bytes"),
        "saved_bytes": max(0, used - sum(line["counted_bytes"] for line in lines)),
        "saved_runs": column("saved_items"),
        "used_bytes": used,
        "limit_bytes": column("limit_bytes") if row is not None else limit_for(0),
        "lines": lines,
        # What the limit is made of, and how long an unsaved run is kept: the page prints them
        "bytes_per_usd": SAVED_BYTES_PER_USD,
        "recent_days": RECENT_DAYS,
    }


def used_and_limit(db: Session, user_id: int) -> tuple[int, int]:
    """(bytes counted against the limit, the limit), for /auth/me."""
    row = db.query(StorageUsage.counted_bytes, StorageUsage.limit_bytes).filter(StorageUsage.user_id == user_id).first()
    return (int(row.counted_bytes or 0), int(row.limit_bytes or 0)) if row else (0, limit_for(0))


def charge_read(db: Session, user_id: int, n: int, today: Optional[date] = None) -> bool:
    """
    Count n bytes the backend is about to send the user of their stored parts, if the day's
    allowance (BACKEND_READ_BYTES_PER_DAY) has room: one conditional update, so parallel reads
    can't pass it. False: over the allowance, nothing counted. Commits.
    """
    today = today or datetime.utcnow().date()
    ensure(db, user_id)
    counted = db.execute(
        text(
            "UPDATE storage_usage SET "
            "egress_bytes = CASE WHEN egress_period = :today THEN egress_bytes + :n ELSE :n END, egress_period = :today "
            "WHERE user_id = :user_id AND (egress_period IS NULL OR egress_period <> :today OR egress_bytes + :n <= :cap)"
        ).bindparams(bindparam("today", type_=Date)),
        {"today": today, "n": int(n), "user_id": user_id, "cap": BACKEND_READ_BYTES_PER_DAY},
    ).rowcount
    db.commit()
    return counted == 1
