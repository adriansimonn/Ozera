"""
What each user stores, in bytes: one storage_usage row per user (STORAGE_PLAN.md).

recent_bytes counts unsaved runs, which are kept 30 days outside any limit. limit_bytes is what
the user's purchases give: SAVED_BYTES_PER_USD for every purchased dollar, at least
FREE_ACCOUNT_BYTES, at most SAVED_BYTES_MAX, plus the user's bonus. Nothing is counted against
it until runs can be saved; it is kept right from the first day so that the number is there.

Every change here is one statement that commits with the row it accounts for; none holds a
lock across an await. A daily recount (services/maintenance.py) corrects any drift from the rows.
"""

from datetime import date, datetime
from typing import Optional

from sqlalchemy import Date, bindparam, func, text
from sqlalchemy.orm import Session

from models.database import Run, StorageUsage, Transaction, TransactionType, User
from services.credit_service import BACKEND_READ_BYTES_PER_DAY, FREE_ACCOUNT_BYTES, SAVED_BYTES_MAX, SAVED_BYTES_PER_USD

# Runs whose bytes are in the store
HELD = ("stored",)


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


def on_purchase(db: Session, user_id: int) -> None:
    """Raise the user's limit to what their purchases now give, in the purchase's own transaction (not committed)."""
    db.flush()
    ensure(db, user_id)
    db.execute(
        text("UPDATE storage_usage SET limit_bytes = :limit WHERE user_id = :user_id"),
        {"limit": _limit(db, user_id), "user_id": user_id},
    )


def recount(db: Session, user_id: int) -> dict:
    """Set the user's counters from their rows; returns what changed ({} when nothing did). Commits."""
    recent = (
        db.query(func.coalesce(func.sum(Run.bytes), 0))
        .filter(Run.user_id == user_id, Run.status.in_(HELD), Run.pinned.is_(False))
        .scalar()
    )
    limit = _limit(db, user_id)
    ensure(db, user_id)
    row = db.query(StorageUsage).filter(StorageUsage.user_id == user_id).first()
    changed = {}
    if row is not None:
        if int(row.recent_bytes or 0) != int(recent or 0):
            changed["recent_bytes"] = (int(row.recent_bytes or 0), int(recent or 0))
            row.recent_bytes = int(recent or 0)
        if int(row.limit_bytes or 0) != limit:
            changed["limit_bytes"] = (int(row.limit_bytes or 0), limit)
            row.limit_bytes = limit
    db.commit()
    return changed


def summary(db: Session, user_id: int) -> dict:
    """What the Storage tab shows: how many runs are kept and their size."""
    row = db.query(StorageUsage).filter(StorageUsage.user_id == user_id).first()
    runs, held = (
        db.query(func.count(Run.id), func.coalesce(func.sum(Run.bytes), 0))
        .filter(Run.user_id == user_id, Run.status.in_(HELD), Run.parent_id.is_(None))
        .one()
    )
    return {
        "runs": int(runs or 0),
        "bytes": int(held or 0),
        "recent_bytes": int(row.recent_bytes or 0) if row else 0,
        "saved_bytes": int(row.counted_bytes or 0) if row else 0,
        "limit_bytes": int(row.limit_bytes or 0) if row else limit_for(0),
    }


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
