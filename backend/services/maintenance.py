"""
The backend's periodic work (STORAGE_PLAN.md), run under a database lease so that with more
than one replica each task still runs once: a replica runs a task only after a conditional
update of the task's row in maintenance_tasks makes it the holder. Every task is also safe to
repeat (its steps are conditional updates), so a lease that runs out mid-task costs nothing.

| Task | Every | Does |
| recover | 60 s | Refunds streams whose process died; frees assistant turns whose process died |
| finish | 5 min | Finishes expiries and deletions left marked |
| expire | 10 min | Expires runs, purges old records, and settles jobs whose worker never reported back |
| recount | daily | Sets each user's storage counters from their rows |
| audit | weekly | Compares the blob store's objects with the rows |

It replaces the training job reconciler's own loop: the four job reconcilers run in `expire`.
"""

import asyncio
import logging
import os
import secrets
import socket
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Awaitable, Callable, Optional

from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError

from db import SessionLocal
from models.database import MaintenanceTask, Run, RunBlob, StorageUsage, TransactionType
from services.blobstore import get_blobstore
from services.runs import store, usage

logger = logging.getLogger(__name__)

# This process, as a lease's holder
HOLDER = f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(3)}"[:100]
# A task that isn't due yet is asked about again at least this often
POLL_SECONDS = 3600
# An object (or a stored run) is only judged by the audit once it is this old: a run in the
# middle of being written has its object before its row
AUDIT_MIN_AGE = timedelta(days=1)
# The audit refuses to delete when this share of the store's objects look like orphans: that is a bug, not garbage
AUDIT_MAX_ORPHAN_SHARE = 0.5
AUDIT_KEYS_REMEMBERED = 5000


@dataclass(frozen=True)
class Task:
    name: str
    every: float  # Seconds between runs
    lease: float  # Seconds a replica holds it for
    delay: float  # Seconds after startup before its first run
    run: Callable[[], Awaitable[object]]


# Leases

def _ensure_row(db, name: str) -> None:
    """The task's row, made if it isn't there (another replica making it at the same moment is fine)."""
    if db.get(MaintenanceTask, name) is None:
        try:
            db.add(MaintenanceTask(name=name))
            db.commit()
        except IntegrityError:
            db.rollback()


def _acquire(task: Task, now: Optional[datetime] = None) -> bool:
    """Make this process the task's holder, if the task is due and nobody holds it."""
    now = now or datetime.utcnow()
    db = SessionLocal()
    try:
        _ensure_row(db, task.name)
        claimed = (
            db.query(MaintenanceTask)
            .filter(
                MaintenanceTask.name == task.name,
                or_(MaintenanceTask.lease_until.is_(None), MaintenanceTask.lease_until < now),
                # A little early is due: timers drift, and a cycle must not be skipped for it
                or_(MaintenanceTask.last_ok_at.is_(None), MaintenanceTask.last_ok_at <= now - timedelta(seconds=task.every * 0.9)),
            )
            .update({"holder": HOLDER, "lease_until": now + timedelta(seconds=task.lease)}, synchronize_session=False)
        )
        db.commit()
        return claimed == 1
    finally:
        db.close()


def _release(task: Task, ok: bool) -> None:
    now = datetime.utcnow()
    db = SessionLocal()
    try:
        values = {"lease_until": now, **({"last_ok_at": now} if ok else {})}
        db.query(MaintenanceTask).filter(MaintenanceTask.name == task.name, MaintenanceTask.holder == HOLDER).update(values, synchronize_session=False)
        db.commit()
    finally:
        db.close()


async def run_task(task: Task) -> bool:
    """Run a task if it is due and this process gets its lease. True when it ran and finished."""
    if not _acquire(task):
        return False
    ok = False
    try:
        await task.run()
        ok = True
    except Exception:
        logger.exception("Maintenance task %s failed", task.name)
    finally:
        try:
            _release(task, ok)
        except Exception:
            logger.exception("Couldn't release maintenance task %s", task.name)
    return ok


# Tasks

def recover_streams(now: Optional[datetime] = None) -> int:
    """
    Refund streaming generations whose process died: a pending row whose time passed is taken
    with one conditional update, and its up-front charge is given back in the same transaction.
    A stream that is alive keeps pushing its row's time forward and is never taken. Returns how many.
    """
    from services.credit_service import credit_refund

    refunded = 0
    db = SessionLocal()
    try:
        stale = store.stale_streams(db, now)
        db.commit()
        for run_id, user_id, hold_usd, model in stale:
            try:
                if not store.fail_stream(db, run_id, now):
                    db.rollback()
                    continue
                credit_refund(
                    db, user_id, hold_usd, TransactionType.INFERENCE_REFUND,
                    f"Inference ({model}) interrupted: charge refunded", minimum=0.0001,
                )
                db.commit()
                refunded += 1
                logger.warning("Refunded $%.4f to user %s for a stream that was cut off (%s)", hold_usd, user_id, run_id)
            except Exception:
                db.rollback()
                logger.exception("Couldn't refund the interrupted stream %s", run_id)
    finally:
        db.close()
    return refunded


def recover_turns(now: Optional[datetime] = None) -> int:
    """Free assistant chats whose turn died with its process, refunding the hold it had open. Returns how many."""
    from services import assistant

    db = SessionLocal()
    try:
        return assistant.release_dead_turns(db, now)
    finally:
        db.close()


async def recover() -> None:
    recover_streams()
    recover_turns()


async def finish_removals() -> int:
    db = SessionLocal()
    try:
        return await store.finish_marked(db)
    finally:
        db.close()


async def expire_runs(now: Optional[datetime] = None) -> tuple[int, int]:
    """(runs expired, records purged)."""
    db = SessionLocal()
    try:
        return await store.expire(db, now), store.purge(db, now)
    finally:
        db.close()


async def reconcile_jobs() -> None:
    """Settle training, atlas, autointerp and circuit jobs whose worker never reported back."""
    from services.atlas_jobs import reconcile_atlas_jobs
    from services.autointerp_jobs import reconcile_autointerp_jobs
    from services.circuit_jobs import reconcile_circuit_jobs
    from services.job_reconciler import reconcile_training_jobs

    for name, reconcile in (
        ("Training", reconcile_training_jobs), ("Atlas", reconcile_atlas_jobs),
        ("Autointerp", reconcile_autointerp_jobs), ("Circuit", reconcile_circuit_jobs),
    ):
        try:
            await reconcile()
        except Exception:
            logger.exception("%s job reconciliation failed", name)


async def expire() -> None:
    try:
        await expire_runs()
    except Exception:
        logger.exception("Expiring runs failed")
    await reconcile_jobs()


async def recount() -> int:
    """Set every user's storage counters from their rows. Returns how many were off."""
    db = SessionLocal()
    try:
        users = {u for (u,) in db.query(StorageUsage.user_id)} | {u for (u,) in db.query(Run.user_id).distinct()}
        db.commit()
        off = 0
        for user_id in sorted(users):
            changed = usage.recount(db, user_id)
            if changed:
                off += 1
                logger.warning("Storage counters of user %s were off: %s", user_id, changed)
            await asyncio.sleep(0)
        return off
    finally:
        db.close()


async def audit(now: Optional[datetime] = None) -> dict:
    """
    Compare the blob store's objects with the rows. An orphan is an object under no run that
    still has its parts and under no input blob's row. Orphans are reported the first time they
    are seen and deleted the next time, so each sits in the logs for a cycle first. A stored
    run whose result object is missing is marked lost. Neither is judged before it is
    AUDIT_MIN_AGE old. Returns {"objects", "orphans", "deleted", "lost"}.
    """
    now = now or datetime.utcnow()
    blobstore = get_blobstore()
    objects = await blobstore.list("u/")
    db = SessionLocal()
    try:
        live = {run_id for (run_id,) in db.query(Run.id).filter(Run.status.in_(("pending", "stored", "expiring", "deleting")))}
        blob_keys = {key for (key,) in db.query(RunBlob.key)}
        stored = db.query(Run.id, Run.parts, Run.user_id).filter(
            Run.status == "stored", Run.store == blobstore.name, Run.created_at < now - AUDIT_MIN_AGE,
        ).all()
        _ensure_row(db, "audit")
        seen_before = set((db.get(MaintenanceTask, "audit").cursor or {}).get("orphans") or [])
        db.commit()

        def orphan(key: str) -> bool:
            pieces = key.split("/")
            if len(pieces) >= 4 and pieces[2] == "r":
                return pieces[3] not in live
            if len(pieces) >= 4 and pieces[2] == "in":
                return key not in blob_keys
            return False

        present = {o.key for o in objects}
        orphans = [o.key for o in objects if o.modified < now - AUDIT_MIN_AGE and orphan(o.key)]
        deleted = 0
        if orphans and len(orphans) > AUDIT_MAX_ORPHAN_SHARE * len(objects) and len(orphans) > 50:
            logger.error("The audit found %d orphans among %d objects and deleted none: check it", len(orphans), len(objects))
        else:
            confirmed = [key for key in orphans if key in seen_before]
            if confirmed:
                await blobstore.delete(confirmed)
                deleted = len(confirmed)
            orphans = [key for key in orphans if key not in seen_before]
        if orphans:
            logger.warning("The audit found %d objects under no row (deleted next time if still so): %s", len(orphans), orphans[:20])

        lost = 0
        for run_id, parts, user_id in stored:
            missing = [part["key"] for part in (parts or {}).values() if part.get("key") and part["key"] not in present]
            if missing and store._mark(db, run_id, "lost", ("stored",)):
                lost += 1
                logger.error("Run %s of user %s is stored but %s is missing: marked lost", run_id, user_id, missing[0])
                # Its references went with the mark: the inputs only it used go too
                await store.collect_blobs(db, user_id)

        db.query(MaintenanceTask).filter(MaintenanceTask.name == "audit").update(
            {"cursor": {"orphans": orphans[:AUDIT_KEYS_REMEMBERED], "at": now.isoformat()}}, synchronize_session=False,
        )
        db.commit()
        return {"objects": len(objects), "orphans": len(orphans), "deleted": deleted, "lost": lost}
    finally:
        db.close()


TASKS = (
    Task("recover", every=60, lease=120, delay=5, run=recover),
    Task("finish", every=300, lease=600, delay=30, run=finish_removals),
    Task("expire", every=600, lease=1200, delay=60, run=expire),
    Task("recount", every=86400, lease=3600, delay=180, run=recount),
    Task("audit", every=7 * 86400, lease=3600, delay=600, run=audit),
)


async def _loop(task: Task) -> None:
    await asyncio.sleep(task.delay)
    while True:
        try:
            await run_task(task)
        except Exception:
            logger.exception("Maintenance task %s couldn't be started", task.name)
        await asyncio.sleep(min(task.every, POLL_SECONDS))


async def run_maintenance() -> None:
    """Run every task on its schedule until cancelled (the app's lifespan)."""
    await asyncio.gather(*(_loop(task) for task in TASKS))
