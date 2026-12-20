"""
The backend's periodic work (STORAGE_PLAN.md), run under a database lease so that with more
than one replica each task still runs once: a replica runs a task only after a conditional
update of the task's row in maintenance_tasks makes it the holder. Every task is also safe to
repeat (its steps are conditional updates), so a lease that runs out mid-task costs nothing.

| Task | Every | Does |
| recover | 60 s | Settles (and keeps) or refunds generations whose process died; frees assistant turns whose process died |
| finish | 5 min | Finishes expiries and deletions left marked |
| expire | 10 min | Expires runs and captures' attention, and purges old records |
| jobs | 10 min | Settles training, atlas, autointerp and circuit jobs whose worker never reported back (the circuit one also moves graphs into the run store) |
| recount | daily | Sets each user's storage counters from their rows |
| audit | weekly | Compares the blob store's objects with the rows |
| collect | weekly | Reports the volumes' folders that no row refers to, and removes them where told to (services/volume_collection.py) |
| accounts | 10 min | Removes what deleted accounts left: the login, stored runs, volume folders, private rows (services/account.py) |

Every task but `jobs` is storage work: it settles, removes or judges what the database's rows
hold in the blob store or on the volumes, so only a backend whose store is that database's own runs it
(blobstore.authoritative(): production, or a stack told so with RUNS_MAINTENANCE=on). A
development backend pointed at the production database has another store: it would refund
streams production would have settled (their parts aren't in its store), finish expiries
without deleting the real objects, and mark runs lost. There it runs `jobs` only, as every
backend ran the job reconcilers before there were stored runs, and moves no graph.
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
from models.database import MaintenanceTask, Run, RunBlob, StorageUsage, TransactionType, User
from core.runs import codec
from services import blobstore
from services.blobstore import get_blobstore
from services.runs import outcomes, store, usage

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
# And marks no run lost when this share of the stored runs it judges (and at least this many)
# have parts missing: that is the wrong bucket or prefix, not runs whose objects went missing
AUDIT_MAX_LOST_SHARE = 0.5
AUDIT_LOST_FLOOR = 10
AUDIT_KEYS_REMEMBERED = 5000
# A dead stream whose worker's outcome can't be read (Modal or the store unreachable) is left
# for the next pass this long, then refunded like one that left none
OUTCOME_RETRY = timedelta(hours=1)


@dataclass(frozen=True)
class Task:
    name: str
    every: float  # Seconds between runs
    lease: float  # Seconds a replica holds it for
    delay: float  # Seconds after startup before its first run
    run: Callable[[], Awaitable[object]]
    # Storage work: only for a backend whose store is the database's own (blobstore.authoritative())
    storage: bool = True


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
    """
    Run a task if it is due and this process gets its lease. True when it ran and finished.
    Storage work is left alone, lease and all, by a backend whose store isn't the database's own.
    """
    if task.storage and not blobstore.authoritative():
        return False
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

async def _stored_outcome(stream: store.StaleStream) -> Optional[dict]:
    """
    What a dead stream's worker recorded, if its capture is in the store: the outcome, with
    every part it names found there at its size. None when the worker left none, didn't write
    the capture itself, or a part is missing. Raises when Modal or the store can't be reached.
    """
    outcome = await outcomes.read(stream.id)
    if not isinstance(outcome, dict) or not outcome.get("stored") or codec.CORE not in (outcome.get("sizes") or {}):
        return None
    prefix = store.run_prefix(stream.user_id, stream.id)
    found = {blob.key: blob.bytes for blob in await get_blobstore().list(prefix)}
    for name, size in outcome["sizes"].items():
        if found.get(prefix + codec.part_file(name)) != int(size):
            logger.error("Run %s's worker recorded %s (%s bytes), which isn't in the store", stream.id, name, size)
            return None
    return outcome


async def _text_outcome(stream: store.StaleStream) -> Optional[dict]:
    """What a dead text-only stream's worker recorded (its text and token counts), or None. Raises when Modal can't be reached."""
    outcome = await outcomes.read(stream.id)
    if not isinstance(outcome, dict) or outcome.get("kind") != "text" or outcome.get("prompt_tokens") is None:
        return None
    return outcome


async def recover_streams(now: Optional[datetime] = None) -> int:
    """
    Settle generations whose process died: a pending row whose time passed is taken with one
    conditional update (a stream that is alive keeps pushing its row's time forward and is
    never taken), and in the same transaction either

    - its worker finished (it left an outcome: a capture's parts written to the store, or a
      text-only generation's text): the row becomes the stored run and the up-front charge is
      settled to the tokens used, so the user is charged for the generation and finds it in
      their account; or
    - the up-front charge is given back in full (its worker left nothing: Ozera absorbs the
      GPU time, as it does for failed requests).

    A request that is charged only when it succeeds (no up-front charge) is just removed.
    Returns how many were recovered.
    """
    from services.credit_service import credit_refund

    now = now or datetime.utcnow()
    recovered = 0
    db = SessionLocal()
    try:
        stale = store.stale_streams(db, now)
        db.commit()
        for stream in stale:
            try:
                outcome = None
                recorded = (stream.capture or stream.text) and stream.hold_usd
                if recorded:
                    try:
                        outcome = await (_stored_outcome(stream) if stream.capture else _text_outcome(stream))
                    except Exception:
                        if now - stream.since < OUTCOME_RETRY:
                            logger.warning("Couldn't read the outcome of the interrupted stream %s; trying again later", stream.id, exc_info=True)
                            continue
                        logger.exception("Couldn't read the outcome of the interrupted stream %s; refunding it", stream.id)

                done = None
                if outcome is not None:
                    description = (
                        f"Inference ({stream.model}) settled after an interruption: "
                        f"{int(outcome.get('prompt_tokens') or 0)} input + {int(outcome.get('generated_tokens') or 0)} output tokens"
                    )
                    if stream.capture:
                        done = store.finalize_generation(db, stream.id, outcome, charged_usd=stream.hold_usd, now=now, stale=True, description=description)
                    else:
                        inputs = db.query(Run.inputs).filter(Run.id == stream.id).scalar()
                        db.commit()
                        # A text too large for its row is written before the row says so
                        packed = await store.pack_text(stream.user_id, stream.id, store.text_document(inputs, stream.model, outcome))
                        done = store.finalize_text(db, stream.id, packed, charged_usd=stream.hold_usd, now=now, stale=True, description=description)
                    if done is None:
                        # The stream was alive after all and settled itself meanwhile
                        db.rollback()
                        continue
                    db.commit()
                    recovered += 1
                    logger.warning(
                        "Settled the interrupted stream %s of user %s to $%.4f and kept it", stream.id, stream.user_id, done["cost"],
                    )
                else:
                    if not store.fail_stream(db, stream.id, now):
                        db.rollback()
                        continue
                    if stream.hold_usd:
                        credit_refund(
                            db, stream.user_id, stream.hold_usd, TransactionType.INFERENCE_REFUND,
                            f"Inference ({stream.model}) interrupted: charge refunded", minimum=0.0001,
                        )
                    db.commit()
                    recovered += 1
                    logger.warning("Refunded $%.4f to user %s for a stream that was cut off (%s)", stream.hold_usd or 0, stream.user_id, stream.id)
                    if stream.capture:
                        # Whatever its worker wrote before the row failed
                        await store.delete_prefix(stream.user_id, stream.id)
                if recorded:
                    await outcomes.forget(stream.id)
            except Exception:
                db.rollback()
                logger.exception("Couldn't recover the interrupted stream %s", stream.id)
    finally:
        db.close()
    return recovered


def recover_turns(now: Optional[datetime] = None) -> int:
    """Free assistant chats whose turn died with its process, refunding the hold it had open. Returns how many."""
    from services import assistant

    db = SessionLocal()
    try:
        return assistant.release_dead_turns(db, now)
    finally:
        db.close()


async def recover() -> None:
    try:
        await recover_streams()
    except Exception:
        logger.exception("Recovering interrupted streams failed")
    recover_turns()


async def finish_removals() -> int:
    db = SessionLocal()
    try:
        return await store.finish_marked(db)
    finally:
        db.close()


async def expire_runs(now: Optional[datetime] = None) -> tuple[int, int]:
    """(runs expired, records purged). Captures whose attention's time passed first lose that, and keep the rest."""
    db = SessionLocal()
    try:
        expired = await store.expire(db, now)
        await store.expire_attention(db, now)
        return expired, store.purge(db, now)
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
    await expire_runs()


async def recount() -> int:
    """Set every user's storage counters from their rows. Returns how many were off."""
    db = SessionLocal()
    try:
        users = {u for (u,) in db.query(StorageUsage.user_id)} | {u for (u,) in db.query(Run.user_id).distinct()}
        # A deleted account's counters go with it: recounting one would write its row back
        users -= {u for (u,) in db.query(User.id).filter(User.deletion_requested_at.isnot(None))}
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
        gone = [
            (run_id, user_id, missing)
            for run_id, parts, user_id in stored
            for missing in [[part["key"] for part in store._part_entries(parts).values() if part.get("key") and part["key"] not in present]]
            if missing
        ]
        if len(gone) >= AUDIT_LOST_FLOOR and len(gone) > AUDIT_MAX_LOST_SHARE * len(stored):
            logger.error(
                "The audit found %d of %d stored runs with parts missing and marked none lost: is this the store the runs are in?",
                len(gone), len(stored),
            )
            gone = []
        for run_id, user_id, missing in gone:
            if store._mark(db, run_id, "lost", ("stored",)):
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


async def collect() -> dict:
    """Report the Modal volumes' folders that no row refers to; remove them only where VOLUME_COLLECT_DELETE says so."""
    from services import volume_collection

    return await volume_collection.collect()


async def delete_accounts() -> dict:
    """Remove what deleted accounts left (services/account.py). Raises when a step failed for one, so the task's row shows it."""
    from services import account

    return await account.sweep()


TASKS = (
    Task("recover", every=60, lease=120, delay=5, run=recover),
    Task("finish", every=300, lease=600, delay=30, run=finish_removals),
    Task("expire", every=600, lease=1200, delay=60, run=expire),
    Task("jobs", every=600, lease=1200, delay=60, run=reconcile_jobs, storage=False),
    Task("recount", every=86400, lease=3600, delay=180, run=recount),
    Task("audit", every=7 * 86400, lease=3600, delay=600, run=audit),
    Task("collect", every=7 * 86400, lease=3600, delay=900, run=collect),
    Task("accounts", every=600, lease=1800, delay=90, run=delete_accounts),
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
    if not blobstore.authoritative():
        logger.info(
            "This backend's store isn't the database's own (not production; RUNS_MAINTENANCE=on says otherwise): "
            "it settles jobs, and leaves stored runs, streams and circuit graphs to the backend whose store it is"
        )
    await asyncio.gather(*(_loop(task) for task in TASKS))
