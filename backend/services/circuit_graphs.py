"""
Circuit graphs as stored runs (STORAGE_PLAN.md): a completed job's graph is the run whose ID is
the job's.

The circuits worker writes a job's graph to the SAE volume. When the job settles, and for every
completed job the reconciler finds whose graph hasn't been moved, the backend copies the graph
into the run store (the worker's graph.json as it is, gzipped), registers the run, then removes
the volume's copy. The order keeps the graph: the object, then the run's row, and only then the
volume file; a step that fails leaves the graph where it was, to be moved on a later pass.

A graph built from now on is kept 30 days unless saved, like every run. One that existed when
graphs became runs (circuit_jobs.predates_runs) is registered saved, and counts against its
user's storage limit even when that puts the account over it: a limit that is full never
refuses or loses a graph the account already had.

circuit_jobs stays as the job and its billing. A graph is read from the store, or from the
volume while it hasn't been moved.

Only a backend whose store is the database's own moves a graph (blobstore.authoritative():
production, or a stack told so outright). Any other, such as a development backend pointed at
the production database with a local folder for a store, moves nothing: the graph stays on the
volume, where it is still read from, until production's reconciler moves it.
"""

import json
import logging
from typing import Optional

from sqlalchemy.orm import Session

from core.circuits.store import graph_directory, graph_path
from models.database import CircuitJob, Run, User
from services import atlas_store, blobstore
from services.custom_models import ModelRef
from services.runs import kinds, store

logger = logging.getLogger(__name__)

KIND = "circuit"
# Graphs moved in one pass of the reconciler (each is a read from the volume and a write to the store)
MOVED_PER_PASS = 50


class GraphGone(Exception):
    """
    A completed job's graph can't be read: it expired ("expired"), was deleted ("deleted"), is
    missing ("missing"), or is in a store this backend doesn't read ("unavailable").
    """

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def run_status(db: Session, job: CircuitJob) -> Optional[str]:
    """What became of a completed job's graph as a run: "stored", "expired" (its record is left), or None (no run)."""
    status = db.query(Run.status).filter(Run.user_id == job.user_id, Run.public_id == job.job_id).scalar()
    if status == "stored":
        return "stored"
    return "expired" if status in ("expiring", "expired", "lost") else None


def where(db: Session, job: CircuitJob) -> Optional[str]:
    """
    Where a job's graph is: "stored" (a run in the account), "volume" (built, not moved yet),
    "expired" or "deleted" (it was a run), or None (the job didn't complete).
    """
    if job.status != "completed":
        return None
    status = run_status(db, job)
    if status is not None:
        return status
    return "deleted" if job.graph_moved else "volume"


async def _remove_from_volume(job_id: str) -> None:
    """Remove a job's graph folder from the SAE volume (nothing to do if it isn't there)."""
    directory = graph_directory(job_id)
    try:
        await atlas_store._saes_volume().remove_file.aio(atlas_store.volume_path(directory), recursive=True)
    except FileNotFoundError:
        pass
    atlas_store.forget(directory)


def _set_moved(db: Session, job_id: str) -> None:
    db.query(CircuitJob).filter(CircuitJob.job_id == job_id).update({"graph_moved": True}, synchronize_session=False)
    db.commit()


async def move(db: Session, job_id: str) -> Optional[str]:
    """
    Move a completed job's graph from the volume into the run store, once: register it as the
    run whose ID is the job's (saved, for a job from before graphs were runs), then remove the
    volume's copy. Safe to repeat, and never raises. Returns where the graph now is ("stored",
    "volume" when it couldn't be moved yet, "expired" or "deleted"), or None when the job has none.
    """
    try:
        job = db.query(CircuitJob).filter(CircuitJob.job_id == job_id).first()
        if job is None or job.status != "completed":
            db.rollback()
            return None
        if job.graph_moved:
            return where(db, job)
        if not blobstore.authoritative():
            # Not this backend's to move: its store isn't the one the database's runs are in
            located = where(db, job)
            db.rollback()
            return located
        if db.query(User.deletion_requested_at).filter(User.id == job.user_id).scalar() is not None:
            # Its account is being deleted: the graph is removed where it is (services/account.py), not made a run
            located = where(db, job)
            db.rollback()
            return located
        user_id, saved = job.user_id, bool(job.predates_runs)

        if run_status(db, job) is None:
            try:
                raw = await atlas_store.read_uncached(graph_path(job_id))
            except FileNotFoundError:
                # Nothing to move (its file was lost before graphs were runs): the job says so from now on
                logger.error("Circuit job %s is completed but its graph isn't on the volume", job_id)
                _set_moved(db, job_id)
                return "deleted"
            graph = json.loads(raw)
            request = {"model": job.model_id, "transcoders": job.transcoders, "prompt": job.prompt, "target": job.target}
            cost = float(job.cost_usd) - float(job.refunded_usd or 0)
            created_at = job.created_at
            db.commit()
            stored = await store.record(
                db, user_id, KIND, request, graph, models=[kinds.model_entry("model", ModelRef(job.model_id))], cost=cost,
                public_id=job_id, saved=saved, created_at=created_at, raw=raw,
            )
            if not stored["kept"]:
                # Another pass registered it at the same moment, or the store is down: its row decides
                job = db.query(CircuitJob).filter(CircuitJob.job_id == job_id).first()
                if job is None or run_status(db, job) is None:
                    db.rollback()
                    logger.warning("Circuit graph %s couldn't be moved into the store (%s); it stays on the volume", job_id, stored.get("reason"))
                    return "volume"

        # Its run's row is committed: the volume's copy can go
        db.rollback()
        await _remove_from_volume(job_id)
        _set_moved(db, job_id)
        job = db.query(CircuitJob).filter(CircuitJob.job_id == job_id).first()
        return where(db, job)
    except Exception:
        logger.exception("Couldn't move circuit graph %s into the store; it will be tried again", job_id)
        try:
            db.rollback()
        except Exception:
            pass
        return "volume"


async def move_pending(db: Session, limit: int = MOVED_PER_PASS) -> int:
    """
    Move the graphs of completed jobs that are still on the volume (oldest first). Returns how
    many are now runs: none on a backend whose store isn't the database's own.
    """
    if not blobstore.authoritative():
        return 0
    job_ids = [
        job_id
        for (job_id,) in db.query(CircuitJob.job_id)
        .filter(CircuitJob.status == "completed", CircuitJob.graph_moved.is_(False))
        .order_by(CircuitJob.created_at)
        .limit(limit)
    ]
    db.commit()
    moved = 0
    for job_id in job_ids:
        if await move(db, job_id) == "stored":
            moved += 1
    return moved


async def read(db: Session, job: CircuitJob) -> dict:
    """
    A completed job's graph (core.circuits.trace.trace's result): from the run store, or from
    the volume while it hasn't been moved. No GPU, no charge.

    Raises:
        GraphGone: it expired or was deleted with its run, or its file is missing
    """
    try:
        return (await store.load(db, job.user_id, job.job_id, kind=KIND)).doc
    except store.RunGone as e:
        if e.code == "expired":
            raise GraphGone("expired", "This graph has expired (graphs are kept 30 days unless saved)") from None
        raise GraphGone("missing", "This graph's file is missing") from None
    except store.RunNotFound:
        pass
    except RuntimeError:
        # Its run is in another store than this backend reads (production's, seen from a development backend)
        raise GraphGone("unavailable", "This graph is kept in a store this backend doesn't read") from None
    if job.graph_moved:
        raise GraphGone("deleted", "This graph was deleted")
    try:
        return json.loads(await atlas_store.read_bytes(graph_path(job.job_id)))
    except FileNotFoundError:
        raise GraphGone("missing", "This graph's file is missing") from None
