"""
The store of runs (STORAGE_PLAN.md): every charged lab run is kept for its user when it
finishes, with its inputs and the versions of its models, for RECENT_DAYS; then its result goes
and a record stays RECORD_DAYS.

Where a run's bytes live: a row in `runs` (what lists show, the request, a summary); the result
as the exact JSON its route returned, gzipped, in the row when it is small (RUNS_INLINE_MAX_BYTES)
and otherwise as an object in the blob store; and the user's own rows, texts and prompts as
input blobs, stored once per user and content, when they are too large for the row.

The rules every path here keeps:
- A storage failure never fails or refunds a paid run. record() returns the run either way,
  with stored.kept false when it couldn't be kept; such a run stays in this process's memory
  for a few hours (services/runs/cache.py), so tools that take its run_id still work.
- Object first, then the row, on write. Mark, objects, then rows on expiry and deletion, so a
  row always outlives its objects and a crash midway is finished later (services/maintenance.py).
- Every query filters by the user; another user's run is not found.
- No transaction is open across an await.
- Reading a run starts no GPU and writes no ledger transaction.
"""

import asyncio
import copy
import gzip
import hashlib
import json
import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import SimpleNamespace
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import DateTime, bindparam, func, or_, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.database import Run, RunBlob, RunInputRef
from services.blobstore import BlobNotFound, get_blobstore
from services.credit_service import BACKEND_WRITE_BYTES_PER_USD, RECENT_DAYS, RECORD_DAYS
from services.custom_models import custom_model_versions
from services.runs import cache, kinds, usage

logger = logging.getLogger(__name__)

# A gzipped result at most this large is kept in its row; larger ones are objects. 2 KiB while
# the database is on Supabase's free plan (500 MB in all); 8 KiB once it isn't.
INLINE_MAX_BYTES = int(os.getenv("RUNS_INLINE_MAX_BYTES", "2048"))
# The request as stored in a row is at most this; the user's own text beyond it becomes input blobs
INPUTS_MAX_BYTES = 4096
SUMMARY_MAX_BYTES = 2048
GZIP_LEVEL = 6
# A failed generation's row is kept this long
FAILED_DAYS = 1

# A run as lists show it, and as expiry and deletion find it
LISTED = ("stored", "expiring", "expired")
REMOVABLE = ("stored", "expiring", "expired", "lost", "failed")


class RunNotFound(Exception):
    """No such run of this user."""


class RunGone(Exception):
    """The run's result is gone: it expired (code "expired") or its parts are missing ("lost"). info: its record."""

    def __init__(self, code: str, info: dict):
        super().__init__(code)
        self.code = code
        self.info = info


@dataclass
class Loaded:
    info: dict  # What lists show
    doc: dict  # The result, as its route returned it
    inputs: dict  # The request, with input blobs resolved
    kept: bool = True


# Keys and encoding

def run_prefix(user_id: int, run_id: str) -> str:
    return f"u/{user_id}/r/{run_id}/"


def _result_key(user_id: int, run_id: str) -> str:
    return f"{run_prefix(user_id, run_id)}result.json.gz"


def _input_key(user_id: int, sha256: str) -> str:
    # A suffix per stored copy: a blob deleted with its last reference and one uploaded again at
    # the same moment then never share a key, so the delete can't take the new copy
    return f"u/{user_id}/in/{sha256}-{secrets.token_hex(4)}.json.gz"


def _dump(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _iso(at: Optional[datetime]) -> Optional[str]:
    return at.isoformat(timespec="seconds") + "Z" if at is not None else None


def _end_read(db: Session) -> None:
    """End the session's read transaction before an await (nothing is held across it)."""
    db.commit()


# Unsaving returns a run to the unsaved for at least this long, so it can be saved again or downloaded
UNSAVE_GRACE = timedelta(hours=24)


def model_changed(models: Optional[list], versions: Optional[dict[str, str]]) -> bool:
    """Whether a custom model a run was made on has since been retrained, replaced or deleted (versions: custom_model_versions)."""
    if versions is None:
        return False
    return any(m.get("kind") == "custom" and versions.get(m.get("id")) != m.get("version") for m in models or [])


def info(row: Run, versions: Optional[dict[str, str]] = None) -> dict:
    """A run as lists and responses show it. With versions (the user's custom models' current ones), whether its model has changed."""
    expired = row.status in ("expiring", "expired")
    return {
        "model_changed": model_changed(row.models, versions),
        "id": row.public_id,
        "kind": row.kind,
        "view": row.view,
        "page": kinds.KINDS[row.kind].page if row.kind in kinds.KINDS else None,
        "label": kinds.label(row.kind, row.view),
        "title": row.title or kinds.label(row.kind, row.view),
        "model": row.model,
        "models": row.models or [],
        "summary": row.summary or {},
        "status": "expired" if expired else row.status,
        "saved": bool(row.pinned),
        "bytes": 0 if expired else int(row.bytes or 0),
        "cost": float(row.cost_usd) if row.cost_usd is not None else None,
        "created_at": _iso(row.created_at),
        "expires_at": _iso(row.expires_at),
    }


# Writing

@dataclass
class _Blob:
    sha256: str
    data: bytes  # Gzipped canonical JSON
    key: Optional[str] = None  # Set when this call wrote its object


def _pack(kind: str, view: Optional[str], response: dict) -> tuple[dict, int, bytes]:
    """(the document, its size as JSON, its gzip). Runs in a thread: a large result takes seconds."""
    doc = kinds.encode(kind, view, response)
    raw = _dump(doc)
    return doc, len(raw), gzip.compress(raw, GZIP_LEVEL)


def _split_inputs(kind: str, request: dict) -> tuple[dict, list[_Blob]]:
    """
    The request as the row stores it, and the input blobs it then refers to: while it is over
    INPUTS_MAX_BYTES its largest field of the user's own text is replaced by {"$blob": sha256};
    a request that is still too large is stored whole as one blob. Runs in a thread.
    """
    inputs = copy.deepcopy(request)
    blobs: list[_Blob] = []

    def blob(value: Any) -> dict:
        raw = _canonical(value)
        sha = hashlib.sha256(raw).hexdigest()
        if all(b.sha256 != sha for b in blobs):
            blobs.append(_Blob(sha, gzip.compress(raw, GZIP_LEVEL)))
        return {"$blob": sha}

    fields = sorted(kinds.text_fields(kind, inputs), key=lambda f: len(_dump(f[0][f[1]])), reverse=True)
    for holder, key in fields:
        if len(_dump(inputs)) <= INPUTS_MAX_BYTES:
            break
        holder[key] = blob(holder[key])
    if len(_dump(inputs)) > INPUTS_MAX_BYTES:
        blobs.clear()
        inputs = blob(request)
    return inputs, blobs


def _fit_summary(summary: dict) -> dict:
    if len(_dump(summary)) <= SUMMARY_MAX_BYTES:
        return summary
    return {"line": str(summary.get("line", ""))[:200]}


def new_public_id(kind: str) -> str:
    return f"{kind}-{secrets.token_hex(4)}"


async def record(
    db: Session,
    user_id: int,
    kind: str,
    request: Any,
    response: dict,
    *,
    models: list[dict],
    cost: float,
    view: Optional[str] = None,
) -> dict:
    """
    Keep a run that was just charged. Sets response["run_id"] and response["stored"], and
    returns the latter: {"kept": True, "run_id", "bytes", "expires_at"}, or {"kept": False,
    "reason"} ("error": the store failed; "too_large": over what its charge pays to write).
    Never raises: the run was paid for, and is returned whatever the store does.

    Args:
        request: The route's request (a pydantic model or a dict); the run's inputs
        response: The route's result, before its response model
        models: The models it ran on (kinds.model_entry of each resolved ModelRef)
        cost: What it was charged, in USD
    """
    public_id = new_public_id(kind)
    response["run_id"] = public_id
    inputs: dict = {}
    doc: Optional[dict] = None
    packed = None
    try:
        inputs = request.model_dump(mode="json") if hasattr(request, "model_dump") else copy.deepcopy(request)
        doc, raw_bytes, gz = await asyncio.to_thread(_pack, kind, view, response)
        packed = (raw_bytes, gz)
        stored, row_info = await _keep(db, user_id, kind, view, public_id, inputs, doc, gz, models, cost)
    except Exception:
        logger.exception("Couldn't keep %s run %s of user %s", kind, public_id, user_id)
        try:
            db.rollback()
        except Exception:
            logger.exception("Couldn't roll back after failing to keep run %s", public_id)
        stored, row_info = {"kept": False, "reason": "error"}, None

    try:
        size = packed[0] if packed else len(_dump(inputs)) + 1_000_000
        # A run that wasn't kept is held as it is; if even its JSON couldn't be made, as the route built it
        held = doc if doc is not None else response
        if row_info is None:
            title, model, summary = (kinds.describe(kind, view, doc) if doc is not None else (kinds.label(kind, view), None, {}))
            row_info = {
                "id": public_id, "kind": kind, "view": view, "page": kinds.KINDS[kind].page, "label": kinds.label(kind, view),
                "title": title[:200], "model": model, "models": models, "summary": _fit_summary(summary), "status": "unkept",
                "saved": False, "bytes": 0, "cost": float(cost), "created_at": _iso(datetime.utcnow()), "expires_at": None,
            }
        cache.put(cache.Entry(user_id, public_id, kind, view, held, inputs, row_info, kept=bool(stored["kept"]), size=size))
    except Exception:
        logger.exception("Couldn't hold run %s in memory", public_id)

    response["stored"] = stored
    return stored


async def _keep(
    db: Session, user_id: int, kind: str, view: Optional[str], public_id: str, inputs: dict, doc: dict, gz: bytes,
    models: list[dict], cost: float,
) -> tuple[dict, Optional[dict]]:
    """Write a run's objects, then its row. Returns (stored, the row's info when it was kept)."""
    store = get_blobstore()
    run_id = str(uuid.uuid4())
    row_inputs, blobs = await asyncio.to_thread(_split_inputs, kind, inputs)
    inline = len(gz) <= INLINE_MAX_BYTES

    existing = _existing_blobs(db, user_id, [b.sha256 for b in blobs])
    _end_read(db)
    new_bytes = (0 if inline else len(gz)) + sum(len(b.data) for b in blobs if b.sha256 not in existing)
    if new_bytes > float(cost) * BACKEND_WRITE_BYTES_PER_USD:
        logger.info("Not keeping %s run %s of user %s: %d bytes is over what $%.4f pays to write", kind, public_id, user_id, new_bytes, cost)
        return {"kept": False, "reason": "too_large"}, None

    written: list[str] = []
    try:
        for b in blobs:
            if b.sha256 not in existing:
                b.key = _input_key(user_id, b.sha256)
                await store.put(b.key, b.data, "application/json", "gzip")
                written.append(b.key)
        parts = {}
        if not inline:
            key = _result_key(user_id, run_id)
            await store.put(key, gz, "application/json", "gzip")
            written.append(key)
            parts["result"] = {"key": key, "bytes": len(gz), "type": "application/json", "encoding": "gzip"}

        title, model, summary = kinds.describe(kind, view, doc)
        now = datetime.utcnow()
        row = Run(
            id=run_id, user_id=user_id, public_id=public_id, kind=kind, view=view, status="stored", parent_id=None, root_id=run_id,
            title=title[:200], pinned=False, model=model, models=models, inputs=row_inputs, summary=_fit_summary(summary),
            result=gz if inline else None, parts=parts, store=store.name, format=kinds.KINDS[kind].format, bytes=0,
            cost_usd=Decimal(str(round(float(cost), 4))), created_at=now, finalized_at=now, expires_at=now + timedelta(days=RECENT_DAYS),
        )
        for attempt in (0, 1):
            try:
                unused = _insert(db, row, blobs, len(gz))
                break
            except (_BlobVanished, IntegrityError) as e:
                # An input blob this run counted on was deleted with its last other reference
                # just now: store it again, once
                db.rollback()
                if attempt or not blobs:
                    raise
                logger.info("Storing run %s's inputs again (%s)", public_id, type(e).__name__)
                for b in blobs:
                    if b.key is None:
                        b.key = _input_key(user_id, b.sha256)
                        await store.put(b.key, b.data, "application/json", "gzip")
                        written.append(b.key)
    except Exception:
        await _delete_quietly(store, written)
        raise
    # Copies another request stored first (the same upload, sent twice at once)
    await _delete_quietly(store, unused)
    return {"kept": True, "run_id": public_id, "bytes": int(row.bytes), "expires_at": _iso(row.expires_at)}, info(row)


class _BlobVanished(Exception):
    pass


def _existing_blobs(db: Session, user_id: int, shas: list[str]) -> set[str]:
    if not shas:
        return set()
    return {sha for (sha,) in db.query(RunBlob.sha256).filter(RunBlob.user_id == user_id, RunBlob.sha256.in_(shas))}


def _insert(db: Session, row: Run, blobs: list[_Blob], result_bytes: int) -> list[str]:
    """
    One transaction: the run's row, its input blobs' rows (those not there yet) and references,
    and its bytes counted. Returns the keys this call wrote that another request's row made
    unnecessary. No await inside.
    """
    unused: list[str] = []
    total = result_bytes
    db.add(row)
    db.flush()
    for b in blobs:
        if b.key is not None:
            inserted = db.execute(
                text(
                    "INSERT INTO run_blobs (user_id, sha256, bytes, key, created_at) VALUES (:user_id, :sha, :bytes, :key, :now) "
                    "ON CONFLICT (user_id, sha256) DO NOTHING"
                ).bindparams(bindparam("now", type_=DateTime)),
                {"user_id": row.user_id, "sha": b.sha256, "bytes": len(b.data), "key": b.key, "now": datetime.utcnow()},
            ).rowcount
            if not inserted:
                unused.append(b.key)
        found = db.query(RunBlob.id, RunBlob.bytes).filter(RunBlob.user_id == row.user_id, RunBlob.sha256 == b.sha256).first()
        if found is None:
            raise _BlobVanished(b.sha256)
        db.add(RunInputRef(run_id=row.id, blob_id=found.id))
        total += int(found.bytes)
    row.bytes = total
    usage.add_recent(db, row.user_id, total)
    db.commit()
    return unused


async def _delete_quietly(store, keys: list[str]) -> None:
    if not keys:
        return
    try:
        await store.delete(keys)
    except Exception:
        logger.exception("Couldn't delete %d objects that no row refers to (the audit will)", len(keys))


def keep_in_memory(user_id: int, kind: str, doc: dict, inputs: Optional[dict] = None, view: Optional[str] = None) -> str:
    """Hold a run in this process's memory only, as record() does for one it couldn't keep; returns its ID (tests)."""
    public_id = new_public_id(kind)
    row_info = {"id": public_id, "kind": kind, "view": view, "label": kinds.label(kind, view), "status": "unkept",
                "created_at": _iso(datetime.utcnow())}
    cache.put(cache.Entry(user_id, public_id, kind, view, doc, inputs or {}, row_info, kept=False, size=len(_dump(inputs or {})) + 1024))
    return public_id


# Reading

def _row(db: Session, user_id: int, public_id: str) -> Optional[Run]:
    return db.query(Run).filter(Run.user_id == user_id, Run.public_id == (public_id or "").strip()).first()


def _store_named(name: Optional[str]):
    store = get_blobstore()
    if name and name != store.name:
        raise RuntimeError(f"This run's parts are in the {name} store, and this backend reads the {store.name} store")
    return store


def _check_readable(row: Optional[Run], kind: Optional[str]) -> Run:
    if row is None or (kind is not None and row.kind != kind):
        raise RunNotFound()
    if row.status in ("expiring", "expired"):
        raise RunGone("expired", info(row))
    if row.status == "lost":
        raise RunGone("lost", info(row))
    if row.status != "stored":
        raise RunNotFound()
    return row


async def _resolve(store, value: Any, keys: dict[str, str]) -> Any:
    """The stored request with each {"$blob": sha256} replaced by the blob's content."""
    if isinstance(value, dict):
        if set(value) == {"$blob"}:
            key = keys.get(value["$blob"])
            if key is None:
                raise BlobNotFound(value["$blob"])
            data = await store.get(key)
            return json.loads(await asyncio.to_thread(gzip.decompress, data))
        return {k: await _resolve(store, v, keys) for k, v in value.items()}
    if isinstance(value, list):
        return [await _resolve(store, v, keys) for v in value]
    return value


async def load(db: Session, user_id: int, public_id: str, kind: Optional[str] = None) -> Loaded:
    """
    A user's run by its ID: its result and its request, from memory when it was read lately,
    else from the store. No GPU, no charge.

    Raises:
        RunNotFound: no such run of this user (or not of this kind)
        RunGone: it expired, or its parts are missing
    """
    public_id = (public_id or "").strip()
    held = cache.get(user_id, public_id)
    if held is not None and (kind is None or held.kind == kind):
        if not held.kept:
            return Loaded(held.info, held.doc, held.inputs or {}, kept=False)
        # A copy of a stored run: still there (it may have been deleted on another replica)?
        status = db.query(Run.status).filter(Run.user_id == user_id, Run.public_id == public_id).scalar()
        _end_read(db)
        if status == "stored":
            return Loaded(held.info, held.doc, held.inputs or {})
        cache.drop(user_id, public_id)

    row = _check_readable(_row(db, user_id, public_id), kind)
    row_info, inline, parts, row_inputs, store_name, run_id = info(row), row.result, row.parts or {}, row.inputs or {}, row.store, row.id
    keys = dict(
        db.query(RunBlob.sha256, RunBlob.key).join(RunInputRef, RunInputRef.blob_id == RunBlob.id).filter(RunInputRef.run_id == run_id)
    )
    _end_read(db)

    store = _store_named(store_name)
    try:
        data = bytes(inline) if inline is not None else await store.get(parts["result"]["key"])
        inputs = await _resolve(store, row_inputs, keys)
    except (BlobNotFound, KeyError):
        logger.error("Run %s of user %s is stored but a part is missing", public_id, user_id)
        raise RunGone("lost", row_info) from None
    raw = await asyncio.to_thread(gzip.decompress, data)
    doc = await asyncio.to_thread(json.loads, raw)
    cache.put(cache.Entry(user_id, public_id, row_info["kind"], row_info["view"], doc, inputs, row_info, kept=True, size=len(raw)))
    return Loaded(row_info, doc, inputs)


def get_info(db: Session, user_id: int, public_id: str) -> dict:
    """A run's info and what can be read of it (parts and input blobs by name, with sizes). Raises RunNotFound."""
    row = _row(db, user_id, public_id)
    if row is None or row.status not in LISTED + ("lost",):
        raise RunNotFound()
    out = info(row, custom_model_versions(db, user_id))
    if row.status in ("expiring", "expired"):
        out["inputs"] = kinds.record_inputs(row.kind, row.inputs)
        out["parts"] = []
        return out
    out["inputs"] = row.inputs
    names = []
    if row.result is not None:
        names.append({"name": "result", "bytes": len(row.result)})
    for name, part in (row.parts or {}).items():
        names.append({"name": name, "bytes": int(part.get("bytes") or 0)})
    blobs = db.query(RunBlob.sha256, RunBlob.bytes).join(RunInputRef, RunInputRef.blob_id == RunBlob.id).filter(RunInputRef.run_id == row.id)
    for sha, size in blobs:
        names.append({"name": f"in-{sha}", "bytes": int(size)})
    out["parts"] = names
    return out


def part_location(db: Session, user_id: int, public_id: str, name: str) -> tuple[Optional[bytes], Optional[str], int, Optional[str]]:
    """
    Where a part's stored (gzipped JSON) bytes are: (the bytes when they are in the row, else
    None; the object's key; its size; the store's name).

    Raises:
        RunNotFound: no such run or part
        RunGone: the run expired or is lost
    """
    row = _check_readable(_row(db, user_id, public_id), None)
    if name == "result" and row.result is not None:
        return bytes(row.result), None, len(row.result), row.store
    if name in (row.parts or {}):
        part = row.parts[name]
        return None, part["key"], int(part.get("bytes") or 0), row.store
    if name.startswith("in-"):
        blob = (
            db.query(RunBlob.key, RunBlob.bytes)
            .join(RunInputRef, RunInputRef.blob_id == RunBlob.id)
            .filter(RunInputRef.run_id == row.id, RunBlob.sha256 == name[3:])
            .first()
        )
        if blob is not None:
            return None, blob.key, int(blob.bytes), row.store
    raise RunNotFound()


def list_runs(
    db: Session, user_id: int, page: Optional[str] = None, kind: Optional[str] = None, q: Optional[str] = None,
    sort: str = "newest", limit: int = 50, offset: int = 0, saved: Optional[bool] = None,
) -> tuple[list[dict], int]:
    """A page of the user's runs (roots; expired ones as records), and how many there are. saved: only saved ones, or only unsaved."""
    query = db.query(Run).filter(Run.user_id == user_id, Run.status.in_(LISTED), Run.parent_id.is_(None))
    if saved is not None:
        query = query.filter(Run.pinned.is_(bool(saved)))
    if page:
        of_page = [k.id for k in kinds.KINDS.values() if k.page == page]
        query = query.filter(Run.kind.in_(of_page))
    if kind:
        query = query.filter(Run.kind == kind)
    if q and q.strip():
        like = f"%{q.strip().lower()}%"
        query = query.filter(or_(func.lower(Run.title).like(like), func.lower(Run.model).like(like)))
    total = query.count()
    if sort == "largest":
        order = (Run.bytes.desc(), Run.created_at.desc(), Run.id)
    else:
        order = (Run.created_at.desc(), Run.id)
    rows = query.order_by(*order).offset(offset).limit(limit).all()
    versions = custom_model_versions(db, user_id) if any(m.get("kind") == "custom" for row in rows for m in row.models or []) else {}
    return [info(row, versions) for row in rows], total


def rename(db: Session, user_id: int, public_id: str, title: str) -> dict:
    """Rename a run. Raises RunNotFound."""
    row = _row(db, user_id, public_id)
    if row is None or row.status not in LISTED:
        raise RunNotFound()
    row.title = " ".join(title.split())[:200] or row.title
    db.commit()
    cache.drop(user_id, row.public_id)
    return info(row, custom_model_versions(db, user_id))


def _tree(db: Session, user_id: int, public_id: str) -> tuple[Run, list[Run]]:
    """(a stored root run, its tree's stored rows). Raises RunNotFound, or RunGone when it expired."""
    row = _check_readable(_row(db, user_id, public_id), None)
    if row.parent_id is not None:
        # A follow-up goes with its root: only roots are saved
        raise RunNotFound()
    return row, db.query(Run).filter(Run.user_id == user_id, Run.root_id == row.root_id, Run.status == "stored").all()


def save(db: Session, user_id: int, public_id: str) -> dict:
    """
    Save a run: it and its follow-ups are kept until deleted, and count against the user's
    limit. One transaction: the room is claimed with a conditional update, then the rows are
    marked; a Save that doesn't fit changes nothing.

    Raises:
        RunNotFound, RunGone: no such stored root run of this user
        usage.StorageFull: it doesn't fit the limit (or the user has the most saved runs allowed)
    """
    row, tree = _tree(db, user_id, public_id)
    unsaved = [r for r in tree if not r.pinned]
    if unsaved:
        counted, recent = sum(usage.run_counted(r) for r in unsaved), sum(int(r.bytes or 0) for r in unsaved)
        if not usage.claim_saved(db, user_id, counted, len(unsaved), recent):
            refusal = usage.full(db, user_id, "This run")
            db.rollback()
            raise refusal
        marked = (
            db.query(Run)
            .filter(Run.id.in_([r.id for r in unsaved]), Run.status == "stored", Run.pinned.is_(False))
            .update({"pinned": True, "expires_at": None}, synchronize_session=False)
        )
        if marked != len(unsaved):
            # Another request saved, expired or deleted some of them meanwhile: this one claims nothing
            db.rollback()
            return info(_check_readable(_row(db, user_id, public_id), None), custom_model_versions(db, user_id))
        db.commit()
        for r in unsaved:
            cache.drop(user_id, r.public_id)
    return info(_row(db, user_id, public_id), custom_model_versions(db, user_id))


def unsave(db: Session, user_id: int, public_id: str, now: Optional[datetime] = None) -> dict:
    """
    Stop saving a run: it and its follow-ups stop counting against the limit and are unsaved
    runs again, until the later of RECENT_DAYS from when each was made and UNSAVE_GRACE from
    now (so saving and unsaving can't keep a run for longer than either rule alone).

    Raises:
        RunNotFound, RunGone: no such stored root run of this user
    """
    now = now or datetime.utcnow()
    row, tree = _tree(db, user_id, public_id)
    for r in [r for r in tree if r.pinned]:
        until = max(r.created_at + timedelta(days=RECENT_DAYS), now + UNSAVE_GRACE)
        unmarked = (
            db.query(Run)
            .filter(Run.id == r.id, Run.status == "stored", Run.pinned.is_(True))
            .update({"pinned": False, "expires_at": until}, synchronize_session=False)
        )
        if unmarked:
            usage.release_saved(db, user_id, usage.run_counted(r), 1, recent=int(r.bytes or 0))
        cache.drop(user_id, r.public_id)
    db.commit()
    return info(_row(db, user_id, public_id), custom_model_versions(db, user_id))


def touch_opened(db: Session, user_id: int, public_id: str) -> None:
    db.query(Run).filter(Run.user_id == user_id, Run.public_id == public_id).update({"last_opened_at": datetime.utcnow()}, synchronize_session=False)
    db.commit()


# Expiry and deletion: mark, objects, rows

def _mark(db: Session, run_id: str, status: str, where_status: tuple[str, ...], extra=None) -> bool:
    """
    One transaction: move a run to `expiring` or `deleting` (only from a status in where_status,
    so two callers can't both), stop counting its bytes, drop its input references, and clear
    its inline result. False: someone else got there first.
    """
    row = db.query(Run).filter(Run.id == run_id).populate_existing().first()
    if row is None:
        db.rollback()
        return False
    # What it counts for, from the row as it is before the mark clears its inline result
    was_stored, was_saved, counted, size, user_id, public_id = (
        row.status == "stored", bool(row.pinned), usage.run_counted(row), int(row.bytes or 0), row.user_id, row.public_id,
    )
    conditions = [Run.id == run_id, Run.status.in_(where_status), Run.status == row.status, Run.pinned.is_(was_saved)]
    if extra is not None:
        conditions.append(extra)
    marked = db.query(Run).filter(*conditions).update({"status": status, "result": None}, synchronize_session=False)
    if not marked:
        db.rollback()
        return False
    row = SimpleNamespace(user_id=user_id, public_id=public_id)
    if was_stored and was_saved:
        usage.release_saved(db, user_id, counted, 1)
    elif was_stored:
        usage.release_recent(db, user_id, size)
    db.query(RunInputRef).filter(RunInputRef.run_id == run_id).delete(synchronize_session=False)
    db.commit()
    cache.drop(row.user_id, row.public_id)
    return True


async def collect_blobs(db: Session, user_id: int) -> int:
    """Delete the user's input blobs that no run refers to any more: each row, then its object. Returns how many."""
    unreferenced = text(
        "SELECT id, key FROM run_blobs b WHERE b.user_id = :user_id "
        "AND NOT EXISTS (SELECT 1 FROM run_input_refs r WHERE r.blob_id = b.id)"
    )
    candidates = db.execute(unreferenced, {"user_id": user_id}).all()
    keys = []
    for blob_id, key in candidates:
        try:
            deleted = db.execute(
                text("DELETE FROM run_blobs WHERE id = :id AND NOT EXISTS (SELECT 1 FROM run_input_refs r WHERE r.blob_id = :id)"),
                {"id": blob_id},
            ).rowcount
            db.commit()
        except IntegrityError:
            # A run that started using it committed in between
            db.rollback()
            continue
        if deleted:
            keys.append(key)
    if not candidates:
        db.rollback()
    if keys:
        await get_blobstore().delete(keys)
    return len(keys)


async def finish(db: Session, run_id: str) -> bool:
    """
    Finish an expiry or deletion that was marked: delete the run's objects and the input blobs
    nothing refers to any more, then turn an `expiring` run into its record, or delete a
    `deleting` run's row. Safe to repeat. True when the run was finished.
    """
    row = db.query(Run).filter(Run.id == run_id, Run.status.in_(("expiring", "deleting"))).first()
    if row is None:
        db.rollback()
        return False
    user_id, status, kind, row_inputs, store_name = row.user_id, row.status, row.kind, row.inputs, row.store
    _end_read(db)

    store = _store_named(store_name)
    keys = [b.key for b in await store.list(run_prefix(user_id, run_id))]
    await store.delete(keys)
    await collect_blobs(db, user_id)

    if status == "expiring":
        db.query(Run).filter(Run.id == run_id, Run.status == "expiring").update(
            {"status": "expired", "parts": None, "result": None, "bytes": 0, "inputs": kinds.record_inputs(kind, row_inputs)},
            synchronize_session=False,
        )
    else:
        db.query(Run).filter(Run.id == run_id, Run.status == "deleting").delete(synchronize_session=False)
    db.commit()
    return True


async def delete(db: Session, user_id: int, public_ids: Optional[list[str]] = None, unsaved: bool = False) -> int:
    """
    Delete a user's runs by ID, or with unsaved every run that isn't saved: each tree's rows
    are marked, its objects deleted, then its rows. A deleted run leaves nothing. Returns how
    many runs were deleted; IDs that aren't the user's are skipped.
    """
    query = db.query(Run.root_id).filter(Run.user_id == user_id, Run.status.in_(REMOVABLE))
    if unsaved:
        query = query.filter(Run.pinned.is_(False))
    else:
        ids = [i.strip() for i in (public_ids or []) if i and i.strip()]
        if not ids:
            return 0
        query = query.filter(Run.public_id.in_(ids))
    roots = sorted({root for (root,) in query})
    # Newest first: a follow-up's row goes before the run it points to
    tree = [
        run_id
        for (run_id,) in db.query(Run.id)
        .filter(Run.user_id == user_id, Run.root_id.in_(roots), Run.status.in_(REMOVABLE))
        .order_by(Run.created_at.desc(), Run.parent_id.is_(None))
    ] if roots else []
    _end_read(db)

    deleted = 0
    for run_id in tree:
        if _mark(db, run_id, "deleting", REMOVABLE):
            deleted += 1
    for run_id in tree:
        try:
            await finish(db, run_id)
        except Exception:
            # The row is marked and no longer listed or readable; maintenance finishes it
            logger.exception("Couldn't finish deleting run %s; it will be finished later", run_id)
            db.rollback()
    return deleted


async def expire(db: Session, now: Optional[datetime] = None, batch: int = 200) -> int:
    """Expire unsaved runs whose time has passed: mark each, then remove its objects and leave its record. Returns how many."""
    now = now or datetime.utcnow()
    due = [
        run_id
        for (run_id,) in db.query(Run.id)
        .filter(Run.status == "stored", Run.pinned.is_(False), Run.expires_at < now)
        .order_by(Run.expires_at)
        .limit(batch)
    ]
    _end_read(db)
    expired = 0
    for run_id in due:
        if _mark(db, run_id, "expiring", ("stored",), extra=(Run.pinned.is_(False)) & (Run.expires_at < now)):
            expired += 1
            try:
                await finish(db, run_id)
            except Exception:
                logger.exception("Couldn't finish expiring run %s; it will be finished later", run_id)
                db.rollback()
    return expired


async def finish_marked(db: Session, batch: int = 200) -> int:
    """Finish the expiries and deletions a crash or a store failure left marked. Returns how many."""
    marked = [
        run_id
        for (run_id,) in db.query(Run.id)
        .filter(Run.status.in_(("expiring", "deleting")))
        .order_by(Run.created_at.desc(), Run.parent_id.is_(None))
        .limit(batch)
    ]
    _end_read(db)
    finished = 0
    for run_id in marked:
        try:
            finished += bool(await finish(db, run_id))
        except Exception:
            logger.exception("Couldn't finish removing run %s", run_id)
            db.rollback()
    return finished


def purge(db: Session, now: Optional[datetime] = None) -> int:
    """Delete the records of runs that expired RECORD_DAYS ago, and failed generations' rows after FAILED_DAYS. Returns how many."""
    now = now or datetime.utcnow()
    old = (Run.status.in_(("expired", "lost")), Run.expires_at < now - timedelta(days=RECORD_DAYS))
    # A follow-up's record goes before its root's, which it points to; a root some follow-up
    # still points to waits for it
    children = db.query(Run).filter(*old, Run.parent_id.isnot(None)).delete(synchronize_session=False)
    pointed_to = db.query(Run.parent_id).filter(Run.parent_id.isnot(None))
    records = db.query(Run).filter(*old, Run.id.notin_(pointed_to)).delete(synchronize_session=False)
    failed = db.query(Run).filter(Run.status == "failed", Run.created_at < now - timedelta(days=FAILED_DAYS)).delete(synchronize_session=False)
    db.commit()
    return int(children or 0) + int(records or 0) + int(failed or 0)


# Streaming generations: the up-front charge of one in flight, so that a stream whose process
# died is refunded (its result isn't stored yet)

# A pending row is the sweeper's once its expires_at passes; the stream pushes it forward while it lives
STREAM_HEARTBEAT_SECONDS = 20
STREAM_STALE_SECONDS = 120


def open_stream(db: Session, user_id: int, model: str, hold_usd: float) -> str:
    """
    A pending row for a stream that was just charged hold_usd up front. Not committed: the
    caller commits it with the charge, so neither exists without the other. Returns its ID.
    """
    run_id = str(uuid.uuid4())
    now = datetime.utcnow()
    db.add(Run(
        id=run_id, user_id=user_id, public_id=run_id, kind="generation", status="pending", root_id=run_id, model=model,
        hold_usd=Decimal(str(round(float(hold_usd), 4))), created_at=now, expires_at=now + timedelta(seconds=STREAM_STALE_SECONDS),
    ))
    return run_id


def beat_stream(db: Session, run_id: str) -> None:
    """The stream is alive: its pending row stays out of the sweeper's reach a while longer. Commits."""
    db.query(Run).filter(Run.id == run_id, Run.status == "pending").update(
        {"expires_at": datetime.utcnow() + timedelta(seconds=STREAM_STALE_SECONDS)}, synchronize_session=False,
    )
    db.commit()


def close_stream(db: Session, run_id: str) -> bool:
    """
    Remove a stream's pending row as it settles. Not committed: the caller commits it with the
    settlement. False when the row is no longer pending: the sweeper took the stream for dead
    and refunded it, so it must not be settled again.
    """
    return bool(db.query(Run).filter(Run.id == run_id, Run.status == "pending").delete(synchronize_session=False))


def stale_streams(db: Session, now: Optional[datetime] = None, batch: int = 100) -> list[tuple[str, int, float, Optional[str]]]:
    """(run ID, user, held USD, model) of pending generations whose process stopped pushing their time forward."""
    now = now or datetime.utcnow()
    rows = (
        db.query(Run.id, Run.user_id, Run.hold_usd, Run.model)
        .filter(Run.kind == "generation", Run.status == "pending", Run.expires_at < now)
        .limit(batch)
        .all()
    )
    return [(r.id, r.user_id, float(r.hold_usd or 0), r.model) for r in rows]


def fail_stream(db: Session, run_id: str, now: Optional[datetime] = None) -> bool:
    """
    Take a dead stream's pending row (one conditional update; a second caller, or the stream
    itself settling, matches nothing). Not committed: the caller refunds its hold in the same
    transaction.
    """
    now = now or datetime.utcnow()
    return bool(
        db.query(Run)
        .filter(Run.id == run_id, Run.status == "pending", Run.expires_at < now)
        .update({"status": "failed", "finalized_at": now}, synchronize_session=False)
    )
