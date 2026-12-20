"""
The store of runs (STORAGE_PLAN.md): every charged lab run is kept for its user when it
finishes, with its inputs and the versions of its models, for RECENT_DAYS; then its result goes
and a record stays RECORD_DAYS.

Where a run's bytes live: a row in `runs` (what lists show, the request, a summary); the result
as the exact JSON its route returned, gzipped, in the row when it is small (RUNS_INLINE_MAX_BYTES)
and otherwise as an object in the blob store; and the user's own rows, texts and prompts as
input blobs, stored once per user and content, when they are too large for the row. An input
blob goes with the last run that refers to it, unless its user saved it under a name
(services/runs/inputs.py).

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

from core.runs import codec
from models.database import Run, RunBlob, RunInputRef
from services.blobstore import BlobNotFound, get_blobstore
from services.credit_service import (
    BACKEND_WRITE_BYTES_PER_USD,
    RECENT_BYTES_PER_USD,
    RECENT_DAYS,
    RECORD_DAYS,
    calculate_inference_cost,
    settle_inference_uncommitted,
)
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


@dataclass
class Parent:
    """The run a follow-up follows (find_parent)."""

    public_id: str
    kind: str
    # False: it couldn't be kept and is only in this process's memory, so its follow-ups aren't kept either
    kept: bool
    models: list
    row_id: Optional[str] = None
    root_id: Optional[str] = None


# Keys and encoding

def user_prefix(user_id: int) -> str:
    """
    Where everything a user has in the store is kept. It ends at a separator, so user 1's
    prefix is never the start of user 10's keys.
    """
    if type(user_id) is not int or user_id <= 0:
        raise ValueError(f"Not a user ID: {user_id!r}")
    return f"u/{user_id}/"


def run_prefix(user_id: int, run_id: str) -> str:
    return f"{user_prefix(user_id)}r/{run_id}/"


def _result_key(user_id: int, run_id: str) -> str:
    return f"{run_prefix(user_id, run_id)}result.json.gz"


def _input_key(user_id: int, sha256: str) -> str:
    # A suffix per stored copy: a blob deleted with its last reference and one uploaded again at
    # the same moment then never share a key, so the delete can't take the new copy
    return f"{user_prefix(user_id)}in/{sha256}-{secrets.token_hex(4)}.json.gz"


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


def info(row: Run, versions: Optional[dict[str, str]] = None, parent: Optional[str] = None) -> dict:
    """
    A run as lists and responses show it. With versions (the user's custom models' current
    ones), whether its model has changed. parent: for a follow-up, the ID of the run it follows.
    """
    expired = row.status in ("expiring", "expired")
    capture = {}
    if row.kind == "generation" and row.view != kinds.TEXT:
        # A capture's attention can go before the rest of it (attention_expires_at)
        capture = {"attention": None if expired else attention_state(row.parts), "attention_expires_at": _iso(row.attention_expires_at)}
    return {
        **capture,
        "model_changed": model_changed(row.models, versions),
        "parent": parent,
        # The kind of input of the user's own it ran on, which can be saved under a name (services/runs/inputs.py)
        "input": None if expired else kinds.own_input(row.kind, row.inputs),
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


def attention_state(parts: Optional[dict]) -> Optional[str]:
    """Whether a stored capture still has its attention: "kept", "dropped" (its time passed), or None (it never had any)."""
    parts = parts or {}
    if any(codec.attention_layer(name) is not None for name in parts):
        return "kept"
    return "dropped" if parts.get("attention") in ("dropping", "dropped") else None


def _part_entries(parts: Optional[dict]) -> dict[str, dict]:
    """A row's parts that are objects: {name: {key, bytes, type, encoding}} (without markers like attention: "dropped")."""
    return {name: part for name, part in (parts or {}).items() if isinstance(part, dict)}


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


def find_parent(db: Session, user_id: int, public_id: Optional[str], kinds_allowed: tuple[str, ...]) -> Optional[Parent]:
    """
    The run a follow-up says it follows (its request's parent_run_id), if it is one of this
    user's runs of a kind it can follow and still has its result: a stored run, or one that
    couldn't be kept and is held in memory. None for anything else (another user's ID, another
    kind, an expired run): the follow-up is then kept on its own.
    """
    public_id = (public_id or "").strip()
    if not public_id:
        return None
    held = cache.get(user_id, public_id)
    if held is not None and not held.kept:
        return Parent(public_id, held.kind, False, list(held.info.get("models") or [])) if held.kind in kinds_allowed else None
    row = (
        db.query(Run.id, Run.root_id, Run.kind, Run.status, Run.models)
        .filter(Run.user_id == user_id, Run.public_id == public_id)
        .first()
    )
    if row is None or row.kind not in kinds_allowed or row.status != "stored":
        return None
    return Parent(public_id, row.kind, True, list(row.models or []), row.id, row.root_id)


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
    parent: Optional[Parent] = None,
    public_id: Optional[str] = None,
    saved: bool = False,
    created_at: Optional[datetime] = None,
    raw: Optional[bytes] = None,
) -> dict:
    """
    Keep a run that was just charged. Sets response["run_id"] and response["stored"], and
    returns the latter: {"kept": True, "run_id", "bytes", "expires_at", "saved"}, or {"kept":
    False, "reason"} ("error": the store failed; "too_large": over what its charge pays to
    write; "parent": it follows a run that couldn't be kept). Never raises: the run was paid
    for, and is returned whatever the store does.

    A follow-up (parent) goes with its root: it restarts the 30 days of an unsaved tree, and is
    saved with a saved root when it fits the limit; when it doesn't it is kept unsaved for its
    own 30 days, and "note" says "storage_full".

    Args:
        request: The route's request (a pydantic model or a dict); the run's inputs
        response: The route's result, before its response model
        models: The models it ran on (kinds.model_entry of each resolved ModelRef)
        cost: What it was charged, in USD
        parent: The run it follows (find_parent)
        public_id: Its ID, when it isn't a new one (a circuit graph's is its job's)
        saved: Keep it saved from the start, counted against the limit even past it (a circuit
            graph from before graphs were stored runs)
        created_at: When it was made, when that isn't now
        raw: The result's JSON as it arrived, stored as it is instead of the response encoded again
    """
    public_id = public_id or new_public_id(kind)
    response["run_id"] = public_id
    inputs: dict = {}
    doc: Optional[dict] = None
    packed = None
    row_info = None
    try:
        inputs = request.model_dump(mode="json") if hasattr(request, "model_dump") else copy.deepcopy(request)
        if raw is not None:
            # What is read back later is the JSON as it arrived: without what this storing adds to the response
            doc = {key: value for key, value in response.items() if key not in ("run_id", "stored")}
            raw_bytes, gz = len(raw), await asyncio.to_thread(gzip.compress, raw, GZIP_LEVEL)
        else:
            doc, raw_bytes, gz = await asyncio.to_thread(_pack, kind, view, response)
        packed = (raw_bytes, gz)
        if parent is not None and not parent.kept:
            # It follows a run that is only in this process's memory: it goes the same way
            stored = {"kept": False, "reason": "parent"}
        else:
            stored, row_info = await _keep(
                db, user_id, kind, view, public_id, inputs, doc, gz, models, cost, parent=parent, saved=saved, created_at=created_at,
            )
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
            title, model, summary = (kinds.describe(kind, view, doc, inputs) if doc is not None else (kinds.label(kind, view), None, {}))
            row_info = {
                "id": public_id, "kind": kind, "view": view, "page": kinds.KINDS[kind].page, "label": kinds.label(kind, view),
                "title": title[:200], "model": model, "models": models, "summary": _fit_summary(summary), "status": "unkept",
                "saved": False, "bytes": 0, "cost": float(cost), "created_at": _iso(datetime.utcnow()), "expires_at": None,
                "parent": parent.public_id if parent is not None else None,
            }
        cache.put(cache.Entry(user_id, public_id, kind, view, held, inputs, row_info, kept=bool(stored["kept"]), size=size))
    except Exception:
        logger.exception("Couldn't hold run %s in memory", public_id)

    response["stored"] = stored
    return stored


async def _keep(
    db: Session, user_id: int, kind: str, view: Optional[str], public_id: str, inputs: dict, doc: dict, gz: bytes,
    models: list[dict], cost: float, parent: Optional[Parent] = None, saved: bool = False, created_at: Optional[datetime] = None,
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

        title, model, summary = kinds.describe(kind, view, doc, inputs)
        now = datetime.utcnow()

        def row_for(parent: Optional[Parent]) -> Run:
            return Run(
                id=run_id, user_id=user_id, public_id=public_id, kind=kind, view=view, status="stored",
                parent_id=parent.row_id if parent is not None else None, root_id=parent.root_id if parent is not None else run_id,
                title=title[:200], pinned=False, model=model, models=models, inputs=row_inputs, summary=_fit_summary(summary),
                result=gz if inline else None, parts=parts, store=store.name, format=kinds.format_of(kind, view), bytes=0,
                cost_usd=Decimal(str(round(float(cost), 4))), created_at=created_at or now, finalized_at=now,
                expires_at=now + timedelta(days=RECENT_DAYS),
            )

        row = row_for(parent)
        stored_again = False
        while True:
            try:
                unused, note = _insert(db, row, blobs, len(gz), force_saved=saved)
                break
            except _ParentGone:
                # The run it follows expired or was deleted just now: it is kept on its own
                db.rollback()
                parent = None
                row = row_for(None)
            except (_BlobVanished, IntegrityError) as e:
                # An input blob this run counted on was deleted with its last other reference
                # just now: store it again, once
                db.rollback()
                if stored_again or not blobs:
                    raise
                stored_again = True
                logger.info("Storing run %s's inputs again (%s)", public_id, type(e).__name__)
                for b in blobs:
                    if b.key is None:
                        b.key = _input_key(user_id, b.sha256)
                        await store.put(b.key, b.data, "application/json", "gzip")
                        written.append(b.key)
                row = row_for(parent)
    except Exception:
        await _delete_quietly(store, written)
        raise
    # Copies another request stored first (the same upload, sent twice at once)
    await _delete_quietly(store, unused)
    stored = {"kept": True, "run_id": public_id, "bytes": int(row.bytes), "expires_at": _iso(row.expires_at), "saved": bool(row.pinned)}
    if note:
        stored["note"] = note
    return stored, info(row, parent=parent.public_id if parent is not None else None)


class _BlobVanished(Exception):
    pass


class _ParentGone(Exception):
    pass


def _existing_blobs(db: Session, user_id: int, shas: list[str]) -> set[str]:
    if not shas:
        return set()
    return {sha for (sha,) in db.query(RunBlob.sha256).filter(RunBlob.user_id == user_id, RunBlob.sha256.in_(shas))}


def _insert(db: Session, row: Run, blobs: list[_Blob], result_bytes: int, force_saved: bool = False) -> tuple[list[str], Optional[str]]:
    """
    One transaction: the run's row, its input blobs' rows (those not there yet) and references,
    and its bytes counted. A follow-up's root is read under a lock first, so the tree can't be
    expired or deleted between that and this commit: with an unsaved root, the whole tree's 30
    days start again; with a saved one, the follow-up is saved too if it fits the limit.
    Returns (the keys this call wrote that another request's row made unnecessary, "storage_full"
    when it follows a saved run and didn't fit). No await inside.

    Raises:
        _ParentGone: its root is no longer stored
    """
    unused: list[str] = []
    total = result_bytes
    root_saved = False
    if row.parent_id is not None:
        root = db.query(Run.status, Run.pinned).filter(Run.id == row.root_id).with_for_update().first()
        if root is None or root.status != "stored":
            raise _ParentGone()
        root_saved = bool(root.pinned)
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
    note = None
    if force_saved:
        # Saved whatever the limit says: nothing the account already had is lost to it
        row.pinned, row.expires_at = True, None
        usage.add_saved(db, row.user_id, usage.run_counted(row), 1)
    elif root_saved and usage.claim_saved(db, row.user_id, usage.run_counted(row), 1, 0):
        row.pinned, row.expires_at = True, None
    else:
        usage.add_recent(db, row.user_id, total)
        if root_saved:
            note = "storage_full"
        elif row.parent_id is not None:
            db.flush()
            db.query(Run).filter(Run.root_id == row.root_id, Run.status == "stored", Run.pinned.is_(False)).update(
                {"expires_at": row.expires_at}, synchronize_session=False,
            )
    db.commit()
    return unused, note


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
    if not kinds.has_document(row.kind, row.view):
        # A capture is read piece by piece (services/runs/captures.py), not as one document
        raise RunNotFound()
    row_info = info(row, parent=_parent_public_id(db, row))
    inline, parts, row_inputs, store_name, run_id = row.result, row.parts or {}, row.inputs or {}, row.store, row.id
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


def _parent_public_id(db: Session, row: Run) -> Optional[str]:
    if row.parent_id is None:
        return None
    return db.query(Run.public_id).filter(Run.id == row.parent_id).scalar()


def follow_ups(db: Session, row: Run, versions: Optional[dict[str, str]] = None) -> list[dict]:
    """A run's follow-ups that still have their result, newest first."""
    rows = (
        db.query(Run)
        .filter(Run.user_id == row.user_id, Run.root_id == row.root_id, Run.parent_id.isnot(None), Run.status == "stored")
        .order_by(Run.created_at.desc(), Run.id)
        .all()
    )
    return [info(r, versions, parent=row.public_id) for r in rows]


def get_info(db: Session, user_id: int, public_id: str) -> dict:
    """
    A run's info and what can be read of it (parts and input blobs by name, with sizes), and
    for a root its follow-ups. Raises RunNotFound.
    """
    row = _row(db, user_id, public_id)
    if row is None or row.status not in LISTED + ("lost",):
        raise RunNotFound()
    versions = custom_model_versions(db, user_id)
    out = info(row, versions, parent=_parent_public_id(db, row))
    if row.status in ("expiring", "expired"):
        out["inputs"] = kinds.record_inputs(row.kind, row.inputs)
        out["parts"] = []
        out["follow_ups"] = []
        return out
    out["follow_ups"] = follow_ups(db, row, versions) if row.parent_id is None else []
    out["inputs"] = row.inputs
    names = []
    if row.result is not None:
        names.append({"name": "result", "bytes": len(row.result)})
    for name, part in _part_entries(row.parts).items():
        names.append({"name": name, "bytes": int(part.get("bytes") or 0), "type": part.get("type") or "application/json"})
    blobs = db.query(RunBlob.sha256, RunBlob.bytes).join(RunInputRef, RunInputRef.blob_id == RunBlob.id).filter(RunInputRef.run_id == row.id)
    for sha, size in blobs:
        names.append({"name": f"in-{sha}", "bytes": int(size)})
    out["parts"] = names
    return out


def part_location(db: Session, user_id: int, public_id: str, name: str) -> tuple[Optional[bytes], Optional[str], int, Optional[str]]:
    """
    Where a part's stored (gzipped) bytes are: (the bytes when they are in the row, else
    None; the object's key; its size; the store's name).

    Raises:
        RunNotFound: no such run or part
        RunGone: the run expired or is lost, or the part is a capture's attention that is no
            longer kept (code "part_dropped")
    """
    row = _check_readable(_row(db, user_id, public_id), None)
    if name == "result" and row.result is not None:
        return bytes(row.result), None, len(row.result), row.store
    parts = _part_entries(row.parts)
    if name in parts:
        part = parts[name]
        return None, part["key"], int(part.get("bytes") or 0), row.store
    if codec.attention_layer(name) is not None and attention_state(row.parts) == "dropped":
        raise RunGone("part_dropped", info(row))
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
    sort: str = "newest", limit: int = 50, offset: int = 0, saved: Optional[bool] = None, parent: Optional[str] = None,
) -> tuple[list[dict], int]:
    """
    A page of the user's runs (roots; expired ones as records), and how many there are. saved:
    only saved ones, or only unsaved. parent: a run's follow-ups instead of roots.
    """
    if parent:
        root = _row(db, user_id, parent)
        if root is None:
            return [], 0
        query = db.query(Run).filter(Run.user_id == user_id, Run.status.in_(LISTED), Run.root_id == root.root_id, Run.parent_id.isnot(None))
    else:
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
    return [info(row, versions, parent=parent or None) for row in rows], total


def rename(db: Session, user_id: int, public_id: str, title: str) -> dict:
    """Rename a run. Raises RunNotFound."""
    row = _row(db, user_id, public_id)
    if row is None or row.status not in LISTED:
        raise RunNotFound()
    row.title = " ".join(title.split())[:200] or row.title
    db.commit()
    cache.drop(user_id, row.public_id)
    return info(row, custom_model_versions(db, user_id), parent=_parent_public_id(db, row))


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
        # A saved capture keeps the attention it still has (one whose attention is being
        # dropped keeps its time, so that is finished)
        whole = [r.id for r in unsaved if r.attention_expires_at is not None and attention_state(r.parts) == "kept"]
        if whole:
            db.query(Run).filter(Run.id.in_(whole)).update({"attention_expires_at": None}, synchronize_session=False)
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
    runs again, until the later of RECENT_DAYS from when the newest of them was made and
    UNSAVE_GRACE from now (so saving and unsaving can't keep a run for longer than either rule alone).

    Raises:
        RunNotFound, RunGone: no such stored root run of this user
    """
    now = now or datetime.utcnow()
    row, tree = _tree(db, user_id, public_id)
    # One time for the tree, from its newest run (a follow-up restarts its tree's 30 days), so
    # a root never goes before a run that follows it
    until = max(max(r.created_at for r in tree) + timedelta(days=RECENT_DAYS), now + UNSAVE_GRACE)
    for r in [r for r in tree if r.pinned]:
        values = {"pinned": False, "expires_at": until}
        if r.kind == "generation" and attention_state(r.parts) == "kept":
            # Its attention's own time again, by the same rule
            values["attention_expires_at"] = _attention_until(r, now)
        unmarked = (
            db.query(Run)
            .filter(Run.id == r.id, Run.status == "stored", Run.pinned.is_(True))
            .update(values, synchronize_session=False)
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
    """
    Delete the user's input blobs that no run refers to any more and that have no name (a
    saved input outlives its runs: services/runs/inputs.py): each row, then its object. Returns
    how many.
    """
    unreferenced = text(
        "SELECT id, key FROM run_blobs b WHERE b.user_id = :user_id AND b.name IS NULL "
        "AND NOT EXISTS (SELECT 1 FROM run_input_refs r WHERE r.blob_id = b.id)"
    )
    candidates = db.execute(unreferenced, {"user_id": user_id}).all()
    keys = []
    for blob_id, key in candidates:
        try:
            deleted = db.execute(
                text(
                    "DELETE FROM run_blobs WHERE id = :id AND name IS NULL "
                    "AND NOT EXISTS (SELECT 1 FROM run_input_refs r WHERE r.blob_id = :id)"
                ),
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
    user_id, status, kind, row_inputs, store_name, summary = row.user_id, row.status, row.kind, row.inputs, row.store, row.summary
    # A follow-up kept while its root was being deleted points to this row: it goes first
    late = [r for (r,) in db.query(Run.id).filter(Run.parent_id == run_id)] if status == "deleting" else []
    _end_read(db)
    for child in late:
        _mark(db, child, "deleting", REMOVABLE)
        await finish(db, child)

    store = _store_named(store_name)
    keys = [b.key for b in await store.list(run_prefix(user_id, run_id))]
    await store.delete(keys)
    await collect_blobs(db, user_id)

    if status == "expiring":
        db.query(Run).filter(Run.id == run_id, Run.status == "expiring").update(
            {
                "status": "expired", "parts": None, "result": None, "bytes": 0, "attention_expires_at": None,
                "inputs": kinds.record_inputs(kind, row_inputs), "summary": kinds.record_summary(kind, summary),
            },
            synchronize_session=False,
        )
    else:
        db.query(Run).filter(Run.id == run_id, Run.status == "deleting").delete(synchronize_session=False)
    db.commit()
    return True


async def delete(db: Session, user_id: int, public_ids: Optional[list[str]] = None, unsaved: bool = False) -> int:
    """
    Delete a user's runs by ID, or with unsaved every run that isn't saved: the rows are marked,
    their objects deleted, then the rows. A root goes with its follow-ups; a follow-up named by
    its own ID goes alone. A deleted run leaves nothing. Returns how many runs were deleted;
    IDs that aren't the user's are skipped.
    """
    conditions = [Run.user_id == user_id, Run.status.in_(REMOVABLE)]
    if unsaved:
        conditions.append(Run.pinned.is_(False))
    else:
        ids = [i.strip() for i in (public_ids or []) if i and i.strip()]
        named = db.query(Run.id, Run.parent_id).filter(*conditions, Run.public_id.in_(ids)).all() if ids else []
        if not named:
            _end_read(db)
            return 0
        roots = [r.id for r in named if r.parent_id is None]
        chosen = Run.id.in_([r.id for r in named])
        conditions.append(or_(chosen, Run.root_id.in_(roots)) if roots else chosen)
    # Follow-ups first: each points to the run it follows
    tree = [run_id for (run_id,) in db.query(Run.id).filter(*conditions).order_by(Run.parent_id.is_(None), Run.created_at.desc())]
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


def _drop_rows_elsewhere(db: Session, user_id: int, here: str) -> int:
    """
    Delete the rows of a user's runs whose parts are in another store than this backend's
    (their objects can't be reached from here), follow-ups before the runs they follow. A run
    that a run in this store still follows waits for it. Returns how many rows went.
    """
    remaining = {
        run_id
        for (run_id,) in db.query(Run.id).filter(Run.user_id == user_id, Run.store.isnot(None), Run.store != here, Run.status != "pending")
    }
    dropped = 0
    while remaining:
        followed = {parent for (parent,) in db.query(Run.parent_id).filter(Run.parent_id.in_(remaining))}
        leaves = list(remaining - followed)
        if not leaves:
            break
        db.query(RunInputRef).filter(RunInputRef.run_id.in_(leaves)).delete(synchronize_session=False)
        db.query(Run).filter(Run.id.in_(leaves), Run.user_id == user_id).delete(synchronize_session=False)
        db.commit()
        for run_id in leaves:
            logger.warning("Run %s of user %s is in another store than this backend's: its row is deleted, its objects aren't", run_id, user_id)
        dropped += len(leaves)
        remaining -= set(leaves)
    _end_read(db)
    return dropped


async def delete_everything(db: Session, user_id: int) -> dict:
    """
    Remove everything a user has in the store, for the deletion of their account
    (services/account.py): every run, saved or not, with its record; every input blob, saved
    under a name or not; and whatever else is under the user's prefix (parts no row names). Mark, objects, then rows, as
    every deletion here. Safe to repeat.

    A generation still in flight (pending) is not touched: it is left for its stream or the
    sweeper to settle, and counted in what is returned. A run whose parts are in another store
    than this backend's (kept by a development backend on this database) loses its row here;
    its objects are out of this backend's reach and are counted, not removed.

    Returns {"runs", "objects", "pending", "elsewhere"}: runs and objects removed, generations
    still in flight, and runs whose objects are in a store this backend can't reach.

    Raises whatever the store raises: nothing is reported gone that wasn't removed.
    """
    prefix = user_prefix(user_id)
    store = get_blobstore()
    removed, elsewhere = 0, 0
    # Twice: what a request still in flight wrote during the first pass goes on the second, and
    # so does a run in another store that a run in this one followed
    for _ in range(2):
        elsewhere += _drop_rows_elsewhere(db, user_id, store.name)
        tree = [
            run_id
            for (run_id,) in db.query(Run.id)
            .filter(Run.user_id == user_id, Run.status.in_(REMOVABLE + ("deleting",)), or_(Run.store.is_(None), Run.store == store.name))
            .order_by(Run.parent_id.is_(None), Run.created_at.desc())
        ]
        _end_read(db)
        for run_id in tree:
            _mark(db, run_id, "deleting", REMOVABLE)
        for run_id in tree:
            removed += bool(await finish(db, run_id))
    cache.drop_user(user_id)

    # Saved inputs lose their names, and go like every other input blob
    db.query(RunBlob).filter(RunBlob.user_id == user_id, RunBlob.name.isnot(None)).update(
        {"name": None, "kind": None, "meta": None, "named_at": None}, synchronize_session=False,
    )
    db.commit()
    await collect_blobs(db, user_id)
    pending = db.query(Run).filter(Run.user_id == user_id, Run.status == "pending").count()
    left = db.query(Run).filter(Run.user_id == user_id, Run.status != "pending").count()
    _end_read(db)
    if left:
        raise RuntimeError(f"{left} runs of user {user_id} couldn't be removed")
    objects = 0
    if not pending:
        # What no row names: parts of a run that was never registered, blobs whose row is gone
        keys = [blob.key for blob in await store.list(prefix)]
        if any(not key.startswith(prefix) for key in keys):
            raise RuntimeError(f"The store listed keys outside {prefix}")
        await store.delete(keys)
        objects = len(keys)
    return {"runs": removed, "objects": objects, "pending": pending, "elsewhere": elsewhere}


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
        .order_by(Run.parent_id.is_(None), Run.created_at.desc())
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


# Generations. A row comes first: before the GPU starts, a pending row is written under the ID
# the generation will be read by, with the up-front charge of a stream in the same transaction.
# While the process that asked for it lives, it pushes the row's expires_at forward. When the
# generation ends, one conditional update turns the row into a stored capture and settles the
# charge to the tokens used; a row whose time passed belongs to a dead process and is the
# sweeper's (services/maintenance.py), which does the same from what the worker recorded, or
# refunds. A text-only stream goes the same way: its row becomes a stored run of the view
# "text", whose result is one small document (its text, counts and settings).

# A pending row is the sweeper's once its expires_at passes; the stream pushes it forward while it lives
STREAM_HEARTBEAT_SECONDS = 20
STREAM_STALE_SECONDS = 120
# A capture's attention is kept at least this long, whatever its charge
ATTENTION_MIN_DAYS = 1


@dataclass
class StaleStream:
    id: str
    user_id: int
    hold_usd: Optional[float]  # None: a request that is charged when it succeeds (nothing to give back)
    model: Optional[str]
    capture: bool  # Its capture was to be stored, so its worker recorded an outcome
    since: datetime  # When its process last pushed its time forward
    text: bool = False  # A text-only generation that was to be stored: its worker recorded its text


def text_plan(model, body: Any) -> dict:
    """
    What a text-only generation's row holds from the start: its request (the prompt in the row
    when it fits; a longer one is read from its document, which always has it), the model with
    its version, and the start of the prompt for lists.
    """
    inputs = body.model_dump(mode="json", exclude={"generation_id"})
    if len(_dump(inputs)) > INPUTS_MAX_BYTES:
        inputs["prompt"] = {"$part": "result"}
    return {"inputs": inputs, "models": [kinds.model_entry("model", model)], "summary": kinds.generation_opening(body.prompt)}


def open_stream(
    db: Session, user_id: int, model: str, hold_usd: Optional[float], capture: Optional[dict] = None, text: Optional[dict] = None,
) -> str:
    """
    A pending row for a generation that is about to start. For a stream, hold_usd is what it
    was just charged up front. Not committed: the caller commits it with the charge, so neither
    exists without the other. Returns its ID.

    Args:
        capture: For a generation whose capture will be stored: what its row holds from the
            start, {"inputs", "models", "summary"} (services/runs/captures.py: plan)
        text: The same for a text-only generation (text_plan)
    """
    run_id = str(uuid.uuid4())
    now = datetime.utcnow()
    capture = capture or text or {}
    db.add(Run(
        id=run_id, user_id=user_id, public_id=run_id, kind="generation", status="pending", root_id=run_id, model=model,
        view=kinds.TEXT if text else None,
        title=kinds.generation_title(model) if capture else None,
        inputs=capture.get("inputs"), models=capture.get("models"), summary=capture.get("summary"),
        format=kinds.KINDS["generation"].format if capture and not text else 1,
        hold_usd=Decimal(str(round(float(hold_usd), 4))) if hold_usd is not None else None,
        created_at=now, expires_at=now + timedelta(seconds=STREAM_STALE_SECONDS),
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
    Remove a generation's pending row as it settles with nothing stored (a text-only stream,
    one that failed, or a capture that couldn't be kept). Not committed: the caller commits it
    with the settlement. False when the row is no longer pending: the sweeper took the stream
    for dead, so it must not be settled again.
    """
    return bool(db.query(Run).filter(Run.id == run_id, Run.status == "pending").delete(synchronize_session=False))


def stale_streams(db: Session, now: Optional[datetime] = None, batch: int = 100) -> list[StaleStream]:
    """Pending generations whose process stopped pushing their time forward."""
    now = now or datetime.utcnow()
    rows = (
        db.query(Run.id, Run.user_id, Run.hold_usd, Run.model, Run.format, Run.expires_at, Run.view)
        .filter(Run.kind == "generation", Run.status == "pending", Run.expires_at < now)
        .limit(batch)
        .all()
    )
    return [
        StaleStream(
            r.id, r.user_id, float(r.hold_usd) if r.hold_usd is not None else None, r.model,
            r.format == kinds.KINDS["generation"].format and r.view != kinds.TEXT, r.expires_at - timedelta(seconds=STREAM_STALE_SECONDS),
            text=r.view == kinds.TEXT,
        )
        for r in rows
    ]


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


def stream_status(db: Session, run_id: str) -> Optional[str]:
    """What became of a generation's row (None: it is gone)."""
    return db.query(Run.status).filter(Run.id == run_id).scalar()


def generation_parts(user_id: int, run_id: str, sizes: dict[str, int]) -> dict:
    """A capture's parts as its row keeps them, from each part's stored size."""
    prefix = run_prefix(user_id, run_id)
    return {
        name: {"key": prefix + codec.part_file(name), "bytes": int(size), "type": codec.part_type(name), "encoding": codec.ENCODING}
        for name, size in sizes.items()
    }


def attention_days(cost_usd: float, other_bytes: int, attention_bytes: int) -> Optional[float]:
    """
    How many days a capture's attention is kept, when that is fewer than RECENT_DAYS. A run's
    charge pays to keep RECENT_BYTES_PER_USD for RECENT_DAYS; a capture over that keeps
    everything else for all of them and its attention for the days that are left. None: the
    whole capture fits (or it has no attention), and goes together.
    """
    allowance = float(cost_usd) * RECENT_BYTES_PER_USD * RECENT_DAYS
    if attention_bytes <= 0 or (other_bytes + attention_bytes) * RECENT_DAYS <= allowance:
        return None
    return max(ATTENTION_MIN_DAYS, (allowance - other_bytes * RECENT_DAYS) / attention_bytes)


def _attention_until(row: Run, now: datetime) -> Optional[datetime]:
    """When a capture that is no longer saved loses its attention: by its own rule, and no sooner than the rest may go."""
    sizes = {name: int(part.get("bytes") or 0) for name, part in _part_entries(row.parts).items()}
    attention = sum(size for name, size in sizes.items() if codec.attention_layer(name) is not None)
    days = attention_days(float(row.cost_usd or 0), sum(sizes.values()) - attention, attention)
    if days is None:
        return None
    return max(row.created_at + timedelta(days=days), now + UNSAVE_GRACE)


def finalize_generation(
    db: Session,
    run_id: str,
    outcome: dict,
    *,
    charged_usd: Optional[float] = None,
    cost_usd: Optional[float] = None,
    description: Optional[str] = None,
    now: Optional[datetime] = None,
    stale: bool = False,
) -> Optional[dict]:
    """
    Turn a generation's pending row into its stored capture: one conditional update on
    status = 'pending' (a second caller matches nothing), with the charge settled to the
    tokens used and the bytes counted in the same transaction. Not committed: the caller
    commits. The capture's parts are already in the store (object before row).

    Args:
        outcome: {"prompt_tokens", "generated_tokens", "finish_reason", "sizes": {part: bytes}}
            (core.runs.capture.outcome)
        charged_usd: A stream's up-front charge, settled here to what its tokens cost
        cost_usd: What a request without an up-front charge was charged, by the caller, in this transaction
        description: The settlement's line in the ledger
        stale: Only take a row whose time has passed (the sweeper: a live stream is never taken)

    Returns:
        {"stored": what the response says of it, "refunded": USD given back, "cost": USD it
        cost in the end}, or None when the row was no longer pending
    """
    now = now or datetime.utcnow()
    row = db.query(Run).filter(Run.id == run_id).populate_existing().first()
    if row is None or row.status != "pending" or row.kind != "generation":
        return None
    user_id, model, opening = row.user_id, row.model, dict(row.summary or {})
    sizes = {name: int(size) for name, size in (outcome.get("sizes") or {}).items()}
    total = sum(sizes.values())
    prompt_tokens, generated_tokens = int(outcome.get("prompt_tokens") or 0), int(outcome.get("generated_tokens") or 0)
    expires_at = now + timedelta(days=RECENT_DAYS)

    conditions = [Run.id == run_id, Run.status == "pending"]
    if stale:
        conditions.append(Run.expires_at < now)
    taken = db.query(Run).filter(*conditions).update(
        {
            "status": "stored", "parts": generation_parts(user_id, run_id, sizes), "store": get_blobstore().name, "bytes": total,
            "summary": _fit_summary(kinds.generation_summary(opening, prompt_tokens, generated_tokens, outcome.get("finish_reason"))),
            "hold_usd": None, "finalized_at": now, "expires_at": expires_at,
        },
        synchronize_session=False,
    )
    if not taken:
        return None

    refunded = 0.0
    if charged_usd is not None:
        actual = calculate_inference_cost(prompt_tokens, generated_tokens, model_id=model)
        refunded = settle_inference_uncommitted(
            db, user_id, charged_usd, actual,
            description or f"Inference ({model}) settled: {prompt_tokens} input + {generated_tokens} output tokens",
        )
        cost = round(float(charged_usd) - refunded, 4)
    else:
        cost = round(float(cost_usd or 0), 4)

    attention = sum(size for name, size in sizes.items() if codec.attention_layer(name) is not None)
    days = attention_days(cost, total - attention, attention)
    attention_expires_at = now + timedelta(days=days) if days is not None else None
    db.query(Run).filter(Run.id == run_id).update(
        {"cost_usd": Decimal(str(round(cost, 4))), "attention_expires_at": attention_expires_at}, synchronize_session=False,
    )
    usage.add_recent(db, user_id, total)
    stored = {"kept": True, "run_id": run_id, "bytes": total, "expires_at": _iso(expires_at), "attention_expires_at": _iso(attention_expires_at)}
    return {"stored": stored, "refunded": refunded, "cost": cost}


# Text-only generations

# Positions of a monitoring probe's trace a text generation keeps
TEXT_TRACE_MAX = 4096


def text_document(inputs: Optional[dict], model: Optional[str], outcome: dict) -> dict:
    """
    A text-only generation's stored document: its text, the token counts it was charged by,
    why it ended, the settings it ran with, and a monitoring probe's trace when it had one.

    Args:
        inputs: Its request, as its row holds it
        outcome: {"text", "prompt", "prompt_tokens", "generated_tokens", "finish_reason", "probe"}:
            what the stream gave, or what its worker recorded
    """
    inputs = inputs if isinstance(inputs, dict) else {}
    prompt = outcome.get("prompt")
    if prompt is None and isinstance(inputs.get("prompt"), str):
        prompt = inputs["prompt"]
    prompt_tokens, generated_tokens = int(outcome.get("prompt_tokens") or 0), int(outcome.get("generated_tokens") or 0)
    doc = {
        "text": outcome.get("text") or "", "prompt": prompt or "", "model": model,
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens, "total_tokens": prompt_tokens + generated_tokens,
        "finish_reason": outcome.get("finish_reason"),
        **{key: inputs.get(key) for key in ("max_tokens", "temperature", "top_k", "top_p", "stop_at_eos", "probe_id")},
    }
    probe = outcome.get("probe")
    if isinstance(probe, dict) and probe.get("scores"):
        scores = [s if isinstance(s, (int, float)) and s == s and abs(s) != float("inf") else None for s in probe["scores"][:TEXT_TRACE_MAX]]
        doc["probe"] = {
            "layer": probe.get("layer"), "prompt_tokens": probe.get("prompt_tokens"),
            "tokens": list(probe.get("tokens") or [])[:TEXT_TRACE_MAX], "scores": scores,
        }
    return doc


@dataclass
class PackedText:
    doc: dict
    result: Optional[bytes]  # The gzipped document, when it is kept in its row
    parts: dict  # Else its object
    size: int
    raw_size: int


async def pack_text(user_id: int, run_id: str, doc: dict) -> PackedText:
    """
    A text generation's document ready for its row: gzipped, and written to the store first
    when it is too large for the row (object before row). Raises when that write fails.
    """
    raw = _dump(doc)
    gz = await asyncio.to_thread(gzip.compress, raw, GZIP_LEVEL)
    if len(gz) <= INLINE_MAX_BYTES:
        return PackedText(doc, gz, {}, len(gz), len(raw))
    key = _result_key(user_id, run_id)
    await get_blobstore().put(key, gz, "application/json", "gzip")
    return PackedText(doc, None, {"result": {"key": key, "bytes": len(gz), "type": "application/json", "encoding": "gzip"}}, len(gz), len(raw))


def finalize_text(
    db: Session,
    run_id: str,
    packed: PackedText,
    *,
    charged_usd: Optional[float] = None,
    description: Optional[str] = None,
    now: Optional[datetime] = None,
    stale: bool = False,
) -> Optional[dict]:
    """
    Turn a text-only generation's pending row into its stored run: one conditional update on
    status = 'pending' (a second caller matches nothing), with the up-front charge settled to
    the tokens used and the bytes counted in the same transaction. Not committed: the caller
    commits. A document too large for the row is already in the store (pack_text).

    Returns:
        {"stored": what the response says of it, "refunded": USD given back, "cost": USD it
        cost in the end, "info": the run as lists show it}, or None when the row was no longer pending
    """
    now = now or datetime.utcnow()
    row = db.query(Run).filter(Run.id == run_id).populate_existing().first()
    if row is None or row.status != "pending" or row.kind != "generation":
        return None
    user_id, model, opening, doc = row.user_id, row.model, dict(row.summary or {}), packed.doc
    expires_at = now + timedelta(days=RECENT_DAYS)
    summary = _fit_summary(kinds.generation_summary(opening, doc["prompt_tokens"], doc["generated_tokens"], doc.get("finish_reason")))
    conditions = [Run.id == run_id, Run.status == "pending"]
    if stale:
        conditions.append(Run.expires_at < now)
    taken = db.query(Run).filter(*conditions).update(
        {
            "status": "stored", "view": kinds.TEXT, "result": packed.result, "parts": packed.parts, "store": get_blobstore().name,
            "bytes": packed.size, "summary": summary, "title": row.title or kinds.generation_title(model), "format": kinds.format_of("generation", kinds.TEXT),
            "hold_usd": None, "finalized_at": now, "expires_at": expires_at,
        },
        synchronize_session=False,
    )
    if not taken:
        return None

    refunded = 0.0
    cost = 0.0
    if charged_usd is not None:
        actual = calculate_inference_cost(doc["prompt_tokens"], doc["generated_tokens"], model_id=model)
        refunded = settle_inference_uncommitted(
            db, user_id, charged_usd, actual,
            description or f"Inference ({model}) settled: {doc['prompt_tokens']} input + {doc['generated_tokens']} output tokens",
        )
        cost = round(float(charged_usd) - refunded, 4)
    db.query(Run).filter(Run.id == run_id).update({"cost_usd": Decimal(str(round(cost, 4)))}, synchronize_session=False)
    usage.add_recent(db, user_id, packed.size)
    stored = {"kept": True, "run_id": run_id, "bytes": packed.size, "expires_at": _iso(expires_at), "saved": False}
    return {"stored": stored, "refunded": refunded, "cost": cost}


def hold_text(user_id: int, run_id: str, model: Optional[str], plan: dict, doc: dict, cost: float) -> None:
    """Hold a text generation that couldn't be kept in this process's memory, as record() does. Never raises."""
    try:
        row_info = {
            "id": run_id, "kind": "generation", "view": kinds.TEXT, "page": kinds.KINDS["generation"].page, "label": kinds.label("generation", kinds.TEXT),
            "title": kinds.generation_title(model), "model": model, "models": plan.get("models") or [],
            "summary": kinds.generation_summary(plan.get("summary") or {}, doc["prompt_tokens"], doc["generated_tokens"], doc.get("finish_reason")),
            "status": "unkept", "saved": False, "bytes": 0, "cost": float(cost), "created_at": _iso(datetime.utcnow()), "expires_at": None,
            "parent": None,
        }
        cache.put(cache.Entry(user_id, run_id, "generation", kinds.TEXT, doc, plan.get("inputs") or {}, row_info, kept=False, size=len(_dump(doc))))
    except Exception:
        logger.exception("Couldn't hold text generation %s in memory", run_id)


async def delete_prefix(user_id: int, run_id: str) -> None:
    """Delete whatever a generation that failed or wasn't kept left in the store (a worker writes parts before its row is final). Never raises."""
    try:
        store = get_blobstore()
        await store.delete([b.key for b in await store.list(run_prefix(user_id, run_id))])
    except Exception:
        logger.exception("Couldn't delete what run %s left in the store (the audit will)", run_id)


async def expire_attention(db: Session, now: Optional[datetime] = None, batch: int = 200) -> int:
    """
    Drop the attention of captures whose attention's time has passed, leaving the rest of each
    for its RECENT_DAYS: mark (its parts say attention is "dropping" and its bytes stop being
    counted, in one transaction), delete the objects, then mark it "dropped". A drop cut short
    is found again by its time, which is only cleared at the end. Returns how many were dropped.
    """
    now = now or datetime.utcnow()
    due = [
        run_id
        for (run_id,) in db.query(Run.id)
        .filter(Run.kind == "generation", Run.status == "stored", Run.attention_expires_at < now)
        .order_by(Run.attention_expires_at)
        .limit(batch)
    ]
    _end_read(db)
    dropped = 0
    for run_id in due:
        try:
            row = db.query(Run).filter(Run.id == run_id).populate_existing().first()
            if row is None or row.status != "stored":
                db.rollback()
                continue
            user_id, public_id, store_name, size = row.user_id, row.public_id, row.store, int(row.bytes or 0)
            parts = dict(row.parts or {})
            names = [name for name in parts if codec.attention_layer(name) is not None]
            if names and row.pinned:
                # A saved capture keeps its attention: its time should have been cleared with the save
                db.query(Run).filter(Run.id == run_id, Run.pinned.is_(True)).update({"attention_expires_at": None}, synchronize_session=False)
                db.commit()
                continue
            if names:
                freed = sum(int(parts[name].get("bytes") or 0) for name in names)
                kept = {name: part for name, part in parts.items() if name not in names}
                marked = (
                    db.query(Run)
                    .filter(Run.id == run_id, Run.status == "stored", Run.pinned.is_(False), Run.attention_expires_at < now, Run.bytes == size)
                    .update({"parts": {**kept, "attention": "dropping"}, "bytes": max(0, size - freed)}, synchronize_session=False)
                )
                if not marked:
                    db.rollback()
                    continue
                usage.release_recent(db, user_id, freed)
                db.commit()
                cache.drop(user_id, public_id)
                parts = {**kept, "attention": "dropping"}
            else:
                db.rollback()

            store = _store_named(store_name)
            await store.delete([b.key for b in await store.list(run_prefix(user_id, run_id) + "attn/")])
            db.query(Run).filter(Run.id == run_id, Run.status == "stored").update(
                {"parts": {**parts, "attention": "dropped"}, "attention_expires_at": None}, synchronize_session=False,
            )
            db.commit()
            cache.drop(user_id, public_id)
            dropped += 1
        except Exception:
            logger.exception("Couldn't drop the attention of run %s; it will be tried again", run_id)
            db.rollback()
    return dropped
