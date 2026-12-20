"""
Saved inputs (STORAGE_PLAN.md, "named inputs"): an input of the user's own that a run used (a
labeled dataset, a set of prompt pairs, a set of texts, a concept) saved under a name, listed by
the picker of its kind, and run with again without being sent again.

A saved input is a row of run_blobs with a name: the same row, and the same object, that the
runs which used it refer to. So saving stores nothing twice, and a run that picks a saved input
is recorded exactly as one that uploaded it (its route puts the content back into the request
before anything else reads it).

The rules:
- It is saved from a run, never from a request's body: what a run used was written under that
  run's charge (or is small enough to have stayed in its row, and is written here, once).
- A name outlives the runs. Expiry and deletion collect only blobs with no name; the audit
  knows every row's object. Deleting a saved input takes its name away; the blob goes only when
  no run refers to it, so the runs that used it still open.
- It counts against the storage limit from the moment it is named, in the same transaction, and
  never expires. It is counted by itself (usage.input_counted): a saved run that used it counts
  it too, as two saved runs sharing an upload each do.
- One name per content: the same content saved again answers with the input it already is.
  A user's names are unique within a kind, whatever their case, and none is a built-in's ID,
  so a name picks one input.
- Every query filters by the user; another user's input is not found.
- No transaction is open across an await.
"""

import asyncio
import gzip
import hashlib
import json
import logging
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, bindparam, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.error_utils import CodedError
from models.database import RunBlob, RunInputRef
from services import blobstore
from services.blobstore import BlobNotFound, get_blobstore
from services.credit_service import MAX_SAVED_INPUTS
from services.runs import cache, kinds, store, usage
from services.runs.kinds import INPUT_KINDS, InputKind

logger = logging.getLogger(__name__)

NAME_MAX = 100


class InputNotFound(CodedError):
    """No such saved input of this user (or not of this kind)."""

    def __init__(self, kind: Optional[str] = None):
        noun = INPUT_KINDS[kind].noun if kind in INPUT_KINDS else "input"
        super().__init__(404, "INPUT_NOT_FOUND", f"Saved {noun} not found")


class NoInput(CodedError):
    def __init__(self):
        super().__init__(400, "NO_INPUT", "This run has no input of your own to save")


class NameTaken(CodedError):
    def __init__(self, kind: InputKind, name: str, builtin: bool = False):
        detail = f"“{name}” is a built-in {kind.noun}" if builtin else f"You already have a {kind.noun} named “{name}”"
        super().__init__(409, "NAME_TAKEN", detail)


class TooMany(CodedError):
    def __init__(self):
        super().__init__(409, "INPUT_LIMIT", f"You have {MAX_SAVED_INPUTS} saved inputs, the most there can be. Delete one to save another.")


class Unreadable(CodedError):
    """Its object isn't in this backend's store (a backend whose store isn't the database's own, or a lost object)."""

    def __init__(self, kind: Optional[str] = None):
        noun = INPUT_KINDS[kind].noun if kind in INPUT_KINDS else "input"
        super().__init__(503, "INPUT_UNREADABLE", f"This saved {noun} can't be read right now")


def clean_name(name: Any) -> str:
    return " ".join(str(name or "").split())[:NAME_MAX]


def _builtin_ids(kind: str) -> set[str]:
    """The IDs a picker's built-in ones go by, in lower case: a saved input can't take one."""
    if kind == "dataset":
        from core.probes.datasets import builtin_datasets

        return {str(i).lower() for i in builtin_datasets()}
    if kind == "pairs":
        from core.attribution.tasks import TASKS

        return {str(i).lower() for i in TASKS}
    if kind == "texts":
        from core.diff.texts import builtin_samples

        return {str(i).lower() for i in builtin_samples()}
    from core.geometry.concepts import builtin_concepts

    return {str(i).lower() for i in builtin_concepts()}


def describe(kind: str, value: Any, request: Any = None) -> dict:
    """What a list shows of an input without reading it: its counts, and for a dataset its label names."""
    if kind == "dataset":
        names = kinds.field(request, ("dataset", "label_names"))
        names = [str(n) for n in names][:2] if isinstance(names, list) and len(names) == 2 else ["0", "1"]
        return {
            "rows": len(value), "positive": sum(1 for row in value if row.get("label") == 1),
            "chars": sum(len(row.get("text") or "") for row in value), "label_names": names,
        }
    if kind == "pairs":
        return {
            "pairs": len(value), "answers": all(row.get("correct") is not None for row in value),
            "chars": sum(len(row.get("clean") or "") + len(row.get("corrupted") or "") for row in value),
        }
    if kind == "texts":
        return {"texts": len(value), "chars": sum(len(t) for t in value)}
    return {"values": len(value.get("values") or []), "templates": len(value.get("templates") or []), "structure": value.get("structure")}


def info(row: RunBlob) -> dict:
    """A saved input as lists show it."""
    return {
        "id": row.id, "kind": row.kind, "page": INPUT_KINDS[row.kind].page if row.kind in INPUT_KINDS else None, "name": row.name,
        "meta": row.meta or {}, "bytes": int(row.bytes or 0), "counted_bytes": usage.input_counted(row.bytes or 0),
        "created_at": row.named_at.isoformat(timespec="seconds") + "Z" if row.named_at is not None else None,
    }


def _named(db: Session, user_id: int, input_id: Any, kind: Optional[str] = None) -> RunBlob:
    """A user's saved input by its ID. Raises InputNotFound (also for another user's)."""
    try:
        input_id = int(input_id)
    except (TypeError, ValueError):
        raise InputNotFound(kind) from None
    query = db.query(RunBlob).filter(RunBlob.id == input_id, RunBlob.user_id == user_id, RunBlob.name.isnot(None))
    if kind is not None:
        query = query.filter(RunBlob.kind == kind)
    row = query.populate_existing().first()
    if row is None:
        raise InputNotFound(kind)
    return row


def list_inputs(db: Session, user_id: int, kind: Optional[str] = None) -> list[dict]:
    """The user's saved inputs, newest first; one kind's with `kind`."""
    query = db.query(RunBlob).filter(RunBlob.user_id == user_id, RunBlob.name.isnot(None))
    if kind:
        query = query.filter(RunBlob.kind == kind)
    return [info(row) for row in query.order_by(RunBlob.named_at.desc(), RunBlob.id.desc()).all()]


def find_by_name(db: Session, user_id: int, kind: str, name: Any) -> Optional[dict]:
    """A user's saved input of a kind by its name, whatever its case (the assistant names one this way)."""
    name = clean_name(name)
    if not name:
        return None
    row = (
        db.query(RunBlob)
        .filter(RunBlob.user_id == user_id, RunBlob.kind == kind, RunBlob.name.isnot(None), func.lower(RunBlob.name) == name.lower())
        .first()
    )
    return info(row) if row is not None else None


def names(db: Session, user_id: int, kind: str) -> list[str]:
    """The names of a user's saved inputs of a kind, newest first."""
    return [i["name"] for i in list_inputs(db, user_id, kind)]


def _check_name(db: Session, user_id: int, kind: InputKind, name: str, but: Optional[int] = None) -> None:
    if name.lower() in _builtin_ids(kind.id):
        raise NameTaken(kind, name, builtin=True)
    taken = db.query(RunBlob.id).filter(
        RunBlob.user_id == user_id, RunBlob.kind == kind.id, RunBlob.name.isnot(None), func.lower(RunBlob.name) == name.lower(),
    )
    if but is not None:
        taken = taken.filter(RunBlob.id != but)
    if taken.first() is not None:
        raise NameTaken(kind, name)


def _cache_key(sha256: str) -> str:
    return f"input:{sha256}"


async def _content(user_id: int, key: str, sha256: str, row_info: dict, kind: Optional[str]) -> Any:
    """An input blob's content, from memory when it was read lately (content never changes under a hash)."""
    held = cache.get(user_id, _cache_key(sha256))
    if held is not None:
        return held.doc
    try:
        data = await get_blobstore().get(key)
    except BlobNotFound:
        logger.error("Input %s of user %s has a row but no object in this backend's store", sha256[:12], user_id)
        raise Unreadable(kind) from None
    raw = await asyncio.to_thread(gzip.decompress, data)
    value = await asyncio.to_thread(json.loads, raw)
    cache.put(cache.Entry(user_id, _cache_key(sha256), "input", None, value, None, row_info, kept=True, size=len(raw)))
    return value


async def load(db: Session, user_id: int, kind: str, input_id: Any) -> tuple[dict, Any]:
    """
    A user's saved input of a kind and its content (rows, pairs, texts, or a concept), as the
    run that first used it sent it. The content is shared with the cache: don't change it.

    Raises:
        InputNotFound: no such saved input of this user and kind
        Unreadable: its object isn't in this backend's store
    """
    row = _named(db, user_id, input_id, kind)
    row_info, key, sha = info(row), row.key, row.sha256
    store._end_read(db)
    return row_info, await _content(user_id, key, sha, row_info, kind)


def _name_blob(db: Session, user_id: int, sha256: str, kind: InputKind, name: str, meta: dict, written: Optional[tuple[str, int]]) -> tuple[str, bool]:
    """
    One transaction: the blob's row (when this call wrote its object), the room it takes
    claimed against the limit, and its name. Returns (what happened, whether the object this
    call wrote turned out not to be needed): "named"; "exists" (it has a name already);
    "vanished" (its row went with the last run that used it, just now). No await inside.

    Raises:
        usage.StorageFull: it doesn't fit the limit; nothing changed
        IntegrityError: the name was taken by another request meanwhile
    """
    unused = False
    if written is not None:
        inserted = db.execute(
            text(
                "INSERT INTO run_blobs (user_id, sha256, bytes, key, created_at) VALUES (:user_id, :sha, :bytes, :key, :now) "
                "ON CONFLICT (user_id, sha256) DO NOTHING"
            ).bindparams(bindparam("now", type_=DateTime)),
            {"user_id": user_id, "sha": sha256, "bytes": written[1], "key": written[0], "now": datetime.utcnow()},
        ).rowcount
        unused = not inserted
    blob = db.query(RunBlob.id, RunBlob.bytes, RunBlob.name).filter(RunBlob.user_id == user_id, RunBlob.sha256 == sha256).with_for_update().first()
    if blob is None or blob.name is not None:
        db.rollback()
        return ("vanished" if blob is None else "exists"), written is not None
    if not usage.claim_input(db, user_id, usage.input_counted(blob.bytes)):
        refusal = usage.full(db, user_id, f"This {kind.noun}")
        db.rollback()
        raise refusal
    named = (
        db.query(RunBlob)
        .filter(RunBlob.id == blob.id, RunBlob.name.is_(None))
        .update({"name": name, "kind": kind.id, "meta": meta, "named_at": datetime.utcnow()}, synchronize_session=False)
    )
    if not named:
        db.rollback()
        return "vanished", written is not None
    db.commit()
    return "named", unused


async def save_from_run(db: Session, user_id: int, run_id: str, name: Any = None) -> dict:
    """
    Save the input a stored run used under a name: {"input": it, "existing": whether this
    content already had a name (it keeps the one it has)}. With no name, the one its request
    gave it. An input its run kept as a blob is named where it is; one small enough to have
    stayed in the run's row is written to the store here, object first.

    Raises:
        store.RunNotFound, store.RunGone: no such stored run of this user
        NoInput: the run used a built-in one, or is of a kind that has none
        NameTaken, TooMany: the name is another saved input's of this kind (or a built-in's); the user has the most there can be
        usage.StorageFull: it doesn't fit the storage limit; nothing is saved
        Unreadable: the input's object isn't in this backend's store
    """
    run = store._check_readable(store._row(db, user_id, run_id), None)
    kind = INPUT_KINDS.get(kinds.own_input(run.kind, run.inputs) or "")
    if kind is None:
        raise NoInput()
    marker, request = kinds.field(run.inputs, kind.path), run.inputs
    name = clean_name(name) or clean_name(kinds.field(request, kind.name_path)) or kind.noun.capitalize()
    gz: Optional[bytes] = None
    if isinstance(marker, dict) and set(marker) == {"$blob"}:
        sha = str(marker["$blob"])
        blob = (
            db.query(RunBlob).join(RunInputRef, RunInputRef.blob_id == RunBlob.id)
            .filter(RunInputRef.run_id == run.id, RunBlob.user_id == user_id, RunBlob.sha256 == sha).first()
        )
        if blob is None:
            raise Unreadable(kind.id)
        if blob.name is not None:
            return {"input": info(blob), "existing": True}
        key, size = blob.key, int(blob.bytes)
        store._end_read(db)
        value = await _content(user_id, key, sha, {}, kind.id)
    else:
        store._end_read(db)
        value = marker
        raw = store._canonical(value)
        sha = hashlib.sha256(raw).hexdigest()
        gz = await asyncio.to_thread(gzip.compress, raw, store.GZIP_LEVEL)
        size = len(gz)
    meta = describe(kind.id, value, request)

    blobs = get_blobstore()
    for _ in range(2):
        have = db.query(RunBlob).filter(RunBlob.user_id == user_id, RunBlob.sha256 == sha).first()
        if have is not None and have.name is not None:
            return {"input": info(have), "existing": True}
        _check_name(db, user_id, kind, name)
        if usage.inputs_held(db, user_id)[0] >= MAX_SAVED_INPUTS:
            store._end_read(db)
            raise TooMany()
        used, limit = usage.used_and_limit(db, user_id)
        if used + usage.input_counted(have.bytes if have is not None else size) > limit:
            # Before anything is written: the claim below would refuse it
            refusal = usage.StorageFull(used, limit, f"This {kind.noun}")
            store._end_read(db)
            raise refusal
        store._end_read(db)

        written: Optional[tuple[str, int]] = None
        if have is None:
            if gz is None:
                # The blob its run pointed to went with that run, just now
                raise store.RunNotFound()
            written = (store._input_key(user_id, sha), len(gz))
            await blobs.put(written[0], gz, "application/json", "gzip")
        try:
            outcome, unused = _name_blob(db, user_id, sha, kind, name, meta, written)
        except IntegrityError:
            db.rollback()
            await store._delete_quietly(blobs, [written[0]] if written else [])
            raise NameTaken(kind, name) from None
        except Exception:
            await store._delete_quietly(blobs, [written[0]] if written else [])
            raise
        if unused and written is not None:
            await store._delete_quietly(blobs, [written[0]])
        if outcome == "named":
            saved = db.query(RunBlob).filter(RunBlob.user_id == user_id, RunBlob.sha256 == sha).populate_existing().first()
            return {"input": info(saved), "existing": False}
    raise RuntimeError(f"Couldn't save input {sha[:12]} of user {user_id}: its row kept changing")


def rename(db: Session, user_id: int, input_id: Any, name: Any) -> dict:
    """Rename a saved input. Raises InputNotFound, NameTaken."""
    row = _named(db, user_id, input_id)
    kind = INPUT_KINDS[row.kind]
    name = clean_name(name)
    if not name or name == row.name:
        return info(row)
    _check_name(db, user_id, kind, name, but=row.id)
    try:
        renamed = (
            db.query(RunBlob).filter(RunBlob.id == row.id, RunBlob.user_id == user_id, RunBlob.name.isnot(None))
            .update({"name": name}, synchronize_session=False)
        )
        db.commit()
    except IntegrityError:
        db.rollback()
        raise NameTaken(kind, name) from None
    if not renamed:
        raise InputNotFound(kind.id)
    return info(_named(db, user_id, input_id))


async def delete(db: Session, user_id: int, input_id: Any) -> None:
    """
    Delete a saved input: its name goes and its bytes stop counting, in one transaction. The
    blob itself goes only if no run refers to it (the runs that used it still open), and only
    where this backend's store is the database's own: elsewhere it is left for the backend
    whose store it is, which collects it with that user's next expired or deleted run.

    Raises:
        InputNotFound: no such saved input of this user
    """
    row = _named(db, user_id, input_id)
    size, sha, kind = int(row.bytes or 0), row.sha256, row.kind
    cleared = (
        db.query(RunBlob).filter(RunBlob.id == row.id, RunBlob.user_id == user_id, RunBlob.name.isnot(None))
        .update({"name": None, "kind": None, "meta": None, "named_at": None}, synchronize_session=False)
    )
    if not cleared:
        db.rollback()
        raise InputNotFound(kind)
    usage.release_input(db, user_id, usage.input_counted(size))
    db.commit()
    cache.drop(user_id, _cache_key(sha))
    if not blobstore.authoritative():
        return
    try:
        await store.collect_blobs(db, user_id)
    except Exception:
        # The name is gone and nothing counts; the object goes with the user's next expired or deleted run
        logger.exception("Couldn't remove what deleting saved input %s of user %s left", input_id, user_id)
        db.rollback()

