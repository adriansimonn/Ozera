"""
API endpoints for stored runs (services/runs/, STORAGE_PLAN.md): a user's runs listed, read,
renamed and deleted. Every charged lab run is kept when it finishes; nothing here starts a GPU
or charges.

A run that is missing or someone else's answers 404. One that expired answers 410 with its
record: {"detail": "Expired 12 Nov", "code": "expired", "run": {...}}; `detail` stays a
string, as everywhere, and `code` says which case it is.

A run's result is read part by part: GET /runs/{id} lists its parts, each with a `url` when the
store can sign one (the browser then reads the object directly, with a bare fetch) and otherwise
through GET /runs/{id}/parts/{name}, which is metered per account and day.
"""

import logging
from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from core.runs import codec
from db import get_db
from middleware.auth_middleware import get_current_user
from middleware.rate_limit import limiter
from models.database import User
from services.blobstore import CACHE_CONTROL, BlobNotFound, get_blobstore
from services.custom_models import custom_model_versions
from services.runs import kinds, store, usage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["Runs"])

PAGES = sorted({kind.page for kind in kinds.KINDS.values()})


class UpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    saved: Optional[bool] = Field(default=None, description="Save the run (it then counts against the storage limit and never expires), or stop saving it")


class DeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: Optional[list[str]] = Field(default=None, max_length=500, description="Runs to delete, by ID")
    unsaved: bool = Field(default=False, description="Delete every run that isn't saved")


class ModelChanged(HTTPException):
    """
    A follow-up of a run whose custom model has since been retrained, replaced or deleted: 409
    with code MODEL_CHANGED (api/main.py renders `code` beside `detail`). The run still opens;
    nothing more is run from it, since it would run on other weights than the run's.
    """

    def __init__(self):
        super().__init__(
            status_code=409,
            detail="This run was made on a custom model that has since been retrained, replaced or deleted, "
                   "so nothing more can be run from it. Run it again on the model as it is now.",
        )


def parent_of(db: Session, user_id: int, parent_run_id: Optional[str], kind: str, model: Optional[str] = None) -> Optional[store.Parent]:
    """
    The run a follow-up of this kind says it follows (its request's parent_run_id), to keep it
    with: one of the user's own runs of a kind this one can follow, made on the model the
    follow-up runs on. Anything else is ignored (None), and the follow-up is kept on its own.

    Raises:
        ModelChanged: a custom model the run was made on has changed since
    """
    parent = store.find_parent(db, user_id, parent_run_id, kinds.KINDS[kind].follows)
    if parent is None:
        return None
    if model is not None and parent.models and all(m.get("id") != model for m in parent.models):
        return None
    if store.model_changed(parent.models, custom_model_versions(db, user_id)):
        raise ModelChanged()
    return parent


def gone(e: store.RunGone) -> JSONResponse:
    """410 for a run whose result (or one part of it) is gone, with its record: `detail` a string, `code` which case."""
    if e.code == "expired":
        at = e.info.get("expires_at")
        try:
            when = datetime.fromisoformat(at.rstrip("Z"))
            detail = f"Expired {when.day} {when:%b}"
        except (AttributeError, ValueError):
            detail = "Expired"
    elif e.code == "part_dropped":
        detail = "Attention not kept"
    else:
        detail = "This run's result is missing"
    return JSONResponse(status_code=410, content={"detail": detail, "code": e.code, "run": e.info})


_gone = gone


@router.get("")
async def list_runs(
    page: Optional[str] = Query(default=None, description=f"Only one page's runs: {', '.join(PAGES)}"),
    kind: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None, max_length=100, description="Runs whose name or model contains this"),
    saved: Optional[bool] = Query(default=None, description="Only saved runs, or only unsaved ones"),
    parent: Optional[str] = Query(default=None, max_length=64, description="A run's follow-ups, by its ID, instead of the runs nothing precedes"),
    sort: Literal["newest", "largest"] = "newest",
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    The user's runs, newest (or largest) first, a page at a time: {runs, total, usage}. Expired
    runs are listed as records. A run's follow-ups (a verify of a sweep) are listed with `parent`.
    """
    runs, total = store.list_runs(
        db, current_user.id, page=page, kind=kind, q=q, sort=sort, limit=limit, offset=offset, saved=saved, parent=parent,
    )
    return {"runs": runs, "total": total, "usage": usage.summary(db, current_user.id)}


@router.get("/usage")
async def get_usage(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """What the user stores: used of the limit, the runs, and the lines for chats, saved probes, the custom model, dataset and uploaded SAE."""
    return usage.summary(db, current_user.id)


@router.get("/{run_id}")
async def get_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    A run: what lists show of it, its request (large uploaded fields as {"$blob": sha256},
    readable as the part in-<sha256>), its parts with their sizes and, when the store signs
    them, URLs, and its follow-ups, newest first (a follow-up names the run it follows as
    `parent`). 410 with its record once it has expired.
    """
    try:
        run = store.get_info(db, current_user.id, run_id)
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail="Run not found")
    if run["status"] == "expired":
        return _gone(store.RunGone("expired", {k: v for k, v in run.items() if k != "parts"}))
    if run["status"] == "lost":
        return _gone(store.RunGone("lost", {k: v for k, v in run.items() if k != "parts"}))
    blobstore = get_blobstore()
    for part in run["parts"]:
        url = None
        try:
            # A result kept in its row has no object: it is read through the parts route
            _, key, _, held_in = store.part_location(db, current_user.id, run_id, part["name"])
            url = blobstore.presign_get(key) if key and held_in == blobstore.name else None
        except Exception:
            logger.exception("Couldn't sign a URL for run %s's part %s", run_id, part["name"])
        part["url"] = url
    store.touch_opened(db, current_user.id, run_id)
    return run


@router.get("/{run_id}/parts/{name}")
async def get_part(
    run_id: str,
    name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    A part's stored bytes (gzipped, sent as such): `result`, an input blob `in-<sha256>`, or a
    stored generation's `core` and `attn-NNN` (a layer's attention, binary: core/runs/codec.py).
    Counted against the account's daily allowance of reads through the backend (429 with code
    read_limit once it is used up).
    """
    try:
        data, key, size, held_in = store.part_location(db, current_user.id, run_id, name)
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail="Run not found")
    except store.RunGone as e:
        return _gone(e)
    if not usage.charge_read(db, current_user.id, size):
        return JSONResponse(status_code=429, content={"detail": "Daily download limit reached. Try again tomorrow.", "code": "read_limit"})
    if data is None:
        blobstore = get_blobstore()
        if held_in and held_in != blobstore.name:
            # Its parts were written to another store than this backend reads
            logger.error("Run %s is in the %s store; this backend reads the %s store", run_id, held_in, blobstore.name)
            return JSONResponse(status_code=503, content={"detail": "This run can't be read right now", "code": "unavailable"})
        try:
            data = await blobstore.get(key)
        except BlobNotFound:
            logger.error("Run %s of user %s is stored but its part %s is missing", run_id, current_user.id, name)
            return JSONResponse(status_code=410, content={"detail": "This run's result is missing", "code": "lost"})
    return Response(
        content=data,
        # A capture's attention parts are binary (core/runs/codec.py); every other part is JSON
        media_type=codec.ATTENTION_TYPE if codec.attention_layer(name) is not None else "application/json",
        headers={"Content-Encoding": "gzip", "Cache-Control": CACHE_CONTROL, "Vary": "Accept-Encoding"},
    )


@router.patch("/{run_id}")
async def update_run(
    run_id: str,
    body: UpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Rename a run, save it, or stop saving it. A saved run is kept until deleted and counts
    against the storage limit: 409 with code STORAGE_FULL, used_bytes and limit_bytes when it
    doesn't fit (nothing is ever deleted to make room). Only a run nothing precedes is saved;
    its follow-ups go with it (404 for a follow-up's own ID). A run that is no longer saved is kept for the rest of its 30 days,
    and at least a day.
    """
    try:
        run = None
        if body.title is not None:
            run = store.rename(db, current_user.id, run_id, body.title)
        if body.saved is not None:
            run = (store.save if body.saved else store.unsave)(db, current_user.id, run_id)
        if run is None:
            raise HTTPException(status_code=400, detail="Give a title, or saved")
        return run
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail="Run not found")
    except store.RunGone as e:
        return _gone(e)


@router.delete("/{run_id}")
@limiter.limit("120/minute")
async def delete_run(
    request: Request,
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Delete a run: its result, its inputs that no other run uses, and its row, with its
    follow-ups (a follow-up's own ID deletes it alone). Nothing of it is left.
    """
    deleted = await store.delete(db, current_user.id, [run_id])
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"status": "deleted", "id": run_id}


@router.post("/delete")
@limiter.limit("20/minute")
async def delete_runs(
    request: Request,
    body: DeleteRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete runs by ID, or with `unsaved` every run that isn't saved. IDs that aren't the user's are skipped."""
    if not body.unsaved and not body.ids:
        raise HTTPException(status_code=400, detail="Give the runs to delete")
    deleted = await store.delete(db, current_user.id, body.ids, unsaved=body.unsaved)
    return {"status": "deleted", "deleted": deleted}
