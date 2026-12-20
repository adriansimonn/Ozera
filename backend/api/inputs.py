"""
API endpoints for saved inputs (services/runs/inputs.py, STORAGE_PLAN.md): the datasets, pair
sets, text sets and concepts a user saved under a name from the runs that used them. Each
page's picker lists its kind and a run names one by its ID (`saved` in the run's dataset, pairs,
texts or concept), so nothing is uploaded again. Nothing here starts a GPU or charges.

A saved input counts against the storage limit and never expires: 409 with code STORAGE_FULL,
used_bytes and limit_bytes when it doesn't fit (nothing is saved). An input that is missing or
someone else's answers 404.
"""

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from api.runs import gone
from db import get_db
from middleware.auth_middleware import get_current_user
from middleware.rate_limit import limiter
from models.database import User
from services.runs import inputs, store, usage

router = APIRouter(prefix="/inputs", tags=["Inputs"])

Kind = Literal["dataset", "pairs", "texts", "concept"]


class SaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=64, description="The stored run whose input to save")
    name: Optional[str] = Field(default=None, max_length=inputs.NAME_MAX, description="Its name; the one the run gave it when left out")


class RenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=inputs.NAME_MAX)


@router.get("")
async def list_inputs(
    kind: Optional[Kind] = Query(default=None, description="Only one kind's"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The user's saved inputs, newest first: {inputs: [{id, kind, page, name, meta, bytes, counted_bytes, created_at}]}."""
    return {"inputs": inputs.list_inputs(db, current_user.id, kind)}


@router.post("")
@limiter.limit("30/minute")
async def save_input(
    request: Request,
    body: SaveRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Save the input a stored run used (its uploaded rows, pairs, texts or its own concept) under
    a name. Content that is already saved keeps the name it has: `existing` says so. 400
    NO_INPUT for a run on a built-in one, 409 NAME_TAKEN, INPUT_LIMIT or STORAGE_FULL.
    """
    try:
        saved = await inputs.save_from_run(db, current_user.id, body.run_id, body.name)
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail="Run not found")
    except store.RunGone as e:
        return gone(e)
    return {**saved["input"], "existing": saved["existing"]}


@router.get("/{input_id}")
async def get_input(
    input_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    A saved input with its `content` (rows, pairs, texts, or a concept), to copy into a form.
    Counted against the account's daily allowance of reads through the backend (429 with code
    read_limit once it is used up).
    """
    row = inputs._named(db, current_user.id, input_id)
    kind, size = row.kind, int(row.bytes or 0)
    if not usage.charge_read(db, current_user.id, size):
        return JSONResponse(status_code=429, content={"detail": "Daily download limit reached. Try again tomorrow.", "code": "read_limit"})
    saved, content = await inputs.load(db, current_user.id, kind, input_id)
    return {**saved, "content": content}


@router.patch("/{input_id}")
@limiter.limit("60/minute")
async def rename_input(
    request: Request,
    input_id: int,
    body: RenameRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Rename a saved input. 409 NAME_TAKEN when another of its kind has the name."""
    return inputs.rename(db, current_user.id, input_id, body.name)


@router.delete("/{input_id}")
@limiter.limit("60/minute")
async def delete_input(
    request: Request,
    input_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a saved input. The runs that used it keep their copy and still open."""
    await inputs.delete(db, current_user.id, input_id)
    return {"status": "deleted", "id": input_id}
