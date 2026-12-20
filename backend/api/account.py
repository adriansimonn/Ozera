"""
Account API: deleting the account (services/account.py).
"""
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from db import get_db
from middleware.auth_middleware import get_current_user
from middleware.rate_limit import limiter
from models.database import User
from services import account

router = APIRouter(prefix="/account", tags=["account"])


class DeletionStatus(BaseModel):
    available: bool = Field(description="Whether this backend can delete an account")
    running: list[str] = Field(description="What of the user's is running; deletion is refused while any is")
    balance_usd: float = Field(description="The balance that deleting the account forfeits")


class DeleteAccountRequest(BaseModel):
    email: str = Field(max_length=320, description="The account's email, typed back to confirm")


@router.get("/deletion", response_model=DeletionStatus)
def deletion_status(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """What deleting the account would meet: whether it can be done here, what is running, and the balance that would be lost."""
    return account.status(db, current_user)


@router.delete("")
@limiter.limit("10/hour")
def delete_account(
    request: Request,
    body: DeleteAccountRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Delete the account, for good. The email must be typed back. From this answer on the account
    can't be signed in to; its login, stored runs, models, datasets, uploaded SAE, probes and
    chats are removed within minutes. The balance is forfeited; the record of payments and
    charges is kept.

    503 DELETION_UNAVAILABLE on a backend that can't (nothing changes), 400 EMAIL_MISMATCH,
    409 ACCOUNT_BUSY with `running` while a job, an assistant turn or a generation runs.
    """
    requested_at = account.request_deletion(db, current_user, body.email)
    return {"status": "deleted", "requested_at": requested_at.isoformat()}
