"""
Authentication middleware for FastAPI dependency injection.

Verifies Supabase JWTs and resolves to local User records via the
supabase_user_id bridge column.
"""
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from api.error_utils import CodedError
from db import get_db
from models.database import CreditBalance, User
from services.supabase_auth import verify_supabase_token

logger = logging.getLogger(__name__)

security = HTTPBearer()

# A signed-in user's last_seen_at is written at most this often
SEEN_EVERY = timedelta(days=1)


def admin_user_ids() -> set[int]:
    """The users ADMIN_USER_IDS names (comma-separated user IDs; unset: nobody)."""
    return {int(part) for part in os.getenv("ADMIN_USER_IDS", "").replace(" ", "").split(",") if part.isdigit()}


def require_admin(user: User) -> None:
    """403 unless the user is an administrator (ADMIN_USER_IDS): for actions on what every user shares."""
    if user.id not in admin_user_ids():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not allowed")


def _seen(db: Session, user: User) -> None:
    """Note that the user was here, to the day (never fails the request)."""
    now = datetime.utcnow()
    if user.last_seen_at is not None and now - user.last_seen_at < SEEN_EVERY:
        return
    try:
        db.query(User).filter(User.id == user.id).update({"last_seen_at": now}, synchronize_session=False)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Couldn't note when user %s was last seen", user.id)


class AccountDeleted(CodedError):
    """The token is a deleted account's: the frontend signs out on its code."""

    def __init__(self):
        super().__init__(status.HTTP_403_FORBIDDEN, "ACCOUNT_DELETED", "This account was deleted")


def _get_or_create_user(db: Session, supabase_user_id: str, email: str, full_name: Optional[str] = None) -> User:
    """
    Look up or create a local User for the given Supabase identity.

    Resolution order:
      1. Match by supabase_user_id (returning user)
      2. Match by email (pre-migration user) → link supabase_user_id
      3. Create new user + CreditBalance

    A deleted account (services/account.py) keeps its Supabase ID on its tombstone, so a token
    of its login always stops at step 1 and is refused by the caller: it never reaches step 3
    and makes a new account. Step 2 never relinks a tombstone (its email is replaced by one no
    login has, and the query leaves deleted accounts out), so a new login with the same email
    falls through to step 3 and gets a new, empty account.
    """
    # 1. Existing linked user
    user = db.query(User).filter(User.supabase_user_id == supabase_user_id).first()
    if user is not None:
        return user

    # 2. Pre-migration user matched by email — link their account
    user = db.query(User).filter(User.email == email, User.deletion_requested_at.is_(None)).first()
    if user is not None:
        user.supabase_user_id = supabase_user_id
        db.commit()
        db.refresh(user)
        logger.info(f"Linked pre-migration user {user.id} to Supabase ID {supabase_user_id}")
        return user

    # 3. Brand-new user
    user = User(
        email=email,
        full_name=full_name,
        supabase_user_id=supabase_user_id,
        is_active=True,
        is_verified=True,
    )
    db.add(user)
    db.flush()  # get user.id before creating CreditBalance

    credit_balance = CreditBalance(user_id=user.id, balance_usd=0.0, reserved_usd=0.0)
    db.add(credit_balance)
    db.commit()
    db.refresh(user)
    logger.info(f"Created new user {user.id} for Supabase ID {supabase_user_id}")
    return user


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    """
    Dependency: verify Supabase token → resolve to local User.

    Records the user on request.state, where the rate limiter reads it (see
    middleware.rate_limit).

    Raises 401 if token is invalid, 403 if user is inactive (with the code ACCOUNT_DELETED
    when the account was deleted).
    """
    payload = verify_supabase_token(credentials.credentials)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    supabase_user_id = payload.get("sub")
    email = payload.get("email")

    if not supabase_user_id or not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token claims",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = _get_or_create_user(
        db,
        supabase_user_id=supabase_user_id,
        email=email,
        full_name=payload.get("user_metadata", {}).get("full_name"),
    )

    if user.deletion_requested_at is not None:
        raise AccountDeleted()
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    request.state.user_id = user.id
    _seen(db, user)
    return user


def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Alias for get_current_user (is_active already checked)."""
    return current_user


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(
        HTTPBearer(auto_error=False)
    ),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """
    Dependency: returns the current User if authenticated, None otherwise.
    """
    if credentials is None:
        return None

    payload = verify_supabase_token(credentials.credentials)
    if payload is None:
        return None

    supabase_user_id = payload.get("sub")
    email = payload.get("email")
    if not supabase_user_id or not email:
        return None

    user = _get_or_create_user(
        db,
        supabase_user_id=supabase_user_id,
        email=email,
        full_name=payload.get("user_metadata", {}).get("full_name"),
    )

    if not user.is_active:
        return None

    return user
