"""
User settings service with default merging.

Only the keys of the closed schema (api/schemas/settings.py) are read or kept: a row can still
hold others from when any dict was accepted, until migration 033 strips them.
"""
import copy

from pydantic import ValidationError
from sqlalchemy.orm import Session

from api.schemas.settings import SECTIONS
from models.database import User

DEFAULT_SETTINGS = {
    "credits": {
        "low_balance_alert": 5.00,
        "show_balance_in_navbar": True,
    },
    "ui": {
        "background": "system",
        "default_page": "/generate",
    },
}


def deep_merge(defaults: dict, overrides: dict) -> dict:
    """Deep-merge overrides on top of defaults. Returns a new dict."""
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def known(stored) -> dict:
    """What is stored, less every key the schema doesn't have and every value it wouldn't accept."""
    out: dict = {}
    if not isinstance(stored, dict):
        return out
    for section, model in SECTIONS.items():
        values = stored.get(section)
        if not isinstance(values, dict):
            continue
        kept = {}
        for key, value in values.items():
            if key not in model.model_fields:
                continue
            try:
                model.model_validate({key: value})
            except ValidationError:
                continue
            kept[key] = value
        if kept:
            out[section] = kept
    return out


def get_user_settings(db: Session, user_id: int) -> dict:
    """Get user settings merged with defaults."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return copy.deepcopy(DEFAULT_SETTINGS)
    return deep_merge(DEFAULT_SETTINGS, known(user.settings))


def update_user_settings(db: Session, user_id: int, updates: dict) -> dict:
    """Partially update user settings. Only stores overrides, not full defaults."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise ValueError("User not found")

    # `updates` has passed the schema (the route); what the row held outside it isn't written back
    user.settings = known(deep_merge(known(user.settings), updates))
    db.commit()
    db.refresh(user)
    return deep_merge(DEFAULT_SETTINGS, known(user.settings))


def reset_user_settings(db: Session, user_id: int) -> dict:
    """Reset user settings to defaults by clearing all overrides."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise ValueError("User not found")

    user.settings = {}
    db.commit()
    db.refresh(user)
    return copy.deepcopy(DEFAULT_SETTINGS)


def update_user_profile(db: Session, user_id: int, display_name: str) -> User:
    """Update user's display name in the local database."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise ValueError("User not found")

    user.full_name = display_name
    db.commit()
    db.refresh(user)
    return user
