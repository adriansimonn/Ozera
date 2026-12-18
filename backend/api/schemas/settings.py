"""
Pydantic schemas for settings API.

The settings a user can save are a closed set: two sections, two keys each. A request with
any other key, or a value outside what a key takes, is refused whole (422) and saves nothing.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

# The pages a user can land on: the paths of APP_PAGES in frontend/src/lib/appPages.ts (a test compares the two)
LANDING_PAGES = ("/generate", "/attribution", "/circuits", "/sae", "/probes", "/geometry", "/diff", "/training")
MAX_LOW_BALANCE_ALERT = 1_000_000


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreditsSettingsUpdate(_Closed):
    """Each key is optional; one that is sent can't be null."""
    low_balance_alert: float = Field(None, ge=0, le=MAX_LOW_BALANCE_ALERT, allow_inf_nan=False)
    show_balance_in_navbar: StrictBool = None

    @field_validator("low_balance_alert", mode="before")
    @classmethod
    def _a_number(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("low_balance_alert is a number of dollars")
        return value


class UISettingsUpdate(_Closed):
    background: Literal["dark", "light", "system"] = None
    default_page: Literal[LANDING_PAGES] = None


class SettingsUpdate(_Closed):
    credits: CreditsSettingsUpdate = None
    ui: UISettingsUpdate = None


# Section → its keys, for reading what is stored (services/settings_service.py)
SECTIONS = {"credits": CreditsSettingsUpdate, "ui": UISettingsUpdate}


class SettingsResponse(BaseModel):
    """Full user settings merged with defaults."""
    credits: dict = Field(..., description="Credit-related settings")
    ui: dict = Field(..., description="UI preference settings")


class SettingsUpdateRequest(_Closed):
    """Partial settings update — only include keys to change."""
    settings: SettingsUpdate = Field(..., description="Nested settings to update")


class ProfileUpdateRequest(BaseModel):
    """Update user display name."""
    display_name: str = Field(..., min_length=1, max_length=255, description="New display name")
