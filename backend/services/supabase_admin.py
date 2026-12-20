"""
Supabase's admin API, for the one thing the backend asks of it: removing a login when its
account is deleted (services/account.py).

It needs the project's service-role key in SUPABASE_SERVICE_ROLE_KEY (Supabase dashboard →
Project Settings → API keys: the `service_role` key, or a secret key). The key can do anything
to the project's users, so it is read here only, sent only to SUPABASE_URL, and never logged. A
backend without it can't remove a login, and so deletes no account.

The client is one object, replaced in tests (set_admin): no test reaches Supabase.
"""

import logging
import os
import uuid
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

KEY_ENV = "SUPABASE_SERVICE_ROLE_KEY"
TIMEOUT_SECONDS = 15


class AdminError(Exception):
    """The admin API couldn't be reached, or refused."""


class SupabaseAdmin:
    def __init__(self, url: str, key: str, transport: Optional[httpx.AsyncBaseTransport] = None):
        self._url = url.rstrip("/")
        self._key = key
        self._transport = transport

    async def delete_user(self, supabase_user_id: str) -> bool:
        """
        Remove a login and its sessions. True when it was removed, False when there was none
        (removed before: safe to repeat).

        Raises:
            AdminError: the API couldn't be reached or refused (never with the key in its text)
        """
        try:
            user_id = str(uuid.UUID(str(supabase_user_id)))
        except ValueError:
            raise AdminError("Not a Supabase user ID") from None
        headers = {"apikey": self._key, "Authorization": f"Bearer {self._key}"}
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, transport=self._transport) as client:
                response = await client.delete(f"{self._url}/auth/v1/admin/users/{user_id}", headers=headers)
        except httpx.HTTPError as e:
            raise AdminError(f"Supabase couldn't be reached ({type(e).__name__})") from None
        if response.status_code == 404:
            return False
        if response.status_code >= 300:
            raise AdminError(f"Supabase answered {response.status_code} to removing a login")
        return True


_admin: Optional[SupabaseAdmin] = None
_replaced = False


def get_admin() -> Optional[SupabaseAdmin]:
    """The admin client, or None on a backend that has no key (or no SUPABASE_URL)."""
    global _admin
    if _replaced:
        return _admin
    if _admin is None:
        url, key = os.getenv("SUPABASE_URL", "").strip(), os.getenv(KEY_ENV, "").strip()
        if url and key:
            _admin = SupabaseAdmin(url, key)
    return _admin


def set_admin(admin: Optional[SupabaseAdmin], replaced: bool = True) -> None:
    """Use this client, or none at all (tests). With replaced False, read the configuration again."""
    global _admin, _replaced
    _admin, _replaced = admin, replaced


def configured() -> bool:
    return get_admin() is not None
