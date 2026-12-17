"""
Where stored runs' payloads live (STORAGE_PLAN.md): one interface over an S3-compatible bucket
(Cloudflare R2 in production), a local directory (development) and process memory (tests).

BLOB_STORE picks one: "s3", "local" or "memory". Unset, it is "s3" in production, where the
BLOB_S3_* settings must then be there (a backend that silently wrote runs to its container's
disk would lose them at the next deploy), and "local" otherwise, so a development backend never
writes to the production bucket just because its credentials are in .env.

Objects are immutable: a key is written once and never changed. Calls are async and never block
the event loop (the S3 client runs in threads).

A database's runs are in one store. A backend connected to that database with another store (a
development backend whose .env names the production database: a local folder, or a test prefix
of the bucket) can keep and read runs of its own, but must not do the work that removes,
settles or moves what the database's own store holds: see authoritative().
"""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Protocol

# What every stored object is served with: a key's bytes never change
CACHE_CONTROL = "private, max-age=31536000, immutable"


class BlobNotFound(Exception):
    """No object under that key."""


@dataclass(frozen=True)
class BlobInfo:
    key: str
    bytes: int
    modified: datetime  # UTC, naive


class BlobStore(Protocol):
    # Recorded on each run (runs.store), so its parts can be found after the store changes
    name: str

    async def put(self, key: str, data: bytes, content_type: str, content_encoding: Optional[str] = None) -> None:
        """Write an object."""

    async def get(self, key: str) -> bytes:
        """An object's stored bytes. Raises BlobNotFound."""

    async def delete(self, keys: list[str]) -> None:
        """Delete objects; a key that isn't there is not an error."""

    async def list(self, prefix: str) -> list[BlobInfo]:
        """Every object whose key starts with prefix."""

    def presign_get(self, key: str) -> Optional[str]:
        """A URL the browser can read the object from directly, or None when reads go through the backend."""


_store: Optional[BlobStore] = None


def _configured() -> str:
    name = os.getenv("BLOB_STORE", "").strip().lower()
    if name:
        return name
    return "s3" if os.getenv("APP_ENV", "development") == "production" else "local"


def get_blobstore() -> BlobStore:
    """The configured store (one per process). Raises RuntimeError when it is misconfigured."""
    global _store
    if _store is None:
        name = _configured()
        if name == "s3":
            from services.blobstore.s3 import S3BlobStore

            _store = S3BlobStore.from_env()
        elif name == "local":
            from services.blobstore.local import LocalBlobStore

            _store = LocalBlobStore.from_env()
        elif name == "memory":
            from services.blobstore.memory import MemoryBlobStore

            _store = MemoryBlobStore()
        else:
            raise RuntimeError(f"Unknown BLOB_STORE {name!r}: it is s3, local or memory")
    return _store


def authoritative() -> bool:
    """
    Whether this backend's store is the one its database's runs are kept in, so that it may do
    the work that removes, settles or moves stored things: the periodic storage tasks
    (services/maintenance.py) and moving circuit graphs off the SAE volume
    (services/circuit_graphs.py).

    True in production (APP_ENV=production, where the bucket must be configured), and where it
    is said outright with RUNS_MAINTENANCE=on: a stack whose database, store and SAE volume are
    all its own (the tests, a local check). RUNS_MAINTENANCE=off turns it off anywhere.

    False otherwise, whatever BLOB_STORE says. A development backend can be pointed at the
    production database and the real volumes while its store is a local folder or a test prefix:
    it would move production's graphs into a store production can't read and remove them from
    the volume, refund streams production would have settled (it doesn't find their parts),
    finish expiries without deleting the real objects, and mark runs lost in an audit.
    """
    switch = os.getenv("RUNS_MAINTENANCE", "").strip().lower()
    if switch in ("on", "1", "true", "yes"):
        return True
    if switch in ("off", "0", "false", "no"):
        return False
    return os.getenv("APP_ENV", "development") == "production"


def set_blobstore(store: Optional[BlobStore]) -> None:
    """Use this store (tests), or with None read the configuration again."""
    global _store
    _store = store


def check_configured() -> None:
    """Fail now, at startup, rather than on the first run that should have been kept."""
    get_blobstore()
