"""
Runs in this process's memory, so a run that was just made or just read isn't fetched again:
a byte-capped, least-recently-used cache (RUN_CACHE_MB, 256 by default) with a lock.

Two kinds of entry. A stored run is a copy of what the store holds, kept 10 minutes; it can
always be read again, so it is the first to go when room is needed. A run that wasn't kept
(the store failed, or it was too large) lives only here, for 3 hours, so that the tools that
take its run_id still resolve; it is never dropped to make room for a stored copy. One user's
stored copies hold at most a quarter of the cache, and so do one user's unkept runs. A second
replica has a cache of its own.
"""

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

STORED_SECONDS = 600
UNKEPT_SECONDS = 3 * 3600
USER_SHARE = 0.25


def _capacity() -> int:
    try:
        return max(1, int(os.getenv("RUN_CACHE_MB", "256"))) * (1 << 20)
    except ValueError:
        return 256 << 20


@dataclass
class Entry:
    user_id: int
    public_id: str
    kind: str
    view: Optional[str]
    doc: dict  # The run's result, as its route returned it
    inputs: Optional[dict]  # Its request, input blobs resolved
    info: dict  # What lists show of it
    kept: bool  # False: it is in no store, only here
    size: int
    until: float = 0.0


_lock = threading.Lock()
_entries: "OrderedDict[tuple[int, str], Entry]" = OrderedDict()
_bytes = 0


def _drop(key: tuple[int, str]) -> None:
    global _bytes
    entry = _entries.pop(key, None)
    if entry is not None:
        _bytes -= entry.size


def _expire(now: float) -> None:
    for key in [k for k, e in _entries.items() if e.until <= now]:
        _drop(key)


def _make_room(entry: Entry, capacity: int) -> bool:
    """
    Drop the oldest entries until the new one fits; False when it can't without dropping a run
    that is nowhere else. A user's stored copies together stay within a share of the cache, and
    so do their unkept runs: their own oldest of that kind go first. Then the whole cache:
    stored copies go before unkept runs, and unkept runs go only for another unkept run.
    """
    share = capacity * USER_SHARE
    mine = [k for k, e in _entries.items() if e.user_id == entry.user_id and e.kept is entry.kept]
    used = sum(_entries[k].size for k in mine)
    for key in mine:
        if used + entry.size <= share:
            break
        used -= _entries[key].size
        _drop(key)
    for kept in ((True,) if entry.kept else (True, False)):
        for key in [k for k, e in _entries.items() if e.kept is kept]:
            if _bytes + entry.size <= capacity:
                return True
            _drop(key)
    return _bytes + entry.size <= capacity


def put(entry: Entry) -> bool:
    """Keep a run; False when it is too large to hold (a stored copy over a user's share, or anything over the cache)."""
    capacity = _capacity()
    limit = capacity * USER_SHARE if entry.kept else capacity
    now = time.monotonic()
    key = (entry.user_id, entry.public_id)
    with _lock:
        _expire(now)
        _drop(key)
        if entry.size > limit or not _make_room(entry, capacity):
            return False
        entry.until = now + (STORED_SECONDS if entry.kept else UNKEPT_SECONDS)
        _entries[key] = entry
        global _bytes
        _bytes += entry.size
    return True


def get(user_id: int, public_id: str) -> Optional[Entry]:
    key = (user_id, (public_id or "").strip())
    with _lock:
        _expire(time.monotonic())
        entry = _entries.get(key)
        if entry is not None:
            _entries.move_to_end(key)
        return entry


def unkept(user_id: int) -> list[Entry]:
    """A user's runs that are only here, newest first."""
    with _lock:
        _expire(time.monotonic())
        return [e for e in reversed(_entries.values()) if e.user_id == user_id and not e.kept]


def drop(user_id: int, public_id: str) -> None:
    with _lock:
        _drop((user_id, public_id))


def drop_user(user_id: int) -> None:
    """Forget every run of a user, the ones that are only here included (their account is being deleted)."""
    with _lock:
        for key in [k for k in _entries if k[0] == user_id]:
            _drop(key)


def clear() -> None:
    """Forget everything (tests)."""
    global _bytes
    with _lock:
        _entries.clear()
        _bytes = 0


def stats() -> dict:
    with _lock:
        return {"entries": len(_entries), "bytes": _bytes}
