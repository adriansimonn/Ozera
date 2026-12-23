"""
When a GPU worker's request has to be done.

Modal ends a request at the worker's time limit, and on a synchronous class that takes several at
once it can only do so by ending the container, with everyone's requests in it. So none may get
there. The thread that runs a request knows its deadline (none outside the inference workers): it
waits for others only until then, a run whose own estimate no longer fits isn't started, and one
that is under way looks before every pass through a model (core.input_guard) and between the steps
of what else takes long.
"""

import threading
import time
from contextlib import contextmanager

BUSY = "The GPU worker is busy with other runs; try again in a few minutes"
OVER = "This run reached the GPU worker's time limit. Make it smaller, or try again in a few minutes, when others aren't ahead of it"

_request = threading.local()


@contextmanager
def until(ends: float):
    """What this thread does inside belongs to a request that has to be done by then (time.monotonic())."""
    before = getattr(_request, "ends", None)
    _request.ends = ends
    try:
        yield
    finally:
        # (threads are used again)
        if before is None:
            _request.__dict__.pop("ends", None)
        else:
            _request.ends = before


def left() -> float:
    """Seconds this thread's request still has."""
    return getattr(_request, "ends", float("inf")) - time.monotonic()


def check(estimated_seconds: float = 0.0) -> None:
    """
    Raise RunRefused if the request's time is up, or what is estimated to take this long wouldn't
    end in time.
    """
    if estimated_seconds > left():
        from core.input_guard import RunRefused

        raise RunRefused(BUSY if estimated_seconds > 0 else OVER)


@contextmanager
def held(lock):
    """Hold a lock that other requests use too, waiting for it only while this one has time left (else RunRefused)."""
    seconds = left()
    if not lock.acquire(timeout=-1 if seconds == float("inf") else max(seconds, 0)):
        from core.input_guard import RunRefused

        raise RunRefused(BUSY)
    try:
        yield
    finally:
        lock.release()
