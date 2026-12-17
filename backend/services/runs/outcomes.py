"""
What a GPU worker recorded of a finished generation under its run ID (services/modal_inference.py:
run_outcomes, written by core.runs.capture.outcome): its token counts, why it ended, and whether
its capture is in the store with each part's size.

A Modal call runs to its end whoever is listening (STORAGE_PLAN.md, Phase 0), so when the
backend process that asked for a generation dies, this record is normally there, and the sweeper
settles the stream to its tokens from it instead of refunding it whole.

In local mode generations run in this process: nothing outlives it, and nothing is recorded
(tests record here what a worker would have).
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_local: dict[str, dict] = {}


def _workers():
    """The workers' record, or None in local mode."""
    from services.inference_router import get_inference_router

    if not get_inference_router().is_modal_mode():
        return None
    from services.modal_inference import run_outcomes

    return None if isinstance(run_outcomes, LocalRecord) else run_outcomes


async def read(run_id: str) -> Optional[dict]:
    """A generation's outcome, or None when its worker recorded none. Raises when the record can't be reached."""
    record = _workers()
    if record is None:
        return _local.get(run_id)
    return await record.get.aio(run_id, None)


async def forget(run_id: str) -> None:
    """Drop a generation's outcome once it is settled (entries left behind expire on their own). Never raises."""
    try:
        record = _workers()
        if record is None:
            _local.pop(run_id, None)
        else:
            await record.pop.aio(run_id, None)
    except Exception:
        logger.warning("Couldn't drop the outcome of run %s", run_id, exc_info=True)


class LocalRecord:
    """The workers' record in this process: what a worker stand-in writes to in tests and local runs."""

    def put(self, run_id: str, outcome: dict) -> None:
        _local[run_id] = outcome


def clear() -> None:
    _local.clear()
