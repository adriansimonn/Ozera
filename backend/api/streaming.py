"""
Server-Sent Events for streaming generation, billed by the tokens actually used.

A stream is charged for max_tokens before it starts, since the balance has to cover the
whole request. The worker ends the stream with the request's real token counts, and the
charge is then settled to their cost: the unused part is refunded (or, if the prompt had
more tokens than estimated, the rest is charged). A stream that fails is refunded in full,
as failed requests aren't charged elsewhere either.

A generation can be stopped while it runs (services.generation_control); it then ends early
and is billed like any other for the tokens it generated. The generation runs in a task of
its own, so if the client disconnects mid-stream it's stopped and still settled.

If the backend process dies mid-stream (a deploy), nothing here runs again to settle it. So the
up-front charge is written with a pending row (services/runs/store.py: open_stream), in one
transaction; the stream pushes the row's time forward while it lives. A row whose time passed
belongs to a dead process and is the sweeper's (services/maintenance.py).

A generation with visualizations is kept: its pending row is the run it becomes, under the ID
its views are read by (services/runs/captures.py). When it ends, one transaction turns the row
into the stored capture and settles the charge (store.finalize_generation). If the process
died instead, the sweeper does the same from the outcome the worker recorded, so the stream is
charged for its tokens and kept; without an outcome it is refunded in full. A text-only stream is
kept too, as a run whose result is one small document (its text, counts and settings): its
worker records the text with the outcome, so a dead one is settled and kept the same way.
"""

import asyncio
import json
import logging
import math
from typing import AsyncIterator, Optional

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from api.error_utils import safe_detail
from core.activation_limits import ActivationLimitError
from db import SessionLocal
from core.transformer.sampling import FINISH_STOP
from models.database import TransactionType
from services.credit_service import (
    InsufficientBalanceError,
    calculate_inference_cost,
    charge_uncommitted,
    check_sufficient_balance,
    settle_inference_uncommitted,
)
from services.generation_control import request_stop
from services.runs import captures, outcomes, store

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
    "Content-Type": "text/event-stream; charset=utf-8",
}

# Generations (and stop requests) running without a client; referenced so they aren't
# garbage collected mid-run
_background_tasks: set[asyncio.Task] = set()


def _event(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _in_background(coro) -> asyncio.Task:
    task = asyncio.get_running_loop().create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def charge_up_front(
    db: Session, user_id: int, model_id: str, prompt: str, max_tokens: int, capture: Optional[dict] = None, text: Optional[dict] = None,
) -> tuple[float, str]:
    """
    Charge a streaming generation for max_tokens before it starts (settled to the tokens it
    actually uses when the stream ends), and write the pending row that lets the charge be
    settled or refunded if this process dies first, in one transaction.

    Args:
        capture: For a generation whose capture will be stored, what its row holds from the
            start (captures.plan); the row's ID is then the ID the generation is read by
        text: The same for a text-only generation (store.text_plan)

    Returns:
        (the amount charged in USD, the pending row's ID, for billed_generation_stream)

    Raises:
        HTTPException: 402 when the balance doesn't cover it
    """
    prompt_tokens = len(prompt.split()) * 2  # Rough estimate
    cost = calculate_inference_cost(prompt_tokens=prompt_tokens, generated_tokens=max_tokens, model_id=model_id)
    if not check_sufficient_balance(db, user_id, cost):
        raise HTTPException(status_code=402, detail="Insufficient credits. Please add more credits to continue.")
    try:
        transaction = charge_uncommitted(
            db, user_id, cost, TransactionType.INFERENCE_CHARGE,
            f"Inference ({model_id}): {prompt_tokens} input + {max_tokens} output tokens",
        )
        charged_usd = -float(transaction.amount_usd)
        hold_id = store.open_stream(db, user_id, model_id, charged_usd, capture=capture, text=text)
        db.commit()
    except InsufficientBalanceError:
        db.rollback()
        raise HTTPException(status_code=402, detail="Insufficient credits.")
    except Exception:
        db.rollback()
        logger.exception("Failed to charge credits before streaming")
        raise HTTPException(status_code=500, detail="Failed to reserve credits for generation")
    return charged_usd, hold_id


def _settle(user_id: int, charged_usd: float, actual_usd: float, description: str, hold_id: Optional[str]) -> Optional[float]:
    """
    Settle the charge and remove the stream's pending row, in one transaction of a session of
    its own (the request's may be closed by now). None when the row was no longer pending: the
    sweeper took the stream for dead and refunded all of it, so nothing more is settled.
    """
    db = SessionLocal()
    try:
        if hold_id is not None and not store.close_stream(db, hold_id):
            db.rollback()
            return None
        refunded = settle_inference_uncommitted(db, user_id, charged_usd, actual_usd, description)
        db.commit()
        return refunded
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def _settle_or_keep_charge(user_id: int, charged_usd: float, actual_usd: float, description: str, hold_id: Optional[str]) -> float:
    """
    Settle the charge off the event loop; returns what was refunded. If that fails, the
    up-front charge stands for now and its pending row with it, which the sweeper then refunds
    whole: a failure here is never the user's loss.
    """
    try:
        refunded = await run_in_threadpool(_settle, user_id, charged_usd, actual_usd, description, hold_id)
    except Exception:
        logger.exception("Failed to settle streaming charge for user %s", user_id)
        return 0.0
    if refunded is None:
        logger.warning("Stream %s of user %s had already been refunded as interrupted", hold_id, user_id)
        return charged_usd
    return refunded


def _finalize(job: captures.Job, outcome: dict, charged_usd: float, description: str) -> tuple[Optional[dict], Optional[str]]:
    """
    Turn the generation's pending row into its stored capture and settle its charge, in one
    transaction of a session of its own. Returns (what finalize_generation returned, None), or
    (None, what the row's status is) when the row was no longer pending: the sweeper took the
    stream for dead, and settled it from the worker's outcome ("stored") or refunded it ("failed").
    """
    db = SessionLocal()
    try:
        done = store.finalize_generation(db, job.run_id, outcome, charged_usd=charged_usd, description=description)
        if done is None:
            status = store.stream_status(db, job.run_id)
            db.rollback()
            return None, status
        db.commit()
        return done, None
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _finalize_text(run_id: str, packed: store.PackedText, charged_usd: float, description: str) -> tuple[Optional[dict], Optional[str]]:
    """As _finalize, for a text-only generation (store.finalize_text)."""
    db = SessionLocal()
    try:
        done = store.finalize_text(db, run_id, packed, charged_usd=charged_usd, description=description)
        if done is None:
            status = store.stream_status(db, run_id)
            db.rollback()
            return None, status
        db.commit()
        return done, None
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def _keep_text_or_settle(
    user_id: int, model_id: str, hold_id: str, plan: dict, doc: dict, charged_usd: float, actual_usd: float, description: str,
) -> tuple[float, dict]:
    """
    Store a text-only generation and settle its charge; returns (what was refunded, what the
    response says of the storing). A store that fails never costs the user the generation: the
    charge is settled all the same, and the text is held in memory under its ID for a few hours.
    """
    try:
        packed = await store.pack_text(user_id, hold_id, doc)
        done, status = await run_in_threadpool(_finalize_text, hold_id, packed, charged_usd, description)
    except Exception:
        logger.exception("Failed to store text generation %s of user %s", hold_id, user_id)
        refunded = await _settle_or_keep_charge(user_id, charged_usd, actual_usd, description, hold_id)
        _in_background(store.delete_prefix(user_id, hold_id))
        store.hold_text(user_id, hold_id, model_id, plan, doc, charged_usd - refunded)
        return refunded, {"kept": False, "reason": "error"}
    if done is not None:
        return done["refunded"], done["stored"]
    if status == "stored":
        # The sweeper took the stream for dead and settled it from the worker's outcome
        logger.warning("Text generation %s of user %s had already been settled as interrupted", hold_id, user_id)
        return charged_usd - actual_usd, {"kept": True, "run_id": hold_id}
    logger.warning("Text generation %s of user %s had already been refunded as interrupted", hold_id, user_id)
    _in_background(store.delete_prefix(user_id, hold_id))
    return charged_usd, {"kept": False, "reason": "error"}


def _beat(hold_id: str) -> None:
    db = SessionLocal()
    try:
        store.beat_stream(db, hold_id)
    finally:
        db.close()


async def keep_alive(hold_id: str) -> None:
    """While the stream's task lives, keep its pending row out of the sweeper's reach."""
    while True:
        await asyncio.sleep(store.STREAM_HEARTBEAT_SECONDS)
        try:
            await run_in_threadpool(_beat, hold_id)
        except Exception:
            logger.exception("Couldn't push stream %s's pending row forward", hold_id)


async def _stop_quietly(user_id: int, generation_id: str) -> None:
    try:
        await request_stop(user_id, generation_id)
    except Exception:
        logger.exception("Failed to stop generation %s for user %s", generation_id, user_id)


async def _run_generation(
    chunks: AsyncIterator[str | dict],
    events: asyncio.Queue,
    user_id: int,
    model_id: str,
    charged_usd: float,
    hold_id: Optional[str] = None,
    capture: Optional[captures.Job] = None,
    text: Optional[dict] = None,
) -> None:
    """
    Consume a generation, putting its SSE events on `events` and settling its charge.

    Ends with a "done" or "error" event.
    """
    alive = _in_background(keep_alive(hold_id)) if hold_id is not None else None
    try:
        await _consume(chunks, events, user_id, model_id, charged_usd, hold_id, capture, text)
    finally:
        if alive is not None:
            alive.cancel()
        if capture is not None or (text is not None and hold_id is not None):
            # Settled one way or the other: the worker's record of it has done its work
            _in_background(outcomes.forget(capture.run_id if capture is not None else hold_id))


async def _consume(
    chunks: AsyncIterator[str | dict],
    events: asyncio.Queue,
    user_id: int,
    model_id: str,
    charged_usd: float,
    hold_id: Optional[str],
    capture: Optional[captures.Job],
    text: Optional[dict] = None,
) -> None:
    result = None
    kept = captures.Kept()
    # A text-only generation is kept as its text (and a monitoring probe's scores of it)
    pieces: list[str] = []
    trace: dict = {"tokens": [], "scores": [], "prompt_tokens": None}
    try:
        async for chunk in chunks:
            if isinstance(chunk, str):
                events.put_nowait({"type": "token", "text": chunk})
                if text is not None:
                    pieces.append(chunk)
            elif chunk.get("event") == "probe":
                # A monitoring probe's scores of the newest tokens (core.probes.monitor)
                scores = [score if math.isfinite(score) else None for score in chunk["scores"]]
                events.put_nowait({
                    "type": "probe",
                    "start": chunk["start"],
                    "tokens": chunk["tokens"],
                    "scores": scores,
                    "prompt_tokens": chunk["prompt_tokens"],
                })
                if text is not None and chunk["start"] + len(scores) <= store.TEXT_TRACE_MAX:
                    for name, values in (("tokens", chunk["tokens"]), ("scores", scores)):
                        trace[name] += [None] * (chunk["start"] + len(values) - len(trace[name]))
                        trace[name][chunk["start"]:chunk["start"] + len(values)] = values
                    trace["prompt_tokens"] = chunk["prompt_tokens"]
            elif "event" in chunk:
                # Generation is done; the worker is capturing activations
                events.put_nowait({"type": "status", "status": "capturing"})
            else:
                result = chunk

        if capture is not None and result is not None:
            # The capture's parts in the store before its row says so (never raises)
            kept = await captures.keep(capture, result)

    except Exception as e:
        logger.exception("Streaming generation failed")
        refunded = await _settle_or_keep_charge(
            user_id, charged_usd, 0.0, f"Inference ({model_id}) failed: charge refunded", hold_id,
        )
        if capture is not None:
            # Whatever the worker wrote before it failed
            _in_background(store.delete_prefix(user_id, capture.run_id))
        # Activation limits say how many tokens fit, which the user needs to know
        message = str(e) if isinstance(e, ActivationLimitError) else safe_detail(e, "Generation failed")
        events.put_nowait({"type": "error", "message": message, "refunded_usd": round(refunded, 4)})
        return

    done = {"type": "done", "charged": True}
    if result is None:
        logger.warning("Stream for %s ended without token counts; keeping the charge for max_tokens", model_id)
        # Nothing to settle to, but the stream is over: its pending row goes
        charged_usd -= await _settle_or_keep_charge(user_id, charged_usd, charged_usd, f"Inference ({model_id})", hold_id)
    else:
        prompt_tokens, generated_tokens = result["prompt_tokens"], result["generated_tokens"]
        actual_usd = calculate_inference_cost(prompt_tokens, generated_tokens, model_id=model_id)
        finish_reason = result.get("finish_reason")
        stopped = " (stopped)" if finish_reason == FINISH_STOP else ""
        description = f"Inference ({model_id}) settled{stopped}: {prompt_tokens} input + {generated_tokens} output tokens"
        if kept.outcome is not None:
            refunded, stored = await _finalize_or_keep_charge(capture, kept.outcome, charged_usd, actual_usd, description)
        elif text is not None and hold_id is not None and capture is None:
            doc = store.text_document(text.get("inputs"), model_id, {
                "text": "".join(pieces), "prompt": text.get("prompt"), "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
                "finish_reason": finish_reason, "probe": trace if trace["scores"] else None,
            })
            refunded, stored = await _keep_text_or_settle(user_id, model_id, hold_id, text, doc, charged_usd, actual_usd, description)
            # The ID it is read by: its run, or for a few hours this process's memory
            done["run_id"] = hold_id
        else:
            refunded = await _settle_or_keep_charge(user_id, charged_usd, actual_usd, description, hold_id)
            stored = {"kept": False, "reason": kept.reason or "error"} if kept.captured or kept.reason else None
        charged_usd -= refunded
        done.update(prompt_tokens=prompt_tokens, generated_tokens=generated_tokens, finish_reason=finish_reason)
        if capture is None and stored is not None:
            done["stored"] = stored
        if capture is not None:
            # The ID its views are read by: its run when it was kept, and for a few hours this
            # process's memory when it couldn't be
            readable = stored is not None and (stored["kept"] or kept.held)
            done["activation_id"] = capture.run_id if readable else None
            if stored is not None:
                done["stored"] = stored
    done["charged_usd"] = round(charged_usd, 4)

    events.put_nowait(done)


async def _finalize_or_keep_charge(
    job: captures.Job, outcome: dict, charged_usd: float, actual_usd: float, description: str,
) -> tuple[float, dict]:
    """
    Store the capture and settle the charge off the event loop; returns (what was refunded,
    what the response says of the storing). If that fails, the up-front charge and the pending
    row stand, and the sweeper settles the stream from the worker's outcome or refunds it.
    """
    try:
        done, status = await run_in_threadpool(_finalize, job, outcome, charged_usd, description)
    except Exception:
        logger.exception("Failed to store and settle generation %s of user %s", job.run_id, job.user_id)
        return 0.0, {"kept": False, "reason": "error"}
    if done is not None:
        return done["refunded"], done["stored"]
    if status == "stored":
        # The sweeper took the stream for dead and settled it from the worker's outcome
        logger.warning("Generation %s of user %s had already been settled as interrupted", job.run_id, job.user_id)
        return charged_usd - actual_usd, {"kept": True, "run_id": job.run_id}
    logger.warning("Generation %s of user %s had already been refunded as interrupted", job.run_id, job.user_id)
    # Its row is gone or failed: what was written for it goes too
    _in_background(store.delete_prefix(job.user_id, job.run_id))
    return charged_usd, {"kept": False, "reason": "error"}


async def billed_generation_stream(
    chunks: AsyncIterator[str | dict],
    prompt: str,
    user_id: int,
    model_id: str,
    charged_usd: float,
    generation_id: str,
    hold_id: Optional[str] = None,
    capture: Optional[captures.Job] = None,
    text: Optional[dict] = None,
) -> AsyncIterator[bytes]:
    """
    SSE events for a generation stream that was charged `charged_usd` up front.

    Events: "start" (with the generation_id to stop it by), "token"s, a "status" of
    "capturing" when activations are being captured, "probe" scores from a monitoring probe
    (positions start.., their tokens and scores, and the prompt's length), then "done" (with
    the token counts, why generation ended and what it cost) or "error".

    Args:
        chunks: The generation: text, optionally {"event": ...} markers and probe scores, then
            a dict of its result with the real token counts ({"prompt_tokens", "generated_tokens"}) and
            "finish_reason"
        generation_id: ID the generation is stopped by (with user_id)
        hold_id: The pending row charge_up_front wrote with the charge
        capture: For a generation whose capture is stored (captures.job, for the same row):
            the "done" event then carries its "activation_id" and "stored"
        text: For a text-only generation that is stored (store.text_plan, with its "prompt"):
            the "done" event then carries its "run_id" and "stored"
    """
    events: asyncio.Queue = asyncio.Queue()
    generation = _in_background(_run_generation(chunks, events, user_id, model_id, charged_usd, hold_id, capture, text))
    try:
        yield _event({"type": "start", "prompt": prompt, "generation_id": generation_id})
        while True:
            event = await events.get()
            yield _event(event)
            if event["type"] in ("done", "error"):
                return
    finally:
        if not generation.done():
            # The client went away mid-stream. Stop the generation instead of letting it run
            # to max_tokens; it's settled for what it generated when it ends. (No awaiting
            # here: this may run inside the cancelled response.)
            _in_background(_stop_quietly(user_id, generation_id))
