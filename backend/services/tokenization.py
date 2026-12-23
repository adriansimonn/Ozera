"""
Tokenizing on the backend, with no GPU: what a prompt or a prompt pair is on a model, before
anything is paid for.

Ozera models (and custom models, which have their shape) share the GPT-2 tokenizer. An
open-weight model's tokenizer is its tokenizer.json from HuggingFace, read with the
`tokenizers` library and kept in this process; the workers load the same file through
transformers, so plain text tokenizes the same on both. Where the library isn't installed or
the file can't be fetched (no network, a gated model without HF_TOKEN), there's no vocabulary
for that model and callers fall back to what they did before: estimating from characters, and
letting the worker check.

Every route reads its texts, and an uploaded file of them, in the threads kept for that here
(tokenize, ozera_counts). One that asks the database something after such a wait takes its
connection again with reconnect.
"""

import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Sequence, TypeVar

from anyio import CapacityLimiter, fail_after, to_thread
from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.attribution.budget import MAX_PROMPT_TOKENS
from core.attribution.pairs import OzeraVocabulary
from core.open_source import OPEN_SOURCE_MODELS
from core.tokenizer import get_tokenizer

logger = logging.getLogger(__name__)

# Seconds before a tokenizer that couldn't be loaded is tried again
RETRY_SECONDS = 600

_tokenizers: dict[str, object] = {}
_failed: dict[str, float] = {}
_lock = asyncio.Lock()

# The threads texts are read in: neither the event loop's nor those that others share (FastAPI's,
# where a sign-in is checked, and asyncio's, where runs are stored). By their size, so that none
# waits behind much longer ones: a prompt takes a few milliseconds, the texts of a run up to a
# second, and an uploaded file seconds, and many times its size in memory.
SHORT, LONG = 20_000, 10_000_000
_short = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenize-short")
_long = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tokenize-long")
_longest = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenize-longest")
# JSON as deeply nested as Python reads it takes 2.5 MB of its thread's stack. Linux gives a thread 8, as
# the main one has, but only 2 where a container sets no limit: every thread started from here on has 8
STACK_BYTES = 8 * 1024 * 1024
threading.stack_size(STACK_BYTES)

# How many sessions may be taking a connection in a thread (reconnect), or have one there and wait for the event
# loop to go on with it. Runs that are priced or started together take turns, and a generation started on the page
# doesn't queue behind them
_connecting = CapacityLimiter(2)
GENERATIONS = CapacityLimiter(2)
# Seconds a session waits for its turn there; the pool's own wait for a free connection comes on top
TURN_SECONDS = 60

T = TypeVar("T")


async def tokenize(db: Session, size: int, work: Callable[..., T], *args) -> T:
    """What work(*args) returns, which reads (tokenizes, parses) a request's texts of `size` characters together."""
    # The request's database connection goes back first: a queue here must not hold those that others need
    db.commit()
    threads = _short if size <= SHORT else _long if size <= LONG else _longest
    return await asyncio.get_running_loop().run_in_executor(threads, work, *args)


async def reconnect(db: Session, places: CapacityLimiter = _connecting) -> None:
    """
    Take a connection for a session that gave its own back for a wait, before it's asked anything
    again. In a thread: when none is free, those that have them need the event loop to go on. Only
    a few do so at a time (places).

    Raises:
        HTTPException: 503 when none comes free in time
    """
    try:
        with fail_after(TURN_SECONDS):
            await to_thread.run_sync(db.connection, limiter=places)
    except (SQLAlchemyError, TimeoutError):
        logger.exception("No database connection after a wait")
        raise HTTPException(status_code=503, detail="The server is busy, please try again")


async def ozera_counts(db: Session, texts: Sequence[str]) -> list[int]:
    """How many tokens each text has on an Ozera model (they share the GPT-2 tokenizer)."""
    def count() -> list[int]:
        tokenizer = get_tokenizer()
        return [tokenizer.count(text) for text in texts]

    return await tokenize(db, sum(len(text) for text in texts), count)


class HubVocabulary:
    """What preparing pairs needs of an open-weight model, from its tokenizer alone (see OzeraVocabulary)."""

    def __init__(self, tokenizer, max_tokens: int, vocab_size: int):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        # Tokens the model has embeddings for (Gemma 3's tokenizer has one more, for images)
        self.vocab_size = vocab_size

    def encode_ids(self, text: str) -> list[int]:
        # With the tokenizer's own special tokens (a BOS where it adds one), as the workers encode plain text
        return list(self.tokenizer.encode(text).ids)

    def token_text(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    def prefix_ids(self) -> list[int]:
        return list(self.tokenizer.encode("").ids)

    def vocab(self) -> tuple[int, set[int]]:
        special = {token_id for token_id, token in self.tokenizer.get_added_tokens_decoder().items() if token.special}
        return min(self.tokenizer.get_vocab_size(with_added_tokens=True), self.vocab_size), special


def _load(model_id: str):
    """An open-weight model's tokenizer from HuggingFace (blocking: a download the first time)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(OPEN_SOURCE_MODELS[model_id].hf_id, token=os.getenv("HF_TOKEN") or None)


async def ensure(db: Session, model_id: str) -> bool:
    """Load an open-weight model's tokenizer if it isn't yet; whether it's there to use. Ozera models' always is."""
    if model_id not in OPEN_SOURCE_MODELS or model_id in _tokenizers:
        return True
    if time.time() - _failed.get(model_id, 0.0) < RETRY_SECONDS:
        return False
    # (a download: the database connection goes back first, as in tokenize)
    db.commit()
    async with _lock:
        if model_id in _tokenizers:
            return True
        try:
            _tokenizers[model_id] = await asyncio.to_thread(_load, model_id)
            return True
        except Exception as e:  # not installed, offline, gated: the callers fall back
            logger.warning("No tokenizer for %s on the backend: %s", model_id, e.__class__.__name__)
            _failed[model_id] = time.time()
            return False


def vocabulary(model_id: str, max_seq_len: Optional[int] = None, vocab_size: Optional[int] = None):
    """
    A model's vocabulary for preparing pairs and counting tokens, or None for an open-weight
    model whose tokenizer isn't loaded (ensure loads it). max_seq_len and vocab_size: an Ozera
    or custom model's context window and vocabulary. Called in the tokenizer's threads, since an
    Ozera model's is read from its files the first time.
    """
    if model_id in OPEN_SOURCE_MODELS:
        tokenizer = _tokenizers.get(model_id)
        return HubVocabulary(tokenizer, MAX_PROMPT_TOKENS, OPEN_SOURCE_MODELS[model_id].vocab_size) if tokenizer is not None else None
    return OzeraVocabulary(get_tokenizer(), min(MAX_PROMPT_TOKENS, max_seq_len or MAX_PROMPT_TOKENS), vocab_size)
