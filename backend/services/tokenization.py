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
"""

import asyncio
import logging
import os
import time
from typing import Optional

from core.attribution.budget import MAX_PROMPT_TOKENS
from core.attribution.pairs import OzeraVocabulary
from core.open_source import OPEN_SOURCE_MODELS

logger = logging.getLogger(__name__)

# Seconds before a tokenizer that couldn't be loaded is tried again
RETRY_SECONDS = 600

_tokenizers: dict[str, object] = {}
_failed: dict[str, float] = {}
_lock = asyncio.Lock()


class HubVocabulary:
    """What preparing pairs needs of an open-weight model, from its tokenizer alone (see OzeraVocabulary)."""

    def __init__(self, tokenizer, max_tokens: int):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def encode_ids(self, text: str) -> list[int]:
        # With the tokenizer's own special tokens (a BOS where it adds one), as the workers encode plain text
        return list(self.tokenizer.encode(text).ids)

    def token_text(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    def prefix_ids(self) -> list[int]:
        return list(self.tokenizer.encode("").ids)

    def vocab(self) -> tuple[int, set[int]]:
        special = {token_id for token_id, token in self.tokenizer.get_added_tokens_decoder().items() if token.special}
        return self.tokenizer.get_vocab_size(with_added_tokens=True), special


def _load(model_id: str):
    """An open-weight model's tokenizer from HuggingFace (blocking: a download the first time)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(OPEN_SOURCE_MODELS[model_id].hf_id, token=os.getenv("HF_TOKEN") or None)


async def ensure(model_id: str) -> bool:
    """Load an open-weight model's tokenizer if it isn't yet; whether it's there to use. Ozera models' always is."""
    if model_id not in OPEN_SOURCE_MODELS or model_id in _tokenizers:
        return True
    if time.time() - _failed.get(model_id, 0.0) < RETRY_SECONDS:
        return False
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
    or custom model's context window and vocabulary.
    """
    if model_id in OPEN_SOURCE_MODELS:
        tokenizer = _tokenizers.get(model_id)
        return HubVocabulary(tokenizer, MAX_PROMPT_TOKENS) if tokenizer is not None else None
    from core.tokenizer import get_tokenizer

    return OzeraVocabulary(get_tokenizer(), min(MAX_PROMPT_TOKENS, max_seq_len or MAX_PROMPT_TOKENS), vocab_size)
