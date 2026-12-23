"""
What must be true of a request before a GPU worker's kernels see it.

An index past a model's table, or a probability that isn't a number, is an assertion inside the
GPU: afterwards the process can't use the GPU at all, and every other request on the container
fails with the one that caused it. So both are checked here, where they are an ordinary error of
their own request.
"""

from typing import Optional

import torch

from core import deadline
from core.activation_limits import ActivationLimitError
from core.probes.budget import ProbeInputError


NOT_NUMBERS = "The model's predictions aren't numbers, so no token can be chosen from them; try a weaker patch, or another model"


class RunRefused(ActivationLimitError, ProbeInputError):
    """
    A GPU worker won't run a request, or can't finish it now. Every route shows the message, and
    nothing is charged.
    """


def check_model_input(embedding: torch.nn.Embedding, model_name: str, max_tokens: Optional[int] = None) -> None:
    """
    Refuse, from now on, passes over token IDs the model has no row for, or over more tokens than it
    has positions for. On the embedding itself, so it covers whatever tokenized the text
    (generation, every lab, patching, an atlas's corpus).

    Args:
        embedding: The model's token embedding, before any other request can use the model
        max_tokens: The model's context window, if its positions are a table too
    """
    rows = embedding.num_embeddings

    def check(module, args, kwargs):
        # Every pass of every run starts here, so this is also where one whose time is up ends
        deadline.check()
        ids = args[0] if args else kwargs["input"]
        if ids.numel() == 0:
            raise RunRefused("There is no text to read: write at least one word")
        if max_tokens is not None and ids.shape[-1] > max_tokens:
            raise RunRefused(f"{model_name} reads at most {max_tokens:,} tokens at once; this text has {ids.shape[-1]:,}")
        lowest, highest = torch.stack(ids.aminmax()).tolist()
        if lowest < 0 or highest >= rows:
            raise RunRefused(
                f"{model_name} doesn't know one of this text's tokens: it has number {highest if highest >= rows else lowest:,}, "
                f"and the model's vocabulary ends at {rows - 1:,}. Use other words"
            )

    embedding.register_forward_pre_hook(check, with_kwargs=True)


def finite(probabilities: torch.Tensor) -> torch.Tensor:
    """The probabilities to sample a token from, checked to be numbers."""
    if not bool(torch.isfinite(probabilities).all()):
        raise RunRefused(NOT_NUMBERS)
    return probabilities


def finite_logits():
    """
    `finite` for transformers' generate, which samples by itself: a logits processor that looks at
    each step's predictions first. (Defined here because transformers is only installed on the
    GPU workers.)
    """
    from transformers import LogitsProcessor

    class Finite(LogitsProcessor):
        def __call__(self, input_ids, scores):
            # The largest is a number only if none is NaN or infinite, and then so are the probabilities
            finite(scores.max(dim=-1).values)
            return scores

    return Finite()
