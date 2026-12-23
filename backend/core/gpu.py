"""
The GPU a worker container shares between requests: the room on it, and whether it still answers.
"""

import gc
from typing import Optional

import torch


def free_bytes() -> Optional[float]:
    """What can still be put on the GPU (None without one): what its driver has free, and what torch holds but isn't using."""
    if not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info()
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def own_bytes() -> float:
    """What this process can have of the GPU's memory: all of it but CUDA's own share (where there is a GPU)."""
    return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()


def release() -> None:
    """Give back what nothing uses any more (what a failed request put there can wait for Python's collector)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ran_out(error: BaseException) -> bool:
    """Whether an error says that the GPU's memory is full (CUDA itself has another class for it than PyTorch's allocator)."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or (isinstance(error, RuntimeError) and "out of memory" in str(error))


def answers() -> bool:
    """
    Whether this process can still use its GPU. After an assertion inside it (an index past a table,
    a probability that isn't a number: see core.input_guard) it can't, until the process ends.
    """
    if not torch.cuda.is_available():
        import modal

        # A container that came up without its GPU can't use it either
        return modal.is_local()
    try:
        return torch.ones(1, device="cuda").add_(1).item() == 2
    except Exception as e:
        return ran_out(e)


def retire_if_broken() -> None:
    """
    After a request that failed: a container whose GPU is gone fails whatever it is sent, and would
    stay up as long as it is sent something. It takes no more requests (but for one that is on its
    way already), and ends when those it has are done.
    """
    if answers():
        return
    print("This container's GPU no longer answers: it takes no more requests")
    try:
        import modal.experimental

        modal.experimental.stop_fetching_inputs()
    except Exception as e:
        # The request's own error is what its sender needs to hear
        print(f"The container couldn't be retired: {e}")
