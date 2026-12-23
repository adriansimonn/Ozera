"""
The GPU a worker container shares between requests.
"""

import torch


def answers() -> bool:
    """
    Whether this process can still use its GPU. After an assertion inside it (an index past a table,
    a probability that isn't a number: see core.input_guard) it can't, until the process ends.
    """
    if not torch.cuda.is_available():
        return True
    try:
        return torch.ones(1, device="cuda").add_(1).item() == 2
    except torch.cuda.OutOfMemoryError:
        return True
    except RuntimeError:
        return False


def retire_if_broken() -> None:
    """
    After a request that failed: a container whose GPU is gone fails whatever it is sent, and would
    stay up as long as it is sent something. It takes no more requests, and ends when those it has
    are done.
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
