"""
Shared by every test: nothing reaches the production database, the deployed workers or the
bucket; stored runs go to a blob store in memory, and no run is left in the process's cache
from one test to the next.
"""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set before anything imports db or api.main: backend/.env names the production database and the
# deployed workers, and load_dotenv leaves alone what is already set. A test that reaches the
# real SessionLocal by mistake then finds an empty SQLite file, not production.
os.environ.update(
    BLOB_STORE="memory",
    DATABASE_URL=f"sqlite:///{os.path.join(tempfile.mkdtemp(prefix='ozera-tests-'), 'unused.db')}",
    DATABASE_USER="",
    DATABASE_HOST="",
    INFERENCE_MODE="local",
)


@pytest.fixture(autouse=True)
def blobs():
    """A fresh in-memory blob store, as the configured one."""
    from services import blobstore
    from services.blobstore.memory import MemoryBlobStore
    from services.runs import cache

    store = MemoryBlobStore()
    blobstore.set_blobstore(store)
    cache.clear()
    yield store
    blobstore.set_blobstore(None)
    cache.clear()


@pytest.fixture(autouse=True)
def worker_outcomes(monkeypatch):
    """
    What a GPU worker records of a finished generation stays in this process: the worker's own
    methods, run on the CPU by a test, would otherwise write to the deployed Modal Dict.
    """
    from services.runs import outcomes

    outcomes.clear()
    try:
        import services.modal_inference as mi
    except Exception:
        yield outcomes
    else:
        monkeypatch.setattr(mi, "run_outcomes", outcomes.LocalRecord())
        yield outcomes
    outcomes.clear()
