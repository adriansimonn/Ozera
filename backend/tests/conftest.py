"""
Shared by every test: nothing reaches the production database, the deployed workers, the bucket
or the SAE volume; stored runs go to a blob store in memory, the SAE volume is a stand-in in
memory, and no run is left in the process's cache from one test to the next.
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
    # The tests' database, blob store and SAE volume are all their own, so this backend may do
    # the work that removes and settles stored things (services.blobstore.authoritative)
    RUNS_MAINTENANCE="on",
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


class FakeVolume:
    """
    The SAE volume as the backend uses it (services/atlas_store.py), in memory: files by their
    path in the volume. `removed` lists what was removed, in order.
    """

    def __init__(self):
        from types import SimpleNamespace

        self.files: dict[str, bytes] = {}
        self.removed: list[str] = []
        self.fail_remove = False
        self.read_file = SimpleNamespace(aio=self._read)
        self.remove_file = SimpleNamespace(aio=self._remove)
        self.listdir = SimpleNamespace(aio=self._list)

    async def _read(self, path: str):
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    async def _remove(self, path: str, recursive: bool = False):
        if self.fail_remove:
            raise RuntimeError("the volume can't be reached")
        found = [p for p in self.files if p == path or (recursive and p.startswith(path.rstrip("/") + "/"))]
        if not found:
            raise FileNotFoundError(path)
        for p in found:
            del self.files[p]
        self.removed.append(path)

    async def _list(self, path: str):
        from types import SimpleNamespace

        prefix = path.rstrip("/") + "/"
        names = sorted({p[len(prefix):].split("/")[0] for p in self.files if p.startswith(prefix)})
        if not names:
            raise FileNotFoundError(path)
        return [SimpleNamespace(path=prefix + name) for name in names]


@pytest.fixture(autouse=True)
def sae_volume(monkeypatch):
    """
    A stand-in for the SAE volume, as the one the backend reads and removes files from: no test
    reaches the real volume (the backend moves circuit graphs off it, and removes them there).
    """
    from services import atlas_store

    volume = FakeVolume()
    monkeypatch.setattr(atlas_store, "_saes_volume", lambda: volume)
    monkeypatch.setattr(atlas_store, "_cache", type(atlas_store._cache)())
    monkeypatch.setattr(atlas_store, "_cached_bytes", 0)
    yield volume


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
