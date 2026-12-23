"""
Shared by every test: nothing reaches the production database, the deployed workers, the bucket,
a Modal volume or Supabase; stored runs go to a blob store in memory, the SAE, models and
datasets volumes are stand-ins in memory, Supabase's admin API is a stand-in that holds logins
in memory, and no run is left in the process's cache from one test to the next.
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
    # No test has a key to Supabase's admin API, whatever the environment or .env holds
    SUPABASE_SERVICE_ROLE_KEY="",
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
    A Modal volume as the backend uses one, in memory: files by their path in the volume (no
    leading slash needed), each with a time it was written (`times`; a file that has none is
    new). `removed` lists what was removed and `listed` what was listed, in order.
    """

    def __init__(self):
        from types import SimpleNamespace

        self.files: dict[str, bytes] = {}
        self.times: dict[str, float] = {}
        self.removed: list[str] = []
        self.listed: list[str] = []
        self.fail_remove = False
        self.fail_list = False
        self.fail_upload = False
        self.read_file = SimpleNamespace(aio=self._read)
        self.remove_file = SimpleNamespace(aio=self._remove)
        self.listdir = SimpleNamespace(aio=self._list)
        self.iterdir = SimpleNamespace(aio=self._iter)

    def put(self, path: str, data: bytes = b"x", age_days: float = 0.0) -> None:
        """Write a file, as one written `age_days` ago."""
        import time

        self.files[path] = data
        self.times[path] = time.time() - age_days * 86400

    def batch_upload(self, force: bool = False):
        """`with` or `async with volume.batch_upload() as batch: batch.put_file(file or path, remote path)`: written when the block ends."""
        volume = self

        class Batch:
            def __enter__(self):
                self.pending = {}
                return self

            async def __aenter__(self):
                return self.__enter__()

            def put_file(self, local, remote: str) -> None:
                if hasattr(local, "read"):
                    self.pending[remote] = local.read()
                else:
                    with open(local, "rb") as f:
                        self.pending[remote] = f.read()

            def __exit__(self, exc_type, exc, traceback):
                if exc_type is None:
                    if volume.fail_upload:
                        raise RuntimeError("the volume can't be reached")
                    for remote, data in self.pending.items():
                        volume.put(remote, data)
                return False

            async def __aexit__(self, *error):
                return self.__exit__(*error)

        return Batch()

    def _key(self, path: str):
        """The file's key as it was stored: paths are given with or without the leading slash."""
        for key in (path, "/" + path.lstrip("/"), path.lstrip("/")):
            if key in self.files:
                return key
        return None

    async def _read(self, path: str):
        key = self._key(path)
        if key is None:
            raise FileNotFoundError(path)
        yield self.files[key]

    async def _remove(self, path: str, recursive: bool = False):
        if self.fail_remove:
            raise RuntimeError("the volume can't be reached")
        target = path.strip("/")
        found = [p for p in self.files if p.strip("/") == target or (recursive and p.strip("/").startswith(target + "/"))]
        if not found:
            raise FileNotFoundError(path)
        for p in found:
            del self.files[p]
            self.times.pop(p, None)
        self.removed.append(path)

    async def _list(self, path: str, recursive: bool = False):
        """The entries of a directory, as the path given spells them (the calls that read one directory)."""
        from types import SimpleNamespace

        if recursive:
            return [entry async for entry in self._iter(path, recursive=True)]
        self.listed.append(path)
        if self.fail_list:
            raise RuntimeError("the volume can't be reached")
        prefix = path.rstrip("/") + "/"
        inside = prefix.lstrip("/")
        names = sorted({p.lstrip("/")[len(inside):].split("/")[0] for p in self.files if p.lstrip("/").startswith(inside)})
        if not names:
            raise FileNotFoundError(path)
        return [SimpleNamespace(path=prefix + name) for name in names]

    async def _iter(self, path: str, recursive: bool = False):
        """
        Entries under a directory as Modal lists them: paths from the volume's root with no
        leading slash, directories (type 2) as well as files (type 1), each with mtime and size.
        """
        import time
        from types import SimpleNamespace

        self.listed.append(path)
        if self.fail_list:
            raise RuntimeError("the volume can't be reached")
        inside = path.strip("/")
        inside = inside + "/" if inside else ""
        files = {p.lstrip("/"): p for p in self.files if p.lstrip("/").startswith(inside)}
        if not files and inside:
            raise FileNotFoundError(path)
        now = time.time()
        directories: dict[str, float] = {}
        for clean, key in files.items():
            pieces = clean[len(inside):].split("/")
            for depth in range(1, len(pieces)):
                directory = inside + "/".join(pieces[:depth])
                directories[directory] = max(directories.get(directory, 0), self.times.get(key, now))
        entries = [SimpleNamespace(path=d, type=2, mtime=int(t), size=4096) for d, t in directories.items()]
        entries += [SimpleNamespace(path=clean, type=1, mtime=int(self.times.get(key, now)), size=len(self.files[key])) for clean, key in files.items()]
        for entry in sorted(entries, key=lambda e: e.path):
            if recursive or "/" not in entry.path[len(inside):]:
                yield entry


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
def file_volumes(monkeypatch):
    """
    Stand-ins for the models and datasets volumes (services/modal_volumes.py), so no test lists
    or removes a folder of the real ones (the volume collector walks the models volume).
    Yields a namespace: models, datasets.
    """
    from types import SimpleNamespace

    from services import modal_volumes

    volumes = SimpleNamespace(models=FakeVolume(), datasets=FakeVolume())
    monkeypatch.setattr(modal_volumes, "models_volume", volumes.models)
    monkeypatch.setattr(modal_volumes, "datasets_volume", volumes.datasets)
    yield volumes


class FakeAdmin:
    """
    Supabase's admin API as account deletion uses it (services/supabase_admin.py), in memory:
    `logins` are the Supabase user IDs that exist, `deleted` every ID it was asked to remove, in
    order. With `fail` set it can't be reached.
    """

    def __init__(self):
        self.logins: set[str] = set()
        self.deleted: list[str] = []
        self.fail = False

    async def delete_user(self, supabase_user_id: str) -> bool:
        from services.supabase_admin import AdminError

        if self.fail:
            raise AdminError("Supabase couldn't be reached")
        self.deleted.append(supabase_user_id)
        if supabase_user_id in self.logins:
            self.logins.discard(supabase_user_id)
            return True
        return False


@pytest.fixture(autouse=True)
def supabase_logins():
    """
    A stand-in for Supabase's admin API, as the one the backend removes logins through: no test
    reaches Supabase, and none reads a key. Afterwards there is no client at all.
    """
    from services import supabase_admin

    admin = FakeAdmin()
    supabase_admin.set_admin(admin)
    yield admin
    supabase_admin.set_admin(None)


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


def from_a_worker(value):
    """An answer (or a stream's item) as the backend gets it: packed by Modal's code in the container, read by its client here."""
    from modal._serialization import deserialize_data_format, serialize_data_format
    from modal_proto import api_pb2

    return deserialize_data_format(serialize_data_format(value, api_pb2.DATA_FORMAT_PICKLE), api_pb2.DATA_FORMAT_PICKLE, None)


def raise_from_a_worker(error: BaseException):
    """Raise a worker's error as the backend's call of it does."""
    import traceback

    from modal._runtime.container_io_manager import pickle_exception
    from modal._utils.function_utils import _process_result
    from modal_proto import api_pb2

    failed = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE, exception=repr(error), data=pickle_exception(error), traceback="".join(traceback.format_exception(error)))
    # (nothing in it waits, so it needs no event loop: a caller may be in one)
    try:
        _process_result(failed, api_pb2.DATA_FORMAT_PICKLE, None).send(None)
    except StopIteration:
        pass
    raise AssertionError("the error became a result")


@pytest.fixture(autouse=True)
def worker_answers(monkeypatch):
    """
    Whatever a test takes from a worker's own method comes to it as it would to the backend: through
    Modal's code, and past the list of what an answer may hold (services/worker_answers.py). So a
    method that starts to answer with something else (a NumPy number, a new error class) fails here.
    """
    import functools
    import inspect

    try:
        from modal.partial_function import PartialFunction

        from services import worker_answers  # noqa: F401
    except ImportError:
        yield
        return
    raw_f = PartialFunction._get_raw_f

    def items(generator):
        try:
            while True:
                try:
                    item = next(generator)
                except StopIteration:
                    return
                except Exception as e:
                    raise_from_a_worker(e)
                yield from_a_worker(item)
        finally:
            generator.close()

    def get_raw_f(self):
        raw = raw_f(self)
        if raw.__name__ == "setup":
            return raw

        @functools.wraps(raw)
        def call(*args, **kwargs):
            try:
                value = raw(*args, **kwargs)
            except Exception as e:
                raise_from_a_worker(e)
            return items(value) if inspect.isgenerator(value) else from_a_worker(value)

        return call

    monkeypatch.setattr(PartialFunction, "_get_raw_f", get_raw_f)
    yield
