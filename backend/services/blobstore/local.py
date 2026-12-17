"""
A blob store in a local directory, for development: BLOB_LOCAL_DIR, by default backend/var/runs
(ignored by git). Reads go through the backend; there are no presigned URLs.
"""

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from services.blobstore import BlobInfo, BlobNotFound

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "var" / "runs"


class LocalBlobStore:
    name = "local"

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    @classmethod
    def from_env(cls) -> "LocalBlobStore":
        return cls(Path(os.getenv("BLOB_LOCAL_DIR") or DEFAULT_DIR))

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root != path and self.root not in path.parents:
            raise ValueError(f"Not a key of this store: {key}")
        return path

    def _put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written whole or not at all: a reader never sees half an object
        partial = path.with_name(path.name + ".partial")
        partial.write_bytes(data)
        os.replace(partial, path)

    def _get(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise BlobNotFound(key) from None

    def _delete(self, keys: list[str]) -> None:
        for key in keys:
            path = self._path(key)
            path.unlink(missing_ok=True)
            # Leave no empty folders behind, up to the root
            for parent in path.parents:
                if parent == self.root or self.root not in parent.parents:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break

    def _list(self, prefix: str) -> list[BlobInfo]:
        if not self.root.is_dir():
            return []
        out = []
        for path in self.root.rglob("*"):
            if not path.is_file() or path.name.endswith(".partial"):
                continue
            key = path.relative_to(self.root).as_posix()
            if key.startswith(prefix):
                stat = path.stat()
                out.append(BlobInfo(key, stat.st_size, datetime.fromtimestamp(stat.st_mtime, timezone.utc).replace(tzinfo=None)))
        return sorted(out, key=lambda b: b.key)

    async def put(self, key: str, data: bytes, content_type: str, content_encoding: Optional[str] = None) -> None:
        await asyncio.to_thread(self._put, key, data)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get, key)

    async def delete(self, keys: list[str]) -> None:
        await asyncio.to_thread(self._delete, keys)

    async def list(self, prefix: str) -> list[BlobInfo]:
        return await asyncio.to_thread(self._list, prefix)

    def presign_get(self, key: str) -> Optional[str]:
        return None
