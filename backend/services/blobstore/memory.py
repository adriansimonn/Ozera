"""A blob store in process memory, for tests: what was written, and failures on request."""

from datetime import datetime
from typing import Optional

from services.blobstore import BlobInfo, BlobNotFound


class MemoryBlobStore:
    name = "memory"

    def __init__(self):
        # key -> (bytes, content type, content encoding, written at)
        self.objects: dict[str, tuple[bytes, str, Optional[str], datetime]] = {}
        # Raise from put (a store that is down), until cleared
        self.fail_puts = False
        self.puts = 0
        self.gets = 0

    async def put(self, key: str, data: bytes, content_type: str, content_encoding: Optional[str] = None) -> None:
        if self.fail_puts:
            raise ConnectionError("The blob store is unreachable")
        self.puts += 1
        self.objects[key] = (bytes(data), content_type, content_encoding, datetime.utcnow())

    async def get(self, key: str) -> bytes:
        self.gets += 1
        if key not in self.objects:
            raise BlobNotFound(key)
        return self.objects[key][0]

    async def delete(self, keys: list[str]) -> None:
        for key in keys:
            self.objects.pop(key, None)

    async def list(self, prefix: str) -> list[BlobInfo]:
        return [BlobInfo(key, len(o[0]), o[3]) for key, o in sorted(self.objects.items()) if key.startswith(prefix)]

    def presign_get(self, key: str) -> Optional[str]:
        return None
