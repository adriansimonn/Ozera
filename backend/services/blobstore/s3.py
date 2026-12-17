"""
A blob store in an S3-compatible bucket: Cloudflare R2 in production (BLOB_S3_ENDPOINT,
BLOB_S3_BUCKET, BLOB_S3_ACCESS_KEY_ID, BLOB_S3_SECRET_ACCESS_KEY, BLOB_S3_REGION).

Measured against R2 on 2026-12-14 and 2026-12-16 (STORAGE_PLAN.md, Phase 0): boto3 needs no
checksum override; an object stored with Content-Encoding: gzip comes back as stored, with its
headers; a presigned PUT must be sent with exactly the headers that were signed; and a browser
only gets an object from its cache when it is given the same signed URL again, so presign_get
hands out one URL per key for as long as it stays valid.

BLOB_PRESIGN=0 turns presigned reads off (every read then goes through the backend).
BLOB_S3_PREFIX puts every key under a prefix of the bucket (unset in production: a staging
backend, or a test, can then share the bucket without touching production's keys).
"""

import asyncio
import os
import threading
import time
from datetime import timezone
from typing import Optional

from services.blobstore import CACHE_CONTROL, BlobInfo, BlobNotFound

# A signed URL is valid this long, and is handed out while it has at least this long left
PRESIGN_SECONDS = 900
PRESIGN_MIN_LEFT_SECONDS = 300
# Signed URLs remembered at most (each a few hundred bytes)
PRESIGN_CACHE = 20_000
# S3's DeleteObjects takes this many keys a call
DELETE_BATCH = 1000

ENV = ("BLOB_S3_ENDPOINT", "BLOB_S3_BUCKET", "BLOB_S3_ACCESS_KEY_ID", "BLOB_S3_SECRET_ACCESS_KEY")


class S3BlobStore:
    name = "s3"

    def __init__(
        self, endpoint: str, bucket: str, access_key_id: str, secret_access_key: str, region: str = "auto", presign: bool = True,
        prefix: str = "",
    ):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self.presign = presign
        # Every key is stored under this (callers never see it)
        self.prefix = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=5,
                read_timeout=30,
                max_pool_connections=16,
            ),
        )
        self._lock = threading.Lock()
        # key -> (url, when it stops being handed out, by time.monotonic())
        self._signed: dict[str, tuple[str, float]] = {}

    @classmethod
    def from_env(cls) -> "S3BlobStore":
        missing = [name for name in ENV if not os.getenv(name)]
        if missing:
            raise RuntimeError(f"BLOB_STORE is s3 but these are not set: {', '.join(missing)}")
        return cls(
            endpoint=os.environ["BLOB_S3_ENDPOINT"],
            bucket=os.environ["BLOB_S3_BUCKET"],
            access_key_id=os.environ["BLOB_S3_ACCESS_KEY_ID"],
            secret_access_key=os.environ["BLOB_S3_SECRET_ACCESS_KEY"],
            region=os.getenv("BLOB_S3_REGION") or "auto",
            presign=os.getenv("BLOB_PRESIGN", "1").strip().lower() not in ("0", "false", "no"),
            prefix=os.getenv("BLOB_S3_PREFIX", ""),
        )

    def _put(self, key: str, data: bytes, content_type: str, content_encoding: Optional[str]) -> None:
        extra = {"ContentEncoding": content_encoding} if content_encoding else {}
        self._client.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data, ContentType=content_type, CacheControl=CACHE_CONTROL, **extra)

    def _get(self, key: str) -> bytes:
        from botocore.exceptions import ClientError

        try:
            return self._client.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                raise BlobNotFound(key) from None
            raise

    def _delete(self, keys: list[str]) -> None:
        for start in range(0, len(keys), DELETE_BATCH):
            batch = keys[start:start + DELETE_BATCH]
            answer = self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": self.prefix + k} for k in batch], "Quiet": True})
            errors = answer.get("Errors") or []
            if errors:
                raise RuntimeError(f"Couldn't delete {len(errors)} objects (first: {errors[0].get('Key')}: {errors[0].get('Code')})")
        with self._lock:
            for key in keys:
                self._signed.pop(key, None)

    def _list(self, prefix: str) -> list[BlobInfo]:
        out = []
        for page in self._client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + prefix):
            for entry in page.get("Contents") or []:
                modified = entry["LastModified"].astimezone(timezone.utc).replace(tzinfo=None)
                out.append(BlobInfo(entry["Key"][len(self.prefix):], int(entry["Size"]), modified))
        return out

    async def put(self, key: str, data: bytes, content_type: str, content_encoding: Optional[str] = None) -> None:
        await asyncio.to_thread(self._put, key, data, content_type, content_encoding)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get, key)

    async def delete(self, keys: list[str]) -> None:
        if keys:
            await asyncio.to_thread(self._delete, list(keys))

    async def list(self, prefix: str) -> list[BlobInfo]:
        return await asyncio.to_thread(self._list, prefix)

    def presign_get(self, key: str) -> Optional[str]:
        """The key's signed URL: the same one for as long as it has PRESIGN_MIN_LEFT_SECONDS left. Signing is local (no request)."""
        if not self.presign:
            return None
        now = time.monotonic()
        with self._lock:
            hit = self._signed.get(key)
            if hit is not None and hit[1] > now:
                return hit[0]
            url = self._client.generate_presigned_url(
                "get_object", Params={"Bucket": self.bucket, "Key": self.prefix + key}, ExpiresIn=PRESIGN_SECONDS,
            )
            if len(self._signed) >= PRESIGN_CACHE:
                for stale in [k for k, (_, until) in self._signed.items() if until <= now]:
                    del self._signed[stale]
                if len(self._signed) >= PRESIGN_CACHE:
                    self._signed.clear()
            self._signed[key] = (url, now + PRESIGN_SECONDS - PRESIGN_MIN_LEFT_SECONDS)
            return url

    def presign_put(self, key: str, content_type: str, content_encoding: Optional[str] = None, expires: int = PRESIGN_SECONDS) -> dict:
        """
        {"url", "headers"} for a writer that holds no credentials (a GPU worker), valid for
        `expires` seconds. The PUT must carry exactly these headers: R2 answers 403
        SignatureDoesNotMatch otherwise.
        """
        params = {"Bucket": self.bucket, "Key": self.prefix + key, "ContentType": content_type, "CacheControl": CACHE_CONTROL}
        headers = {"Content-Type": content_type, "Cache-Control": CACHE_CONTROL}
        if content_encoding:
            params["ContentEncoding"] = content_encoding
            headers["Content-Encoding"] = content_encoding
        url = self._client.generate_presigned_url("put_object", Params=params, ExpiresIn=expires)
        return {"url": url, "headers": headers}
