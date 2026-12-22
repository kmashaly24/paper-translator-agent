from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StorageProtocol(Protocol):
    """Structural contract for object-storage providers (S3/Supabase and test fakes)."""

    bucket: str

    def job_key(self, job_id: str, *parts: str) -> str: ...

    def upload(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str: ...

    def download(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def generate_presigned_url(
        self,
        key: str,
        method: str = "get_object",
        expires_in: int | None = None,
        content_type: str | None = None,
    ) -> str: ...

    def ping(self) -> bool: ...

    async def upload_files_parallel(
        self,
        items: list[dict[str, Any]],
        *,
        concurrency: int | None = None,
    ) -> dict[str, Any]: ...

    async def download_files_parallel(
        self,
        keys: list[str],
        *,
        concurrency: int | None = None,
        dest_dir: Path | None = None,
    ) -> dict[str, Any]: ...


StorageInterface = StorageProtocol
