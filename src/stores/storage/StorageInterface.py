from abc import ABC, abstractmethod
from typing import Any


class StorageInterface(ABC):
    bucket: str

    @abstractmethod
    def job_key(self, job_id: str, *parts: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        raise NotImplementedError

    @abstractmethod
    def download(self, key: str) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def exists(self, key: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def generate_presigned_url(
        self,
        key: str,
        method: str = "get_object",
        expires_in: int | None = None,
        content_type: str | None = None,
    ) -> str:
        raise NotImplementedError

    def ping(self) -> bool:
        return True

    async def upload_files_parallel(self, items: list[dict[str, Any]], concurrency: int | None = None) -> dict[str, Any]:
        raise NotImplementedError

    async def download_files_parallel(self, keys: list[str], concurrency: int | None = None) -> dict[str, Any]:
        raise NotImplementedError
