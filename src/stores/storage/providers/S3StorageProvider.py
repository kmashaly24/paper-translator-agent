from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from helpers.config import Settings

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
OBJECT_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/octet-stream",
    "text/markdown",
    "text/markdown; charset=utf-8",
    "image/png",
    "image/jpeg",
}


class StorageError(RuntimeError):
    pass


class StorageClient:
    """boto3 wrapper for Supabase Storage's S3-compatible API."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.bucket = settings.supabase_storage_bucket
        self._client = client or self._build_client(settings)

    @staticmethod
    def _build_client(settings: Settings) -> Any:
        if not settings.supabase_storage_endpoint:
            raise StorageError("SUPABASE_STORAGE_ENDPOINT is required")
        if not settings.supabase_storage_bucket:
            raise StorageError("SUPABASE_STORAGE_BUCKET is required")
        return boto3.client(
            "s3",
            endpoint_url=settings.supabase_storage_endpoint,
            region_name=settings.supabase_storage_region,
            aws_access_key_id=settings.supabase_s3_access_key_id,
            aws_secret_access_key=settings.supabase_s3_secret_access_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        )

    def job_key(self, job_id: str, *parts: str) -> str:
        if not JOB_ID_RE.match(job_id or ""):
            raise StorageError("Invalid job id for storage key")
        cleaned: list[str] = []
        for part in parts:
            if not part:
                continue
            for piece in part.strip("/").replace("\\", "/").split("/"):
                if not piece or piece in {".", ".."} or not OBJECT_PART_RE.match(piece):
                    raise StorageError(f"Invalid storage path segment: {piece}")
                cleaned.append(piece)
        suffix = "/".join(cleaned)
        return f"jobs/{job_id}/{suffix}" if suffix else f"jobs/{job_id}"

    def validate_key(self, key: str, job_id: str | None = None) -> str:
        if not key or key.startswith("/") or "\\" in key or ".." in key.split("/"):
            raise StorageError("Invalid storage key")
        parts = key.split("/")
        if len(parts) < 3 or parts[0] != "jobs" or not JOB_ID_RE.match(parts[1]):
            raise StorageError("Storage key must stay under jobs/{job_id}/")
        if job_id and parts[1] != job_id:
            raise StorageError("Storage key must stay under this job prefix")
        for piece in parts[2:]:
            if not piece or not OBJECT_PART_RE.match(piece):
                raise StorageError("Invalid storage key")
        return key

    def _validate_content_type(self, content_type: str) -> str:
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise StorageError(f"Unsupported content type: {content_type}")
        return content_type

    def _presign_expiry(self, expires_in: int | None) -> int:
        requested = expires_in or self.settings.storage_presign_expires_seconds
        return max(1, min(requested, self.settings.storage_max_presign_seconds))

    def upload(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        self.validate_key(key)
        self._validate_content_type(content_type)
        if len(data) > self.settings.storage_max_upload_bytes:
            raise StorageError("Upload exceeds STORAGE_MAX_UPLOAD_BYTES")
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except ClientError as exc:
            raise StorageError(f"Failed to upload {key}: {exc}") from exc
        return key

    def upload_file(
        self,
        key: str,
        path: Path,
        content_type: str = "application/octet-stream",
    ) -> str:
        self.validate_key(key)
        self._validate_content_type(content_type)
        size = path.stat().st_size
        if size > self.settings.storage_max_upload_bytes:
            raise StorageError("Upload exceeds STORAGE_MAX_UPLOAD_BYTES")
        try:
            if hasattr(self._client, "upload_file"):
                self._client.upload_file(
                    str(path),
                    self.bucket,
                    key,
                    ExtraArgs={"ContentType": content_type},
                )
            else:
                with path.open("rb") as fh:
                    self._client.put_object(
                        Bucket=self.bucket,
                        Key=key,
                        Body=fh,
                        ContentType=content_type,
                    )
        except ClientError as exc:
            raise StorageError(f"Failed to upload {key}: {exc}") from exc
        return key

    def download(self, key: str) -> bytes:
        self.validate_key(key)
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=key)
            return response["Body"].read()
        except ClientError as exc:
            raise StorageError(f"Failed to download {key}: {exc}") from exc

    def download_file(self, key: str, dest: Path) -> Path:
        self.validate_key(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(self._client, "download_file"):
                self._client.download_file(self.bucket, key, str(dest))
            else:
                response = self._client.get_object(Bucket=self.bucket, Key=key)
                body = response["Body"]
                with dest.open("wb") as fh:
                    if hasattr(body, "read"):
                        shutil.copyfileobj(body, fh)
                    else:
                        fh.write(body)
        except ClientError as exc:
            raise StorageError(f"Failed to download {key}: {exc}") from exc
        return dest

    def exists(self, key: str) -> bool:
        return self.get_object_size(key) is not None

    def get_object_size(self, key: str) -> int | None:
        self.validate_key(key)
        try:
            response = self._client.head_object(Bucket=self.bucket, Key=key)
            size = response.get("ContentLength")
            return int(size) if size is not None else 0
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound", "404 Not Found"}:
                return None
            raise StorageError(f"Failed to check {key}: {exc}") from exc

    def generate_presigned_url(
        self,
        key: str,
        method: str = "get_object",
        expires_in: int | None = None,
        content_type: str | None = None,
    ) -> str:
        self.validate_key(key)
        params: dict[str, Any] = {"Bucket": self.bucket, "Key": key}
        if method == "put_object" and content_type:
            params["ContentType"] = self._validate_content_type(content_type)
        try:
            return self._client.generate_presigned_url(
                ClientMethod=method,
                Params=params,
                ExpiresIn=self._presign_expiry(expires_in),
            )
        except ClientError as exc:
            raise StorageError(f"Failed to presign {key}: {exc}") from exc

    async def upload_files_parallel(
        self,
        items: list[dict[str, Any]],
        *,
        concurrency: int | None = None,
    ) -> dict[str, Any]:
        def _upload_one(item: dict[str, Any]) -> str:
            content_type = item.get("content_type") or "application/octet-stream"
            if item.get("path") is not None and "data" not in item:
                return self.upload_file(item["key"], Path(item["path"]), content_type)
            return self.upload(item["key"], item["data"], content_type)

        return await _run_storage_batch(
            items,
            worker=_upload_one,
            concurrency=concurrency or self.settings.storage_max_concurrency,
        )

    async def download_files_parallel(
        self,
        keys: list[str],
        *,
        concurrency: int | None = None,
        dest_dir: Path | None = None,
    ) -> dict[str, Any]:
        items = [{"key": key} for key in keys]
        if dest_dir is not None:
            return await _run_storage_batch(
                items,
                worker=lambda item: self.download_file(
                    item["key"], dest_dir / Path(item["key"]).name
                ),
                concurrency=concurrency or self.settings.storage_max_concurrency,
                result_field="path",
            )
        return await _run_storage_batch(
            items,
            worker=lambda item: self.download(item["key"]),
            concurrency=concurrency or self.settings.storage_max_concurrency,
            result_field="data",
        )

    def ping(self) -> bool:
        try:
            self._client.list_objects_v2(Bucket=self.bucket, MaxKeys=1)
            return True
        except ClientError as exc:
            raise StorageError(f"Failed to reach bucket {self.bucket}: {exc}") from exc


async def _run_storage_batch(
    items: list[dict[str, Any]],
    *,
    worker,
    concurrency: int,
    result_field: str | None = None,
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def run(item: dict[str, Any]) -> dict[str, Any]:
        key = item.get("key") or ""
        async with semaphore:
            try:
                result = await asyncio.to_thread(worker, item)
                payload: dict[str, Any] = {"key": key, "ok": True}
                if result_field is not None:
                    payload[result_field] = result
                return payload
            except Exception as exc:  # noqa: BLE001
                return {"key": key, "ok": False, "error": str(exc)}

    results = await asyncio.gather(*[run(item) for item in items])
    succeeded = [item for item in results if item.get("ok")]
    failed = [item for item in results if not item.get("ok")]
    return {"results": results, "succeeded": succeeded, "failed": failed}
