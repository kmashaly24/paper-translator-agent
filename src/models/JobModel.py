from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

from models.enums import JobStatusEnum


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    status: str = JobStatusEnum.CREATED
    stage: str = JobStatusEnum.CREATED
    progress: float = 0.0
    storage_bucket: str = ""
    source_key: str = ""
    source_md_key: str | None = None
    translated_md_key: str | None = None
    output_key: str | None = None
    error: str | None = None
    hitl: dict[str, Any] | None = None
    cache: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "storage_bucket": self.storage_bucket,
            "source_key": self.source_key,
            "source_md_key": self.source_md_key,
            "translated_md_key": self.translated_md_key,
            "output_key": self.output_key,
            "error": self.error,
            "hitl": deepcopy(self.hitl),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class JobAsset:
    job_id: str
    storage_bucket: str
    object_key: str
    asset_kind: str
    content_type: str | None = None
    created_at: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "storage_bucket": self.storage_bucket,
            "object_key": self.object_key,
            "asset_kind": self.asset_kind,
            "content_type": self.content_type,
            "created_at": self.created_at,
        }


class JobStore:
    """In-process job metadata store used by tests and local fallback."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._assets: dict[str, list[JobAsset]] = {}
        self._hitl: dict[str, list[dict[str, Any]]] = {}
        self._glossary: dict[str, dict[str, str]] = {}
        self._lock = Lock()

    def create(self, job_id: str, source_key: str, storage_bucket: str = "") -> JobRecord:
        with self._lock:
            record = JobRecord(
                job_id=job_id,
                source_key=source_key,
                storage_bucket=storage_bucket,
            )
            self._jobs[job_id] = record
            self._assets[job_id] = []
            return deepcopy(record)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return deepcopy(record) if record else None

    def update(self, job_id: str, **fields: Any) -> JobRecord:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            for key, value in fields.items():
                if key == "cache" and isinstance(value, dict):
                    record.cache.update(value)
                else:
                    setattr(record, key, value)
            record.updated_at = _utcnow()
            return deepcopy(record)

    def cache_get(self, job_id: str, key: str) -> Any:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return deepcopy(record.cache.get(key))

    def cache_set(self, job_id: str, key: str, value: Any) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            record.cache[key] = deepcopy(value)
            record.updated_at = _utcnow()

    def record_asset(
        self,
        job_id: str,
        object_key: str,
        *,
        asset_kind: str,
        storage_bucket: str = "",
        content_type: str | None = None,
    ) -> JobAsset:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            assets = self._assets.setdefault(job_id, [])
            for existing in assets:
                if existing.object_key == object_key:
                    existing.asset_kind = asset_kind
                    existing.content_type = content_type or existing.content_type
                    existing.storage_bucket = storage_bucket or existing.storage_bucket
                    return deepcopy(existing)
            asset = JobAsset(
                job_id=job_id,
                storage_bucket=storage_bucket or self._jobs[job_id].storage_bucket,
                object_key=object_key,
                asset_kind=asset_kind,
                content_type=content_type,
            )
            assets.append(asset)
            return deepcopy(asset)

    def record_assets(self, job_id: str, items: list[dict[str, Any]]) -> list[JobAsset]:
        return [
            self.record_asset(
                job_id,
                item["object_key"],
                asset_kind=item["asset_kind"],
                storage_bucket=item.get("storage_bucket") or "",
                content_type=item.get("content_type"),
            )
            for item in items
        ]

    def list_assets(self, job_id: str) -> list[JobAsset]:
        with self._lock:
            return deepcopy(self._assets.get(job_id) or [])

    def log_hitl_decision(self, job_id: str, decision_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            self._hitl.setdefault(job_id, []).append(
                {
                    "id": uuid4().hex,
                    "job_id": job_id,
                    "decision_type": decision_type,
                    "payload": deepcopy(payload),
                    "created_at": _utcnow(),
                }
            )

    def save_glossary(self, job_id: str, glossary: dict[str, str]) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            self._glossary[job_id] = deepcopy(glossary)

    def ping(self) -> bool:
        return True
