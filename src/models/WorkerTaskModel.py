from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

from helpers.config import Settings
from models.JobModel import _utcnow
from models.BaseDataModel import SupabaseRestClient, SupabaseRestError


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _is_active_running(record: "WorkerTaskRecord", now: datetime, lease_seconds: int) -> bool:
    if record.status != "running":
        return False
    ref = _parse_iso(record.updated_at) or _parse_iso(record.started_at)
    if ref is None:
        return True
    return (now - ref).total_seconds() < lease_seconds


@dataclass
class WorkerTaskRecord:
    id: str
    job_id: str
    task_name: str
    idempotency_key: str
    status: str = "queued"
    celery_task_id: str | None = None
    attempts: int = 0
    error: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "task_name": self.task_name,
            "idempotency_key": self.idempotency_key,
            "status": self.status,
            "celery_task_id": self.celery_task_id,
            "attempts": self.attempts,
            "error": self.error,
            "result": deepcopy(self.result),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class MemoryWorkerTaskStore:
    def __init__(self, lease_seconds: int = 1800) -> None:
        self._tasks: dict[str, WorkerTaskRecord] = {}
        self._lock = Lock()
        self.lease_seconds = max(1, lease_seconds)

    def get_by_key(self, idempotency_key: str) -> WorkerTaskRecord | None:
        with self._lock:
            record = self._tasks.get(idempotency_key)
            return deepcopy(record) if record else None

    def list_for_job(self, job_id: str) -> list[WorkerTaskRecord]:
        with self._lock:
            rows = [deepcopy(item) for item in self._tasks.values() if item.job_id == job_id]
        rows.sort(key=lambda item: item.created_at)
        return rows

    def claim(
        self,
        *,
        job_id: str,
        task_name: str,
        idempotency_key: str,
        celery_task_id: str | None = None,
    ) -> tuple[WorkerTaskRecord, bool]:
        with self._lock:
            now_dt = datetime.now(timezone.utc)
            now = now_dt.isoformat()
            existing = self._tasks.get(idempotency_key)
            if existing and (
                existing.status == "succeeded"
                or _is_active_running(existing, now_dt, self.lease_seconds)
            ):
                return deepcopy(existing), True
            if existing is None:
                existing = WorkerTaskRecord(
                    id=uuid4().hex,
                    job_id=job_id,
                    task_name=task_name,
                    idempotency_key=idempotency_key,
                )
                self._tasks[idempotency_key] = existing
            existing.status = "running"
            existing.celery_task_id = celery_task_id or existing.celery_task_id
            existing.attempts += 1
            existing.started_at = existing.started_at or now
            existing.updated_at = now
            existing.error = None
            return deepcopy(existing), False

    def reset_for_job(self, job_id: str) -> None:
        with self._lock:
            stale = [key for key, item in self._tasks.items() if item.job_id == job_id]
            for key in stale:
                self._tasks.pop(key, None)

    def mark_succeeded(self, idempotency_key: str, result: dict[str, Any] | None = None) -> None:
        self._finish(idempotency_key, "succeeded", result=result, error=None)

    def mark_failed(self, idempotency_key: str, error: str) -> None:
        self._finish(idempotency_key, "failed", result=None, error=error)

    def ping(self) -> bool:
        return True

    def _finish(
        self,
        idempotency_key: str,
        status: str,
        *,
        result: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        with self._lock:
            record = self._tasks.get(idempotency_key)
            if record is None:
                return
            record.status = status
            record.result = deepcopy(result)
            record.error = error
            record.finished_at = _utcnow()
            record.updated_at = record.finished_at


class SupabaseWorkerTaskStore:
    def __init__(self, settings: Settings, client: SupabaseRestClient | None = None) -> None:
        self.client = client or SupabaseRestClient(settings)
        self.lease_seconds = max(1, getattr(settings, "worker_task_lease_seconds", 1800))

    def get_by_key(self, idempotency_key: str) -> WorkerTaskRecord | None:
        rows = self.client.request(
            "GET",
            "worker_tasks",
            params={"idempotency_key": f"eq.{idempotency_key}", "select": "*"},
        )
        if not rows:
            return None
        return self._from_row(rows[0])

    def list_for_job(self, job_id: str) -> list[WorkerTaskRecord]:
        rows = self.client.request(
            "GET",
            "worker_tasks",
            params={"job_id": f"eq.{job_id}", "select": "*", "order": "created_at.asc"},
        )
        return [self._from_row(row) for row in rows or []]

    def claim(
        self,
        *,
        job_id: str,
        task_name: str,
        idempotency_key: str,
        celery_task_id: str | None = None,
    ) -> tuple[WorkerTaskRecord, bool]:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        stale_before = (now_dt - timedelta(seconds=self.lease_seconds)).isoformat()
        existing = self.get_by_key(idempotency_key)
        if existing and (
            existing.status == "succeeded"
            or _is_active_running(existing, now_dt, self.lease_seconds)
        ):
            return existing, True
        if existing is None:
            payload = {
                "job_id": job_id,
                "task_name": task_name,
                "idempotency_key": idempotency_key,
                "status": "running",
                "celery_task_id": celery_task_id,
                "attempts": 1,
                "started_at": now,
                "updated_at": now,
            }
            try:
                rows = self.client.request(
                    "POST",
                    "worker_tasks",
                    json=payload,
                    prefer="return=representation",
                )
                return self._from_row(rows[0]), False
            except SupabaseRestError:
                existing = self.get_by_key(idempotency_key)
                if existing is None:
                    raise
                if existing.status == "succeeded" or _is_active_running(
                    existing, now_dt, self.lease_seconds
                ):
                    return existing, True
        assert existing is not None
        rows = self.client.request(
            "PATCH",
            "worker_tasks",
            params={
                "idempotency_key": f"eq.{idempotency_key}",
                "or": (
                    f"(status.eq.failed,status.eq.queued,"
                    f"and(status.eq.running,updated_at.lt.{stale_before}))"
                ),
            },
            json={
                "status": "running",
                "celery_task_id": celery_task_id or existing.celery_task_id,
                "attempts": existing.attempts + 1,
                "started_at": existing.started_at or now,
                "updated_at": now,
                "error": None,
            },
            prefer="return=representation",
        )
        if not rows:
            latest = self.get_by_key(idempotency_key) or existing
            return latest, True
        return self._from_row(rows[0]), False

    def reset_for_job(self, job_id: str) -> None:
        self.client.request(
            "DELETE",
            "worker_tasks",
            params={"job_id": f"eq.{job_id}"},
        )

    def mark_succeeded(self, idempotency_key: str, result: dict[str, Any] | None = None) -> None:
        now = _utcnow()
        self.client.request(
            "PATCH",
            "worker_tasks",
            params={"idempotency_key": f"eq.{idempotency_key}"},
            json={
                "status": "succeeded",
                "result": result,
                "error": None,
                "finished_at": now,
                "updated_at": now,
            },
        )

    def mark_failed(self, idempotency_key: str, error: str) -> None:
        now = _utcnow()
        self.client.request(
            "PATCH",
            "worker_tasks",
            params={"idempotency_key": f"eq.{idempotency_key}"},
            json={
                "status": "failed",
                "error": error,
                "finished_at": now,
                "updated_at": now,
            },
        )

    def ping(self) -> bool:
        self.client.request("GET", "worker_tasks", params={"select": "id", "limit": "1"})
        return True

    @staticmethod
    def _from_row(row: dict[str, Any]) -> WorkerTaskRecord:
        return WorkerTaskRecord(
            id=str(row.get("id") or uuid4().hex),
            job_id=row["job_id"],
            task_name=row["task_name"],
            idempotency_key=row["idempotency_key"],
            status=row.get("status") or "queued",
            celery_task_id=row.get("celery_task_id"),
            attempts=int(row.get("attempts") or 0),
            error=row.get("error"),
            result=row.get("result"),
            created_at=row.get("created_at") or _utcnow(),
            updated_at=row.get("updated_at") or _utcnow(),
            started_at=row.get("started_at"),
            finished_at=row.get("finished_at"),
        )


def build_worker_task_store(settings: Settings):
    if (settings.job_store_backend or "memory").strip().lower() == "supabase":
        return SupabaseWorkerTaskStore(settings)
    return MemoryWorkerTaskStore(lease_seconds=getattr(settings, "worker_task_lease_seconds", 1800))
