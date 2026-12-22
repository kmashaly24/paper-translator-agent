from __future__ import annotations

import logging
from typing import Any

import httpx
from langgraph.types import Command
from pydantic import ValidationError

from celery_app import celery_app
from graph.builder import thread_config
from stores.storage.providers.S3StorageProvider import StorageError
from tasks.runtime import get_task_store, get_worker_runtime

logger = logging.getLogger(__name__)

_PERMANENT_ERRORS = (ValueError, KeyError, TypeError, PermissionError, ValidationError)
_TRANSIENT_ERRORS = (StorageError, httpx.HTTPError, TimeoutError, ConnectionError, OSError)
_SAFE_USER_ERROR_PREFIXES = (
    "Uploaded file is not a valid PDF",
    "Unknown style_id:",
)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, _PERMANENT_ERRORS):
        return False
    if isinstance(exc, _TRANSIENT_ERRORS):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if any(code in msg for code in ("(400)", "(401)", "(403)", "(404)", "is required")):
            return False
        return True
    return False


def _safe_error_message(task_name: str, exc: Exception) -> str:
    if isinstance(exc, ValueError):
        text = str(exc)
        if text.startswith(_SAFE_USER_ERROR_PREFIXES):
            return text
    return f"Pipeline task {task_name} failed"


def _sync_job_after_graph(runtime, job_id: str) -> dict[str, Any]:
    snapshot = runtime.graph.get_state(thread_config(job_id))
    values = snapshot.values or {}
    interrupts = getattr(snapshot, "interrupts", None) or ()
    payload = None
    if interrupts:
        value = getattr(interrupts[0], "value", interrupts[0])
        payload = value if isinstance(value, dict) else {"value": value}

    if payload:
        hitl_type = payload.get("type")
        status = "awaiting_prerequisites" if hitl_type == "prerequisites" else "awaiting_style"
        runtime.job_store.update(
            job_id,
            status=status,
            stage=status,
            progress=0.4 if hitl_type == "prerequisites" else 0.6,
            hitl=payload,
            error=None,
        )
    elif values.get("output_key") or values.get("stage") == "completed":
        runtime.job_store.update(
            job_id,
            status="completed",
            stage="completed",
            progress=1.0,
            output_key=values.get("output_key"),
            hitl=None,
            error=None,
        )
    job = runtime.job_store.get(job_id)
    return job.to_dict() if job else {"job_id": job_id}


def _run_idempotent(task, *, job_id: str, task_name: str, idempotency_key: str, work):
    store = get_task_store()
    record, skip = store.claim(
        job_id=job_id,
        task_name=task_name,
        idempotency_key=idempotency_key,
        celery_task_id=getattr(task.request, "id", None),
    )
    if skip:
        return {"skipped": True, "idempotency_key": idempotency_key, "task": record.to_dict()}

    runtime = get_worker_runtime()
    try:
        result = work(runtime)
        store.mark_succeeded(idempotency_key, result=result)
        return result
    except Exception as exc:  # noqa: BLE001
        retries = int(getattr(task.request, "retries", 0) or 0)
        max_retries = int(getattr(task, "max_retries", 0) or 0)
        safe_error = _safe_error_message(task_name, exc)
        logger.exception(
            "Worker task %s failed for job %s (attempt %s/%s)",
            task_name,
            job_id,
            retries + 1,
            max_retries + 1,
        )
        store.mark_failed(idempotency_key, safe_error)
        if _is_transient_error(exc) and retries < max_retries:
            raise task.retry(exc=exc, countdown=min(2**retries, 30))
        runtime.job_store.update(
            job_id,
            status="failed",
            stage="failed",
            error=safe_error,
            hitl=None,
        )
        raise


@celery_app.task(
    bind=True,
    name="pipeline.run_start_job",
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=3,
)
def run_start_job(self, job_id: str, source_key: str) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(
            job_id,
            status="running",
            stage="starting",
            source_key=source_key,
            error=None,
            hitl=None,
            progress=0.05,
        )
        runtime.graph.invoke(
            {
                "job_id": job_id,
                "source_key": source_key,
                "stage": "starting",
                "progress": 0.05,
            },
            thread_config(job_id),
        )
        return _sync_job_after_graph(runtime, job_id)

    return _run_idempotent(
        self,
        job_id=job_id,
        task_name="pipeline.run_start_job",
        idempotency_key=f"{job_id}:start",
        work=work,
    )


@celery_app.task(
    bind=True,
    name="pipeline.run_resume_prerequisites",
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=3,
)
def run_resume_prerequisites(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(job_id, status="running", stage="prerequisites_reviewed", hitl=None)
        runtime.graph.invoke(Command(resume=payload), thread_config(job_id))
        return _sync_job_after_graph(runtime, job_id)

    return _run_idempotent(
        self,
        job_id=job_id,
        task_name="pipeline.run_resume_prerequisites",
        idempotency_key=f"{job_id}:resume_prerequisites",
        work=work,
    )


@celery_app.task(
    bind=True,
    name="pipeline.run_resume_style",
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=3,
)
def run_resume_style(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(job_id, status="running", stage="style_selected", hitl=None)
        runtime.graph.invoke(Command(resume=payload), thread_config(job_id))
        return _sync_job_after_graph(runtime, job_id)

    return _run_idempotent(
        self,
        job_id=job_id,
        task_name="pipeline.run_resume_style",
        idempotency_key=f"{job_id}:resume_style",
        work=work,
    )
