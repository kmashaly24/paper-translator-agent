from __future__ import annotations

import logging
from typing import Any

import httpx
from langgraph.types import Command
from pydantic import ValidationError

from celery_app import celery_app
from graph.builder import thread_config
from graph.progress import PROGRESS_QUEUED
from helpers.logging import bind_job_id
from models.enums import JobStatusEnum
from services.job_sync import sync_job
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


def _pipeline_task(name: str):
    return celery_app.task(
        bind=True,
        name=name,
        acks_late=True,
        reject_on_worker_lost=True,
        max_retries=3,
    )


def _sync_job_after_graph(runtime, job_id: str) -> dict[str, Any]:
    job = sync_job(runtime, job_id, mode="worker")
    return job.to_dict() if job else {"job_id": job_id}


def _run_idempotent(task, *, job_id: str, task_name: str, idempotency_key: str, work):
    with bind_job_id(job_id):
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
                raise task.retry(exc=exc, countdown=min(2**retries, 30)) from exc
            runtime.job_store.update(
                job_id,
                status=JobStatusEnum.FAILED,
                stage=JobStatusEnum.FAILED,
                error=safe_error,
                hitl=None,
            )
            raise


@_pipeline_task("pipeline.run_start_job")
def run_start_job(self, job_id: str, source_key: str) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(
            job_id,
            status=JobStatusEnum.RUNNING,
            stage="starting",
            source_key=source_key,
            error=None,
            hitl=None,
            progress=PROGRESS_QUEUED,
        )
        runtime.graph.invoke(
            {
                "job_id": job_id,
                "source_key": source_key,
                "stage": "starting",
                "progress": PROGRESS_QUEUED,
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


@_pipeline_task("pipeline.run_resume_prerequisites")
def run_resume_prerequisites(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(
            job_id, status=JobStatusEnum.RUNNING, stage="prerequisites_reviewed", hitl=None
        )
        runtime.graph.invoke(Command(resume=payload), thread_config(job_id))
        return _sync_job_after_graph(runtime, job_id)

    return _run_idempotent(
        self,
        job_id=job_id,
        task_name="pipeline.run_resume_prerequisites",
        idempotency_key=f"{job_id}:resume_prerequisites",
        work=work,
    )


@_pipeline_task("pipeline.run_resume_style")
def run_resume_style(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    def work(runtime):
        runtime.job_store.update(
            job_id, status=JobStatusEnum.RUNNING, stage="style_selected", hitl=None
        )
        runtime.graph.invoke(Command(resume=payload), thread_config(job_id))
        return _sync_job_after_graph(runtime, job_id)

    return _run_idempotent(
        self,
        job_id=job_id,
        task_name="pipeline.run_resume_style",
        idempotency_key=f"{job_id}:resume_style",
        work=work,
    )
