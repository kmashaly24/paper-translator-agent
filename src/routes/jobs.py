from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from langsmith import traceable

from helpers.runtime import Runtime
from graph.builder import thread_config
from routes.schemes.hitl import PrerequisiteResumeRequest, StyleResumeRequest
from routes.schemes.jobs import (
    DownloadResponse,
    JobStateResponse,
    JobStatusResponse,
    StartJobRequest,
    UploadUrlRequest,
    UploadUrlResponse,
    WorkerTaskStatus,
)
from models.assets import record_hitl_decision, record_storage_asset
from stores.storage.providers.S3StorageProvider import JOB_ID_RE, StorageError
from tasks.pipeline import run_resume_prerequisites, run_resume_style, run_start_job

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/jobs", tags=["jobs"])


def _runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def _snapshot(runtime: Runtime, job_id: str):
    return runtime.graph.get_state(thread_config(job_id))


def _interrupt_payload(snapshot: Any) -> dict[str, Any] | None:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        tasks = getattr(snapshot, "tasks", None) or ()
        for task in tasks:
            task_interrupts = getattr(task, "interrupts", None) or ()
            if task_interrupts:
                interrupts = task_interrupts
                break
    if not interrupts:
        return None
    value = getattr(interrupts[0], "value", interrupts[0])
    return value if isinstance(value, dict) else {"value": value}


def _update_if_changed(runtime: Runtime, job: Any, **fields: Any) -> Any:
    changed = {key: value for key, value in fields.items() if getattr(job, key, None) != value}
    if not changed:
        return job
    return runtime.job_store.update(job.job_id, **changed)


def sync_job_from_graph(runtime: Runtime, job_id: str) -> JobStateResponse:
    job = _require_job(runtime, job_id)

    snapshot = _snapshot(runtime, job_id)
    values = snapshot.values or {}
    payload = _interrupt_payload(snapshot)
    if not payload and job.hitl:
        payload = job.hitl

    if payload and job.status not in {"completed", "failed"}:
        hitl_type = payload.get("type")
        status = "awaiting_prerequisites" if hitl_type == "prerequisites" else "awaiting_style"
        stage = status
        progress = 0.4 if hitl_type == "prerequisites" else 0.6
        job = _update_if_changed(
            runtime,
            job,
            status=status,
            stage=stage,
            progress=progress,
            hitl=payload,
            error=None,
        )
    elif values.get("output_key") or values.get("stage") == "completed":
        job = _update_if_changed(
            runtime,
            job,
            status="completed",
            stage="completed",
            progress=1.0,
            output_key=values.get("output_key") or job.output_key,
            hitl=None,
            error=None,
        )
    elif job.status == "failed":
        pass
    elif values:
        job = _update_if_changed(
            runtime,
            job,
            status="running",
            stage=values.get("stage") or job.stage,
            progress=float(values.get("progress") or job.progress),
            hitl=None,
        )

    return _job_state(job)


def _job_state(job: Any) -> JobStateResponse:
    return JobStateResponse(
        job_id=job.job_id,
        status=job.status,
        stage=job.stage,
        progress=job.progress,
        hitl=job.hitl,
        error=job.error,
        output_key=job.output_key,
        storage_bucket=job.storage_bucket or None,
        source_key=job.source_key or None,
    )


def _require_job(runtime: Runtime, job_id: str):
    if not JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=404, detail="Job not found")
    job = runtime.job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _enqueue_or_rollback(runtime: Runtime, job_before: Any, enqueue) -> None:
    try:
        enqueue()
    except Exception:
        if runtime.settings.celery_task_always_eager:
            raise
        logger.exception("Failed to enqueue task for job %s", job_before.job_id)
        try:
            runtime.job_store.update(
                job_before.job_id,
                status=job_before.status,
                stage=job_before.stage,
                progress=job_before.progress,
                hitl=job_before.hitl,
                error=job_before.error,
            )
        except Exception:
            logger.exception("Failed to roll back job %s after enqueue error", job_before.job_id)
        raise HTTPException(status_code=503, detail="Task queue unavailable")


def _validate_job_key(runtime: Runtime, job_id: str, key: str) -> str:
    validator = getattr(runtime.storage, "validate_key", None)
    if validator is not None:
        try:
            return validator(key, job_id=job_id)
        except (StorageError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not key.startswith(f"jobs/{job_id}/"):
        raise HTTPException(status_code=400, detail="Storage key must stay under this job prefix")
    return key


@router.post("/upload-url", response_model=UploadUrlResponse)
@traceable(name="api_create_upload_url", run_type="chain")
def create_upload_url(payload: UploadUrlRequest, request: Request) -> UploadUrlResponse:
    runtime = _runtime(request)
    if payload.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only application/pdf uploads are supported")

    job_id = uuid4().hex
    key = runtime.storage.job_key(job_id, "source.pdf")
    runtime.job_store.create(
        job_id,
        source_key=key,
        storage_bucket=getattr(runtime.storage, "bucket", "") or runtime.settings.supabase_storage_bucket,
    )
    record_storage_asset(
        runtime,
        job_id,
        key,
        asset_kind="source_pdf",
        content_type=payload.content_type,
    )
    try:
        upload_url = runtime.storage.generate_presigned_url(
            key,
            method="put_object",
            content_type=payload.content_type,
        )
    except StorageError:
        logger.exception("Failed to generate presigned upload URL for job %s", job_id)
        runtime.job_store.update(job_id, status="failed", error="Storage service unavailable")
        raise HTTPException(status_code=502, detail="Storage service unavailable")

    return UploadUrlResponse(
        job_id=job_id,
        upload_url=upload_url,
        key=key,
        expires_in=runtime.settings.storage_presign_expires_seconds,
        content_type=payload.content_type,
    )


@router.post("/{job_id}/start", response_model=JobStateResponse)
@traceable(name="api_start_job", run_type="chain")
def start_job(job_id: str, request: Request, payload: StartJobRequest | None = None) -> JobStateResponse:
    runtime = _runtime(request)
    job = _require_job(runtime, job_id)
    if job.status not in {"created", "failed"}:
        raise HTTPException(status_code=409, detail=f"Job cannot start from status '{job.status}'")

    source_key = (payload.key if payload and payload.key else None) or job.source_key
    source_key = _validate_job_key(runtime, job_id, source_key)
    try:
        size_getter = getattr(runtime.storage, "get_object_size", None)
        if size_getter is not None:
            size = size_getter(source_key)
            exists = size is not None
        else:
            size = None
            exists = runtime.storage.exists(source_key)
    except StorageError:
        logger.exception("Failed to inspect source PDF for job %s", job_id)
        raise HTTPException(status_code=502, detail="Storage service unavailable")
    if not exists:
        raise HTTPException(status_code=400, detail="Source PDF was not found in storage")
    if size is not None and size > runtime.settings.storage_max_upload_bytes:
        raise HTTPException(status_code=400, detail="Source PDF exceeds maximum allowed upload size")

    if job.status == "failed":
        task_store = getattr(request.app.state, "task_store", None)
        resetter = getattr(task_store, "reset_for_job", None)
        if resetter is not None:
            resetter(job_id)

    runtime.job_store.update(
        job_id,
        status="queued",
        stage="queued",
        source_key=source_key,
        error=None,
        hitl=None,
        progress=0.05,
    )
    _enqueue_or_rollback(runtime, job, lambda: run_start_job.delay(job_id, source_key))
    if runtime.settings.celery_task_always_eager:
        return sync_job_from_graph(runtime, job_id)
    job = runtime.job_store.get(job_id)
    assert job is not None
    return _job_state(job)


@router.get("/{job_id}/state", response_model=JobStateResponse)
def get_job_state(job_id: str, request: Request) -> JobStateResponse:
    runtime = _runtime(request)
    _require_job(runtime, job_id)
    return sync_job_from_graph(runtime, job_id)


@router.get("/{job_id}/status", response_model=JobStatusResponse)
def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    runtime = _runtime(request)
    _require_job(runtime, job_id)
    state = sync_job_from_graph(runtime, job_id)
    task_store = getattr(request.app.state, "task_store", None)
    tasks = task_store.list_for_job(job_id) if task_store is not None else []
    return JobStatusResponse(
        **state.model_dump(),
        worker_tasks=[
            WorkerTaskStatus(
                task_name=item.task_name,
                idempotency_key=item.idempotency_key,
                status=item.status,
                attempts=item.attempts,
                celery_task_id=item.celery_task_id,
                error=item.error,
            )
            for item in tasks
        ],
    )


@router.post("/{job_id}/resume/prerequisites", response_model=JobStateResponse)
@traceable(name="api_resume_prerequisites", run_type="chain")
def resume_prerequisites(
    job_id: str,
    payload: PrerequisiteResumeRequest,
    request: Request,
) -> JobStateResponse:
    runtime = _runtime(request)
    job = _require_job(runtime, job_id)
    hitl = job.hitl or _interrupt_payload(_snapshot(runtime, job_id))
    if job.status != "awaiting_prerequisites" or not hitl or hitl.get("type") != "prerequisites":
        raise HTTPException(status_code=409, detail="Job is not waiting for prerequisite review")

    record_hitl_decision(runtime, job_id, "prerequisites", payload.model_dump())
    runtime.job_store.update(job_id, status="queued", stage="prerequisites_reviewed", hitl=None)
    _enqueue_or_rollback(runtime, job, lambda: run_resume_prerequisites.delay(job_id, payload.model_dump()))
    if runtime.settings.celery_task_always_eager:
        return sync_job_from_graph(runtime, job_id)
    job = runtime.job_store.get(job_id)
    assert job is not None
    return _job_state(job)


@router.post("/{job_id}/resume/style", response_model=JobStateResponse)
@traceable(name="api_resume_style", run_type="chain")
def resume_style(job_id: str, payload: StyleResumeRequest, request: Request) -> JobStateResponse:
    runtime = _runtime(request)
    job = _require_job(runtime, job_id)
    hitl = job.hitl or _interrupt_payload(_snapshot(runtime, job_id))
    if job.status != "awaiting_style" or not hitl or hitl.get("type") != "style":
        raise HTTPException(status_code=409, detail="Job is not waiting for style selection")

    valid_ids = {item["id"] for item in hitl.get("variants") or []}
    if payload.style_id not in valid_ids:
        raise HTTPException(status_code=400, detail="Unknown style_id")

    record_hitl_decision(runtime, job_id, "style", payload.model_dump())
    runtime.job_store.update(job_id, status="queued", stage="style_selected", hitl=None)
    _enqueue_or_rollback(runtime, job, lambda: run_resume_style.delay(job_id, payload.model_dump()))
    if runtime.settings.celery_task_always_eager:
        return sync_job_from_graph(runtime, job_id)
    job = runtime.job_store.get(job_id)
    assert job is not None
    return _job_state(job)


@router.get("/{job_id}/download", response_model=DownloadResponse)
def download_result(job_id: str, request: Request) -> DownloadResponse:
    runtime = _runtime(request)
    job = _require_job(runtime, job_id)
    state = sync_job_from_graph(runtime, job_id)
    if state.status != "completed" or not state.output_key:
        raise HTTPException(status_code=409, detail="Translated PDF is not ready")
    try:
        url = runtime.storage.generate_presigned_url(state.output_key, method="get_object")
    except StorageError:
        logger.exception("Failed to generate presigned download URL for job %s", job_id)
        raise HTTPException(status_code=502, detail="Storage service unavailable")
    return DownloadResponse(
        job_id=job.job_id,
        download_url=url,
        key=state.output_key,
        expires_in=runtime.settings.storage_presign_expires_seconds,
    )
