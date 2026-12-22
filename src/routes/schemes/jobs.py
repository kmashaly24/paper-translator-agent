from typing import Any, Literal

from pydantic import BaseModel, Field


JobStatus = Literal[
    "created",
    "queued",
    "running",
    "awaiting_prerequisites",
    "awaiting_style",
    "completed",
    "failed",
]


class UploadUrlRequest(BaseModel):
    """Request a presigned URL so the client can upload a paper PDF."""

    filename: str = Field(
        default="paper.pdf",
        description="Original PDF filename. Used only for client bookkeeping.",
        examples=["attention-paper.pdf"],
    )
    content_type: str = Field(
        default="application/pdf",
        description="MIME type of the upload. Only application/pdf is accepted.",
        examples=["application/pdf"],
    )


class UploadUrlResponse(BaseModel):
    """Presigned upload target for a newly created translation job."""

    job_id: str = Field(description="Unique job identifier and LangGraph thread id.")
    upload_url: str = Field(
        description="Short-lived presigned PUT URL for jobs/{job_id}/source.pdf.",
    )
    key: str = Field(description="Object storage key where the PDF must be uploaded.")
    expires_in: int = Field(description="Presigned URL lifetime in seconds.")
    content_type: str = Field(
        description="Content-Type header the client must send with the PUT upload.",
    )


class StartJobRequest(BaseModel):
    """Start parsing and the HITL translation graph for an uploaded paper."""

    key: str | None = Field(
        default=None,
        description=(
            "Optional existing object key under jobs/{job_id}/. "
            "If omitted, the job's default source.pdf key is used."
        ),
        examples=["jobs/abc123/source.pdf"],
    )


class JobStateResponse(BaseModel):
    """Current pipeline stage, HITL payload, and progress for one job."""

    job_id: str = Field(description="Job identifier.")
    status: JobStatus = Field(
        description=(
            "High-level job status: created, running, awaiting_prerequisites, "
            "awaiting_style, completed, or failed."
        ),
    )
    stage: str = Field(description="Current graph or HITL stage name.")
    progress: float = Field(
        ge=0.0,
        le=1.0,
        description="Approximate completion ratio from 0.0 to 1.0.",
    )
    hitl: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Pending human-in-the-loop payload. For prerequisites this includes items; "
            "for style selection this includes variants. Null when no pause is active."
        ),
    )
    error: str | None = Field(
        default=None,
        description="Failure message if status is failed.",
    )
    output_key: str | None = Field(
        default=None,
        description="Storage key of the final translated PDF when the job is completed.",
    )
    storage_bucket: str | None = Field(
        default=None,
        description="Supabase Storage bucket that holds this job's objects.",
    )
    source_key: str | None = Field(
        default=None,
        description="Bucket object key of the uploaded source PDF.",
    )


class WorkerTaskStatus(BaseModel):
    task_name: str = Field(description="Celery task name.")
    idempotency_key: str = Field(description="Stable key used to prevent duplicate execution.")
    status: str = Field(description="queued, running, succeeded, or failed.")
    attempts: int = Field(description="How many times a worker claimed this task.")
    celery_task_id: str | None = Field(default=None, description="Celery task id if assigned.")
    error: str | None = Field(default=None, description="Last worker error if the task failed.")


class JobStatusResponse(JobStateResponse):
    worker_tasks: list[WorkerTaskStatus] = Field(
        default_factory=list,
        description="Background worker tasks recorded for this job.",
    )


class DownloadResponse(BaseModel):
    """Presigned download URL for the finished translated PDF."""

    job_id: str = Field(description="Job identifier.")
    download_url: str = Field(description="Short-lived presigned GET URL for output.pdf.")
    key: str = Field(description="Storage key of the translated PDF.")
    expires_in: int = Field(description="Presigned URL lifetime in seconds.")
