from __future__ import annotations

from typing import Any


def record_storage_asset(
    runtime: Any,
    job_id: str,
    object_key: str,
    *,
    asset_kind: str,
    content_type: str | None = None,
) -> None:
    """Persist the bucket/object key that belongs to a job."""
    recorder = getattr(runtime.job_store, "record_asset", None)
    if recorder is None:
        return
    recorder(
        job_id,
        object_key,
        asset_kind=asset_kind,
        storage_bucket=getattr(runtime.storage, "bucket", "") or runtime.settings.supabase_storage_bucket,
        content_type=content_type,
    )


def record_hitl_decision(runtime: Any, job_id: str, decision_type: str, payload: dict[str, Any]) -> None:
    logger = getattr(runtime.job_store, "log_hitl_decision", None)
    if logger is None:
        return
    logger(job_id, decision_type, payload)


def save_glossary(runtime: Any, job_id: str, glossary: dict[str, str]) -> None:
    saver = getattr(runtime.job_store, "save_glossary", None)
    if saver is None:
        return
    saver(job_id, glossary)
