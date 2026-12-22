"""Shared LangGraph checkpoint -> job-store synchronization."""

from __future__ import annotations

from typing import Any, Literal

from graph.builder import thread_config
from graph.progress import (
    PROGRESS_AWAITING_PREREQUISITES,
    PROGRESS_AWAITING_STYLE,
    PROGRESS_COMPLETED,
)
from helpers.runtime import Runtime
from models.enums import JobStatusEnum


def interrupt_payload(snapshot: Any, *, include_tasks: bool = True) -> dict[str, Any] | None:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts and include_tasks:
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


def sync_job(
    runtime: Runtime,
    job_id: str,
    *,
    mode: Literal["api", "worker"] = "api",
    job: Any | None = None,
) -> Any | None:
    """Reconcile job-store metadata with the latest LangGraph checkpoint.

    - ``mode="api"`` inspects ``task.interrupts``, falls back to persisted ``job.hitl``,
      guards terminal ``completed``/``failed`` states, and skips no-op writes.
    - ``mode="worker"`` mirrors post-invoke graph state directly after a worker step.
    """
    assert runtime.graph is not None
    snapshot = runtime.graph.get_state(thread_config(job_id))
    values = snapshot.values or {}

    if mode == "worker":
        payload = interrupt_payload(snapshot, include_tasks=False)
        if payload:
            hitl_type = payload.get("type")
            status = (
                JobStatusEnum.AWAITING_PREREQUISITES
                if hitl_type == "prerequisites"
                else JobStatusEnum.AWAITING_STYLE
            )
            progress = (
                PROGRESS_AWAITING_PREREQUISITES
                if hitl_type == "prerequisites"
                else PROGRESS_AWAITING_STYLE
            )
            runtime.job_store.update(
                job_id,
                status=status,
                stage=status,
                progress=progress,
                hitl=payload,
                error=None,
            )
        elif values.get("output_key") or values.get("stage") == JobStatusEnum.COMPLETED:
            runtime.job_store.update(
                job_id,
                status=JobStatusEnum.COMPLETED,
                stage=JobStatusEnum.COMPLETED,
                progress=PROGRESS_COMPLETED,
                output_key=values.get("output_key"),
                hitl=None,
                error=None,
            )
        return runtime.job_store.get(job_id)

    current = job if job is not None else runtime.job_store.get(job_id)
    if current is None:
        return None

    payload = interrupt_payload(snapshot, include_tasks=True)
    if not payload and current.hitl:
        payload = current.hitl

    if payload and current.status not in {JobStatusEnum.COMPLETED, JobStatusEnum.FAILED}:
        hitl_type = payload.get("type")
        status = (
            JobStatusEnum.AWAITING_PREREQUISITES
            if hitl_type == "prerequisites"
            else JobStatusEnum.AWAITING_STYLE
        )
        progress = (
            PROGRESS_AWAITING_PREREQUISITES
            if hitl_type == "prerequisites"
            else PROGRESS_AWAITING_STYLE
        )
        current = _update_if_changed(
            runtime,
            current,
            status=status,
            stage=status,
            progress=progress,
            hitl=payload,
            error=None,
        )
    elif values.get("output_key") or values.get("stage") == JobStatusEnum.COMPLETED:
        current = _update_if_changed(
            runtime,
            current,
            status=JobStatusEnum.COMPLETED,
            stage=JobStatusEnum.COMPLETED,
            progress=PROGRESS_COMPLETED,
            output_key=values.get("output_key") or current.output_key,
            hitl=None,
            error=None,
        )
    elif current.status == JobStatusEnum.FAILED:
        pass
    elif values:
        current = _update_if_changed(
            runtime,
            current,
            status=JobStatusEnum.RUNNING,
            stage=values.get("stage") or current.stage,
            progress=float(values.get("progress") or current.progress),
            hitl=None,
        )
    return current
