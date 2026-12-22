"""Phase 2 clean-code unit tests (job_sync, retry helpers, protocols, enums)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from helpers.config import Settings
from helpers.protocols import JobStoreProtocol, PdfParserProtocol, PdfRendererProtocol, TranslatorLLMProtocol
from helpers.retry import retry_async, retry_sync
from models.enums import JobStatusEnum, ResponseEnum, StorageEnum
from models.JobModel import JobStore
from services.job_sync import interrupt_payload, sync_job
from stores.storage.providers.S3StorageProvider import StorageClient
from stores.storage.StorageInterface import StorageProtocol
from tests.fakes import FakeLLM, FakePdfParser, FakePdfRenderer, FakeStorage


def test_retry_sync_and_async_backoff_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    sync_sleeps: list[float] = []
    monkeypatch.setattr("helpers.retry.time.sleep", sync_sleeps.append)

    calls = 0

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("transient")
        return "ok"

    assert retry_sync(flaky, attempts=4, retry_on=lambda e: isinstance(e, TimeoutError)) == "ok"
    assert sync_sleeps == [1.0, 2.0]

    sync_sleeps.clear()
    with pytest.raises(ValueError):
        retry_sync(
            lambda: (_ for _ in ()).throw(ValueError("permanent")),
            attempts=4,
            retry_on=lambda e: isinstance(e, TimeoutError),
        )
    assert sync_sleeps == []

    async_sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        async_sleeps.append(delay)

    monkeypatch.setattr("helpers.retry.asyncio.sleep", fake_sleep)

    async_calls = 0

    async def always_fails() -> str:
        nonlocal async_calls
        async_calls += 1
        raise TimeoutError("down")

    with pytest.raises(TimeoutError):
        asyncio.run(retry_async(always_fails, attempts=3, retry_on=lambda e: isinstance(e, TimeoutError)))
    assert async_calls == 3
    assert async_sleeps == [1.0, 2.0]  # No sleep after final attempt


def test_job_sync_api_and_worker_modes() -> None:
    store = JobStore()
    store.create("j1", "jobs/j1/source.pdf")

    task_interrupt = SimpleNamespace(value={"type": "prerequisites", "items": []})
    snapshot = SimpleNamespace(
        values={"stage": "extract_prerequisites", "progress": 0.35},
        interrupts=(),
        tasks=(SimpleNamespace(interrupts=(task_interrupt,)),),
    )
    runtime = SimpleNamespace(
        job_store=store,
        graph=SimpleNamespace(get_state=lambda cfg: snapshot),
    )

    assert interrupt_payload(snapshot, include_tasks=True) == {"type": "prerequisites", "items": []}
    assert interrupt_payload(snapshot, include_tasks=False) is None

    # API mode picks up task-nested interrupts.
    api_job = sync_job(runtime, "j1", mode="api")
    assert api_job.status == JobStatusEnum.AWAITING_PREREQUISITES
    assert api_job.progress == 0.4

    # API mode never overwrites failed status.
    store.update("j1", status=JobStatusEnum.FAILED, stage=JobStatusEnum.FAILED, error="boom", hitl=None)
    snapshot.tasks = ()
    failed_job = sync_job(runtime, "j1", mode="api")
    assert failed_job.status == JobStatusEnum.FAILED
    assert failed_job.error == "boom"

    # Worker mode syncs direct interrupts and completion.
    top_interrupt = SimpleNamespace(value={"type": "style", "variants": []})
    snapshot.interrupts = (top_interrupt,)
    worker_job = sync_job(runtime, "j1", mode="worker")
    assert worker_job.status == JobStatusEnum.AWAITING_STYLE
    assert worker_job.progress == 0.6


def test_protocols_and_enums_structural_conformance() -> None:
    settings = Settings(
        _env_file=None,
        supabase_storage_endpoint="https://storage.test",
        supabase_storage_bucket="translator",
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    storage = FakeStorage()
    assert isinstance(StorageClient(settings, client=object()), StorageProtocol)
    assert isinstance(storage, StorageProtocol)
    assert isinstance(JobStore(), JobStoreProtocol)
    assert isinstance(FakeLLM(), TranslatorLLMProtocol)
    assert isinstance(FakePdfParser(storage), PdfParserProtocol)
    assert isinstance(FakePdfRenderer(), PdfRendererProtocol)

    assert JobStatusEnum.RUNNING == "running"
    assert ResponseEnum.JOB_NOT_FOUND == "Job not found"
    assert StorageEnum.OUTPUT_PDF == "output_pdf"
