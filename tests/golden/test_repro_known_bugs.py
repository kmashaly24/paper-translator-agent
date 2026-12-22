"""Reproductions of latent bugs found by the audit.

These are ``xfail(strict=True)``: they document current (buggy) behaviour and
must start passing once the corresponding fix lands in Phase 1, at which point
the xfail marker is removed.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from helpers.async_utils import run_async
from helpers.config import Settings
from models.SupabaseJobModel import SupabaseJobStore
from stores.llm.providers.GeminiProvider import GeminiProvider


def _settings(**overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test",
        job_store_backend="memory",
        checkpointer_backend="memory",
        **overrides,
    )


@pytest.mark.xfail(strict=True, reason="B-04/R-06: Gemini semaphore is bound to the first event loop")
def test_semaphore_survives_multiple_event_loops() -> None:
    """Each pipeline call uses run_async -> asyncio.run (a new loop). The cached
    semaphore binds to the first loop that had to wait on it, so the next job
    with contention fails with 'bound to a different event loop'."""

    class FakeAioModels:
        async def generate_content(self, **kwargs: Any):
            await asyncio.sleep(0.01)

            class Response:
                text = "ok"

            return Response()

    class FakeClient:
        class aio:  # noqa: N801 - mimics google-genai client shape
            models = FakeAioModels()

    provider = GeminiProvider(_settings(gemini_max_concurrency=1, gemini_max_retries=1), client=FakeClient())

    async def burst() -> list[str]:
        return await asyncio.gather(*[provider.generate_text_async(f"p{i}") for i in range(3)])

    assert run_async(burst()) == ["ok", "ok", "ok"]  # job 1: binds semaphore to loop 1
    assert run_async(burst()) == ["ok", "ok", "ok"]  # job 2: new loop -> currently raises


class _RacyRestClient:
    """Fake PostgREST: a concurrent worker write lands between the API's GET and PATCH."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.row = dict(row)
        self.on_next_get = None

    def request(self, method: str, table: str, *, params=None, json=None, prefer=None):
        assert table == "jobs"
        if method == "GET":
            snapshot = [dict(self.row)]
            if self.on_next_get is not None:
                callback, self.on_next_get = self.on_next_get, None
                callback()
            return snapshot
        if method == "PATCH":
            self.row.update(json)
            return [dict(self.row)]
        raise AssertionError(method)


@pytest.mark.xfail(strict=True, reason="B-03/R-04: whole-row PATCH erases a concurrent 'failed' status")
def test_concurrent_failure_is_not_overwritten_by_progress_update() -> None:
    client = _RacyRestClient(
        {
            "job_id": "job1",
            "status": "running",
            "stage": "translate_and_enrich",
            "progress": 0.7,
            "storage_bucket": "b",
            "source_key": "jobs/job1/source.pdf",
            "error": None,
            "hitl": None,
            "cache": {},
        }
    )
    store = SupabaseJobStore(_settings(), client=client)

    def worker_fails() -> None:
        client.row.update({"status": "failed", "stage": "failed", "error": "boom"})

    client.on_next_get = worker_fails
    # API-side poll writes progress (as sync_job_from_graph does) while the worker fails.
    store.update("job1", progress=0.8, stage="translate_and_enrich")

    assert client.row["status"] == "failed"
    assert client.row["error"] == "boom"
