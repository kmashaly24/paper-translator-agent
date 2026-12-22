"""Regression tests promoted from the Phase 0 bug reproductions (now fixed in Phase 1)."""

from __future__ import annotations

import asyncio
from typing import Any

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


def test_semaphore_survives_multiple_event_loops() -> None:
    """B-04/R-06: GeminiProvider caches semaphores per event loop so consecutive
    run_async() calls in the same worker never fail with 'bound to a different event loop'."""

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

    assert run_async(burst()) == ["ok", "ok", "ok"]
    assert run_async(burst()) == ["ok", "ok", "ok"]


class _RecordingRestClient:
    """Fake PostgREST client that verifies partial PATCH without a prior GET."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.row = dict(row)
        self.methods: list[str] = []
        self.last_patch: dict[str, Any] | None = None

    def request(self, method: str, table: str, *, params=None, json=None, prefer=None):
        assert table == "jobs"
        self.methods.append(method)
        if method == "GET":
            return [dict(self.row)]
        if method == "PATCH":
            self.last_patch = dict(json)
            self.row.update(json)
            return [dict(self.row)]
        raise AssertionError(method)


def test_concurrent_failure_is_not_overwritten_by_progress_update() -> None:
    """B-03/R-04: SupabaseJobStore.update() sends a partial PATCH (no prior GET),
    so a concurrent worker transition to 'failed' is never erased by a progress update."""
    client = _RecordingRestClient(
        {
            "job_id": "job1",
            "status": "failed",
            "stage": "failed",
            "progress": 0.7,
            "storage_bucket": "b",
            "source_key": "jobs/job1/source.pdf",
            "error": "Pipeline task failed",
            "hitl": None,
            "cache": {},
        }
    )
    store = SupabaseJobStore(_settings(), client=client)

    store.update("job1", progress=0.8)

    assert client.methods == ["PATCH"]
    assert set(client.last_patch.keys()) == {"progress", "updated_at"}
    assert client.row["status"] == "failed"
    assert client.row["error"] == "Pipeline task failed"
