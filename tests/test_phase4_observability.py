"""Phase 4 observability, readiness caching, and tracing governance tests."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from helpers.config import Settings
from helpers.logging import JsonLogFormatter, bind_job_id, configure_logging
from helpers.runtime import build_runtime
from helpers.tracing import configure_tracing
from main import create_app
from models.JobModel import JobStore
from tests.fakes import FakeLLM, FakePdfParser, FakePdfRenderer, FakeStorage


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "gemini_api_key": "test",
        "supabase_storage_bucket": "paper-translator",
        "temp_dir": "tmp-test",
        "celery_task_always_eager": True,
        "checkpointer_backend": "memory",
        "job_store_backend": "memory",
        "langsmith_tracing": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_r11_json_log_formatter_includes_job_id_from_context() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="translator.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Processing %s",
        args=("section 1",),
        exc_info=None,
    )
    plain = json.loads(formatter.format(record))
    assert plain["level"] == "INFO"
    assert plain["message"] == "Processing section 1"
    assert "job_id" not in plain

    with bind_job_id("job-xyz-42"):
        correlated = json.loads(formatter.format(record))
    assert correlated["job_id"] == "job-xyz-42"

    # configure_logging is idempotent (no duplicate JSON handlers)
    configure_logging("INFO")
    count_before = len(logging.getLogger().handlers)
    configure_logging("DEBUG")
    assert len(logging.getLogger().handlers) == count_before


def test_r12_ready_endpoint_caches_probe_within_ttl(tmp_path: Path, monkeypatch) -> None:
    pings = 0

    class CountingStorage(FakeStorage):
        def ping(self) -> bool:
            nonlocal pings
            pings += 1
            return True

    now = [100.0]
    monkeypatch.setattr("routes.base.time.monotonic", lambda: now[0])

    storage = CountingStorage()
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path), ready_cache_ttl_seconds=5.0),
        job_store=JobStore(),
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert pings == 1

        # Within 5s TTL -> served from cache without extra storage pings
        now[0] = 103.0
        assert client.get("/ready").status_code == 200
        assert pings == 1

        # Past 5s TTL -> re-probes
        now[0] = 106.0
        assert client.get("/ready").status_code == 200
        assert pings == 2


def test_s12_tracing_hide_inputs_and_outputs_flags(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_HIDE_INPUTS", raising=False)
    monkeypatch.delenv("LANGSMITH_HIDE_OUTPUTS", raising=False)

    configure_tracing(
        _settings(
            langsmith_tracing=False,
            langsmith_hide_inputs=True,
            langsmith_hide_outputs=True,
        )
    )
    assert os.environ.get("LANGSMITH_HIDE_INPUTS") == "true"
    assert os.environ.get("LANGSMITH_HIDE_OUTPUTS") == "true"
