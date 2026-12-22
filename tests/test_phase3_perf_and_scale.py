"""Phase 3 performance and scalability verification tests."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from fastapi.testclient import TestClient

from graph.nodes import _translate_captions
from helpers.async_utils import run_async
from helpers.config import Settings
from helpers.runtime import build_runtime
from main import create_app
from models.BaseDataModel import SupabaseRestClient
from models.SupabaseJobModel import SupabaseJobStore
from stores.llm.providers.OpenAIProvider import OpenAIProvider
from stores.storage.providers.S3StorageProvider import StorageClient
from tasks.runtime import set_worker_runtime
from tests.fakes import FakeLLM, FakePdfParser, FakePdfRenderer, FakeStorage


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "gemini_api_key": "test",
        "openai_api_key": "test",
        "supabase_url": "https://project.supabase.co",
        "supabase_service_role_key": "sb_secret_test",
        "supabase_storage_endpoint": "https://storage.test",
        "supabase_storage_bucket": "paper-translator",
        "temp_dir": "tmp-test",
        "celery_task_always_eager": True,
        "checkpointer_backend": "memory",
        "job_store_backend": "memory",
        "langsmith_tracing": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_p01_supabase_rest_client_pools_and_retries_transient_503(monkeypatch) -> None:
    monkeypatch.setattr("models.BaseDataModel.time.sleep", lambda _: None)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="upstream unavailable")
        return httpx.Response(200, json=[{"job_id": "j1"}])

    http_client = httpx.Client(
        base_url="https://project.supabase.co/rest/v1",
        transport=httpx.MockTransport(handler),
    )
    rest = SupabaseRestClient(_settings(), http_client=http_client)
    try:
        rows = rest.request("GET", "jobs", params={"select": "job_id"})
        assert rows == [{"job_id": "j1"}]
        assert calls == 2
    finally:
        http_client.close()


def test_p02_p03_bulk_glossary_and_assets_eliminate_n_plus_one() -> None:
    calls: list[tuple[str, str, Any]] = []

    class CountingClient:
        def request(self, method: str, table: str, *, params=None, json=None, prefer=None):
            calls.append((method, table, json))
            return []

    store = SupabaseJobStore(_settings(), client=CountingClient())

    # 50 glossary entries -> exactly 2 calls (1 audit log + 1 bulk upsert)
    glossary = {f"term_{i}": f"ترجمة_{i}" for i in range(50)}
    store.save_glossary("job1", glossary)
    assert len(calls) == 2
    assert calls[0][1] == "glossary_audit_logs"
    assert calls[1][1] == "glossary_entries"
    assert isinstance(calls[1][2], list) and len(calls[1][2]) == 50

    calls.clear()
    # 20 assets -> exactly 1 bulk upsert call, zero prior GETs
    items = [
        {"object_key": f"jobs/job1/images/fig_{i:03d}.png", "asset_kind": "figure", "content_type": "image/png"}
        for i in range(20)
    ]
    store.record_assets("job1", items)
    assert len(calls) == 1
    assert calls[0][0] == "POST"
    assert calls[0][1] == "job_assets"
    assert isinstance(calls[0][2], list) and len(calls[0][2]) == 20


def test_p04_state_poll_uses_at_most_two_db_calls(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    row = {
        "job_id": "polljob1",
        "status": "awaiting_prerequisites",
        "stage": "awaiting_prerequisites",
        "progress": 0.4,
        "storage_bucket": "paper-translator",
        "source_key": "jobs/polljob1/source.pdf",
        "source_md_key": None,
        "translated_md_key": None,
        "output_key": None,
        "error": None,
        "hitl": {"type": "prerequisites", "items": []},
        "cache": {},
    }

    class CountingClient:
        def request(self, method: str, table: str, *, params=None, json=None, prefer=None):
            calls.append((method, table))
            if method == "GET":
                return [dict(row)]
            if method == "PATCH":
                row.update(json)
                return [dict(row)]
            return []

    storage = FakeStorage()
    store = SupabaseJobStore(_settings(temp_dir=str(tmp_path)), client=CountingClient())
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path)),
        job_store=store,
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    set_worker_runtime(runtime, app.state.task_store)
    with TestClient(app) as client:
        calls.clear()
        resp = client.get("/jobs/polljob1/state")
        assert resp.status_code == 200
        # Steady-state poll must make only 1 GET (no redundant GET, no no-op PATCH).
        assert len(calls) <= 2
        assert calls == [("GET", "jobs")]


def test_p05_translate_captions_runs_concurrently_and_preserves_order() -> None:
    active = 0
    peak = 0

    class AsyncCaptionProvider:
        async def generate_text_async(self, prompt: str, *, quality: bool = False, temperature: float = 0.2) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1
            caption = prompt.rsplit("\n", 1)[-1]
            return f"ترجمة: {caption}"

    runtime = SimpleNamespace(
        llm=SimpleNamespace(provider=AsyncCaptionProvider()),
        settings=_settings(),
    )
    items = [{"caption": f"Figure {i}: Caption {i}"} for i in range(1, 6)]
    translated = _translate_captions(items, runtime)
    assert [item["caption_ar"] for item in translated] == [
        f"ترجمة: Figure {i}: Caption {i}" for i in range(1, 6)
    ]
    assert peak >= 2


def test_p06_openai_async_enforces_concurrency_cap_across_loops() -> None:
    lock = threading.Lock()
    active = 0
    peak = 0

    class SlowCompletions:
        def create(self, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SlowCompletions()))
    provider = OpenAIProvider(
        _settings(llm_max_concurrency=2, llm_max_retries=1),
        client=fake_client,
    )

    async def burst() -> list[str]:
        return await asyncio.gather(*[provider.generate_text_async(f"p{i}") for i in range(6)])

    assert run_async(burst()) == ["ok"] * 6
    assert run_async(burst()) == ["ok"] * 6
    assert 1 <= peak <= 2


def test_p07_storage_streams_files_without_buffering_data(tmp_path: Path) -> None:
    uploaded: dict[str, bytes] = {}
    used_streaming_upload = 0
    used_streaming_download = 0

    class StreamingS3:
        def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs=None):
            nonlocal used_streaming_upload
            used_streaming_upload += 1
            uploaded[key] = Path(filename).read_bytes()

        def download_file(self, bucket: str, key: str, filename: str):
            nonlocal used_streaming_download
            used_streaming_download += 1
            Path(filename).write_bytes(uploaded[key])

    storage = StorageClient(_settings(), client=StreamingS3())
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    items = []
    for i in range(5):
        p = src_dir / f"fig_{i:03d}.png"
        p.write_bytes(f"PNG-{i}".encode())
        items.append({"key": f"jobs/job1/images/fig_{i:03d}.png", "path": p, "content_type": "image/png"})

    up = run_async(storage.upload_files_parallel(items))
    assert len(up["succeeded"]) == 5
    assert used_streaming_upload == 5

    dest_dir = tmp_path / "dst"
    down = run_async(storage.download_files_parallel([item["key"] for item in items], dest_dir=dest_dir))
    assert len(down["succeeded"]) == 5
    assert used_streaming_download == 5
    for res in down["succeeded"]:
        assert "data" not in res
        assert Path(res["path"]).exists()


def test_p08_sc01_prometheus_uses_route_template_not_raw_job_id(client) -> None:
    client.get("/jobs/aaa111/state")
    client.get("/jobs/bbb222/state")
    metrics = client.get("/metrics").text
    assert 'endpoint="/jobs/{job_id}/state"' in metrics
    assert "aaa111" not in metrics
    assert "bbb222" not in metrics
