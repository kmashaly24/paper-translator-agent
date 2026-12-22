"""Phase 1 security and critical reliability verification tests."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from celery_app import celery_app
from helpers.config import Settings
from helpers.runtime import build_runtime
from main import create_app
from models.JobModel import JobStore
from models.WorkerTaskModel import MemoryWorkerTaskStore, SupabaseWorkerTaskStore
from stores.llm.providers.GeminiProvider import GeminiProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider
from stores.storage.providers.S3StorageProvider import StorageClient, StorageError
from tasks.pipeline import _run_idempotent
from tasks.runtime import set_worker_runtime
from tests.fakes import FakeLLM, FakePdfParser, FakePdfRenderer, FakeStorage
from utils.pdf_parser import PdfParser, normalize_remote_parse
from utils.pdf_renderer import PdfRenderer, _is_allowed_browser_url, sanitize_rendered_html
from utils.temp_cleanup import cleanup_temp_dir


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "gemini_api_key": "test",
        "openai_api_key": "test",
        "supabase_storage_bucket": "paper-translator",
        "temp_dir": "tmp-test",
        "celery_task_always_eager": True,
        "checkpointer_backend": "memory",
        "job_store_backend": "memory",
        "langsmith_tracing": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


# --- S-01 & S-02: Untrusted Docling payloads ---


def test_s01_remote_parse_ignores_payload_supplied_local_path(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("SECRET_KEY=super-secret", encoding="utf-8")
    image_dir = tmp_path / "work" / "images"

    mapped = normalize_remote_parse(
        {
            "items": [
                {"type": "figure", "caption": "Fig 1", "path": str(secret_file)},
                {"type": "text", "text": "Normal text."},
            ]
        },
        image_dir,
    )
    assert mapped["media_files"] == []


def test_s01_upload_media_rejects_path_outside_work_dir(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("SECRET=1", encoding="utf-8")
    work_dir = tmp_path / "work" / "images"
    work_dir.mkdir(parents=True)

    storage = FakeStorage()
    parser = PdfParser(_settings(temp_dir=str(tmp_path / "work")), storage)
    with pytest.raises(ValueError, match="escapes work directory"):
        parser._upload_media(
            "job1",
            [{"path": secret_file, "image_id": "fig_001", "placeholder": "{{FIG_001}}", "kind": "figure"}],
            allowed_dir=work_dir,
        )
    assert storage.objects == {}


def test_s02_remote_parse_blocks_image_name_path_traversal(tmp_path: Path) -> None:
    image_dir = tmp_path / "work" / "images"
    png_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")

    mapped = normalize_remote_parse(
        {
            "items": [
                {
                    "type": "figure",
                    "image_name": "../../evil.py",
                    "image_base64": png_b64,
                },
                {
                    "type": "../../bad",
                    "image_name": "/abs/escape.png",
                    "image_base64": png_b64,
                },
            ]
        },
        image_dir,
    )
    assert not (tmp_path / "evil.py").exists()
    assert not (tmp_path / "work" / "evil.py").exists()
    assert len(mapped["media_files"]) == 1
    written = Path(mapped["media_files"][0]["path"]).resolve()
    assert written.is_relative_to(image_dir.resolve())
    assert written.name == "figure_001.png"


# --- S-03 & S-04: HTML sanitizer, vendored KaTeX, Chromium sandboxing ---


def test_s03_sanitize_strips_scripts_iframes_and_external_images(tmp_path: Path) -> None:
    work_dir = tmp_path / "render_12345678"
    work_dir.mkdir()
    ok_img = work_dir / "fig_001.png"
    ok_img.write_bytes(b"png")
    outside_img = tmp_path / "secret.png"
    outside_img.write_bytes(b"secret")

    dirty = (
        '<p onclick="alert(1)">Hello <bdi dir="ltr">BLEU</bdi></p>'
        "<script>fetch('http://evil.example/steal')</script>"
        '<iframe src="file:///etc/passwd"></iframe>'
        '<img src="http://169.254.169.254/latest/meta-data/" alt="ssrf" />'
        f'<img src="{outside_img.resolve().as_uri()}" alt="escape" />'
        f'<img src="{ok_img.resolve().as_uri()}" alt="safe" />'
        '<a href="javascript:alert(1)">bad</a>'
        '<a href="https://example.org">good</a>'
    )
    cleaned = sanitize_rendered_html(dirty, work_dir=work_dir)
    assert "<script" not in cleaned
    assert "steal" not in cleaned
    assert "<iframe" not in cleaned
    assert "onclick" not in cleaned
    assert "169.254.169.254" not in cleaned
    assert "secret.png" not in cleaned
    assert "javascript:" not in cleaned
    assert ok_img.resolve().as_uri() in cleaned
    assert '<bdi dir="ltr">BLEU</bdi>' in cleaned
    assert 'href="https://example.org"' in cleaned


def test_s04_vendored_katex_and_browser_url_allowlist(tmp_path: Path) -> None:
    renderer = PdfRenderer(_settings(temp_dir=str(tmp_path)), FakeStorage())
    assert (renderer.katex_dir / "katex.min.css").is_file()
    assert (renderer.katex_dir / "katex.min.js").is_file()
    assert list((renderer.katex_dir / "fonts").glob("*.woff2"))

    work_dir = tmp_path / "render_aaaaaaaa"
    work_dir.mkdir()
    roots = (work_dir.resolve(), renderer.assets_dir.resolve())

    assert _is_allowed_browser_url((work_dir / "paper.html").resolve().as_uri(), roots)
    assert _is_allowed_browser_url((renderer.katex_dir / "katex.min.js").resolve().as_uri(), roots)
    assert not _is_allowed_browser_url("https://cdn.jsdelivr.net/npm/katex/katex.min.js", roots)
    assert not _is_allowed_browser_url("http://169.254.169.254/latest/meta-data", roots)
    assert not _is_allowed_browser_url((tmp_path / "outside.txt").resolve().as_uri(), roots)


def test_s04_playwright_renders_offline_pdf(tmp_path: Path) -> None:
    renderer = PdfRenderer(_settings(temp_dir=str(tmp_path)), FakeStorage())
    pdf = renderer.render(
        "smokejob",
        "# عنوان\n\nفقرة مع معادلة {{MATH_001}}\n\n<script>window.__xss=1</script>",
        [],
        math_manifest=[{"placeholder": "{{MATH_001}}", "latex": "x^2 + y^2 = z^2", "display": True}],
    )
    assert pdf.startswith(b"%PDF-")


# --- S-05: Upload size limit and PDF magic bytes ---


def test_s05_start_job_rejects_oversized_upload(tmp_path: Path) -> None:
    settings = _settings(temp_dir=str(tmp_path), storage_max_upload_bytes=16)

    class SizedStorage(FakeStorage):
        def get_object_size(self, key: str) -> int | None:
            return len(self.objects[key]) if key in self.objects else None

    storage = SizedStorage()
    runtime = build_runtime(
        settings,
        job_store=JobStore(),
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    set_worker_runtime(runtime, app.state.task_store)
    with TestClient(app) as client:
        created = client.post("/jobs/upload-url", json={"filename": "big.pdf"}).json()
        storage.upload(created["key"], b"%PDF-1.4 " + b"x" * 100, "application/pdf")
        resp = client.post(f"/jobs/{created['job_id']}/start")
        assert resp.status_code == 400
        assert "maximum allowed upload size" in resp.json()["detail"]


def test_s05_parse_node_rejects_non_pdf_bytes(client, fake_storage) -> None:
    created = client.post("/jobs/upload-url", json={"filename": "fake.pdf"}).json()
    fake_storage.upload(created["key"], b"<html>not a pdf</html>", "application/pdf")
    with pytest.raises(ValueError, match="not a valid PDF"):
        client.post(f"/jobs/{created['job_id']}/start")
    state = client.get(f"/jobs/{created['job_id']}/state").json()
    assert state["status"] == "failed"
    assert state["error"] == "Uploaded file is not a valid PDF"


# --- S-06: Sanitized error responses ---


def test_s06_ready_and_storage_errors_do_not_leak_internal_details(tmp_path: Path) -> None:
    class FailingStorage(FakeStorage):
        def ping(self) -> bool:
            raise StorageError("secret-bucket-host.internal: credential xyz rejected")

        def generate_presigned_url(self, *args, **kwargs) -> str:
            raise StorageError("botocore secret signature leak")

    storage = FailingStorage()
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path)),
        job_store=JobStore(),
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert "secret-bucket-host" not in ready.text
        assert ready.json()["checks"]["storage"]["error"] == "Storage check failed"

        upload = client.post("/jobs/upload-url", json={"filename": "a.pdf"})
        assert upload.status_code == 502
        assert "botocore" not in upload.text
        assert upload.json()["detail"] == "Storage service unavailable"


# --- S-08: Optional API-key middleware ---


def test_s08_api_key_middleware_enforces_keys_when_configured(tmp_path: Path) -> None:
    storage = FakeStorage()
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path), api_keys="key-alpha, key-beta"),
        job_store=JobStore(),
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/metrics").status_code == 200

        assert client.post("/jobs/upload-url", json={}).status_code == 401
        assert client.post("/jobs/upload-url", json={}, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/jobs/upload-url", json={}, headers={"X-API-Key": "key-alpha"}).status_code == 200
        assert (
            client.post("/jobs/upload-url", json={}, headers={"Authorization": "Bearer key-beta"}).status_code
            == 200
        )


# --- S-11: Input validation ---


def test_s11_rejects_invalid_job_id_and_oversized_hitl_payloads(client, fake_storage) -> None:
    assert client.get("/jobs/bad$id;drop/state").status_code == 404

    created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"}).json()
    job_id = created["job_id"]
    fake_storage.upload(created["key"], b"%PDF-1.4 fake", "application/pdf")
    client.post(f"/jobs/{job_id}/start")

    too_many_terms = client.post(
        f"/jobs/{job_id}/resume/prerequisites",
        json={"custom_unknown_terms": [f"term_{i}" for i in range(51)]},
    )
    assert too_many_terms.status_code == 422

    too_long_term = client.post(
        f"/jobs/{job_id}/resume/prerequisites",
        json={"custom_unknown_terms": ["x" * 201]},
    )
    assert too_long_term.status_code == 422

    too_long_style = client.post(
        f"/jobs/{job_id}/resume/style",
        json={"style_id": "s" * 65},
    )
    assert too_long_style.status_code == 422


# --- R-01 & R-02: Celery configuration ---


def test_r01_r02_celery_delivery_and_timeout_config() -> None:
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.task_acks_on_failure_or_timeout is True
    assert celery_app.conf.broker_transport_options["visibility_timeout"] == 21600
    assert celery_app.conf.task_soft_time_limit == 1800
    assert celery_app.conf.task_time_limit == 2100


# --- R-03 & B-02: Concurrent running claim protection & restarting failed jobs ---


def test_r03_memory_worker_store_blocks_concurrent_running_and_allows_expired_lease() -> None:
    store = MemoryWorkerTaskStore(lease_seconds=60)
    rec, skip1 = store.claim(job_id="j1", task_name="t", idempotency_key="j1:start")
    assert skip1 is False
    assert rec.attempts == 1

    # Second concurrent claim while actively running must be skipped.
    _, skip2 = store.claim(job_id="j1", task_name="t", idempotency_key="j1:start")
    assert skip2 is True

    # Once lease expires, another worker may reclaim.
    store._tasks["j1:start"].updated_at = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    reclaimed, skip3 = store.claim(job_id="j1", task_name="t", idempotency_key="j1:start")
    assert skip3 is False
    assert reclaimed.attempts == 2


def test_r03_supabase_worker_store_cas_skips_when_patch_matches_no_rows() -> None:
    stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()

    class CasClient:
        def request(self, method: str, table: str, *, params=None, json=None, prefer=None):
            if method == "GET":
                return [
                    {
                        "id": "1",
                        "job_id": "j1",
                        "task_name": "t",
                        "idempotency_key": "j1:start",
                        "status": "running",
                        "attempts": 1,
                        "updated_at": stale_ts,
                    }
                ]
            if method == "PATCH":
                assert "or" in (params or {})
                return []  # Lost CAS race to another worker
            raise AssertionError(method)

    store = SupabaseWorkerTaskStore(_settings(worker_task_lease_seconds=60), client=CasClient())
    _, skip = store.claim(job_id="j1", task_name="t", idempotency_key="j1:start")
    assert skip is True


def test_b02_failed_job_can_be_restarted_without_being_skipped(client, fake_storage, runtime) -> None:
    created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"}).json()
    job_id = created["job_id"]
    fake_storage.upload(created["key"], b"%PDF-1.4 fake", "application/pdf")

    first = client.post(f"/jobs/{job_id}/start")
    assert first.status_code == 200
    assert first.json()["status"] == "awaiting_prerequisites"

    # Simulate failure at a later stage after start task already succeeded.
    runtime.job_store.update(job_id, status="failed", stage="failed", error="transient failure", hitl=None)

    restarted = client.post(f"/jobs/{job_id}/start")
    assert restarted.status_code == 200
    assert restarted.json()["status"] == "awaiting_prerequisites"


# --- R-07: LLM retry bounds ---


def test_r07_llm_providers_do_not_retry_non_retryable_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("stores.llm.providers.GeminiProvider.time.sleep", sleeps.append)
    monkeypatch.setattr("stores.llm.providers.OpenAIProvider.time.sleep", sleeps.append)

    class AuthError(Exception):
        status_code = 401

    gemini_calls = 0

    class FakeGeminiModels:
        def generate_content(self, **kwargs):
            nonlocal gemini_calls
            gemini_calls += 1
            raise AuthError("invalid api key")

    class FakeGeminiClient:
        models = FakeGeminiModels()

    gp = GeminiProvider(_settings(gemini_max_retries=4), client=FakeGeminiClient())
    with pytest.raises(RuntimeError, match="Gemini request failed"):
        gp.generate_text("hello")
    assert gemini_calls == 1
    assert sleeps == []

    openai_calls = 0

    class FakeCompletions:
        def create(self, **kwargs):
            nonlocal openai_calls
            openai_calls += 1
            raise AuthError("invalid key")

    class FakeChat:
        completions = FakeCompletions()

    class FakeOpenAIClient:
        chat = FakeChat()

    op = OpenAIProvider(_settings(llm_max_retries=4), client=FakeOpenAIClient())
    with pytest.raises(RuntimeError, match="OpenAI request failed"):
        op.generate_text("hello")
    assert openai_calls == 1
    assert sleeps == []


# --- R-08: Best-effort temp cleanup ---


def test_r08_temp_cleanup_never_raises_on_os_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    temp_root = tmp_path / "tmp"
    work_dir = temp_root / "job1" / "parse_1"
    work_dir.mkdir(parents=True)
    monkeypatch.setattr("utils.temp_cleanup.time.sleep", lambda _: None)
    monkeypatch.setattr("utils.temp_cleanup.shutil.rmtree", lambda p: (_ for _ in ()).throw(OSError("EBUSY")))
    cleanup_temp_dir(work_dir, temp_root)  # Must not raise


# --- R-09: Rollback on broker failure ---


def test_r09_start_rolls_back_status_and_returns_503_when_broker_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = FakeStorage()
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path), celery_task_always_eager=False),
        job_store=JobStore(),
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    app = create_app(runtime=runtime)
    set_worker_runtime(runtime, app.state.task_store)
    monkeypatch.setattr(
        "routes.jobs.run_start_job.delay",
        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("redis down")),
    )
    with TestClient(app) as client:
        created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"}).json()
        storage.upload(created["key"], b"%PDF-1.4 fake", "application/pdf")
        resp = client.post(f"/jobs/{created['job_id']}/start")
        assert resp.status_code == 503
        assert resp.json()["detail"] == "Task queue unavailable"
        job = runtime.job_store.get(created["job_id"])
        assert job is not None
        assert job.status == "created"
        assert job.stage == "created"


# --- R-10: Error classification in Celery tasks ---


def test_r10_transient_error_retries_without_marking_job_failed(tmp_path: Path) -> None:
    storage = FakeStorage()
    store = JobStore()
    task_store = MemoryWorkerTaskStore()
    runtime = build_runtime(
        _settings(temp_dir=str(tmp_path)),
        job_store=store,
        storage=storage,
        llm=FakeLLM(),
        pdf_parser=FakePdfParser(storage),
        pdf_renderer=FakePdfRenderer(),
    )
    store.create("job1", "jobs/job1/source.pdf")
    store.update("job1", status="running", stage="parse")
    set_worker_runtime(runtime, task_store)

    class RetryTriggered(Exception):
        pass

    class FakeTask:
        max_retries = 3

        class request:
            id = "celery-1"
            retries = 0

        def retry(self, exc, countdown):
            raise RetryTriggered(countdown)

    with pytest.raises(RetryTriggered):
        _run_idempotent(
            FakeTask(),
            job_id="job1",
            task_name="pipeline.run_start_job",
            idempotency_key="job1:start",
            work=lambda rt: (_ for _ in ()).throw(StorageError("503 temporary")),
        )
    # Job must stay running while retries remain.
    assert store.get("job1").status == "running"

    # Permanent error must NOT retry and must mark failed immediately with sanitized text.
    with pytest.raises(ValueError):
        _run_idempotent(
            FakeTask(),
            job_id="job1",
            task_name="pipeline.run_start_job",
            idempotency_key="job1:start",
            work=lambda rt: (_ for _ in ()).throw(ValueError("internal secret traceback")),
        )
    job = store.get("job1")
    assert job.status == "failed"
    assert "secret" not in (job.error or "")
