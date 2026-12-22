from helpers.config import Settings
from helpers.db import normalize_database_url
from stores.storage.providers.S3StorageProvider import StorageClient, StorageError


def test_health_and_ready(client) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ready = client.get("/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["checks"]["storage"]["ok"] is True
    assert body["checks"]["database"]["ok"] is True


def test_upload_url_links_job_to_bucket(client, runtime) -> None:
    created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"})
    assert created.status_code == 200
    job_id = created.json()["job_id"]
    job = runtime.job_store.get(job_id)
    assert job is not None
    assert job.storage_bucket == "paper-translator"
    assert job.source_key == f"jobs/{job_id}/source.pdf"
    assets = runtime.job_store.list_assets(job_id)
    assert assets[0].storage_bucket == "paper-translator"
    assert assets[0].object_key == job.source_key


def test_storage_rejects_keys_outside_job_prefix() -> None:
    settings = Settings(
        supabase_storage_endpoint="https://storage.test",
        supabase_storage_bucket="translator",
        supabase_s3_access_key_id="key",
        supabase_s3_secret_access_key="secret",
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    client = StorageClient(settings, client=object())
    assert client.job_key("abc123", "images", "fig_001.png") == "jobs/abc123/images/fig_001.png"
    try:
        client.validate_key("jobs/other/source.pdf", job_id="abc123")
        raise AssertionError("expected StorageError")
    except StorageError:
        pass
    try:
        client.job_key("abc123", "..", "secret.pdf")
        raise AssertionError("expected StorageError")
    except StorageError:
        pass


def test_normalize_supabase_database_url() -> None:
    settings = Settings(
        database_url="postgres://postgres:secret@db.example.supabase.co:5432/postgres",
        supabase_db_sslmode="require",
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    url = normalize_database_url(settings)
    assert url.startswith("postgresql://")
    assert "sslmode=require" in url
