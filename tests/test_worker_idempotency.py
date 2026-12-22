from models.WorkerTaskModel import MemoryWorkerTaskStore
from tasks.pipeline import run_start_job


def test_worker_task_claim_skips_succeeded_key() -> None:
    store = MemoryWorkerTaskStore()
    first, skip_first = store.claim(
        job_id="job1",
        task_name="pipeline.run_start_job",
        idempotency_key="job1:start",
    )
    assert skip_first is False
    store.mark_succeeded("job1:start", result={"status": "awaiting_prerequisites"})
    second, skip_second = store.claim(
        job_id="job1",
        task_name="pipeline.run_start_job",
        idempotency_key="job1:start",
    )
    assert skip_second is True
    assert second.status == "succeeded"
    assert first.attempts == 1


def test_start_task_is_idempotent(client, fake_storage, runtime) -> None:
    created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"})
    job_id = created.json()["job_id"]
    fake_storage.upload(created.json()["key"], b"%PDF-1.4 fake", "application/pdf")

    first = client.post(f"/jobs/{job_id}/start", json={})
    assert first.status_code == 200
    assert first.json()["status"] == "awaiting_prerequisites"

    # Re-delivery of the same start task must not run the graph again.
    result = run_start_job.delay(job_id, created.json()["key"])
    payload = result.get() if hasattr(result, "get") else result.result
    assert payload["skipped"] is True

    status = client.get(f"/jobs/{job_id}/status")
    assert status.status_code == 200
    tasks = status.json()["worker_tasks"]
    assert tasks
    assert tasks[0]["idempotency_key"] == f"{job_id}:start"
    assert tasks[0]["status"] == "succeeded"
