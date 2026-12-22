def _create_and_upload(client, fake_storage) -> str:
    created = client.post("/jobs/upload-url", json={"filename": "paper.pdf"})
    assert created.status_code == 200
    job_id = created.json()["job_id"]
    key = created.json()["key"]
    fake_storage.upload(key, b"%PDF-1.4 fake", "application/pdf")
    return job_id


def test_hitl_resume_transitions(client, fake_storage) -> None:
    job_id = _create_and_upload(client, fake_storage)

    started = client.post(f"/jobs/{job_id}/start", json={})
    assert started.status_code == 200
    body = started.json()
    assert body["status"] == "awaiting_prerequisites"
    assert body["hitl"]["type"] == "prerequisites"

    wrong_style = client.post(f"/jobs/{job_id}/resume/style", json={"style_id": "controlled_arabic"})
    assert wrong_style.status_code == 409

    resumed = client.post(
        f"/jobs/{job_id}/resume/prerequisites",
        json={"known_ids": ["gru"], "unknown_ids": ["infonce"], "custom_unknown_terms": []},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "awaiting_style"
    assert resumed.json()["hitl"]["type"] == "style"

    wrong_prereq = client.post(
        f"/jobs/{job_id}/resume/prerequisites",
        json={"known_ids": [], "unknown_ids": [], "custom_unknown_terms": []},
    )
    assert wrong_prereq.status_code == 409

    finished = client.post(
        f"/jobs/{job_id}/resume/style",
        json={"style_id": "simplified_educational"},
    )
    assert finished.status_code == 200
    assert finished.json()["status"] == "completed"

    download = client.get(f"/jobs/{job_id}/download")
    assert download.status_code == 200
    assert download.json()["key"].endswith("output.pdf")


def test_missing_job_returns_404(client) -> None:
    response = client.get("/jobs/does-not-exist/state")
    assert response.status_code == 404
