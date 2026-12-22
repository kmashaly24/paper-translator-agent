"""End-to-end golden trace: API -> Celery (eager) -> LangGraph HITL -> render.

Uses the *real* TranslatorLLM, PdfParser (with a fixture Docling payload), QA
validator and renderer HTML pipeline. Only the LLM transport, object storage and
Chromium are stubbed, so prompts, HITL payloads, job states and outputs are all
captured and must stay byte-identical across refactors.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from controllers.ProcessController import TranslatorLLM
from graph.builder import thread_config
from helpers.config import Settings
from helpers.runtime import build_runtime
from tasks.runtime import set_worker_runtime
from tests.fakes import FakeStorage
from tests.golden.fixtures import (
    CapturingRenderer,
    FixtureExtractor,
    RecordingJobStore,
    StubProvider,
    docling_items_payload,
)
from tests.golden.snapshot import assert_snapshot, normalise_paths, to_json
from utils.pdf_parser import PdfParser

_TASK_ID_RE = re.compile(r'"celery_task_id": "[0-9a-f-]{36}"')


@pytest.fixture
def golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "configure_tracing", lambda settings: False)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test",
        supabase_storage_bucket="paper-translator",
        target_language="ar",
        temp_dir=str(tmp_path / "work"),
        celery_task_always_eager=True,
        checkpointer_backend="memory",
        job_store_backend="memory",
        llm_max_input_tokens=400,
        llm_temperature=0.1,
        langsmith_tracing=False,
    )
    storage = FakeStorage()
    provider = StubProvider()
    store = RecordingJobStore()
    runtime = build_runtime(
        settings,
        job_store=store,
        storage=storage,
        llm=TranslatorLLM(provider, settings),
        pdf_parser=PdfParser(settings, storage, extractor=FixtureExtractor(docling_items_payload())),
        pdf_renderer=CapturingRenderer(settings, storage),
    )
    app = main.create_app(runtime=runtime)
    set_worker_runtime(runtime, app.state.task_store)
    with TestClient(app) as client:
        yield client, runtime, provider, store, storage
    set_worker_runtime(None, None)


def test_golden_full_pipeline(golden) -> None:
    client, runtime, provider, store, storage = golden
    steps: list[dict] = []

    def record(step: str, response) -> dict:
        body = response.json()
        steps.append({"step": step, "status_code": response.status_code, "body": body})
        return body

    upload = record(
        "upload_url",
        client.post("/jobs/upload-url", json={"filename": "paper.pdf", "content_type": "application/pdf"}),
    )
    job_id = upload["job_id"]
    storage.upload(upload["key"], b"%PDF-1.4 golden", content_type="application/pdf")

    record("start", client.post(f"/jobs/{job_id}/start"))
    record("state_after_start", client.get(f"/jobs/{job_id}/state"))
    record("bad_style_while_waiting_prereqs", client.post(f"/jobs/{job_id}/resume/style", json={"style_id": "x"}))
    record(
        "resume_prerequisites",
        client.post(
            f"/jobs/{job_id}/resume/prerequisites",
            json={"known_ids": ["gru"], "unknown_ids": ["infonce"], "custom_unknown_terms": ["RMSNorm", "  "]},
        ),
    )
    record("state_after_prereqs", client.get(f"/jobs/{job_id}/state"))
    record("unknown_style", client.post(f"/jobs/{job_id}/resume/style", json={"style_id": "nope"}))
    record("resume_style", client.post(f"/jobs/{job_id}/resume/style", json={"style_id": "bilingual_gloss"}))
    record("status_final", client.get(f"/jobs/{job_id}/status"))
    record("download", client.get(f"/jobs/{job_id}/download"))
    record("restart_completed_job", client.post(f"/jobs/{job_id}/start"))
    record("missing_job", client.get("/jobs/doesnotexist/state"))

    def norm(text: str) -> str:
        text = normalise_paths(text).replace(job_id, "<JOB_ID>")
        return _TASK_ID_RE.sub('"celery_task_id": "<TASK_ID>"', text)

    assert_snapshot("pipeline_api.json", norm(to_json(steps)))

    calls = sorted(
        provider.calls,
        key=lambda call: (call["kind"], call.get("schema", ""), call["prompt"], call["temperature"]),
    )
    assert_snapshot("pipeline_llm_calls.json", norm(to_json(calls)))

    record_ = store.get(job_id)
    job = {k: v for k, v in record_.to_dict().items() if k not in {"created_at", "updated_at"}}
    job["cache"] = record_.cache
    assert_snapshot(
        "pipeline_job_store.json",
        norm(
            to_json(
                {
                    "observed_states": store.states,
                    "final_job": job,
                    "assets": sorted(
                        ({k: v for k, v in asdict(a).items() if k != "created_at"} for a in store.list_assets(job_id)),
                        key=lambda a: a["object_key"],
                    ),
                    "hitl_decisions": [
                        {k: v for k, v in item.items() if k not in {"id", "created_at"}}
                        for item in store._hitl.get(job_id, [])
                    ],
                    "glossary": store._glossary.get(job_id),
                    "worker_tasks": [
                        {
                            k: (
                                {rk: rv for rk, rv in v.items() if rk not in {"created_at", "updated_at"}}
                                if k == "result" and isinstance(v, dict)
                                else v
                            )
                            for k, v in t.to_dict().items()
                            if k not in {"id", "created_at", "updated_at", "started_at", "finished_at", "celery_task_id"}
                        }
                        for t in client.app.state.task_store.list_for_job(job_id)
                    ],
                }
            )
        ),
    )

    assert_snapshot(
        "pipeline_storage.json",
        norm(
            to_json(
                {
                    key: {
                        "content_type": storage.content_types[key],
                        "sha256": hashlib.sha256(data).hexdigest() if not key.endswith((".md", ".pdf")) else None,
                        "size": len(data) if not key.endswith((".md", ".pdf")) else None,
                    }
                    for key, data in sorted(storage.objects.items())
                }
            )
        ),
    )
    assert_snapshot("pipeline_source.md", storage.objects[f"jobs/{job_id}/source.md"].decode("utf-8"))
    assert_snapshot("pipeline_translated.md", storage.objects[f"jobs/{job_id}/translated.md"].decode("utf-8"))
    assert_snapshot("pipeline_output.html", norm(storage.objects[f"jobs/{job_id}/output.pdf"].decode("utf-8")))

    values = dict(runtime.graph.get_state(thread_config(job_id)).values)
    if "unknown_ids" in values:
        values["unknown_ids"] = sorted(values["unknown_ids"])
    assert_snapshot("pipeline_graph_state.json", norm(to_json(values)))
