import os

import pytest
from fastapi.testclient import TestClient

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from helpers.config import Settings
from helpers.runtime import build_runtime
from main import create_app
from celery_app import celery_app
from models.JobModel import JobStore
from models.WorkerTaskModel import MemoryWorkerTaskStore
from tasks.runtime import set_worker_runtime
from tests.fakes import FakeLLM, FakePdfParser, FakePdfRenderer, FakeStorage

celery_app.conf.task_always_eager = True
celery_app.conf.task_eager_propagates = True


@pytest.fixture
def settings() -> Settings:
    return Settings(
        gemini_api_key="test",
        supabase_storage_bucket="paper-translator",
        target_language="ar",
        temp_dir="tmp-test",
        celery_task_always_eager=True,
        checkpointer_backend="memory",
        job_store_backend="memory",
    )


@pytest.fixture
def fake_storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def runtime(settings: Settings, fake_storage: FakeStorage, fake_llm: FakeLLM):
    return build_runtime(
        settings,
        job_store=JobStore(),
        storage=fake_storage,
        llm=fake_llm,
        pdf_parser=FakePdfParser(fake_storage),
        pdf_renderer=FakePdfRenderer(),
    )


@pytest.fixture
def client(runtime) -> TestClient:
    app = create_app(runtime=runtime)
    set_worker_runtime(runtime, app.state.task_store)
    with TestClient(app) as test_client:
        yield test_client
