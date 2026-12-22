from __future__ import annotations

from graph.builder import build_graph
from helpers.config import Settings, get_settings
from helpers.runtime import Runtime, build_runtime
from helpers.tracing import configure_tracing
from models.job_model_factory import build_job_store
from models.WorkerTaskModel import build_worker_task_store
from utils.checkpointer import build_checkpointer

_RUNTIME: Runtime | None = None
_TASK_STORE = None


def set_worker_runtime(runtime: Runtime | None, task_store=None) -> None:
    global _RUNTIME, _TASK_STORE
    _RUNTIME = runtime
    _TASK_STORE = task_store


def get_worker_runtime() -> Runtime:
    global _RUNTIME
    if _RUNTIME is not None:
        if _RUNTIME.graph is None:
            _RUNTIME.graph = build_graph(_RUNTIME, build_checkpointer(_RUNTIME.settings))
        return _RUNTIME

    settings = get_settings()
    configure_tracing(settings)
    runtime = build_runtime(settings, job_store=build_job_store(settings))
    runtime.graph = build_graph(runtime, build_checkpointer(settings))
    _RUNTIME = runtime
    return runtime


def get_task_store(settings: Settings | None = None):
    global _TASK_STORE
    if _TASK_STORE is not None:
        return _TASK_STORE
    _TASK_STORE = build_worker_task_store(settings or get_settings())
    return _TASK_STORE
