from contextlib import asynccontextmanager

from fastapi import FastAPI

from routes.base import router as health_router
from routes.jobs import router as jobs_router
from utils.checkpointer import build_checkpointer
from helpers.config import Settings, get_settings
from helpers.runtime import Runtime, build_runtime
from helpers.tracing import configure_tracing
from graph.builder import build_graph
from models.WorkerTaskModel import build_worker_task_store
from tasks.runtime import set_worker_runtime
from utils.metrics import setup_metrics


def attach_runtime(app: FastAPI, runtime: Runtime) -> Runtime:
    checkpointer = build_checkpointer(runtime.settings)
    runtime.graph = build_graph(runtime, checkpointer)
    task_store = build_worker_task_store(runtime.settings)
    app.state.runtime = runtime
    app.state.checkpointer = checkpointer
    app.state.task_store = task_store
    set_worker_runtime(runtime, task_store)
    return runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "runtime", None) is None:
        settings = get_settings()
        configure_tracing(settings)
        runtime = build_runtime(settings)
        attach_runtime(app, runtime)
    else:
        configure_tracing(get_settings())
    yield


def create_app(runtime: Runtime | None = None, settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="Paper Translator Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    setup_metrics(app, settings or (runtime.settings if runtime is not None else None))
    app.include_router(health_router)
    app.include_router(jobs_router)
    if runtime is not None:
        attach_runtime(app, runtime)
    elif settings is not None:
        attach_runtime(app, build_runtime(settings))
    return app


app = create_app()
