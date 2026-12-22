import hmac
import logging
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from graph.builder import build_graph
from helpers.config import Settings, get_settings
from helpers.logging import bind_job_id, configure_logging
from helpers.runtime import Runtime, build_runtime
from helpers.tracing import configure_tracing
from models.WorkerTaskModel import build_worker_task_store
from routes.base import router as health_router
from routes.jobs import router as jobs_router
from tasks.runtime import set_worker_runtime
from utils.checkpointer import build_checkpointer, close_checkpointer
from utils.metrics import setup_metrics

logger = logging.getLogger(__name__)

_JOB_PATH_RE = re.compile(r"^/jobs/([A-Za-z0-9_-]+)(?:/|$)")


class JobContextMiddleware:
    """Bind job_id from /jobs/{job_id}/... into structured logging context."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        match = _JOB_PATH_RE.match(scope.get("path", ""))
        job_id = match.group(1) if match and match.group(1) != "upload-url" else None
        with bind_job_id(job_id):
            await self.app(scope, receive, send)


class APIKeyMiddleware:
    """Optional API-key auth middleware. Inactive unless API_KEYS is non-empty."""

    def __init__(self, app, *, api_keys: tuple[str, ...], exempt_paths: set[str]) -> None:
        self.app = app
        self.api_keys = api_keys
        self.exempt_paths = exempt_paths

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path in self.exempt_paths:
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers") or ()}
        candidate = headers.get(b"x-api-key", b"").decode("latin1").strip()
        if not candidate:
            auth = headers.get(b"authorization", b"").decode("latin1").strip()
            if auth.lower().startswith("bearer "):
                candidate = auth[7:].strip()

        if candidate and any(hmac.compare_digest(candidate, key) for key in self.api_keys):
            await self.app(scope, receive, send)
            return

        response = JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
        await response(scope, receive, send)


def attach_runtime(app: FastAPI, runtime: Runtime) -> Runtime:
    checkpointer = build_checkpointer(runtime.settings)
    runtime.graph = build_graph(runtime, checkpointer)
    task_store = build_worker_task_store(runtime.settings)
    app.state.runtime = runtime
    app.state.checkpointer = checkpointer
    app.state.task_store = task_store
    set_worker_runtime(runtime, task_store)
    return runtime


def _close_quietly(obj: object, label: str) -> None:
    closer = getattr(obj, "close", None)
    if callable(closer):
        try:
            closer()
        except Exception:
            logger.warning("Failed to close %s during shutdown", label, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "runtime", None) is None:
        settings = get_settings()
        configure_logging(settings.log_level)
        configure_tracing(settings)
        runtime = build_runtime(settings)
        attach_runtime(app, runtime)
    else:
        settings = app.state.runtime.settings
        configure_logging(settings.log_level)
        configure_tracing(get_settings())
    try:
        yield
    finally:
        close_checkpointer(getattr(app.state, "checkpointer", None))
        _close_quietly(getattr(app.state, "redis_client", None), "redis_client")
        shutdown_runtime = getattr(app.state, "runtime", None)
        if shutdown_runtime is not None:
            _close_quietly(shutdown_runtime.job_store, "job_store")
            _close_quietly(getattr(shutdown_runtime.job_store, "client", None), "job_store.client")
        task_store = getattr(app.state, "task_store", None)
        if task_store is not None:
            _close_quietly(task_store, "task_store")
            _close_quietly(getattr(task_store, "client", None), "task_store.client")


def create_app(runtime: Runtime | None = None, settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or (runtime.settings if runtime is not None else get_settings())
    app = FastAPI(
        title="Paper Translator Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    setup_metrics(app, resolved_settings)
    app.add_middleware(JobContextMiddleware)
    keys = tuple(k.strip() for k in (resolved_settings.api_keys or "").split(",") if k.strip())
    if keys:
        exempt = {"/health", "/ready", resolved_settings.metrics_path or "/metrics"}
        app.add_middleware(APIKeyMiddleware, api_keys=keys, exempt_paths=exempt)
    app.include_router(health_router)
    app.include_router(jobs_router)
    if runtime is not None:
        attach_runtime(app, runtime)
    elif settings is not None:
        attach_runtime(app, build_runtime(settings))
    return app


app = create_app()
