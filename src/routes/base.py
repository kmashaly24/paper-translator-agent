from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from helpers.db import normalize_database_url
from stores.storage.providers.S3StorageProvider import StorageError
from models.BaseDataModel import SupabaseRestError
from utils.metrics import READY_GAUGE

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request) -> JSONResponse:
    runtime = request.app.state.runtime
    checks: dict[str, Any] = {}
    ok = True

    checks["database"] = _check_database(runtime, request)
    checks["storage"] = _check_storage(runtime)
    checks["redis"] = _check_redis(runtime)
    checks["bucket"] = {
        "ok": bool(getattr(runtime.storage, "bucket", "")),
        "name": getattr(runtime.storage, "bucket", ""),
    }

    for item in checks.values():
        if not item.get("ok"):
            ok = False

    READY_GAUGE.set(1 if ok else 0)
    payload = {"status": "ready" if ok else "not_ready", "checks": checks}
    return JSONResponse(payload, status_code=200 if ok else 503)


def _check_database(runtime, request: Request) -> dict[str, Any]:
    settings = runtime.settings
    backend = (settings.job_store_backend or "memory").strip().lower()
    checkpointer = (settings.checkpointer_backend or "memory").strip().lower()
    try:
        pinger = getattr(runtime.job_store, "ping", None)
        if pinger is not None:
            pinger()
        task_store = getattr(request.app.state, "task_store", None)
        task_pinger = getattr(task_store, "ping", None)
        if task_pinger is not None:
            task_pinger()
        if checkpointer == "postgres":
            import psycopg

            with psycopg.connect(normalize_database_url(settings), connect_timeout=5) as conn:
                conn.execute("select 1")
        return {
            "ok": True,
            "job_store": backend,
            "checkpointer": checkpointer,
        }
    except (SupabaseRestError, RuntimeError, Exception) as exc:
        return {
            "ok": False,
            "job_store": backend,
            "checkpointer": checkpointer,
            "error": str(exc),
        }


def _check_storage(runtime) -> dict[str, Any]:
    try:
        pinger = getattr(runtime.storage, "ping", None)
        if pinger is not None:
            pinger()
        return {
            "ok": True,
            "bucket": getattr(runtime.storage, "bucket", ""),
        }
    except (StorageError, Exception) as exc:
        return {
            "ok": False,
            "bucket": getattr(runtime.storage, "bucket", ""),
            "error": str(exc),
        }


def _check_redis(runtime) -> dict[str, Any]:
    if runtime.settings.celery_task_always_eager:
        return {"ok": True, "skipped": True, "reason": "eager celery mode"}
    try:
        import redis

        client = redis.Redis.from_url(runtime.settings.redis_url, socket_connect_timeout=3)
        client.ping()
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
