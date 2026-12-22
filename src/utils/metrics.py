from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
)
READY_GAUGE = Gauge(
    "translator_ready",
    "1 when the API readiness checks pass",
)


class PrometheusMiddleware:
    """Pure-ASGI Prometheus metrics middleware with bounded route-template labels."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "UNKNOWN")
        start = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            endpoint = getattr(route, "path", None) or "unmatched"
            elapsed = time.perf_counter() - start
            REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(elapsed)
            REQUEST_COUNT.labels(
                method=method,
                endpoint=endpoint,
                status=str(status_code),
            ).inc()


def setup_metrics(app: FastAPI, settings=None) -> None:
    from helpers.config import get_settings

    resolved = settings or get_settings()
    if not resolved.metrics_enabled:
        return

    app.add_middleware(PrometheusMiddleware)
    metrics_path = resolved.metrics_path or "/metrics"

    @app.get(metrics_path, include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
