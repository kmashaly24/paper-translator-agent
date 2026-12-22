import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware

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
JOB_EVENTS = Counter(
    "translator_job_events_total",
    "Translation job lifecycle events",
    ["event"],
)
READY_GAUGE = Gauge(
    "translator_ready",
    "1 when the API readiness checks pass",
)


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        endpoint = request.url.path
        REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(time.time() - start)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(response.status_code),
        ).inc()
        return response


def record_job_event(event: str) -> None:
    JOB_EVENTS.labels(event=event).inc()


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
