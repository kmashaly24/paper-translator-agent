"""Structured JSON logging with per-request / per-task job_id correlation."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

job_id_var: ContextVar[str | None] = ContextVar("job_id", default=None)

_HANDLER_MARKER = "_paper_translator_json_handler"


@contextmanager
def bind_job_id(job_id: str | None) -> Iterator[None]:
    token = job_id_var.set(job_id)
    try:
        yield
    finally:
        job_id_var.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Render log records as single-line JSON with optional job_id correlation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        job_id = getattr(record, "job_id", None) or job_id_var.get()
        if job_id:
            payload["job_id"] = job_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Attach a structured JSON stdout handler to the root logger (idempotent)."""
    resolved_level = getattr(logging, (level or "INFO").strip().upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(resolved_level)
    for existing in root.handlers:
        if getattr(existing, _HANDLER_MARKER, False):
            existing.setLevel(resolved_level)
            return
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.setFormatter(JsonLogFormatter())
    setattr(handler, _HANDLER_MARKER, True)
    root.addHandler(handler)
