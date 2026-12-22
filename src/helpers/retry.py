"""Shared synchronous and asynchronous retry helpers with exponential backoff."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


def default_backoff(attempt: int) -> float:
    return float(min(2 ** (attempt - 1), 8))


def retry_sync(
    fn: Callable[[], T],
    *,
    attempts: int,
    retry_on: Callable[[Exception], bool],
    on_retry: Callable[[int, Exception], None] | None = None,
    backoff: Callable[[int], float] = default_backoff,
) -> T:
    total = max(1, attempts)
    last_error: Exception | None = None
    for attempt in range(1, total + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if on_retry is not None:
                on_retry(attempt, exc)
            if attempt >= total or not retry_on(exc):
                raise
            time.sleep(backoff(attempt))
    assert last_error is not None
    raise last_error


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    retry_on: Callable[[Exception], bool],
    on_retry: Callable[[int, Exception], None] | None = None,
    backoff: Callable[[int], float] = default_backoff,
) -> T:
    total = max(1, attempts)
    last_error: Exception | None = None
    for attempt in range(1, total + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if on_retry is not None:
                on_retry(attempt, exc)
            if attempt >= total or not retry_on(exc):
                raise
            await asyncio.sleep(backoff(attempt))
    assert last_error is not None
    raise last_error
