from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from helpers.config import Settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})
_MAX_TRANSIENT_ATTEMPTS = 3


class SupabaseRestError(RuntimeError):
    pass


class SupabaseRestClient:
    """Pooled PostgREST client using the Supabase service role key."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not settings.supabase_url or not settings.supabase_service_role_key:
            raise SupabaseRestError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required for the Supabase job store"
            )
        self.base_url = settings.supabase_url.rstrip("/") + "/rest/v1"
        api_key = settings.supabase_service_role_key
        self.headers = {
            "apikey": api_key,
            "Content-Type": "application/json",
        }
        # Legacy service_role keys are JWTs. New secret keys (sb_secret_...) go on apikey only.
        if api_key.startswith("eyJ"):
            self.headers["Authorization"] = f"Bearer {api_key}"

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            headers=self.headers,
            timeout=30.0,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            transport=httpx.HTTPTransport(retries=3),
        )

    @staticmethod
    def _is_retryable_request(
        method: str,
        params: dict[str, Any] | None,
        prefer: str | None,
    ) -> bool:
        upper = method.upper()
        if upper in {"GET", "PATCH", "DELETE"}:
            return True
        if upper == "POST" and (
            (params and "on_conflict" in params)
            or (prefer and "merge-duplicates" in prefer)
        ):
            return True
        return False

    def request(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        prefer: str | None = None,
    ) -> Any:
        headers = {"Prefer": prefer} if prefer else None
        can_retry = self._is_retryable_request(method, params, prefer)
        attempts = _MAX_TRANSIENT_ATTEMPTS if can_retry else 1

        response: httpx.Response | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = self._client.request(
                    method,
                    f"/{table.lstrip('/')}",
                    headers=headers,
                    params=params,
                    json=json,
                )
            except httpx.TransportError as exc:
                if attempt >= attempts:
                    raise SupabaseRestError(f"Supabase {method} {table} transport error: {exc}") from exc
                logger.warning("Supabase %s %s transport error (attempt %s): %s", method, table, attempt, exc)
                time.sleep(0.25 * attempt)
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts:
                logger.warning(
                    "Supabase %s %s returned %s (attempt %s); retrying",
                    method,
                    table,
                    response.status_code,
                    attempt,
                )
                time.sleep(0.25 * attempt)
                continue
            break

        assert response is not None
        if response.status_code >= 400:
            raise SupabaseRestError(
                f"Supabase {method} {table} failed ({response.status_code}): {response.text}"
            )
        if not response.content:
            return None
        return response.json()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
