from __future__ import annotations

from typing import Any

import httpx

from helpers.config import Settings


class SupabaseRestError(RuntimeError):
    pass


class SupabaseRestClient:
    """Minimal PostgREST client using the Supabase service role key."""

    def __init__(self, settings: Settings) -> None:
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

    def request(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        prefer: str | None = None,
    ) -> Any:
        headers = dict(self.headers)
        if prefer:
            headers["Prefer"] = prefer
        response = httpx.request(
            method,
            f"{self.base_url}/{table}",
            headers=headers,
            params=params,
            json=json,
            timeout=30.0,
        )
        if response.status_code >= 400:
            raise SupabaseRestError(
                f"Supabase {method} {table} failed ({response.status_code}): {response.text}"
            )
        if not response.content:
            return None
        return response.json()
