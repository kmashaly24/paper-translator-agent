from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, TypeVar

from langsmith import traceable
from pydantic import BaseModel, ValidationError

from helpers.config import Settings
from stores.llm.LLMInterface import LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def gemini_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Gemini Developer API rejects JSON Schema additionalProperties."""

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                key: strip(value)
                for key, value in node.items()
                if key not in {"additionalProperties", "title"}
            }
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    return strip(schema.model_json_schema())


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client
        self._async_client = None
        self._semaphore: asyncio.Semaphore | None = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required")
        from google import genai
        from google.genai import types
        from langsmith.wrappers import wrap_gemini

        self._client = wrap_gemini(
            genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(
                        initial_delay=1.0,
                        attempts=max(self.settings.gemini_max_retries, 1),
                        http_status_codes=[408, 429, 500, 502, 503, 504],
                    ),
                    timeout=120_000,
                ),
            )
        )
        return self._client

    @traceable(name="gemini_generate_text", run_type="llm")
    def generate_text(
        self,
        prompt: str,
        *,
        quality: bool = False,
        temperature: float = 0.2,
    ) -> str:
        model = self.settings.gemini_quality_model if quality else self.settings.gemini_model
        return self._generate(prompt, model=model, temperature=temperature, schema=None)

    @traceable(name="gemini_generate_structured", run_type="llm")
    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ) -> T:
        model = self.settings.gemini_quality_model if quality else self.settings.gemini_model
        last_error: Exception | None = None
        for attempt in range(1, self.settings.gemini_max_retries + 1):
            try:
                raw = self._generate(
                    prompt,
                    model=model,
                    temperature=temperature,
                    schema=schema,
                )
                return schema.model_validate_json(raw)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning("Structured Gemini output failed on attempt %s: %s", attempt, exc)
                time.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"Gemini structured output failed: {last_error}") from last_error

    def _generate(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        schema: type[BaseModel] | None,
    ) -> str:
        from google.genai import types

        client = self._ensure_client()
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = gemini_json_schema(schema)

        last_error: Exception | None = None
        for attempt in range(1, self.settings.gemini_max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Empty Gemini response")
                return text
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("Gemini call failed on attempt %s: %s", attempt, exc)
                if attempt >= self.settings.gemini_max_retries:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"Gemini request failed: {last_error}") from last_error

    def _ensure_async_client(self) -> Any:
        if self._async_client is not None:
            return self._async_client
        if self._client is not None and hasattr(self._client, "aio"):
            self._async_client = self._client
            return self._async_client
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required")
        from google import genai

        self._async_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._async_client

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(max(1, self.settings.gemini_max_concurrency))
        return self._semaphore

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        text = str(exc).lower()
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if status in {429, 500, 502, 503, 504}:
            return True
        return any(token in text for token in ("429", "500", "502", "503", "504", "unavailable", "resource_exhausted"))

    async def generate_text_async(
        self,
        prompt: str,
        *,
        quality: bool = False,
        temperature: float = 0.2,
    ) -> str:
        model = self.settings.gemini_quality_model if quality else self.settings.gemini_model
        return await self._generate_async(prompt, model=model, temperature=temperature, schema=None)

    async def generate_structured_async(
        self,
        prompt: str,
        schema: type[T],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ) -> T:
        model = self.settings.gemini_quality_model if quality else self.settings.gemini_model
        last_error: Exception | None = None
        for attempt in range(1, self.settings.gemini_max_retries + 1):
            try:
                raw = await self._generate_async(
                    prompt,
                    model=model,
                    temperature=temperature,
                    schema=schema,
                )
                return schema.model_validate_json(raw)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning("Async structured Gemini output failed on attempt %s: %s", attempt, exc)
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"Gemini structured output failed: {last_error}") from last_error

    async def _generate_async(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        schema: type[BaseModel] | None,
    ) -> str:
        from google.genai import types

        client = self._ensure_async_client()
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = gemini_json_schema(schema)

        last_error: Exception | None = None
        for attempt in range(1, self.settings.gemini_max_retries + 1):
            try:
                async with self._get_semaphore():
                    response = await client.aio.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Empty Gemini response")
                return text
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("Async Gemini call failed on attempt %s: %s", attempt, exc)
                if attempt >= self.settings.gemini_max_retries or not self._is_retryable(exc):
                    if attempt >= self.settings.gemini_max_retries:
                        break
                    if not self._is_retryable(exc) and not isinstance(exc, ValueError):
                        break
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"Gemini request failed: {last_error}") from last_error
