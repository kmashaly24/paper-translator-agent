from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

from langsmith import traceable
from pydantic import BaseModel, ValidationError

from helpers.config import Settings
from helpers.retry import retry_sync
from stores.llm.LLMInterface import LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json_payload(text: str) -> str:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned
    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    starts = [index for index in (start_obj, start_arr) if index >= 0]
    if not starts:
        return cleaned
    start = min(starts)
    end_obj = cleaned.rfind("}")
    end_arr = cleaned.rfind("]")
    end = max(end_obj, end_arr)
    if end > start:
        return cleaned[start : end + 1]
    return cleaned


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self.settings.openai_api_key or (
            "ollama" if self.settings.openai_base_url else ""
        )
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required")
        from langsmith.wrappers import wrap_openai
        from openai import OpenAI

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.settings.openai_timeout_seconds,
            "max_retries": 0,
        }
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url.rstrip("/")
        self._client = wrap_openai(OpenAI(**kwargs))
        return self._client

    @traceable(name="openai_generate_text", run_type="llm")
    def generate_text(
        self,
        prompt: str,
        *,
        quality: bool = False,
        temperature: float = 0.2,
    ) -> str:
        model = self.settings.openai_quality_model if quality else self.settings.openai_model
        return self._generate(prompt, model=model, temperature=temperature, schema=None)

    @traceable(name="openai_generate_structured", run_type="llm")
    def generate_structured(  # type: ignore[override]
        self,
        prompt: str,
        schema: type[T],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ) -> T:
        model = self.settings.openai_quality_model if quality else self.settings.openai_model

        def attempt_call() -> T:
            raw = self._generate(
                prompt,
                model=model,
                temperature=temperature,
                schema=schema,
            )
            return schema.model_validate_json(extract_json_payload(raw))

        try:
            return retry_sync(
                attempt_call,
                attempts=self.settings.llm_max_retries,
                retry_on=lambda exc: isinstance(exc, (ValidationError, json.JSONDecodeError, ValueError)),
                on_retry=lambda n, exc: logger.warning(
                    "Structured OpenAI output failed on attempt %s: %s", n, exc
                ),
            )
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"OpenAI structured output failed: {exc}") from exc

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status in {408, 429, 500, 502, 503, 504}
        if isinstance(exc, (ValueError, TimeoutError, ConnectionError, OSError)):
            return True
        text = str(exc).lower()
        return any(tok in text for tok in ("429", "500", "502", "503", "504", "timeout", "connection"))

    def _generate(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        schema: type[BaseModel] | None,
    ) -> str:
        client = self._ensure_client()

        def attempt_call() -> str:
            kwargs: dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if self.settings.openai_disable_reasoning:
                # Ollama maps reasoning_effort=none to think=false on /v1/chat/completions.
                kwargs["reasoning_effort"] = "none"
                if self.settings.openai_base_url:
                    kwargs["extra_body"] = {"think": False}
            if schema is not None:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                        "strict": False,
                    },
                }
            response = client.chat.completions.create(**kwargs)
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("Empty OpenAI response")
            return text

        try:
            return retry_sync(
                attempt_call,
                attempts=self.settings.llm_max_retries,
                retry_on=self._is_retryable,
                on_retry=lambda n, exc: logger.warning("OpenAI call failed on attempt %s: %s", n, exc),
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"OpenAI request failed: {exc}") from exc
