from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, TypeVar
from weakref import WeakKeyDictionary

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    """Shared contract for Gemini and OpenAI providers."""

    name: str
    settings: Any = None

    def _max_concurrency(self) -> int:
        cfg = getattr(self, "settings", None)
        if cfg is None:
            return 5
        configured = getattr(cfg, "llm_max_concurrency", None)
        if configured is not None:
            return max(1, int(configured))
        return max(1, int(getattr(cfg, "gemini_max_concurrency", 5) or 5))

    def _get_semaphore(self) -> asyncio.Semaphore:
        semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = (
            getattr(self, "_semaphores", None)
        )
        if semaphores is None:
            semaphores = WeakKeyDictionary()
            self._semaphores = semaphores
        loop = asyncio.get_running_loop()
        sem = semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrency())
            semaphores[loop] = sem
        return sem

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        *,
        quality: bool = False,
        temperature: float = 0.2,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ) -> T:
        raise NotImplementedError

    async def generate_text_async(
        self,
        prompt: str,
        *,
        quality: bool = False,
        temperature: float = 0.2,
    ) -> str:
        async with self._get_semaphore():
            return await asyncio.to_thread(
                self.generate_text,
                prompt,
                quality=quality,
                temperature=temperature,
            )

    async def generate_structured_async(
        self,
        prompt: str,
        schema: type[T],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ) -> T:
        async with self._get_semaphore():
            return await asyncio.to_thread(
                self.generate_structured,
                prompt,
                schema,
                quality=quality,
                temperature=temperature,
            )
