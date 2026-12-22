from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    """Shared contract for Gemini and OpenAI providers."""

    name: str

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
        import asyncio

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
        import asyncio

        return await asyncio.to_thread(
            self.generate_structured,
            prompt,
            schema,
            quality=quality,
            temperature=temperature,
        )
