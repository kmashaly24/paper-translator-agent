"""Structural protocols for core runtime dependencies."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class JobStoreProtocol(Protocol):
    def create(self, job_id: str, source_key: str, storage_bucket: str = "") -> Any: ...

    def get(self, job_id: str) -> Any | None: ...

    def update(self, job_id: str, **fields: Any) -> Any: ...

    def cache_get(self, job_id: str, key: str) -> Any: ...

    def cache_set(self, job_id: str, key: str, value: Any) -> None: ...

    def ping(self) -> bool: ...


@runtime_checkable
class TranslatorLLMProtocol(Protocol):
    def extract_prerequisites(self, markdown: str) -> list[Any]: ...

    def generate_style_variants(self, paragraph: str, target_language: str) -> Any: ...

    def translate_section(
        self,
        section_markdown: str,
        *,
        style: Any,
        glossary: dict[str, str],
        unknown_prerequisites: list[Any],
        target_language: str,
    ) -> Any: ...


@runtime_checkable
class PdfParserProtocol(Protocol):
    def parse_and_store(self, job_id: str, pdf_bytes: bytes) -> Any: ...


@runtime_checkable
class PdfRendererProtocol(Protocol):
    def render(
        self,
        job_id: str,
        markdown_text: str,
        media: list[dict[str, Any]] | None = None,
        *,
        figure_manifest: list[dict[str, Any]] | None = None,
        table_manifest: list[dict[str, Any]] | None = None,
        math_manifest: list[dict[str, Any]] | None = None,
    ) -> bytes: ...
