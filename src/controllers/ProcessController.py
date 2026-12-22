from __future__ import annotations

import re

from langsmith import traceable
from pydantic import BaseModel, Field

from helpers.config import Settings
from stores.llm.templates.translator import (
    STYLE_SPECS,
    render_explain_prerequisites,
    render_frozen_glossary,
    render_prerequisite_extraction,
    render_style_variant,
    render_style_variants,
    render_translate_section,
)
from utils.placeholders import unescape_llm_text
from routes.schemes.prerequisites import PrerequisiteExtraction, PrerequisiteItem
from routes.schemes.styles import StyleVariant, StyleVariantExtraction
from stores.llm.LLMInterface import LLMProvider
from utils.prerequisite_filter import filter_prerequisites
from utils.qa_validator import ARABIC_ONLY_REMINDER, contains_cjk, strip_cjk


class GlossaryEntry(BaseModel):
    """One source-to-target glossary mapping produced during translation."""

    source: str = Field(
        description="Original technical term as it appears in the paper, usually English.",
        examples=["InfoNCE Loss"],
    )
    target: str = Field(
        description="Preferred translation or transliteration of the source term.",
        examples=["خسارة InfoNCE"],
    )


class PrerequisiteExplanation(BaseModel):
    term: str = Field(description="Original English prerequisite term.")
    explanation_ar: str = Field(
        description="Clean Arabic explanation that keeps the English term in parentheses.",
    )


class PrerequisiteExplanationBatch(BaseModel):
    items: list[PrerequisiteExplanation] = Field(
        default_factory=list,
        description="Arabic explanations for unknown prerequisites.",
    )


class FrozenGlossaryExtraction(BaseModel):
    entries: list[GlossaryEntry] = Field(
        default_factory=list,
        description="Canonical source-to-target glossary entries frozen before parallel translation.",
    )


class GeminiTranslationChunk(BaseModel):
    """Structured LLM output for one translated Markdown chunk."""

    translated_markdown: str = Field(
        description=(
            "Translated Markdown for this chunk. Preserve headings, lists, equations, "
            "citations, and image placeholders. Inject explanation quote blocks for "
            "unknown prerequisites."
        ),
    )
    glossary_entries: list[GlossaryEntry] = Field(
        default_factory=list,
        description="Updated glossary entries discovered or reused in this chunk.",
    )


class TranslationChunkResult(BaseModel):
    """Normalized translation result after merging chunk glossaries."""

    translated_markdown: str = Field(
        description="Full translated Markdown for the section or paper.",
    )
    glossary: dict[str, str] = Field(
        default_factory=dict,
        description="Merged glossary mapping source terms to target terms.",
    )


class TranslatorLLM:
    """Domain LLM operations shared by every provider."""

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def chunk_markdown(self, markdown: str, max_tokens: int | None = None) -> list[str]:
        budget = max_tokens or self.settings.llm_max_input_tokens
        if self.estimate_tokens(markdown) <= budget:
            return [markdown]

        blocks = re.split(r"(?=\n#{1,3} )", markdown)
        chunks: list[str] = []
        current = ""
        for block in blocks:
            candidate = f"{current}{block}" if current else block
            if current and self.estimate_tokens(candidate) > budget:
                chunks.extend(self._split_oversized(current, budget))
                current = block
            else:
                current = candidate
        if current:
            chunks.extend(self._split_oversized(current, budget))
        return _merge_short_heading_chunks([chunk for chunk in chunks if chunk.strip()])

    def _split_oversized(self, text: str, budget: int) -> list[str]:
        if self.estimate_tokens(text) <= budget:
            return [text]
        paragraphs = re.split(r"\n\s*\n", text)
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if current and self.estimate_tokens(candidate) > budget:
                chunks.append(current)
                current = paragraph
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    @traceable(name="extract_prerequisites", run_type="chain")
    def extract_prerequisites(self, markdown: str) -> list[PrerequisiteItem]:
        excerpt = self._bounded_text(markdown, self.settings.llm_max_input_tokens)
        max_items = max(1, self.settings.prerequisite_max_items)
        prompt = render_prerequisite_extraction(excerpt, max_items=max_items)
        extracted = self.provider.generate_structured(prompt, PrerequisiteExtraction)
        return filter_prerequisites(extracted.items)[:max_items]

    @traceable(name="generate_style_variants", run_type="chain")
    def generate_style_variants(self, paragraph: str, target_language: str) -> StyleVariantExtraction:
        prompt = render_style_variants(paragraph, target_language)
        result = self.provider.generate_structured(prompt, StyleVariantExtraction)
        by_id = {variant.id: variant for variant in result.variants}
        variants: list[StyleVariant] = []
        for spec in STYLE_SPECS:
            existing = by_id.get(spec["id"])
            if existing is None:
                raise RuntimeError(f"Missing style variant: {spec['id']}")
            variants.append(
                StyleVariant(
                    id=spec["id"],
                    name=existing.name or spec["name"],
                    description=existing.description or spec["description"],
                    translated_paragraph=existing.translated_paragraph,
                )
            )
        return StyleVariantExtraction(source_paragraph=paragraph, variants=variants)

    async def generate_style_variants_async(
        self, paragraph: str, target_language: str
    ) -> StyleVariantExtraction:
        import asyncio

        async def one(spec: dict[str, str]) -> StyleVariant:
            prompt = render_style_variant(
                paragraph,
                target_language,
                spec["id"],
                spec["name"],
                spec["description"],
            )
            if hasattr(self.provider, "generate_structured_async"):
                variant = await self.provider.generate_structured_async(prompt, StyleVariant)
            else:
                variant = await asyncio.to_thread(self.provider.generate_structured, prompt, StyleVariant)
            return StyleVariant(
                id=spec["id"],
                name=variant.name or spec["name"],
                description=variant.description or spec["description"],
                translated_paragraph=variant.translated_paragraph,
            )

        variants = await asyncio.gather(*[one(spec) for spec in STYLE_SPECS])
        return StyleVariantExtraction(source_paragraph=paragraph, variants=list(variants))

    async def build_frozen_glossary_async(
        self,
        markdown: str,
        prerequisite_terms: list[str],
    ) -> dict[str, str]:
        excerpt = self._bounded_text(markdown, self.settings.llm_max_input_tokens)
        prompt = render_frozen_glossary(excerpt, prerequisite_terms)
        if hasattr(self.provider, "generate_structured_async"):
            extracted = await self.provider.generate_structured_async(prompt, FrozenGlossaryExtraction)
        else:
            extracted = self.provider.generate_structured(prompt, FrozenGlossaryExtraction)
        glossary: dict[str, str] = {}
        for entry in extracted.entries:
            if entry.source and entry.target and entry.source not in glossary:
                glossary[entry.source] = entry.target
        return glossary

    @traceable(name="translate_section", run_type="chain")
    def translate_section(
        self,
        section_markdown: str,
        *,
        style: StyleVariant,
        glossary: dict[str, str],
        unknown_prerequisites: list[PrerequisiteItem],
        target_language: str,
    ) -> TranslationChunkResult:
        chunks = self.chunk_markdown(section_markdown)
        translated_parts: list[str] = []
        merged_glossary = dict(glossary)
        unknown_payload = [item.model_dump() for item in unknown_prerequisites]

        for chunk in chunks:
            prompt = render_translate_section(
                section=chunk,
                target_language=target_language,
                style_id=style.id,
                style_name=style.name,
                style_description=style.description,
                style_example=style.translated_paragraph,
                glossary=merged_glossary,
                unknown_prerequisites=unknown_payload,
            )
            result = self._translate_chunk(prompt)
            translated_parts.append(unescape_llm_text(result.translated_markdown))
            merged_glossary.update(
                {entry.source: entry.target for entry in result.glossary_entries if entry.source}
            )
        return TranslationChunkResult(
            translated_markdown="\n\n".join(translated_parts).strip(),
            glossary=merged_glossary,
        )

    async def translate_section_async(
        self,
        section_markdown: str,
        *,
        style: StyleVariant,
        glossary: dict[str, str],
        unknown_prerequisites: list[PrerequisiteItem],
        target_language: str,
    ) -> TranslationChunkResult:
        import asyncio

        chunks = self.chunk_markdown(section_markdown)
        translated_parts: list[str] = []
        frozen = dict(glossary)
        unknown_payload = [item.model_dump() for item in unknown_prerequisites]

        for chunk in chunks:
            prompt = render_translate_section(
                section=chunk,
                target_language=target_language,
                style_id=style.id,
                style_name=style.name,
                style_description=style.description,
                style_example=style.translated_paragraph,
                glossary=frozen,
                unknown_prerequisites=unknown_payload,
            )
            result = await self._translate_chunk_async(prompt)
            translated_parts.append(unescape_llm_text(result.translated_markdown))
        return TranslationChunkResult(
            translated_markdown="\n\n".join(translated_parts).strip(),
            glossary=frozen,
        )

    @traceable(name="explain_unknown_prerequisites", run_type="chain")
    def explain_unknown_prerequisites(
        self, unknown_prerequisites: list[PrerequisiteItem]
    ) -> dict[str, str]:
        if not unknown_prerequisites:
            return {}
        payload = [item.model_dump() for item in unknown_prerequisites]
        prompt = render_explain_prerequisites(payload)
        try:
            result = self.provider.generate_structured(
                prompt,
                PrerequisiteExplanationBatch,
                quality=True,
                temperature=self.settings.llm_temperature,
            )
            explained = {
                item.term: unescape_llm_text(item.explanation_ar)
                for item in result.items
                if item.term and item.explanation_ar
            }
        except Exception:
            explained = {}
        from utils.enrichment import arabic_fallback_explanation

        for item in unknown_prerequisites:
            explained.setdefault(
                item.name, arabic_fallback_explanation(item.name, item.why_needed)
            )
        return explained

    def _translate_chunk(self, prompt: str) -> GeminiTranslationChunk:
        result = self.provider.generate_structured(
            prompt,
            GeminiTranslationChunk,
            quality=True,
            temperature=self.settings.llm_temperature,
        )
        if contains_cjk(result.translated_markdown):
            result = self.provider.generate_structured(
                prompt + "\n\n" + ARABIC_ONLY_REMINDER,
                GeminiTranslationChunk,
                quality=True,
                temperature=0.0,
            )
        if contains_cjk(result.translated_markdown):
            result.translated_markdown = strip_cjk(result.translated_markdown)
        return result

    async def _translate_chunk_async(self, prompt: str) -> GeminiTranslationChunk:
        import asyncio

        if hasattr(self.provider, "generate_structured_async"):
            result = await self.provider.generate_structured_async(
                prompt,
                GeminiTranslationChunk,
                quality=True,
                temperature=self.settings.llm_temperature,
            )
        else:
            result = await asyncio.to_thread(
                self.provider.generate_structured,
                prompt,
                GeminiTranslationChunk,
                quality=True,
                temperature=self.settings.llm_temperature,
            )
        if contains_cjk(result.translated_markdown):
            retry_prompt = prompt + "\n\n" + ARABIC_ONLY_REMINDER
            if hasattr(self.provider, "generate_structured_async"):
                result = await self.provider.generate_structured_async(
                    retry_prompt,
                    GeminiTranslationChunk,
                    quality=True,
                    temperature=0.0,
                )
            else:
                result = await asyncio.to_thread(
                    self.provider.generate_structured,
                    retry_prompt,
                    GeminiTranslationChunk,
                    quality=True,
                    temperature=0.0,
                )
        if contains_cjk(result.translated_markdown):
            result.translated_markdown = strip_cjk(result.translated_markdown)
        return result

    def _bounded_text(self, text: str, max_tokens: int) -> str:
        if self.estimate_tokens(text) <= max_tokens:
            return text
        char_budget = max_tokens * 4
        head = text[: int(char_budget * 0.7)]
        tail = text[-int(char_budget * 0.3) :]
        return f"{head}\n\n[...truncated...]\n\n{tail}"


def _merge_short_heading_chunks(chunks: list[str]) -> list[str]:
    merged: list[str] = []
    pending = ""
    for chunk in chunks:
        current = f"{pending}\n\n{chunk}".strip() if pending else chunk
        pending = ""
        if _is_short_heading_chunk(current):
            pending = current
            continue
        merged.append(current)
    if pending:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{pending}".strip()
        else:
            merged.append(pending)
    return merged


def _is_short_heading_chunk(chunk: str) -> bool:
    lines = [line.strip() for line in (chunk or "").splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    line = lines[0]
    return line.startswith("#") or len(line) <= 60
