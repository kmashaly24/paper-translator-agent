from __future__ import annotations

from dataclasses import dataclass, field

from controllers.ProcessController import TranslationChunkResult
from routes.schemes.prerequisites import PrerequisiteItem
from routes.schemes.styles import StyleVariant, StyleVariantExtraction
from stores.llm.templates.translator import STYLE_SPECS
from utils.pdf_parser import MediaItem, ParseResult
from utils.prerequisite_filter import filter_prerequisites


class FakeStorage:
    def __init__(self, bucket: str = "paper-translator") -> None:
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}

    def job_key(self, job_id: str, *parts: str) -> str:
        suffix = "/".join(part.strip("/") for part in parts if part)
        return f"jobs/{job_id}/{suffix}" if suffix else f"jobs/{job_id}"

    def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.objects[key] = data
        self.content_types[key] = content_type
        return key

    def download(self, key: str) -> bytes:
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]

    def exists(self, key: str) -> bool:
        return key in self.objects

    def ping(self) -> bool:
        return True

    def validate_key(self, key: str, job_id: str | None = None) -> str:
        if job_id and not key.startswith(f"jobs/{job_id}/"):
            raise ValueError("Storage key must stay under this job prefix")
        return key

    async def upload_files_parallel(self, items, concurrency=None):
        results = []
        for item in items:
            try:
                self.upload(item["key"], item["data"], item.get("content_type") or "application/octet-stream")
                results.append({"key": item["key"], "ok": True})
            except Exception as exc:
                results.append({"key": item["key"], "ok": False, "error": str(exc)})
        return {
            "results": results,
            "succeeded": [item for item in results if item["ok"]],
            "failed": [item for item in results if not item["ok"]],
        }

    async def download_files_parallel(self, keys, concurrency=None, dest_dir=None):
        results = []
        for key in keys:
            try:
                results.append({"key": key, "ok": True, "data": self.download(key)})
            except Exception as exc:
                results.append({"key": key, "ok": False, "error": str(exc)})
        return {
            "results": results,
            "succeeded": [item for item in results if item["ok"]],
            "failed": [item for item in results if not item["ok"]],
        }

    def generate_presigned_url(
        self,
        key: str,
        method: str = "get_object",
        expires_in: int | None = None,
        content_type: str | None = None,
    ) -> str:
        return f"https://storage.test/{method}/{key}"


class FakePdfParser:
    def __init__(self, storage: FakeStorage) -> None:
        self.storage = storage

    def parse_and_store(self, job_id: str, pdf_bytes: bytes) -> ParseResult:
        markdown = (
            "# Attention Is Useful\n\n"
            "We train a GRU encoder with InfoNCE Loss and scale attention by d_k. "
            "The objective uses KL Divergence against the teacher distribution.\n\n"
            "![figure](local-fig.png)\n"
        )
        key = self.storage.job_key(job_id, "images", "fig_001.png")
        self.storage.upload(key, b"fake-png", content_type="image/png")
        placeholder = "{{FIG_001}}"
        markdown = markdown.replace("![figure](local-fig.png)", placeholder)
        source_md_key = self.storage.job_key(job_id, "source.md")
        self.storage.upload(source_md_key, markdown.encode("utf-8"), "text/markdown")
        media = [
            MediaItem(
                image_id="fig_001",
                key=key,
                placeholder=placeholder,
                original_ref="local-fig.png",
            )
        ]
        return ParseResult(
            markdown=markdown,
            media=media,
            source_md_key=source_md_key,
            figure_manifest=[media[0].to_dict()],
            sections=[
                {"title": "Attention Is Useful", "markdown": markdown, "skip_translation": False}
            ],
        )


class FakePdfRenderer:
    def render(self, job_id: str, markdown_text: str, media: list[dict] | None = None, **kwargs) -> bytes:
        return f"%PDF-FAKE%\n{markdown_text}".encode("utf-8")


@dataclass
class FakeLLM:
    extract_calls: int = 0
    style_calls: int = 0
    translate_calls: int = 0
    last_unknown: list[str] = field(default_factory=list)

    def extract_prerequisites(self, markdown: str) -> list[PrerequisiteItem]:
        self.extract_calls += 1
        raw = [
            PrerequisiteItem(
                id="gru",
                name="GRU",
                category="architecture",
                evidence_quote="We train a GRU encoder",
                why_needed="The encoder architecture is a GRU.",
            ),
            PrerequisiteItem(
                id="infonce",
                name="InfoNCE Loss",
                category="loss_or_metric",
                evidence_quote="with InfoNCE Loss",
                why_needed="Training uses the InfoNCE objective.",
            ),
            PrerequisiteItem(
                id="dk",
                name="d_k",
                category="notation",
                evidence_quote="scale attention by d_k",
                why_needed="Attention scores are scaled by d_k.",
            ),
            PrerequisiteItem(
                id="ml",
                name="Machine Learning",
                category="domain_technique",
                evidence_quote="We train a GRU encoder",
                why_needed="This umbrella label must be rejected.",
            ),
        ]
        return filter_prerequisites(raw)

    def generate_style_variants(self, paragraph: str, target_language: str) -> StyleVariantExtraction:
        self.style_calls += 1
        variants = [
            StyleVariant(
                id=spec["id"],
                name=spec["name"],
                description=spec["description"],
                translated_paragraph=f"{spec['id']}::{paragraph[:40]}",
            )
            for spec in STYLE_SPECS
        ]
        return StyleVariantExtraction(source_paragraph=paragraph, variants=variants)

    def translate_section(
        self,
        section_markdown: str,
        *,
        style: StyleVariant,
        glossary: dict[str, str],
        unknown_prerequisites: list[PrerequisiteItem],
        target_language: str,
    ) -> TranslationChunkResult:
        self.translate_calls += 1
        self.last_unknown = [item.name for item in unknown_prerequisites]
        updated = dict(glossary)
        updated["GRU"] = "GRU"
        return TranslationChunkResult(
            translated_markdown=f"{style.id}\n{section_markdown}",
            glossary=updated,
        )

    def explain_unknown_prerequisites(self, unknown_prerequisites: list[PrerequisiteItem]) -> dict[str, str]:
        return {
            item.name: f"شرح عربي للمصطلح ({item.name})"
            for item in unknown_prerequisites
        }
