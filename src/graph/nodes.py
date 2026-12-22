from __future__ import annotations

import asyncio
import re
from typing import Any

from langgraph.types import interrupt
from langsmith import traceable

from graph.progress import (
    PROGRESS_AWAITING_PREREQUISITES,
    PROGRESS_AWAITING_STYLE,
    PROGRESS_COMPLETED,
    PROGRESS_PARSE_DONE,
    PROGRESS_PARSE_START,
    PROGRESS_PREREQ_EXTRACT,
    PROGRESS_PREREQUISITES_REVIEWED,
    PROGRESS_RENDER_START,
    PROGRESS_STYLE_GENERATE,
    PROGRESS_STYLE_SELECTED,
    PROGRESS_TRANSLATE_DONE,
    PROGRESS_TRANSLATE_START,
)
from graph.state import TranslatorState
from helpers.async_utils import run_async
from helpers.runtime import Runtime
from models.assets import record_storage_asset, record_storage_assets, save_glossary
from models.enums import JobStatusEnum, StorageEnum
from routes.schemes.hitl import PrerequisiteResumeRequest, StyleResumeRequest
from routes.schemes.prerequisites import PrerequisiteCategory, PrerequisiteItem
from routes.schemes.styles import StyleVariant
from stores.llm.templates.translator import render_caption_translation
from utils.enrichment import inject_prerequisite_explanations, normalize_term
from utils.markdown_sections import HEADING_RE, is_short_heading_text
from utils.parallel import assign_prerequisites_to_sections, gather_indexed
from utils.placeholders import (
    allowed_figure_tokens,
    repair_inline_placeholders,
    restore_missing_placeholders,
    strip_invented_image_placeholders,
    unescape_llm_text,
)
from utils.prerequisite_filter import slugify
from utils.qa_validator import QAValidator, contains_cjk, extract_source_numbers, strip_cjk
from utils.terminology import preserve_technical_terms


def merge_short_heading_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    for section in sections:
        current = dict(section)
        if pending is not None:
            current["markdown"] = f"{pending.get('markdown') or ''}\n\n{current.get('markdown') or ''}".strip()
            pending = None
        if not current.get("skip_translation") and is_short_heading_text(
            str(current.get("markdown") or ""), allow_empty=True
        ):
            pending = current
            continue
        merged.append(current)
    if pending is not None:
        if merged and not merged[-1].get("skip_translation"):
            merged[-1]["markdown"] = f"{merged[-1].get('markdown') or ''}\n\n{pending.get('markdown') or ''}".strip()
        else:
            merged.append(pending)
    return merged


def split_sections(markdown: str) -> list[dict[str, Any]]:
    """Fallback heading splitter used when parsed sections are absent.

    Unlike ``utils.pdf_parser.split_parsed_sections`` (which also splits
    heading-less reference/appendix blocks), this only splits on ``#``–``###``
    headings and marks ``References``/``Bibliography`` with ``skip_translation``.
    """
    matches = list(HEADING_RE.finditer(markdown))
    if not matches:
        return [{"title": "Document", "markdown": markdown.strip()}]

    sections: list[dict[str, Any]] = []
    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            sections.append({"title": "Preamble", "markdown": preamble})

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        block = markdown[match.start() : end].strip()
        if block:
            title = match.group(2).strip()
            sections.append(
                {
                    "title": title,
                    "markdown": block,
                    "skip_translation": title.lower() in {"references", "bibliography"},
                }
            )
    return sections or [{"title": "Document", "markdown": markdown.strip()}]


def pick_representative_paragraph(markdown: str) -> str:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", markdown) if block.strip()]
    candidates = [
        block
        for block in blocks
        if not block.startswith("#")
        and not block.startswith("![")
        and not block.startswith("|")
        and len(block) >= 80
    ]
    if candidates:
        return max(candidates[:8], key=len)
    for block in blocks:
        if not block.startswith("#") and len(block) >= 40:
            return block
    return markdown.strip()[:800]


@traceable(name="parse_and_extract_media", run_type="chain")
def parse_and_extract_media(state: TranslatorState, runtime: Runtime) -> dict[str, Any]:
    job_id = state["job_id"]
    runtime.job_store.update(
        job_id, status=JobStatusEnum.RUNNING, stage="parse_and_extract_media", progress=PROGRESS_PARSE_START
    )
    pdf_bytes = runtime.storage.download(state["source_key"])
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Uploaded file is not a valid PDF")
    parsed = runtime.pdf_parser.parse_and_store(job_id, pdf_bytes)
    figure_manifest = _translate_captions(parsed.figure_manifest, runtime)
    table_manifest = _translate_captions(parsed.table_manifest, runtime)
    sections = parsed.sections or split_sections(parsed.markdown)
    paragraph = pick_representative_paragraph(parsed.markdown)
    assets_to_record: list[dict[str, Any]] = [
        {
            "object_key": state["source_key"],
            "asset_kind": StorageEnum.SOURCE_PDF,
            "content_type": "application/pdf",
        }
    ]
    if parsed.source_md_key:
        assets_to_record.append(
            {
                "object_key": parsed.source_md_key,
                "asset_kind": StorageEnum.SOURCE_MD,
                "content_type": "text/markdown; charset=utf-8",
            }
        )
    for item in parsed.media:
        assets_to_record.append(
            {
                "object_key": item.key,
                "asset_kind": item.kind or StorageEnum.FIGURE,
                "content_type": item.content_type,
            }
        )
    record_storage_assets(runtime, job_id, assets_to_record)
    runtime.job_store.update(
        job_id,
        stage="parse_and_extract_media",
        progress=PROGRESS_PARSE_DONE,
        source_md_key=parsed.source_md_key,
    )
    return {
        "source_md": parsed.markdown,
        "source_md_key": parsed.source_md_key,
        "media": [item.to_dict() for item in parsed.media],
        "figure_manifest": figure_manifest,
        "table_manifest": table_manifest,
        "math_manifest": parsed.math_manifest,
        "sections": sections,
        "representative_paragraph": paragraph,
        "stage": "parse_and_extract_media",
        "progress": PROGRESS_PARSE_DONE,
        "error": None,
    }


@traceable(name="extract_prerequisites_node", run_type="chain")
def extract_prerequisites(state: TranslatorState, runtime: Runtime) -> dict[str, Any]:
    job_id = state["job_id"]
    cached = runtime.job_store.cache_get(job_id, "prerequisites")
    prerequisites = cached or state.get("prerequisites")
    if not prerequisites:
        runtime.job_store.update(
            job_id,
            status=JobStatusEnum.RUNNING,
            stage="extract_prerequisites",
            progress=PROGRESS_PREREQ_EXTRACT,
        )
        items = runtime.llm.extract_prerequisites(state.get("source_md") or "")
        prerequisites = [item.model_dump() for item in items]
        runtime.job_store.cache_set(job_id, "prerequisites", prerequisites)

    payload = {
        "type": "prerequisites",
        "job_id": job_id,
        "items": prerequisites,
        "instructions": "Mark each prerequisite as known or unknown. You may add custom unknown terms.",
    }
    runtime.job_store.update(
        job_id,
        status=JobStatusEnum.AWAITING_PREREQUISITES,
        stage=JobStatusEnum.AWAITING_PREREQUISITES,
        progress=PROGRESS_AWAITING_PREREQUISITES,
        hitl=payload,
    )
    decision_raw = interrupt(payload)
    decision = PrerequisiteResumeRequest.model_validate(decision_raw)

    known_ids = list(dict.fromkeys(decision.known_ids))
    unknown_ids = list(dict.fromkeys(decision.unknown_ids))
    item_ids = {item["id"] for item in prerequisites}
    unknown_ids = [item_id for item_id in unknown_ids if item_id in item_ids]
    known_ids = [item_id for item_id in known_ids if item_id in item_ids]
    unmarked = [item_id for item_id in item_ids if item_id not in set(known_ids) | set(unknown_ids)]
    unknown_ids.extend(unmarked)

    unknown_items = [item for item in prerequisites if item["id"] in set(unknown_ids)]
    for term in decision.custom_unknown_terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        unknown_items.append(
            PrerequisiteItem(
                id=f"custom_{slugify(cleaned)}",
                name=cleaned,
                category=PrerequisiteCategory.domain_technique,
                evidence_quote=cleaned,
                why_needed="The reader marked this custom term as unknown.",
            ).model_dump()
        )

    runtime.job_store.update(
        job_id, status=JobStatusEnum.RUNNING, hitl=None, progress=PROGRESS_PREREQUISITES_REVIEWED
    )
    return {
        "prerequisites": prerequisites,
        "known_ids": known_ids,
        "unknown_ids": unknown_ids,
        "custom_unknown_terms": decision.custom_unknown_terms,
        "unknown_prerequisites": unknown_items,
        "stage": "prerequisites_reviewed",
        "progress": PROGRESS_PREREQUISITES_REVIEWED,
    }


@traceable(name="generate_style_variants_node", run_type="chain")
def generate_style_variants(state: TranslatorState, runtime: Runtime) -> dict[str, Any]:
    job_id = state["job_id"]
    cached = runtime.job_store.cache_get(job_id, "style_variants")
    variants = cached or state.get("style_variants")
    paragraph = state.get("representative_paragraph") or pick_representative_paragraph(
        state.get("source_md") or ""
    )
    if not variants:
        runtime.job_store.update(
            job_id,
            status=JobStatusEnum.RUNNING,
            stage="generate_style_variants",
            progress=PROGRESS_STYLE_GENERATE,
        )
        if hasattr(runtime.llm, "generate_style_variants_async"):
            extraction = run_async(
                runtime.llm.generate_style_variants_async(
                    paragraph, runtime.settings.target_language
                )
            )
        else:
            extraction = runtime.llm.generate_style_variants(
                paragraph, runtime.settings.target_language
            )
        variants = [variant.model_dump() for variant in extraction.variants]
        runtime.job_store.cache_set(job_id, "style_variants", variants)

    payload = {
        "type": "style",
        "job_id": job_id,
        "source_paragraph": paragraph,
        "variants": variants,
        "instructions": "Select the preferred translation style by style_id.",
    }
    runtime.job_store.update(
        job_id,
        status=JobStatusEnum.AWAITING_STYLE,
        stage=JobStatusEnum.AWAITING_STYLE,
        progress=PROGRESS_AWAITING_STYLE,
        hitl=payload,
    )
    decision_raw = interrupt(payload)
    decision = StyleResumeRequest.model_validate(decision_raw)
    selected = next((item for item in variants if item["id"] == decision.style_id), None)
    if selected is None:
        raise ValueError(f"Unknown style_id: {decision.style_id}")

    runtime.job_store.update(
        job_id, status=JobStatusEnum.RUNNING, hitl=None, progress=PROGRESS_STYLE_SELECTED
    )
    return {
        "style_variants": variants,
        "selected_style_id": selected["id"],
        "selected_style": selected,
        "stage": "style_selected",
        "progress": PROGRESS_STYLE_SELECTED,
    }


@traceable(name="translate_and_enrich", run_type="chain")
def translate_and_enrich(state: TranslatorState, runtime: Runtime) -> dict[str, Any]:
    job_id = state["job_id"]
    runtime.job_store.update(
        job_id, status=JobStatusEnum.RUNNING, stage="translate_and_enrich", progress=PROGRESS_TRANSLATE_START
    )
    style = StyleVariant.model_validate(state["selected_style"])
    unknown = [
        PrerequisiteItem.model_validate(item) for item in state.get("unknown_prerequisites") or []
    ]
    glossary: dict[str, str] = dict(state.get("glossary") or {})
    sections = merge_short_heading_sections(
        state.get("sections") or split_sections(state.get("source_md") or "")
    )
    explanations = dict(state.get("prerequisite_explanations") or {})
    if unknown and not explanations and hasattr(runtime.llm, "explain_unknown_prerequisites"):
        explanations = runtime.llm.explain_unknown_prerequisites(unknown)
    allowed_figs = allowed_figure_tokens(state.get("figure_manifest") or state.get("media") or [])
    section_prereqs = assign_prerequisites_to_sections(sections, unknown)
    if hasattr(runtime.llm, "build_frozen_glossary_async"):
        frozen = run_async(
            runtime.llm.build_frozen_glossary_async(
                _glossary_source_excerpt(state.get("source_md") or "", sections),
                [item.name for item in unknown],
            )
        )
        glossary = {**frozen, **glossary} if glossary else frozen
    glossary = dict(glossary)

    glossary_lower = {
        k.strip().lower(): v.strip() for k, v in glossary.items() if k and v
    }

    def _aliases_for_term(name: str) -> list[str]:
        aliases: list[str] = []
        direct = glossary.get(name) or glossary_lower.get(name.strip().lower())
        if direct:
            aliases.append(direct)
        base = re.sub(r"\s*\([^)]*\)\s*", " ", name).strip().lower()
        if base and base in glossary_lower and glossary_lower[base] not in aliases:
            aliases.append(glossary_lower[base])
        return aliases

    async def translate_one(index: int, section: dict[str, Any]) -> tuple[str, set[str]]:
        source_md = section.get("markdown") or ""
        if section.get("skip_translation"):
            return _references_block(source_md), set()
        assigned_list = list(section_prereqs.get(index) or [])
        assigned_names = set(assigned_list)
        assigned_items = [item for item in unknown if item.name in assigned_names]
        if hasattr(runtime.llm, "translate_section_async"):
            result = await runtime.llm.translate_section_async(
                source_md,
                style=style,
                glossary=glossary,
                unknown_prerequisites=assigned_items,
                target_language=runtime.settings.target_language,
            )
        else:
            result = await asyncio.to_thread(
                runtime.llm.translate_section,
                source_md,
                style=style,
                glossary=glossary,
                unknown_prerequisites=assigned_items,
                target_language=runtime.settings.target_language,
            )
        translated = unescape_llm_text(result.translated_markdown)
        translated = preserve_technical_terms(source_md, translated)
        translated = strip_invented_image_placeholders(translated, allowed_figs)
        translated = repair_inline_placeholders(translated)
        translated = restore_missing_placeholders(source_md, translated)
        translated = _keep_source_heading(source_md, translated)
        section_explanations = {
            name: explanations[name] for name in assigned_list if name in explanations
        }
        section_aliases = {name: _aliases_for_term(name) for name in section_explanations}
        translated, injected_keys = inject_prerequisite_explanations(
            translated,
            section_explanations,
            aliases=section_aliases,
            fallback_insert=True,
        )
        injected_names = {
            name for name in section_explanations if normalize_term(name) in injected_keys
        }
        return translated, injected_names

    def _make_translate_job(idx: int, sec: dict[str, Any]):
        return lambda: translate_one(idx, sec)

    section_results = run_async(
        gather_indexed(
            [(index, _make_translate_job(index, section)) for index, section in enumerate(sections)]
        )
    )
    translated_sections = [part for part, _ in section_results]
    explained_terms: set[str] = set()
    for _, injected in section_results:
        explained_terms.update(injected)

    # Safety net: guarantee every unknown prerequisite is injected once even if its target section was empty.
    missing_explanations = {
        item.name: explanations[item.name]
        for item in unknown
        if item.name in explanations and item.name not in explained_terms
    }
    if missing_explanations:
        target_idx = next(
            (i for i, sec in enumerate(sections) if not sec.get("skip_translation") and translated_sections[i]),
            0 if translated_sections else -1,
        )
        if target_idx >= 0:
            missing_aliases = {name: _aliases_for_term(name) for name in missing_explanations}
            updated, _ = inject_prerequisite_explanations(
                translated_sections[target_idx],
                missing_explanations,
                aliases=missing_aliases,
                fallback_insert=True,
            )
            translated_sections[target_idx] = updated
            explained_terms.update(missing_explanations.keys())

    runtime.job_store.update(job_id, progress=PROGRESS_TRANSLATE_DONE, stage="translate_and_enrich")

    translated_md = "\n\n".join(part for part in translated_sections if part).strip()
    translated_key = runtime.storage.job_key(job_id, "translated.md")
    runtime.storage.upload(
        translated_key,
        translated_md.encode("utf-8"),
        content_type="text/markdown; charset=utf-8",
    )
    record_storage_asset(
        runtime,
        job_id,
        translated_key,
        asset_kind=StorageEnum.TRANSLATED_MD,
        content_type="text/markdown; charset=utf-8",
    )
    save_glossary(runtime, job_id, glossary)
    runtime.job_store.update(job_id, translated_md_key=translated_key)
    return {
        "glossary": glossary,
        "translated_md": translated_md,
        "translated_md_key": translated_key,
        "prerequisite_explanations": explanations,
        "explained_terms": sorted(explained_terms),
        "stage": "translate_and_enrich",
        "progress": PROGRESS_TRANSLATE_DONE,
    }


@traceable(name="render_pdf_and_upload", run_type="chain")
def render_pdf_and_upload(state: TranslatorState, runtime: Runtime) -> dict[str, Any]:
    job_id = state["job_id"]
    runtime.job_store.update(
        job_id, status=JobStatusEnum.RUNNING, stage="render_pdf_and_upload", progress=PROGRESS_RENDER_START
    )
    qa = QAValidator().validate_and_fix(
        state.get("translated_md") or "",
        figure_manifest=state.get("figure_manifest") or [],
        table_manifest=state.get("table_manifest") or [],
        source_numbers=extract_source_numbers(state.get("source_md") or ""),
    )
    pdf_bytes = runtime.pdf_renderer.render(
        job_id,
        qa.markdown,
        state.get("media") or [],
        figure_manifest=state.get("figure_manifest") or [],
        table_manifest=state.get("table_manifest") or [],
        math_manifest=state.get("math_manifest") or [],
    )
    output_key = runtime.storage.job_key(job_id, "output.pdf")
    runtime.storage.upload(output_key, pdf_bytes, content_type="application/pdf")
    record_storage_asset(
        runtime,
        job_id,
        output_key,
        asset_kind=StorageEnum.OUTPUT_PDF,
        content_type="application/pdf",
    )
    runtime.job_store.update(
        job_id,
        status=JobStatusEnum.COMPLETED,
        stage=JobStatusEnum.COMPLETED,
        progress=PROGRESS_COMPLETED,
        output_key=output_key,
        hitl=None,
        error=None,
    )
    return {
        "output_key": output_key,
        "translated_md": qa.markdown,
        "qa_issues": [issue.__dict__ for issue in qa.issues],
        "stage": JobStatusEnum.COMPLETED.value,
        "progress": PROGRESS_COMPLETED,
        "error": None,
    }


def _glossary_source_excerpt(markdown: str, sections: list[dict[str, Any]]) -> str:
    headings = [
        str(section.get("title") or "")
        for section in sections
        if section.get("title")
    ]
    abstract = next(
        (
            section.get("markdown") or ""
            for section in sections
            if str(section.get("title") or "").strip().lower() == "abstract"
        ),
        "",
    )
    return "\n".join(headings + [abstract or markdown[:2000]])


_HAS_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_CAPTION_RETRY_SUFFIX = (
    "\n\nSTRICT: Translate the ENTIRE caption above into Arabic. "
    "Do NOT return untranslated English."
)


def _fallback_caption_ar(caption: str) -> str:
    match = re.match(r"(?i)(figure|table)\s*(\d+)\s*[:.\-]?\s*(.*)", caption)
    kind = "الشكل" if match and match.group(1).lower().startswith("fig") else "الجدول"
    number = match.group(2) if match else ""
    rest = match.group(3).strip() if match else caption
    return f"{kind} {number}: {rest}".strip()


def _translate_captions(items: list[dict[str, Any]], runtime: Runtime) -> list[dict[str, Any]]:
    if not items:
        return []
    provider = getattr(runtime.llm, "provider", None)
    needs_arabic = (runtime.settings.target_language or "ar").strip().lower().startswith("ar")

    async def _call_text(prov: Any, prompt: str, *, quality: bool, temperature: float) -> str:
        if hasattr(prov, "generate_text_async"):
            return str(
                await prov.generate_text_async(
                    prompt,
                    quality=quality,
                    temperature=temperature,
                )
            )
        return str(
            await asyncio.to_thread(
                prov.generate_text,
                prompt,
                quality=quality,
                temperature=temperature,
            )
        )

    async def translate_one(item: dict[str, Any]) -> dict[str, Any]:
        caption = (item.get("caption") or "").strip()
        caption_ar = ""
        if caption:
            fallback_ar = _fallback_caption_ar(caption)
            caption_ar = fallback_ar
            if provider is not None:
                prompt = render_caption_translation(caption)
                try:
                    first = await _call_text(
                        provider,
                        prompt,
                        quality=False,
                        temperature=runtime.settings.llm_temperature,
                    )
                    caption_ar = first.strip() or fallback_ar
                    if contains_cjk(caption_ar):
                        retried = await _call_text(
                            provider, prompt, quality=False, temperature=0.0
                        )
                        caption_ar = retried.strip() or caption_ar
                    elif needs_arabic and not _HAS_ARABIC_RE.search(caption_ar):
                        retried = await _call_text(
                            provider,
                            prompt + _ARABIC_CAPTION_RETRY_SUFFIX,
                            quality=True,
                            temperature=0.0,
                        )
                        retried_clean = strip_cjk(retried.strip())
                        if retried_clean and _HAS_ARABIC_RE.search(retried_clean):
                            caption_ar = retried_clean
                        else:
                            caption_ar = fallback_ar
                    caption_ar = strip_cjk(caption_ar)
                except Exception:
                    pass
        updated = dict(item)
        updated["caption_ar"] = caption_ar
        return updated

    def _make_caption_job(entry: dict[str, Any]):
        return lambda: translate_one(entry)

    return run_async(
        gather_indexed([(index, _make_caption_job(item)) for index, item in enumerate(items)])
    )


def _references_block(source_md: str) -> str:
    text = source_md or ""
    heading = re.search(r"(?im)^(#{1,3}\s*)?(references|bibliography)\s*$", text)
    body = text[heading.end() :] if heading else text
    next_heading = re.search(r"(?m)^#{1,3}\s+.+$", body)
    if next_heading:
        body = body[: next_heading.start()]
    body = re.sub(r"(?im)^(#{1,3}\s*)?(references|bibliography)\s*$", "", body, count=1).strip()
    return f"## المراجع (References)\n\n{body}".strip()


def _keep_source_heading(source_md: str, translated: str) -> str:
    source_heading = re.search(r"^(#{1,3}\s+.+)$", source_md or "", re.MULTILINE)
    if not source_heading:
        return translated
    if re.search(r"^(#{1,3}\s+.+)$", translated or "", re.MULTILINE):
        return translated
    return f"{source_heading.group(1)}\n\n{translated}".strip()
