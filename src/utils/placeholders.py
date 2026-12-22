from __future__ import annotations

import re
from typing import Any

PLACEHOLDER_RE = re.compile(r"\{\{(FIG|TABLE|MATH)_(\d{3})\}\}")
STANDALONE_PLACEHOLDER_RE = re.compile(r"(?m)^\s*\{\{(FIG|TABLE|MATH)_(\d{3})\}\}\s*$")
IMAGE_PLACEHOLDER_RE = re.compile(r"\[Image Placeholder:[^\]]*\]", re.IGNORECASE)
LEGACY_FIG_RE = re.compile(r"!\[(fig_\d+)\]\([^)]+\)", re.IGNORECASE)


def fig_token(index: int) -> str:
    return f"{{{{FIG_{index:03d}}}}}"


def table_token(index: int) -> str:
    return f"{{{{TABLE_{index:03d}}}}}"


def math_token(index: int) -> str:
    return f"{{{{MATH_{index:03d}}}}}"


def extract_placeholders(text: str) -> list[str]:
    return [match.group(0) for match in PLACEHOLDER_RE.finditer(text or "")]


def protect_tokens(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        key = f"@@PH_{len(mapping) + 1:03d}@@"
        mapping[key] = token
        return key

    return PLACEHOLDER_RE.sub(replace, text or ""), mapping


def restore_tokens(text: str, mapping: dict[str, str]) -> str:
    restored = text or ""
    for key, token in mapping.items():
        restored = restored.replace(key, token)
    return restored


def missing_placeholders(source: str, translated: str) -> list[str]:
    source_tokens = extract_placeholders(source)
    translated_tokens = set(extract_placeholders(translated))
    return [token for token in source_tokens if token not in translated_tokens]


def repair_inline_placeholders(translated: str) -> str:
    """Keep only standalone {{TABLE_XXX}} / {{FIG_XXX}} tokens. Inline mentions stay text."""

    def replace(match: re.Match[str]) -> str:
        start, end = match.span()
        line_start = translated.rfind("\n", 0, start) + 1
        line_end = translated.find("\n", end)
        if line_end < 0:
            line_end = len(translated)
        line = translated[line_start:line_end].strip()
        if line == match.group(0):
            return match.group(0)
        kind = match.group(1)
        number = int(match.group(2))
        if kind == "TABLE":
            return f"Table {number}"
        if kind == "FIG":
            return f"Figure {number}"
        return match.group(0)

    return PLACEHOLDER_RE.sub(replace, translated or "")


def restore_missing_placeholders(source: str, translated: str) -> str:
    missing = missing_placeholders(source, translated)
    if not missing:
        return translated
    suffix = "\n\n".join(missing)
    return (translated or "").rstrip() + "\n\n" + suffix + "\n"


def strip_invented_image_placeholders(text: str, allowed_tokens: set[str]) -> str:
    cleaned = IMAGE_PLACEHOLDER_RE.sub("", text or "")

    def keep_legacy(match: re.Match[str]) -> str:
        image_id = match.group(1).upper().replace("FIG_", "FIG_")
        token = "{{" + image_id.upper().replace("FIG_", "FIG_") + "}}"
        # legacy fig_001 -> {{FIG_001}}
        digits = re.search(r"(\d+)", match.group(1))
        if digits:
            token = fig_token(int(digits.group(1)))
        return token if token in allowed_tokens else ""

    return LEGACY_FIG_RE.sub(keep_legacy, cleaned)


def unescape_html_entities(text: str) -> str:
    import html

    cleaned = text or ""
    cleaned = (
        cleaned.replace("&n;lt;", "<")
        .replace("&n;lt", "<")
        .replace("&n;gt;", ">")
        .replace("&n;gt", ">")
        .replace("&n;amp;", "&")
        .replace("&n;amp", "&")
        .replace("&amp;lt;", "<")
        .replace("&amp;gt;", ">")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
    )
    cleaned = re.sub(r"&n;?lt;?", "<", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"&n;?gt;?", ">", cleaned, flags=re.IGNORECASE)
    for _ in range(3):
        unescaped = html.unescape(cleaned)
        if unescaped == cleaned:
            break
        cleaned = unescaped
    return cleaned


def unescape_llm_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) > 1:
        cleaned = cleaned[1:-1]
    cleaned = cleaned.replace("\\n", "\n").replace("\\t", "\t")
    cleaned = cleaned.replace('\\"', '"').replace("\\'", "'")
    cleaned = cleaned.replace("\\$", "$")
    cleaned = re.sub(r"\\{2,}\$", "$", cleaned)
    cleaned = cleaned.replace('",', "")
    cleaned = unescape_html_entities(cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.strip()


def allowed_figure_tokens(figure_manifest: list[dict[str, Any]] | None) -> set[str]:
    tokens: set[str] = set()
    for item in figure_manifest or []:
        token = item.get("placeholder") or item.get("token")
        if token:
            tokens.add(token)
        image_id = str(item.get("image_id") or "")
        digits = re.search(r"(\d+)", image_id)
        if digits:
            tokens.add(fig_token(int(digits.group(1))))
    return tokens
