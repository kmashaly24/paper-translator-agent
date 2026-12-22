from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from utils.enrichment import dedupe_prereq_blocks
from utils.placeholders import (
    IMAGE_PLACEHOLDER_RE,
    PLACEHOLDER_RE,
    unescape_html_entities,
    unescape_llm_text,
)

logger = logging.getLogger(__name__)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ARABIC_ONLY_REMINDER = (
    "STRICT ARABIC-ONLY REMINDER: Output ONLY Arabic text and original English "
    "technical terms. NEVER output Chinese or CJK characters under any circumstances."
)


def contains_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def strip_cjk(text: str) -> str:
    return CJK_RE.sub("", text or "")

RAW_TABLE_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$", re.MULTILINE)
LITERAL_ESCAPE_RE = re.compile(r"(\\n\\n|\\\$|\$\\\$)")
TRAILING_JSON_RE = re.compile(r'",\s*$')
UNRESOLVED_RE = re.compile(r"\{\{(?:MATH|TABLE|FIG)_")
FLIPPED_NUMBER_HINTS = ("4.28",)  # common BiDi failure of 28.4; QA logs only


@dataclass
class QAIssue:
    code: str
    message: str
    fixed: bool = False


@dataclass
class QAResult:
    markdown: str
    issues: list[QAIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(issue.fixed for issue in self.issues) or not self.issues


class QAValidator:
    """Deterministic sanitizer/validator run before PDF rendering."""

    def validate_and_fix(
        self,
        markdown: str,
        *,
        figure_manifest: list[dict] | None = None,
        table_manifest: list[dict] | None = None,
        source_numbers: list[str] | None = None,
    ) -> QAResult:
        text = unescape_html_entities(unescape_llm_text(markdown or ""))
        issues: list[QAIssue] = []
        if text != (markdown or "").strip() and ("&lt;" in (markdown or "") or "&n;lt" in (markdown or "")):
            issues.append(QAIssue("html_entities", "Unescaped HTML entities before rendering", True))

        if "\\n\\n" in (markdown or "") or LITERAL_ESCAPE_RE.search(markdown or ""):
            issues.append(QAIssue("literal_escapes", "Removed literal escape sequences", True))

        if TRAILING_JSON_RE.search(text):
            text = TRAILING_JSON_RE.sub("", text)
            issues.append(QAIssue("trailing_json", "Removed trailing JSON punctuation", True))

        if IMAGE_PLACEHOLDER_RE.search(text):
            text = IMAGE_PLACEHOLDER_RE.sub("", text)
            issues.append(QAIssue("invented_image_placeholder", "Removed invented image placeholders", True))

        if RAW_TABLE_RE.search(text):
            issues.append(
                QAIssue(
                    "raw_markdown_table",
                    "Raw Markdown table pipes remain; tables should use {{TABLE_*}} placeholders",
                    False,
                )
            )

        allowed = {
            item.get("placeholder")
            for item in (figure_manifest or [])
            if item.get("placeholder")
        }
        unresolved = UNRESOLVED_RE.findall(text)
        if unresolved:
            # Keep unresolved tokens visible for debugging, but record the issue.
            issues.append(
                QAIssue(
                    "unresolved_placeholders",
                    f"Unresolved placeholders remain: {sorted(set(PLACEHOLDER_RE.findall(text)))}",
                    False,
                )
            )

        before = text
        text = strip_duplicate_captions(text, [*(figure_manifest or []), *(table_manifest or [])])
        if text != before:
            issues.append(QAIssue("duplicate_caption", "Removed duplicated figure/table captions", True))

        before = text
        text = dedupe_prereq_blocks(text)
        if text != before:
            issues.append(QAIssue("duplicate_prereq", "Removed duplicate prerequisite callouts", True))

        if self._unbalanced_parentheses(text):
            issues.append(QAIssue("unbalanced_parentheses", "Detected unbalanced parentheses", False))

        for number in source_numbers or []:
            flipped = self._flip_decimal(number)
            if flipped and flipped in text and number not in text:
                issues.append(
                    QAIssue(
                        "flipped_number",
                        f"Possible flipped number {flipped} (expected {number})",
                        False,
                    )
                )

        if contains_cjk(text):
            text = strip_cjk(text)
            issues.append(QAIssue("cjk_leak", "Removed leaked Chinese/CJK characters", True))

        if re.search(r"&lt;|&gt;|&n;lt|&n;gt|\\\$|com\.github", text):
            issues.append(
                QAIssue(
                    "escaped_or_reversed_markup",
                    "Found escaped HTML entities, raw \\$, or reversed URLs",
                    False,
                )
            )

        for issue in issues:
            log = logger.warning if not issue.fixed else logger.info
            log("QA %s: %s", issue.code, issue.message)

        return QAResult(markdown=text.strip() + "\n", issues=issues)

    def validate_html(self, html_text: str) -> list[QAIssue]:
        issues: list[QAIssue] = []
        if re.search(r"&amp;lt;|&amp;gt;|&n;lt;|&n;lt", html_text or ""):
            issues.append(QAIssue("double_escaped_html", "Double-escaped HTML entities in final HTML", False))
        if "\\$" in (html_text or ""):
            issues.append(QAIssue("raw_dollar_escape", "Raw \\$ remains in final HTML", False))
        if "com.github" in (html_text or "") or "com.google@" in (html_text or ""):
            issues.append(QAIssue("reversed_url_or_email", "Reversed URL or email detected", False))
        for issue in issues:
            logger.warning("QA HTML %s: %s", issue.code, issue.message)
        return issues

    @staticmethod
    def _unbalanced_parentheses(text: str) -> bool:
        depth = 0
        for char in text:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    return True
        return depth != 0

    @staticmethod
    def _flip_decimal(number: str) -> str | None:
        if "." not in number:
            return None
        left, right = number.split(".", 1)
        if not left.isdigit() or not right.isdigit():
            return None
        return f"{right}.{left}"


def strip_duplicate_captions(markdown: str, manifests: list[dict] | None) -> str:
    captions = []
    for item in manifests or []:
        for key in ("caption_ar", "caption"):
            value = str(item.get(key) or "").strip()
            if value:
                captions.append(re.sub(r"\s+", " ", value).lower())
    if not captions:
        return markdown
    kept: list[str] = []
    for block in re.split(r"\n\s*\n", markdown or ""):
        normalized = re.sub(r"\s+", " ", block).strip().lower()
        looks_like_caption = bool(
            re.match(r"^(figure|fig\.|table|الشكل|الجدول)\s*\d+", normalized, re.IGNORECASE)
        )
        if looks_like_caption and any(
            normalized == caption or normalized in caption or caption in normalized
            for caption in captions
            if len(caption) >= 12
        ):
            continue
        kept.append(block)
    return "\n\n".join(kept)
