from __future__ import annotations

import re
from typing import Iterable

PREREQ_BLOCK_RE = re.compile(
    r":::prereq\[(?P<term>[^\]]+)\]\s*(?P<body>.*?)\s*:::",
    re.DOTALL,
)
LEGACY_EXPLANATION_RE = re.compile(
    r"(?:^|\n)>\s*\*\*Explanation:\*\*.*?(?=\n\S|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", (term or "").strip()).lower()


def first_mention_index(text: str, term: str) -> int:
    if not text or not term:
        return -1
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    match = pattern.search(text)
    return match.start() if match else -1


def format_prereq_block(term: str, explanation_ar: str) -> str:
    body = (explanation_ar or "").strip()
    if term and term not in body:
        body = f"{body} ({term})" if body else f"({term})"
    return f":::prereq[{term}]\n{body}\n:::"


def inject_prerequisite_explanations(
    markdown: str,
    explanations: dict[str, str],
    explained_terms: set[str] | None = None,
) -> tuple[str, set[str]]:
    """Insert each unknown-term callout once, at first mention."""
    seen = set(explained_terms or set())
    text = markdown or ""
    insertions: list[tuple[int, str, str]] = []

    for term, explanation in explanations.items():
        key = normalize_term(term)
        if not key or key in seen:
            continue
        index = first_mention_index(text, term)
        if index < 0:
            continue
        insertions.append((index, term, explanation))

    insertions.sort(key=lambda item: item[0], reverse=True)
    for index, term, explanation in insertions:
        # Insert after the sentence/line containing the first mention.
        line_end = text.find("\n", index)
        insert_at = len(text) if line_end < 0 else line_end
        block = "\n\n" + format_prereq_block(term, explanation) + "\n"
        text = text[:insert_at] + block + text[insert_at:]
        seen.add(normalize_term(term))
    return text, seen


def dedupe_prereq_blocks(markdown: str) -> str:
    seen: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        key = normalize_term(match.group("term"))
        if key in seen:
            return ""
        seen.add(key)
        return match.group(0)

    cleaned = PREREQ_BLOCK_RE.sub(replace, markdown or "")
    cleaned = LEGACY_EXPLANATION_RE.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def collect_explained_terms(markdown: str) -> set[str]:
    return {normalize_term(match.group("term")) for match in PREREQ_BLOCK_RE.finditer(markdown or "")}


def arabic_fallback_explanation(term: str, why_needed: str) -> str:
    reason = (why_needed or "").strip()
    if reason:
        return f"هذا المصطلح ضروري لفهم هذا الموضع من الورقة: {reason} ({term})"
    return f"مصطلح تقني أساسي في هذه الورقة ({term})."
