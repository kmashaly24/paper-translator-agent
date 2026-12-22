from __future__ import annotations

import re

PREREQ_BLOCK_RE = re.compile(
    r":::prereq\[(?P<term>[^\]]+)\]\s*(?P<body>.*?)\s*:::",
    re.DOTALL,
)
LEGACY_EXPLANATION_RE = re.compile(
    r"(?:^|\n)>\s*\*\*Explanation:\*\*.*?(?=\n\S|\Z)",
    re.DOTALL | re.IGNORECASE,
)


_PAREN_ACRONYM_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9\-]{1,15})\)")
_PLACEHOLDER_ONLY_RE = re.compile(r"^\{\{(?:FIG|TABLE|MATH)_\d{3}\}\}$")


def normalize_term(term: str) -> str:
    return re.sub(r"\s+", " ", (term or "").strip()).lower()


def _flex_phrase_pattern(phrase: str) -> re.Pattern[str] | None:
    cleaned = (phrase or "").strip()
    if len(cleaned) < 2:
        return None
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", cleaned) if p]
    if not parts:
        return None
    joined = r"[\s\-]+".join(parts)
    if re.fullmatch(r"[A-Za-z0-9\-]+", cleaned) and len(cleaned) <= 5:
        return re.compile(rf"(?<![A-Za-z0-9]){joined}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(joined, re.IGNORECASE)


def _candidate_patterns(term: str, aliases: list[str] | None = None) -> list[re.Pattern[str]]:
    seen_raw: set[str] = set()
    candidates: list[str] = []

    def _add(value: str) -> None:
        norm = normalize_term(value)
        if norm and norm not in seen_raw:
            seen_raw.add(norm)
            candidates.append(value.strip())

    _add(term)
    base = re.sub(r"\s*\([^)]*\)\s*", " ", term or "").strip()
    if base and len(base) >= 3:
        _add(base)
    for acronym in _PAREN_ACRONYM_RE.findall(term or ""):
        _add(acronym)
    for alias in aliases or []:
        _add(alias)

    patterns: list[re.Pattern[str]] = []
    for cand in candidates:
        pat = _flex_phrase_pattern(cand)
        if pat is not None:
            patterns.append(pat)
    return patterns


def first_mention_index(
    text: str,
    term: str,
    *,
    aliases: list[str] | None = None,
) -> int:
    if not text or not term:
        return -1
    earliest = -1
    for pattern in _candidate_patterns(term, aliases):
        match = pattern.search(text)
        if match and (earliest < 0 or match.start() < earliest):
            earliest = match.start()
    return earliest


def _fallback_insertion_point(text: str) -> int:
    """Return char offset right after the first body paragraph (skipping headings & placeholders)."""
    pos = 0
    length = len(text)
    for match in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        block = match.group(0).strip()
        if not block:
            continue
        if block.startswith("#") or _PLACEHOLDER_ONLY_RE.match(block):
            pos = match.end()
            continue
        return match.end()
    return pos if pos > 0 else length


def format_prereq_block(term: str, explanation_ar: str) -> str:
    body = (explanation_ar or "").strip()
    if term and term.lower() not in body.lower():
        body = f"{body} ({term})" if body else f"({term})"
    return f":::prereq[{term}]\n{body}\n:::"


def inject_prerequisite_explanations(
    markdown: str,
    explanations: dict[str, str],
    explained_terms: set[str] | None = None,
    *,
    aliases: dict[str, list[str]] | None = None,
    fallback_insert: bool = False,
) -> tuple[str, set[str]]:
    """Insert each unknown-term callout once, at first mention (or fallback body paragraph)."""
    seen = set(explained_terms or set())
    text = markdown or ""
    insertions: list[tuple[int, int, str, str]] = []
    fallback_items: list[tuple[str, str]] = []

    for order, (term, explanation) in enumerate(explanations.items()):
        key = normalize_term(term)
        if not key or key in seen:
            continue
        term_aliases = (aliases or {}).get(term)
        index = first_mention_index(text, term, aliases=term_aliases)
        if index < 0:
            if fallback_insert:
                fallback_items.append((term, explanation))
            continue
        insertions.append((index, order, term, explanation))

    insertions.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for index, _order, term, explanation in insertions:
        # Insert after the sentence/line containing the first mention.
        line_end = text.find("\n", index)
        insert_at = len(text) if line_end < 0 else line_end
        block = "\n\n" + format_prereq_block(term, explanation) + "\n"
        text = text[:insert_at] + block + text[insert_at:]
        seen.add(normalize_term(term))

    if fallback_items:
        insert_at = _fallback_insertion_point(text)
        blocks = "\n\n".join(format_prereq_block(term, exp) for term, exp in fallback_items)
        prefix = "\n\n" if insert_at > 0 and not text[:insert_at].endswith("\n\n") else ""
        suffix = "\n" if insert_at < len(text) and not text[insert_at:].startswith("\n") else ""
        text = text[:insert_at] + prefix + blocks + suffix + text[insert_at:]
        for term, _exp in fallback_items:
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


def arabic_fallback_explanation(term: str, why_needed: str) -> str:
    reason = (why_needed or "").strip()
    if reason:
        return f"هذا المصطلح ضروري لفهم هذا الموضع من الورقة: {reason} ({term})"
    return f"مصطلح تقني أساسي في هذه الورقة ({term})."
