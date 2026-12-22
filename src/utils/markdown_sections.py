"""Shared Markdown heading/section detection helpers."""

from __future__ import annotations

import re

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
REF_HEADING_RE = re.compile(r"^(references|bibliography|works cited)\s*$", re.IGNORECASE)
SHORT_HEADING_MAX_CHARS = 60


def is_short_heading_text(text: str, *, allow_empty: bool = False) -> bool:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return allow_empty
    if len(lines) != 1:
        return False
    line = lines[0]
    return line.startswith("#") or len(line) <= SHORT_HEADING_MAX_CHARS
