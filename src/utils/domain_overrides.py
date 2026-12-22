"""Sample-paper-specific overrides isolated from core logic.

These constants originated from early tuning on "Attention Is All You Need" and
are kept isolated here through Phase 4 to maintain strict golden-snapshot parity.
Phase 5 replaces them with paper-agnostic extraction and BiDi heuristics.
"""

from __future__ import annotations

import re

DEFAULT_QA_SOURCE_NUMBERS: tuple[str, ...] = ("28.4", "41.8", "3.5")

HEADING_REWRITES: tuple[tuple[str, str], ...] = (
    ("## Attention Visualizations Input-Input Layer5", "## Attention Visualizations"),
)

PAPER_SPECIFIC_BIDI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bWMT\s*2014\b", re.IGNORECASE),
    re.compile(r"\b(?:tensor2tensor|ConvS2S|ByteNet|GPUs?)\b", re.IGNORECASE),
)
