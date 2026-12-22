"""Golden snapshots of every prompt template (prompt-semantics parity)."""

from __future__ import annotations

from stores.llm.templates.translator import (
    STYLE_SPECS,
    render_explain_prerequisites,
    render_frozen_glossary,
    render_prerequisite_extraction,
    render_style_variant,
    render_style_variants,
    render_translate_section,
)
from tests.golden.snapshot import assert_snapshot

SECTION = "## 3 Model\n\nThe Transformer uses {{MATH_001}} and {{TABLE_001}} with 28.4 BLEU [12].\n\n{{FIG_001}}"
PARAGRAPH = "We propose the Transformer, based solely on attention mechanisms."


def test_golden_prompt_templates() -> None:
    style = STYLE_SPECS[3]
    rendered = {
        "prerequisite_extraction": render_prerequisite_extraction("Paper body {with braces}", max_items=7),
        "prerequisite_extraction_default": render_prerequisite_extraction("x"),
        "style_variants": render_style_variants(PARAGRAPH, "ar"),
        "style_variant_single": render_style_variant(
            PARAGRAPH, "ar", style["id"], style["name"], style["description"]
        ),
        "frozen_glossary": render_frozen_glossary("Abstract\nheadings", ["GRU", "InfoNCE Loss"]),
        "frozen_glossary_empty": render_frozen_glossary("excerpt", []),
        "explain_prerequisites": render_explain_prerequisites(
            [{"id": "gru", "name": "GRU", "why_needed": "الترميز"}]
        ),
        "translate_section": render_translate_section(
            section=SECTION,
            target_language="ar",
            style_id=style["id"],
            style_name=style["name"],
            style_description=style["description"],
            style_example="مثال {x}",
            glossary={"Transformer": "المحوّل", "attention": "الانتباه"},
            unknown_prerequisites=[{"id": "gru", "name": "GRU"}],
        ),
    }
    text = "".join(f"===== {name} =====\n{body}\n" for name, body in rendered.items())
    assert_snapshot("prompts.txt", text)
