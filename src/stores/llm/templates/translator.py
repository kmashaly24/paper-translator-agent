from __future__ import annotations

import json

STYLE_SPECS = [
    {
        "id": "academic_accurate",
        "name": "Academic accurate",
        "description": "Faithful scholarly translation that preserves technical terms and argument structure.",
    },
    {
        "id": "simplified_educational",
        "name": "Simplified educational",
        "description": "Clear teaching-oriented translation with short sentences and light scaffolding.",
    },
    {
        "id": "controlled_arabic",
        "name": "Controlled Arabic",
        "description": "Modern Standard Arabic with controlled vocabulary and consistent technical wording.",
    },
    {
        "id": "bilingual_gloss",
        "name": "Bilingual gloss-heavy",
        "description": "Arabic translation that keeps key English terms in parentheses as glosses.",
    },
]

PREREQUISITE_EXTRACTION_TEMPLATE = """
You extract atomic, paper-specific prerequisites from a research paper.

Rules:
- NEVER return umbrella topics such as Math, ML, Machine Learning, Deep Learning, NLP,
  Statistics, AI, Linear Algebra, Calculus, Probability, Neural Networks, or Transformers.
- Each item MUST be a specific algorithm, architecture, loss/metric, math object, notation,
  or domain technique that a reader needs for THIS paper.
- Every item MUST include: id, name, category, evidence_quote, why_needed.
- category must be one of: algorithm, loss_or_metric, math_object, notation, architecture, domain_technique.
- evidence_quote must be a short exact snippet from the paper.
- why_needed must be one concrete sentence.
- Return at most {max_items} items. Never exceed this maximum. Deduplicate.

Good examples: FlashAttention-2, LoRA, DPO, GRU, Spectral Clustering, KL Divergence,
InfoNCE Loss, FID Score, Perplexity, Jensen's Inequality, Hessian Matrix,
Eigenvalue Decomposition, Reparameterization Trick, Softmax Temperature Scaling,
L_CE, d_k, ||W||_F, E_q[log p(x|z)].

Paper markdown:
{excerpt}
""".strip()

STYLE_VARIANTS_TEMPLATE = """
Translate the representative paragraph into exactly four distinct styles.
Target language: {target_language}.
Return JSON with source_paragraph and variants.
Each variant needs id, name, description, translated_paragraph.
Use these style ids exactly:
{style_lines}

Paragraph:
{paragraph}
""".strip()

TRANSLATE_SECTION_TEMPLATE = """
Translate this research-paper section into {target_language}.
Keep the original heading structure. Do not invent extra subsections, figures, or placeholders.

STRICT PRESERVATION RULES:
- Output ONLY Arabic text and original English technical terms. NEVER output Chinese or CJK characters under any circumstances.
- NEVER translate, modify, renumber, or invent these placeholders: {{{{MATH_001}}}}, {{{{TABLE_001}}}}, {{{{FIG_001}}}}.
- Copy every placeholder exactly as it appears in the source section.
- Keep textual references such as "Table 1" or "Figure 2" as text. Never replace them with {{{{TABLE_001}}}} or {{{{FIG_001}}}}.
- NEVER translate or rewrite citations such as [1] or [2, 5].
- NEVER rewrite numbers, decimals, metrics, scores, percentages, or units. Preserve every numeric value exactly as written in the source.
- NEVER translate technical acronyms: GPU/GPUs, RNN, BLEU, TFLOPS, CPU, NLP tokens used as acronyms.
- Do not emit [Image Placeholder: ...] or raw LaTeX. Math/tables/figures are already placeholders.
- Do not inject prerequisite explanations. The pipeline adds those separately.
- Return real newlines in translated_markdown, not the two-character sequence \\n.

Use this style consistently:
id={style_id}
name={style_name}
description={style_description}
example={style_example}

Use this frozen glossary exactly (source term -> target term). Do not invent a different Arabic form for any listed term:
{glossary_json}

Return JSON with:
- translated_markdown
- glossary_entries: list of objects with source and target

Section:
{section}
""".strip()

STYLE_VARIANT_SINGLE_TEMPLATE = """
Translate the representative paragraph into {target_language}.
Output ONLY Arabic text and original English technical terms. NEVER output Chinese or CJK characters under any circumstances.
Use only this style:
id={style_id}
name={style_name}
description={style_description}

Return JSON with id, name, description, translated_paragraph.
The id must be exactly {style_id}.

Paragraph:
{paragraph}
""".strip()

FROZEN_GLOSSARY_TEMPLATE = """
Build a frozen bilingual glossary for this research paper.
Map each key English technical term to exactly one canonical Arabic translation.
Include headings, abstract terms, and the listed prerequisite terms.
Do not invent unrelated terms.
Return JSON with entries: list of objects with source and target.

Prerequisite terms:
{prereq_terms}

Paper excerpt:
{excerpt}
""".strip()

EXPLAIN_PREREQ_TEMPLATE = """
Write a clean Arabic explanation for each unknown prerequisite.
For every item return:
- term: the original English term exactly
- explanation_ar: 1-2 Arabic sentences, with the English term in parentheses

Items:
{items_json}
""".strip()

CAPTION_TRANSLATION_TEMPLATE = (
    "Translate this caption into Arabic. Keep the figure/table number. "
    "Output ONLY Arabic text and original English technical terms. "
    "NEVER output Chinese or CJK characters under any circumstances. "
    "Return only the Arabic caption.\n{caption}"
)


def render_prerequisite_extraction(excerpt: str, max_items: int = 12) -> str:
    return PREREQUISITE_EXTRACTION_TEMPLATE.format(excerpt=excerpt, max_items=max_items)


def render_style_variant(
    paragraph: str,
    target_language: str,
    style_id: str,
    style_name: str,
    style_description: str,
) -> str:
    return STYLE_VARIANT_SINGLE_TEMPLATE.format(
        paragraph=paragraph,
        target_language=target_language,
        style_id=style_id,
        style_name=style_name,
        style_description=style_description,
    )


def render_frozen_glossary(excerpt: str, prereq_terms: list[str]) -> str:
    return FROZEN_GLOSSARY_TEMPLATE.format(
        excerpt=excerpt,
        prereq_terms=", ".join(prereq_terms) if prereq_terms else "(none)",
    )


def render_style_variants(paragraph: str, target_language: str) -> str:
    style_lines = "\n".join(
        f"- {spec['id']}: {spec['name']} — {spec['description']}" for spec in STYLE_SPECS
    )
    return STYLE_VARIANTS_TEMPLATE.format(
        target_language=target_language,
        style_lines=style_lines,
        paragraph=paragraph,
    )


def render_explain_prerequisites(items: list[dict]) -> str:
    return EXPLAIN_PREREQ_TEMPLATE.format(items_json=json.dumps(items, ensure_ascii=False))


def render_caption_translation(caption: str) -> str:
    return CAPTION_TRANSLATION_TEMPLATE.format(caption=caption)


def render_translate_section(
    *,
    section: str,
    target_language: str,
    style_id: str,
    style_name: str,
    style_description: str,
    style_example: str,
    glossary: dict[str, str],
    unknown_prerequisites: list[dict],
) -> str:
    return TRANSLATE_SECTION_TEMPLATE.format(
        target_language=target_language,
        style_id=style_id,
        style_name=style_name,
        style_description=style_description,
        style_example=style_example,
        glossary_json=json.dumps(glossary, ensure_ascii=False),
        section=section,
    )
