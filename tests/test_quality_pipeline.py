from utils.enrichment import (
    dedupe_prereq_blocks,
    inject_prerequisite_explanations,
)
from utils.pdf_layout import BBox, overlap_ratio, should_drop_text_block
from utils.pdf_renderer import wrap_bidi_html
from utils.placeholders import (
    missing_placeholders,
    repair_inline_placeholders,
    restore_missing_placeholders,
    restore_tokens,
    protect_tokens,
    unescape_html_entities,
    unescape_llm_text,
)
from utils.qa_validator import QAValidator


def test_figure_text_bbox_filtering() -> None:
    figure = BBox(100, 100, 300, 280)
    inside = BBox(120, 130, 180, 150)
    outside = BBox(40, 40, 90, 70)
    assert overlap_ratio(inside, figure) > 0.5
    assert should_drop_text_block(
        "Add & Norm",
        inside,
        page_width=600,
        page_height=800,
        figure_boxes=[figure],
    )
    assert not should_drop_text_block(
        "The encoder uses residual connections.",
        outside,
        page_width=600,
        page_height=800,
        figure_boxes=[figure],
    )


def test_placeholder_protection_and_restoration() -> None:
    source = "Score {{MATH_001}} with table {{TABLE_001}} and {{FIG_001}}."
    protected, mapping = protect_tokens(source)
    assert "{{MATH_001}}" not in protected
    restored = restore_tokens(protected, mapping)
    assert restored == source
    translated = "النتيجة {{MATH_001}} فقط."
    assert "{{TABLE_001}}" in missing_placeholders(source, translated)
    repaired = restore_missing_placeholders(source, translated)
    assert "{{TABLE_001}}" in repaired
    assert "{{FIG_001}}" in repaired


def test_prerequisite_explanations_are_injected_once() -> None:
    markdown = "We use GRU here. Later the GRU is reused."
    explanations = {"GRU": "الشبكة التكرارية ذات البوابات (GRU) تعالج التسلسل خطوة بخطوة."}
    first, seen = inject_prerequisite_explanations(markdown, explanations)
    second, seen = inject_prerequisite_explanations(first, explanations, seen)
    assert first.count(":::prereq[GRU]") == 1
    assert second.count(":::prereq[GRU]") == 1
    duplicated = first + "\n\n:::prereq[GRU]\nمرة أخرى\n:::\n"
    assert dedupe_prereq_blocks(duplicated).count(":::prereq[GRU]") == 1


def test_inline_table_mentions_are_not_replaced_by_placeholders() -> None:
    translated = "كما هو موضح في {{TABLE_001}}، تربط طبقة الانتباه الذاتي.\n\n{{TABLE_001}}\n"
    repaired = repair_inline_placeholders(translated)
    assert "Table 1" in repaired
    assert repaired.count("{{TABLE_001}}") == 1
    assert repaired.strip().endswith("{{TABLE_001}}")


def test_cjk_leak_is_stripped_by_qa() -> None:
    result = QAValidator().validate_and_fix("للانتباه izations可视 {{FIG_001}}", figure_manifest=[{"placeholder": "{{FIG_001}}"}])
    assert "可" not in result.markdown
    assert "{{FIG_001}}" in result.markdown


def test_rtl_bidi_wrapping_isolates_numbers_and_acronyms() -> None:
    html = wrap_bidi_html(
        "<p>Ashish Vaswani https://github.com/tensorflow/tensor2tensor 100,000 3.2.1</p>"
    )
    assert '<bdi dir="ltr">Ashish Vaswani</bdi>' in html
    assert '<bdi dir="ltr">https://github.com/tensorflow/tensor2tensor</bdi>' in html
    assert '<bdi dir="ltr">100,000</bdi>' in html
    assert '<bdi dir="ltr">3.2.1</bdi>' in html
    assert html.index("Ashish") < html.index("Vaswani")
    assert "com.github" not in html
    mixed = wrap_bidi_html("<p>قاعدة tensor2tensor و ConvS2S و GPUs و WMT 2014</p>")
    assert '<bdi dir="ltr">tensor2tensor</bdi>' in mixed
    assert '<bdi dir="ltr">ConvS2S</bdi>' in mixed
    assert '<bdi dir="ltr">GPUs</bdi>' in mixed
    assert '<bdi dir="ltr">WMT 2014</bdi>' in mixed
    assert "2tensortensor" not in mixed
    assert "2SConvS" not in mixed


def test_qa_validator_fixes_escapes_and_duplicate_callouts() -> None:
    raw = 'نص\\n\\nمع {{FIG_001}} و [Image Placeholder: fake]\n:::prereq[GRU]\nشرح\n:::\n:::prereq[GRU]\nمكرر\n:::\n",'
    result = QAValidator().validate_and_fix(
        raw,
        figure_manifest=[{"placeholder": "{{FIG_001}}"}],
        source_numbers=["28.4"],
    )
    assert "\\n\\n" not in result.markdown
    assert "[Image Placeholder:" not in result.markdown
    assert result.markdown.count(":::prereq[GRU]") == 1
    assert "{{FIG_001}}" in result.markdown


def test_unescape_llm_text_restores_newlines() -> None:
    assert unescape_llm_text('سطر\\n\\nتالٍ') == "سطر\n\nتالٍ"


def test_references_keep_arxiv_lines_outside_margins() -> None:
    from utils.pdf_layout import BBox, should_drop_text_block

    block = BBox(72, 200, 400, 220)
    assert not should_drop_text_block(
        "arXiv preprint arXiv:1607.06450, 2016.",
        block,
        page_width=600,
        page_height=800,
        figure_boxes=[],
        in_references=True,
    )
