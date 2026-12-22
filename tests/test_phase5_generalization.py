"""Phase 5 generalization tests (removing sample-paper overfitting)."""

from __future__ import annotations

from stores.llm.templates.translator import render_translate_section
from utils.pdf_parser import map_structured_items
from utils.pdf_renderer import wrap_bidi_html
from utils.qa_validator import QAValidator, extract_source_numbers


def test_extract_source_numbers_is_paper_agnostic_and_filters_noise() -> None:
    source = (
        "# Vision Paper\n\n"
        "Our ResNet50 model reaches 76.3% top-1 accuracy and 91.45 mAP at lr=0.025 "
        "in PyTorch v2.1.0 with batch ratio 1.1. See https://example.org/v4.5/model "
        "and {{TABLE_001}}. Repeated 76.3 is deduplicated.\n\n"
        "## References\n\n"
        "[1] Author et al. arXiv:2301.12345, score 99.8.\n"
    )
    numbers = extract_source_numbers(source)
    assert numbers == ["76.3", "91.45", "0.025"]
    assert "2.1.0" not in numbers
    assert "1.1" not in numbers
    assert "4.5" not in numbers
    assert "2301.12345" not in numbers
    assert "99.8" not in numbers

    # QAValidator catches a flipped decimal extracted dynamically from any paper.
    qa = QAValidator().validate_and_fix(
        "يحقق النموذج دقة 3.76% في التصنيف.",
        source_numbers=numbers,
    )
    assert any(issue.code == "flipped_number" and "76.3" in issue.message for issue in qa.issues)


def test_generalized_prompt_has_no_hardcoded_sample_numbers() -> None:
    prompt = render_translate_section(
        section="Our model achieves 76.3% accuracy.",
        target_language="ar",
        style_id="academic_accurate",
        style_name="Academic accurate",
        style_description="Faithful scholarly translation.",
        style_example="مثال",
        glossary={},
        unknown_prerequisites=[],
    )
    assert "28.4" not in prompt
    assert "41.8" not in prompt
    assert "3.5" not in prompt
    assert "numbers, decimals, metrics, scores, percentages, or units" in prompt


def test_generalized_bidi_wraps_arbitrary_technical_tokens() -> None:
    html = wrap_bidi_html(
        "<p>درّبنا نموذج ResNet50 على ImageNet و GLUE 2019 باستخدام PyTorch و FlashAttention و TPUs و ConvNeXt.</p>"
    )
    for token in ("ResNet50", "ImageNet", "GLUE 2019", "PyTorch", "FlashAttention", "TPUs", "ConvNeXt"):
        assert f'<bdi dir="ltr">{token}</bdi>' in html


def test_parser_preserves_headings_without_paper_specific_rewrites() -> None:
    mapped = map_structured_items(
        [{"type": "heading", "text": "Attention Visualizations Input-Input Layer5", "level": 2}]
    )
    assert "## Attention Visualizations Input-Input Layer5" in mapped["markdown"]
