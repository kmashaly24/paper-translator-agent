from pathlib import Path

import httpx

from helpers.config import Settings
from utils.pdf_parser import (
    RemoteDoclingClient,
    map_structured_items,
    should_drop_structured_item,
    split_parsed_sections,
)
from utils.pdf_renderer import split_references_and_appendix, wrap_bidi_html
from utils.placeholders import unescape_html_entities, unescape_llm_text
from utils.qa_validator import QAValidator
from utils.terminology import preserve_technical_terms


def test_docling_item_mapping_emits_placeholders_and_drops_headers() -> None:
    mapped = map_structured_items(
        [
            {"type": "page_header", "text": "arXiv:1706.03762v7  [cs.CL]  2 Aug 2023"},
            {"type": "heading", "text": "Attention Is All You Need", "level": 1},
            {"type": "text", "text": "The dominant sequence transduction models."},
            {"type": "figure", "caption": "Figure 1: The Transformer.", "page": 3, "path": "fig_001.png"},
            {"type": "text", "text": "Add & Norm"},
            {"type": "table", "caption": "Table 1: Results.", "html": "<table><tr><td>28.4</td></tr></table>", "page": 8},
            {"type": "formula", "latex": r"\sqrt{d_k}", "display": True, "page": 4},
            {"type": "page_footer", "text": "3"},
            {"type": "heading", "text": "References", "level": 2},
            {"type": "text", "text": "- Muhua Zhu et al."},
            {"type": "heading", "text": "Attention Visualizations", "level": 2},
            {"type": "figure", "caption": "Figure 3: Attention visualizations.", "page": 13},
        ]
    )
    markdown = mapped["markdown"]
    assert "arXiv:1706.03762" not in markdown
    assert "{{FIG_001}}" in markdown
    assert "{{FIG_002}}" in markdown
    assert "{{TABLE_001}}" in markdown
    assert "{{MATH_001}}" in markdown
    assert "Figure 1: The Transformer." not in markdown
    assert mapped["figure_manifest"][0]["caption"] == "Figure 1: The Transformer."
    assert "Attention Visualizations" in markdown
    assert mapped["figure_manifest"][0]["placeholder"] == "{{FIG_001}}"
    assert mapped["figure_manifest"][1]["caption"].startswith("Figure 3")
    assert mapped["table_manifest"][0]["html"].startswith("<table>")
    sections = mapped["sections"]
    titles = [section["title"] for section in sections]
    assert "References" in titles
    assert "Attention Visualizations" in titles
    refs = next(section for section in sections if section["title"] == "References")
    appendix = next(section for section in sections if section["title"] == "Attention Visualizations")
    assert refs["skip_translation"] is True
    assert appendix["skip_translation"] is False
    assert "{{FIG_002}}" in appendix["markdown"]
    assert "[1] Muhua Zhu et al." in refs["markdown"]


def test_drop_page_numbers_and_arxiv_watermarks() -> None:
    assert should_drop_structured_item("page_header", "anything")
    assert should_drop_structured_item("text", "12")
    assert should_drop_structured_item("text", "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023")
    assert not should_drop_structured_item("text", "arXiv preprint arXiv:1607.06450, 2016.")


def test_remote_docling_posts_pdf_and_normalizes_markdown(tmp_path: Path) -> None:
    settings = Settings(
        docling_parse_url="https://example.test/parse",
        docling_do_ocr=False,
        docling_do_formula_enrichment=True,
        docling_do_table_structure=True,
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        body = request.content.decode("latin1")
        assert 'name="do_ocr"' in body
        assert "false" in body
        assert 'name="do_formula_enrichment"' in body
        assert 'name="do_table_structure"' in body
        return httpx.Response(
            200,
            json={
                "options_used": {
                    "do_ocr": False,
                    "do_formula_enrichment": True,
                    "do_table_structure": True,
                },
                "markdown": (
                    "# Paper\n\nSee $$E=mc^2$$ and <table><tr><td>28.4</td></tr></table>\n\n"
                    "## References\n\n- One"
                ),
            },
        )

    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    mapped = RemoteDoclingClient(settings, client=client).extract(tmp_path / "paper.pdf", tmp_path / "images")
    assert seen["url"] == "https://example.test/parse"
    assert "{{MATH_001}}" in mapped["markdown"]
    assert "{{TABLE_001}}" in mapped["markdown"]
    assert mapped["math_manifest"][0]["latex"] == "E=mc^2"
    assert "<table>" in mapped["table_manifest"][0]["html"]
    assert mapped["options_used"]["do_formula_enrichment"] is True


def test_appendix_preserved_after_references() -> None:
    markdown = (
        "# Paper\n\nBody.\n\n"
        "## References\n\n[1] One.\n\n[40] Last.\n\n"
        "## Attention Visualizations\n\n{{FIG_003}}\nFigure 3: Heads.\n"
    )
    sections = split_parsed_sections(markdown)
    assert [section["title"] for section in sections][-2:] == ["References", "Attention Visualizations"]
    refs, appendix = split_references_and_appendix(
        "## المراجع (References)\n\n[1] One.\n\n[40] Last.\n\n## تصورات الانتباه\n\n{{FIG_003}}\n"
    )
    assert "[40] Last." in refs
    assert "Attention Visualizations" not in refs
    assert "{{FIG_003}}" in appendix


def test_html_entity_and_bidi_cleanup() -> None:
    assert unescape_html_entities("k &n;lt n") == "k < n"
    assert unescape_html_entities("k &n;lt; n") == "k < n"
    assert unescape_llm_text("k &lt; n and 10^-9") == "k < n and 10^-9"
    html = wrap_bidi_html("<p>درّبنا 40K خطوة على WMT 2014 و 32K و 3.2.1</p>")
    assert '<bdi dir="ltr">40K</bdi>' in html
    assert '<bdi dir="ltr">32K</bdi>' in html
    assert '<bdi dir="ltr">WMT 2014</bdi>' in html
    assert '<bdi dir="ltr">3.2.1</bdi>' in html
    assert "K40" not in html
    result = QAValidator().validate_and_fix("النص k &n;lt n مع {{FIG_001}}", figure_manifest=[{"placeholder": "{{FIG_001}}"}])
    assert "&n;lt" not in result.markdown
    assert "k < n" in result.markdown


def test_terminology_guard_restores_acronyms() -> None:
    source = "We trained on 8 GPUs using WMT 2014 and report BLEU and TFLOPS for the RNN."
    translated = "دربنا على 8 GPS باستخدام 2014MT ونذكر النتيجة."
    fixed = preserve_technical_terms(source, translated)
    assert "GPUs" in fixed
    assert "GPS" not in fixed
    assert "WMT 2014" in fixed
    assert "2014MT" not in fixed
    assert "BLEU" in fixed
    assert "TFLOPS" in fixed
    assert "RNN" in fixed
    restored = preserve_technical_terms(
        "The tensor2tensor codebase and ConvS2S model.",
        "قاعدة 2tensortensor ونموذج 2SConvS.",
    )
    assert "tensor2tensor" in restored
    assert "ConvS2S" in restored
    assert "2tensortensor" not in restored
    assert "2SConvS" not in restored


def test_attached_captions_are_not_emitted_twice() -> None:
    mapped = map_structured_items(
        [
            {"type": "figure", "caption": "Figure 1: The Transformer.", "page": 3},
            {"type": "caption", "text": "Figure 1: The Transformer.", "page": 3},
            {"type": "table", "caption": "Table 1: Path lengths.", "page": 6},
            {"type": "caption", "text": "Table 1: Path lengths.", "page": 6},
            {"type": "text", "text": "As shown in Table 1, attention is cheaper."},
        ]
    )
    markdown = mapped["markdown"]
    assert markdown.count("Figure 1: The Transformer.") == 0
    assert markdown.count("Table 1: Path lengths.") == 0
    assert "{{FIG_001}}" in markdown
    assert "{{TABLE_001}}" in markdown
    assert "As shown in Table 1, attention is cheaper." in markdown
    assert mapped["figure_manifest"][0]["caption"] == "Figure 1: The Transformer."
    assert mapped["table_manifest"][0]["caption"] == "Table 1: Path lengths."


def test_figure_manifest_integrity() -> None:
    mapped = map_structured_items(
        [
            {"type": "figure", "caption": "Figure 1: Encoder.", "page": 3},
            {"type": "figure", "caption": "Figure 2: Attention.", "page": 4},
        ]
    )
    assert len(mapped["figure_manifest"]) == 2
    assert mapped["figure_manifest"][0]["image_id"] == "fig_001"
    assert mapped["figure_manifest"][1]["placeholder"] == "{{FIG_002}}"
    assert all(item["kind"] == "figure" for item in mapped["figure_manifest"])
    assert Path("README.md").exists()
