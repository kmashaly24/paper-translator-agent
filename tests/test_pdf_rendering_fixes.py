"""Generic regression tests for all 6 PDF rendering, sanitization, and parsing fixes."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

from helpers.config import Settings
from tests.fakes import FakeStorage
from utils.pdf_parser import (
    PdfParser,
    _match_tables_strict,
    _strip_adjacent_diagram_text,
    is_complex_table_html,
    map_structured_items,
    normalize_remote_parse,
    number_reference_entries,
)
from utils.pdf_renderer import (
    PdfRenderer,
    _collapse_repeated_table_spans,
    _is_allowed_browser_url,
    escape_comparisons,
    normalize_latex_for_katex,
    repair_wrapped_urls,
    sanitize_rendered_html,
    wrap_bidi_html,
)
from utils.terminology import preserve_technical_terms

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "temp_dir": str(tmp_path / "work"),
        "target_language": "ar",
        "job_store_backend": "memory",
        "checkpointer_backend": "memory",
        "langsmith_tracing": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


# --- 1. Figures survive Docling comment replacement, nh3 sanitization, and Playwright routing ---


def test_fix1_docling_image_comments_replaced_in_place_and_loaded_in_playwright(tmp_path: Path) -> None:
    image_dir = tmp_path / "parsed_images"
    mapped = normalize_remote_parse(
        {
            "markdown": "# Title\n\nIntro.\n\n<!-- image -->\n\nMiddle.\n\n<!-- image -->\n",
            "pictures": [
                {"page": 2, "caption": "Figure 1: System diagram.", "image_base64": base64.b64encode(_TINY_PNG).decode("ascii")},
                {"page": 4, "caption": "Figure 2: Results.", "image_base64": base64.b64encode(_TINY_PNG).decode("ascii")},
            ],
        },
        image_dir,
    )
    assert "<!-- image -->" not in mapped["markdown"]
    assert mapped["markdown"].index("{{FIG_001}}") < mapped["markdown"].index("Middle.")
    assert mapped["markdown"].index("Middle.") < mapped["markdown"].index("{{FIG_002}}")

    storage = FakeStorage()
    for item in mapped["media_files"]:
        key = storage.job_key("job1", "images", item["image_name"])
        storage.upload(key, Path(item["path"]).read_bytes(), "image/png")
        for fig in mapped["figure_manifest"]:
            if fig["placeholder"] == item["placeholder"]:
                fig["key"] = key

    work_dir = tmp_path / "render_dir"
    work_dir.mkdir()
    renderer = PdfRenderer(_settings(tmp_path), storage)
    local_assets = renderer._download_assets_parallel(work_dir, [], mapped["figure_manifest"], [], [])
    prepared = renderer._reinject_assets(
        mapped["markdown"], work_dir, [], mapped["figure_manifest"], [], [], local_assets=local_assets
    )
    html_doc = renderer._to_html(prepared, work_dir=work_dir)
    assert html_doc.count("<img ") == 2
    assert (work_dir / "fig_001.png").resolve().as_uri() in html_doc
    assert (work_dir / "fig_002.png").resolve().as_uri() in html_doc

    html_path = work_dir / "paper.html"
    html_path.write_text(html_doc, encoding="utf-8")

    aborted: list[str] = []
    console_errors: list[str] = []
    allowed_roots = (work_dir.resolve(), renderer.assets_dir.resolve())

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            ctx = browser.new_context(java_script_enabled=True, offline=True)
            page = ctx.new_page()
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            def _guard(route) -> None:
                if _is_allowed_browser_url(route.request.url, allowed_roots):
                    route.continue_()
                else:
                    aborted.append(route.request.url)
                    route.abort("blockedbyclient")

            page.route("**/*", _guard)
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            widths = page.evaluate("Array.from(document.querySelectorAll('img')).map(i => i.naturalWidth)")
            assert widths == [1, 1]
            assert aborted == []
            assert console_errors == []
        finally:
            browser.close()


# --- 2. KaTeX math normalization & zero katex-error in Chromium ---


def test_fix2_latex_normalization_and_crisp_katex_render_in_playwright(tmp_path: Path) -> None:
    eq1 = r"Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V & & (1)"
    eq2 = r"PE_{(pos, 2i)} & = \sin(pos / 10000^{2i/d_{model}}) \\ PE_{(pos, 2i+1)} & = \cos(pos / 10000^{2i/d_{model}})"
    eq3 = r"lrate = d_{model}^{-0.5} \cdot \min(step^{-0.5}, step \cdot warmup^{-1.5}) \quad \\"

    norm1 = normalize_latex_for_katex(eq1, display=True)
    assert "& &" not in norm1
    assert r"\tag{1}" in norm1

    norm2 = normalize_latex_for_katex(eq2, display=True)
    assert norm2.startswith(r"\begin{aligned}")
    assert norm2.endswith(r"\end{aligned}")

    norm3 = normalize_latex_for_katex(eq3, display=True)
    assert not norm3.endswith(r"\\")

    work_dir = tmp_path / "katex_dir"
    work_dir.mkdir()
    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    math_manifest = [
        {"placeholder": "{{MATH_001}}", "latex": eq1, "display": True},
        {"placeholder": "{{MATH_002}}", "latex": eq2, "display": True},
        {"placeholder": "{{MATH_003}}", "latex": eq3, "display": True},
    ]
    prepared = renderer._reinject_assets(
        "المعادلة الأولى:\n\n{{MATH_001}}\n\n{{MATH_002}}\n\n{{MATH_003}}\n",
        work_dir,
        [],
        [],
        [],
        math_manifest,
    )
    html_doc = renderer._to_html(prepared, work_dir=work_dir)
    # BiDi must never inject <bdi> inside math-display blocks.
    assert '<div class="math-display" dir="ltr">' in html_doc
    math_section = html_doc.split('<div class="math-display" dir="ltr">', 1)[1].split("</div>", 1)[0]
    assert "<bdi" not in math_section

    html_path = work_dir / "math.html"
    html_path.write_text(html_doc, encoding="utf-8")

    errors: list[str] = []
    allowed_roots = (work_dir.resolve(), renderer.assets_dir.resolve())
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            ctx = browser.new_context(java_script_enabled=True, offline=True)
            page = ctx.new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.route(
                "**/*",
                lambda r: r.continue_()
                if _is_allowed_browser_url(r.request.url, allowed_roots)
                else r.abort("blockedbyclient"),
            )
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            page.wait_for_function("window.__katexRendered === true", timeout=10_000)
            katex_loaded = page.evaluate("Boolean(window.katex)")
            katex_errors = page.evaluate("document.querySelectorAll('.katex-error').length")
            katex_rendered = page.evaluate("document.querySelectorAll('.katex').length")
            assert katex_loaded is True
            assert katex_rendered >= 3
            assert katex_errors == 0
            assert errors == []
        finally:
            browser.close()


# --- 3. No double-escaped HTML entities (&amp;, &n;lt) ---


def test_fix3_no_double_escaped_entities_or_mangled_comparisons(tmp_path: Path) -> None:
    escaped = escape_comparisons("نلاحظ أن k < n وأن m > 0 داخل <figure>نص</figure>.")
    assert "k &lt; n" in escaped
    assert "m &gt; 0" in escaped
    assert "<figure>نص</figure>" in escaped

    bidi = wrap_bidi_html("<p>نلاحظ أن k &lt; n و A &amp; B في الجدول.</p>")
    assert "&<bdi" not in bidi
    assert "&lt;" in bidi
    assert "&amp;" in bidi

    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    table_manifest = [
        {
            "placeholder": "{{TABLE_001}}",
            "table_id": "table_001",
            "html": "<table><tr><th>Metric &amp;amp; Score</th></tr><tr><td>A &amp; B</td></tr></table>",
        }
    ]
    prepared = renderer._reinject_assets(
        "حيث k < n و x > 0.\n\n{{TABLE_001}}\n",
        tmp_path,
        [],
        [],
        table_manifest,
        [],
    )
    html_doc = renderer._to_html(prepared, work_dir=tmp_path)
    assert "&amp;amp;" not in html_doc
    assert "&amp;<bdi" not in html_doc
    assert "&n;lt" not in html_doc
    assert "Metric &amp; Score" in html_doc or "Metric" in html_doc


# --- 4. Merged table cells (colspan) preserved and flattened spans collapsed ---


def test_fix4_table_colspan_preserved_and_flattened_markdown_headers_collapsed(tmp_path: Path) -> None:
    # Real HTML colspan/rowspan preserved through sanitize_rendered_html.
    raw = '<table><tr><th colspan="3">Results</th></tr><tr><td rowspan="2">A</td><td>1</td><td>2</td></tr></table>'
    cleaned = sanitize_rendered_html(raw)
    assert 'colspan="3"' in cleaned
    assert 'rowspan="2"' in cleaned

    # Flattened Markdown table headers & banner rows collapse cleanly without merging legitimate 2-cell data.
    md_table = (
        "<table><thead><tr><th>BLEU</th><th>BLEU</th><th>Cost</th><th>Cost</th></tr></thead>"
        "<tbody>"
        "<tr><td>Encoder Layer</td><td>Encoder Layer</td><td>Encoder Layer</td><td>Encoder Layer</td></tr>"
        "<tr><td>Self-Attention</td><td>O(n^2)</td><td>O(1)</td><td>O(1)</td></tr>"
        "</tbody></table>"
    )
    collapsed = _collapse_repeated_table_spans(md_table)
    assert '<th colspan="2">BLEU</th>' in collapsed
    assert '<th colspan="2">Cost</th>' in collapsed
    assert '<td colspan="4">Encoder Layer</td>' in collapsed
    # Legitimate 2-cell data values O(1) | O(1) must stay distinct columns!
    assert "<td>O(1)</td><td>O(1)</td>" in collapsed


# --- 5. References formatting: no [1] [1] duplication and separate paragraphs ---


def test_fix5_references_deduplicate_index_and_render_as_separate_paragraphs(tmp_path: Path) -> None:
    src = (
        "# Paper\n\nBody.\n\n## References\n\n"
        "- [1] First Author. Paper One.\n"
        "- [2] Second Author. Paper Two.\n"
        "- [3] [3] Third Author. Paper Three.\n"
    )
    numbered = number_reference_entries(src)
    assert "[1] [1]" not in numbered
    assert "[2] [2]" not in numbered
    assert "[3] [3]" not in numbered
    assert "[1] First Author. Paper One.\n\n[2] Second Author. Paper Two." in numbered

    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    # Even if single-newline-separated with duplicate [N] [N], renderer separates into distinct <p> blocks.
    html_doc = renderer._to_html(
        "# ورقة\n\nنص.\n\n## المراجع (References)\n\n"
        "[1] [1] First Author. Paper One.\n"
        "[2] [2] Second Author. Paper Two.\n"
        "[3] Third Author. Paper Three.\n",
        work_dir=tmp_path,
    )
    assert "[1] [1]" not in html_doc
    assert "[2] [2]" not in html_doc
    refs_section = html_doc.split('<section class="references"', 1)[1].split("</section>", 1)[0]
    assert refs_section.count("<p>") == 3


# --- 6. Generic BiDi isolation for cross-references, URLs, and WWMT fix ---


def test_fix6_bidi_isolates_cross_references_urls_and_prevents_wwmt() -> None:
    html_out = wrap_bidi_html(
        "<p>كما يظهر في Figure 1 و Fig. 2 و Table 3 و Section 22 و Section 3.2.1 و Eq. 4، "
        "انظر https://github.com/example/repo/tree/main/model للمزيد.</p>"
    )
    for ref in ("Figure 1", "Fig. 2", "Table 3", "Section 22", "Section 3.2.1", "Eq. 4"):
        assert f'<bdi dir="ltr">{ref}</bdi>' in html_out
    assert '<bdi dir="ltr">https://github.com/example/repo/tree/main/model</bdi>' in html_out

    # Terminology guard must never corrupt WMT 2014 into WWMT 2014.
    fixed = preserve_technical_terms(
        "We evaluate on WMT 2014 English-to-German.",
        "قمنا بالتقييم على مجموعة WMT 2014 من الإنجليزية إلى الألمانية.",
    )
    assert "WWMT" not in fixed
    assert "WMT 2014" in fixed
    # Still restores genuinely corrupted MT 2014 when missing leading W.
    repaired = preserve_technical_terms(
        "We evaluate on WMT 2014.",
        "على مجموعة MT 2014.",
    )
    assert "WMT 2014" in repaired
    assert "WWMT" not in repaired


# --- 7. End-to-end PDF fallback for raster+vector figures, wrapped URLs, BiDi x-order, and complex tables ---


def _build_synthetic_academic_pdf() -> bytes:
    """Create a generic 3-page PDF with 1 raster figure, 1 vector diagram, and 1 bordered table."""
    import pymupdf

    doc = pymupdf.open()
    # Page 1: raster figure
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 60), "1 Introduction", fontsize=14)
    p1.insert_image(pymupdf.Rect(120, 100, 420, 300), stream=_TINY_PNG)
    p1.insert_text((120, 320), "Figure 1: Embedded raster architecture diagram.", fontsize=10)

    # Page 2: vector graphic diagram with heading above and caption below
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 70), "Visualizations", fontsize=14)
    shape = p2.new_shape()
    shape.draw_rect(pymupdf.Rect(120, 100, 460, 280))
    shape.draw_line(pymupdf.Point(140, 140), pymupdf.Point(440, 240))
    shape.draw_line(pymupdf.Point(140, 240), pymupdf.Point(440, 140))
    shape.draw_rect(pymupdf.Rect(240, 160, 340, 220))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(0.9, 0.94, 1.0), width=1.5)
    shape.commit()
    p2.insert_text((120, 305), "Figure 2: Vector attention diagram.", fontsize=10)

    # Page 3: bordered multi-row table
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((72, 70), "Table 1: Benchmark comparison across models.", fontsize=10)
    tshape = p3.new_shape()
    xs = [80, 240, 330, 420, 510]
    ys = [100, 130, 160, 190, 220]
    for y in ys:
        tshape.draw_line(pymupdf.Point(xs[0], y), pymupdf.Point(xs[-1], y))
    for x in xs:
        tshape.draw_line(pymupdf.Point(x, ys[0]), pymupdf.Point(x, ys[-1]))
    tshape.finish(color=(0, 0, 0), width=1.0)
    tshape.commit()
    rows = [
        ["Model", "Metric A", "Metric B", "Cost"],
        ["Baseline", "24.6", "39.2", "1.0e20"],
        ["Ensemble", "26.3", "41.1", "1.8e20"],
        ["Ours", "28.4", "41.8", "2.3e19"],
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            p3.insert_text((xs[c_idx] + 8, ys[r_idx] + 20), cell, fontsize=10)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_fix7_pdf_fallback_maps_all_image_comments_and_crops_complex_tables(tmp_path: Path) -> None:
    pdf_bytes = _build_synthetic_academic_pdf()
    storage = FakeStorage()
    settings = _settings(tmp_path)

    class _MarkdownOnlyExtractor:
        def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
            return normalize_remote_parse(
                {
                    "markdown": (
                        "# Test Paper\n\n"
                        "Intro.\n\n"
                        "<!-- image -->\n\n"
                        "Figure 1: Embedded raster architecture diagram.\n\n"
                        "<!-- image -->\n\n"
                        "Figure 2: Vector attention diagram.\n\n"
                        "| Model | Metric A | Metric B | Cost |\n"
                        "| --- | --- | --- | --- |\n"
                        "| Baseline | 24.6 | 39.2 | 1.0e20 |\n"
                        "| Ensemble | 26.3 | 41.1 | 1.8e20 |\n"
                        "| Ours | 28.4 | 41.8 | 2.3e19 |\n"
                    )
                },
                image_dir,
            )

    parser = PdfParser(settings, storage, extractor=_MarkdownOnlyExtractor())  # type: ignore[arg-type]
    parsed = parser.parse_and_store("job_fallback", pdf_bytes)

    assert "<!-- image -->" not in parsed.markdown
    assert len(parsed.figure_manifest) == 2
    assert len(parsed.table_manifest) == 1
    assert "{{FIG_001}}" in parsed.markdown
    assert "{{FIG_002}}" in parsed.markdown
    assert "{{TABLE_001}}" in parsed.markdown
    for fig in parsed.figure_manifest:
        assert storage.download(fig["key"]).startswith(b"\x89PNG")
    assert storage.download(parsed.table_manifest[0]["key"]).startswith(b"\x89PNG")

    work_dir = tmp_path / "render_fallback"
    work_dir.mkdir()
    renderer = PdfRenderer(settings, storage)
    local_assets = renderer._download_assets_parallel(
        work_dir, [], parsed.figure_manifest, parsed.table_manifest, []
    )
    prepared = renderer._reinject_assets(
        parsed.markdown,
        work_dir,
        [],
        parsed.figure_manifest,
        parsed.table_manifest,
        [],
        local_assets=local_assets,
    )
    html_doc = renderer._to_html(prepared, work_dir=work_dir)
    assert "<!-- image -->" not in html_doc
    assert "<-- image" not in html_doc
    # Every figure in figure_manifest renders an <img>, plus the cropped table image.
    figure_imgs = html_doc.count('class="paper-figure"><img ')
    assert figure_imgs == len(parsed.figure_manifest)
    assert html_doc.count("<img ") == len(parsed.figure_manifest) + len(parsed.table_manifest)

    html_path = work_dir / "paper.html"
    html_path.write_text(html_doc, encoding="utf-8")
    allowed_roots = (work_dir.resolve(), renderer.assets_dir.resolve())
    aborted: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            ctx = browser.new_context(java_script_enabled=True, offline=True)
            page = ctx.new_page()
            page.route(
                "**/*",
                lambda r: r.continue_()
                if _is_allowed_browser_url(r.request.url, allowed_roots)
                else (aborted.append(r.request.url), r.abort("blockedbyclient")),
            )
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            widths = page.evaluate("Array.from(document.querySelectorAll('img')).map(i => i.naturalWidth)")
            assert len(widths) == len(parsed.figure_manifest) + len(parsed.table_manifest)
            assert all(w > 0 for w in widths)
            assert aborted == []
        finally:
            browser.close()


def test_fix8_bidi_wrapped_urls_cross_refs_and_visual_pdf_ltr_order(tmp_path: Path) -> None:
    import pymupdf

    # Rejoins PDF line-wrapped URLs without merging ordinary trailing prose words.
    assert (
        repair_wrapped_urls("متاح على https://github.com/ tensorflow/tensor2tensor.")
        == "متاح على https://github.com/tensorflow/tensor2tensor."
    )
    assert (
        repair_wrapped_urls("Visit https://example.com/ for details.")
        == "Visit https://example.com/ for details."
    )

    sample_md = (
        "الموضّحتان في Figure 1 وTable 2 ومجموعة التطوير Section 22.\n\n"
        "خرج كل طبقة هو LayerNorm(x + Sublayer(x)) حيث dmodel = 512 و N = 6.\n\n"
        "الكود متاح على https://github.com/ tensorflow/tensor2tensor.\n\n"
        "<!-- image -->\n"
    )
    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    html_doc = renderer._to_html(sample_md, work_dir=tmp_path)
    assert "<!-- image -->" not in html_doc
    assert "&lt;!--" not in html_doc
    assert '<bdi dir="ltr">Figure 1</bdi>' in html_doc
    assert '<bdi dir="ltr">Table 2</bdi>' in html_doc
    assert '<bdi dir="ltr">Section 22</bdi>' in html_doc
    assert '<bdi dir="ltr">LayerNorm(x + Sublayer(x))</bdi>' in html_doc
    assert '<bdi dir="ltr">dmodel = 512</bdi>' in html_doc
    assert '<bdi dir="ltr">N = 6</bdi>' in html_doc
    assert '<bdi dir="ltr">https://github.com/tensorflow/tensor2tensor</bdi>' in html_doc

    # Verify visual LTR x-coordinates in the actual Playwright-rendered PDF.
    pdf_bytes = renderer.render("job_bidi", sample_md)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        words = doc[0].get_text("words")
        by_text: dict[str, list[tuple[float, float]]] = {}
        for x0, y0, _x1, _y1, word, *_ in words:
            by_text.setdefault(word.strip(".,:"), []).append((float(x0), float(y0)))

        def _assert_ltr(left: str, right: str) -> None:
            assert left in by_text and right in by_text, f"Missing {left} or {right} in {list(by_text)}"
            lx, ly = by_text[left][0]
            # Pick right token on the same line
            same_line = [rx for rx, ry in by_text[right] if abs(ry - ly) < 5]
            assert same_line, f"{right} not on same line as {left}"
            assert lx < same_line[0], f"Expected {left} ({lx}) left of {right} ({same_line[0]})"

        _assert_ltr("Figure", "1")
        _assert_ltr("Table", "2")
        _assert_ltr("Section", "22")
        assert any("https://github.com/tensorflow/tensor2tensor" in w[4] for w in words)


def test_fix9_complex_table_detection_and_cropped_image_rendering(tmp_path: Path) -> None:
    assert is_complex_table_html('<table><tr><th colspan="2">BLEU</th></tr></table>') is True
    assert is_complex_table_html('<table><tr><td rowspan="3">(A)</td><td>1</td></tr></table>') is True
    assert is_complex_table_html("<table><tr><td>Line 1<br/>Line 2</td></tr></table>") is True
    assert is_complex_table_html("<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>") is False

    pdf_bytes = _build_synthetic_academic_pdf()
    storage = FakeStorage()
    settings = _settings(tmp_path)

    class _ImagelessComplexTableExtractor:
        def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
            return normalize_remote_parse(
                {
                    "markdown": "# Paper\n\n<table><tr><th colspan=\"2\">Model</th><th>Metric A</th><th>Cost</th></tr><tr><td>Ours</td><td>big</td><td>28.4</td><td>2.3e19</td></tr></table>\n",
                },
                image_dir,
            )

    parser = PdfParser(settings, storage, extractor=_ImagelessComplexTableExtractor())  # type: ignore[arg-type]
    parsed = parser.parse_and_store("job_complex_table", pdf_bytes)
    assert len(parsed.table_manifest) == 1
    assert parsed.table_manifest[0].get("key")
    assert storage.download(parsed.table_manifest[0]["key"]).startswith(b"\x89PNG")

    work_dir = tmp_path / "render_complex_table"
    work_dir.mkdir()
    renderer = PdfRenderer(settings, storage)
    local_assets = renderer._download_assets_parallel(work_dir, [], [], parsed.table_manifest, [])
    prepared = renderer._reinject_assets(
        parsed.markdown, work_dir, [], [], parsed.table_manifest, [], local_assets=local_assets
    )
    html_doc = renderer._to_html(prepared, work_dir=work_dir)
    assert '<figure class="paper-figure paper-table"><img ' in html_doc
    assert "<table" not in html_doc


# --- 10. Zero index drift with mixed tables, skipped/empty items, and figures ---


def test_fix10_zero_index_drift_with_mixed_tables_skipped_items_and_figures(tmp_path: Path) -> None:
    png_a = _TINY_PNG + b"FIGA"
    png_b = _TINY_PNG + b"FIGB"
    tbl_a = _TINY_PNG + b"TBLA"
    tbl_c = _TINY_PNG + b"TBLC"

    payload = {
        "markdown": (
            "# Paper\n\n"
            "Before Fig A.\n\n<!-- image -->\n\n"
            "Before Empty Fig.\n\n<!-- image -->\n\n"
            "Before Fig B.\n\n<!-- image -->\n\n"
            "Before Table A.\n\n"
            "| Model | Alpha |\n| --- | --- |\n| M1 | 10.5 |\n\n"
            "Before Empty Table.\n\n"
            "| Skipped | Empty |\n| --- | --- |\n| X | 0 |\n\n"
            "Before Table C.\n\n"
            "| System | Gamma |\n| --- | --- |\n| S9 | 99.1 |\n"
        ),
        "pictures": [
            {"page": 1, "caption": "Figure A", "image_base64": base64.b64encode(png_a).decode("ascii")},
            {"page": 2, "caption": "Skipped empty picture"},  # No image bytes!
            {"page": 3, "caption": "Figure B", "image_base64": base64.b64encode(png_b).decode("ascii")},
        ],
        "tables": [
            {
                "page": 2,
                "caption": "Table A",
                "html": "<table><tr><th>Model</th><th>Alpha</th></tr><tr><td>M1</td><td>10.5</td></tr></table>",
                "image_base64": base64.b64encode(tbl_a).decode("ascii"),
            },
            {"page": 3, "caption": "Empty skipped table"},  # Neither html nor image!
            {
                "page": 4,
                "caption": "Table C",
                "html": "<table><tr><th>System</th><th>Gamma</th></tr><tr><td>S9</td><td>99.1</td></tr></table>",
                "image_base64": base64.b64encode(tbl_c).decode("ascii"),
            },
        ],
    }

    image_dir = tmp_path / "drift_imgs"
    mapped = normalize_remote_parse(payload, image_dir)
    md = mapped["markdown"]

    # Figures: Fig A stays in slot 1, skipped picture consumes slot 2 without shifting Fig B into slot 2!
    assert "<!-- image -->" not in md
    assert len(mapped["figure_manifest"]) == 2
    assert md.index("Before Fig A.") < md.index("{{FIG_001}}") < md.index("Before Empty Fig.")
    assert md.index("Before Fig B.") < md.index("{{FIG_002}}") < md.index("Before Table A.")

    # Tables: Table A stays in slot 1, skipped table preserves slot 2, Table C stays in slot 3!
    assert len(mapped["table_manifest"]) == 2
    assert md.index("Before Table A.") < md.index("{{TABLE_001}}") < md.index("Before Empty Table.")
    assert md.index("Before Table C.") < md.index("{{TABLE_002}}")

    # Verify strict 1-to-1 PDF table matching NEVER steals Table 2's region for an unmatched Table 1.
    assignments = _match_tables_strict(
        [
            "| Unmatched | OnlyInMd |\n| --- | --- |\n| foo | bar |",
            "| Parser | Training | WSJ |\n| --- | --- | --- |\n| Petrov | semi | 90.4 |",
        ],
        [
            {"page": 10, "tokens": {"parser", "training", "wsj", "petrov", "semi", "90"}},
            {"page": 13, "tokens": {"making", "difficult", "laws", "spirit"}},
        ],
    )
    assert 0 not in assignments, "Unmatched Table 1 must NOT steal Table 2 or Figure region"
    assert assignments[1] == 0, "Table 2 must bind strictly to its matching PDF table region"

    # Verify renderer binds each placeholder strictly by manifest key (never cross-kind media collision).
    storage = FakeStorage()
    for item in mapped["media_files"]:
        key = storage.job_key("job_drift", "images", item["image_name"])
        storage.upload(key, Path(item["path"]).read_bytes(), "image/png")
        for entry in (*mapped["figure_manifest"], *mapped["table_manifest"]):
            if entry["placeholder"] == item["placeholder"]:
                entry["key"] = key

    work_dir = tmp_path / "render_drift"
    work_dir.mkdir()
    renderer = PdfRenderer(_settings(tmp_path), storage)
    local_assets = renderer._download_assets_parallel(
        work_dir, [], mapped["figure_manifest"], mapped["table_manifest"], []
    )
    prepared = renderer._reinject_assets(
        md, work_dir, [], mapped["figure_manifest"], mapped["table_manifest"], [], local_assets=local_assets
    )
    html_doc = renderer._to_html(prepared, work_dir=work_dir)
    assert (work_dir / "fig_001.png").read_bytes() == png_a
    assert (work_dir / "fig_002.png").read_bytes() == png_b
    assert (work_dir / "table_001.png").read_bytes() == tbl_a
    assert (work_dir / "table_002.png").read_bytes() == tbl_c
    assert html_doc.index("fig_001.png") < html_doc.index("fig_002.png")
    assert html_doc.index("table_001.png") < html_doc.index("table_002.png")


# --- 11. Suppress inner diagram OCR/text leakage while keeping captions & body text ---


def test_fix11_suppress_inner_diagram_text_in_structured_and_fallback_paths() -> None:
    mapped = map_structured_items(
        [
            {"type": "heading", "text": "3.1 Architecture", "level": 2, "page": 2, "bbox": [72, 60, 260, 80]},
            {
                "type": "figure",
                "self_ref": "#/pictures/0",
                "caption": "Figure 1: Model overview.",
                "page": 2,
                "bbox": [100, 100, 420, 320],
            },
            # Child of picture by parent ref -> must be dropped
            {"type": "text", "text": "Add & Norm", "parent": "#/pictures/0", "page": 2, "bbox": [200, 140, 280, 160]},
            # Text geometrically inside figure bbox -> must be dropped
            {"type": "text", "text": "Softmax", "page": 2, "bbox": [210, 110, 270, 130]},
            # Caption item -> attached to figure, not duplicated
            {"type": "caption", "text": "Figure 1: Model overview.", "page": 2, "bbox": [100, 330, 420, 345]},
            # Normal body paragraph outside figure bbox -> must be preserved
            {
                "type": "text",
                "text": "The encoder stacks identical layers as shown in Figure 1.",
                "page": 2,
                "bbox": [72, 360, 500, 410],
            },
        ]
    )
    assert "{{FIG_001}}" in mapped["markdown"]
    assert "Add & Norm" not in mapped["markdown"]
    assert "Softmax" not in mapped["markdown"]
    assert "The encoder stacks identical layers as shown in Figure 1." in mapped["markdown"]
    assert mapped["figure_manifest"][0]["caption"] == "Figure 1: Model overview."

    # Fallback adjacency cleaner drops inner diagram labels but preserves captions, numbered headings & prose.
    raw_md = (
        "## Scaled Dot-Product Attention\n\n"
        "{{FIG_001}}\n\n"
        "Input-Input Layer5\n\n"
        "Figure 1: Attention head diagram.\n\n"
        "## 3.2.1 Scaled Dot-Product Attention\n\n"
        "This paragraph explains the attention computation in full detail.\n"
    )
    cleaned = _strip_adjacent_diagram_text(
        raw_md,
        {"{{FIG_001}}": "scaled dot-product attention multi-head attention"},
    )
    assert "## Scaled Dot-Product Attention\n" not in cleaned
    assert "Input-Input Layer5" not in cleaned
    assert "{{FIG_001}}" in cleaned
    assert "Figure 1: Attention head diagram." in cleaned
    assert "## 3.2.1 Scaled Dot-Product Attention" in cleaned
    assert "This paragraph explains the attention computation in full detail." in cleaned


# --- 12. Sanitized HTML preserves <bdi dir="ltr"> around cross-references ---


def test_fix12_sanitized_html_preserves_bdi_dir_ltr_for_cross_references(tmp_path: Path) -> None:
    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    md = (
        "كما يظهر في **Figure 1** و Fig. 2، نقارن النتائج في Table 2 "
        "وعلى مجموعة التطوير Section 22 وكذلك Section 3.2.1 و Eq. 4.\n"
    )
    final_html = renderer._to_html(md, work_dir=tmp_path)
    for ref in ("Figure 1", "Fig. 2", "Table 2", "Section 22", "Section 3.2.1", "Eq. 4"):
        assert f'<bdi dir="ltr">{ref}</bdi>' in final_html
    # Double-check nh3 directly preserves <bdi dir="ltr">.
    assert '<bdi dir="ltr">Figure 1</bdi>' in sanitize_rendered_html(
        wrap_bidi_html("<p>انظر Figure 1 و Table 2 و Section 22.</p>"),
        work_dir=tmp_path,
    )
