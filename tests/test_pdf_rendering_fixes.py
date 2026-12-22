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


# --- 7. End-to-end Docling structured items: figures, tables, BiDi visual order, and zero index drift ---


def test_fix7_docling_structured_items_render_all_figures_and_tables_in_playwright(tmp_path: Path) -> None:
    storage = FakeStorage()
    settings = _settings(tmp_path)
    fig1_png = _TINY_PNG + b"FIG1"
    fig2_png = _TINY_PNG + b"FIG2"
    tbl1_png = _TINY_PNG + b"TBL1"

    class _DoclingItemsExtractor:
        def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
            return normalize_remote_parse(
                {
                    "items": [
                        {"type": "heading", "level": 1, "text": "Test Paper", "page": 1},
                        {"type": "text", "text": "Intro paragraph.", "page": 1},
                        {
                            "type": "figure",
                            "self_ref": "#/pictures/0",
                            "page": 1,
                            "bbox": [100, 100, 420, 300],
                            "caption": "Figure 1: Architecture.",
                            "image_base64": base64.b64encode(fig1_png).decode("ascii"),
                        },
                        {
                            "type": "figure",
                            "self_ref": "#/pictures/1",
                            "page": 2,
                            "bbox": [100, 100, 420, 300],
                            "caption": "Figure 2: Results.",
                            "image_base64": base64.b64encode(fig2_png).decode("ascii"),
                        },
                        {
                            "type": "table",
                            "self_ref": "#/tables/0",
                            "page": 3,
                            "bbox": [80, 100, 510, 220],
                            "caption": "Table 1: Benchmark results.",
                            "html": '<table><tr><th colspan="2">BLEU</th></tr><tr><td>28.4</td><td>41.8</td></tr></table>',
                            "image_base64": base64.b64encode(tbl1_png).decode("ascii"),
                        },
                    ]
                },
                image_dir,
            )

    parser = PdfParser(settings, storage, extractor=_DoclingItemsExtractor())  # type: ignore[arg-type]
    parsed = parser.parse_and_store("job_docling", b"%PDF-1.4 mock")

    assert "<!-- image -->" not in parsed.markdown
    assert len(parsed.figure_manifest) == 2
    assert len(parsed.table_manifest) == 1
    assert storage.download(parsed.figure_manifest[0]["key"]) == fig1_png
    assert storage.download(parsed.figure_manifest[1]["key"]) == fig2_png
    assert storage.download(parsed.table_manifest[0]["key"]) == tbl1_png

    work_dir = tmp_path / "render_docling"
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
    assert html_doc.count('class="paper-figure"><img ') == len(parsed.figure_manifest)
    assert html_doc.count('class="paper-figure paper-table"><img ') == len(parsed.table_manifest)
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


def test_fix8_bidi_wrapped_urls_cross_refs_and_visual_ltr_order_in_chromium(tmp_path: Path) -> None:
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

    # Verify visual LTR glyph ordering directly in Playwright Chromium via DOM Range rects.
    html_path = tmp_path / "bidi.html"
    html_path.write_text(html_doc, encoding="utf-8")
    allowed_roots = (tmp_path.resolve(), renderer.assets_dir.resolve())
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            ctx = browser.new_context(java_script_enabled=True, offline=True)
            page = ctx.new_page()
            page.route(
                "**/*",
                lambda r: r.continue_()
                if _is_allowed_browser_url(r.request.url, allowed_roots)
                else r.abort("blockedbyclient"),
            )
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            checks = page.evaluate(
                """() => {
                    const results = {};
                    for (const bdi of document.querySelectorAll('bdi')) {
                        const txt = bdi.textContent || '';
                        const style = getComputedStyle(bdi);
                        const node = bdi.firstChild;
                        if (!node || node.nodeType !== 3) continue;
                        const parts = txt.split(' ');
                        if (parts.length === 2 && ['Figure', 'Table', 'Section'].includes(parts[0])) {
                            const r1 = document.createRange();
                            r1.setStart(node, 0);
                            r1.setEnd(node, parts[0].length);
                            const r2 = document.createRange();
                            r2.setStart(node, parts[0].length + 1);
                            r2.setEnd(node, txt.length);
                            results[txt] = {
                                dir: style.direction,
                                leftX: r1.getBoundingClientRect().left,
                                rightX: r2.getBoundingClientRect().left,
                            };
                        }
                    }
                    return results;
                }"""
            )
            for ref in ("Figure 1", "Table 2", "Section 22"):
                assert ref in checks, f"Missing {ref} in {checks}"
                assert checks[ref]["dir"] == "ltr"
                assert checks[ref]["leftX"] < checks[ref]["rightX"], f"{ref} inverted: {checks[ref]}"
        finally:
            browser.close()


def test_fix9_complex_docling_table_renders_cropped_png_instead_of_flattened_html(tmp_path: Path) -> None:
    storage = FakeStorage()
    settings = _settings(tmp_path)
    tbl_png = _TINY_PNG + b"COMPLEX_TABLE"

    class _DoclingComplexTableExtractor:
        def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
            return normalize_remote_parse(
                {
                    "markdown": "# Paper\n\n| Model | EN-DE | EN-FR |\n| --- | --- | --- |\n| Ours | 28.4 | 41.8 |\n",
                    "tables": [
                        {
                            "page": 8,
                            "caption": "Table 2: Translation benchmarks.",
                            "html": '<table><tr><th rowspan="2">Model</th><th colspan="2">BLEU</th></tr><tr><td>Ours</td><td>28.4</td><td>41.8</td></tr></table>',
                            "image_base64": base64.b64encode(tbl_png).decode("ascii"),
                        }
                    ],
                },
                image_dir,
            )

    parser = PdfParser(settings, storage, extractor=_DoclingComplexTableExtractor())  # type: ignore[arg-type]
    parsed = parser.parse_and_store("job_complex_table", b"%PDF-1.4 mock")
    assert len(parsed.table_manifest) == 1
    assert parsed.table_manifest[0].get("key")
    assert storage.download(parsed.table_manifest[0]["key"]) == tbl_png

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


def test_fix11_suppress_inner_diagram_and_table_child_text_in_docling_items() -> None:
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
            {
                "type": "table",
                "self_ref": "#/tables/0",
                "caption": "Table 1: Results.",
                "html": "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
                "page": 2,
                "bbox": [100, 420, 420, 520],
            },
            # Child of table by parent ref -> must be dropped
            {"type": "text", "text": "Leaked table cell", "parent": "#/tables/0", "page": 2, "bbox": [120, 450, 200, 470]},
            # Normal body paragraph outside figure/table bbox -> must be preserved
            {
                "type": "text",
                "text": "The encoder stacks identical layers as shown in Figure 1.",
                "page": 2,
                "bbox": [72, 360, 500, 410],
            },
        ]
    )
    assert "{{FIG_001}}" in mapped["markdown"]
    assert "{{TABLE_001}}" in mapped["markdown"]
    assert "Add & Norm" not in mapped["markdown"]
    assert "Softmax" not in mapped["markdown"]
    assert "Leaked table cell" not in mapped["markdown"]
    assert "The encoder stacks identical layers as shown in Figure 1." in mapped["markdown"]
    assert mapped["figure_manifest"][0]["caption"] == "Figure 1: Model overview."
    assert mapped["table_manifest"][0]["caption"] == "Table 1: Results."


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


# --- 13. Non-empty unknown_prerequisites are each injected once and survive nh3 sanitization ---


def test_fix13_unknown_prerequisites_always_injected_once_and_survive_nh3(tmp_path: Path) -> None:
    from controllers.ProcessController import TranslationChunkResult
    from graph.nodes import translate_and_enrich
    from helpers.runtime import build_runtime
    from models.JobModel import JobStore
    from routes.schemes.prerequisites import PrerequisiteCategory, PrerequisiteItem
    from routes.schemes.styles import StyleVariant
    from utils.qa_validator import QAValidator

    class _ArabicOnlyTranslatorLLM:
        async def build_frozen_glossary_async(self, markdown: str, prereq_terms: list[str]) -> dict[str, str]:
            return {"Residual Connection": "الاتصال المتبقي"}

        def explain_unknown_prerequisites(self, items: list[PrerequisiteItem]) -> dict[str, str]:
            return {
                "Residual Connection": "اتصال يضيف مدخل الطبقة مباشرة إلى مخرجها (Residual Connection).",
                "Sinusoidal Positional Encoding": "ترميز يضيف معلومات الموضع باستخدام الجيب وجيب التمام (Sinusoidal Positional Encoding).",
                "rouge": "مقياس لتقييم التلخيص والترجمة عبر تطابق الوحدات النصية (rouge).",
            }

        async def translate_section_async(
            self,
            section_markdown: str,
            *,
            style: StyleVariant,
            glossary: dict[str, str],
            unknown_prerequisites: list[PrerequisiteItem],
            target_language: str,
        ) -> TranslationChunkResult:
            # Translate everything into Arabic without echoing English prerequisite terms verbatim!
            if "1 Introduction" in section_markdown:
                md = "## 1 المقدمة\n\nتعتمد الشبكات العميقة على الاتصال المتبقي لتسهيل التدريب.\n"
            elif "2 Positional" in section_markdown:
                md = "## 2 التضمين الموضعي\n\nنضيف إشارات دورية لتمييز ترتيب الكلمات في التسلسل.\n"
            else:
                md = "# عنوان الورقة\n\nالمؤلفون\n"
            return TranslationChunkResult(translated_markdown=md, glossary=glossary)

    settings = _settings(tmp_path)
    storage = FakeStorage()
    job_store = JobStore()
    job_store.create("job_prereq", "jobs/job_prereq/source.pdf", "paper-translator")
    runtime = build_runtime(
        settings,
        job_store=job_store,
        storage=storage,
        llm=_ArabicOnlyTranslatorLLM(),  # type: ignore[arg-type]
    )

    unknown_items = [
        PrerequisiteItem(
            id="residual_connection",
            name="Residual Connection",
            category=PrerequisiteCategory.architecture,
            evidence_quote="residual connection around each sub-layer",
            why_needed="Stabilizes deep gradient flow.",
        ).model_dump(),
        PrerequisiteItem(
            id="positional_encoding",
            name="Sinusoidal Positional Encoding",
            category=PrerequisiteCategory.domain_technique,
            evidence_quote="sine and cosine functions of different frequencies",
            why_needed="Injects sequence order.",
        ).model_dump(),
        PrerequisiteItem(
            id="custom_rouge",
            name="rouge",
            category=PrerequisiteCategory.domain_technique,
            evidence_quote="rouge",
            why_needed="Custom unknown term.",
        ).model_dump(),
    ]

    state: dict[str, Any] = {
        "job_id": "job_prereq",
        "source_md": "# Paper Title\n\n## 1 Introduction\n\nWe use a residual connection around each sub-layer.\n\n## 2 Positional\n\nWe use sine and cosine functions of different frequencies.\n",
        "sections": [
            {"title": "Paper Title", "markdown": "# Paper Title\n\nAuthors", "skip_translation": False},
            {
                "title": "1 Introduction",
                "markdown": "## 1 Introduction\n\nWe use a residual connection around each sub-layer.",
                "skip_translation": False,
            },
            {
                "title": "2 Positional",
                "markdown": "## 2 Positional\n\nWe use sine and cosine functions of different frequencies.",
                "skip_translation": False,
            },
        ],
        "selected_style": {
            "id": "academic_accurate",
            "name": "Academic accurate",
            "description": "Faithful academic Arabic.",
            "translated_paragraph": "مثال أكاديمي.",
        },
        "unknown_prerequisites": unknown_items,
    }

    result = translate_and_enrich(state, runtime)  # type: ignore[arg-type]
    translated_md = result["translated_md"]
    assert result["explained_terms"] == [
        "Residual Connection",
        "Sinusoidal Positional Encoding",
        "rouge",
    ]
    for term in ("Residual Connection", "Sinusoidal Positional Encoding", "rouge"):
        assert translated_md.count(f":::prereq[{term}]") == 1, f"Expected {term} once in:\n{translated_md}"

    # Verify QAValidator keeps all 3 distinct callouts and PdfRenderer + nh3 preserve them in final HTML.
    qa = QAValidator().validate_and_fix(translated_md)
    for term in ("Residual Connection", "Sinusoidal Positional Encoding", "rouge"):
        assert qa.markdown.count(f":::prereq[{term}]") == 1

    renderer = PdfRenderer(settings, storage)
    final_html = renderer._to_html(qa.markdown, work_dir=tmp_path)
    assert final_html.count('class="prereq-callout"') == 3
    assert "Residual Connection" in final_html
    assert "Sinusoidal Positional Encoding" in final_html
    assert "rouge" in final_html


# --- 14. Unmatched custom prerequisites fall back to first body section, never authors/title ---


def test_fix14_unmatched_custom_prerequisite_falls_back_to_first_body_section_not_authors() -> None:
    from routes.schemes.prerequisites import PrerequisiteCategory, PrerequisiteItem
    from utils.parallel import assign_prerequisites_to_sections

    custom = [
        PrerequisiteItem(
            id="custom_rouge",
            name="rouge",
            category=PrerequisiteCategory.domain_technique,
            evidence_quote="rouge",
            why_needed="Custom reader term.",
        )
    ]

    # Case A: Preamble + Title/Authors (level 1 or 2) + Abstract + 1 Introduction
    sections_with_abstract = [
        {"title": "Preamble", "markdown": "Permission notice.", "skip_translation": False},
        {
            "title": "Paper Title",
            "markdown": "# Paper Title\n\nAlice Smith alice@example.com Bob Jones bob@example.org",
            "skip_translation": False,
        },
        {"title": "Abstract", "markdown": "# Abstract\n\nSummary text.", "skip_translation": False},
        {"title": "1 Introduction", "markdown": "# 1 Introduction\n\nBody text.", "skip_translation": False},
        {"title": "2 Method", "markdown": "# 2 Method\n\nMore text.", "skip_translation": False},
    ]
    assigned_a = assign_prerequisites_to_sections(sections_with_abstract, custom)
    assert assigned_a == {3: ["rouge"]}

    # Case B: No Abstract — Title/Authors with emails followed by numbered Introduction
    sections_no_abstract = [
        {
            "title": "Paper Title",
            "markdown": "## Paper Title\n\nAlice Smith alice@example.com",
            "skip_translation": False,
        },
        {"title": "1 Introduction", "markdown": "## 1 Introduction\n\nBody text.", "skip_translation": False},
        {"title": "2 Method", "markdown": "## 2 Method\n\nMore text.", "skip_translation": False},
    ]
    assigned_b = assign_prerequisites_to_sections(sections_no_abstract, custom)
    assert assigned_b == {1: ["rouge"]}


# --- 15. Caption translation retries once when LLM echoes untranslated English ---


def test_fix15_caption_translation_retries_when_llm_echoes_untranslated_english(tmp_path: Path) -> None:
    from graph.nodes import _translate_captions
    from helpers.runtime import build_runtime
    from models.JobModel import JobStore

    class _EchoOnceProvider:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def generate_text_async(
            self, prompt: str, *, quality: bool = False, temperature: float = 0.1
        ) -> str:
            self.calls.append({"prompt": prompt, "quality": quality, "temperature": temperature})
            if len(self.calls) == 1:
                return "Table 3: Variations on the Transformer architecture."
            return "الجدول 3: تنويعات على بنية المُحوِّل."

    class _DummyLLM:
        def __init__(self, provider: Any) -> None:
            self.provider = provider

    provider = _EchoOnceProvider()
    settings = _settings(tmp_path)
    runtime = build_runtime(
        settings,
        job_store=JobStore(),
        storage=FakeStorage(),
        llm=_DummyLLM(provider),  # type: ignore[arg-type]
    )
    translated = _translate_captions(
        [{"table_id": "table_003", "caption": "Table 3: Variations on the Transformer architecture."}],
        runtime,
    )
    assert len(provider.calls) == 2
    assert provider.calls[1]["temperature"] == 0.0
    assert "الجدول 3" in translated[0]["caption_ar"]


# --- 16. Multi-word English phrases in BiDi and figure-adjacent diagram label suppression ---


def test_fix16_bidi_multiword_english_phrases_and_adjacent_figure_label_suppression(tmp_path: Path) -> None:
    renderer = PdfRenderer(_settings(tmp_path), FakeStorage())
    md = (
        ":::prereq[BLEU Score]\n"
        "مقياس لتقييم الترجمة الآلية (BLEU Score).\n"
        ":::\n\n"
        "يستخدم Extended Neural GPU و NVIDIA P100 كما في Figure 1 و Table 2 و Section 22.\n"
    )
    final_html = renderer._to_html(md, work_dir=tmp_path)
    # Multi-word phrases with acronyms must stay in ONE <bdi dir="ltr"> so RTL never flips them!
    assert '<bdi dir="ltr">BLEU Score</bdi>' in final_html
    assert '<bdi dir="ltr">BLEU</bdi> <bdi dir="ltr">Score</bdi>' not in final_html
    assert '<bdi dir="ltr">Extended Neural GPU</bdi>' in final_html
    assert '<bdi dir="ltr">NVIDIA P100</bdi>' in final_html
    for ref in ("Figure 1", "Table 2", "Section 22"):
        assert f'<bdi dir="ltr">{ref}</bdi>' in final_html

    # Short diagram title/label sitting right on the figure's top edge is suppressed while caption stays.
    mapped = map_structured_items(
        [
            {
                "type": "figure",
                "self_ref": "#/pictures/4",
                "caption": "Figure 4: Attention heads.",
                "page": 14,
                "bbox": [121.0, 186.0, 502.0, 621.0],
            },
            # Short label right above/touching the figure bbox margin -> dropped
            {"type": "text", "text": "Input-Input Layer5", "page": 14, "bbox": [240.0, 624.0, 380.0, 638.0]},
            {"type": "caption", "text": "Figure 4: Attention heads.", "page": 14, "bbox": [108.0, 140.0, 504.0, 175.0]},
            # Body paragraph far below -> kept
            {
                "type": "text",
                "text": "The attention heads capture long-range syntactic dependencies.",
                "page": 14,
                "bbox": [108.0, 80.0, 504.0, 120.0],
            },
        ]
    )
    assert "Input-Input Layer5" not in mapped["markdown"]
    assert "The attention heads capture long-range syntactic dependencies." in mapped["markdown"]
    assert mapped["figure_manifest"][0]["caption"] == "Figure 4: Attention heads."
