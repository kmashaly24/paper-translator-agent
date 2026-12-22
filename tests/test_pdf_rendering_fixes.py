"""Generic regression tests for all 6 PDF rendering, sanitization, and parsing fixes."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

from helpers.config import Settings
from tests.fakes import FakeStorage
from utils.pdf_parser import normalize_remote_parse, number_reference_entries
from utils.pdf_renderer import (
    PdfRenderer,
    _collapse_repeated_table_spans,
    _is_allowed_browser_url,
    escape_comparisons,
    normalize_latex_for_katex,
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
