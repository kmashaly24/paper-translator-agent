from __future__ import annotations

import html
import logging
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
from uuid import uuid4

import markdown as markdown_lib
import nh3

from helpers.async_utils import run_async
from helpers.config import Settings
from stores.storage.StorageInterface import StorageProtocol
from utils.enrichment import PREREQ_BLOCK_RE
from utils.placeholders import (
    PLACEHOLDER_RE,
    repair_inline_placeholders,
    unescape_html_entities,
)
from utils.temp_cleanup import cleanup_temp_dir

logger = logging.getLogger(__name__)

REFERENCES_HEADING_RE = re.compile(
    r"(^|\n)(#{1,3}\s*)?(المراجع\s*\(References\)|References|Bibliography)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

ALLOWED_HTML_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "br", "hr",
    "ul", "ol", "li", "dl", "dt", "dd",
    "blockquote", "pre", "code",
    "em", "strong", "b", "i", "u", "s", "del", "sup", "sub",
    "a", "div", "span", "bdi", "section",
    "figure", "figcaption", "img",
    "table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "colgroup", "col",
}
CLEAN_CONTENT_TAGS = {"script", "style", "iframe", "object", "embed", "noscript"}
ALLOWED_HTML_ATTRIBUTES = {
    "*": {"class", "dir", "lang"},
    "img": {"src", "alt", "width", "height"},
    "a": {"href", "title"},
    "td": {"colspan", "rowspan"},
    "th": {"colspan", "rowspan"},
}

_REAL_HTML_TAG_RE = re.compile(r"(</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>)")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TOKEN_OR_ENTITY_RE = re.compile(
    r"(<[^>]+>|&(?:[A-Za-z][A-Za-z0-9]+|#\d+|#x[0-9A-Fa-f]+);)"
)
_TRAILING_EQ_TAG_RE = re.compile(r"(?:\s*&\s*)+\(\s*([A-Za-z0-9.\-]+)\s*\)\s*$")
_TRAILING_LINEBREAK_RE = re.compile(r"(?:\\q?quad\s*)*\\\\\s*$")
_UNESCAPED_AMP_RE = re.compile(r"(?<!\\)&")
_DOUBLE_ESCAPED_HTML_RE = re.compile(r"&amp;(amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9A-Fa-f]+);", re.IGNORECASE)
_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_ROW_RE = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.IGNORECASE | re.DOTALL)
_CELL_RE = re.compile(r"<(th|td)([^>]*)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_DUP_REF_NUM_RE = re.compile(r"^(\[\d+\])\s+\1(?=\s|$)")
_REF_LINE_START_RE = re.compile(r"^\[\d+\]\s+")
_WORD_CHAR_RE = re.compile(r"[A-Za-z\u0600-\u06FF]{2,}")


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        if path.is_relative_to(root):
            return True
    except ValueError:
        pass
    norm_path = os.path.normcase(str(path))
    norm_root = os.path.normcase(str(root))
    return norm_path == norm_root or norm_path.startswith(norm_root + os.sep)


def _file_uri_to_path(uri: str) -> Path | None:
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        return None
    raw_path = url2pathname(unquote(parsed.path))
    if not raw_path:
        return None
    try:
        return Path(raw_path).resolve()
    except OSError:
        return None


def _is_allowed_browser_url(url: str, allowed_roots: tuple[Path, ...]) -> bool:
    path = _file_uri_to_path(url)
    if path is None:
        return False
    return any(_path_is_within(path, root) for root in allowed_roots)


def normalize_latex_for_katex(latex: str, *, display: bool = True) -> str:
    """Normalize Docling/CodeFormula LaTeX so KaTeX renders equations crisply."""
    text = html.unescape(latex or "").replace("\\$", "$").strip()
    if not text:
        return ""

    # Strip stray equation-number alignment artifacts like "& & ( 1 )" into \tag{1}.
    eq_tag: str | None = None
    tag_match = _TRAILING_EQ_TAG_RE.search(text)
    if tag_match:
        eq_tag = tag_match.group(1)
        text = text[: tag_match.start()].strip()

    # Strip stray trailing line breaks with nothing following them.
    text = _TRAILING_LINEBREAK_RE.sub("", text).strip()

    # Wrap multi-line or aligned equations containing & or \\ in \begin{aligned}...\end{aligned}.
    has_env = "\\begin{" in text
    needs_aligned = (not has_env) and (bool(_UNESCAPED_AMP_RE.search(text)) or "\\\\" in text)
    if needs_aligned:
        text = f"\\begin{{aligned}}\n{text}\n\\end{{aligned}}"

    if eq_tag and display:
        text = f"{text} \\tag{{{eq_tag}}}"
    return text


def _normalize_table_html_entities(table_html: str) -> str:
    cleaned = table_html or ""
    for _ in range(3):
        updated = _DOUBLE_ESCAPED_HTML_RE.sub(r"&\1;", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _collapse_repeated_table_spans(html_text: str) -> str:
    """Merge repeated adjacent identical cells produced when Markdown flattens colspan."""

    def _strip_tags_text(inner: str) -> str:
        plain = re.sub(r"<[^>]+>", "", inner)
        return re.sub(r"\s+", " ", html.unescape(plain)).strip()

    def _fix_row(row_match: re.Match[str]) -> str:
        open_tr, inner, close_tr = row_match.group(1), row_match.group(2), row_match.group(3)
        if re.search(r"\b(?:colspan|rowspan)\s*=", inner, re.IGNORECASE):
            return row_match.group(0)
        cells = list(_CELL_RE.finditer(inner))
        if len(cells) < 2:
            return row_match.group(0)

        out: list[str] = []
        i = 0
        while i < len(cells):
            tag = cells[i].group(1).lower()
            attrs = cells[i].group(2)
            body = cells[i].group(3)
            norm = _strip_tags_text(body)
            span = 1
            if norm:
                while (
                    i + span < len(cells)
                    and cells[i + span].group(1).lower() == tag
                    and _strip_tags_text(cells[i + span].group(3)) == norm
                ):
                    span += 1
            # Merge any repeated header cells (<th>), or >= 3 repeated word-bearing <td> banner cells.
            should_merge = span > 1 and (
                tag == "th" or (span >= 3 and bool(_WORD_CHAR_RE.search(norm)))
            )
            if should_merge:
                out.append(f'<{tag}{attrs} colspan="{span}">{body}</{tag}>')
                i += span
            else:
                out.append(cells[i].group(0))
                i += 1
        return f"{open_tr}{''.join(out)}{close_tr}"

    def _fix_table(table_match: re.Match[str]) -> str:
        return _ROW_RE.sub(_fix_row, table_match.group(0))

    return _TABLE_BLOCK_RE.sub(_fix_table, html_text or "")


def _format_references_markdown(references_md: str) -> str:
    """Ensure references never duplicate [N] [N] and each entry is its own paragraph."""
    lines = (references_md or "").splitlines()
    blocks: list[str] = []
    current: list[str] = []

    def _flush() -> None:
        if current:
            blocks.append("\n".join(current).strip())
            current.clear()

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            _flush()
            continue
        if stripped.startswith("#"):
            _flush()
            blocks.append(stripped)
            continue
        cleaned = _DUP_REF_NUM_RE.sub(r"\1", stripped)
        if _REF_LINE_START_RE.match(cleaned):
            _flush()
            current.append(cleaned)
        else:
            current.append(cleaned)
    _flush()
    return "\n\n".join(blocks)


def sanitize_rendered_html(html_text: str, *, work_dir: Path | None = None) -> str:
    """Strip unsafe tags, attributes, and external image sources before Chromium renders."""
    resolved_work = work_dir.resolve() if work_dir is not None else None

    def attr_filter(element: str, attribute: str, value: str) -> str | None:
        if element == "img" and attribute == "src":
            path = _file_uri_to_path(value)
            if path is None:
                return None
            if resolved_work is not None and not _path_is_within(path, resolved_work):
                return None
            return value
        if element == "a" and attribute == "href":
            scheme = urlparse(value).scheme.lower()
            if scheme not in {"http", "https", "mailto", ""}:
                return None
            return value
        return value

    return nh3.clean(
        html_text or "",
        tags=ALLOWED_HTML_TAGS,
        clean_content_tags=CLEAN_CONTENT_TAGS,
        attributes=ALLOWED_HTML_ATTRIBUTES,
        attribute_filter=attr_filter,
        url_schemes={"file", "http", "https", "mailto"},
        link_rel=None,
    )


class PdfRenderer:
    def __init__(self, settings: Settings, storage: StorageProtocol) -> None:
        self.settings = settings
        self.storage = storage
        self.assets_dir = Path(__file__).resolve().parents[1] / "assets"
        self.fonts_dir = self.assets_dir / "fonts"
        self.katex_dir = self.assets_dir / "katex"

    def render(
        self,
        job_id: str,
        markdown_text: str,
        media: list[dict] | None = None,
        *,
        figure_manifest: list[dict] | None = None,
        table_manifest: list[dict] | None = None,
        math_manifest: list[dict] | None = None,
    ) -> bytes:
        work_dir = Path(self.settings.temp_dir) / job_id / f"render_{uuid4().hex[:8]}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            local_assets = self._download_assets_parallel(
                work_dir,
                media or [],
                figure_manifest or [],
                table_manifest or [],
                math_manifest or [],
            )
            prepared = self._reinject_assets(
                markdown_text,
                work_dir,
                media or [],
                figure_manifest or [],
                table_manifest or [],
                math_manifest or [],
                local_assets=local_assets,
            )
            html_doc = self._to_html(prepared, work_dir=work_dir)
            html_path = work_dir / "paper.html"
            html_path.write_text(html_doc, encoding="utf-8")
            return self._html_to_pdf(html_path)
        finally:
            cleanup_temp_dir(work_dir, Path(self.settings.temp_dir))

    def _resolve_local_asset(
        self,
        key: str,
        fallback_name: str,
        work_dir: Path,
        local_assets: dict[str, Path] | None,
    ) -> Path:
        cached = (local_assets or {}).get(key)
        if cached is not None:
            return cached
        local_path = work_dir / fallback_name
        local_path.write_bytes(self.storage.download(key))
        return local_path

    def _render_figure_html(
        self,
        *,
        key: str,
        fallback_name: str,
        token: str,
        css_class: str,
        caption_html: str,
        work_dir: Path,
        local_assets: dict[str, Path] | None,
    ) -> str:
        local_path = self._resolve_local_asset(key, fallback_name, work_dir, local_assets)
        return (
            f'\n<figure class="{css_class}">'
            f'<img src="{local_path.resolve().as_uri()}" alt="{html.escape(token)}" />'
            f"{caption_html}</figure>\n"
        )

    def _reinject_assets(
        self,
        markdown_text: str,
        work_dir: Path,
        media: list[dict],
        figure_manifest: list[dict],
        table_manifest: list[dict],
        math_manifest: list[dict],
        local_assets: dict[str, Path] | None = None,
    ) -> str:
        figures = {item.get("placeholder"): item for item in figure_manifest if item.get("placeholder")}
        tables = {item.get("placeholder"): item for item in table_manifest if item.get("placeholder")}
        maths = {item.get("placeholder"): item for item in math_manifest if item.get("placeholder")}
        figure_media = {
            item.get("placeholder"): item
            for item in media
            if item.get("placeholder") and (item.get("kind") or "figure") == "figure"
        }
        table_media = {
            item.get("placeholder"): item
            for item in media
            if item.get("placeholder") and item.get("kind") == "table"
        }

        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            kind = match.group(1)
            if kind == "FIG":
                item = figures.get(token) or figure_media.get(token) or {}
                key = item.get("key")
                if not key:
                    return ""
                caption = html.escape(item.get("caption_ar") or item.get("caption") or "")
                caption_html = f"<figcaption>{caption}</figcaption>" if caption else ""
                return self._render_figure_html(
                    key=key,
                    fallback_name=f"{item.get('image_id') or token}.png",
                    token=token,
                    css_class="paper-figure",
                    caption_html=caption_html,
                    work_dir=work_dir,
                    local_assets=local_assets,
                )
            if kind == "TABLE":
                item = tables.get(token) or table_media.get(token) or {}
                caption = html.escape(item.get("caption_ar") or item.get("caption") or "")
                key = item.get("key")
                caption_html = f"<figcaption>{caption}</figcaption>" if caption else ""
                table_html = _normalize_table_html_entities(item.get("html") or "")
                if not key and table_html:
                    return f'\n<figure class="paper-figure paper-table">{table_html}{caption_html}</figure>\n'
                if not key:
                    return ""
                return self._render_figure_html(
                    key=key,
                    fallback_name=f"{item.get('table_id') or item.get('image_id') or token}.png",
                    token=token,
                    css_class="paper-figure paper-table",
                    caption_html=caption_html,
                    work_dir=work_dir,
                    local_assets=local_assets,
                )
            item = maths.get(token) or {}
            key = item.get("key")
            if key:
                return self._render_figure_html(
                    key=key,
                    fallback_name=f"{item.get('math_id') or token}.png",
                    token=token,
                    css_class="paper-math",
                    caption_html="",
                    work_dir=work_dir,
                    local_assets=local_assets,
                )
            display = bool(item.get("display", True))
            latex = normalize_latex_for_katex(item.get("latex") or token, display=display)
            css = "math-display" if display else "math-inline"
            tag = "div" if css == "math-display" else "span"
            return f'<{tag} class="{css}" dir="ltr">{html.escape(latex)}</{tag}>'

        standalone_only = repair_inline_placeholders(markdown_text or "")
        return PLACEHOLDER_RE.sub(replace, standalone_only)

    def _download_assets_parallel(
        self,
        work_dir: Path,
        media: list[dict],
        figure_manifest: list[dict],
        table_manifest: list[dict],
        math_manifest: list[dict],
    ) -> dict[str, Path]:
        keys: list[str] = []
        for item in [*media, *figure_manifest, *table_manifest, *math_manifest]:
            key = item.get("key")
            if key and key not in keys:
                keys.append(key)
        if not keys:
            return {}
        local_assets: dict[str, Path] = {}
        if hasattr(self.storage, "download_files_parallel"):
            if hasattr(self.storage, "download_file"):
                batch = run_async(self.storage.download_files_parallel(keys, dest_dir=work_dir))
                for item in batch.get("succeeded") or []:
                    local_assets[item["key"]] = Path(item["path"])
                return local_assets
            batch = run_async(self.storage.download_files_parallel(keys))
            for item in batch.get("succeeded") or []:
                key = item["key"]
                local_path = work_dir / Path(key).name
                local_path.write_bytes(item["data"])
                local_assets[key] = local_path
            return local_assets
        for key in keys:
            local_path = work_dir / Path(key).name
            local_path.write_bytes(self.storage.download(key))
            local_assets[key] = local_path
        return local_assets

    def _to_html(self, markdown_text: str, *, work_dir: Path | None = None) -> str:
        cleaned_md = _HTML_COMMENT_RE.sub("", repair_wrapped_urls(markdown_text or ""))
        with_callouts = self._render_prereq_blocks(cleaned_md)
        body_md, references_md = self._split_references(with_callouts)
        body_html = markdown_lib.markdown(
            escape_comparisons(unescape_markup(body_md)),
            extensions=["extra", "sane_lists", "tables", "fenced_code"],
        )
        body_html = _collapse_repeated_table_spans(body_html)
        body_html = sanitize_rendered_html(wrap_bidi_html(body_html), work_dir=work_dir)
        references_html = ""
        appendix_html = ""
        references_md, appendix_md = split_references_and_appendix(references_md)
        if references_md:
            formatted_refs = _format_references_markdown(unescape_markup(references_md))
            references_html = markdown_lib.markdown(
                formatted_refs,
                extensions=["extra", "sane_lists", "tables", "fenced_code"],
            )
            references_html = sanitize_rendered_html(
                f'<section class="references" dir="ltr" lang="en">{references_html}</section>',
                work_dir=work_dir,
            )
        if appendix_md:
            appendix_html = markdown_lib.markdown(
                escape_comparisons(unescape_markup(appendix_md)),
                extensions=["extra", "sane_lists", "tables", "fenced_code"],
            )
            appendix_html = _collapse_repeated_table_spans(appendix_html)
            appendix_html = sanitize_rendered_html(wrap_bidi_html(appendix_html), work_dir=work_dir)

        katex_css = (self.katex_dir / "katex.min.css").resolve().as_uri()
        katex_js = (self.katex_dir / "katex.min.js").resolve().as_uri()
        auto_render_path = self.katex_dir / "auto-render.min.js"
        auto_render_tag = (
            f'\n  <script src="{auto_render_path.resolve().as_uri()}"></script>'
            if auto_render_path.is_file()
            else ""
        )
        naskh = (self.fonts_dir / "NotoNaskhArabic-Regular.ttf").resolve().as_uri()
        naskh_bold = (self.fonts_dir / "NotoNaskhArabic-Bold.ttf").resolve().as_uri()
        sans = (self.fonts_dir / "NotoSans-Regular.ttf").resolve().as_uri()
        sans_bold = (self.fonts_dir / "NotoSans-Bold.ttf").resolve().as_uri()
        lang = html.escape(self.settings.target_language or "ar")
        return f"""<!DOCTYPE html>
<html lang="{lang}" dir="rtl">
<head>
  <meta charset="utf-8" />
  <link rel="stylesheet" href="{katex_css}" />
  <script src="{katex_js}"></script>{auto_render_tag}
  <style>
    @font-face {{
      font-family: "Noto Naskh Arabic";
      src: url("{naskh}");
      font-weight: 400;
    }}
    @font-face {{
      font-family: "Noto Naskh Arabic";
      src: url("{naskh_bold}");
      font-weight: 700;
    }}
    @font-face {{
      font-family: "Noto Sans";
      src: url("{sans}");
      font-weight: 400;
    }}
    @font-face {{
      font-family: "Noto Sans";
      src: url("{sans_bold}");
      font-weight: 700;
    }}
    html, body {{
      direction: rtl;
      font-family: "Noto Naskh Arabic", "Noto Sans", sans-serif;
      font-size: 12.5pt;
      line-height: 1.9;
      color: #1b1b1b;
    }}
    h1, h2, h3 {{
      font-family: "Noto Naskh Arabic", "Noto Sans", sans-serif;
      line-height: 1.4;
    }}
    img {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 1rem auto;
    }}
    figure.paper-figure {{
      break-inside: avoid;
      margin: 1rem 0;
    }}
    bdi, .ltr, .math-inline, .math-display, code, pre {{
      direction: ltr;
      unicode-bidi: isolate;
      font-family: "Noto Sans", sans-serif;
    }}
    bdi, a {{
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .math-display {{
      display: block;
      margin: 0.8rem 0;
      text-align: center;
    }}
    .prereq-callout {{
      border-right: 4px solid #1f7a4d;
      margin: 1rem 0;
      padding: 0.6rem 0.9rem;
      background: #f3faf6;
      break-inside: avoid;
    }}
    .prereq-callout strong {{
      display: block;
      margin-bottom: 0.3rem;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      direction: ltr;
      unicode-bidi: isolate;
      font-size: 10.5pt;
      table-layout: auto;
      word-wrap: break-word;
    }}
    th, td {{
      border: 1px solid #ccc;
      padding: 0.35rem 0.5rem;
    }}
    th {{
      background: #f5f7fa;
      font-weight: 700;
    }}
    th[colspan], td[colspan] {{
      text-align: center;
    }}
    section.references {{
      direction: ltr;
      text-align: left;
      font-family: "Noto Sans", sans-serif;
    }}
    section.references p {{
      margin: 0.35rem 0;
    }}
    @page {{
      size: A4;
    }}
  </style>
</head>
<body>
{body_html}
{references_html}
{appendix_html}
<script>
  (function () {{
    if (window.katex) {{
      document.querySelectorAll(".math-inline, .math-display").forEach(function (node) {{
        try {{
          katex.render(node.textContent, node, {{
            throwOnError: false,
            displayMode: node.classList.contains("math-display")
          }});
        }} catch (err) {{}}
      }});
    }}
    if (window.renderMathInElement) {{
      try {{
        window.renderMathInElement(document.body, {{
          delimiters: [
            {{left: "$$", right: "$$", display: true}},
            {{left: "\\\\[", right: "\\\\]", display: true}},
            {{left: "\\\\(", right: "\\\\)", display: false}}
          ],
          throwOnError: false,
          ignoredClasses: ["math-inline", "math-display", "katex"]
        }});
      }} catch (err) {{}}
    }}
    window.__katexRendered = true;
  }})();
</script>
</body>
</html>
"""

    def _render_prereq_blocks(self, markdown_text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            term = html.escape(match.group("term").strip())
            body = html.escape(match.group("body").strip())
            return (
                f'\n<div class="prereq-callout"><strong>{term}</strong>'
                f"<div>{body}</div></div>\n"
            )

        return PREREQ_BLOCK_RE.sub(replace, markdown_text or "")

    def _split_references(self, markdown_text: str) -> tuple[str, str]:
        match = REFERENCES_HEADING_RE.search(markdown_text or "")
        if not match:
            raw = re.search(r"(?im)^(##\s*)?(references|bibliography)\s*$", markdown_text or "")
            if not raw:
                return markdown_text, ""
            return markdown_text[: raw.start()], markdown_text[raw.start() :]
        return markdown_text[: match.start()], markdown_text[match.start() :]

    def _html_to_pdf(self, html_path: Path) -> bytes:
        from playwright.sync_api import sync_playwright

        allowed_roots = (html_path.parent.resolve(), self.assets_dir.resolve())

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            context = None
            try:
                context = browser.new_context(java_script_enabled=True, offline=True)
                page = context.new_page()
                page.on(
                    "console",
                    lambda msg: logger.warning("Chromium console [%s]: %s", msg.type, msg.text)
                    if msg.type in {"error", "warning"}
                    else None,
                )
                page.on(
                    "pageerror",
                    lambda err: logger.warning("Chromium pageerror: %s", err),
                )

                def _guard_route(route) -> None:
                    url = route.request.url
                    if _is_allowed_browser_url(url, allowed_roots):
                        route.continue_()
                    else:
                        logger.warning("Blocked disallowed browser asset request: %s", url)
                        route.abort("blockedbyclient")

                page.route("**/*", _guard_route)
                page.goto(html_path.resolve().as_uri(), wait_until="networkidle", timeout=60_000)
                try:
                    page.wait_for_function("window.__katexRendered === true", timeout=15_000)
                except Exception:
                    logger.warning("Timed out waiting for KaTeX rendering flag")
                try:
                    page.wait_for_timeout(150)
                except Exception:
                    pass
                return page.pdf(
                    format="A4",
                    print_background=True,
                    margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
                )
            finally:
                if context is not None:
                    try:
                        context.close()
                    except Exception:
                        pass
                try:
                    browser.close()
                except Exception:
                    pass


def unescape_markup(text: str) -> str:
    return unescape_html_entities(text or "")


def escape_comparisons(text: str) -> str:
    """Keep k < n from being parsed as HTML while preserving real HTML tags."""
    without_comments = _HTML_COMMENT_RE.sub("", text or "")
    parts = _REAL_HTML_TAG_RE.split(without_comments)
    escaped: list[str] = []
    for part in parts:
        if _REAL_HTML_TAG_RE.fullmatch(part):
            escaped.append(part)
        else:
            escaped.append(part.replace("<", "&lt;").replace(">", "&gt;"))
    return "".join(escaped)


def split_references_and_appendix(references_md: str) -> tuple[str, str]:
    text = references_md or ""
    if not text.strip():
        return "", ""
    heading = re.search(r"(?m)^#{1,3}\s+.+$", text)
    if not heading:
        return text, ""
    rest = text[heading.end() :]
    next_heading = re.search(r"(?m)^#{1,3}\s+.+$", rest)
    if not next_heading:
        return text, ""
    split_at = heading.end() + next_heading.start()
    return text[:split_at].rstrip(), text[split_at:].strip()


_WRAPPED_URL_RE = re.compile(
    r"(https?://[^\s<>()\"'\]]+[/?&=#_\-])\s+"
    r"(?=[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*[/_\-=?&#\d])"
    r"([A-Za-z0-9][A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*(?<![.,;:!?]))"
)
_URL_RE = re.compile(r"https?://[^\s<>()\"'\]]+(?<![.,;:!?])")
_CROSS_REF_RE = re.compile(
    r"(?<![A-Za-z])(?:Figures?|Figs?\.|Tables?|Tabs?\.|Sections?|Secs?\.|Equations?|Eqs?\.|"
    r"Appendices|Appendix|Algorithms?|Alg\.|Theorems?|Lemmas?|Chapters?|Ch\.)\s+"
    r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*",
    re.IGNORECASE,
)


def repair_wrapped_urls(text: str) -> str:
    """Rejoin URLs broken by PDF line-wrap whitespace after a delimiter such as '/'."""
    cleaned = text or ""
    for _ in range(3):
        updated = _WRAPPED_URL_RE.sub(r"\1\2", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


_BIDI_PATTERNS: tuple[re.Pattern[str], ...] = (
    _URL_RE,
    re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    _CROSS_REF_RE,
    re.compile(r"(?<![A-Za-z])[A-Za-z][A-Za-z0-9_]*\([A-Za-z0-9_.,+\-*/^·×\s()=]+\)"),
    re.compile(r"(?<![A-Za-z/])[A-Za-z][A-Za-z0-9_/]*\s*=\s*[0-9][A-Za-z0-9._\-^]*(?<![.])"),
    re.compile(r"\b[A-Z]{2,}[A-Za-z0-9\-]*\s+\d{2,4}\b"),
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9._\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9._\-]*)+(?<![.,;:!?])"),
    re.compile(r"[A-Za-z][A-Za-z0-9._\-]*\d+[A-Za-z0-9._\-]*"),
    re.compile(r"\b(?:[A-Z]+[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}s?)\b"),
    re.compile(r"\d+[A-Za-z]+"),
    re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"),
    re.compile(r"\d+(?:\.\d+)+"),
    re.compile(r"[A-Za-z*][A-Za-z0-9._\-/]*(?:\s+[A-Za-z0-9][A-Za-z0-9._\-/]*)*"),
)


def wrap_bidi_html(html_text: str) -> str:
    """Isolate whole Latin/numeric runs without mangling HTML tags, entities, or math."""

    def wrap_text(segment: str) -> str:
        placeholders: dict[str, str] = {}

        def stash(match: re.Match[str]) -> str:
            key = f"\u0001{len(placeholders)}\u0002"
            placeholders[key] = f'<bdi dir="ltr">{match.group(0)}</bdi>'
            return key

        wrapped = repair_wrapped_urls(segment)
        for pattern in _BIDI_PATTERNS:
            wrapped = pattern.sub(stash, wrapped)
        for key, value in placeholders.items():
            wrapped = wrapped.replace(key, value)
        return wrapped

    parts = _HTML_TOKEN_OR_ENTITY_RE.split(html_text or "")
    wrapped: list[str] = []
    skip_stack: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            lowered = part.lower()
            is_self_closing = lowered.endswith("/>")
            tag_match = re.match(r"<\s*(/?)\s*([a-z0-9]+)", lowered)
            if tag_match and not is_self_closing:
                is_close, tag_name = bool(tag_match.group(1)), tag_match.group(2)
                if not is_close:
                    if tag_name in {"span", "bdi", "code", "pre", "script", "style"} or (
                        tag_name == "div" and "math-display" in lowered
                    ):
                        skip_stack.append(tag_name)
                    elif skip_stack and tag_name == skip_stack[-1]:
                        skip_stack.append(tag_name)
                elif skip_stack and tag_name == skip_stack[-1]:
                    skip_stack.pop()
            wrapped.append(part)
            continue
        if part.startswith("&") and part.endswith(";"):
            # Preserve HTML entities (&lt;, &gt;, &amp;, etc.) untouched.
            wrapped.append(part)
            continue
        wrapped.append(part if skip_stack else wrap_text(part))
    return "".join(wrapped)
