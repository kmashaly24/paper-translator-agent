from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
from uuid import uuid4

import markdown as markdown_lib
import nh3

from helpers.async_utils import run_async
from helpers.config import Settings
from stores.storage.providers.S3StorageProvider import StorageClient
from utils.domain_overrides import PAPER_SPECIFIC_BIDI_PATTERNS
from utils.enrichment import PREREQ_BLOCK_RE
from utils.placeholders import (
    PLACEHOLDER_RE,
    repair_inline_placeholders,
    unescape_html_entities,
)
from utils.temp_cleanup import cleanup_temp_dir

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
    "img": {"src", "alt"},
    "a": {"href", "title"},
    "td": {"colspan", "rowspan"},
    "th": {"colspan", "rowspan"},
}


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
    return any(path.is_relative_to(root) for root in allowed_roots)


def sanitize_rendered_html(html_text: str, *, work_dir: Path | None = None) -> str:
    """Strip unsafe tags, attributes, and external image sources before Chromium renders."""
    resolved_work = work_dir.resolve() if work_dir is not None else None

    def attr_filter(element: str, attribute: str, value: str) -> str | None:
        if element == "img" and attribute == "src":
            path = _file_uri_to_path(value)
            if path is None:
                return None
            if resolved_work is not None and not path.is_relative_to(resolved_work):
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
    def __init__(self, settings: Settings, storage: StorageClient) -> None:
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
        figures = {item.get("placeholder"): item for item in figure_manifest}
        tables = {item.get("placeholder"): item for item in table_manifest}
        maths = {item.get("placeholder"): item for item in math_manifest}
        media_by_placeholder = {item.get("placeholder"): item for item in media}

        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            kind = match.group(1)
            if kind == "FIG":
                item = figures.get(token) or media_by_placeholder.get(token) or {}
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
                item = tables.get(token) or media_by_placeholder.get(token) or {}
                caption = html.escape(item.get("caption_ar") or item.get("caption") or "")
                key = item.get("key")
                caption_html = f"<figcaption>{caption}</figcaption>" if caption else ""
                table_html = item.get("html") or ""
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
            latex = html.unescape(item.get("latex") or token).replace("\\$", "$")
            css = "math-display" if item.get("display", True) else "math-inline"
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
        with_callouts = self._render_prereq_blocks(markdown_text)
        body_md, references_md = self._split_references(with_callouts)
        body_html = markdown_lib.markdown(
            escape_comparisons(unescape_markup(body_md)),
            extensions=["extra", "sane_lists", "tables", "fenced_code"],
        )
        body_html = sanitize_rendered_html(wrap_bidi_html(body_html), work_dir=work_dir)
        references_html = ""
        appendix_html = ""
        references_md, appendix_md = split_references_and_appendix(references_md)
        if references_md:
            references_html = markdown_lib.markdown(
                unescape_markup(references_md),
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
            appendix_html = sanitize_rendered_html(wrap_bidi_html(appendix_html), work_dir=work_dir)

        katex_css = (self.katex_dir / "katex.min.css").resolve().as_uri()
        katex_js = (self.katex_dir / "katex.min.js").resolve().as_uri()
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
  <script src="{katex_js}"></script>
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
    }}
    th, td {{
      border: 1px solid #ccc;
      padding: 0.35rem 0.5rem;
    }}
    section.references {{
      direction: ltr;
      text-align: left;
      font-family: "Noto Sans", sans-serif;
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
  document.querySelectorAll(".math-inline, .math-display").forEach(function (node) {{
    if (!window.katex) return;
    try {{
      katex.render(node.textContent.replace(/&lt;/g, "<").replace(/&gt;/g, ">"), node, {{
        throwOnError: false,
        displayMode: node.classList.contains("math-display")
      }});
    }} catch (err) {{}}
  }});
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

                def _guard_route(route) -> None:
                    if _is_allowed_browser_url(route.request.url, allowed_roots):
                        route.continue_()
                    else:
                        route.abort("blockedbyclient")

                page.route("**/*", _guard_route)
                page.goto(html_path.resolve().as_uri(), wait_until="networkidle", timeout=60_000)
                try:
                    page.wait_for_timeout(300)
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
    """Keep k < n from being parsed as HTML after entity cleanup."""
    parts = re.split(r"(<[^>]+>)", text or "")
    escaped: list[str] = []
    for part in parts:
        if part.startswith("<") and part.endswith(">"):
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


_BIDI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://[^\s<]+"),
    re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    *PAPER_SPECIFIC_BIDI_PATTERNS,
    re.compile(r"[A-Za-z][A-Za-z0-9._\-]*\d+[A-Za-z0-9._\-]*"),
    re.compile(r"\d+[A-Za-z]+"),
    re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"),
    re.compile(r"\d+(?:\.\d+)+"),
    re.compile(r"[A-Za-z*][A-Za-z0-9._\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9._\-]*)*"),
)


def wrap_bidi_html(html_text: str) -> str:
    """Isolate whole Latin/numeric runs. Never reverse strings manually."""

    def wrap_text(segment: str) -> str:
        placeholders: dict[str, str] = {}

        def stash(match: re.Match[str]) -> str:
            key = f"\u0001{len(placeholders)}\u0002"
            placeholders[key] = f'<bdi dir="ltr">{match.group(0)}</bdi>'
            return key

        wrapped = segment
        for pattern in _BIDI_PATTERNS:
            wrapped = pattern.sub(stash, wrapped)
        for key, value in placeholders.items():
            wrapped = wrapped.replace(key, value)
        return wrapped

    parts = re.split(r"(<[^>]+>)", html_text or "")
    wrapped: list[str] = []
    skip_depth = 0
    for part in parts:
        if part.startswith("<"):
            lowered = part.lower()
            if (
                lowered.startswith("<span")
                or lowered.startswith("<bdi")
                or lowered.startswith("<code")
                or lowered.startswith("<pre")
            ):
                skip_depth += 1
            elif (
                lowered.startswith("</span")
                or lowered.startswith("</bdi")
                or lowered.startswith("</code")
                or lowered.startswith("</pre")
            ):
                skip_depth = max(0, skip_depth - 1)
            wrapped.append(part)
            continue
        wrapped.append(part if skip_depth else wrap_text(part))
    return "".join(wrapped)
