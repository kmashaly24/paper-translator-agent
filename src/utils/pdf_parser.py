from __future__ import annotations

import base64
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from helpers.async_utils import run_async
from helpers.config import Settings
from models.enums import StorageEnum
from stores.storage.providers.S3StorageProvider import OBJECT_PART_RE
from stores.storage.StorageInterface import StorageProtocol
from utils.markdown_sections import HEADING_RE, REF_HEADING_RE
from utils.placeholders import fig_token, math_token, table_token
from utils.temp_cleanup import cleanup_temp_dir

SAFE_KIND_RE = re.compile(r"^[A-Za-z0-9_-]+$")
PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*/\s*\d+)?$|^--\s*\d+\s+of\s+\d+\s*--$", re.I)
logger = logging.getLogger(__name__)


@dataclass
class MediaItem:
    image_id: str
    key: str
    placeholder: str
    content_type: str = "image/png"
    original_ref: str = ""
    page: int = 0
    caption: str = ""
    kind: str = "figure"
    bbox: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "key": self.key,
            "placeholder": self.placeholder,
            "content_type": self.content_type,
            "original_ref": self.original_ref,
            "page": self.page,
            "caption": self.caption,
            "kind": self.kind,
            "bbox": self.bbox,
            "token": self.placeholder,
        }


@dataclass
class ParseResult:
    markdown: str
    media: list[MediaItem] = field(default_factory=list)
    source_md_key: str = ""
    figure_manifest: list[dict[str, Any]] = field(default_factory=list)
    table_manifest: list[dict[str, Any]] = field(default_factory=list)
    math_manifest: list[dict[str, Any]] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)


def is_page_number(text: str) -> bool:
    return bool(PAGE_NUMBER_RE.match((text or "").strip()))


def is_arxiv_watermark(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 80:
        return False
    if cleaned.lower().startswith("arxiv preprint"):
        return False
    return bool(re.match(r"(?i)^arxiv:\s*\d{4}\.\d{4,5}", cleaned))


def should_drop_structured_item(item_type: str, text: str = "") -> bool:
    kind = (item_type or "").strip().lower()
    if kind in {"page_header", "page_footer", "header", "footer"}:
        return True
    if is_page_number(text) or is_arxiv_watermark(text):
        return True
    return False


def _media_entry(
    *,
    path: Any,
    kind: str,
    page: int,
    caption: str,
    bbox: list[Any],
    placeholder: str,
    image_id: str,
    image_name: str,
) -> dict[str, Any]:
    return {
        "path": path,
        "kind": kind,
        "page": page,
        "caption": caption,
        "bbox": bbox,
        "placeholder": placeholder,
        "image_id": image_id,
        "image_name": image_name,
    }


def _figure_manifest_entry(
    *,
    index: int,
    token: str,
    caption: str,
    page: int,
    bbox: list[Any],
) -> dict[str, Any]:
    return {
        "image_id": f"fig_{index:03d}",
        "placeholder": token,
        "caption": caption,
        "page": page,
        "kind": StorageEnum.FIGURE.value,
        "bbox": bbox,
        "token": token,
    }


def _table_manifest_entry(
    *,
    index: int,
    token: str,
    page: int,
    caption: str,
    html: str,
    image_name: str,
    bbox: list[Any],
) -> dict[str, Any]:
    return {
        "table_id": f"table_{index:03d}",
        "placeholder": token,
        "page": page,
        "caption": caption,
        "html": html,
        "image_name": image_name,
        "bbox": bbox,
    }


def _math_manifest_entry(
    *,
    index: int,
    token: str,
    latex: str,
    display: bool,
    page: int,
    image_name: str = "",
) -> dict[str, Any]:
    return {
        "math_id": f"math_{index:03d}",
        "placeholder": token,
        "latex": latex,
        "display": display,
        "page": page,
        "image_name": image_name,
    }


def _normalize_bbox(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            x0, y0, x1, y1 = (float(v) for v in raw)
        except (TypeError, ValueError):
            return None
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if isinstance(raw, dict):
        keys = ("l", "t", "r", "b")
        if all(k in raw for k in keys):
            try:
                x0, y0, x1, y1 = (float(raw[k]) for k in keys)
            except (TypeError, ValueError):
                return None
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return None


def _bbox_inside_ratio(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if area <= 0.0:
        return 0.0
    inter_w = max(0.0, min(ix1, ox1) - max(ix0, ox0))
    inter_h = max(0.0, min(iy1, oy1) - max(iy0, oy0))
    return (inter_w * inter_h) / area


def _item_belongs_to_figure(
    item: dict[str, Any],
    figure_refs: set[str],
    figure_boxes_by_page: dict[int, list[tuple[float, float, float, float]]],
) -> bool:
    parent = item.get("parent") or item.get("parent_ref")
    if isinstance(parent, dict):
        parent = parent.get("$ref") or parent.get("self_ref")
    if isinstance(parent, str) and parent.strip() and parent.strip() in figure_refs:
        return True
    page = int(item.get("page") or 0)
    bbox = _normalize_bbox(item.get("bbox"))
    if page and bbox:
        for fig_box in figure_boxes_by_page.get(page, ()):
            if _bbox_inside_ratio(bbox, fig_box) >= 0.5:
                return True
    return False


def map_structured_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Turn ordered Docling-like items into Markdown, placeholders, and manifests."""
    markdown_parts: list[str] = []
    media_files: list[dict[str, Any]] = []
    figure_manifest: list[dict[str, Any]] = []
    table_manifest: list[dict[str, Any]] = []
    math_manifest: list[dict[str, Any]] = []
    fig_index = 0
    table_index = 0
    math_index = 0
    skip_caption_texts: set[str] = set()

    figure_refs: set[str] = set()
    figure_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for item in items:
        if str(item.get("type") or "").strip().lower() != "figure":
            continue
        self_ref = str(item.get("self_ref") or item.get("id") or "").strip()
        if self_ref:
            figure_refs.add(self_ref)
        page = int(item.get("page") or 0)
        norm_bbox = _normalize_bbox(item.get("bbox"))
        if page and norm_bbox:
            figure_boxes_by_page.setdefault(page, []).append(norm_bbox)

    for item in items:
        item_type = str(item.get("type") or "text")
        text = str(item.get("text") or "").strip()
        if should_drop_structured_item(item_type, text):
            continue
        if item_type == "caption" and _caption_already_attached(text, skip_caption_texts):
            continue
        if item_type not in {"figure", "table", "caption", "formula"} and _item_belongs_to_figure(
            item, figure_refs, figure_boxes_by_page
        ):
            continue

        page = int(item.get("page") or 0)
        bbox = item.get("bbox") or []

        if item_type == "figure":
            fig_index += 1
            token = fig_token(fig_index)
            caption = str(item.get("caption") or "").strip()
            image_name = item.get("image_name") or f"fig_{fig_index:03d}.png"
            media_files.append(
                _media_entry(
                    path=item.get("path"),
                    kind=StorageEnum.FIGURE.value,
                    page=page,
                    caption=caption,
                    bbox=bbox,
                    placeholder=token,
                    image_id=f"fig_{fig_index:03d}",
                    image_name=image_name,
                )
            )
            figure_manifest.append(
                _figure_manifest_entry(
                    index=fig_index, token=token, caption=caption, page=page, bbox=bbox
                )
            )
            markdown_parts.append(token)
            if caption:
                skip_caption_texts.add(_normalize_caption(caption))
            continue

        if item_type == "table":
            table_index += 1
            token = table_token(table_index)
            caption = str(item.get("caption") or "").strip()
            html = str(item.get("html") or "").strip()
            image_name = item.get("image_name") or f"table_{table_index:03d}.png"
            media_files.append(
                _media_entry(
                    path=item.get("path"),
                    kind=StorageEnum.TABLE.value,
                    page=page,
                    caption=caption,
                    bbox=bbox,
                    placeholder=token,
                    image_id=f"table_{table_index:03d}",
                    image_name=image_name,
                )
            )
            table_manifest.append(
                _table_manifest_entry(
                    index=table_index,
                    token=token,
                    page=page,
                    caption=caption,
                    html=html,
                    image_name=image_name,
                    bbox=bbox,
                )
            )
            markdown_parts.append(token)
            if caption:
                skip_caption_texts.add(_normalize_caption(caption))
            continue

        if item_type == "formula":
            math_index += 1
            token = math_token(math_index)
            latex = str(item.get("latex") or text).strip()
            math_manifest.append(
                _math_manifest_entry(
                    index=math_index,
                    token=token,
                    latex=latex,
                    display=bool(item.get("display", True)),
                    page=page,
                    image_name=item.get("image_name") or "",
                )
            )
            if item.get("path"):
                media_files.append(
                    _media_entry(
                        path=item.get("path"),
                        kind=StorageEnum.MATH.value,
                        page=page,
                        caption="",
                        bbox=bbox,
                        placeholder=token,
                        image_id=f"math_{math_index:03d}",
                        image_name=item.get("image_name") or f"math_{math_index:03d}.png",
                    )
                )
            markdown_parts.append(token)
            continue

        if item_type == "heading":
            level = min(max(int(item.get("level") or 2), 1), 3)
            if text:
                markdown_parts.append(f"{'#' * level} {text}")
            continue

        if item_type == "caption":
            if _caption_already_attached(text, skip_caption_texts):
                continue
            markdown_parts.append(text)
            continue

        if text:
            protected, math_index = protect_inline_math(text, math_manifest, math_index, page)
            markdown_parts.append(protected)

    markdown = "\n\n".join(part for part in markdown_parts if str(part).strip()).strip() + "\n"
    markdown = share_figure_captions(markdown, figure_manifest)
    markdown = number_reference_entries(markdown)
    return {
        "markdown": markdown,
        "media_files": media_files,
        "figure_manifest": figure_manifest,
        "table_manifest": table_manifest,
        "math_manifest": math_manifest,
        "sections": split_parsed_sections(markdown),
    }


INLINE_MATH_RE = re.compile(
    r"(√\s*[A-Za-z0-9_]+|−?∞|\b\d+(?:\.\d+)?\s*[·x]\s*10\^?-?\d+)"
)


def protect_inline_math(
    text: str,
    math_manifest: list[dict[str, Any]],
    math_index: int,
    page: int,
) -> tuple[str, int]:
    def replace(match: re.Match[str]) -> str:
        nonlocal math_index
        math_index += 1
        token = math_token(math_index)
        math_manifest.append(
            {
                "math_id": f"math_{math_index:03d}",
                "placeholder": token,
                "latex": match.group(0),
                "display": False,
                "page": page,
            }
        )
        return token

    return INLINE_MATH_RE.sub(replace, text), math_index


def _normalize_caption(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _caption_already_attached(text: str, skip_caption_texts: set[str]) -> bool:
    normalized = _normalize_caption(text)
    if not normalized:
        return False
    if normalized in skip_caption_texts:
        return True
    return any(normalized in attached or attached in normalized for attached in skip_caption_texts)


def share_figure_captions(markdown: str, figure_manifest: list[dict[str, Any]]) -> str:
    for index, figure in enumerate(figure_manifest):
        if figure.get("caption"):
            continue
        if index + 1 >= len(figure_manifest):
            continue
        next_caption = figure_manifest[index + 1].get("caption") or ""
        if next_caption:
            figure["caption"] = next_caption
    return markdown


_REF_ALREADY_NUMBERED_RE = re.compile(r"^\[\d+\]\s+")
_REF_DUP_PREFIX_RE = re.compile(r"^(\[\d+\])\s+\1(?=\s|$)")


def number_reference_entries(markdown: str) -> str:
    match = re.search(r"(?im)^##\s+references\s*$", markdown)
    if not match:
        return markdown
    head = markdown[: match.end()]
    tail = markdown[match.end() :]
    next_heading = re.search(r"(?m)^##\s+", tail)
    refs = tail[: next_heading.start()] if next_heading else tail
    appendix = tail[next_heading.start() :] if next_heading else ""
    blocks: list[str] = []
    index = 0
    for line in refs.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- "):
            content = _REF_DUP_PREFIX_RE.sub(r"\1", stripped[2:].strip())
            if _REF_ALREADY_NUMBERED_RE.match(content):
                blocks.append(content)
            else:
                index += 1
                blocks.append(f"[{index}] {content}")
        else:
            blocks.append(_REF_DUP_PREFIX_RE.sub(r"\1", stripped))
    refs_body = "\n\n".join(blocks).rstrip()
    return head + "\n\n" + refs_body + ("\n\n" + appendix.strip() + "\n" if appendix.strip() else "\n")


class RemoteDoclingClient:
    """Send a PDF to the Colab Docling FastAPI tunnel and normalize the JSON."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
        url = (self.settings.docling_parse_url or "").strip()
        if not url:
            raise RuntimeError("DOCLING_PARSE_URL is required")
        started = time.perf_counter()
        pdf_bytes = pdf_path.read_bytes()
        form = {
            "do_ocr": _form_bool(self.settings.docling_do_ocr),
            "do_formula_enrichment": _form_bool(self.settings.docling_do_formula_enrichment),
            "do_table_structure": _form_bool(self.settings.docling_do_table_structure),
        }
        timeout = float(self.settings.docling_parse_timeout_seconds or 300)
        logger.info("Posting PDF to remote Docling parser %s", url)
        response = self._post(url, pdf_path.name, pdf_bytes, form, timeout)
        if response.status_code >= 400:
            raise RuntimeError(f"Docling parse failed ({response.status_code}): {response.text[:500]}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Docling parse response was not a JSON object")
        mapped = normalize_remote_parse(payload, image_dir)
        mapped["parse_seconds"] = time.perf_counter() - started
        mapped["options_used"] = payload.get("options_used") or form
        logger.info("Remote Docling parse finished in %.2fs", mapped["parse_seconds"])
        return mapped

    def _post(self, url: str, filename: str, pdf_bytes: bytes, form: dict[str, str], timeout: float):
        files = {"file": (filename, pdf_bytes, "application/pdf")}
        if self._client is not None:
            return self._client.post(url, files=files, data=form, timeout=timeout)
        import httpx

        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            return client.post(url, files=files, data=form)


def _form_bool(value: bool) -> str:
    return "true" if value else "false"


def normalize_remote_parse(payload: dict[str, Any], image_dir: Path) -> dict[str, Any]:
    items = payload.get("items")
    if isinstance(items, list) and items and all(isinstance(item, dict) for item in items):
        sanitized_items = [{k: v for k, v in item.items() if k != "path"} for item in items]
        _save_item_images(sanitized_items, image_dir)
        mapped = map_structured_items(sanitized_items)
        resolved_dir = image_dir.resolve()
        mapped["media_files"] = [
            item
            for item in mapped["media_files"]
            if item.get("path")
            and Path(item["path"]).exists()
            and Path(item["path"]).resolve().is_relative_to(resolved_dir)
        ]
        return mapped

    markdown = _markdown_from_payload(payload)
    if not markdown.strip():
        raise RuntimeError("Docling parse response did not include markdown")
    image_dir.mkdir(parents=True, exist_ok=True)
    markdown, media, figures, tables, maths = _materialize_remote_assets(markdown, payload, image_dir)
    markdown = number_reference_entries(markdown).strip() + "\n"
    return {
        "markdown": markdown,
        "media_files": media,
        "figure_manifest": figures,
        "table_manifest": tables,
        "math_manifest": maths,
        "sections": split_parsed_sections(markdown),
    }


def _markdown_from_payload(payload: dict[str, Any]) -> str:
    raw_doc = payload.get("document")
    document: dict[str, Any] = raw_doc if isinstance(raw_doc, dict) else {}
    for value in (
        payload.get("markdown"),
        payload.get("md_content"),
        document.get("markdown"),
        document.get("md_content"),
    ):
        if isinstance(value, str) and value.strip():
            return value
    return ""


DATA_IMAGE_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\(data:image/(?:png|jpeg|jpg);base64,(?P<data>[A-Za-z0-9+/=\s]+)\)",
    re.IGNORECASE,
)
IMAGE_COMMENT_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)
HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
MD_TABLE_BLOCK_RE = re.compile(
    r"(?m)(?:^\|[^\n]+\|\s*\n)(?:^\|[\s:|-]+\|\s*\n)(?:^\|[^\n]+\|\s*(?:\n|$))+"
)
DISPLAY_MATH_RE = re.compile(r"\$\$(?P<latex>.+?)\$\$|\\\[(?P<bracket>.+?)\\\]", re.DOTALL)
_CAPTION_BLOCK_RE = re.compile(r"^\s*(?:Figures?|Figs?\.|Tables?|Tabs?\.)\s*\d+", re.IGNORECASE)
_WRAPPED_URL_RE = re.compile(
    r"(https?://[^\s<>()\"'\]]+[/?&=#_\-])\s+"
    r"(?=[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*[/_\-=?&#\d])"
    r"([A-Za-z0-9][A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*(?<![.,;:!?]))"
)
_TABLE_COMPLEX_HTML_RE = re.compile(r"\b(?:colspan|rowspan)\s*=\s*[\"']?(?:[2-9]|\d{2,})", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")


def _repair_wrapped_urls(text: str) -> str:
    """Rejoin URLs split by PDF line-wrap whitespace after a delimiter like '/'."""
    cleaned = text or ""
    for _ in range(3):
        updated = _WRAPPED_URL_RE.sub(r"\1\2", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def is_complex_table_html(table_html: str) -> bool:
    """Return True when an HTML table has spans, stacked multi-line cells, or many columns."""
    raw = table_html or ""
    if not raw.strip():
        return False
    if _TABLE_COMPLEX_HTML_RE.search(raw):
        return True
    if re.search(r"<br\s*/?>", raw, re.IGNORECASE):
        return True
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", raw, re.IGNORECASE | re.DOTALL)
    if not rows:
        return False
    max_cols = 0
    sparse_leading_rows = 0
    for row in rows:
        cells = re.findall(r"<(?:th|td)\b[^>]*>(.*?)</(?:th|td)>", row, re.IGNORECASE | re.DOTALL)
        max_cols = max(max_cols, len(cells))
        if len(cells) >= 3:
            first_text = re.sub(r"<[^>]+>", "", cells[0]).strip()
            other_text = any(re.sub(r"<[^>]+>", "", c).strip() for c in cells[1:])
            if not first_text and other_text:
                sparse_leading_rows += 1
    return max_cols >= 5 or sparse_leading_rows >= 2


def _materialize_remote_assets(
    markdown: str,
    payload: dict[str, Any],
    image_dir: Path,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    media: list[dict[str, Any]] = []
    figures: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    maths: list[dict[str, Any]] = []

    def add_figure(data: bytes, caption: str = "", page: int = 0) -> str:
        index = len(figures) + 1
        token = fig_token(index)
        name = f"fig_{index:03d}.png"
        path = image_dir / name
        path.write_bytes(data)
        figures.append(
            _figure_manifest_entry(index=index, token=token, caption=caption, page=page, bbox=[])
        )
        media.append(
            _media_entry(
                path=path,
                kind=StorageEnum.FIGURE.value,
                page=page,
                caption=caption,
                bbox=[],
                placeholder=token,
                image_id=f"fig_{index:03d}",
                image_name=name,
            )
        )
        return token

    def replace_data_image(match: re.Match[str]) -> str:
        data = _decode_image(match.group("data"))
        if not data:
            return ""
        return add_figure(data, match.group("alt").strip())

    markdown = _repair_wrapped_urls(markdown)
    markdown = DATA_IMAGE_RE.sub(replace_data_image, markdown)

    def replace_table(match: re.Match[str]) -> str:
        index = len(tables) + 1
        token = table_token(index)
        tables.append(
            _table_manifest_entry(
                index=index,
                token=token,
                page=0,
                caption="",
                html=match.group(0),
                image_name="",
                bbox=[],
            )
        )
        return token

    markdown = HTML_TABLE_RE.sub(replace_table, markdown)

    def replace_math(match: re.Match[str]) -> str:
        latex = (match.group("latex") or match.group("bracket") or "").strip()
        index = len(maths) + 1
        token = math_token(index)
        maths.append(
            _math_manifest_entry(index=index, token=token, latex=latex, display=True, page=0)
        )
        return token

    markdown = DISPLAY_MATH_RE.sub(replace_math, markdown)

    raw_doc = payload.get("document")
    document: dict[str, Any] = raw_doc if isinstance(raw_doc, dict) else {}

    # 1. Process figures/pictures in 1-to-1 lockstep with <!-- image --> slots (no alias double-iteration).
    raw_pictures = (
        payload.get("pictures")
        or payload.get("figures")
        or document.get("pictures")
        or document.get("figures")
        or []
    )
    for item in raw_pictures:
        if not isinstance(item, dict):
            continue
        data = _image_bytes_from_item(item)
        caption = str(item.get("caption") or "").strip()
        page = int(item.get("page") or 0)
        if data:
            token = add_figure(data, caption, page)
            if IMAGE_COMMENT_RE.search(markdown):
                markdown = IMAGE_COMMENT_RE.sub(token, markdown, count=1)
            elif token not in markdown:
                markdown += f"\n\n{token}\n"
        elif IMAGE_COMMENT_RE.search(markdown):
            # Consume the corresponding comment slot so subsequent pictures never shift into it.
            markdown = IMAGE_COMMENT_RE.sub("", markdown, count=1)

    # 2. Process tables in 1-to-1 lockstep with Markdown pipe table slots (content-aware, zero index drift).
    raw_tables = [
        item for item in (payload.get("tables") or document.get("tables") or []) if isinstance(item, dict)
    ]
    if raw_tables:
        md_matches = list(MD_TABLE_BLOCK_RE.finditer(markdown))
        slot_replacements: dict[int, str] = {}
        appended_tokens: list[str] = []
        used_slots: set[int] = set()

        for slot_idx, item in enumerate(raw_tables):
            data = _image_bytes_from_item(item)
            caption = str(item.get("caption") or "").strip()
            page = int(item.get("page") or 0)
            html_str = str(item.get("html") or "").strip()
            if not data and not html_str:
                # Empty/skipped table item: reserve its slot so later tables never shift backward.
                if slot_idx < len(md_matches):
                    used_slots.add(slot_idx)
                continue

            index = len(tables) + 1
            token = table_token(index)
            image_name = ""
            if data:
                image_name = _safe_image_filename(item.get("image_name"), "table", index)
                path = image_dir / image_name
                path.write_bytes(data)
                media.append(
                    _media_entry(
                        path=path,
                        kind=StorageEnum.TABLE.value,
                        page=page,
                        caption=caption,
                        bbox=[],
                        placeholder=token,
                        image_id=f"table_{index:03d}",
                        image_name=image_name,
                    )
                )
            tables.append(
                _table_manifest_entry(
                    index=index,
                    token=token,
                    page=page,
                    caption=caption,
                    html=html_str,
                    image_name=image_name,
                    bbox=[],
                )
            )

            target_slot: int | None = None
            if html_str and md_matches:
                plain_html = re.sub(r"<[^>]+>", " ", html_str)
                html_tokens = {tok.lower() for tok in _TOKEN_RE.findall(plain_html)}
                best_score = 0.0
                for idx, m in enumerate(md_matches):
                    if idx in used_slots:
                        continue
                    md_tokens = {tok.lower() for tok in _TOKEN_RE.findall(m.group(0))}
                    if html_tokens and md_tokens:
                        denom = min(len(html_tokens), len(md_tokens))
                        score = len(html_tokens & md_tokens) / denom if denom else 0.0
                        if score > best_score:
                            best_score = score
                            target_slot = idx
                if best_score < 0.35:
                    target_slot = None
            if target_slot is None and slot_idx < len(md_matches) and slot_idx not in used_slots:
                target_slot = slot_idx

            if target_slot is not None:
                used_slots.add(target_slot)
                slot_replacements[target_slot] = f"{token}\n\n"
            elif token not in markdown:
                appended_tokens.append(token)

        for slot_idx in sorted(slot_replacements, reverse=True):
            m = md_matches[slot_idx]
            markdown = markdown[: m.start()] + slot_replacements[slot_idx] + markdown[m.end() :]
        for token in appended_tokens:
            markdown += f"\n\n{token}\n"
    return markdown, media, figures, tables, maths


def _safe_image_filename(raw_name: Any, kind: str, index: int) -> str:
    safe_kind = kind if SAFE_KIND_RE.match(kind or "") else "figure"
    fallback = f"{safe_kind}_{index:03d}.png"
    if not raw_name or not isinstance(raw_name, str):
        return fallback
    raw = raw_name.strip()
    if "/" in raw or "\\" in raw or raw in {".", ".."} or not OBJECT_PART_RE.match(raw):
        return fallback
    return raw


def _save_item_images(items: list[dict[str, Any]], image_dir: Path) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = image_dir.resolve()
    for index, item in enumerate(items, start=1):
        data = _image_bytes_from_item(item)
        if not data:
            continue
        kind = str(item.get("type") or "figure")
        safe_name = _safe_image_filename(item.get("image_name"), kind, index)
        path = (resolved_dir / safe_name).resolve()
        if not path.is_relative_to(resolved_dir):
            raise ValueError(f"Unsafe image path: {safe_name}")
        path.write_bytes(data)
        item["path"] = path
        item["image_name"] = path.name


def _image_bytes_from_item(item: dict[str, Any]) -> bytes | None:
    for key in ("image_base64", "content_base64", "base64", "data", "image", "png"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            decoded = _decode_image(value)
            if decoded:
                return decoded
    return None


def _decode_image(value: str) -> bytes | None:
    cleaned = (value or "").strip()
    if cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[-1]
    cleaned = re.sub(r"\s+", "", cleaned)
    if not cleaned:
        return None
    try:
        return base64.b64decode(cleaned, validate=False)
    except Exception:
        return None


def _import_pymupdf() -> Any | None:
    try:
        import pymupdf

        return pymupdf
    except ImportError:
        try:
            import fitz

            return fitz
        except ImportError:
            return None


def _rect_overlap_ratio(inner: Any, other: Any) -> float:
    inter = inner & other
    if inter.is_empty:
        return 0.0
    area = float(inner.get_area() or 0.0)
    if area <= 0.0:
        return 0.0
    return float(inter.get_area()) / area


def _smart_clip_rect(
    pymupdf: Any,
    page: Any,
    rect: Any,
    *,
    pad_x: float = 4.0,
    pad_top: float = 3.0,
    pad_bottom: float = 3.0,
) -> Any:
    """Expand a detected visual bbox slightly while clamping away headings and captions."""
    pr = page.rect
    clip = pymupdf.Rect(
        max(pr.x0, rect.x0 - pad_x),
        max(pr.y0, rect.y0 - pad_top),
        min(pr.x1, rect.x1 + pad_x),
        min(pr.y1, rect.y1 + pad_bottom),
    )
    height = max(float(rect.height), 1.0)
    for block in page.get_text("blocks"):
        if len(block) < 5:
            continue
        bx0, by0, bx1, by1, text = float(block[0]), float(block[1]), float(block[2]), float(block[3]), str(block[4] or "").strip()
        if not text:
            continue
        # Only consider text blocks horizontally overlapping this visual region.
        if bx1 < clip.x0 - 20 or bx0 > clip.x1 + 20:
            continue
        is_caption = bool(_CAPTION_BLOCK_RE.match(text))
        # Clamp top edge below any heading/caption/paragraph block ending at or above the top border.
        if by0 < rect.y0 and by1 <= rect.y0 + 4.0 and by1 > clip.y0:
            clip.y0 = min(clip.y1 - 10, by1 + 2.0)
        # Clamp bottom edge above any caption block starting in the lower half or right below the figure/table.
        if is_caption and by0 >= rect.y0 + 0.5 * height and by0 < clip.y1:
            clip.y1 = max(clip.y0 + 10, by0 - 3.0)
        elif by0 >= rect.y1 - 1.0 and by0 < clip.y1:
            clip.y1 = max(clip.y0 + 10, by0 - 2.0)
    return clip


def _detect_booktabs_tables(pymupdf: Any, page: Any) -> list[Any]:
    """Detect academic horizontal-rule (booktabs) tables via aligned wide horizontal line groups."""
    hlines: list[Any] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        if rect.height <= 3.0 and rect.width >= 100.0:
            hlines.append(pymupdf.Rect(rect))
    if len(hlines) < 2:
        return []

    hlines.sort(key=lambda r: (float(r.y0), float(r.x0)))
    groups: list[list[Any]] = []
    for rect in hlines:
        placed = False
        for group in groups:
            gx0 = min(float(x.x0) for x in group)
            gx1 = max(float(x.x1) for x in group)
            last_y1 = max(float(x.y1) for x in group)
            if abs(float(rect.x0) - gx0) <= 45.0 and abs(float(rect.x1) - gx1) <= 45.0 and (float(rect.y0) - last_y1) <= 220.0:
                group.append(rect)
                placed = True
                break
        if not placed:
            groups.append([rect])

    bboxes: list[Any] = []
    for group in groups:
        if len(group) < 2:
            continue
        bbox = pymupdf.Rect(
            min(float(x.x0) for x in group),
            min(float(x.y0) for x in group),
            max(float(x.x1) for x in group),
            max(float(x.y1) for x in group),
        )
        if bbox.width >= 100.0 and bbox.height >= 25.0:
            bboxes.append(bbox)
    return bboxes


def _extract_pdf_table_candidates(pymupdf: Any, doc: Any) -> list[dict[str, Any]]:
    """Collect candidate table bounding regions across all pages (booktabs + realistic grid tables)."""
    table_regions: list[dict[str, Any]] = []
    for page_index, page in enumerate(doc, start=1):
        page_rects: list[Any] = []

        # 1. Horizontal-rule booktabs tables (exact \toprule to \bottomrule).
        for rect in _detect_booktabs_tables(pymupdf, page):
            page_rects.append(rect)

        # 2. Grid tables from PyMuPDF find_tables(), filtering out extreme-column vector heatmaps.
        try:
            found_tables = page.find_tables()
            raw_tables = list(found_tables.tables) if found_tables else []
        except Exception:
            raw_tables = []

        for tab in raw_tables:
            rect = pymupdf.Rect(tab.bbox)
            rows = int(getattr(tab, "row_count", 0) or 0)
            cols = int(getattr(tab, "col_count", 0) or 0)
            if rect.width < 80 or rect.height < 28:
                continue
            if rows < 2 or cols < 2 or cols > 25:
                continue
            if any(_rect_overlap_ratio(rect, existing) >= 0.5 for existing in page_rects):
                continue
            page_rects.append(rect)

        page_rects.sort(key=lambda r: (round(float(r.y0) / 10.0), float(r.x0)))
        for rect in page_rects:
            clip = _smart_clip_rect(pymupdf, page, rect, pad_x=5.0, pad_top=4.0, pad_bottom=4.0)
            clip_text = page.get_text("text", clip=clip) or ""
            tokens = {tok.lower() for tok in _TOKEN_RE.findall(clip_text)}
            if not tokens:
                continue
            table_regions.append(
                {
                    "page": page_index,
                    "rect": rect,
                    "clip": clip,
                    "tokens": tokens,
                }
            )
    return table_regions


def _extract_pdf_figure_regions(
    pymupdf: Any,
    doc: Any,
    *,
    excluded_table_rects: dict[int, list[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Collect raster and non-table vector figure regions across all pages in reading order."""
    figure_regions: list[dict[str, Any]] = []
    excluded = excluded_table_rects or {}

    for page_index, page in enumerate(doc, start=1):
        pw = float(page.rect.width or 1.0)
        ph = float(page.rect.height or 1.0)
        page_table_rects = list(excluded.get(page_index, ()))
        for rect in _detect_booktabs_tables(pymupdf, page):
            if not any(_rect_overlap_ratio(rect, tr) >= 0.5 for tr in page_table_rects):
                page_table_rects.append(rect)

        page_figs: list[dict[str, Any]] = []
        raster_rects: list[Any] = []
        for info in page.get_images(full=True):
            try:
                rect = page.get_image_bbox(info)
            except Exception:
                continue
            if rect.is_empty or rect.width < 45 or rect.height < 45:
                continue
            if any(_rect_overlap_ratio(rect, seen) >= 0.7 for seen in raster_rects):
                continue
            raster_rects.append(rect)
            clip = _smart_clip_rect(pymupdf, page, rect, pad_x=3.0, pad_top=3.0, pad_bottom=3.0)
            page_figs.append({"page": page_index, "rect": rect, "clip": clip, "source": "raster"})

        try:
            clusters = list(page.cluster_drawings())
        except Exception:
            clusters = []
        for cluster in clusters:
            rect = pymupdf.Rect(cluster)
            if rect.width < 80 or rect.height < 50:
                continue
            if rect.width > 0.92 * pw and rect.height > 0.92 * ph:
                continue
            if any(_rect_overlap_ratio(rect, tr) >= 0.4 for tr in page_table_rects):
                continue
            if any(_rect_overlap_ratio(rect, rr) >= 0.4 for rr in raster_rects):
                continue
            clip = _smart_clip_rect(pymupdf, page, rect, pad_x=6.0, pad_top=4.0, pad_bottom=4.0)
            if clip.width < 60 or clip.height < 40:
                continue
            page_figs.append({"page": page_index, "rect": rect, "clip": clip, "source": "vector"})

        # Order top-to-bottom, sorting side-by-side vertically overlapping subfigures left-to-right.
        page_figs.sort(key=lambda item: (float(item["rect"].y0), float(item["rect"].x0)))
        ordered_figs: list[dict[str, Any]] = []
        row_band: list[dict[str, Any]] = []
        band_y1 = -1.0
        for fig in page_figs:
            fy0 = float(fig["rect"].y0)
            fy1 = float(fig["rect"].y1)
            if not row_band or fy0 < band_y1 - 10.0:
                row_band.append(fig)
                band_y1 = max(band_y1, fy1)
            else:
                row_band.sort(key=lambda item: float(item["rect"].x0))
                ordered_figs.extend(row_band)
                row_band = [fig]
                band_y1 = fy1
        if row_band:
            row_band.sort(key=lambda item: float(item["rect"].x0))
            ordered_figs.extend(row_band)
        figure_regions.extend(ordered_figs)

    return figure_regions


_NUMBERED_HEADING_RE = re.compile(r"^#{1,3}\s+\d+(?:\.\d+)*\b")
_FIG_TOKEN_LINE_RE = re.compile(r"^\{\{FIG_\d{3}\}\}$")


def _strip_adjacent_diagram_text(
    markdown: str,
    inner_texts_by_token: dict[str, str],
) -> str:
    """Remove inner-diagram OCR/label fragments directly adjacent to {{FIG_XXX}} placeholders."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", markdown or "") if b.strip()]
    if not blocks:
        return markdown

    def _is_inner_diagram_leak(block: str, fig_token_str: str) -> bool:
        stripped = block.strip()
        if not stripped or _FIG_TOKEN_LINE_RE.match(stripped) or stripped.startswith("{{"):
            return False
        if _CAPTION_BLOCK_RE.match(stripped) or _NUMBERED_HEADING_RE.match(stripped):
            return False
        plain = re.sub(r"^#{1,3}\s+", "", stripped).strip()
        if not plain or len(plain) > 80:
            return False
        norm_plain = re.sub(r"\s+", " ", plain).lower()
        inner_text = inner_texts_by_token.get(fig_token_str, "")
        if inner_text and len(norm_plain) >= 3 and norm_plain in inner_text:
            return True
        # Suppress short non-heading OCR artifact labels directly abutting a figure (e.g. "Input-Input Layer5").
        if not stripped.startswith("#") and len(plain) <= 35 and not re.search(r"[.?!:؛؟]$", plain):
            words = plain.split()
            if 1 <= len(words) <= 4 and all(len(w) <= 22 for w in words):
                return True
        return False

    drop_indices: set[int] = set()
    for idx, block in enumerate(blocks):
        if not _FIG_TOKEN_LINE_RE.match(block):
            continue
        if idx > 0 and _is_inner_diagram_leak(blocks[idx - 1], block):
            drop_indices.add(idx - 1)
        if idx + 1 < len(blocks) and _is_inner_diagram_leak(blocks[idx + 1], block):
            drop_indices.add(idx + 1)

    if not drop_indices:
        return markdown
    kept = [block for idx, block in enumerate(blocks) if idx not in drop_indices]
    return "\n\n".join(kept) + "\n"


def _populate_fallback_pdf_figures(
    pdf_path: Path,
    image_dir: Path,
    extracted: dict[str, Any],
    *,
    excluded_table_rects: dict[int, list[Any]] | None = None,
) -> None:
    """Fallback when remote Docling emits <!-- image --> comments without picture payloads."""
    pymupdf = _import_pymupdf()
    markdown: str = extracted["markdown"]
    if pymupdf is None:
        logger.warning("PyMuPDF unavailable; stripping unresolved <!-- image --> comments")
        cleaned = IMAGE_COMMENT_RE.sub("", markdown)
        if cleaned != markdown:
            extracted["markdown"] = cleaned
            extracted["sections"] = split_parsed_sections(cleaned)
        return

    image_dir.mkdir(parents=True, exist_ok=True)
    media_files: list[dict[str, Any]] = list(extracted.get("media_files") or [])
    figure_manifest: list[dict[str, Any]] = list(extracted.get("figure_manifest") or [])
    rendered_figures: list[tuple[int, list[float], bytes, str]] = []

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            figure_regions = _extract_pdf_figure_regions(
                pymupdf, doc, excluded_table_rects=excluded_table_rects
            )
            for region in figure_regions:
                page = doc[region["page"] - 1]
                clip = region["clip"]
                pix = page.get_pixmap(dpi=180, clip=clip)
                # Collect text inside (and right at top title edge of) the figure bbox to suppress leaked labels.
                label_rect = pymupdf.Rect(
                    max(page.rect.x0, clip.x0 - 30.0),
                    max(page.rect.y0, clip.y0 - 24.0),
                    min(page.rect.x1, clip.x1 + 30.0),
                    clip.y1,
                )
                inner_parts: list[str] = []
                for blk in page.get_text("blocks", clip=label_rect):
                    if len(blk) >= 5:
                        txt = str(blk[4] or "").strip()
                        if txt and not _CAPTION_BLOCK_RE.match(txt) and not re.match(r"^\d+(?:\.\d+)+\s+", txt):
                            inner_parts.append(txt)
                inner_norm = re.sub(r"\s+", " ", " ".join(inner_parts)).lower()
                rendered_figures.append(
                    (
                        region["page"],
                        [round(float(clip.x0), 2), round(float(clip.y0), 2), round(float(clip.x1), 2), round(float(clip.y1), 2)],
                        bytes(pix.tobytes("png")),
                        inner_norm,
                    )
                )
    except Exception:
        logger.warning("Fallback PDF figure extraction failed for %s", pdf_path, exc_info=True)
        return

    inner_texts_by_token: dict[str, str] = {}
    start_offset = len(figure_manifest)
    for page_num, bbox, data, inner_norm in rendered_figures[start_offset:]:
        if not IMAGE_COMMENT_RE.search(markdown):
            break
        fig_index = len(figure_manifest) + 1
        token = fig_token(fig_index)
        name = f"fig_{fig_index:03d}.png"
        path = image_dir / name
        path.write_bytes(data)
        figure_manifest.append(
            _figure_manifest_entry(index=fig_index, token=token, caption="", page=page_num, bbox=bbox)
        )
        media_files.append(
            _media_entry(
                path=path,
                kind=StorageEnum.FIGURE.value,
                page=page_num,
                caption="",
                bbox=bbox,
                placeholder=token,
                image_id=f"fig_{fig_index:03d}",
                image_name=name,
            )
        )
        inner_texts_by_token[token] = inner_norm
        markdown = IMAGE_COMMENT_RE.sub(token, markdown, count=1)

    # Never allow unmapped <!-- image --> markers to leak into downstream translation or PDF output.
    markdown = IMAGE_COMMENT_RE.sub("", markdown)
    if inner_texts_by_token:
        markdown = _strip_adjacent_diagram_text(markdown, inner_texts_by_token)
    extracted["markdown"] = markdown
    extracted["media_files"] = media_files
    extracted["figure_manifest"] = figure_manifest
    extracted["sections"] = split_parsed_sections(markdown)


def _match_tables_strict(
    table_texts: list[str],
    regions: list[dict[str, Any]],
) -> dict[int, int]:
    """Optimal 1-to-1 content-verified matching between tables and PDF regions (zero blind fallback)."""
    scored_pairs: list[tuple[float, int, int, int]] = []
    for t_idx, raw_text in enumerate(table_texts):
        md_tokens = {tok.lower() for tok in _TOKEN_RE.findall(raw_text)}
        if not md_tokens:
            continue
        for r_idx, region in enumerate(regions):
            reg_tokens: set[str] = region.get("tokens") or set()
            if not reg_tokens:
                continue
            shared = len(md_tokens & reg_tokens)
            denom = min(len(md_tokens), len(reg_tokens))
            score = shared / denom if denom else 0.0
            min_shared = 1 if denom <= 2 else 2
            min_score = 0.50 if denom <= 2 else 0.35
            if shared >= min_shared and score >= min_score:
                scored_pairs.append((score, shared, t_idx, r_idx))

    scored_pairs.sort(key=lambda item: (-item[0], -item[1], abs(item[2] - item[3])))
    assignments: dict[int, int] = {}
    used_regions: set[int] = set()
    for _score, _shared, t_idx, r_idx in scored_pairs:
        if t_idx in assignments or r_idx in used_regions:
            continue
        assignments[t_idx] = r_idx
        used_regions.add(r_idx)
    return assignments


def _populate_fallback_pdf_tables(
    pdf_path: Path,
    image_dir: Path,
    extracted: dict[str, Any],
) -> dict[int, list[Any]]:
    """Crop high-DPI table PNGs from source PDF using strict content-verified 1-to-1 matching."""
    verified_table_rects: dict[int, list[Any]] = {}
    pymupdf = _import_pymupdf()
    if pymupdf is None:
        return verified_table_rects

    markdown: str = extracted["markdown"]
    matches = list(MD_TABLE_BLOCK_RE.finditer(markdown))
    table_manifest: list[dict[str, Any]] = list(extracted.get("table_manifest") or [])
    imageless_complex = [
        t for t in table_manifest if not t.get("image_name") and is_complex_table_html(str(t.get("html") or ""))
    ]
    if not matches and not imageless_complex:
        return verified_table_rects

    image_dir.mkdir(parents=True, exist_ok=True)
    media_files: list[dict[str, Any]] = list(extracted.get("media_files") or [])

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            table_regions = _extract_pdf_table_candidates(pymupdf, doc)
            if not table_regions:
                return verified_table_rects

            # Match all imageless complex HTML tables + raw Markdown tables together in one strict 1-to-1 pass.
            combined_texts = [
                re.sub(r"<[^>]+>", " ", str(t.get("html") or "")) for t in imageless_complex
            ] + [m.group(0) for m in matches]
            assignments = _match_tables_strict(combined_texts, table_regions)

            # 1. Attach high-DPI cropped PNGs to matched imageless complex HTML tables.
            for idx, table in enumerate(imageless_complex):
                reg_idx = assignments.get(idx)
                if reg_idx is None:
                    continue
                region = table_regions[reg_idx]
                page = doc[region["page"] - 1]
                clip = region["clip"]
                verified_table_rects.setdefault(region["page"], []).append(region["rect"])
                png_bytes = bytes(page.get_pixmap(dpi=200, clip=clip).tobytes("png"))
                table_id = str(table.get("table_id") or f"table_{idx + 1:03d}")
                image_name = f"{table_id}.png"
                path = image_dir / image_name
                path.write_bytes(png_bytes)
                bbox = [
                    round(float(clip.x0), 2),
                    round(float(clip.y0), 2),
                    round(float(clip.x1), 2),
                    round(float(clip.y1), 2),
                ]
                table["image_name"] = image_name
                if not table.get("page"):
                    table["page"] = region["page"]
                if not table.get("bbox"):
                    table["bbox"] = bbox
                media_files.append(
                    _media_entry(
                        path=path,
                        kind=StorageEnum.TABLE.value,
                        page=region["page"],
                        caption=str(table.get("caption") or ""),
                        bbox=bbox,
                        placeholder=str(table["placeholder"]),
                        image_id=table_id,
                        image_name=image_name,
                    )
                )

            # 2. Replace matched raw Markdown pipe tables in-place with {{TABLE_XXX}} + high-DPI cropped PNGs.
            offset = len(imageless_complex)
            replacements: list[tuple[int, int, str]] = []
            for m_idx, match in enumerate(matches):
                reg_idx = assignments.get(offset + m_idx)
                if reg_idx is None:
                    continue
                region = table_regions[reg_idx]
                page = doc[region["page"] - 1]
                clip = region["clip"]
                verified_table_rects.setdefault(region["page"], []).append(region["rect"])
                png_bytes = bytes(page.get_pixmap(dpi=200, clip=clip).tobytes("png"))
                table_index = len(table_manifest) + 1
                token = table_token(table_index)
                image_name = f"table_{table_index:03d}.png"
                path = image_dir / image_name
                path.write_bytes(png_bytes)
                bbox = [
                    round(float(clip.x0), 2),
                    round(float(clip.y0), 2),
                    round(float(clip.x1), 2),
                    round(float(clip.y1), 2),
                ]
                media_files.append(
                    _media_entry(
                        path=path,
                        kind=StorageEnum.TABLE.value,
                        page=region["page"],
                        caption="",
                        bbox=bbox,
                        placeholder=token,
                        image_id=f"table_{table_index:03d}",
                        image_name=image_name,
                    )
                )
                table_manifest.append(
                    _table_manifest_entry(
                        index=table_index,
                        token=token,
                        page=region["page"],
                        caption="",
                        html="",
                        image_name=image_name,
                        bbox=bbox,
                    )
                )
                replacements.append((match.start(), match.end(), f"{token}\n\n"))
    except Exception:
        logger.warning("Fallback PDF table extraction failed for %s", pdf_path, exc_info=True)
        return verified_table_rects

    for start, end, repl in reversed(replacements):
        markdown = markdown[:start] + repl + markdown[end:]
    extracted["markdown"] = markdown
    extracted["media_files"] = media_files
    extracted["table_manifest"] = table_manifest
    extracted["sections"] = split_parsed_sections(markdown)
    return verified_table_rects


class PdfParser:
    def __init__(
        self,
        settings: Settings,
        storage: StorageProtocol,
        extractor: RemoteDoclingClient | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.extractor = extractor or RemoteDoclingClient(settings)

    def parse_and_store(self, job_id: str, pdf_bytes: bytes) -> ParseResult:
        work_dir = Path(self.settings.temp_dir) / job_id / f"parse_{uuid4().hex[:8]}"
        image_dir = work_dir / "images"
        work_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = work_dir / "source.pdf"
        pdf_path.write_bytes(pdf_bytes)

        try:
            extracted = self.extractor.extract(pdf_path, image_dir)
            verified_table_rects: dict[int, list[Any]] = {}
            if MD_TABLE_BLOCK_RE.search(extracted["markdown"]) or any(
                not t.get("image_name") and is_complex_table_html(str(t.get("html") or ""))
                for t in (extracted.get("table_manifest") or [])
            ):
                verified_table_rects = _populate_fallback_pdf_tables(pdf_path, image_dir, extracted)
            if IMAGE_COMMENT_RE.search(extracted["markdown"]):
                _populate_fallback_pdf_figures(
                    pdf_path, image_dir, extracted, excluded_table_rects=verified_table_rects
                )
            media = self._upload_media(job_id, extracted["media_files"], allowed_dir=image_dir)
            markdown = extracted["markdown"]
            source_md_key = self.storage.job_key(job_id, "source.md")
            self.storage.upload(
                source_md_key,
                markdown.encode("utf-8"),
                content_type="text/markdown; charset=utf-8",
            )
            figure_manifest = extracted.get("figure_manifest") or [
                item.to_dict() for item in media if item.kind == "figure"
            ]
            media_by_placeholder = {item.placeholder: item for item in media}
            for figure in figure_manifest:
                media_item = media_by_placeholder.get(figure.get("placeholder"))
                if media_item:
                    figure["key"] = media_item.key
            table_manifest = extracted["table_manifest"]
            math_manifest = extracted["math_manifest"]
            for table in table_manifest:
                media_item = media_by_placeholder.get(table["placeholder"])
                if media_item:
                    table["key"] = media_item.key
            for math in math_manifest:
                media_item = media_by_placeholder.get(math["placeholder"])
                if media_item:
                    math["key"] = media_item.key
            return ParseResult(
                markdown=markdown,
                media=media,
                source_md_key=source_md_key,
                figure_manifest=figure_manifest,
                table_manifest=table_manifest,
                math_manifest=math_manifest,
                sections=extracted["sections"],
            )
        finally:
            cleanup_temp_dir(work_dir, Path(self.settings.temp_dir))

    def _upload_media(
        self,
        job_id: str,
        media_files: list[dict[str, Any]],
        *,
        allowed_dir: Path | None = None,
    ) -> list[MediaItem]:
        resolved_allowed = allowed_dir.resolve() if allowed_dir is not None else None
        pending: list[tuple[dict[str, Any], Path, str]] = []
        for item in media_files:
            path = item.get("path")
            if not path:
                continue
            path = Path(path)
            if resolved_allowed is not None and not path.resolve().is_relative_to(resolved_allowed):
                raise ValueError(f"Media file path escapes work directory: {path}")
            if not path.exists():
                continue
            key = self.storage.job_key(job_id, "images", path.name)
            pending.append((item, path, key))

        if hasattr(self.storage, "upload_files_parallel"):
            if hasattr(self.storage, "upload_file"):
                upload_items = [
                    {"key": key, "path": path, "content_type": "image/png"}
                    for _, path, key in pending
                ]
            else:
                upload_items = [
                    {"key": key, "data": path.read_bytes(), "content_type": "image/png"}
                    for _, path, key in pending
                ]
            batch = run_async(self.storage.upload_files_parallel(upload_items))
            failed = {item["key"] for item in batch.get("failed") or []}
            if failed:
                raise RuntimeError(f"Failed to upload media files: {sorted(failed)}")
        else:
            for _, path, key in pending:
                self.storage.upload(key, path.read_bytes(), content_type="image/png")

        media: list[MediaItem] = []
        for item, path, key in pending:
            media.append(
                MediaItem(
                    image_id=item["image_id"],
                    key=key,
                    placeholder=item["placeholder"],
                    original_ref=path.name,
                    page=item.get("page") or 0,
                    caption=item.get("caption") or "",
                    kind=item["kind"],
                    bbox=item.get("bbox") or [],
                )
            )
        return media


def split_parsed_sections(markdown: str) -> list[dict[str, Any]]:
    """Split parsed Docling markdown into sections, handling heading-less references/appendices."""
    matches = list(HEADING_RE.finditer(markdown))
    sections: list[dict[str, Any]] = []
    if not matches:
        ref_match = re.search(r"(?im)^(references|bibliography)\s*$", markdown)
        if ref_match:
            head = markdown[: ref_match.start()].strip()
            tail = markdown[ref_match.start() :].strip()
            result = []
            if head:
                result.append({"title": "Document", "markdown": head, "skip_translation": False})
            result.extend(_split_references_tail(tail))
            return result
        return [{"title": "Document", "markdown": markdown.strip(), "skip_translation": False}]
    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            sections.append({"title": "Preamble", "markdown": preamble, "skip_translation": False})
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        title = match.group(2).strip()
        block = markdown[match.start() : end].strip()
        skip = bool(REF_HEADING_RE.match(title))
        sections.append({"title": title, "markdown": block, "skip_translation": skip})
    return sections


def _split_references_tail(tail: str) -> list[dict[str, Any]]:
    appendix = re.search(r"(?im)^(attention visualizations|appendix\b.*)$", tail)
    if not appendix:
        return [{"title": "References", "markdown": tail, "skip_translation": True}]
    references = tail[: appendix.start()].strip()
    rest = tail[appendix.start() :].strip()
    sections = [{"title": "References", "markdown": references, "skip_translation": True}]
    if rest:
        sections.append({"title": appendix.group(1).strip(), "markdown": rest, "skip_translation": False})
    return sections
