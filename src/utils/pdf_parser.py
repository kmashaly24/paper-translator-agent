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

    for item in items:
        item_type = str(item.get("type") or "text")
        text = str(item.get("text") or "").strip()
        if should_drop_structured_item(item_type, text):
            continue
        if item_type == "caption" and _caption_already_attached(text, skip_caption_texts):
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
    for collection_name, kind in (("pictures", "figure"), ("figures", "figure"), ("tables", "table")):
        items = payload.get(collection_name) or document.get(collection_name) or []
        for item in items:
            if not isinstance(item, dict):
                continue
            data = _image_bytes_from_item(item)
            caption = str(item.get("caption") or "").strip()
            page = int(item.get("page") or 0)
            if kind == "figure" and data:
                token = add_figure(data, caption, page)
                if IMAGE_COMMENT_RE.search(markdown):
                    markdown = IMAGE_COMMENT_RE.sub(token, markdown, count=1)
                elif token not in markdown:
                    markdown += f"\n\n{token}\n"
            elif kind == "table":
                index = len(tables) + 1
                token = table_token(index)
                image_name = ""
                if data:
                    image_name = f"table_{index:03d}.png"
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
                        html=str(item.get("html") or ""),
                        image_name=image_name,
                        bbox=[],
                    )
                )
                if MD_TABLE_BLOCK_RE.search(markdown):
                    markdown = MD_TABLE_BLOCK_RE.sub(f"{token}\n\n", markdown, count=1)
                elif token not in markdown:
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


def _extract_pdf_visual_regions(
    pymupdf: Any, doc: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract figure (raster + vector) and table bounding regions across all pages in reading order."""
    figure_regions: list[dict[str, Any]] = []
    table_regions: list[dict[str, Any]] = []

    for page_index, page in enumerate(doc, start=1):
        pw = float(page.rect.width or 1.0)
        ph = float(page.rect.height or 1.0)
        page_table_rects: list[Any] = []

        try:
            found_tables = page.find_tables()
            raw_tables = list(found_tables.tables) if found_tables else []
        except Exception:
            raw_tables = []

        raw_tables.sort(key=lambda t: (round(float(t.bbox[1]) / 10.0), float(t.bbox[0])))
        for tab in raw_tables:
            rect = pymupdf.Rect(tab.bbox)
            if rect.width < 80 or rect.height < 28:
                continue
            if int(getattr(tab, "row_count", 0) or 0) < 2 or int(getattr(tab, "col_count", 0) or 0) < 2:
                continue
            page_table_rects.append(rect)
            clip = _smart_clip_rect(pymupdf, page, rect, pad_x=5.0, pad_top=4.0, pad_bottom=4.0)
            clip_text = page.get_text("text", clip=clip) or ""
            table_regions.append(
                {
                    "page": page_index,
                    "rect": rect,
                    "clip": clip,
                    "tokens": {tok.lower() for tok in _TOKEN_RE.findall(clip_text)},
                    "row_count": int(getattr(tab, "row_count", 0) or 0),
                    "col_count": int(getattr(tab, "col_count", 0) or 0),
                }
            )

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

        page_figs.sort(key=lambda item: (round(float(item["rect"].y0) / 20.0), float(item["rect"].x0)))
        figure_regions.extend(page_figs)

    return figure_regions, table_regions


def _populate_fallback_pdf_figures(
    pdf_path: Path,
    image_dir: Path,
    extracted: dict[str, Any],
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
    rendered_figures: list[tuple[int, list[float], bytes]] = []

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            figure_regions, _ = _extract_pdf_visual_regions(pymupdf, doc)
            for region in figure_regions:
                page = doc[region["page"] - 1]
                clip = region["clip"]
                pix = page.get_pixmap(dpi=180, clip=clip)
                rendered_figures.append(
                    (
                        region["page"],
                        [round(float(clip.x0), 2), round(float(clip.y0), 2), round(float(clip.x1), 2), round(float(clip.y1), 2)],
                        bytes(pix.tobytes("png")),
                    )
                )
    except Exception:
        logger.warning("Fallback PDF figure extraction failed for %s", pdf_path, exc_info=True)
        return

    start_offset = len(figure_manifest)
    for page_num, bbox, data in rendered_figures[start_offset:]:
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
        markdown = IMAGE_COMMENT_RE.sub(token, markdown, count=1)

    # Never allow unmapped <!-- image --> markers to leak into downstream translation or PDF output.
    markdown = IMAGE_COMMENT_RE.sub("", markdown)
    extracted["markdown"] = markdown
    extracted["media_files"] = media_files
    extracted["figure_manifest"] = figure_manifest
    extracted["sections"] = split_parsed_sections(markdown)


def _match_table_region(
    md_block: str,
    regions: list[dict[str, Any]],
    used: set[int],
    fallback_order_idx: int,
) -> int | None:
    md_tokens = {tok.lower() for tok in _TOKEN_RE.findall(md_block)}
    best_idx: int | None = None
    best_score = 0.0
    for idx, region in enumerate(regions):
        if idx in used:
            continue
        reg_tokens: set[str] = region.get("tokens") or set()
        if md_tokens and reg_tokens:
            overlap = len(md_tokens & reg_tokens)
            denom = min(len(md_tokens), len(reg_tokens))
            score = overlap / denom if denom else 0.0
            if score > best_score:
                best_score = score
                best_idx = idx
    if best_idx is not None and best_score >= 0.25:
        return best_idx
    if 0 <= fallback_order_idx < len(regions) and fallback_order_idx not in used:
        return fallback_order_idx
    for idx in range(len(regions)):
        if idx not in used:
            return idx
    return None


def _populate_fallback_pdf_tables(
    pdf_path: Path,
    image_dir: Path,
    extracted: dict[str, Any],
) -> None:
    """Crop high-DPI table PNGs from source PDF for raw Markdown tables or imageless complex HTML tables."""
    pymupdf = _import_pymupdf()
    if pymupdf is None:
        return

    markdown: str = extracted["markdown"]
    matches = list(MD_TABLE_BLOCK_RE.finditer(markdown))
    table_manifest: list[dict[str, Any]] = list(extracted.get("table_manifest") or [])
    imageless_complex = [
        t for t in table_manifest if not t.get("image_name") and is_complex_table_html(str(t.get("html") or ""))
    ]
    if not matches and not imageless_complex:
        return

    image_dir.mkdir(parents=True, exist_ok=True)
    media_files: list[dict[str, Any]] = list(extracted.get("media_files") or [])

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            _, table_regions = _extract_pdf_visual_regions(pymupdf, doc)
            if not table_regions:
                return
            used: set[int] = set()

            # 1. Attach high-DPI cropped PNGs to any imageless complex HTML tables already in manifest.
            for order_idx, table in enumerate(imageless_complex):
                plain_html = re.sub(r"<[^>]+>", " ", str(table.get("html") or ""))
                reg_idx = _match_table_region(plain_html, table_regions, used, order_idx)
                if reg_idx is None:
                    continue
                used.add(reg_idx)
                region = table_regions[reg_idx]
                page = doc[region["page"] - 1]
                clip = region["clip"]
                png_bytes = bytes(page.get_pixmap(dpi=200, clip=clip).tobytes("png"))
                table_id = str(table.get("table_id") or f"table_{order_idx + 1:03d}")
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

            # 2. Replace raw Markdown pipe tables in-place with {{TABLE_XXX}} + high-DPI cropped PNGs.
            replacements: list[tuple[int, int, str]] = []
            for order_idx, match in enumerate(matches):
                block = match.group(0)
                reg_idx = _match_table_region(block, table_regions, used, order_idx)
                if reg_idx is None:
                    continue
                used.add(reg_idx)
                region = table_regions[reg_idx]
                page = doc[region["page"] - 1]
                clip = region["clip"]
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
        return

    for start, end, repl in reversed(replacements):
        markdown = markdown[:start] + repl + markdown[end:]
    extracted["markdown"] = markdown
    extracted["media_files"] = media_files
    extracted["table_manifest"] = table_manifest
    extracted["sections"] = split_parsed_sections(markdown)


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
            if IMAGE_COMMENT_RE.search(extracted["markdown"]):
                _populate_fallback_pdf_figures(pdf_path, image_dir, extracted)
            if MD_TABLE_BLOCK_RE.search(extracted["markdown"]) or any(
                not t.get("image_name") and is_complex_table_html(str(t.get("html") or ""))
                for t in (extracted.get("table_manifest") or [])
            ):
                _populate_fallback_pdf_tables(pdf_path, image_dir, extracted)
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
