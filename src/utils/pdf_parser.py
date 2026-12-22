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


_CAPTION_TEXT_RE = re.compile(r"^\s*(?:Figures?|Figs?\.|Tables?|Tabs?\.)\s*\d+", re.IGNORECASE)
_NUMBERED_HEADING_TEXT_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s+")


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
        text = str(item.get("text") or "").strip()
        is_short_label = (
            bool(text)
            and len(text) <= 40
            and not _CAPTION_TEXT_RE.match(text)
            and not _NUMBERED_HEADING_TEXT_RE.match(text)
            and not re.search(r"[.?!:؛؟]$", text)
        )
        ix0, iy0, ix1, iy1 = bbox
        for fig_box in figure_boxes_by_page.get(page, ()):
            if _bbox_inside_ratio(bbox, fig_box) >= 0.5:
                return True
            if is_short_label:
                fx0, fy0, fx1, fy1 = fig_box
                # Suppress short diagram titles/axis labels sitting directly on the figure's top/bottom margin.
                horiz_aligned = ix0 >= fx0 - 30.0 and ix1 <= fx1 + 30.0
                vert_adjacent = iy0 >= fy0 - 24.0 and iy1 <= fy1 + 24.0
                if horiz_aligned and vert_adjacent:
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
    table_refs: set[str] = set()
    figure_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for item in items:
        kind_lower = str(item.get("type") or "").strip().lower()
        self_ref = str(item.get("self_ref") or item.get("id") or "").strip()
        if kind_lower == "figure":
            if self_ref:
                figure_refs.add(self_ref)
            page = int(item.get("page") or 0)
            norm_bbox = _normalize_bbox(item.get("bbox"))
            if page and norm_bbox:
                figure_boxes_by_page.setdefault(page, []).append(norm_bbox)
        elif kind_lower == "table" and self_ref:
            table_refs.add(self_ref)

    excluded_parent_refs = figure_refs | table_refs

    for item in items:
        item_type = str(item.get("type") or "text")
        text = str(item.get("text") or "").strip()
        if should_drop_structured_item(item_type, text):
            continue
        if item_type == "caption" and _caption_already_attached(text, skip_caption_texts):
            continue
        if item_type not in {"figure", "table", "caption", "formula"} and _item_belongs_to_figure(
            item, excluded_parent_refs, figure_boxes_by_page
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
_WRAPPED_URL_RE = re.compile(
    r"(https?://[^\s<>()\"'\]]+[/?&=#_\-])\s+"
    r"(?=[A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*[/_\-=?&#\d])"
    r"([A-Za-z0-9][A-Za-z0-9._~:/?#\[\]@!$&'*+,;=%-]*(?<![.,;:!?]))"
)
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
    # Never leave unmapped Docling <!-- image --> comments in downstream Markdown.
    markdown = IMAGE_COMMENT_RE.sub("", markdown)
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
