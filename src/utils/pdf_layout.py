from __future__ import annotations

import re
from dataclasses import dataclass

PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s*)?\d+(?:\s*/\s*\d+)?$|^--\s*\d+\s+of\s+\d+\s*--$",
    re.IGNORECASE,
)
ARXIV_RE = re.compile(r"arxiv:\s*\d{4}\.\d{4,5}(v\d+)?", re.IGNORECASE)
HEADER_FOOTER_HINTS = (
    "arxiv",
    "preprint",
    "conference",
    "workshop",
)


@dataclass(frozen=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def bbox_from_seq(values: tuple[float, float, float, float] | list[float]) -> BBox:
    return BBox(float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def intersection_area(a: BBox, b: BBox) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def overlap_ratio(inner: BBox, outer: BBox) -> float:
    """Fraction of `inner` area that lies inside `outer`."""
    if inner.area <= 0:
        return 0.0
    return intersection_area(inner, outer) / inner.area


def overlaps_any_figure(block: BBox, figures: list[BBox], threshold: float = 0.5) -> bool:
    return any(overlap_ratio(block, figure) > threshold for figure in figures)


def is_margin_block(
    block: BBox,
    page_width: float,
    page_height: float,
    *,
    top_ratio: float = 0.07,
    bottom_ratio: float = 0.07,
) -> bool:
    if page_height <= 0:
        return False
    if block.y1 <= page_height * top_ratio:
        return True
    if block.y0 >= page_height * (1.0 - bottom_ratio):
        return True
    return False


def expand_bbox(box: BBox, padding: float = 10.0) -> BBox:
    return BBox(box.x0 - padding, box.y0 - padding, box.x1 + padding, box.y1 + padding)


def block_center_inside(block: BBox, region: BBox) -> bool:
    cx = (block.x0 + block.x1) / 2.0
    cy = (block.y0 + block.y1) / 2.0
    return region.x0 <= cx <= region.x1 and region.y0 <= cy <= region.y1


def overlaps_figure_text(block: BBox, figures: list[BBox], threshold: float = 0.3) -> bool:
    for figure in figures:
        padded = expand_bbox(figure, 10.0)
        if block_center_inside(block, padded) or overlap_ratio(block, padded) >= threshold:
            return True
    return False


def is_header_footer_text(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return True
    if PAGE_NUMBER_RE.match(cleaned):
        return True
    if ARXIV_RE.fullmatch(cleaned) or (
        ARXIV_RE.search(cleaned) and len(cleaned) < 80 and "preprint" not in cleaned.lower()
    ):
        return True
    lowered = cleaned.lower()
    if len(cleaned) < 60 and any(hint in lowered for hint in HEADER_FOOTER_HINTS):
        return True
    return False


def should_drop_text_block(
    text: str,
    block: BBox,
    *,
    page_width: float,
    page_height: float,
    figure_boxes: list[BBox],
    table_boxes: list[BBox] | None = None,
    in_references: bool = False,
) -> bool:
    # References must stay verbatim, including arXiv identifiers.
    if in_references:
        if is_margin_block(block, page_width, page_height, top_ratio=0.05, bottom_ratio=0.06):
            if PAGE_NUMBER_RE.match((text or "").strip()):
                return True
        return False
    if is_margin_block(block, page_width, page_height, top_ratio=0.05, bottom_ratio=0.06):
        if is_header_footer_text(text) or PAGE_NUMBER_RE.match((text or "").strip()):
            return True
    if overlaps_figure_text(block, figure_boxes, threshold=0.3):
        return True
    if table_boxes and overlaps_figure_text(block, table_boxes, threshold=0.3):
        return True
    return False
