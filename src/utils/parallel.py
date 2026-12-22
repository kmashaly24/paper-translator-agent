from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from routes.schemes.prerequisites import PrerequisiteItem

T = TypeVar("T")


def _section_search_needles(item: PrerequisiteItem) -> list[str]:
    needles: list[str] = []
    name = (item.name or "").strip()
    if name:
        needles.append(name.lower())
        base = re.sub(r"\s*\([^)]*\)\s*", " ", name).strip().lower()
        if base and len(base) >= 3 and base not in needles:
            needles.append(base)
    quote = (item.evidence_quote or "").strip().lower()
    if len(quote) >= 8 and quote not in {"none", "n/a"} and quote not in needles:
        needles.append(quote)
    return needles


def assign_prerequisites_to_sections(
    sections: list[dict[str, Any]],
    unknown_prerequisites: list[PrerequisiteItem] | list[dict[str, Any]],
) -> dict[int, list[str]]:
    """Assign each unknown prerequisite to the first matching section only."""
    items: list[PrerequisiteItem] = [
        item if isinstance(item, PrerequisiteItem) else PrerequisiteItem.model_validate(item)
        for item in unknown_prerequisites
    ]
    fallback = _first_body_section_index(sections)
    assigned: dict[int, list[str]] = {}
    claimed: set[str] = set()

    for item in items:
        name = (item.name or "").strip()
        key = name.lower()
        if not name or key in claimed:
            continue
        needles = _section_search_needles(item)
        match_index = None
        for needle in needles:
            for index, section in enumerate(sections):
                if section.get("skip_translation"):
                    continue
                haystack = f"{section.get('title') or ''}\n{section.get('markdown') or ''}".lower()
                if needle in haystack:
                    match_index = index
                    break
            if match_index is not None:
                break
        target = fallback if match_index is None else match_index
        assigned.setdefault(target, []).append(name)
        claimed.add(key)
    return assigned


def _first_body_section_index(sections: list[dict[str, Any]]) -> int:
    # Prefer the first real body section (skipping title/author blocks, preamble, and abstract).
    for index, section in enumerate(sections):
        if section.get("skip_translation"):
            continue
        title = str(section.get("title") or "").strip().lower()
        md = str(section.get("markdown") or "").strip()
        if title in {"abstract", "preamble", "document"}:
            continue
        if md.startswith("# ") and not md.startswith("## "):
            continue
        return index
    for index, section in enumerate(sections):
        if section.get("skip_translation"):
            continue
        title = str(section.get("title") or "").strip().lower()
        if title in {"abstract", "preamble", "document"}:
            continue
        return index
    for index, section in enumerate(sections):
        if not section.get("skip_translation"):
            return index
    return 0


async def gather_indexed(
    jobs: list[tuple[int, Callable[[], Awaitable[T]]]],
) -> list[T]:
    """Run indexed jobs concurrently and return results in original index order."""

    async def run(index: int, factory: Callable[[], Awaitable[T]]) -> tuple[int, T]:
        return index, await factory()

    completed = await asyncio.gather(*[run(index, factory) for index, factory in jobs])
    by_index = {index: value for index, value in completed}
    return [by_index[index] for index, _ in sorted(jobs, key=lambda item: item[0])]
