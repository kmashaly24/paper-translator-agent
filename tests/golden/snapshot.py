"""Tiny golden-snapshot helper used to prove behavioural parity across refactors.

Usage:
    assert_snapshot("render_html.html", text)

Snapshots live in ``tests/golden/snapshots``. A missing snapshot fails the test
unless ``UPDATE_GOLDEN=1`` is set, in which case it is (re)written. Line endings
are normalised to ``\\n`` so Windows/Linux checkouts compare identically.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from pathlib import Path
from typing import Any

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
FONTS_URI = (Path(__file__).resolve().parents[2] / "src" / "assets").as_uri()

_WORK_DIR_URI_RE = re.compile(r"file:///[^\"'\s)]*?/(?:render|parse)_[0-9a-f]{8}/")


def _normalise(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalise_paths(text: str) -> str:
    """Replace machine/run specific file URIs with stable tokens."""
    text = text.replace(FONTS_URI, "file:///<ASSETS>")
    return _WORK_DIR_URI_RE.sub("file:///<WORK_DIR>/", text)


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"


def assert_snapshot(name: str, actual: str) -> None:
    actual = _normalise(actual)
    path = SNAPSHOT_DIR / name
    if os.environ.get("UPDATE_GOLDEN") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8", newline="\n")
        return
    if not path.exists():
        raise AssertionError(
            f"Golden snapshot {name} is missing. Run with UPDATE_GOLDEN=1 to create it."
        )
    expected = _normalise(path.read_text(encoding="utf-8"))
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile=f"golden/{name}",
                tofile="actual",
                n=2,
            )
        )
        raise AssertionError(f"Golden snapshot {name} changed:\n{diff[:8000]}")
