"""Golden snapshots of Docling payload normalisation and PdfParser output."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

from helpers.config import Settings
from tests.fakes import FakeStorage
from tests.golden.fixtures import FixtureExtractor, docling_items_payload, docling_markdown_payload
from tests.golden.snapshot import assert_snapshot, to_json
from utils.pdf_parser import PdfParser, normalize_remote_parse


def _relativise(mapped: dict[str, Any], image_dir: Path) -> dict[str, Any]:
    result = dict(mapped)
    result["media_files"] = [
        {**item, "path": Path(item["path"]).relative_to(image_dir).as_posix() if item.get("path") else None}
        for item in mapped["media_files"]
    ]
    files = sorted(p for p in image_dir.rglob("*") if p.is_file()) if image_dir.exists() else []
    result["written_files"] = {
        p.relative_to(image_dir).as_posix(): p.read_bytes().decode("latin1") for p in files
    }
    return result


def test_golden_normalize_items_payload(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mapped = normalize_remote_parse(docling_items_payload(), image_dir)
    assert_snapshot("parse_items_payload.json", to_json(_relativise(mapped, image_dir)))


def test_golden_normalize_markdown_payload(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mapped = normalize_remote_parse(docling_markdown_payload(), image_dir)
    assert_snapshot("parse_markdown_payload.json", to_json(_relativise(mapped, image_dir)))


def test_golden_pdf_parser_parse_and_store(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        temp_dir=str(tmp_path / "work"),
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    storage = FakeStorage()
    parser = PdfParser(settings, storage, extractor=FixtureExtractor(docling_items_payload()))
    result = parser.parse_and_store("goldenjob", b"%PDF-1.4 golden")
    payload = dataclasses.asdict(result)
    payload["storage"] = {
        key: {
            "content_type": storage.content_types[key],
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        for key, data in sorted(storage.objects.items())
    }
    assert_snapshot("parse_and_store.json", to_json(payload))
    assert not (tmp_path / "work").exists(), "parse temp dir must be cleaned up"
