"""Golden snapshot of the HTML handed to Chromium (renderer parity)."""

from __future__ import annotations

from pathlib import Path

from helpers.config import Settings
from tests.fakes import FakeStorage
from tests.golden.fixtures import FIXTURE_DIR, CapturingRenderer
from tests.golden.snapshot import assert_snapshot, normalise_paths, to_json
from utils.qa_validator import QAValidator

JOB = "goldenjob"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        temp_dir=str(tmp_path / "work"),
        target_language="ar",
        job_store_backend="memory",
        checkpointer_backend="memory",
    )


def _key(name: str) -> str:
    return f"jobs/{JOB}/images/{name}.png"


def test_golden_render_html(tmp_path: Path) -> None:
    storage = FakeStorage()
    for name in ("fig_001", "fig_002", "table_001", "math_001"):
        storage.upload(_key(name), f"PNG-{name}".encode(), "image/png")

    figure_manifest = [
        {
            "placeholder": "{{FIG_001}}",
            "image_id": "fig_001",
            "key": _key("fig_001"),
            "caption": "Figure 1: Architecture",
            "caption_ar": "الشكل 1: <البنية> & المعمارية",
        },
        {"placeholder": "{{FIG_002}}", "image_id": "fig_002", "key": _key("fig_002"), "caption": "Figure 2: Heads"},
    ]
    table_manifest = [
        {
            "placeholder": "{{TABLE_001}}",
            "table_id": "table_001",
            "key": _key("table_001"),
            "caption": "Table 1",
            "caption_ar": "الجدول 1: التعقيد",
            "html": "<table><tr><td>ignored-because-image</td></tr></table>",
        },
        {
            "placeholder": "{{TABLE_002}}",
            "table_id": "table_002",
            "caption": "Table 2: raw html",
            "html": '<table class="t"><tr><th>BLEU</th></tr><tr><td colspan="2">28.4</td></tr></table>',
        },
    ]
    math_manifest = [
        {"placeholder": "{{MATH_001}}", "math_id": "math_001", "key": _key("math_001"), "latex": "x"},
        {"placeholder": "{{MATH_002}}", "math_id": "math_002", "latex": "a &lt; b \\$x", "display": False},
    ]
    media = [{"placeholder": "{{FIG_001}}", "key": _key("fig_001"), "image_id": "fig_001"}]

    markdown = (FIXTURE_DIR / "render_input.md").read_text(encoding="utf-8")
    html = CapturingRenderer(_settings(tmp_path), storage).render(
        JOB,
        markdown,
        media,
        figure_manifest=figure_manifest,
        table_manifest=table_manifest,
        math_manifest=math_manifest,
    )
    assert_snapshot("render_html.html", normalise_paths(html.decode("utf-8")))
    assert not (tmp_path / "work").exists(), "render temp dir must be cleaned up"


def test_golden_qa_and_render_of_real_paper(tmp_path: Path) -> None:
    source = (FIXTURE_DIR / "attention_source.md").read_text(encoding="utf-8")
    qa = QAValidator().validate_and_fix(
        source,
        figure_manifest=[{"placeholder": "{{FIG_001}}", "caption": "Figure 1: The Transformer - model architecture."}],
        table_manifest=[{"placeholder": "{{TABLE_001}}", "caption": "Table 1: Maximum path lengths"}],
        source_numbers=["28.4", "41.8", "3.5"],
    )
    assert_snapshot("qa_real_paper.md", qa.markdown)
    assert_snapshot("qa_real_paper_issues.json", to_json([issue.__dict__ for issue in qa.issues]))

    html = CapturingRenderer(_settings(tmp_path), FakeStorage()).render(JOB, qa.markdown, [])
    assert_snapshot("render_real_paper.html", normalise_paths(html.decode("utf-8")))
