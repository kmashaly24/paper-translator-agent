from pathlib import Path

from utils.temp_cleanup import cleanup_temp_dir


def test_cleanup_removes_work_dir_and_empty_parents(tmp_path: Path) -> None:
    temp_root = tmp_path / "tmp"
    work_dir = temp_root / "job123" / "parse_abcd"
    work_dir.mkdir(parents=True)
    (work_dir / "source.pdf").write_bytes(b"%PDF")

    cleanup_temp_dir(work_dir, temp_root)

    assert not work_dir.exists()
    assert not (temp_root / "job123").exists()
    assert not temp_root.exists()
