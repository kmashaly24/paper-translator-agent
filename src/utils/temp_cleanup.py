from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def cleanup_temp_dir(work_dir: Path, temp_root: Path | None = None) -> None:
    """Best-effort deletion of a job work directory and empty parent temp folders."""
    _rmtree_with_retry(work_dir)
    job_dir = work_dir.parent
    _remove_if_empty(job_dir)
    root = temp_root or job_dir.parent
    _remove_if_empty(root)


def _rmtree_with_retry(path: Path, attempts: int = 5) -> None:
    if not path.exists():
        return
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.2 * (attempt + 1))
    if path.exists():
        logger.warning("Failed to delete temp directory %s: %s", path, last_error)


def _remove_if_empty(path: Path) -> None:
    if not path.exists() or not path.is_dir():
        return
    try:
        next(path.iterdir())
    except StopIteration:
        try:
            path.rmdir()
        except OSError as exc:
            logger.debug("Skipping removal of temp parent %s: %s", path, exc)
    except OSError as exc:
        logger.debug("Skipping inspection of temp parent %s: %s", path, exc)
