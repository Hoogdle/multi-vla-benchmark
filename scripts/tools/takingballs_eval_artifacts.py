"""Shared filesystem handling for resumable TakingBalls evaluations."""
from __future__ import annotations

from pathlib import Path
import time


def archive_incomplete_evaluation(destination: Path, log: Path) -> list[Path]:
    """Preserve partial artifacts so an automatic retry starts from clean paths."""
    stale_name = (destination.name + "_incomplete_" + time.strftime("%Y%m%d_%H%M%S")
                  + f"_{time.time_ns()}")
    archived = []
    if destination.exists():
        stale = destination.with_name(stale_name)
        destination.rename(stale)
        archived.append(stale)
    if log.exists():
        stale_log = log.with_name(stale_name + ".log")
        log.rename(stale_log)
        archived.append(stale_log)
    return archived
