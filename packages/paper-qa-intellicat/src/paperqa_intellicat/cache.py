"""Small helpers for the on-disk cache: private files, atomic writes, expiry.

Intellicat scores are licensed data: cache files are created readable by their owner only.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from .config import get_config

DAY = 86400.0


def write_atomic(path: Path, text: str) -> None:
    """Write via a private temporary file, so concurrent readers never see half a file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        Path(tmp).replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise


def max_age() -> float:
    """How long, in seconds, a cached record stays usable (INTELLICAT_CACHE_DAYS)."""
    return get_config().cache_days * DAY


def now() -> str:
    """The current UTC time, as stored with every cached record."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def age(retrieved: str | None) -> float | None:
    """Seconds since `retrieved` (ISO date or time); None if missing or unreadable.

    A bare date counts from its start, so it ages early rather than late.
    """
    if not retrieved:
        return None
    try:
        when = datetime.fromisoformat(retrieved)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return (datetime.now(UTC) - when).total_seconds()


def expired(retrieved: str | None) -> bool:
    """Whether records fetched at `retrieved` are too old to use (a missing time counts)."""
    seconds = age(retrieved)
    return seconds is None or seconds >= max_age()


def no_record_stale(checked: str | None) -> bool:
    """Whether "Intellicat has no record" found at `checked` should be asked again."""
    seconds = age(checked)
    return (
        seconds is None
        or seconds >= get_config().no_record_retry_hours * 3600
        or expired(checked)
    )


def is_fresh(path: Path) -> bool:
    """Whether the file was written recently enough to use."""
    try:
        return time.time() - path.stat().st_mtime < max_age()
    except OSError:
        return False
