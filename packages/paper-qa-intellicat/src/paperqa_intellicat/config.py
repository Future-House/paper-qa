"""Configuration, read from the environment in one place.

- `INTELLICAT_API_KEY`: Intellicat Runtime API key. Without it the adapter stays inactive.
- `INTELLICAT_API_BASE_URL`: API base URL (default `https://app.intellicat.ai`).
- `INTELLICAT_CACHE_DIR`: where dossiers are cached (default `~/.cache/paperqa-intellicat`).
- `INTELLICAT_OPENALEX_REFERENCES`: `1`, `true`, `yes` or `on` starts the citation walk from full
  OpenAlex reference lists (default off).
- `INTELLICAT_GROUPING`: how discredited works are grouped into strands (default `lineage`).
- `INTELLICAT_REVIEW_RELAY`: how much a review passes on of what it cites, 0 to 1 (default 1).
- `INTELLICAT_MAX_RPS`, `INTELLICAT_MAX_CONCURRENT`: client-side limits on batch requests to the
  Intellicat API (defaults 50 per second and 50 at once; the API allows a key 50 a second and
  100 in flight).
- `INTELLICAT_CACHE_DAYS`: how long a cached record is used before it is fetched again
  (default and maximum 30, the period Intellicat's terms allow records to be cached for use in
  inference; 0 writes nothing to disk: records are read live, once per answer).
- `INTELLICAT_NO_RECORD_RETRY_HOURS`: how long "Intellicat has no record of this paper" stands
  before the paper is looked up again, if it is asked about again (default 48).
- `INTELLICAT_LOOKUP_TIMEOUT`, `INTELLICAT_BRIEF_TIMEOUT`: the most time, in seconds, looking up
  one paper's record and building the brief may take (defaults 60 and 30); past it, the paper's
  evidence comes without a note, or the answer without a brief, and the lookup finishes in the
  background for the next pass.
- `OPENALEX_API_KEY`, `OPENALEX_MAILTO`: shared with PaperQA's own OpenAlex client.

The configuration is read anew on every call, so a change to the environment takes effect at
once (and tests can set it with `monkeypatch.setenv`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["DEFAULT_BASE_URL", "IntellicatConfig", "get_config"]

DEFAULT_BASE_URL = "https://app.intellicat.ai"
DEFAULT_GROUPING = "lineage"
_TRUE = {"1", "true", "yes", "on"}


def _number(value: str | None, name: str) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {value!r}") from None


def _fraction(value: str | None, default: float) -> float:
    v = _number(value, "INTELLICAT_REVIEW_RELAY")
    if v is None:
        return default
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"INTELLICAT_REVIEW_RELAY must be between 0 and 1, got {v}")
    return v


def _positive(value: str | None, default: float, name: str) -> float:
    v = _number(value, name)
    if v is None:
        return default
    if v <= 0:
        raise ValueError(f"{name} must be positive, got {v}")
    return v


# Intellicat records may be cached for at most 30 days; after that they must be fetched again
# before they are used in inference.
MAX_CACHE_DAYS = 30.0


def _cache_days(value: str | None) -> float:
    v = _number(value, "INTELLICAT_CACHE_DAYS")
    if v is None:
        return MAX_CACHE_DAYS
    if not 0 <= v <= MAX_CACHE_DAYS:
        raise ValueError(
            f"INTELLICAT_CACHE_DAYS must be between 0 and {MAX_CACHE_DAYS:g}"
            f" (records may be cached for at most {MAX_CACHE_DAYS:g} days), got {v:g}"
        )
    return v


def _hours(value: str | None, default: float, name: str) -> float:
    v = _number(value, name)
    if v is None:
        return default
    if v < 0:
        raise ValueError(f"{name} must not be negative, got {v:g}")
    return v


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "paperqa-intellicat"


@dataclass(frozen=True)
class IntellicatConfig:
    api_key: str | None = None
    base_url: str = DEFAULT_BASE_URL
    cache_dir: Path = field(default_factory=_default_cache_dir)
    openalex_references: bool = False
    grouping: str = DEFAULT_GROUPING
    review_relay: float = 1.0  # how much a review passes on of what it cites, 0 to 1
    max_requests_per_second: float = 50.0  # batch requests, per event loop
    max_concurrent_requests: int = 50
    openalex_api_key: str | None = None
    openalex_mailto: str | None = None
    cache_days: float = (
        MAX_CACHE_DAYS  # a cached record older than this is fetched again
    )
    no_record_retry_hours: float = (
        48.0  # "no record" stands this long, then is asked again
    )
    lookup_timeout: float = 60.0  # seconds one paper's record may take to look up
    brief_timeout: float = 30.0  # seconds the brief may add to one answer

    @property
    def caching(self) -> bool:
        """Whether records are kept at all (INTELLICAT_CACHE_DAYS above 0)."""
        return self.cache_days > 0

    @property
    def active(self) -> bool:
        """Whether the adapter can call Intellicat at all."""
        return bool(self.api_key)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> IntellicatConfig:
        env = os.environ if environ is None else environ
        return cls(
            api_key=env.get("INTELLICAT_API_KEY") or None,
            base_url=(env.get("INTELLICAT_API_BASE_URL") or DEFAULT_BASE_URL).rstrip(
                "/"
            ),
            cache_dir=(
                Path(env["INTELLICAT_CACHE_DIR"]).expanduser()
                if env.get("INTELLICAT_CACHE_DIR")
                else _default_cache_dir()
            ),
            openalex_references=env.get("INTELLICAT_OPENALEX_REFERENCES", "").lower()
            in _TRUE,
            grouping=env.get("INTELLICAT_GROUPING") or DEFAULT_GROUPING,
            review_relay=_fraction(env.get("INTELLICAT_REVIEW_RELAY"), 1.0),
            max_requests_per_second=_positive(
                env.get("INTELLICAT_MAX_RPS"), 50.0, "INTELLICAT_MAX_RPS"
            ),
            max_concurrent_requests=int(
                _positive(
                    env.get("INTELLICAT_MAX_CONCURRENT"),
                    50,
                    "INTELLICAT_MAX_CONCURRENT",
                )
            ),
            openalex_api_key=env.get("OPENALEX_API_KEY") or None,
            openalex_mailto=env.get("OPENALEX_MAILTO") or None,
            cache_days=_cache_days(env.get("INTELLICAT_CACHE_DAYS")),
            no_record_retry_hours=_hours(
                env.get("INTELLICAT_NO_RECORD_RETRY_HOURS"),
                48.0,
                "INTELLICAT_NO_RECORD_RETRY_HOURS",
            ),
            lookup_timeout=_positive(
                env.get("INTELLICAT_LOOKUP_TIMEOUT"), 60.0, "INTELLICAT_LOOKUP_TIMEOUT"
            ),
            brief_timeout=_positive(
                env.get("INTELLICAT_BRIEF_TIMEOUT"), 30.0, "INTELLICAT_BRIEF_TIMEOUT"
            ),
        )

    def __repr__(self) -> str:  # never show keys
        hidden = {"api_key", "openalex_api_key"}
        shown = ", ".join(
            f"{k}={'<set>' if k in hidden and v else v!r}"
            for k, v in self.__dict__.items()
        )
        return f"IntellicatConfig({shown})"


def get_config() -> IntellicatConfig:
    return IntellicatConfig.from_env()
