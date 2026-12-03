# pylint: disable=redefined-outer-name  # pytest fixtures; sibling test modules
"""Shared fixtures. All records here are synthetic: no real Intellicat data is used in tests."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Self

import pytest

from paperqa_intellicat import dossier as dossier_module
from paperqa_intellicat import identity, openalex

# --- synthetic API records --------------------------------------------------------------------


def notice(
    kind: str = "retraction", reasons: Sequence[str] = (), date: str = "2024-06-01"
) -> dict[str, Any]:
    """A documented finding: a public notice with its stated reasons."""
    return {
        "code": "data_reliability",
        "grade": "documented",
        "label": kind.replace("_", " ").title(),
        "caveat": {"mode": None, "marker": None},
        "record": {"type": kind, "date": date, "stated_reasons": list(reasons)},
    }


def finding(
    code: str = "data_concern",
    mode: str | None = None,
    grade: str = "assessed",
    label: str = "Potential image manipulation",
) -> dict[str, Any]:
    """An assessment or automated screen."""
    return {
        "code": code,
        "grade": grade,
        "label": label,
        "caveat": {"mode": mode, "marker": None},
        "signals": [],
    }


def record(
    doi: str,
    *,
    cci: float | None = None,
    nri: float | None = None,
    retracted: bool = False,
    retraction_date: str | None = None,
    notice_doi: str | None = None,
    findings: Sequence[dict[str, Any]] = (),
    flagged: Sequence[str] = (),
    review_similarity: float | None = None,
    topi: float | None = None,
    dori: float | None = None,
    author: str = "Ada Smith",
    year: int = 2010,
    title: str | None = None,
    venue: str = "Journal of Tests",
) -> dict[str, Any]:
    """One work's evidence record, shaped like /api/v1/score/batch with metadata."""
    return {
        "doi": doi,
        "title": title or f"A study {doi}",
        "publication_date": f"{year}-03-01",
        "authors": [{"author_name": author}, {"author_name": "Last Author"}],
        "source": {"source_display_name": venue},
        "cci": cci,
        "nri": nri,
        "topi": topi,
        "dori": dori,
        "is_retracted": retracted,
        "retraction_date": retraction_date,
        "retraction_notice_doi": notice_doi,
        "review_similarity": review_similarity,
        "integrity": {
            "data_version": "test",
            "findings": list(findings),
            "flagged_references": {
                "total": len(flagged),
                "items": [{"doi": d} for d in flagged],
            },
            "flagged_citations": {"total": 0, "items": []},
        },
    }


class FakeScoreClient:
    """Stands in for IntellicatClient: serves records from a dict and counts requests."""

    def __init__(self, records: Sequence[dict[str, Any]]):
        self.records = {r["doi"].lower(): r for r in records}
        self.requests: list[list[str]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def score(self, dois: list[str]) -> dict[str, dict[str, Any]]:
        self.requests.append(list(dois))
        return {
            d.lower(): self.records[d.lower()]
            for d in dois
            if d.lower() in self.records
        }


# --- fixtures ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Every test gets its own cache directory, a clean environment and empty memory caches."""
    import os

    for var in [v for v in os.environ if v.startswith("INTELLICAT_")] + [
        "OPENALEX_API_KEY",
        "OPENALEX_MAILTO",
    ]:
        monkeypatch.delenv(var, raising=False)
    cache = tmp_path / "cache"
    monkeypatch.setenv("INTELLICAT_CACHE_DIR", str(cache))
    # Nothing a test does can reach a real service: a client the fixtures missed fails fast.
    monkeypatch.setenv("INTELLICAT_API_BASE_URL", "https://intellicat.invalid")
    monkeypatch.setattr(openalex, "BASE_URL", "https://openalex.invalid")
    # PaperQA's own home (indexes, settings presets): never the user's ~/.pqa.
    monkeypatch.setenv("PQA_HOME", str(tmp_path / "pqa_home"))
    dossier_module.clear_memory_cache()
    openalex.clear_memory_cache()
    identity.clear_memory_cache()

    async def no_openalex_record(doi: str, **_: Any) -> str | None:
        return None  # the title check falls back to Intellicat's; tests set OpenAlex's

    monkeypatch.setattr(openalex, "title_of", no_openalex_record)
    yield cache
    dossier_module.clear_memory_cache()
    openalex.clear_memory_cache()
    identity.clear_memory_cache()


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("INTELLICAT_API_KEY", "test-key")
    return "test-key"


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, api_key: str):
    """serve(records) makes every Intellicat client in the package serve those records."""

    def install(records: Sequence[dict[str, Any]]) -> FakeScoreClient:
        fake = FakeScoreClient(records)
        monkeypatch.setattr(dossier_module, "IntellicatClient", lambda *_, **__: fake)
        return fake

    return install
