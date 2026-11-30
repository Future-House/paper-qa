# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
"""Records may be used for at most 30 days after they were fetched; then they are fetched again.

Covers the cache period itself and the dossier cache. Nothing else holds Intellicat data:
notes are looked up per question (test_annotate.py), and the DOI registry holds identifiers.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import record

from paperqa_intellicat import dossier as dossier_module
from paperqa_intellicat.cache import expired
from paperqa_intellicat.config import MAX_CACHE_DAYS, IntellicatConfig
from paperqa_intellicat.dossier import (
    IntellicatClient,
    get_dossier,
)

pytestmark = pytest.mark.offline


def ago(**delta: float) -> str:
    return (datetime.now(UTC) - timedelta(**delta)).isoformat(timespec="seconds")


# --- the cache period --------------------------------------------------------------------------


def test_the_cache_period_is_at_most_30_days() -> None:
    assert MAX_CACHE_DAYS == 30
    assert IntellicatConfig.from_env({}).cache_days == 30
    assert IntellicatConfig.from_env({"INTELLICAT_CACHE_DAYS": "7"}).cache_days == 7
    assert IntellicatConfig.from_env({"INTELLICAT_CACHE_DAYS": "0"}).cache_days == 0
    with pytest.raises(ValueError, match="at most 30 days"):
        IntellicatConfig.from_env({"INTELLICAT_CACHE_DAYS": "31"})
    with pytest.raises(ValueError, match="between 0 and 30"):
        IntellicatConfig.from_env({"INTELLICAT_CACHE_DAYS": "-1"})


def test_records_expire_30_days_after_they_were_fetched() -> None:
    assert not expired(ago(days=29, hours=23))
    assert expired(ago(days=30, seconds=1))
    assert expired(ago(days=30))  # 30 days to the second is already too old
    assert not expired(
        datetime.now(UTC).date().isoformat()
    )  # a bare date: counted from 00:00
    assert expired(None)
    assert expired("not a time")


# --- the dossier cache --------------------------------------------------------------------------


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch, api_key: str) -> list[httpx.Request]:
    """Every Intellicat client serves one synthetic paper; the requests made are recorded."""
    seen: list[httpx.Request] = []
    paper = record("10.5555/paper", cci=40)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        asked = json.loads(request.content)["dois"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"hit": d == paper["doi"], "normalized_doi": d, "evidence": paper}
                    for d in asked
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        dossier_module,
        "IntellicatClient",
        lambda key, **kw: IntellicatClient(key, transport=transport, **kw),
    )
    return seen


def _age_cached_dossier(isolated: Path, when: str) -> None:
    path = isolated / "10.5555_paper.json"
    data = json.loads(path.read_text())
    data["retrieved"] = when
    path.write_text(json.dumps(data))
    dossier_module.clear_memory_cache()


@pytest.mark.asyncio
async def test_a_dossier_is_reused_within_30_days_and_fetched_again_after(
    requests: list[httpx.Request], isolated: Path
) -> None:
    first = await get_dossier("10.5555/paper")
    assert first is not None
    assert first.retrieved
    assert (
        datetime.fromisoformat(first.retrieved).tzinfo is not None
    )  # a time, not a date
    n = len(requests)

    _age_cached_dossier(isolated, ago(days=29))
    await get_dossier("10.5555/paper")
    assert len(requests) == n  # within 30 days: cache hit

    _age_cached_dossier(isolated, ago(days=30, minutes=1))
    again = await get_dossier("10.5555/paper")
    assert len(requests) > n  # past 30 days: fetched again
    assert again is not None
    assert not expired(again.retrieved)
    stored = json.loads((isolated / "10.5555_paper.json").read_text())
    assert (
        stored["retrieved"] == again.retrieved
    )  # the refetched record is what is cached


@pytest.mark.asyncio
async def test_a_dossier_held_in_memory_expires_too(
    requests: list[httpx.Request], isolated: Path
) -> None:
    d = await get_dossier("10.5555/paper")
    assert d is not None
    n = len(requests)
    # Time passes for the copy in memory and the one on disk alike.
    stale = ago(days=31)
    path = isolated / "10.5555_paper.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"retrieved": stale}))
    dossier_module._memo["10.5555/paper"].retrieved = stale
    await get_dossier("10.5555/paper")
    assert len(requests) > n
