# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
"""Failure paths: what PaperQA sees when Intellicat is down, slow, or answers oddly.

These go through the real HTTP client (`IntellicatClient`) with an `httpx.MockTransport`, so no
request leaves the machine.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import notice, record
from paperqa import Docs
from paperqa.types import Doc, Text

from paperqa_intellicat import cli
from paperqa_intellicat import dossier as dossier_module
from paperqa_intellicat.annotate import annotate_docs
from paperqa_intellicat.dossier import (
    IntellicatClient,
    IntellicatError,
    build_dossier,
    get_dossier,
)
from paperqa_intellicat.field import field_of

pytestmark = pytest.mark.offline

Handler = Callable[[httpx.Request], httpx.Response]


def results(records: Sequence[dict[str, Any]], asked: Sequence[str]) -> dict[str, Any]:
    by_doi = {r["doi"]: r for r in records}
    return {
        "results": [
            {"hit": d in by_doi, "normalized_doi": d, "evidence": by_doi.get(d)}
            for d in asked
        ]
    }


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch, api_key: str):
    """wire(handler): every Intellicat client sends its requests to `handler`, without retries."""
    seen: list[httpx.Request] = []

    def install(handler: Handler) -> list[httpx.Request]:
        def recording(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        transport = httpx.MockTransport(recording)
        monkeypatch.setattr(
            dossier_module,
            "IntellicatClient",
            lambda key, **kw: IntellicatClient(key, transport=transport, **kw),
        )
        monkeypatch.setattr(dossier_module, "RETRIES", 1)
        return seen

    return install


def serving(records: Sequence[dict[str, Any]]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=results(records, json.loads(request.content)["dois"])
        )

    return handler


def docs_with_paper() -> Docs:
    docs = Docs()
    doc = Doc(docname="Paper2020", citation="Paper et al. 2020.", dockey="md5-paper")
    docs.docs[doc.dockey] = doc
    docs.texts.append(Text(text="A study. doi: 10.5555/paper.", name="p1", doc=doc))
    return docs


def unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def status(code: int) -> Handler:
    return lambda _request: httpx.Response(code, json={"detail": "no"})


def body(content: bytes) -> Handler:
    return lambda _request: httpx.Response(200, content=content)


# --- a failed lookup never breaks a question ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [
        unreachable,
        status(401),
        status(500),
        body(b"<html>not json</html>"),
        body(b"{}"),
        body(b'{"results": "nope"}'),
    ],
    ids=["unreachable", "401", "500", "not-json", "no-results", "results-not-a-list"],
)
async def test_citations_stay_plain_when_intellicat_fails(
    wire, handler: Handler, caplog: pytest.LogCaptureFixture
) -> None:
    wire(handler)
    docs = docs_with_paper()
    with caplog.at_level(logging.WARNING):
        assert await annotate_docs(docs) == 0
    assert docs.docs["md5-paper"].citation == "Paper et al. 2020."
    assert "no note for Paper2020" in caplog.text


@pytest.mark.asyncio
async def test_a_paper_that_failed_is_looked_up_again_next_time(wire) -> None:
    wire(unreachable)
    docs = docs_with_paper()
    await annotate_docs(docs)
    paper = record("10.5555/paper", cci=40, flagged=["10.5555/bad"])
    bad = record("10.5555/bad", retracted=True)
    wire(serving([paper, bad]))
    assert await annotate_docs(docs) == 1  # nothing stored the failure


@pytest.mark.asyncio
async def test_annotates_through_the_real_client(wire) -> None:
    paper = record("10.5555/paper", cci=40, flagged=["10.5555/bad"])
    bad = record(
        "10.5555/bad",
        retracted=True,
        findings=[notice(reasons=["Falsification/Fabrication of Data"])],
    )
    seen = wire(serving([paper, bad]))
    docs = docs_with_paper()
    assert await annotate_docs(docs) == 1
    assert "credibility record for THIS paper" in docs.docs["md5-paper"].citation
    # Only DOIs leave the machine, with the key in a header.
    for request in seen:
        assert request.url.path == "/api/v1/score/batch"
        assert set(json.loads(request.content)) == {"dois", "metadata"}
        assert request.headers["X-API-Key"] == "test-key"


# --- malformed records -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_odd_records_are_skipped_not_fatal(wire) -> None:
    paper = record("10.5555/paper", cci=40)
    paper["integrity"]["flagged_references"]["items"] = [
        {"title": "no doi"},
        {"doi": None},
    ]
    del paper["integrity"]["findings"]
    seen = wire(
        lambda _request: httpx.Response(
            200,
            json={
                "results": [
                    {"hit": True, "normalized_doi": "10.5555/paper", "evidence": paper},
                    "not a dict",
                    {"hit": True, "normalized_doi": None},
                    {
                        "hit": True,
                        "normalized_doi": "10.5555/x",
                        "evidence": "not a dict",
                    },
                ]
            },
        )
    )
    async with dossier_module.IntellicatClient("k") as client:
        d = await build_dossier(client, "10.5555/paper")
    assert d.found
    assert d.direct == []
    assert seen


@pytest.mark.asyncio
async def test_unreadable_response_raises_a_clear_error(wire) -> None:
    wire(body(b"{}"))
    with pytest.raises(IntellicatError):
        await get_dossier("10.5555/paper")


# --- cache: corruption, expiry, privacy, event loops -------------------------------------------


@pytest.mark.asyncio
async def test_corrupt_cache_and_registry_are_rebuilt(wire, isolated: Path) -> None:
    wire(serving([record("10.5555/paper", cci=40)]))
    isolated.mkdir(parents=True)
    (isolated / "dockeys.json").write_text("{ not json")
    (isolated / "10.5555_paper.json").write_text("{ not json")
    await annotate_docs(docs_with_paper())
    assert json.loads((isolated / "dockeys.json").read_text())
    assert json.loads((isolated / "10.5555_paper.json").read_text())["found"] is True


@pytest.mark.asyncio
async def test_cache_expires_and_follows_the_data_version(
    wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = wire(serving([record("10.5555/paper", cci=40)]))
    await get_dossier("10.5555/paper")
    n = len(seen)
    await get_dossier("10.5555/paper")
    assert len(seen) == n  # cached
    await get_dossier("10.5555/paper", data_version="test")
    assert len(seen) == n  # same data version
    await get_dossier("10.5555/paper", data_version="newer")
    assert len(seen) > n  # newer data: rebuilt
    n = len(seen)
    monkeypatch.setenv("INTELLICAT_CACHE_DAYS", "0")
    await get_dossier("10.5555/paper")
    assert len(seen) > n  # expired


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
async def test_cache_files_are_private(wire, isolated: Path) -> None:
    wire(serving([record("10.5555/paper", cci=40)]))
    await get_dossier("10.5555/paper")
    mode = stat.S_IMODE((isolated / "10.5555_paper.json").stat().st_mode)
    assert mode == 0o600
    assert stat.S_IMODE(isolated.stat().st_mode) == 0o700


def test_works_across_event_loops(wire) -> None:
    """Locks and limiters belong to one loop: separate asyncio.run calls must not share them."""
    wire(serving([record("10.5555/paper", cci=40), record("10.5555/other", cci=40)]))

    async def both() -> None:
        dossier_module.clear_memory_cache()
        await asyncio.gather(get_dossier("10.5555/paper"), get_dossier("10.5555/paper"))

    asyncio.run(both())
    asyncio.run(both())  # raised "bound to a different event loop" before


# --- the field and the command line ------------------------------------------------------------


@pytest.mark.asyncio
async def test_field_reports_papers_it_could_not_fetch(wire) -> None:
    wire(unreachable)
    rep = await field_of(["10.5555/a", "10.5555/b"])
    assert rep.papers == 2
    assert rep.failed == ["10.5555/a", "10.5555/b"]


def test_cli_field_fails_when_nothing_could_be_fetched(
    wire, capsys: pytest.CaptureFixture[str]
) -> None:
    wire(unreachable)
    assert cli.main(["field", "10.5555/a"]) == 1
    assert "Could not fetch 1 of 1 papers" in capsys.readouterr().err


def test_cli_dossier_reports_failure_without_a_traceback(
    wire, capsys: pytest.CaptureFixture[str]
) -> None:
    wire(status(401))
    assert cli.main(["dossier", "10.5555/a"]) == 1
    assert "HTTP 401" in capsys.readouterr().err


# --- the OpenAlex key stays out of logs --------------------------------------------------------


def test_openalex_key_is_redacted_from_httpx_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from paperqa_intellicat import openalex  # noqa: F401  # installs the filter

    with caplog.at_level(logging.INFO, logger="httpx"):
        logging.getLogger("httpx").info(
            'HTTP Request: %s %s "%s"',
            "GET",
            "https://api.openalex.org/works?filter=doi:x&api_key=SECRET123&mailto=a",
            "HTTP/1.1 200 OK",
        )
    assert "SECRET123" not in caplog.text
    assert "api_key=<redacted>" in caplog.text


def test_a_plain_http_base_url_is_warned_about_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        IntellicatClient("k", base_url="http://proxy.example")
        IntellicatClient("k", base_url="http://proxy.example")
        IntellicatClient("k", base_url="http://localhost:8000")
        IntellicatClient("k", base_url="https://app.intellicat.ai")
    assert caplog.text.count("plain http") == 1


@pytest.mark.asyncio
async def test_a_paper_intellicat_does_not_know_is_identified_once(wire) -> None:
    seen = wire(serving([]))
    docs = docs_with_paper()
    await annotate_docs(docs)
    asked = len(seen)
    assert asked == 1
    await annotate_docs(docs)  # the next evidence step: "no record" is remembered
    assert len(seen) == asked


@pytest.mark.asyncio
async def test_a_new_data_version_rebuilds_cached_dossiers(wire) -> None:
    old = record("10.5555/paper", cci=40)
    wire(serving([old]))
    assert (await get_dossier("10.5555/paper")).data_version == "test"
    new = record("10.5555/other", cci=100)
    new["integrity"]["data_version"] = "next"
    seen = wire(
        serving(
            [new, {**old, "integrity": {**old["integrity"], "data_version": "next"}}]
        )
    )
    await get_dossier("10.5555/other")  # any response from the new version
    before = len(seen)
    d = await get_dossier("10.5555/paper")
    assert len(seen) > before
    assert d.data_version == "next"
