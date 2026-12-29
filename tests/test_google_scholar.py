from __future__ import annotations

import asyncio
import gzip
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import vcr

from paperqa.clients import (
    CrossrefProvider,
    DocMetadataClient,
    GoogleScholarProvider,
    google_scholar,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

TITLE = "A practical study of periodic crystals"
SENTINEL_KEY = "SENTINEL_SERP_KEY_99"


@pytest.fixture(autouse=True)
def _set_serpapi_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", SENTINEL_KEY)


def _scholar_client(payload: dict[str, Any], status: int = 200) -> httpx.AsyncClient:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.copy_with(query=None) == httpx.URL(
            "https://serpapi.com/search.json"
        )
        assert dict(request.url.params) == {
            "api_key": SENTINEL_KEY,
            "engine": "google_scholar",
            "q": TITLE,
            "hl": "en",
            "num": "2",
        }
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


async def test_title_match_and_metadata() -> None:
    paper = {
        "title": TITLE.upper(),
        "link": "https://journal.example/periodic-crystals",
        "publication_info": {
            "summary": "J Smith, A Lee - Journal of Materials, 2017 - journal.example",
            "authors": [{"name": "Jane Smith"}, {"name": "Alex Lee"}],
        },
        "inline_links": {"cited_by": {"total": 12345}},
        "resources": [
            {"file_format": "HTML", "link": "https://journal.example/full"},
            {"file_format": "PDF", "link": "https://journal.example/download"},
            {"file_format": "PDF", "link": "https://archive.example/copy.pdf"},
        ],
    }
    async with _scholar_client(
        {"organic_results": [{"title": "Unrelated"}, paper]}
    ) as client:
        metadata = DocMetadataClient(
            client, metadata_clients=[GoogleScholarProvider(num=2)]
        )
        details = await metadata.query(title=TITLE)
    assert details is not None
    assert details.title == paper["title"]
    assert details.authors == ["Jane Smith", "Alex Lee"]
    assert details.year == 2017
    assert details.publication_date == datetime(2017, 1, 1, tzinfo=UTC)
    assert details.citation_count == 12345
    assert details.url == "https://journal.example/periodic-crystals"
    assert details.pdf_url == "https://journal.example/download"
    assert details.source_quality is None
    assert details.other["client_source"] == ["google_scholar"]

    async with _scholar_client({"organic_results": [paper]}) as client:
        metadata = DocMetadataClient(
            client, metadata_clients=[GoogleScholarProvider(num=2)]
        )
        minimal = await metadata.query(title=TITLE, fields=["title", "doi"])
    assert minimal is not None
    assert minimal.title == paper["title"]
    assert minimal.authors is None
    assert minimal.year is None
    assert minimal.publication_date is None
    assert minimal.citation_count is None
    assert minimal.url is None
    assert minimal.pdf_url is None


@pytest.mark.parametrize("has_structured_authors", [False, True])
async def test_title_and_author_match(has_structured_authors: bool) -> None:
    publication: dict[str, Any] = {"summary": "A Lee, J Smith… - 2017 - example.org"}
    if has_structured_authors:
        publication["authors"] = [{"name": "Alex Lee"}]
    papers = [
        {
            "title": TITLE,
            "publication_info": {"summary": "Joy Smith - 2020 - example.org"},
        },
        {
            "title": f"{TITLE}: an update",
            "publication_info": publication,
        },
    ]
    async with _scholar_client({"organic_results": papers}) as client:
        provider = GoogleScholarProvider(num=2)
        query = {"client": client, "title": TITLE, "authors": ["Jane Smith"]}
        details = await provider.query(query | {"title_similarity_threshold": 0.5})
        assert details is not None
        assert details.title == papers[1]["title"]
        assert details.authors == (
            ["Alex Lee"] if has_structured_authors else ["A Lee", "J Smith"]
        )
        assert await provider.query(query) is None


async def test_missing_key_skips_in_multi_provider_query(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SERPAPI_API_KEY")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.crossref.org"
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "message": {"items": [{"title": [TITLE], "DOI": "10.1234/crystals"}]},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        metadata = DocMetadataClient(
            client, metadata_clients=[GoogleScholarProvider, CrossrefProvider]
        )
        with caplog.at_level(logging.DEBUG, logger="paperqa.clients.google_scholar"):
            details = await metadata.query(title=TITLE, fields=["doi"])
    assert details is not None
    assert details.doi == "10.1234/crystals"
    assert "skipping Google Scholar" in caplog.text


async def test_doi_query_is_skipped() -> None:
    async with _scholar_client({}) as client:
        details = await GoogleScholarProvider(num=2).query({
            "client": client,
            "doi": "10.1234/crystals",
        })
    assert details is None


@pytest.mark.parametrize(
    "payload",
    [
        {"search_metadata": {"status": "Success"}, "organic_results": []},
        {
            "search_metadata": {"status": "Success"},
            "search_information": {"organic_results_state": "Fully empty"},
            "error": "No matches.",
        },
        {"error": "Google Scholar hasn't returned any results for this query."},
    ],
)
async def test_empty_results(
    payload: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    async with _scholar_client(payload) as client:
        details = await GoogleScholarProvider(num=2).query(
            {"client": client, "title": TITLE}
        )
    assert details is None
    assert not caplog.records


async def test_200_search_error_is_logged_safely(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _scholar_client({
        "search_metadata": {"status": "Error"},
        "error": f"Invalid key {SENTINEL_KEY}",
    }) as client:
        with caplog.at_level(logging.DEBUG):
            details = await GoogleScholarProvider(num=2).query({
                "client": client,
                "title": TITLE,
            })
    assert details is None
    assert (
        google_scholar.__name__,
        logging.WARNING,
        "Google Scholar search failed.",
    ) in caplog.record_tuples
    assert SENTINEL_KEY not in caplog.text


async def test_corrected_spelling_results_are_used() -> None:
    async with _scholar_client({
        "search_metadata": {"status": "Success"},
        "search_information": {
            "organic_results_state": "Empty showing fixed spelling results"
        },
        "error": "Google Scholar hasn't returned any results for this query.",
        "organic_results": [{"title": TITLE}],
    }) as client:
        details = await GoogleScholarProvider(num=2).query(
            {"client": client, "title": TITLE}
        )
    assert details is not None
    assert details.title == TITLE


async def test_recorded_request_and_response_do_not_leak_key(
    tmp_path: Path,
    vcr_config: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def respond(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.readuntil(b"\r\n\r\n")
        body = gzip.compress(f'{{"error": "Invalid key: {SENTINEL_KEY}"}}'.encode())
        writer.write(
            b"HTTP/1.1 401 Unauthorized\r\nContent-Encoding: gzip\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    path = tmp_path / "google_scholar.yaml"
    server = await asyncio.start_server(respond, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            google_scholar, "GOOGLE_SCHOLAR_URL", f"http://127.0.0.1:{port}/search.json"
        )
        config = vcr_config | {"record_mode": "all"}
        with (
            vcr.VCR().use_cassette(str(path), **config),
            caplog.at_level(logging.DEBUG),
        ):
            async with httpx.AsyncClient(trust_env=False) as client:
                details = await GoogleScholarProvider(num=2).query({
                    "client": client,
                    "title": TITLE,
                })
    assert details is None
    cassette = path.read_text()
    assert "Invalid key:" in cassette
    assert SENTINEL_KEY not in cassette
    assert SENTINEL_KEY not in caplog.text
    assert "\\x1f\\x8b" not in caplog.text

    config["record_mode"] = "none"
    with vcr.VCR().use_cassette(str(path), **config), caplog.at_level(logging.DEBUG):
        async with httpx.AsyncClient(trust_env=False) as client:
            missing = await GoogleScholarProvider(num=2).query({
                "client": client,
                "title": "An unrecorded title",
            })
    assert missing is None
    assert "credential details omitted" in caplog.text
    assert SENTINEL_KEY not in caplog.text


async def test_http_401_does_not_leak_key(caplog: pytest.LogCaptureFixture) -> None:
    async with _scholar_client(
        {"error": f"Invalid API key: {SENTINEL_KEY}"}, 401
    ) as client:
        with caplog.at_level(logging.DEBUG, logger="httpx"):
            details = await GoogleScholarProvider(num=2).query({
                "client": client,
                "title": TITLE,
            })
    assert details is None
    assert "HTTP 401" in caplog.text
    assert "api_key=[redacted]" in caplog.text
    assert SENTINEL_KEY not in caplog.text


async def test_transport_error_does_not_leak_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"Failed to connect to {request.url}", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        details = await GoogleScholarProvider(num=2).query(
            {"client": client, "title": TITLE}
        )
    assert details is None
    assert "Google Scholar request failed." in caplog.text
    assert SENTINEL_KEY not in caplog.text
