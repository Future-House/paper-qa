from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, TypeAlias

import httpx
import pytest

from paperqa.clients import ALL_CLIENTS, DocMetadataClient
from paperqa.clients.client_models import (
    DOIOrTitleBasedProvider,
    DOIQuery,
    TitleAuthorQuery,
)
from paperqa.clients.searchapi import ScholarResult, SearchApiScholarProvider
from paperqa.types import DocDetails

pytestmark = pytest.mark.offline

# Either a JSON payload or a function that makes the response
Respond: TypeAlias = (
    dict[str, Any]
    | Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]]
)

API_KEY = "test-searchapi-key"
IMAGE = "data:image/png;base64,iVBORw0KGgo="
TITLE = (
    "Creating Large Language Model Applications Utilizing LangChain:"
    " A Primer on Developing LLM Apps Fast"
)
# From https://www.searchapi.io/docs/google-scholar, plus images and citations
LANGCHAIN_RESULT: dict[str, Any] = {
    "position": 1,
    "title": TITLE,
    "data_cid": "QXV-Nxym8hQJ",
    "link": "https://as-proceeding.com/index.php/icaens/article/view/1127",
    "publication": (
        "O Topsakal, TC Akinci\xa0- International Conference on Applied\xa0…,"
        " 2023\xa0- as-proceeding.com"
    ),
    "snippet": "… LangChain has been widely recognized in the AI community …",
    "favicon": IMAGE,
    "thumbnail": IMAGE,
    "inline_links": {"cited_by": {"total": 412, "cites_id": "1"}},
    "resource": {
        "name": "as-proceeding.com",
        "format": "PDF",
        "link": "https://as-proceeding.com/index.php/icaens/article/download/1127/1062",
    },
    "authors": [
        {"name": "O Topsakal", "id": "ukpd7PsAAAAJ"},
        {"name": "TC Akinci"},
    ],
}


def make_result(
    title: str = TITLE,
    summary: str = "O Topsakal, TC Akinci - Applied Computing, 2023 - as-proceeding.com",
    **fields: Any,
) -> dict[str, Any]:
    names = summary.partition(" - ")[0].split(", ")
    return {
        "title": title,
        "link": "https://example.com/paper",
        "publication": summary,
        "authors": [{"name": name} for name in names],
    } | fields


def make_payload(*results: Any) -> dict[str, Any]:
    return {
        "search_metadata": {"status": "Success"},
        "organic_results": list(results),
    }


def make_http_client(respond: Respond) -> httpx.AsyncClient:
    if isinstance(respond, dict):
        payload = respond
        return make_http_client(lambda _: httpx.Response(200, json=payload))
    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


async def query_scholar(respond: Respond, **query: Any) -> DocDetails | None:
    async with make_http_client(respond) as http_client:
        client = DocMetadataClient(
            http_client, metadata_clients=[SearchApiScholarProvider]
        )
        return await client.query(**query)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCHAPI_API_KEY", API_KEY)


@pytest.mark.asyncio
async def test_title_search() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=make_payload(LANGCHAIN_RESULT))

    details = await query_scholar(respond, title=TITLE, authors=["Oguzhan Topsakal"])

    (request,) = requests
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == "https://www.searchapi.io/api/v1/search"
    assert dict(request.url.params) == {"engine": "google_scholar", "q": TITLE}
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"

    assert details
    assert details.title == TITLE
    assert details.authors == ["O Topsakal", "TC Akinci"]
    assert details.year == 2023
    assert details.citation_count == 412
    assert details.url == LANGCHAIN_RESULT["link"]
    assert details.pdf_url == LANGCHAIN_RESULT["resource"]["link"]
    assert details.journal is None, "Shortened venues shouldn't be used"
    assert details.doi is None
    assert details.other["client_source"] == ["searchapi"]
    assert details.citation.startswith(
        f"O Topsakal and TC Akinci. {TITLE.capitalize()}"
    )
    assert "base64" not in details.model_dump_json()


@pytest.mark.parametrize(
    ("summary", "authors", "journal", "year"),
    [
        pytest.param(
            "Y LeCun, Y Bengio, G Hinton - nature, 2015 - nature.com",
            ["Y LeCun", "Y Bengio", "G Hinton"],
            "nature",
            2015,
            id="complete",
        ),
        pytest.param(
            "YK Dwivedi, N Kshetri, L Hughes, EL Slade… - International Journal of …,"
            " 2023 - Elsevier",
            None,
            None,
            2023,
            id="shortened",
        ),
        pytest.param(
            "CM Bishop - 2006 - books.google.com",
            ["CM Bishop"],
            None,
            2006,
            id="no-venue",
        ),
        pytest.param(
            "J Smith - Annals of Tests, Part B, 1998 - example.com",
            ["J Smith"],
            "Annals of Tests, Part B",
            1998,
            id="comma-in-venue",
        ),
        pytest.param("J Smith - example.com", ["J Smith"], None, None, id="no-year"),
    ],
)
def test_publication_summary(
    summary: str, authors: list[str] | None, journal: str | None, year: int | None
) -> None:
    result = ScholarResult.model_validate(make_result(summary=summary))
    details = result.to_doc_details()
    assert details.authors == authors
    assert details.journal == journal
    assert details.year == year


@pytest.mark.parametrize(
    ("names", "is_complete"),
    [
        (["A Vaswani", "N Shazeer"], False),
        (["A Vaswani", "N Shazeer", "N Parmar", "J Uszkoreit"], True),
        (["A Vaswani", "N Shazeer", "N Parmar", "J Uszkoreit…"], False),
    ],
)
def test_authors_beyond_a_shortened_summary(
    names: list[str], is_complete: bool
) -> None:
    result = ScholarResult.model_validate(
        make_result(
            summary="A Vaswani, N Shazeer… - Advances in neural …, 2017 - nips.cc",
            authors=[{"name": name} for name in names],
        )
    )
    assert result.to_doc_details().authors == (names if is_complete else None)


LECUN = make_result(
    "Deep learning", "Y LeCun, Y Bengio, G Hinton - nature, 2015 - nature.com"
)
GOODFELLOW = make_result(
    "Deep learning", "I Goodfellow, Y Bengio, A Courville - 2016 - deeplearning.org"
)


@pytest.mark.parametrize(
    ("results", "query"),
    [
        pytest.param(
            [make_result("A Survey of LangChain")],
            {"title": TITLE, "authors": ["Oguzhan Topsakal"]},
            id="other-title",
        ),
        pytest.param(
            [make_result()],
            {"title": TITLE, "authors": ["Yann LeCun"]},
            id="other-authors",
        ),
        pytest.param(
            [make_result(summary="J Thomas, B Lee - 2020 - example.com")],
            {"title": TITLE, "authors": ["Thomas Smith", "Jones, Lee"]},
            id="first-name-is-another-last-name",
        ),
        pytest.param(
            [make_result(f"{TITLE} Today")], {"title": TITLE}, id="close-title-only"
        ),
        pytest.param([LECUN, GOODFELLOW], {"title": "Deep Learning"}, id="same-title"),
        pytest.param(
            [make_result(link="https://example.com/10.1145/3544548.3581225")],
            {"doi": "10.1145/3544548"},
            id="longer-doi",
        ),
        pytest.param(
            [make_result(link="https://doi.org/110.1145/3544548")],
            {"doi": "10.1145/3544548"},
            id="doi-with-more-in-front",
        ),
        pytest.param(
            [make_result(link="https://doi.org/10.1145/3544548v2")],
            {"doi": "10.1145/3544548"},
            id="version-outside-biorxiv",
        ),
        pytest.param([make_result()], {"doi": "10.1145/3544548"}, id="no-doi-in-link"),
    ],
)
@pytest.mark.asyncio
async def test_unclear_matches_are_rejected(
    results: list[dict[str, Any]],
    query: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert await query_scholar(make_payload(*results), **query) is None
    assert "Metadata not found" in caplog.text


@pytest.mark.parametrize(
    ("author", "publication"),
    [
        ("Yann LeCun", "Y LeCun"),
        ("LeCun, Yann", "Y LeCun"),
        ("LeCun Y.", "Y LeCun"),
        ("LeCun YA", "YA LeCun"),
        ("Jan van der Berg", "J Van der Berg"),
        ("van der Berg, Jan", "J Van der Berg"),
        ("Robert Downey Jr.", "R Downey"),
        ("WEI LI", "W Li"),
        ("Jürgen Müller", "J Muller"),
    ],
)
@pytest.mark.asyncio
async def test_ways_to_write_a_name(author: str, publication: str) -> None:
    result = make_result(summary=f"{publication} - 2020 - example.com")
    assert await query_scholar(make_payload(result), title=TITLE, authors=[author])


@pytest.mark.asyncio
async def test_authors_choose_between_equal_titles() -> None:
    details = await query_scholar(
        make_payload(LECUN, GOODFELLOW),
        title="Deep Learning",
        authors=["Goodfellow, Ian", "Bengio, Yoshua"],
    )
    assert details
    assert details.year == 2016


@pytest.mark.asyncio
async def test_versions_of_the_same_paper_are_not_unclear() -> None:
    preprint = make_result("Deep Learning", "Y LeCun - 2014 - example.com")
    details = await query_scholar(make_payload(LECUN, preprint), title="Deep Learning")
    assert details
    assert details.year == 2015


@pytest.mark.parametrize(
    ("doi", "link"),
    [
        ("10.1038/nature14539", "https://doi.org/10.1038/nature14539"),
        ("10.1145/3544548", "https://dl.acm.org/doi/abs/10.1145/3544548"),
        ("10.1002/ANIE.2021", "https://example.com/doi/full/10.1002/anie.2021"),
        (
            "10.1101/2020.01.01.900001",
            "https://www.biorxiv.org/content/10.1101/2020.01.01.900001v2.full.pdf",
        ),
        (
            "10.1101/2020.01.01.900001",
            "https://www.medrxiv.org/content/10.1101/2020.01.01.900001v1",
        ),
        (
            "10.1371/journal.pone.0000001",
            "https://journals.plos.org/plosone/article/file"
            "?id=10.1371/journal.pone.0000001&type=printable",
        ),
        ("10.1088/1/2/3", "https://iopscience.iop.org/article/10.1088/1/2/3/meta"),
        ("10.1016/S0(97)1-X", "https://example.com/doi/10.1016%2FS0%2897%291-X"),
    ],
)
@pytest.mark.asyncio
async def test_doi_search(doi: str, link: str) -> None:
    payload = make_payload(
        make_result("A paper that cites it"),
        make_result("The paper itself", link=link),
    )
    details = await query_scholar(payload, doi=doi)
    assert details
    assert details.title == "The paper itself"
    assert details.doi == doi.lower()


@pytest.mark.asyncio
async def test_title_is_preferred_over_doi() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["q"] == TITLE
        return httpx.Response(200, json=make_payload(make_result()))

    assert await query_scholar(respond, title=TITLE, doi="10.1145/3544548")


@pytest.mark.parametrize("api_key", [None, "", " ", "two words", "clé"])
def test_key_is_required(api_key: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    if api_key is None:
        monkeypatch.delenv("SEARCHAPI_API_KEY")
    else:
        monkeypatch.setenv("SEARCHAPI_API_KEY", api_key)
    with pytest.raises(
        ValueError, match="valid SearchApi key in the SEARCHAPI_API_KEY"
    ):
        DocMetadataClient(metadata_clients=[SearchApiScholarProvider])


@pytest.mark.asyncio
async def test_rejected_key() -> None:
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY") as exc_info:
        await query_scholar(
            lambda _: httpx.Response(401, json={"error": "Invalid API key."}),
            title=TITLE,
        )
    assert API_KEY not in str(exc_info.value)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(429, json={"error": "secret body"}), "HTTP 429"),
        (httpx.Response(503, json={"error": "secret body"}), "HTTP 503"),
        (
            httpx.Response(200, json={"error": "secret body"}),
            "error message instead of results",
        ),
        (httpx.Response(200, text="<html>secret body</html>"), "unexpected response"),
        (
            httpx.Response(200, json={"organic_results": "secret body"}),
            "unexpected response",
        ),
        (httpx.Response(200, json={"other": "secret body"}), "unexpected response"),
        (
            httpx.Response(200, json=make_payload("secret body", {"link": "x"})),
            "unexpected results",
        ),
    ],
)
@pytest.mark.asyncio
async def test_failed_searches_are_skipped(
    response: httpx.Response, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert await query_scholar(lambda _: response, title=TITLE) is None
    assert (
        f"Search failed for {TITLE} in SearchApiScholarProvider: {reason}."
        in caplog.text
    )
    assert API_KEY not in caplog.text
    assert "secret body" not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        {
            "search_metadata": {"status": "Success"},
            "error": "Google Scholar didn't return any results.",
        },
        {"search_metadata": {"status": "Success"}},
        {"organic_results": []},
    ],
)
@pytest.mark.asyncio
async def test_no_results(
    payload: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    assert await query_scholar(payload, title=TITLE) is None
    assert f"Metadata not found for {TITLE} in SearchApiScholarProvider" in caplog.text


@pytest.mark.asyncio
async def test_timeout(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, json=make_payload(make_result()))

    monkeypatch.setattr("paperqa.clients.searchapi.SEARCHAPI_API_REQUEST_TIMEOUT", 0.01)
    assert await query_scholar(respond, title=TITLE) is None
    assert f"SearchApiScholarProvider for {TITLE} timed out" in caplog.text


@pytest.mark.asyncio
async def test_incomplete_results() -> None:
    citation_only = make_result()
    del citation_only["link"]
    details = await query_scholar(
        make_payload("not a result", {"title": None}, citation_only), title=TITLE
    )
    assert details
    assert details.title == TITLE
    assert details.url is None


@pytest.mark.parametrize(("citation_count", "searches"), [(None, 1), (3, 0)])
@pytest.mark.asyncio
async def test_last_group_only_fills_gaps(
    citation_count: int | None, searches: int
) -> None:
    class FirstProvider(DOIOrTitleBasedProvider):
        async def _query(
            self, query: DOIQuery | TitleAuthorQuery  # noqa: ARG002
        ) -> DocDetails:
            return DocDetails(
                title=TITLE,
                doi="10.1000/first",
                journal="First Journal",
                citation_count=citation_count,
            )

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=make_payload(make_result(inline_links={"cited_by": {"total": 412}})),
        )

    async with make_http_client(respond) as http_client:
        client = DocMetadataClient(
            http_client, metadata_clients=[[FirstProvider], [SearchApiScholarProvider]]
        )
        details = await client.query(title=TITLE, fields=["title", "citation_count"])

    assert len(requests) == searches
    assert details
    assert details.citation_count == (412 if searches else 3)
    assert details.journal == "First Journal"
    assert details.doi == "10.1000/first"


@pytest.mark.asyncio
async def test_parallel_queries() -> None:
    titles = ["Attention is all you need", TITLE]

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=make_payload(make_result(request.url.params["q"]))
        )

    async with make_http_client(respond) as http_client:
        client = DocMetadataClient(
            http_client, metadata_clients=[SearchApiScholarProvider]
        )
        details = await client.bulk_query([{"title": title} for title in titles])
    assert [d.title for d in details] == titles


def test_provider_is_opt_in() -> None:
    assert SearchApiScholarProvider not in ALL_CLIENTS
