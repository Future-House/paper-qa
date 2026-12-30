from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import unicodedata
from http import HTTPStatus
from typing import Any
from urllib.parse import unquote

import httpx
from pydantic import AliasPath, BaseModel, Field, ValidationError, field_validator

from paperqa.types import DocDetails
from paperqa.utils import _get_with_retrying, strings_similarity

from .client_models import DOIOrTitleBasedProvider, DOIQuery, TitleAuthorQuery
from .exceptions import DOINotFoundError

logger = logging.getLogger(__name__)

SEARCHAPI_BASE_URL = "https://www.searchapi.io/api/v1/search"
# Applies to a whole lookup, retries included. It's above the 10 seconds of the other
# providers because each search runs live.
SEARCHAPI_API_REQUEST_TIMEOUT = float(
    os.environ.get("SEARCHAPI_API_REQUEST_TIMEOUT", "30.0")
)  # seconds

# Matches 'Y LeCun, Y Bengio, G Hinton - nature, 2015 - nature.com'
PUBLICATION_PATTERN = re.compile(r".*? - (?:(?P<venue>.*), )?(?P<year>\d{4})(?: - .*)?")
# Matches what publishers put after a DOI in a link, such as '/full' or '.full.pdf'
DOI_LINK_ENDING = r"(?:[/.](?:abstract|full|html|meta|pdf|short))*/?(?:[?#&]|$)"
# These sites also add a version, such as 'v1'. Elsewhere it can be part of another DOI
VERSIONED_LINK = re.compile(
    r"https?://(?:[\w-]+\.)*(?:bio|med)rxiv\.org/", re.IGNORECASE
)
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _words(text: str) -> list[str]:
    """Split text into lowercase words, without accents or punctuation."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(
        r"\w+", "".join(c for c in decomposed if not unicodedata.combining(c))
    )


def _surname(name: str) -> str | None:
    """Get the last word of the last name, from any of the usual ways to write a name.

    For example 'Yann LeCun', 'LeCun, Yann', 'Y LeCun' and 'LeCun YA' all give 'lecun'.
    """
    words = re.findall(r"\w+", unicodedata.normalize("NFC", name.partition(",")[0]))
    while len(words) > 1 and (
        len(words[-1]) == 1
        or words[-1].casefold() in NAME_SUFFIXES
        # In a name that is all in capitals, this can be a short last name such as LI
        or (
            re.fullmatch(r"\w\w", words[-1])
            and words[-1].isupper()
            and not name.isupper()
        )
    ):
        words.pop()
    return _words(words[-1])[-1] if words and _words(words[-1]) else None


def _is_cut(text: str) -> bool:
    """Check for the ellipsis that Google Scholar puts where it left something out."""
    return "…" in text or "..." in text


class SearchApiError(Exception):
    """The search itself failed, as opposed to finding nothing."""


class ScholarAuthor(BaseModel):
    name: str


class ScholarResult(BaseModel):
    """The parts of a Google Scholar result that are useful as paper metadata."""

    title: str
    link: str | None = None
    publication: str = ""
    authors: list[ScholarAuthor] = Field(default_factory=list)
    resource_format: str | None = Field(
        default=None, validation_alias=AliasPath("resource", "format")
    )
    resource_link: str | None = Field(
        default=None, validation_alias=AliasPath("resource", "link")
    )
    citation_count: int | None = Field(
        default=None, validation_alias=AliasPath("inline_links", "cited_by", "total")
    )

    @field_validator("publication")
    @classmethod
    def replace_non_breaking_spaces(cls, value: str) -> str:
        return " ".join(value.split())

    @property
    def surnames(self) -> list[str]:
        """Last names only, because Google Scholar writes Aidan N. Gomez as AN Gomez."""
        return [surname for a in self.authors if (surname := _surname(a.name))]

    @property
    def all_authors(self) -> list[str]:
        """The authors, or nothing if Google Scholar left some of them out."""
        names = [author.name for author in self.authors]
        shown = self.publication.partition(" - ")[0]
        # When this text is cut, only a list with more names than it shows is complete.
        # Chinese names have a wide comma between them.
        if _is_cut(shown) and len(names) <= len(re.split(r"[,\uff0c]", shown)):
            return []
        return [] if any(map(_is_cut, names)) else names

    def links_to_doi(self, doi: str) -> bool:
        """Check for this exact DOI, because one DOI can be a part of another."""
        return any(
            re.search(
                r"(?<![\d.])"
                + re.escape(doi)
                + (r"(?:v\d+)?" if VERSIONED_LINK.match(link) else "")
                + DOI_LINK_ENDING,
                unquote(link),
                re.IGNORECASE,
            )
            for link in (self.link, self.resource_link)
            if link
        )

    def to_doc_details(self, doi: str | None = None) -> DocDetails:
        details: dict[str, Any] = {
            "authors": self.all_authors,
            "citation_count": self.citation_count,
            "url": self.link,
            "doi": doi,
        }
        if not _is_cut(self.title):
            details["title"] = self.title
        if match := PUBLICATION_PATTERN.fullmatch(self.publication):
            details["year"] = int(match["year"])
            if match["venue"] and not _is_cut(match["venue"]):
                details["journal"] = match["venue"]
        if self.resource_format == "PDF":
            details["pdf_url"] = self.resource_link
        return DocDetails(
            # DocDetails can't make a citation from authors=None, so only pass known values
            **{k: v for k, v in details.items() if v not in (None, [])},
            other={"client_source": ["searchapi"]},
        )


class ScholarResponse(BaseModel):
    error: str | None = None
    status: str | None = Field(
        default=None, validation_alias=AliasPath("search_metadata", "status")
    )
    organic_results: list[Any] | None = None


def pick_result(
    results: list[ScholarResult], query: TitleAuthorQuery
) -> ScholarResult | None:
    """Pick the result with this title and these authors, or None if it's not clear.

    As in the Semantic Scholar provider, a title without authors has to match in full.
    """
    title = " ".join(_words(query.title))
    surnames = {surname for a in query.authors if (surname := _surname(a))}

    def score(result: ScholarResult) -> tuple[float, int]:
        return (
            strings_similarity(" ".join(_words(result.title)), title),
            len(surnames.intersection(result.surnames)),
        )

    def is_match(result: ScholarResult) -> bool:
        similarity, shared_authors = score(result)
        if not surnames:
            return similarity >= 1
        return similarity >= query.title_similarity_threshold and shared_authors > 0

    matches = sorted(filter(is_match, results), key=score, reverse=True)
    best = [result for result in matches if score(result) == score(matches[0])]
    # Different papers can have the same title, for example 'Deep learning'
    if len({result.surnames[0] for result in best if result.surnames}) > 1:
        return None
    return best[0] if best else None


class SearchApiScholarProvider(DOIOrTitleBasedProvider):
    """Google Scholar results through SearchApi, which needs a SEARCHAPI_API_KEY.

    Google Scholar has no DOI field, and it cuts long author lists, venues and titles.
    Those are left empty instead of filled with partial values.
    """

    def __init__(self) -> None:
        api_key = os.environ.get("SEARCHAPI_API_KEY", "").strip()
        if not re.fullmatch(r"[!-~]+", api_key):  # Other characters break the header
            raise ValueError(
                f"{self.__class__.__name__} needs a valid SearchApi key in the"
                " SEARCHAPI_API_KEY environment variable."
            )
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def _search(
        self, text: str, client: httpx.AsyncClient
    ) -> list[ScholarResult]:
        try:
            response = ScholarResponse.model_validate(
                await _get_with_retrying(
                    url=SEARCHAPI_BASE_URL,
                    client=client,
                    params={"engine": "google_scholar", "q": text},
                    headers=self._headers,
                    timeout=SEARCHAPI_API_REQUEST_TIMEOUT,
                    http_exception_mappings={
                        HTTPStatus.UNAUTHORIZED: ValueError(
                            "SearchApi rejected the key in the SEARCHAPI_API_KEY"
                            " environment variable."
                        )
                    },
                )
            )
        except httpx.HTTPStatusError as exc:
            raise SearchApiError(f"HTTP {exc.response.status_code}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            raise SearchApiError("unexpected response") from exc

        if response.error:
            if "didn't return any results" in response.error:
                return []
            raise SearchApiError("error message instead of results")
        if response.organic_results is None and response.status != "Success":
            raise SearchApiError("unexpected response")

        results: list[ScholarResult] = []
        for result in response.organic_results or []:
            with contextlib.suppress(ValidationError):
                results.append(ScholarResult.model_validate(result))
        if response.organic_results and not results:
            raise SearchApiError("unexpected results")
        return results

    async def get_doc_details(self, doi: str, client: httpx.AsyncClient) -> DocDetails:
        # Searching for a DOI also finds the papers that cite it, so check the links
        for result in await self._search(doi, client):
            if result.links_to_doi(doi):
                return result.to_doc_details(doi=doi)
        raise DOINotFoundError(f"No Google Scholar result links to DOI {doi!r}.")

    async def search_by_title(self, query: TitleAuthorQuery) -> DocDetails:
        result = pick_result(await self._search(query.title, query.client), query)
        if result is None:
            raise DOINotFoundError(
                f"No clear Google Scholar match for title {query.title!r}."
            )
        return result.to_doc_details()

    async def _query(self, query: TitleAuthorQuery | DOIQuery) -> DocDetails | None:
        try:
            async with asyncio.timeout(SEARCHAPI_API_REQUEST_TIMEOUT):
                if isinstance(query, DOIQuery):
                    return await self.get_doc_details(query.doi, query.client)
                return await self.search_by_title(query)
        except SearchApiError as exc:
            # A failed search shouldn't stop the other providers
            logger.warning(
                "Search failed for"
                f" {query.doi if isinstance(query, DOIQuery) else query.title} in"
                f" {self.__class__.__name__}: {exc}."
            )
            return None

    def query_factory(self, query: dict) -> DOIQuery | TitleAuthorQuery:
        if query.get("title"):  # Prefer it over the DOI, which results don't have
            query = {k: v for k, v in query.items() if k != "doi"}
        return super().query_factory(query)
