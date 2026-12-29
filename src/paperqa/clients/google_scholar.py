from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import cache
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any
from urllib.parse import quote_plus

import httpx

from paperqa.types import BibTeXSource, DocDetails
from paperqa.utils import strings_similarity

from .client_models import DOIOrTitleBasedProvider, DOIQuery, TitleAuthorQuery

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

logger = logging.getLogger(__name__)

GOOGLE_SCHOLAR_URL = "https://serpapi.com/search.json"
_YEAR_PATTERN = re.compile(r"\b[12]\d{3}\b")
_MAX_INITIALS_LENGTH = 2
_LOG_SECRETS: ContextVar[tuple[str, ...]] = ContextVar(
    "serpapi_log_secrets", default=()
)


def _redact_log_record(record: logging.LogRecord) -> bool:
    if not (secrets := _LOG_SECRETS.get()):
        return True
    if record.name == "vcr.cassette":
        return False

    def redact(message: str) -> str:
        for secret in secrets:
            message = message.replace(secret, "[redacted]")
        return message

    message = record.getMessage()
    if (redacted := redact(message)) != message:
        record.msg, record.args = redacted, ()
    if record.exc_info:
        record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
        record.exc_info = None
    return True


@cache
def _install_log_filters() -> None:
    # HTTPX logs request URLs even on failure, and transports can log them at DEBUG.
    for name in (
        "httpx",
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.proxy",
        "httpcore.socks",
        "aiohttp.client",
        "vcr.cassette",
        "vcr.matchers",
        "vcr.request",
        "vcr.stubs.aiohttp_stubs",
        "vcr.stubs.httpx_stubs",
    ):
        logging.getLogger(name).addFilter(_redact_log_record)


@contextmanager
def _redact_api_key_in_logs(api_key: str) -> Iterator[None]:
    _install_log_filters()
    token = _LOG_SECRETS.set((quote_plus(api_key), api_key))
    try:
        yield
    finally:
        _LOG_SECRETS.reset(token)


def _summary_authors(summary: str) -> list[str]:
    names = summary.partition(" - ")[0]
    return [name for part in names.rstrip(". …").split(",") if (name := part.strip())]


def _authors_match(expected: list[str], actual: list[str]) -> bool:
    def name_parts(name: str) -> list[str]:
        before, comma, after = name.partition(",")
        return re.findall(
            r"\w+(?:[-'\u2019]\w+)*", f"{after} {before}" if comma else name
        )

    def has_initial(word: str) -> bool:
        return len(word) == 1 or (len(word) <= _MAX_INITIALS_LENGTH and word.isupper())

    expected_names = [name_parts(name) for name in expected]
    actual_names = [name_parts(name) for name in actual]
    return any(
        left[-1].casefold() == right[-1].casefold()
        and (
            len(left) == 1
            or len(right) == 1
            or left[0].casefold() == right[0].casefold()
            or (
                (has_initial(left[0]) or has_initial(right[0]))
                and left[0][0].casefold() == right[0][0].casefold()
            )
        )
        for left in expected_names
        for right in actual_names
        if left and right
    )


def _matching_authors(
    publication: dict[str, Any], expected: list[str]
) -> list[str] | None:
    authors = [
        author["name"]
        for author in publication.get("authors") or []
        if author.get("name")
    ]
    if authors and (not expected or _authors_match(expected, authors)):
        return authors

    summary_authors = _summary_authors(publication.get("summary") or "")
    if expected and not _authors_match(expected, summary_authors):
        return None
    return authors or summary_authors


def _parse_result(
    result: dict[str, Any],
    authors: list[str],
    fields: Collection[str] | None = None,
) -> DocDetails:
    selected = set(fields) if fields is not None else None

    def wants(*names: str) -> bool:
        return selected is None or bool(selected.intersection(names))

    summary = (result.get("publication_info") or {}).get("summary") or ""
    publication = summary.partition(" - ")[2].partition(" - ")[0]
    years = _YEAR_PATTERN.findall(publication)
    year = int(years[-1]) if years else None
    cited_by = (result.get("inline_links") or {}).get("cited_by") or {}
    citation_deps = ("citation", "bibtex")
    key_deps = ("citation", "bibtex", "key", "dockey", "docname")
    return DocDetails(
        title=result["title"] if wants("title", *citation_deps) else None,
        authors=(authors or None) if wants("authors", *key_deps) else None,
        year=year if wants("year", "publication_date", *key_deps) else None,
        publication_date=(
            datetime(year, 1, 1, tzinfo=UTC)
            if year is not None and wants("publication_date", *citation_deps)
            else None
        ),
        citation_count=cited_by.get("total") if wants("citation_count") else None,
        url=result.get("link") if wants("url", *citation_deps) else None,
        pdf_url=(
            next(
                (
                    resource["link"]
                    for resource in result.get("resources") or []
                    if resource.get("file_format", "").upper() == "PDF"
                    and resource.get("link")
                ),
                None,
            )
            if wants("pdf_url")
            else None
        ),
        other=BibTeXSource.SELF_GENERATED.update_other({
            "client_source": ["google_scholar"],
        }),
    )


async def _search(
    client: httpx.AsyncClient, title: str, num: int, api_key: str
) -> list[dict[str, Any]]:
    with _redact_api_key_in_logs(api_key):
        try:
            response = await client.get(
                GOOGLE_SCHOLAR_URL,
                params={
                    "api_key": api_key,
                    "engine": "google_scholar",
                    "q": title,
                    "hl": "en",
                    "num": num,
                },
                follow_redirects=False,
            )
        except (httpx.HTTPError, TimeoutError):
            logger.warning("Google Scholar request failed.")
            return []
        except Exception as exc:
            # Client wrappers such as VCR can include the URL in their own errors.
            message = str(exc)
            if not any(secret in message for secret in _LOG_SECRETS.get()):
                raise
            logger.warning("Google Scholar request failed; credential details omitted.")
            return []

    if not response.is_success:
        logger.warning("Google Scholar request failed (HTTP %s).", response.status_code)
        return []
    try:
        data = response.json()
    except (JSONDecodeError, UnicodeDecodeError):
        data = None
    if not isinstance(data, dict):
        logger.warning("Google Scholar returned an unexpected JSON response.")
        return []
    if (error := data.get("error")) and "organic_results" not in data:
        state = (data.get("search_information") or {}).get("organic_results_state")
        if str(
            state
        ).lower() != "fully empty" and "hasn't returned any results" not in str(error):
            logger.warning("Google Scholar search failed.")
        return []
    return data.get("organic_results") or []


class GoogleScholarProvider(DOIOrTitleBasedProvider):
    """Look up metadata by title and optional authors via SerpApi's Google Scholar API."""

    def __init__(self, num: int = 10) -> None:
        if not 1 <= num <= 20:  # noqa: PLR2004
            raise ValueError("Google Scholar num must be between 1 and 20.")
        self.num = num

    async def _query(self, query: DOIQuery | TitleAuthorQuery) -> DocDetails | None:
        if isinstance(query, DOIQuery):
            return None
        if not (api_key := os.environ.get("SERPAPI_API_KEY")):
            logger.debug(
                "SERPAPI_API_KEY environment variable not set; skipping Google Scholar."
            )
            return None

        best: tuple[dict[str, Any], list[str]] | None = None
        best_similarity = -1.0
        for result in await _search(query.client, query.title, self.num, api_key):
            if not (title := result.get("title")):
                continue
            similarity = strings_similarity(title, query.title)
            if (
                similarity < query.title_similarity_threshold
                or similarity <= best_similarity
            ):
                continue
            authors = _matching_authors(
                result.get("publication_info") or {}, query.authors
            )
            if authors is None:
                continue
            best = result, authors
            best_similarity = similarity
            if similarity == 1.0:
                break
        return _parse_result(*best, fields=query.fields) if best else None
