"""Optional: papers' full reference lists from OpenAlex, to supplement Intellicat's flagged lists.

Intellicat lists only a work's *flagged* references, so a walk over them alone cannot pass
through a clean intermediate (a paper cites a clean review, which cites a retracted source).
With this on, the walk starts from the paper's full reference list. OpenAlex supplies citation
links only: every work on the list is still judged by Intellicat alone.

Calls are few and batched: one request for up to 50 papers' reference lists, then one per 100
referenced works to turn OpenAlex ids into DOIs, within a fixed budget per lookup. Any failure
falls back to the Intellicat-only walk.

Off by default; enable with INTELLICAT_OPENALEX_REFERENCES=1. Uses the same OPENALEX_API_KEY and
OPENALEX_MAILTO as PaperQA's own OpenAlex client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import weakref
from collections.abc import Iterable
from itertools import zip_longest
from pathlib import Path
from typing import Any

import httpx

from .cache import is_fresh, write_atomic
from .config import get_config

logger = logging.getLogger(__name__)


class _RedactKey(logging.Filter):
    """Keep OPENALEX_API_KEY out of httpx's request log lines (the key is a query parameter)."""

    _KEY = re.compile(r"(api_key=)[^&\s\"']+")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "api_key=" in message:
            record.msg, record.args = self._KEY.sub(r"\1<redacted>", message), ()
        return True


logging.getLogger("httpx").addFilter(_RedactKey())

BASE_URL = "https://api.openalex.org"
PAPERS_PER_BATCH = 50
IDS_PER_BATCH = 100  # OpenAlex's limit on OR-ed values in one filter
MAX_BATCHES_PER_PAPER = 3  # one paper: its record, then up to 200 references
MAX_BATCHES_PER_SET = (
    6  # a set of papers (an answer's sources): records, then shared references
)
TIMEOUT = 20.0

# Paper DOI -> its references' DOIs, for this process (a list cut short included); None once
# OpenAlex had no record of it.
_refs: dict[str, list[str] | None] = {}
# Papers whose list was looked up in full (or OpenAlex has no record of them): kept on disk.
_complete: set[str] = set()


def _disk(doi: str) -> Path:
    return (
        get_config().cache_dir
        / "openalex"
        / (re.sub(r"[^a-z0-9._-]+", "_", doi) + ".json")
    )


def _load(doi: str) -> bool:
    """Read a reference list looked up recently (INTELLICAT_CACHE_DAYS); whether there was one."""
    path = _disk(doi)
    if not is_fresh(path):
        return False
    try:
        _refs[doi] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    _complete.add(doi)
    return True


def _save(doi: str) -> None:
    """Mark the list as looked up in full; kept on disk unless caching is off."""
    if get_config().caching:
        write_atomic(_disk(doi), json.dumps(_refs[doi]))
    _complete.add(doi)


def enabled() -> bool:
    return get_config().openalex_references


def clear_memory_cache() -> None:
    _refs.clear()
    _complete.clear()


def complete(doi: str) -> bool:
    """Whether the paper's reference list was looked up in full.

    Not when a request failed or the budget cut it short: a dossier built from such a partial
    list serves this process only, and the next one looks the list up again.
    """
    return doi.lower() in _complete


def _params() -> dict[str, str]:
    cfg = get_config()
    p = {}
    if cfg.openalex_mailto:
        p["mailto"] = cfg.openalex_mailto
    if cfg.openalex_api_key:
        p["api_key"] = cfg.openalex_api_key
    return p


def _doi(url: str | None) -> str | None:
    if not url:
        return None
    return url.lower().removeprefix("https://doi.org/")


async def _get(
    client: httpx.AsyncClient, params: dict[str, Any]
) -> list[dict[str, Any]] | None:
    try:
        resp = await client.get("/works", params=params | _params())
        resp.raise_for_status()
        return resp.json().get("results") or []
    except (httpx.HTTPError, ValueError) as e:
        # Never log the request URL: it carries the API key.
        status = getattr(getattr(e, "response", None), "status_code", None)
        logger.warning(
            f"OpenAlex: reference lookup failed ({type(e).__name__} {status or ''})"
        )
        return None


def _interleave(lists: Iterable[list[str]]) -> list[str]:
    """Each paper's references in turn, so a truncated budget still covers every paper."""
    return list(dict.fromkeys(x for row in zip_longest(*lists) for x in row if x))


async def _records(
    client: httpx.AsyncClient, todo: list[str], budget: int
) -> tuple[dict[str, list[str]], int]:
    """The papers' referenced OpenAlex ids, keeping one request of `budget` for resolving."""
    ids: dict[str, list[str]] = {}
    for i in range(0, len(todo), PAPERS_PER_BATCH):
        if budget <= 1:
            break
        chunk = todo[i : i + PAPERS_PER_BATCH]
        budget -= 1
        rows = await _get(
            client,
            {
                "filter": "doi:" + "|".join(chunk),
                "select": "doi,referenced_works",
                # Room for duplicate works sharing a DOI: a full page would make the
                # DOIs cut off look unknown to OpenAlex.
                "per-page": 4 * PAPERS_PER_BATCH,
            },
        )
        if rows is None:
            continue
        for r in rows:
            if d := _doi(r.get("doi")):
                ids[d] = [u.rsplit("/", 1)[-1] for u in r.get("referenced_works") or []]
        for d in chunk:
            if d not in ids:  # OpenAlex has no record of it: remember that too
                _refs[d] = None
                _save(d)
    return ids, budget


async def _resolve(
    client: httpx.AsyncClient, wanted: list[str], budget: int
) -> tuple[dict[str, str], set[str], bool]:
    """DOIs for OpenAlex ids within `budget` requests, the ids asked, and whether one failed."""
    to_doi: dict[str, str] = {}
    asked: set[str] = set()
    failed = False
    for i in range(0, len(wanted), IDS_PER_BATCH):
        if budget <= 0:
            break
        budget -= 1
        batch = wanted[i : i + IDS_PER_BATCH]
        rows = await _get(
            client,
            {
                "filter": "openalex:" + "|".join(batch),
                "select": "id,doi",
                "per-page": IDS_PER_BATCH,
            },
        )
        if rows is None:
            failed = True
            break
        asked.update(batch)
        for r in rows:
            if (d := _doi(r.get("doi"))) and r.get("id"):
                to_doi[r["id"].rsplit("/", 1)[-1]] = d
    return to_doi, asked, failed


async def fetch(
    dois: Iterable[str],
    max_batches: int | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Look up the reference lists of `dois` not looked up yet, within `max_batches` requests.

    By default the budget is MAX_BATCHES_PER_PAPER for one paper, else MAX_BATCHES_PER_SET.
    Lists looked up in full are kept on disk, so a paper is looked up once. So is one paper's
    list cut short by its own budget (its first 200 or so references): looking it up again
    would cut it at the same place. A list cut short by a failed request, or by a set's shared
    budget, is used for the rest of the process and looked up again by the next one. With
    INTELLICAT_CACHE_DAYS=0 nothing goes to disk, and lists are kept only until the answer is
    made (dossier.forget_answer).
    """
    todo = [
        d
        for d in dict.fromkeys(x.lower() for x in dois)
        if d not in _refs and not _load(d)
    ]
    if not todo:
        return
    budget = max_batches or (
        MAX_BATCHES_PER_PAPER if len(todo) == 1 else MAX_BATCHES_PER_SET
    )
    async with httpx.AsyncClient(
        base_url=BASE_URL, timeout=TIMEOUT, transport=transport
    ) as client:
        ids, budget = await _records(client, todo, budget)
        to_doi, asked, failed = await _resolve(
            client, _interleave(ids.values()), budget
        )
    alone = (
        len(todo) == 1
    )  # one paper's own budget: a second look would stop at the same place
    for d, refs in ids.items():
        _refs[d] = [to_doi[w] for w in refs if w in to_doi]
        if all(w in asked for w in refs) or (alone and not failed):
            _save(d)


SINGLETON_CONCURRENCY = 5  # title lookups in flight at once, per event loop
SINGLETON_TRIES = 3
_singletons: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


async def _singleton(
    path: str,
    params: dict[str, str],
    transport: httpx.AsyncBaseTransport | None,
) -> httpx.Response:
    """One singleton GET, paced, and repeated on a rate limit, a server error or a timeout.

    Paced because a whole collection is identified at once; repeated after Retry-After (at most
    10 s) or a second.
    """
    gate = _singletons.setdefault(
        asyncio.get_running_loop(), asyncio.Semaphore(SINGLETON_CONCURRENCY)
    )
    async with (
        gate,
        httpx.AsyncClient(
            base_url=BASE_URL, timeout=TIMEOUT, transport=transport
        ) as client,
    ):
        for attempt in range(SINGLETON_TRIES):
            last = attempt == SINGLETON_TRIES - 1
            try:
                resp = await client.get(path, params=params | _params())
            except httpx.TimeoutException:
                if last:
                    raise
                await asyncio.sleep(1.0)
                continue
            retry = resp.status_code == httpx.codes.TOO_MANY_REQUESTS or (
                resp.status_code >= httpx.codes.INTERNAL_SERVER_ERROR
            )
            if not retry or last:
                return resp
            try:
                wait = float(resp.headers.get("Retry-After", "1"))
            except ValueError:
                wait = 1.0
            await asyncio.sleep(min(max(wait, 0.0), 10.0))
    raise AssertionError("unreachable")  # pragma: no cover


async def title_of(
    doi: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> str | None:
    """The work's title as OpenAlex records it; None when OpenAlex has no such work.

    One singleton request (`/works/doi:…`). Used only to check that a DOI is the paper's own
    (identity.py), whether or not reference lists are enabled. Raises httpx.HTTPError when
    OpenAlex cannot be asked, so a failed check is not taken for a negative one.
    """
    resp = await _singleton(f"/works/doi:{doi}", {"select": "display_name"}, transport)
    if resp.status_code == httpx.codes.NOT_FOUND:
        return None
    resp.raise_for_status()
    title = resp.json().get("display_name")
    return title if isinstance(title, str) and title.strip() else None


async def reference_dois(doi: str) -> list[str] | None:
    """The paper's references as DOIs (those OpenAlex could resolve); None when unavailable."""
    doi = doi.lower()
    if doi not in _refs:
        await fetch([doi])
    return _refs.get(doi)
