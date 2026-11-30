"""Build a paper's Intellicat dossier from the public Runtime API (/api/v1/score/batch only).

A dossier answers: is this paper itself a concern, which flagged works does it cite, and which
discredited works (works whose own findings discredit them) its cited evidence leads back to,
up to two citation steps away. Each of those passes some of its problem on to the paper: the
paper's inherited concern.

The walk follows the flagged references Intellicat lists for each work (at most 100 per work).
Optionally (see openalex.py) it starts from the paper's full reference list instead, so it can
also pass through references that are not flagged themselves.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import random
import re
import weakref
from pathlib import Path
from typing import Any, Protocol, Self

import httpx
from pydantic import BaseModel, Field

from . import openalex
from .cache import age, expired, no_record_stale, now, write_atomic
from .config import get_config
from .severity import (
    CITING_WORDS,
    basis_of,
    citing_of,
    concern_of,
    is_review,
    modes_of,
    premise_of,
    severity_of,
)

logger = logging.getLogger(__name__)

BATCH = 50  # DOIs per request (the API's limit with metadata)
RETRIES = 5
REQUEST_TIMEOUT = 30.0  # seconds; a request that times out is sent again
RETRY_STATUSES = {
    429,
    503,
}  # nothing processed or billed: wait Retry-After, then repeat
CONCERN = {"retracted", "flagged", "caution"}


# Bumped whenever the cached Dossier's shape or meaning changes; older cache entries are rebuilt.
SCHEMA_VERSION = 4


class IntellicatError(Exception):
    """The Intellicat API answered with something this client cannot use."""


def api_key() -> str | None:
    return get_config().api_key


def cache_dir() -> Path:
    return get_config().cache_dir


# --- credibility status, from CCI and Intellicat's indices ------------------------------------


# CCI bands: below FLAGGED_BELOW is flagged; from LEAST_CONCERN_FROM, least concern; at
# NO_FLAGS_AT, no flags; caution in between.
FLAGGED_BELOW, LEAST_CONCERN_FROM, NO_FLAGS_AT = 50, 90, 100
# ToPI or DORI at or above this downgrades a clean rating to caution.
CAUTION_INDEX = 0.05


def status_of(rec: dict[str, Any]) -> str:
    if rec.get("is_retracted") is True:
        return "retracted"
    cci = rec.get("cci")
    if not isinstance(cci, (int, float)):
        return "not_scored"
    if cci < FLAGGED_BELOW:
        return "flagged"
    band = (
        "no_flags"
        if cci >= NO_FLAGS_AT
        else "least_concern" if cci >= LEAST_CONCERN_FROM else "caution"
    )
    if band in {"no_flags", "least_concern"} and any(
        (rec.get(k) or 0) >= CAUTION_INDEX for k in ("topi", "dori")
    ):
        return "caution"
    return band


# --- model -------------------------------------------------------------------------------------


class Work(BaseModel):
    doi: str
    title: str | None = None
    year: int | None = None
    first_author: str | None = None
    last_author: str | None = None
    venue: str | None = None
    status: str
    cci: float | None = None
    nri: float | None = None
    basis: list[str] = Field(default_factory=list)
    modes: list[str] = Field(
        default_factory=list
    )  # CAVEAT unreliability modes of its findings
    premise: list[str] = Field(
        default_factory=list
    )  # findings against its premise, not its data
    # Flagged for what it cites alone (no finding of its own): how (see severity.citing_of).
    citing: str | None = None
    review_similarity: float | None = None
    is_review: bool = False
    concern: float = 0.0  # how bad its record is overall (retraction, else CCI)
    paths: float = (
        0.0  # citation paths from the paper; a path through a review counts less
    )
    depths: list[int] = Field(default_factory=list)  # citation steps from the paper
    paths_by_depth: dict[int, float] = Field(default_factory=dict)
    severity: float = (
        0.0  # concern x kind: what it passes on to work citing it (see severity.py)
    )
    inherited: float = (
        0.0  # how much of its problem the paper inherits through its citations
    )
    # The paper's own references its paths come through: itself when the paper cites it.
    via: list[str] = Field(default_factory=list)

    @property
    def reason(self) -> str | None:
        """Why a work with no finding of its own is flagged (see severity.citing_of)."""
        return CITING_WORDS.get(self.citing or "")

    @property
    def surname(self) -> str | None:
        if not self.first_author:
            return None
        return self.first_author.replace(",", " ").split()[-1]

    @property
    def short(self) -> str:
        who = f"{self.surname} et al." if self.surname else self.doi
        return f"{who} {self.year or ''}".strip()

    @property
    def headline(self) -> str:
        if self.status == "retracted":
            return "RETRACTED"
        return {
            "no_flags": "no flags",
            "least_concern": "least concern",
            "not_scored": "not scored",
        }.get(self.status, self.status)


class Reference(BaseModel):
    """One of the paper's own references that leads on to discredited work."""

    doi: str
    short: str
    status: str
    is_review: bool = False


class Dossier(BaseModel):
    schema_version: int = SCHEMA_VERSION
    doi: str
    found: bool
    data_version: str | None = None
    paper: Work | None = None
    flagged_references_total: int = 0
    direct: list[Work] = Field(default_factory=list)  # flagged works it cites
    discredited: list[Work] = Field(
        default_factory=list
    )  # all it leads back to, gravest first
    inherited_concern: float = (
        0.0  # noisy-OR: chance some of its cited support is compromised
    )
    references_from: str = (
        "intellicat"  # or "intellicat+openalex": where the walk's links came from
    )
    # Built when full reference lists were wanted, and whether OpenAlex answered in full (or
    # has no record of the paper). A list cut short is used, and looked up again next process.
    references_wanted: bool = False
    references_complete: bool = False
    # The paper's references that lead on to discredited works, by DOI (see Work.via).
    references: dict[str, Reference] = Field(default_factory=dict)
    retrieved: str | None = None  # UTC time (ISO) the records were fetched

    def through(self, w: Work) -> list[Reference]:
        """The paper's references, other than `w` itself, that its paths to `w` come through."""
        return [
            self.references[d] for d in w.via if d != w.doi and d in self.references
        ]

    def cites(self, w: Work) -> bool:
        return w.doi in w.via


# Weight of one citation path by depth: a direct citation carries more than a second-hand one.
DEPTH_WEIGHT = {
    1: 0.10,
    2: 0.015,
}  # calibrated together with the thresholds in field.py
# A review passes on what it cites at get_config().review_relay (INTELLICAT_REVIEW_RELAY, default
# 1): it adds no evidence of its own, but it gathers and passes on the claims of what it cites.


def inherited_from(severity: float, paths_by_depth: dict[int, float]) -> float:
    """Noisy-OR over citation paths: each path independently may carry the work's problem."""
    keep = 1.0
    for depth, n in paths_by_depth.items():
        keep *= (1 - severity * DEPTH_WEIGHT.get(depth, 0.0)) ** n
    return 1 - keep


def _work(ev: dict[str, Any]) -> Work:
    date = ev.get("publication_date") or ""
    authors = ev.get("authors") or []
    return Work(
        doi=ev["doi"],
        title=ev.get("title"),
        year=int(date[:4]) if date[:4].isdigit() else None,
        first_author=authors[0].get("author_name") if authors else None,
        last_author=authors[-1].get("author_name") if authors else None,
        venue=(ev.get("source") or {}).get("source_display_name"),
        status=status_of(ev),
        cci=ev.get("cci"),
        nri=ev.get("nri"),
        basis=basis_of(ev),
        modes=modes_of(ev),
        premise=premise_of(ev),
        citing=citing_of(ev),
        review_similarity=ev.get("review_similarity"),
        is_review=is_review(ev),
        concern=concern_of(ev),
    )


def _flagged_refs(ev: dict[str, Any]) -> tuple[list[str], int]:
    lst = (ev.get("integrity") or {}).get("flagged_references") or {}
    items = lst.get("items") if isinstance(lst, dict) else None
    dois = [
        x["doi"].lower()
        for x in items or []
        if isinstance(x, dict) and isinstance(x.get("doi"), str)
    ]
    total = lst.get("total") if isinstance(lst, dict) else None
    return dois, total if isinstance(total, int) else len(dois)


# --- API ---------------------------------------------------------------------------------------


class ScoreClient(Protocol):
    """What the walk needs from a client: evidence records for DOIs, keyed by normalized DOI."""

    async def score(self, dois: list[str]) -> dict[str, dict[str, Any]]: ...


def _retry_after(resp: httpx.Response) -> float:
    """Retry-After (seconds; 1 if absent) with a little jitter, as the API asks of clients."""
    try:
        wait = float(resp.headers.get("Retry-After", ""))
    except ValueError:
        wait = 1.0
    return max(wait, 0.0) + random.uniform(0.0, 0.5)


class _Limiter:
    """At most `concurrent` requests at once, started at most `per_second` a second."""

    def __init__(self, per_second: float, concurrent: int) -> None:
        self._slots = asyncio.Semaphore(concurrent)
        self._interval = 1.0 / per_second
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> None:
        await self._slots.acquire()
        async with self._lock:
            loop = asyncio.get_running_loop()
            wait = self._next - loop.time()
            self._next = max(self._next, loop.time()) + self._interval
        if wait > 0:
            await asyncio.sleep(wait)

    async def __aexit__(self, *_: object) -> None:
        self._slots.release()


# Asyncio primitives belong to one event loop: keep them per loop, and let them go with it.
_limiters: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[float, int], _Limiter]
] = weakref.WeakKeyDictionary()


def _limiter() -> _Limiter:
    """One limiter per event loop and setting, shared by every client in the process."""
    cfg = get_config()
    key = (cfg.max_requests_per_second, cfg.max_concurrent_requests)
    per_loop = _limiters.setdefault(asyncio.get_running_loop(), {})
    if key not in per_loop:
        per_loop[key] = _Limiter(*key)
    return per_loop[key]


_WARNED_HTTP: set[str] = set()


def _warn_if_plain_http(base_url: str) -> None:
    """The key travels in a header: say so once if it would go unencrypted off this machine."""
    host = httpx.URL(base_url).host
    if (
        base_url.startswith("http://")
        and host not in {"localhost", "127.0.0.1", "::1"}
        and base_url not in _WARNED_HTTP
    ):
        _WARNED_HTTP.add(base_url)
        logger.warning(
            f"Intellicat: {base_url} is plain http; the API key would be sent unencrypted."
        )


class IntellicatClient:
    """A minimal async client for /api/v1/score/batch.

    Paced on the client side within the API's limits; repeats a request the API turned away
    (429, 503: nothing was processed or billed) after Retry-After, and one that timed out.
    """

    def __init__(
        self,
        key: str,
        base_url: str | None = None,
        timeout: float = REQUEST_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        base_url = base_url or get_config().base_url
        _warn_if_plain_http(base_url)
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"X-API-Key": key},
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._client.aclose()

    async def _post(self, dois: list[str]) -> list[dict[str, Any]]:
        """One batch request, repeated on 429/503 (after Retry-After) and on a timeout."""
        for attempt in range(RETRIES):
            last = attempt == RETRIES - 1
            try:
                async with _limiter():
                    resp = await self._client.post(
                        "/api/v1/score/batch", json={"dois": dois, "metadata": True}
                    )
            except httpx.TimeoutException:
                if last:
                    raise
                continue
            if resp.status_code in RETRY_STATUSES and not last:
                await asyncio.sleep(_retry_after(resp))
                continue
            if resp.is_error:
                logger.warning(
                    f"Intellicat: score/batch failed with HTTP {resp.status_code}"
                    f" after {attempt + 1} attempt(s)"
                )
            resp.raise_for_status()
            try:
                results = resp.json()["results"]
            except (ValueError, KeyError, TypeError) as e:
                raise IntellicatError(
                    "score/batch returned an unreadable response"
                ) from e
            if not isinstance(results, list):
                raise IntellicatError("score/batch returned no list of results")
            return results
        return []

    async def score(self, dois: list[str]) -> dict[str, dict[str, Any]]:
        """The evidence records of the DOIs Intellicat holds, keyed by normalized DOI."""
        unique = list(dict.fromkeys(dois))
        chunks = [unique[i : i + BATCH] for i in range(0, len(unique), BATCH)]
        out: dict[str, dict[str, Any]] = {}
        for results in await asyncio.gather(*(self._post(c) for c in chunks)):
            for r in results:
                if not isinstance(r, dict) or not r.get("hit"):
                    continue
                doi = r.get("normalized_doi")
                record = r.get("evidence")
                if isinstance(doi, str) and isinstance(record, dict):
                    record.setdefault("doi", doi)
                    out[doi.lower()] = record
                    note_served_version(record)
        return out


# --- the data version Intellicat serves ---------------------------------------------------------

_served: dict[str, str] = {}  # the cache directory -> the newest data version seen


def _version_path() -> Path:
    return cache_dir() / "data_version.json"


def _version_of(record: dict[str, Any]) -> str | None:
    v = (record.get("integrity") or {}).get("data_version") or (
        record.get("_meta") or {}
    ).get("data_version")
    return v if isinstance(v, str) and v else None


def note_served_version(record: dict[str, Any]) -> None:
    """Remember the data version a response came from; kept on disk for the next process."""
    v = _version_of(record)
    if v and served_version() != v:
        _served[str(cache_dir())] = v
        if get_config().caching:  # otherwise nothing goes to disk
            write_atomic(
                _version_path(), json.dumps({"data_version": v, "seen": now()})
            )


def served_version() -> str | None:
    """The data version Intellicat served last, as far as this cache has seen."""
    key = str(cache_dir())
    if key not in _served and get_config().caching:
        try:
            v = json.loads(_version_path().read_text(encoding="utf-8")).get(
                "data_version"
            )
        except (OSError, ValueError, AttributeError):
            v = None
        if isinstance(v, str) and v:
            _served[key] = v
    return _served.get(key)


async def build_dossier(
    client: ScoreClient, doi: str, depth: int = 2, all_references: bool = False
) -> Dossier:
    """Walk the paper's citations `depth` steps back.

    With `all_references`, the first step follows the paper's full reference list from OpenAlex,
    so the second step can pass through references that are not flagged themselves; otherwise
    every step follows the flagged references Intellicat lists. Later steps always follow
    Intellicat's lists: what lies beyond is judged, and linked, by Intellicat alone.
    """
    doi = doi.lower()
    root = (await client.score([doi])).get(doi)
    if root is None:
        return Dossier(doi=doi, found=False, retrieved=now())
    refs, refs_total = _flagged_refs(root)
    full = await openalex.reference_dois(doi) if all_references else None
    first = list(dict.fromkeys([*refs, *(full or [])]))
    works: dict[str, dict[str, Any]] = {doi: root}
    paths: dict[str, float] = collections.defaultdict(float, {doi: 1.0})
    depths: dict[str, set[int]] = collections.defaultdict(set)
    by_depth: dict[str, dict[int, float]] = collections.defaultdict(
        lambda: collections.defaultdict(float)
    )
    relay = get_config().review_relay
    via: dict[str, set[str]] = collections.defaultdict(
        set
    )  # the paper's references en route
    level = [doi]
    for step in range(1, depth + 1):
        edges = [
            (src, d)
            for src in level
            for d in (first if src == doi else _flagged_refs(works[src])[0])
        ]
        works |= await client.score([d for _, d in edges if d not in works])
        concerning: dict[str, float] = collections.defaultdict(float)
        passing: dict[str, float] = collections.defaultdict(
            float
        )  # leads on, clean or not
        for src, d in edges:
            if d not in works or d == doi:
                continue
            carried = paths[src] * (
                relay if src != doi and is_review(works[src]) else 1.0
            )
            via[d] |= {d} if src == doi else via[src]
            if status_of(works[d]) in CONCERN:
                concerning[d] += carried
                depths[d].add(step)
                by_depth[d][step] += carried
            passing[d] += carried
        for d, n in concerning.items():
            paths[d] += n
        # Clean references count as paths onward (they have nothing of their own to pass on).
        for d, n in passing.items():
            if d not in concerning:
                paths[d] += n
        level = list(passing if full is not None and step == 1 else concerning)

    def view(d: str) -> Work:
        ev = works[d]
        w = _work(ev)
        w.paths, w.depths = paths[d], sorted(depths[d])
        w.paths_by_depth = dict(by_depth[d])
        w.severity = severity_of(ev)
        w.inherited = inherited_from(w.severity, w.paths_by_depth)
        w.via = sorted(via[d])
        return w

    direct = [view(d) for d in first if d in works and status_of(works[d]) in CONCERN]
    direct.sort(
        key=lambda w: (w.status != "retracted", not w.basis, -(w.nri or 0), w.doi)
    )
    # Discredited: works whose own findings discredit them (not reviews, not premise-only ones).
    discredited = [
        view(d) for d in by_depth if works.get(d) and severity_of(works[d]) > 0
    ]
    # (a review is discredited only by its own public record: see severity.severity_of)
    discredited.sort(key=lambda w: (-w.inherited, w.status != "retracted", w.doi))
    keep = 1.0
    for w in discredited:
        keep *= 1 - w.inherited
    en_route = {r for w in discredited for r in w.via}
    references = {
        r: Reference(
            doi=r,
            short=_work(works[r]).short,
            status=status_of(works[r]),
            is_review=is_review(works[r]),
        )
        for r in sorted(en_route)
        if r in works
    }
    integrity = root.get("integrity") or {}
    return Dossier(
        doi=doi,
        found=True,
        data_version=integrity.get("data_version")
        or (root.get("_meta") or {}).get("data_version"),
        paper=_work(root),
        flagged_references_total=refs_total,
        direct=direct,
        discredited=discredited,
        inherited_concern=1 - keep,
        references_from="intellicat+openalex" if full is not None else "intellicat",
        references_wanted=all_references,
        references_complete=all_references and openalex.complete(doi),
        references=references,
        retrieved=now(),
    )


# --- caching (one walk per paper, also across processes) ---------------------------------------

_memo: dict[str, Dossier] = {}
_locks: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()


def _lock(doi: str) -> asyncio.Lock:
    """One lock per DOI and event loop (a lock cannot be shared between loops)."""
    return _locks.setdefault(asyncio.get_running_loop(), {}).setdefault(
        doi, asyncio.Lock()
    )


# With INTELLICAT_CACHE_DAYS=0: the dossiers read live for the answer being made.
_live: dict[str, Dossier] = {}


def _answer_seconds() -> float:
    """The longest one answer's lookups may take; uncached records are held no longer.

    An answer that never completes never calls forget_answer, so this bound applies anyway.
    """
    cfg = get_config()
    return cfg.lookup_timeout + cfg.brief_timeout


def forget_answer() -> None:
    """The answer is made: with caching off, what was read for it is dropped."""
    if not get_config().caching:
        _live.clear()
        _served.clear()
        openalex.clear_memory_cache()
        for key in [k for k, v in _identities.items() if v.get("doi") is None]:
            del _identities[key]  # "no record" is asked again for the next answer


def clear_memory_cache() -> None:
    """Forget dossiers and identities held in memory (the disk cache stays)."""
    _memo.clear()
    _live.clear()
    _served.clear()
    _identities.clear()


def _cache_path(doi: str) -> Path:
    return cache_dir() / (re.sub(r"[^a-z0-9._-]+", "_", doi.lower()) + ".json")


def _load(path: Path) -> Dossier | None:
    """A cached dossier, or None if absent, unreadable or from another schema version."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Read the version from the file itself: an entry written before versions existed has
        # none, and the model's default would pass it off as current.
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            return None
        return Dossier.model_validate(data)
    except (OSError, ValueError):
        logger.warning(f"Intellicat: ignoring unreadable cache entry {path.name}")
        return None


def cached_dossier(doi: str) -> Dossier | None:
    """The dossier already built for `doi`, in memory or on disk, expired or not.

    Never calls the API. Used only to plan requests: anything shown to a model goes through
    `get_dossier`, which refetches expired records.
    """
    doi = doi.lower()
    return _memo.get(doi) or _load(_cache_path(doi))


def _sufficient(d: Dossier, all_references: bool, *, in_memory: bool) -> bool:
    """Whether `d` was built from what is wanted: with full reference lists, if they are.

    In memory, a dossier built when full lists were wanted serves this process, even if
    OpenAlex cut the list short; from disk, only one built from a list looked up in full.
    """
    if not all_references or not d.found:
        return True
    return d.references_wanted if in_memory else d.references_complete


def _fresh(d: Dossier, data_version: str | None) -> bool:
    """Fetched within INTELLICAT_CACHE_DAYS (at most 30), from the current data version.

    "No record" stands for INTELLICAT_NO_RECORD_RETRY_HOURS. The current version is
    `data_version` if given, else the newest any response has carried (`served_version`).
    """
    if not d.found:
        return not no_record_stale(d.retrieved)
    data_version = data_version or served_version()
    if data_version and d.data_version and d.data_version != data_version:
        return False
    return not expired(d.retrieved)


def _usable(
    d: Dossier | None,
    all_references: bool,
    data_version: str | None,
    *,
    in_memory: bool,
) -> bool:
    return (
        d is not None
        and _sufficient(d, all_references, in_memory=in_memory)
        and _fresh(d, data_version)
    )


async def get_dossier(
    doi: str, all_references: bool | None = None, data_version: str | None = None
) -> Dossier | None:
    """The paper's dossier, cached.

    `all_references` defaults to whether OpenAlex is enabled. A cached dossier is rebuilt once
    older than INTELLICAT_CACHE_DAYS, or when it was built from another data version than the
    one Intellicat now serves (`data_version`, else the newest any response has carried). With
    INTELLICAT_CACHE_DAYS=0 nothing goes to disk: records are read live once per answer, and
    held no longer than one answer may take (lookup and brief time limits).

    Raises httpx.HTTPError or IntellicatError when the API cannot be used; callers that must
    not fail (the citation notes, the brief) catch them.
    """
    key = api_key()
    if not key:
        logger.warning(
            "INTELLICAT_API_KEY is not set; questions are answered without Intellicat notes."
        )
        return None
    if all_references is None:
        all_references = openalex.enabled()
    doi = doi.lower()
    caching = get_config().caching
    async with _lock(doi):
        if not caching:  # read live, once per answer
            if (
                (live := _live.get(doi)) is not None
                and _sufficient(live, all_references, in_memory=True)
                and (seconds := age(live.retrieved)) is not None
                and seconds <= _answer_seconds()
            ):
                return live
            async with IntellicatClient(key) as client:
                live = await build_dossier(client, doi, all_references=all_references)
            _live[doi] = live
            return live
        memo = _memo.get(doi)
        if memo is not None and _usable(
            memo, all_references, data_version, in_memory=True
        ):
            return memo
        path = _cache_path(doi)
        cached = _load(path)
        if cached is not None and _usable(
            cached, all_references, data_version, in_memory=False
        ):
            _memo[doi] = cached
            return cached
        async with IntellicatClient(key) as client:
            dossier = await build_dossier(client, doi, all_references=all_references)
        write_atomic(path, dossier.model_dump_json(indent=1))
        _memo[doi] = dossier
        return dossier


def _registry_path() -> Path:
    return cache_dir() / "dockeys.json"


def _registry() -> dict[str, Any]:
    """File MD5 -> what the paper was identified as; empty when absent or unreadable."""
    path = _registry_path()
    try:
        reg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        logger.warning(
            "Intellicat: ignoring an unreadable DOI registry; it will be rebuilt."
        )
        return {}
    return reg if isinstance(reg, dict) else {}


# File MD5 -> what the paper was identified as, for this process. With INTELLICAT_CACHE_DAYS=0
# this is all there is: a paper identified for the evidence is the same paper at answer time.
_identities: dict[str, dict[str, Any]] = {}


def remember_identity(dockey: str, doi: str | None) -> None:
    """Record what a paper was identified as: its DOI, or None for "Intellicat has no record".

    Keyed by the file's MD5 (PaperQA's default dockey). Identifiers only, no Intellicat data. A
    DOI is trusted for INTELLICAT_CACHE_DAYS, like any record; "no record" for
    INTELLICAT_NO_RECORD_RETRY_HOURS. Concurrent writers may each drop the other's newest
    entry; that paper is then identified again.
    """
    entry = {"doi": doi, "checked": now()}
    _identities[dockey] = entry
    if get_config().caching:
        reg = _registry()
        reg[dockey] = entry
        write_atomic(_registry_path(), json.dumps(reg, indent=1))


def known_identity(dockey: str) -> tuple[bool, str | None]:
    """(whether the paper's identity is known and current, its DOI or None)."""
    caching = get_config().caching
    entry = _identities.get(dockey) or (_registry().get(dockey) if caching else None)
    # Entries from earlier versions (bare strings, or without "checked") were not verified
    # against the paper's title: identify those papers again.
    if not isinstance(entry, dict):
        return False, None
    doi = entry.get("doi")
    checked = entry.get("checked")
    if not isinstance(doi, str):  # "no record"
        if not caching:  # stands until the answer is made (forget_answer)
            return dockey in _identities, None
        return (False, None) if no_record_stale(checked) else (True, None)
    # A DOI identified in this process stands for the process even uncached: it is an
    # identifier, and the records themselves are read live.
    if caching and expired(checked):
        return False, None
    return True, doi


def doi_for_dockey(dockey: str) -> str | None:
    return known_identity(dockey)[1]


def variants(doi: str) -> list[str]:
    """The DOI, then the DOI cut after its last digit.

    PDF text often runs a DOI into the next word: '10.5555/abc19323article'.
    """
    out = [doi.lower()]
    if m := re.match(r"(.*\d)[a-z]{3,}$", out[0]):
        out.append(m.group(1))
    return out


def own_doi_order(proposed: list[str], hits: dict[str, dict[str, Any]]) -> list[str]:
    """The proposed DOIs Intellicat knows, in order, with notices last.

    A paper's page may print the DOI of a retraction or correction notice about it.
    """
    notices = {
        (ev.get("retraction_notice_doi") or "").lower()
        for ev in hits.values()
        if ev.get("retraction_notice_doi")
    } | {
        d
        for d, ev in hits.items()
        if re.match(
            r"(retraction|correction|erratum|expression of concern)\b",
            (ev.get("title") or "").strip(),
            re.IGNORECASE,
        )
    }
    known = [c for c in proposed if c in hits]
    return [c for c in known if c not in notices] + [c for c in known if c in notices]


__all__ = [
    "Dossier",
    "IntellicatError",
    "Work",
    "build_dossier",
    "cached_dossier",
    "get_dossier",
]
