"""Intellicat records attached to papers at question time, never written into their text.

Before evidence is gathered, each paper in the collection is identified (identity.py) and a
short note on its Intellicat record is appended to its citation, ⟦Intellicat: …⟧. PaperQA puts
a paper's citation into the prompt that summarizes each excerpt (as it does with its own
"RETRACTED ARTICLE" mark), so the summary model reads the note as information about the
source, apart from the source's own text. When the answer context is built, the serializer
puts the notes on the copies of the papers that the evidence carries (PaperQA copies them, and
may rebuild their citations), then takes them off again, so the reference list shows the
papers' own citations and each piece of evidence carries the record as data instead
(`Context.intellicat`, see `record_of`).

Notes are made from records at most INTELLICAT_CACHE_DAYS old, and never stored: each pass
first takes every old note off, and once the answer is made all notes come off the collection.
One place applies notes (`_set_notes`), and a collection has at most one annotation pass in
flight: a second caller waits for it instead of starting another.

Agent: `intellicat_settings()` registers `annotate_state` as a `gather_evidence_initialized`
callback and `clear_state` as a `gen_answer_completed` one. `Docs` API:
`async with annotated(docs): await docs.aquery(...)`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
from collections.abc import AsyncGenerator, Awaitable, Iterable, Sequence
from itertools import starmap
from typing import TYPE_CHECKING, Any, TypeVar

from .config import get_config
from .dossier import (
    Dossier,
    forget_answer,
    get_dossier,
    known_identity,
    remember_identity,
)
from .identity import identify_paper
from .notes import CLOSE, OPEN, full_note

if TYPE_CHECKING:
    from paperqa import Docs
    from paperqa.types import Context, Doc

logger = logging.getLogger(__name__)
T = TypeVar("T")

MARK = f" {OPEN}"  # what separates a citation from the note appended to it
FIRST_CHUNKS = 2  # a paper is identified from its first chunks
RECORD_FIELD = "intellicat"  # the extra field on Context that holds the record


def _key(doc: Doc) -> str:
    """The registry key: the file's MD5 (PaperQA's `content_hash`, else its default dockey)."""
    return str(getattr(doc, "content_hash", None) or doc.dockey)


def strip_note(citation: str) -> str:
    return citation.split(MARK, 1)[0]


def _set_note(doc: Doc, note: str) -> None:
    """The one place a citation's note is set or taken off ("" takes it off)."""
    base = strip_note(doc.citation)
    doc.citation = f"{base} {note}" if note else base


async def paper_doi(doc: Doc, chunks: Sequence[str]) -> str | None:
    """The paper's own DOI, identified once per cache period ("no record" included)."""
    known, doi = known_identity(_key(doc))
    if known:
        return doi
    doi = await identify_paper(
        doc, chunks
    )  # raises if it could not be checked: not kept
    remember_identity(_key(doc), doi)
    if doi is None:
        logger.info(f"Intellicat: no record identified for {doc.docname}.")
    return doi


async def dossier_of(doc: Doc, chunks: Sequence[str] = ()) -> Dossier | None:
    """The paper's dossier (records at most INTELLICAT_CACHE_DAYS old), or None if unknown."""
    doi = await paper_doi(doc, chunks)
    return await get_dossier(doi) if doi else None


# Lookups that outlived their time limit: they finish in the background, so what they paid for
# is cached for the next pass. Held here so they are not garbage-collected meanwhile.
_background: set[asyncio.Future[Any]] = set()


def _finished(task: asyncio.Future[Any]) -> None:
    _background.discard(task)
    if not task.cancelled() and (e := task.exception()) is not None:
        logger.warning(f"Intellicat: a background lookup failed: {type(e).__name__}.")


async def within_limit(work: Awaitable[T], seconds: float | None = None) -> T:
    """`work`, or TimeoutError after `seconds`; on a timeout the work goes on in the background.

    `seconds` defaults to INTELLICAT_LOOKUP_TIMEOUT.
    """
    task = asyncio.ensure_future(work)
    limit = get_config().lookup_timeout if seconds is None else seconds
    try:
        return await asyncio.wait_for(asyncio.shield(task), limit)
    finally:
        if not task.done():  # timed out, or the caller was canceled: let it finish
            _background.add(task)
            task.add_done_callback(_finished)


async def note_for(doc: Doc, chunks: Sequence[str] = ()) -> str:
    """The paper's note, or "" (no record, nothing to say, or the lookup failed or timed out)."""
    try:
        dossier = await within_limit(dossier_of(doc, chunks))
    except Exception as e:  # a note is optional; the question must go on
        logger.warning(
            f"Intellicat: no note for {doc.docname}: {type(e).__name__}"
            f"{' (timed out)' if isinstance(e, TimeoutError) else ''}."
        )
        return ""
    return full_note(dossier) if dossier else ""


def _papers(docs: Docs) -> dict[str, tuple[list[Doc], list[str]]]:
    """Each paper's Doc objects (a collection may hold copies) and its first chunks' text."""
    out: dict[str, tuple[list[Doc], list[str]]] = {}
    for doc in docs.docs.values():
        out.setdefault(str(doc.dockey), ([], []))[0].append(doc)
    for t in docs.texts:
        objs, chunks = out.setdefault(str(t.doc.dockey), ([], []))
        if not any(o is t.doc for o in objs):
            objs.append(t.doc)
        if len(chunks) < FIRST_CHUNKS:
            chunks.append(t.text)
    return out


def _set_notes(docs: Docs, notes: dict[str, str]) -> int:
    """Set every paper's note at once (no await in between); papers not in `notes` get none."""
    for dockey, (objs, _) in _papers(docs).items():
        for doc in objs:
            _set_note(doc, notes.get(dockey, ""))
    return sum(bool(n) for n in notes.values())


# A collection's pass in flight, by id(docs), with the clear generation it started in; and how
# many times each collection's notes were cleared. The counts are never reset: a pass still in
# flight compares against its own generation (one small int per collection ever annotated).
_passes: dict[int, tuple[asyncio.Future[int], int]] = {}
_cleared: dict[int, int] = {}


def clear_notes(docs: Docs) -> None:
    """Take every Intellicat note off the collection, including from a pass still in flight."""
    _cleared[id(docs)] = _cleared.get(id(docs), 0) + 1
    _set_notes(docs, {})
    forget_answer()


async def _annotate(docs: Docs, generation: int) -> int:
    _set_notes(docs, {})  # a note is never older than this pass
    if not get_config().active:
        return 0
    papers = _papers(docs)
    found = await asyncio.gather(
        *(note_for(objs[0], chunks) for objs, chunks in papers.values())
    )
    if _cleared.get(id(docs), 0) != generation:  # cleared meanwhile: the answer is made
        return 0
    return _set_notes(docs, dict(zip(papers, found, strict=True)))


async def annotate_docs(docs: Docs) -> int:
    """Put each paper's Intellicat note on its citation; returns how many carry one.

    Old notes come off first, and a paper whose lookup fails or times out is left plain. A
    call while a pass is in flight for the same collection joins that pass, unless the notes
    were cleared since it started (it will set none). Without a key it only takes old notes off.
    """
    key = id(docs)
    generation = _cleared.get(key, 0)
    if key in _passes:
        running, started = _passes[key]
        if (
            not running.done()
            and started == generation
            and running.get_loop() is asyncio.get_running_loop()
        ):
            return await asyncio.shield(running)
    task = asyncio.ensure_future(_annotate(docs, generation))
    _passes[key] = (task, generation)
    try:
        return await asyncio.shield(task)
    finally:
        if key in _passes and _passes[key][0] is task and task.done():
            del _passes[key]


@contextlib.asynccontextmanager
async def annotated(docs: Docs) -> AsyncGenerator[int]:
    """`async with annotated(docs): await docs.aquery(...)`: notes on, then off, even on error."""
    try:
        yield await annotate_docs(docs)
    finally:
        clear_notes(docs)


async def annotate_state(state: Any) -> None:
    """PaperQA agent callback (`gather_evidence_initialized`): annotate the session's papers."""
    try:
        await annotate_docs(state.docs)
    except Exception:  # never let the notes break the agent
        logger.exception("Intellicat: could not annotate the papers")


async def clear_state(state: Any) -> None:  # noqa: RUF029  # PaperQA awaits callbacks
    """PaperQA agent callback (`gen_answer_completed`): no note outlives the answer."""
    try:
        clear_notes(state.docs)
    except Exception:
        logger.exception("Intellicat: could not take the notes off")


def record_of(d: Dossier) -> dict[str, Any]:
    """The structured record an application gets with each piece of evidence."""
    p = d.paper
    return {
        "doi": d.doi,
        "found": d.found,
        "status": p.status if p else None,
        "cci": p.cci if p else None,
        "basis": list(p.basis) if p else [],
        "reason": p.reason if p else None,  # flagged for what it cites alone: how
        "premise": list(p.premise) if p else [],
        "flagged_references_total": d.flagged_references_total,
        "flagged_references": [
            {"doi": w.doi, "short": w.short, "status": w.status} for w in d.direct
        ],
        "discredited_works": [
            {
                "doi": w.doi,
                "short": w.short,
                "status": w.status,
                "depths": list(w.depths),
                "inherited": w.inherited,
            }
            for w in d.discredited
        ],
        "inherited_concern": d.inherited_concern,
        "data_version": d.data_version,
        "retrieved": d.retrieved,
        "source": "Intellicat",
    }


async def _dossiers(docs: Iterable[Doc]) -> dict[str, Dossier | None]:
    """The dossiers of already-identified papers, by registry key; None where there is none."""
    by_key = {_key(d): d for d in docs}
    out: dict[str, Dossier | None] = dict.fromkeys(by_key)

    async def one(key: str, doc: Doc) -> None:
        if not (doi := known_identity(key)[1]):
            return
        try:
            out[key] = await within_limit(get_dossier(doi))
        except Exception as e:  # the note and record are extra; the answer must go on
            logger.warning(
                f"Intellicat: no record for {doc.docname}: {type(e).__name__}."
            )

    await asyncio.gather(*starmap(one, by_key.items()))
    return out


async def note_contexts(contexts: Sequence[Context]) -> dict[str, Dossier | None]:
    """Put fresh notes on the evidence's own copies of the papers, before the context is built.

    PaperQA copies a paper into each piece of evidence, and the copy of a paper with metadata
    rebuilds its citation, losing any note. The notes come from records at most
    INTELLICAT_CACHE_DAYS old, whatever the collection's citations still carry.
    """
    if not get_config().active:
        for c in contexts:
            _set_note(c.text.doc, "")
        return {}
    dossiers = await _dossiers(c.text.doc for c in contexts)
    for c in contexts:
        d = dossiers.get(_key(c.text.doc))
        _set_note(c.text.doc, full_note(d) if d else "")
    return dossiers


def finish_contexts(
    contexts: Sequence[Context], dossiers: dict[str, Dossier | None]
) -> None:
    """Take the notes off again, and attach each paper's record to its evidence as data.

    Called once the answer context is built, so the reference list PaperQA then builds shows
    the papers' own citations.
    """
    for c in contexts:
        _set_note(c.text.doc, "")
        if d := dossiers.get(_key(c.text.doc)):
            setattr(c, RECORD_FIELD, record_of(d))  # Context allows extra fields
        elif (
            c.__pydantic_extra__
        ):  # no record now: drop one left from an earlier answer
            c.__pydantic_extra__.pop(RECORD_FIELD, None)


# --- Intellicat as a source of its own -------------------------------------------------------

SOURCE_NAME = "Intellicat"
SOURCE_DOCKEY = "intellicat-records"  # marks the source's Context among the evidence


def is_source(c: Context) -> bool:
    return str(c.text.doc.dockey) == SOURCE_DOCKEY


def source_citation(records: Sequence[dict[str, Any]]) -> str:
    """The reference-list entry: what the information came from, which data, and when."""
    versions = sorted({str(r.get("data_version") or "unversioned") for r in records})
    days = sorted({r["retrieved"][:10] for r in records if r.get("retrieved")})
    when = (
        ""
        if not days
        else (
            f"; retrieved {days[0]}"
            if len(days) == 1
            else f"; retrieved {days[0]} to {days[-1]}"
        )
    )
    plural = "s" if len(versions) > 1 else ""
    return (
        f"Intellicat Runtime credibility records, data version{plural}"
        f" {', '.join(versions)}{when}. https://intellicat.ai"
    )


def source_context(records: Sequence[dict[str, Any]], question: str) -> Context:
    """A Context standing for Intellicat itself, so its information is cited as its own.

    It is added to the session's evidence after the answer context is built, so it takes no
    evidence slot (`answer_max_sources`); PaperQA's reference list resolves its key like any
    other and lists the citation, with the data version and retrieval date.
    """
    from paperqa.types import Context, Doc, Text

    citation = source_citation(records)
    key = hashlib.md5(citation.encode(), usedforsecurity=False).hexdigest()[:8]
    doc = Doc(docname=SOURCE_NAME, citation=citation, dockey=SOURCE_DOCKEY)
    return Context(
        id=f"pqac-{key}",
        context="Credibility records of the sources, from Intellicat.",
        question=question,
        text=Text(text="", name=SOURCE_NAME, doc=doc),
        score=0,  # never selected as evidence if the context is serialized again
    )


def source_header(source: Context) -> str:
    return (
        f"{OPEN}the notes marked ⟦Intellicat: …⟧ and the field brief come from"
        f" {source.text.doc.citation} Cite what they say with ({source.id}); a paper's own"
        f" key is for what the paper reports.{CLOSE}"
    )
