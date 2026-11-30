# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
"""Intellicat records reach the models on the papers' citations, at question time."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import pytest
from conftest import notice, record
from paperqa import Docs, Settings
from paperqa.types import Context, Doc, DocDetails, Text

from paperqa_intellicat import annotate as annotate_module
from paperqa_intellicat import brief as brief_module
from paperqa_intellicat.annotate import (
    MARK,
    annotate_docs,
    annotate_state,
    finish_contexts,
    note_contexts,
)
from paperqa_intellicat.dossier import doi_for_dockey
from paperqa_intellicat.identity import candidates
from paperqa_intellicat.settings import intellicat_settings

pytestmark = pytest.mark.offline

FLAGGED = record("10.5555/paper", cci=40, flagged=["10.5555/bad"])
BAD = record(
    "10.5555/bad",
    retracted=True,
    findings=[notice(reasons=["Falsification/Fabrication of Data"])],
)
CLEAN = record("10.5555/clean", cci=100)


def paper(docs: Docs, key: str, first_chunk: str, doc: Doc | None = None) -> Doc:
    """Add a paper with one chunk, as PaperQA's index would hand it to the agent.

    The chunk starts with the title the fixtures' records give its DOI, as a page would.
    """
    if m := re.search(r"10\.\d{4,9}/[\w.-]+\w", first_chunk):
        first_chunk = f"A study {m.group(0)}\n{first_chunk}"
    doc = doc or Doc(
        docname=key.title(), citation=f"{key.title()} et al. 2020.", dockey=key
    )
    docs.docs[key] = doc
    docs.docnames.add(doc.docname)
    docs.texts.append(Text(text=first_chunk, name=f"{doc.docname} pages 1-1", doc=doc))
    return doc


@pytest.fixture
def served(serve):
    return serve([FLAGGED, BAD, CLEAN])


def test_candidates_put_where_a_paper_names_itself_first() -> None:
    doc = DocDetails(
        docname="X",
        citation="X.",
        dockey="k",
        doi="10.1234/from-metadata",
        file_location="papers/10.5555_abc_def.pdf",
    )
    body = "x " * 2000  # past the head of the first page
    chunks = [
        f"A study. doi: 10.1234/Paper. Funded by 10.13039/501100000780.\n{body}"
        " As shown before (doi:10.9999/cited), and 10.4321/footer",
        f"{body} 10.4321/footer. More: 10.9999/other-cited.",
    ]
    assert candidates(doc, chunks) == [
        "10.5555/abc/def",  # file name
        "10.1234/paper",  # head of the first page
        "10.4321/footer",  # a running footer: on more than one page
        "10.9999/cited",  # elsewhere in the first chunks: must pass the title check
        "10.9999/other-cited",
        "10.1234/from-metadata",  # last: PaperQA's title lookup can match another record
    ]  # never a funder id


def test_the_metadata_doi_is_kept_when_the_page_cites_many() -> None:
    doc = DocDetails(docname="X", citation="X.", dockey="k", doi="10.1234/meta")
    chunks = [" ".join(f"10.9999/ref{i}" for i in range(40))]
    got = candidates(doc, chunks)
    assert len(got) == 20
    assert got[-1] == "10.1234/meta"


@pytest.mark.asyncio
async def test_a_flagged_paper_gets_a_note_on_its_citation(served) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "A study. doi: 10.5555/paper. Results.")
    assert await annotate_docs(docs) == 1
    assert doc.citation.startswith(f"Flagged et al. 2020.{MARK}credibility record for")
    assert "10.5555/bad" not in docs.texts[0].text  # the paper's own text is untouched
    assert docs.texts[0].text.endswith("A study. doi: 10.5555/paper. Results.")
    # What PaperQA puts into the summary prompt and the answer context:
    assert MARK in doc.formatted_citation
    assert doi_for_dockey("flagged") == "10.5555/paper"


@pytest.mark.asyncio
async def test_the_note_reaches_paperqas_citation_for_doc_details(served) -> None:
    docs = Docs()
    doc = DocDetails(
        docname="Paper2020",
        citation="Paper et al. 2020.",
        dockey="dd",
        doi="10.5555/paper",
        citation_count=12,
        source_quality=2,
    )
    paper(
        docs,
        "dd",
        "A study 10.5555/paper\nNo DOI in the text, only the title.",
        doc=doc,
    )
    assert await annotate_docs(docs) == 1
    assert MARK in doc.formatted_citation
    assert "This article has 12 citations" in doc.formatted_citation


@pytest.mark.asyncio
async def test_annotating_again_replaces_the_note(served) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    first, requests = doc.citation, len(served.requests)
    await annotate_docs(docs)
    assert doc.citation == first
    assert doc.citation.count(MARK) == 1
    assert len(served.requests) == requests  # identified once, record cached


@pytest.mark.asyncio
async def test_every_copy_of_a_paper_is_annotated(served) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    copy = doc.model_copy()
    docs.texts.append(Text(text="More.", name="Flagged pages 2-2", doc=copy))
    await annotate_docs(docs)
    assert MARK in copy.citation


@pytest.mark.asyncio
async def test_clean_and_unknown_papers_keep_their_citation(served) -> None:
    docs = Docs()
    clean = paper(docs, "clean", "doi: 10.5555/clean")
    unknown = paper(docs, "unknown", "doi: 10.5555/nowhere")
    assert await annotate_docs(docs) == 0
    assert clean.citation == "Clean et al. 2020."
    assert unknown.citation == "Unknown et al. 2020."
    assert doi_for_dockey("clean") == "10.5555/clean"  # known, just nothing to say


@pytest.mark.asyncio
async def test_without_a_key_nothing_happens() -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    assert await annotate_docs(docs) == 0
    assert doc.citation == "Flagged et al. 2020."


@pytest.mark.asyncio
async def test_a_failed_or_slow_lookup_leaves_the_citation_plain(
    api_key: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(doc, chunks=()):
        raise RuntimeError("down")

    async def slow(doc, chunks=()):
        await asyncio.sleep(5)

    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    monkeypatch.setattr(annotate_module, "dossier_of", broken)
    with caplog.at_level(logging.WARNING):
        assert await annotate_docs(docs) == 0
    assert doc.citation == "Flagged et al. 2020."
    assert "no note for Flagged: RuntimeError" in caplog.text

    monkeypatch.setenv("INTELLICAT_LOOKUP_TIMEOUT", "0.05")
    monkeypatch.setattr(annotate_module, "dossier_of", slow)
    with caplog.at_level(logging.WARNING):
        assert await annotate_docs(docs) == 0
    assert "(timed out)" in caplog.text


@pytest.mark.asyncio
async def test_the_agent_callback_never_raises(
    api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(docs):
        raise RuntimeError("bug")

    monkeypatch.setattr(annotate_module, "annotate_docs", broken)

    class State:
        docs = Docs()

    await annotate_state(State())


def context(doc: Doc) -> Context:
    return Context(
        context="Summary.",
        question="q",
        text=Text(text="t", name=f"{doc.docname} pages 1-1", doc=doc),
        score=8,
    )


@pytest.mark.asyncio
async def test_finishing_takes_the_note_off_and_attaches_the_record(served) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    ctx = context(doc)
    finish_contexts([ctx], await note_contexts([ctx]))
    assert (
        doc.citation == "Flagged et al. 2020."
    )  # the reference list shows the plain citation
    rec: dict[str, Any] = ctx.intellicat  # type: ignore[attr-defined]
    assert rec["doi"] == "10.5555/paper"
    assert rec["status"] == "flagged"
    assert rec["flagged_references"][0]["doi"] == "10.5555/bad"
    assert rec["retrieved"]
    assert rec["source"] == "Intellicat"
    assert "intellicat" in ctx.model_dump()  # kept when the session is saved


@pytest.mark.asyncio
async def test_the_serializer_shows_notes_to_the_answer_model_then_cleans_up(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_brief(gathered, used, grouping):
        return ""

    monkeypatch.setattr(brief_module, "field_brief", no_brief)
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    settings = intellicat_settings(Settings())
    ctx = context(doc)
    text = await settings.custom_context_serializer(settings, [ctx], "q", None)
    assert (
        "credibility record for THIS paper" in text
    )  # next to the evidence it qualifies
    assert MARK not in doc.formatted_citation
    assert ctx.intellicat["status"] == "flagged"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_intellicat_is_cited_as_a_source_of_its_own(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperqa.types import PQASession

    async def brief(gathered, used, grouping):
        return "⟦Intellicat field brief: …⟧"

    monkeypatch.setattr(brief_module, "field_brief", brief)
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    settings = intellicat_settings(Settings())
    session = PQASession(question="q")
    session.contexts = [context(doc)]
    text = await settings.custom_context_serializer(
        settings, session.contexts, "q", None
    )
    assert len(session.contexts) == 2
    source = session.contexts[-1]
    assert source.text.doc.citation.startswith(
        "Intellicat Runtime credibility records, data version test; retrieved "
    )
    assert f"Cite what they say with ({source.id})" in text
    assert text.rstrip().endswith(f", {source.id}")  # among PaperQA's valid keys
    paper_key = session.contexts[0].id

    # PaperQA's own reference list resolves the key like any other.
    session.raw_answer = (
        f"It cites a retracted work ({source.id}). It measured X ({paper_key})."
    )
    session.populate_formatted_answers_and_bib_from_raw_answer()
    assert "(Intellicat)" in session.formatted_answer
    assert "data version test" in session.references
    assert MARK not in session.references  # the paper is listed with its plain citation

    # Serializing again (the agent may answer twice) keeps one source entry.
    await settings.custom_context_serializer(settings, session.contexts, "q", None)
    assert sum(c.text.name == "Intellicat" for c in session.contexts) == 1


@pytest.mark.asyncio
async def test_no_source_entry_when_intellicat_says_nothing(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_brief(gathered, used, grouping):
        return ""

    monkeypatch.setattr(brief_module, "field_brief", no_brief)
    docs = Docs()
    doc = paper(docs, "clean", "doi: 10.5555/clean")
    await annotate_docs(docs)
    settings = intellicat_settings(Settings())
    contexts = [context(doc)]
    text = await settings.custom_context_serializer(settings, contexts, "q", None)
    assert len(contexts) == 1
    assert "Intellicat" not in text


@pytest.mark.asyncio
async def test_a_note_never_outlives_a_failed_lookup(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(doc, chunks=()):
        raise RuntimeError("down")

    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    assert await annotate_docs(docs) == 1
    monkeypatch.setattr(annotate_module, "dossier_of", broken)
    assert await annotate_docs(docs) == 0
    assert doc.citation == "Flagged et al. 2020."  # not the note from the last question


@pytest.mark.asyncio
async def test_without_a_key_old_notes_still_come_off(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    monkeypatch.delenv("INTELLICAT_API_KEY")
    assert await annotate_docs(docs) == 0
    assert doc.citation == "Flagged et al. 2020."


@pytest.mark.asyncio
async def test_a_printed_doi_beats_a_same_titled_metadata_record(serve) -> None:
    """The paper's own DOI, printed past the head, beats a same-titled metadata record.

    PaperQA's title lookup can match a conference abstract with the paper's title, while the
    paper prints its own DOI at the foot of its first page.
    """
    title = "Lowering a soluble peptide restores learning in a model organism"
    serve(
        [
            record("10.5555/journal.paper", title=title),
            record("10.5555/meeting.abstract", title=title),
        ]
    )
    doc = DocDetails(
        docname="Poe2014",
        citation="Poe 2014.",
        dockey="md5-poe",
        content_hash="md5-poe",
        doi="10.5555/meeting.abstract",
    )
    first = (
        f"{title}\nAnn Poe, Bo Zoe\n"
        + "Body text. " * 500
        + "DOI:10.5555/journal.paper"
    )
    docs = Docs()
    docs.docs[doc.dockey] = doc
    docs.texts.append(Text(text=first, name="Poe2014 pages 1-2", doc=doc))
    await annotate_docs(docs)
    assert doi_for_dockey("md5-poe") == "10.5555/journal.paper"


@pytest.mark.asyncio
async def test_without_caching_the_answer_still_gets_the_records(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INTELLICAT_CACHE_DAYS=0: nothing kept, but the paper identified is known at answer time."""
    monkeypatch.setenv("INTELLICAT_CACHE_DAYS", "0")
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    assert await annotate_docs(docs) == 1
    ctx = context(doc)
    finish_contexts([ctx], await note_contexts([ctx]))
    assert ctx.intellicat["doi"] == "10.5555/paper"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_a_record_from_an_earlier_answer_does_not_stay(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    await annotate_docs(docs)
    ctx = context(doc)
    finish_contexts([ctx], await note_contexts([ctx]))
    assert ctx.intellicat  # type: ignore[attr-defined]

    async def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("down")

    monkeypatch.setattr(annotate_module, "get_dossier", broken)
    finish_contexts([ctx], await note_contexts([ctx]))  # the next answer: lookup fails
    assert "intellicat" not in ctx.model_dump()


@pytest.mark.asyncio
async def test_a_pass_cleared_in_flight_is_not_joined(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query canceled mid-annotation clears its notes; the next query annotates anew."""
    release = asyncio.Event()
    calls = {"n": 0}
    real = annotate_module.dossier_of

    async def slow_first(doc, chunks=()):
        calls["n"] += 1
        if calls["n"] == 1:
            await release.wait()
        return await real(doc, chunks)

    monkeypatch.setattr(annotate_module, "dossier_of", slow_first)
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    first = asyncio.ensure_future(annotate_docs(docs))
    await asyncio.sleep(0)
    first.cancel()
    annotate_module.clear_notes(docs)  # what `annotated` does on the way out
    second = asyncio.ensure_future(annotate_docs(docs))
    await asyncio.sleep(0)
    release.set()
    assert await second == 1
    assert annotate_module.MARK in doc.citation


@pytest.mark.asyncio
async def test_a_paper_flagged_for_what_it_cites_says_how(serve) -> None:
    serve(
        [
            record("10.5555/paper", cci=0, nri=1.0, flagged=["10.5555/bad"]),
            BAD,
        ]
    )
    docs = Docs()
    doc = paper(docs, "review", "doi: 10.5555/paper")
    await annotate_docs(docs)
    assert "including works that are retracted or carry findings" in doc.citation
    ctx = context(doc)
    finish_contexts([ctx], await note_contexts([ctx]))
    assert "carry findings" in ctx.intellicat["reason"]  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_a_reprint_is_identified_by_its_metadata_doi(serve) -> None:
    """A reprint opens with the end of the previous article: its title is past the head."""
    title = "Silencing of genes flanking a plasmid centromere"
    serve(
        [record("10.5555/reprint", title=title), record("10.5555/cited", title="Other")]
    )
    doc = DocDetails(
        docname="Roe1999",
        citation="Roe 1999.",
        dockey="md5-roe",
        content_hash="md5-roe",
        doi="10.5555/reprint",
    )
    first = (
        "References and Notes\n"
        + "1. A. Poe, J. Tests 1, 1. " * 200
        + f"\n{title}\nAnn Roe\n"
    )
    docs = Docs()
    docs.docs[doc.dockey] = doc
    docs.texts.append(Text(text=first, name="Roe1999 pages 1-2", doc=doc))
    await annotate_docs(docs)
    assert doi_for_dockey("md5-roe") == "10.5555/reprint"


@pytest.mark.asyncio
async def test_a_printed_doi_needs_its_title_at_the_head(serve) -> None:
    """A DOI printed in the text, with its title only further down, is a cited work's."""
    serve([record("10.5555/cited", title="A cited work on something else")])
    doc = Doc(docname="Moe2001", citation="Moe 2001.", dockey="md5-moe")
    first = (
        "Our own title\nAnn Moe\n"
        + "Body text. " * 500
        + "\nA cited work on something else\ndoi:10.5555/cited\n"
    )
    docs = Docs()
    docs.docs[doc.dockey] = doc
    docs.texts.append(Text(text=first, name="Moe2001 pages 1-2", doc=doc))
    await annotate_docs(docs)
    assert doi_for_dockey("md5-moe") is None


@pytest.mark.asyncio
async def test_a_commentary_keeps_its_own_metadata_doi(serve) -> None:
    """A reply prints the DOI and title of the paper it discusses at its head."""
    serve(
        [
            record("10.5555/discussed", title="Oligomers impair recall in aged mice"),
            record("10.5555/reply", title="Reply to the paper on recall in aged mice"),
        ]
    )
    doc = DocDetails(
        docname="Zoe2015",
        citation="Zoe 2015.",
        dockey="md5-zoe",
        content_hash="md5-zoe",
        doi="10.5555/reply",
    )
    first = (
        "Reply to the paper on recall in aged mice\nAnn Zoe\n"
        "Regarding: Oligomers impair recall in aged mice\ndoi:10.5555/discussed\n"
        + "Body text. " * 50
    )
    docs = Docs()
    docs.docs[doc.dockey] = doc
    docs.texts.append(Text(text=first, name="Zoe2015 pages 1-1", doc=doc))
    await annotate_docs(docs)
    assert doi_for_dockey("md5-zoe") == "10.5555/reply"


@pytest.mark.asyncio
async def test_a_slow_lookup_finishes_in_the_background(
    served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the time limit the paper goes without a note, but the lookup is not wasted."""
    monkeypatch.setenv("INTELLICAT_LOOKUP_TIMEOUT", "0.01")
    release = asyncio.Event()
    real = annotate_module.dossier_of

    async def slow(doc, chunks=()):
        await release.wait()
        return await real(doc, chunks)

    monkeypatch.setattr(annotate_module, "dossier_of", slow)
    docs = Docs()
    doc = paper(docs, "flagged", "doi: 10.5555/paper")
    assert await annotate_docs(docs) == 0
    release.set()
    await asyncio.gather(*annotate_module._background)
    assert (
        doi_for_dockey(doc.dockey) == "10.5555/paper"
    )  # identified and cached meanwhile
