# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
"""PaperQA's own agent, end to end, with a scripted model and a fake Intellicat.

These run PaperQA's real `agent_query` (over a real index) and its `gather_evidence` and
`gen_answer` tools with the settings from `intellicat_settings()`, so they fail if PaperQA
stops doing what the integration relies on (docs/intellicat/integration.md, section 6):

1. it calls `gather_evidence_initialized` and `gen_answer_completed` callbacks with the state;
2. it puts a paper's `formatted_citation` into the summary prompt, and the serializer can put
   the note back on the copies of the papers the evidence carries (PaperQA rebuilds the
   citation of a copied paper that has metadata);
3. it calls `custom_context_serializer` with the session's own list of contexts and builds the
   reference list after it, so the Intellicat source added there is resolved;
4. it keeps the summaries the model wrote, after its own clean-up (`strip_citations`).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from aviary.core import ToolCall, ToolRequestMessage
from conftest import notice, record
from lmi import LiteLLMModel, LLMResult, SparseEmbeddingModel
from paperqa import Docs, Settings
from paperqa.agents.tools import EnvironmentState, GatherEvidence, GenerateAnswer
from paperqa.types import Doc, DocDetails, PQASession, Text
from paperqa.utils import strip_citations

from paperqa_intellicat.annotate import (
    MARK,
    RECORD_FIELD,
    annotate_docs,
    annotated,
    clear_notes,
)
from paperqa_intellicat.dossier import doi_for_dockey
from paperqa_intellicat.settings import SUMMARY_ADDENDUM, intellicat_settings

pytestmark = pytest.mark.offline

QUESTION = "Do amyloid oligomers cause memory loss?"
SUMMARY = (
    "Oligomers impaired memory in mice. The premise comes from Doe et al. 2006, retracted in"
    " 2024 for fabrication, which this paper cites itself."
)
TITLES = {
    "10.5555/p1": "Soluble amyloid oligomers impair memory in aged mice",
    "10.5555/p2": "Antibody clearance of amyloid plaques in early disease",
}
RECORDS = [
    record(
        "10.5555/p1",
        cci=40,
        flagged=["10.5555/bad"],
        author="Ann Roe",
        year=2015,
        title=TITLES["10.5555/p1"],
    ),
    record(
        "10.5555/p2", cci=100, author="Bo Hoe", year=2020, title=TITLES["10.5555/p2"]
    ),
    record(
        "10.5555/bad",
        retracted=True,
        retraction_date="2024-01-01",
        author="Cy Doe",
        year=2006,
        title="A specific amyloid assembly impairs memory",
        findings=[notice(reasons=["Falsification/Fabrication of Data"])],
    ),
]
PAPERS = (("p1", "Roe2015", "Roe"), ("p2", "Hoe2020", "Hoe"))


def first_page(key: str) -> str:
    """A first page: the paper's title and DOI, then a body citing the retracted work."""
    return (
        f"{TITLES[f'10.5555/{key}']}\ndoi: 10.5555/{key}\n"
        "Amyloid oligomers and memory. As shown before (doi:10.5555/bad), they bind."
    )


PROMPTS: list[tuple[str | None, str]] = []  # (name, user message) of every model call


class ScriptedLLM(LiteLLMModel):
    """Answers each kind of PaperQA prompt with a fixed reply; records the user messages."""

    async def call_single(  # type: ignore[override]
        self,
        messages,
        callbacks=None,
        name=None,
        *args: Any,
        **kwargs: Any,
    ) -> LLMResult:
        del callbacks, args, kwargs  # the same signature as LiteLLMModel's
        user = str(messages[-1].content)
        everything = "\n".join(str(m.content) for m in messages)
        PROMPTS.append((name, user))
        if "Valid Keys:" in user:
            keys = user.rsplit("Valid Keys:", 1)[1].split("\n")[0].split(",")
            text = "Oligomers impair memory " + " ".join(
                f"({k.strip()})" for k in keys if k.strip()
            )
        elif "keyword searches" in user:
            text = "amyloid oligomers memory, 2000-2030\namyloid, 2000-2030\nmemory"
        elif "relevance_score" in everything:
            text = json.dumps({"summary": SUMMARY, "relevance_score": 8})
        else:  # the citation PaperQA infers for a paper without metadata
            text = "Roe A. A study. J Tests, 2015"
        return LLMResult(model="scripted", text=text + ".", name=name)

    async def select_tool(  # type: ignore[override]
        self, *args: Any, tool_choice: Any = None, **kwargs: Any
    ) -> ToolRequestMessage:
        """The fake agent's last step: complete, with an answer."""
        del args, kwargs
        return ToolRequestMessage(
            tool_calls=[ToolCall.from_tool(tool_choice, has_successful_answer=True)]
        )


def papers(with_metadata: bool) -> Docs:
    """Papers as PaperQA holds them: plain `Doc`s, or `DocDetails` from a metadata lookup."""
    docs = Docs()
    for key, name, author in PAPERS:
        doc: Doc = (
            DocDetails(
                docname=name,
                dockey=f"md5-{key}",
                content_hash=f"md5-{key}",
                title=TITLES[f"10.5555/{key}"],
                doi=f"10.5555/{key}",
                authors=[f"{author} A"],
                year=2015,
            )
            if with_metadata
            else Doc(
                docname=name, citation=f"{author} et al. A study. J Tests.", dockey=key
            )
        )
        docs.docs[doc.dockey] = doc
        docs.docnames.add(name)
        docs.texts.append(Text(text=first_page(key), name=f"{name} pages 1-2", doc=doc))
    return docs


def roe(text: str) -> bool:
    return "Roe" in text


@pytest.fixture
def tools(serve):
    serve(RECORDS)
    settings = intellicat_settings(
        Settings(
            answer={"evidence_retrieval": False, "answer_max_sources": 5},
            parsing={"multimodal": False},
        )
    )
    llm = ScriptedLLM(name="scripted")
    PROMPTS.clear()
    emb = SparseEmbeddingModel()
    gather = GatherEvidence(
        settings=settings, summary_llm_model=llm, embedding_model=emb
    )
    answer = GenerateAnswer(
        settings=settings, llm_model=llm, summary_llm_model=llm, embedding_model=emb
    )
    return gather, answer, llm


@pytest.mark.asyncio
@pytest.mark.parametrize("with_metadata", [False, True], ids=["Doc", "DocDetails"])
async def test_the_agent_tools_end_to_end(tools, with_metadata: bool) -> None:
    gather, answer, _ = tools
    docs = papers(with_metadata)
    state = EnvironmentState(docs=docs, session=PQASession(question=QUESTION))

    await gather.gather_evidence(QUESTION, state)
    summary_prompts = [p for _, p in PROMPTS]
    assert len(summary_prompts) == 2
    assert MARK in next(p for p in summary_prompts if roe(p))  # (2) the summary prompt
    assert all(MARK not in p for p in summary_prompts if not roe(p))  # clean paper
    # (4) the summary keeps what the model wrote about the retracted work
    assert all(c.context == SUMMARY for c in state.session.contexts)

    PROMPTS.clear()
    await answer.gen_answer(state)
    (answer_prompt,) = [p for _, p in PROMPTS]
    # (2) the note sits next to the evidence it qualifies, for papers with metadata too
    roe_block = next(b for b in answer_prompt.split("\n\n") if "From Roe" in b)
    assert MARK in roe_block
    assert "Intellicat Runtime credibility records" in answer_prompt  # (3) the source

    session = state.session
    assert session.contexts[-1].text.name == "Intellicat"
    assert "(Intellicat)" in session.formatted_answer  # (3) the source key resolves
    assert "data version test" in session.references
    assert (
        MARK not in session.references
    )  # papers are listed with their plain citations
    p1 = next(c for c in session.contexts if roe(c.text.doc.formatted_citation))
    assert getattr(p1, RECORD_FIELD)["status"] == "flagged"
    # (1) once the answer is made, no paper in the collection carries a note
    assert all(MARK not in d.citation for d in docs.docs.values())
    assert all(MARK not in t.doc.citation for t in docs.texts)


@pytest.mark.asyncio
async def test_a_paper_is_never_given_the_record_of_a_work_it_cites(tools) -> None:
    """The DOI of a cited, retracted work is in the body; the paper's own is not printed."""
    del tools  # serves the records
    docs = Docs()
    doc = DocDetails(
        docname="Moe2020",
        dockey="md5-own",
        content_hash="md5-own",
        title="A clean study of something else entirely",
        doi="10.5555/own",
        authors=["Ann Moe"],
        year=2020,
    )
    docs.docs[doc.dockey] = doc
    text = (
        "A clean study of something else entirely\n"
        "Introduction. Prior work doi:10.5555/bad showed X."
    )
    docs.texts.append(Text(text=text, name="Moe2020 pages 1-1", doc=doc))
    assert await annotate_docs(docs) == 0  # 10.5555/own is unknown; bad is only cited
    assert MARK not in doc.citation
    assert doi_for_dockey("md5-own") is None


@pytest.mark.asyncio
async def test_a_doi_whose_title_does_not_match_the_page_is_rejected(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperqa_intellicat import openalex

    async def openalex_title(doi: str, **_: Any) -> str | None:
        return {"10.5555/p1": "An unrelated conference abstract"}.get(doi)

    monkeypatch.setattr(openalex, "title_of", openalex_title)
    docs = papers(with_metadata=True)
    assert await annotate_docs(docs) == 0  # OpenAlex's title for p1 is not on its page
    assert doi_for_dockey("md5-p1") is None
    assert (
        doi_for_dockey("md5-p2") == "10.5555/p2"
    )  # OpenAlex has none: Intellicat's title


@pytest.mark.asyncio
async def test_concurrent_passes_join_and_apply_once(tools) -> None:
    docs = papers(with_metadata=False)
    counts = await asyncio.gather(annotate_docs(docs), annotate_docs(docs))
    assert counts == [1, 1]
    assert [d.citation.count(MARK) for d in docs.docs.values()] == [1, 0]


@pytest.mark.asyncio
async def test_a_pass_finishing_after_the_answer_adds_no_notes(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperqa_intellicat import annotate as annotate_module

    started, release = asyncio.Event(), asyncio.Event()
    real = annotate_module.note_for

    async def slow(doc, chunks=()):
        started.set()
        await release.wait()
        return await real(doc, chunks)

    monkeypatch.setattr(annotate_module, "note_for", slow)
    docs = papers(with_metadata=False)
    running = asyncio.ensure_future(annotate_docs(docs))
    await started.wait()
    clear_notes(docs)  # the answer is made meanwhile
    release.set()
    assert await running == 0
    assert all(MARK not in d.citation for d in docs.docs.values())


@pytest.mark.asyncio
async def test_gathering_again_and_answering_again_keeps_one_note_and_one_source(
    tools,
) -> None:
    gather, answer, _ = tools
    state = EnvironmentState(
        docs=papers(with_metadata=True), session=PQASession(question=QUESTION)
    )
    for _ in range(2):
        await gather.gather_evidence(QUESTION, state)
        assert all(d.citation.count(MARK) <= 1 for d in state.docs.docs.values())
        await answer.gen_answer(state)
    assert sum(c.text.name == "Intellicat" for c in state.session.contexts) == 1
    assert state.session.references.count("Intellicat Runtime") == 1


@pytest.mark.asyncio
async def test_docs_api_annotated_query(tools) -> None:
    gather, _, llm = tools
    docs = papers(with_metadata=True)
    with pytest.raises(RuntimeError):
        async with annotated(docs):
            raise RuntimeError("the query failed")
    assert all(MARK not in d.citation for d in docs.docs.values())  # off even then

    async with annotated(docs) as n:
        assert n == 1
        session = await docs.aquery(
            QUESTION,
            settings=gather.settings,
            llm_model=llm,
            summary_llm_model=llm,
            embedding_model=gather.embedding_model,
        )
    assert "(Intellicat)" in session.formatted_answer
    assert MARK not in session.references
    assert all(MARK not in d.citation for d in docs.docs.values())


@pytest.mark.asyncio
async def test_paperqa_passes_the_sessions_own_contexts_to_the_serializer(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(3) Adding the Intellicat source relies on getting `session.contexts` itself."""
    gather, answer, _ = tools
    state = EnvironmentState(
        docs=papers(with_metadata=False), session=PQASession(question=QUESTION)
    )
    await gather.gather_evidence(QUESTION, state)
    received: list[object] = []

    async def capture(settings, contexts, question, pre_str):
        received.append(contexts)
        return await serializer(settings, contexts, question, pre_str)

    serializer = answer.settings.custom_context_serializer
    monkeypatch.setattr(answer.settings, "custom_context_serializer", capture)
    await answer.gen_answer(state)
    assert received
    assert received[0] is state.session.contexts


@pytest.mark.asyncio
async def test_agent_query_over_an_index(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PaperQA's whole agent run: index build, search, gather, answer, saved session."""
    from paperqa.agents.main import agent_query

    serve(RECORDS)
    folder = tmp_path / "papers"
    folder.mkdir()
    for key, _, _ in PAPERS:
        (folder / f"{key}.txt").write_text(first_page(key) + "\n" * 3 + "More text.\n")
    monkeypatch.setattr(LiteLLMModel, "call_single", ScriptedLLM.call_single)
    monkeypatch.setattr(LiteLLMModel, "select_tool", ScriptedLLM.select_tool)
    settings = intellicat_settings(
        Settings(
            embedding="sparse",
            answer={"evidence_retrieval": False},
            parsing={"multimodal": False, "use_doc_details": False},
            agent={"index": {"paper_directory": folder, "index_directory": tmp_path}},
        )
    )
    response = await agent_query(QUESTION, settings, agent_type="fake")
    session = response.session
    assert "(Intellicat)" in session.formatted_answer
    assert "data version test" in session.references
    flagged = [c for c in session.contexts if getattr(c, RECORD_FIELD, None)]
    assert {c.intellicat["doi"] for c in flagged} >= {"10.5555/p1"}  # type: ignore[attr-defined]


def test_the_prompt_examples_survive_paperqas_citation_stripping() -> None:
    examples = [
        SUMMARY,
        *(part.split("'", 1)[0] for part in SUMMARY_ADDENDUM.split("('")[1:]),
    ]
    assert len(examples) >= 3
    for text in examples:
        assert strip_citations(text) == text, text
