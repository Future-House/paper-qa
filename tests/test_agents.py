from __future__ import annotations

import importlib
import itertools
import json
import logging
import os
import pickle
import re
import shutil
import tempfile
import time
import zlib
from functools import wraps
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from aviary.core import (
    Environment,
    Tool,
    ToolResponseMessage,
    ToolsAdapter,
    ToolSelector,
)
from ldp.agent import SimpleAgent
from pydantic import BaseModel
from pytest_subtests import SubTests
from tantivy import Index
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt

from paperqa.agents import SearchIndex, agent_query
from paperqa.agents.env import (
    CLINICAL_STATUS_SEARCH_REGEX_PATTERN,
    PaperQAEnvironment,
    clinical_trial_status,
    settings_to_tools,
)
from paperqa.agents.main import FAKE_AGENT_TYPE, run_agent
from paperqa.agents.models import AgentStatus, AnswerResponse
from paperqa.agents.search import (
    FAILED_DOCUMENT_ADD_ID,
    SearchDocumentStorage,
    get_directory_index,
    maybe_get_manifest,
)
from paperqa.agents.tools import (
    ClinicalTrialsSearch,
    Complete,
    EnvironmentState,
    GatherEvidence,
    GenerateAnswer,
    PaperSearch,
    Reset,
)
from paperqa.docs import Docs
from paperqa.prompts import CANNOT_ANSWER_PHRASE, CONTEXT_INNER_PROMPT_NOT_DETAILED
from paperqa.settings import AgentSettings, IndexSettings, Settings
from paperqa.types import Context, Doc, DocDetails, ParsedMedia, PQASession, Text
from paperqa.utils import compute_unique_doc_id, get_year, md5sum


@pytest.mark.asyncio
async def test_get_directory_index(
    subtests: SubTests, agent_test_settings: Settings
) -> None:
    # Since agent_test_settings is used by other tests, we use a tempdir so we
    # can delete files without affecting concurrent tests
    with tempfile.TemporaryDirectory() as tempdir:
        shutil.copytree(
            agent_test_settings.agent.index.paper_directory, tempdir, dirs_exist_ok=True
        )
        paper_dir = agent_test_settings.agent.index.paper_directory = Path(tempdir)

        index_name = agent_test_settings.agent.index.name = (
            f"stub{uuid4()}"  # Unique across test invocations
        )
        index = await get_directory_index(settings=agent_test_settings)
        assert (
            index.index_name == index_name
        ), "Index name should match its specification"
        assert index.fields == [
            "file_location",
            "body",
            "title",
            "year",
        ], "Incorrect fields in index"
        assert not index.changed, "Expected index to not have changes at this point"
        # bates.txt + empty.txt + flag_day.html + gravity_hill.md + influence.pdf
        # + obama.txt + paper.pdf + pasa.pdf + duplicate_media.pdf
        # + dummy.docx + dummy.pptx + dummy.xlsx,
        # but empty.txt fails to be added
        path_to_id = await index.index_files
        assert (
            sum(id_ != FAILED_DOCUMENT_ADD_ID for id_ in path_to_id.values()) == 12
        ), "Incorrect number of parsed index files"

        with subtests.test(msg="check-txt-query"):
            results = await index.query(query="who is Frederick Bates?", min_score=5)
            assert results
            target_doc_path = (paper_dir / "bates.txt").absolute()
            assert results[0].docs.keys() == {
                compute_unique_doc_id(None, md5sum(target_doc_path))
            }, (
                f"Expected to find {target_doc_path.name!r}, got citations"
                f" {[d.formatted_citation for d in results[0].docs.values()]}."
            )

            # Check single quoted text in the query doesn't crash us
            results = await index.query(query="Who is 'Bates'")
            assert results

            # Check possessive in the query doesn't crash us
            results = await index.query(query="What is Bates' first name")
            assert results

        with subtests.test(msg="check-md-query"):
            results = await index.query(query="what is a gravity hill?", min_score=5)
            assert results
            first_result = results[0]
            assert len(first_result.docs) == 1, "Expected one result (gravity_hill.md)"
            target_doc_path = (paper_dir / "gravity_hill.md").absolute()
            expected_ids = {
                compute_unique_doc_id(
                    None,
                    md5sum(target_doc_path),  # What we actually expect
                ),
                compute_unique_doc_id(
                    "10.2307/j.ctt5vkfh7.11",  # Crossref may match this Gravity Hill poem, lol
                    next(iter(first_result.docs.values())).content_hash,
                ),
            }
            for expected_id in expected_ids:
                if expected_id in set(first_result.docs.keys()):
                    break
            else:
                raise AssertionError(
                    f"Failed to match an ID in {expected_ids}, got citations"
                    f" {[d.formatted_citation for d in first_result.docs.values()]}."
                )
            assert (
                "gravity hill"
                in first_result.docs[expected_id].formatted_citation.lower()
            )

        # Check getting the same index name will not reprocess files
        with patch.object(Docs, "aadd") as mock_aadd:
            index = await get_directory_index(settings=agent_test_settings)
        assert len(await index.index_files) == len(path_to_id)
        mock_aadd.assert_not_awaited(), "Expected we didn't re-add files"

        # Now we actually remove (but not add!) a file from the paper directory,
        # and we still don't reprocess files
        (paper_dir / "obama.txt").unlink()
        with (
            patch.object(
                Docs, "aadd", autospec=True, side_effect=Docs.aadd
            ) as mock_aadd,
            patch.object(
                agent_test_settings.agent.index,
                "files_filter",
                lambda f: f.suffix in {".txt", ".pdf", ".md"},  # Also, exclude HTML
            ),
        ):
            index = await get_directory_index(settings=agent_test_settings)
        # Subtract 5 for the removed obama.txt,
        # dummy.docx, dummy_jap.docx, dummy.pptx, and dummy.xlsx files,
        # and another 1 for the filtered out flag_day.html
        assert len(await index.index_files) == len(path_to_id) - 5 - 1
        mock_aadd.assert_not_awaited(), "Expected we didn't re-add files"

        # Note let's delete files.zip, and confirm we can't load the index
        await (await index.file_index_filename).unlink()
        with pytest.raises(RuntimeError, match="please rebuild"):
            await get_directory_index(settings=agent_test_settings, build=False)


@pytest.mark.asyncio
async def test_resuming_crashed_index_build(agent_test_settings: Settings) -> None:
    index_settings = agent_test_settings.agent.index
    crash_threshold, index_settings.concurrency = 3, 2
    num_source_files = len(
        [
            x
            for x in cast("Path", index_settings.paper_directory).iterdir()
            # Filter out .csv and .DS_Store files
            if x.suffix != ".csv" and agent_test_settings.agent.index.files_filter(x)
        ]
    )
    assert (
        num_source_files >= 5
    ), "Less source files than this test was designed to work with"
    call_count = 0
    original_docs_aadd = Docs.aadd

    async def crashing_aadd(*args, **kwargs) -> str | None:
        nonlocal call_count
        if call_count == crash_threshold:
            raise RuntimeError("Unexpected crash.")
        call_count += 1
        return await original_docs_aadd(*args, **kwargs)

    # 1. Try to build an index, and crash halfway through
    with (
        pytest.raises(ExceptionGroup, match="unhandled"),
        patch.object(
            Docs, "aadd", side_effect=crashing_aadd, autospec=True
        ) as mock_aadd,
    ):
        await get_directory_index(settings=agent_test_settings)
    mock_aadd.assert_awaited()

    # 2. Resume and complete building the index
    for attempt in Retrying(
        stop=stop_after_attempt(3),
        # zlib.error: Error -5 while decompressing data: incomplete or truncated stream
        retry=retry_if_exception_type(zlib.error),
    ):
        with (
            attempt,
            patch.object(
                Docs, "aadd", autospec=True, side_effect=Docs.aadd
            ) as mock_aadd,
        ):
            index = await get_directory_index(settings=agent_test_settings)

    assert len(await index.index_files) == num_source_files
    assert (
        mock_aadd.await_count < num_source_files
    ), "Should not rebuild the whole index"


@pytest.mark.asyncio
async def test_getting_manifest(
    agent_test_settings: Settings, stub_data_dir: Path, caplog
) -> None:
    agent_test_settings.agent.index.manifest_file = "stub_manifest.csv"

    # Since stub_manifest.csv is used by other tests, we use a tempdir so we
    # can modify it without affecting concurrent tests
    with tempfile.TemporaryDirectory() as tempdir, caplog.at_level(logging.WARNING):
        shutil.copytree(stub_data_dir, tempdir, dirs_exist_ok=True)
        agent_test_settings.agent.index.paper_directory = tempdir
        manifest_filepath = (
            await agent_test_settings.agent.index.finalize_manifest_file()
        )
        assert manifest_filepath
        assert await maybe_get_manifest(manifest_filepath)
        assert not caplog.records

        # If a header line isn't present, our manifest extraction should fail
        original_manifest_lines = (await manifest_filepath.read_text()).splitlines()
        await manifest_filepath.write_text(data="\n".join(original_manifest_lines[1:]))
        await maybe_get_manifest(manifest_filepath)
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.ERROR


EXPECTED_STUB_DATA_FILES = {
    "bates.txt",
    "duplicate_media.pdf",
    "empty.txt",
    "flag_day.html",
    "gravity_hill.md",
    "influence.pdf",
    "obama.txt",
    "paper.pdf",
    "pasa.pdf",
    "dummy.docx",
    "dummy_jap.docx",
    "dummy.pptx",
    "dummy.xlsx",
}


@pytest.mark.asyncio
async def test_get_directory_index_w_manifest(agent_test_settings: Settings) -> None:
    # Set the paper_directory to be a relative path as starting point to confirm this
    # won't trip us up, and set the manifest file too
    abs_paper_dir = cast("Path", agent_test_settings.agent.index.paper_directory)
    agent_test_settings.agent.index.paper_directory = abs_paper_dir.relative_to(
        Path.cwd()
    )
    agent_test_settings.agent.index.manifest_file = "stub_manifest.csv"

    # Now set up both relative and absolute test settings
    relative_test_settings = agent_test_settings.model_copy(deep=True)
    absolute_test_settings = agent_test_settings.model_copy(deep=True)
    absolute_test_settings.agent.index.use_absolute_paper_directory = True
    assert (
        relative_test_settings != absolute_test_settings
    ), "We need to be able to differentiate between relative and absolute settings"
    del agent_test_settings

    relative_index = await get_directory_index(settings=relative_test_settings)
    assert (
        set((await relative_index.index_files).keys()) == EXPECTED_STUB_DATA_FILES
    ), "Incorrect index files, should be relative to share indexes across machines"
    absolute_index = await get_directory_index(settings=absolute_test_settings)
    assert set((await absolute_index.index_files).keys()) == {
        str(abs_paper_dir / f) for f in EXPECTED_STUB_DATA_FILES
    }, (
        "Incorrect index files, should be absolute to deny sharing indexes across"
        " machines"
    )
    for index in (relative_index, absolute_index):
        assert index.fields == [
            "file_location",
            "body",
            "title",
            "year",
        ], "Incorrect fields in index"

        results = await index.query(query="who is Frederick Bates?")
        top_result = next(iter(results[0].docs.values()))

        # note: we get every possible field from the manifest constructed in maybe_get_manifest,
        # and then DocDetails construction sets the dockey to the doc_id.
        assert top_result.dockey == top_result.doc_id
        # note: this title comes from the manifest, so we know it worked
        assert top_result.title == "Frederick Bates (Wikipedia article)"

        assert "wikipedia article" in top_result.citation.lower(), (
            "Other tests check we can override citation,"
            " so here we check here it's actually populated"
        )


@pytest.mark.asyncio
async def test_get_directory_index_w_no_citations(
    agent_test_settings: Settings,
) -> None:
    agent_test_settings.agent.index.manifest_file = "stub_manifest_nocitation.csv"
    index = await get_directory_index(settings=agent_test_settings)

    results = await index.query(query="who is Frederick Bates?")
    top_result = next(iter(results[0].docs.values()))

    assert not top_result.citation


@pytest.mark.flaky(reruns=2, only_rerun=["AssertionError", "httpx.RemoteProtocolError"])
@pytest.mark.parametrize("agent_type", [FAKE_AGENT_TYPE, ToolSelector, SimpleAgent])
@pytest.mark.parametrize(
    "llm_name", ["openai/gpt-6-sol", "gemini/gemini-2.0-flash-lite"]
)
@pytest.mark.asyncio
async def test_agent_types(
    agent_test_settings: Settings,
    agent_type: str | type,
    llm_name: str,
    subtests: SubTests,
) -> None:
    question = "How can you use XAI for chemical property prediction?"
    # make sure agent_llm is different from default, so we can correctly track tokens
    # for agent
    agent_test_settings.agent.agent_llm = llm_name
    agent_test_settings.llm = "openai/gpt-6.1-sol"
    agent_test_settings.summary_llm = "openai/gpt-6-luna"
    agent_test_settings.agent.agent_prompt += (
        "\n\nCall each tool once in appropriate order and"
        " accept the answer for now, as we're in debug mode."
    )
    with patch.object(
        Index, "open", side_effect=Index.open, autospec=True
    ) as mock_open:
        response = await agent_query(
            question, agent_test_settings, agent_type=agent_type
        )
    assert (
        mock_open.call_count <= 1
    ), "Expected one Index.open call, or possibly zero if multiprocessing tests"
    assert response.session.answer, "Answer not generated"
    assert response.session.answer != CANNOT_ANSWER_PHRASE, "Answer not generated"
    assert response.session.context, "No contexts were found"
    assert response.session.question == question
    agent_llm = agent_test_settings.agent.agent_llm
    # TODO: once LDP can track tokens, we can remove this check
    if agent_type not in {FAKE_AGENT_TYPE, SimpleAgent}:
        assert (
            response.session.token_counts[agent_llm][0] > 500
        ), "Expected many prompt tokens"
        assert (
            response.session.token_counts[agent_llm][1] > 30
        ), "Expected many completion tokens"
        assert response.session.cost > 0, "Expected nonzero cost"

    with subtests.test("Test citation formatting"):
        citation_w_et_al = r"\b[\w\-]+\set\sal\.\s\([0-9]{4}\)"
        assert not re.search(
            citation_w_et_al, response.session.answer
        ), "Answer contains citation with et al. instead of citation key"

        missing_pages_regex = r"\b([a-zA-Z]+\d{4}[a-zA-Z]*\s+\d+-\d+)\b"
        assert not re.search(
            missing_pages_regex, response.session.answer
        ), "Answer contains citation with missing 'pages' keyword"


@pytest.mark.parametrize("agent_type", [ToolSelector, SimpleAgent])
@pytest.mark.asyncio
async def test_timeout(agent_test_settings: Settings, agent_type: str | type) -> None:
    agent_test_settings.prompts.pre = None
    agent_test_settings.agent.timeout = 0.05  # Give time for Environment.reset()
    agent_test_settings.llm = "openai/gpt-6.1-sol"
    agent_test_settings.agent.tool_names = {"gen_answer", "complete"}
    orig_exec_tool_calls = PaperQAEnvironment.exec_tool_calls
    tool_responses: list[list[ToolResponseMessage]] = []

    async def spy_exec_tool_calls(*args, **kwargs) -> list[ToolResponseMessage]:
        responses = await orig_exec_tool_calls(*args, **kwargs)
        tool_responses.append(responses)
        return responses

    with patch.object(PaperQAEnvironment, "exec_tool_calls", spy_exec_tool_calls):
        response = await agent_query(
            query="Are COVID-19 vaccines effective?",
            settings=agent_test_settings,
            agent_type=agent_type,
        )
    # Ensure that GenerateAnswerTool was called in truncation's failover
    assert response.status == AgentStatus.TRUNCATED, "Agent did not timeout"
    assert CANNOT_ANSWER_PHRASE in response.session.answer
    (last_response,) = tool_responses[-1]
    assert (
        "no papers" in last_response.content
    ), "Expecting agent to been shown specifics on the failure"


@pytest.mark.flaky(reruns=5, only_rerun=["AssertionError"])
@pytest.mark.asyncio
async def test_propagate_options(agent_test_settings: Settings) -> None:
    llm_name = "openai/gpt-6-sol"
    default_llm_names = {
        cls.model_fields[name].default
        for name, cls in itertools.product(("llm", "summary_llm"), (Settings,))
    }
    assert (
        llm_name not in default_llm_names
    ), f"Assertions require not matching a default LLM name in {default_llm_names}."

    agent_test_settings.llm = llm_name
    agent_test_settings.answer.answer_max_sources = 5
    agent_test_settings.answer.evidence_k = 6
    agent_test_settings.answer.answer_length = "400 words"
    agent_test_settings.prompts.pre = None
    agent_test_settings.prompts.system = "End all responses with ###"
    agent_test_settings.prompts.context_inner = CONTEXT_INNER_PROMPT_NOT_DETAILED
    agent_test_settings.answer.evidence_skip_summary = True

    docs = Docs()
    response = await agent_query(
        query="What is a self-explanatory model?",
        settings=agent_test_settings,
        docs=docs,
        agent_type=FAKE_AGENT_TYPE,
    )
    assert response.status == AgentStatus.SUCCESS, "Agent did not succeed"
    result = response.session
    assert len(result.answer) > 200, "Answer did not return any results"
    assert "###" in result.answer, "Answer did not propagate system prompt"
    assert docs.docs, "Expected docs to have been added"
    assert all(isinstance(d, DocDetails) for d in docs.docs.values())
    assert all(
        d.file_location for d in docs.docs.values()  # type: ignore[union-attr]
    ), "Expected file location to be populated"
    assert len(result.contexts) >= 2, "Test expects a few contexts"
    # Subtract 2 to allow tolerance for chunks with leading/trailing whitespace
    num_contexts_sufficient_length = sum(
        len(c.context) >= agent_test_settings.parsing.reader_config["chunk_chars"] - 2
        for c in result.contexts
    )
    # Check most contexts have the expected length
    assert (
        num_contexts_sufficient_length >= len(result.contexts) - 1
    ), "Summary was not skipped"


@pytest.mark.asyncio
async def test_gather_evidence_rejects_empty_docs(
    agent_test_settings: Settings,
) -> None:

    @wraps(GenerateAnswer.gen_answer)
    async def gen_answer(self, state) -> str:  # noqa: ARG001, RUF029
        return f"{CANNOT_ANSWER_PHRASE}."

    # Patch GenerateAnswerTool.gen_answer so that if this tool is chosen first,
    # we keep running until we get truncated
    with (
        patch(
            "paperqa.agents.env.settings_to_tools",
            side_effect=[
                [
                    Tool.from_function(
                        GatherEvidence(
                            settings=agent_test_settings,
                            summary_llm_model=agent_test_settings.get_summary_llm(),
                            embedding_model=agent_test_settings.get_embedding_model(),
                        ).gather_evidence,
                        concurrency_safe=GatherEvidence.CONCURRENCY_SAFE,
                    ),
                    Tool.from_function(
                        GenerateAnswer(
                            settings=agent_test_settings,
                            llm_model=agent_test_settings.get_llm(),
                            summary_llm_model=agent_test_settings.get_summary_llm(),
                            embedding_model=agent_test_settings.get_embedding_model(),
                        ).gen_answer,
                        concurrency_safe=GenerateAnswer.CONCURRENCY_SAFE,
                    ),
                ]
            ],
        ),
        patch.object(GenerateAnswer, "gen_answer", gen_answer),
    ):
        agent_test_settings.agent = AgentSettings(
            max_timesteps=3,
            search_count=agent_test_settings.agent.search_count,
            index=IndexSettings(
                paper_directory=agent_test_settings.agent.index.paper_directory,
                index_directory=agent_test_settings.agent.index.index_directory,
            ),
        )
        response = await agent_query(
            query="Are COVID-19 vaccines effective?",
            settings=agent_test_settings,
            docs=Docs(),
        )
    assert (
        response.status == AgentStatus.TRUNCATED
    ), "Agent should have hit its max timesteps"


@pytest.mark.parametrize("callback_type", [None, "async"])
@pytest.mark.flaky(reruns=3, only_rerun=["AssertionError", "EmptyDocsError"])
@pytest.mark.asyncio
async def test_agent_sharing_state(
    agent_test_settings: Settings, subtests: SubTests, callback_type: str | None
) -> None:
    SAVE_API_COSTS_FILES_TO_EXCLUDE = {
        "pasa.pdf",
        *(f"dummy{x}" for x in (".docx", "_jap.docx", ".pptx", ".xlsx")),
    }

    def files_filter(f) -> bool:
        return (
            f.name not in SAVE_API_COSTS_FILES_TO_EXCLUDE
            and IndexSettings.model_fields["files_filter"].default(f)
        )

    agent_test_settings.agent.index.files_filter = files_filter
    agent_test_settings.agent.search_count = 3  # Keep low for speed
    agent_test_settings.answer.evidence_k = 2
    agent_test_settings.answer.answer_max_sources = 1
    llm_model = agent_test_settings.get_llm()
    summary_llm_model = agent_test_settings.get_summary_llm()
    embedding_model = agent_test_settings.get_embedding_model()

    callbacks = {}
    if callback_type == "async":
        gen_answer_initialized_callback = AsyncMock()
        gen_answer_completed_callback = AsyncMock()
        gather_evidence_initialized_callback = AsyncMock()
        gather_evidence_completed_callback = AsyncMock()

        callbacks = {
            "gen_answer_initialized": [gen_answer_initialized_callback],
            "gen_answer_completed": [gen_answer_completed_callback],
            "gather_evidence_initialized": [gather_evidence_initialized_callback],
            "gather_evidence_completed": [gather_evidence_completed_callback],
        }

    agent_test_settings.agent.callbacks = callbacks

    session = PQASession(question="What is a self-explanatory model?")
    env_state = EnvironmentState(docs=Docs(), session=session)
    built_index = await get_directory_index(settings=agent_test_settings)
    assert await built_index.count, "Index build did not work"

    with subtests.test(msg="Custom and default environment status"):
        assert re.search(
            pattern=EnvironmentState.STATUS_SEARCH_REGEX_PATTERN,
            string=env_state.status,
        ), "Default status not formatted correctly"
        # override the status function with a new one

        def new_status(state: EnvironmentState) -> str:
            return f"Custom status: paper count = {len(state.docs.docs)}"

        env_state.status_fn = new_status
        assert env_state.status == new_status(
            env_state
        ), "Custom status not set correctly."
        env_state.status_fn = None

    # run an initial complete tool to see that the answer object is populated by it
    # this simulates if no gen_answer tool was called
    with subtests.test(msg=Complete.__name__):
        complete_tool = Complete()
        await complete_tool.complete(state=env_state, has_successful_answer=False)
        assert (
            env_state.session.answer == Complete.NO_ANSWER_PHRASE
        ), "Complete did not succeed"
        # now we wipe the answer for further tests
        env_state.session.answer = ""

    with subtests.test(msg=PaperSearch.__name__):
        search_tool = PaperSearch(
            settings=agent_test_settings, embedding_model=embedding_model
        )
        with (
            patch.object(
                SearchIndex, "save_index", wraps=SearchIndex.save_index, autospec=True
            ) as mock_save_index,
            patch.object(
                Index, "open", side_effect=Index.open, autospec=True
            ) as mock_open,
        ):
            await search_tool.paper_search(
                "XAI self explanatory model",
                min_year=None,
                max_year=None,
                state=env_state,
            )
            assert env_state.docs.docs, "Search did not add any papers"
            assert (
                mock_open.call_count <= 1
            ), "Expected one Index.open call, or possibly zero if multiprocessing tests"
            assert all(
                isinstance(d, Doc) for d in env_state.docs.docs.values()
            ), "Document type or DOI propagation failure"

            await search_tool.paper_search(
                "XAI for chemical property prediction",
                min_year=2018,
                max_year=2024,
                state=env_state,
            )
            assert (
                mock_open.call_count <= 1
            ), "Expected one Index.open call, or possibly zero if multiprocessing tests"
            mock_save_index.assert_not_awaited()

    with subtests.test(msg=GatherEvidence.__name__):
        assert not session.contexts, "No contexts is required for a later assertion"

        gather_evidence_tool = GatherEvidence(
            settings=agent_test_settings,
            summary_llm_model=summary_llm_model,
            embedding_model=embedding_model,
        )

        response = await gather_evidence_tool.gather_evidence(
            session.question, state=env_state
        )

        if callback_type == "async":
            gather_evidence_initialized_callback.assert_awaited_once_with(env_state)
            gather_evidence_completed_callback.assert_awaited_once_with(env_state)

        split = re.split(r"(\d+) pieces of evidence", response, maxsplit=1)
        assert len(split) == 3, "Unexpected response shape"
        total_added_1 = int(split[1])
        assert total_added_1 > 0, "Expected non-negative added evidence count"
        assert len(env_state.get_relevant_contexts()) == total_added_1
        assert (
            response.count("\n- ") == 1
        ), "Expected exactly one best evidence to be shown"

        # now adjust to give the agent 2x pieces of evidence
        gather_evidence_tool.settings.agent.agent_evidence_n = 2
        # also reset the question to ensure that contexts are
        # only returned to the agent for the new question
        new_question = "How does XAI relate to a self-explanatory model?"
        response = await gather_evidence_tool.gather_evidence(
            new_question, state=env_state
        )
        assert len({c.question for c in session.contexts}) == 2, "Expected 2 questions"
        # now we make sure this is only for the old question
        for context in session.contexts:
            if context.question != new_question:
                assert (
                    context.context[:50] not in response
                ), "gather_evidence should not return any contexts for the old question"
        assert (
            sum(
                (1 if (context.context[:30] in response) else 0)
                for context in session.contexts
                if context.question == new_question
            )
            == 2
        ), "gather_evidence should only return 2 contexts for the new question"
        split = re.split(r"(\d+) pieces of evidence", response, maxsplit=1)
        assert len(split) == 3, "Unexpected response shape"
        total_added_2 = int(split[1])
        assert total_added_2 > 0, "Expected non-negative added evidence count"
        assert len(env_state.get_relevant_contexts()) == total_added_1 + total_added_2
        assert (
            response.count("\n- ") == 2
        ), "Expected both evidences to be shown as best evidences"

        assert session.contexts, "Evidence did not return any results"
        assert not session.answer, "Expected no answer yet"

    with subtests.test(msg=f"{GenerateAnswer.__name__} working"):
        generate_answer_tool = GenerateAnswer(
            settings=agent_test_settings,
            llm_model=llm_model,
            summary_llm_model=summary_llm_model,
            embedding_model=embedding_model,
        )
        result = await generate_answer_tool.gen_answer(state=env_state)

        if callback_type == "async":
            gen_answer_initialized_callback.assert_awaited_once_with(env_state)
            gen_answer_completed_callback.assert_awaited_once_with(env_state)

        assert re.search(
            pattern=EnvironmentState.STATUS_SEARCH_REGEX_PATTERN, string=result
        )
        assert len(session.answer) > 200, "Answer did not return any results"
        assert (
            GenerateAnswer.extract_answer_from_message(result) == session.answer
        ), "Failed to regex extract answer from result"
        assert (
            len(session.used_contexts) <= agent_test_settings.answer.answer_max_sources
        ), "Answer has more sources than expected"

    with subtests.test(msg=f"{Reset.__name__} working"):
        reset_tool = Reset()
        await reset_tool.reset(state=env_state)
        assert not session.context
        assert not session.contexts


@pytest.mark.offline
def test_settings_model_config() -> None:
    settings_name = "tier1_limits"
    settings = Settings.from_name(settings_name)
    assert (
        settings.embedding_config
    ), "Test assertions are only effective if there's something to configure"

    with Path(
        str(importlib.resources.files("paperqa.configs") / f"{settings_name}.json")
    ).open() as f:
        raw_settings = json.loads(f.read())

    llm_model = settings.get_llm()
    summary_llm_model = settings.get_summary_llm()
    embedding_model = settings.get_embedding_model()
    assert (
        llm_model.config["rate_limit"]["gpt-4o"]
        == raw_settings["llm_config"]["rate_limit"]["gpt-4o"]
    )
    assert (
        summary_llm_model.config["rate_limit"]["gpt-4o"]
        == raw_settings["summary_llm_config"]["rate_limit"]["gpt-4o"]
    )
    assert (
        embedding_model.config["rate_limit"]
        == raw_settings["embedding_config"]["rate_limit"]
    )


@pytest.mark.offline
def test_tool_schema(agent_test_settings: Settings) -> None:
    """Check the tool schema passed to LLM providers."""
    tools = settings_to_tools(agent_test_settings)
    assert ToolsAdapter.dump_python(tools, exclude_none=True) == [
        {
            "type": "function",
            "info": {
                "name": "reset",
                "description": (
                    "Reset by clearing all current evidence from the system."
                    "\n\nThis tool is useful when repeatedly failing to answer because"
                    " the existing evidence may unsuitable for the question.\nIt does"
                    " not make sense to call this tool in parallel with other tools,"
                    " as its resetting all state.\n"
                    "Only invoke this tool when the current evidence is above"
                    " zero, or this tool will be useless."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "info": {
                "name": "gen_answer",
                "description": (
                    "Generate an answer using current evidence.\n\nThe tool may fail,"
                    " indicating that better or different evidence should be"
                    " found.\nAim for at least five pieces of evidence from multiple"
                    " sources before invoking this tool.\nFeel free to invoke this tool"
                    " in parallel with other tools, but do not call this tool in"
                    " parallel with itself."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "info": {
                "name": "gather_evidence",
                "description": (
                    "Gather evidence from previous papers given a specific question"
                    " to increase evidence and relevant paper counts.\n\nA valuable"
                    " time to invoke this tool is right after another tool"
                    " increases paper count.\nFeel free to invoke this tool in"
                    " parallel with other tools, but do not call this tool in"
                    " parallel with itself.\nOnly invoke this tool when the paper"
                    " count is above zero, or this tool will be useless."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Specific question to gather evidence for.",
                            "title": "Question",
                        }
                    },
                    "required": ["question"],
                },
            },
        },
        {
            "type": "function",
            "info": {
                "name": "paper_search",
                "description": (
                    "Search for papers to increase the paper count.\n\nRepeat"
                    " previous calls with the same query and years to continue a"
                    " search. Only repeat a maximum of twice.\nThis tool can be"
                    " called concurrently.\nThis tool"
                    " introduces novel papers, so invoke this tool when just"
                    " beginning or when unsatisfied with the current evidence."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "A search query, which can be a specific phrase,"
                                " complete sentence,\nor general keywords, e.g."
                                " 'machine learning for immunology'. Also can be"
                                "\ngiven search operators."
                            ),
                            "title": "Query",
                        },
                        "min_year": {
                            "anyOf": [
                                {"type": "integer"},
                                {"type": "string"},
                                {"type": "null"},
                            ],
                            "description": (
                                "Filter for minimum publication year, or None for"
                                " no minimum year.\nThe current year is"
                                f" {get_year()}."
                            ),
                            "title": "Min Year",
                        },
                        "max_year": {
                            "anyOf": [
                                {"type": "integer"},
                                {"type": "string"},
                                {"type": "null"},
                            ],
                            "description": (
                                "Filter for maximum publication year, or None for"
                                " no maximum year.\nThe current year is"
                                f" {get_year()}."
                            ),
                            "title": "Max Year",
                        },
                    },
                    "required": ["query", "min_year", "max_year"],
                },
            },
        },
        {
            "info": {
                "description": (
                    "Terminate using the last proposed answer.\n\nDo not invoke this"
                    " tool in parallel with other tools or itself."
                ),
                "name": "complete",
                "parameters": {
                    "properties": {
                        "has_successful_answer": {
                            "description": (
                                "Set True if an answer that addresses all parts of the"
                                "\ntask has been generated, otherwise set False to"
                                " indicate unsureness."
                            ),
                            "title": "Has Successful Answer",
                            "type": "boolean",
                        }
                    },
                    "required": ["has_successful_answer"],
                    "type": "object",
                },
            },
            "type": "function",
        },
    ]


@pytest.mark.offline
def test_answers_are_striped() -> None:
    """Test that answers are striped."""
    session = PQASession(
        question="What is the meaning of life?",
        contexts=[
            Context(
                context="bla",
                question="foo",
                text=Text(
                    name="text",
                    text="The meaning of life is 42.",
                    embedding=[43.3, 34.2],
                    doc=Doc(
                        docname="foo",
                        citation="bar",
                        dockey="baz",
                        embedding=[43.1, 65.2],
                    ),
                ),
                score=3,
                extra_field="extra_value",
            )
        ],
    )
    response = AnswerResponse(session=session, bibtex={}, status=AgentStatus.SUCCESS)

    assert response.session.contexts[0].text.embedding is None
    assert not response.session.contexts[0].text.text
    assert response.session.contexts[0].text.doc is not None
    assert response.session.contexts[0].text.doc.embedding is None
    assert response.session.contexts[0].extra_field is not None  # type: ignore[attr-defined]
    # make sure it serializes
    response.model_dump_json()


@pytest.mark.asyncio
async def test_clinical_tool_usage(agent_test_settings) -> None:
    agent_test_settings.llm = "openai/gpt-6.1-sol"
    agent_test_settings.summary_llm = "openai/gpt-6-luna"
    agent_test_settings.agent.tool_names = {
        "clinical_trials_search",
        "gather_evidence",
        "gen_answer",
        "complete",
    }
    docs = Docs()
    response = await run_agent(
        docs,
        query=(
            "What are the NCTIDs of clinical trials for depression that focus on health"
            " services research, are in phase 2, have no status type, and started in or"
            " after 2017?"
        ),
        settings=agent_test_settings,
    )
    # make sure the tool was used at least once
    assert any(
        ClinicalTrialsSearch.TOOL_FN_NAME in step
        for step in response.session.tool_history
    ), "ClinicalTrialsSearch was not used"
    # make sure some clinical trials are pulled in as contexts
    assert any(
        "ClinicalTrials.gov" in c.text.doc.citation for c in response.session.contexts
    ), "No clinical trials were put into contexts"


@pytest.mark.asyncio
async def test_search_pagination(agent_test_settings: Settings) -> None:
    """Test that pagination works correctly in SearchIndex.query()."""
    index = await get_directory_index(settings=agent_test_settings)

    page_size = 1

    page1_results = await index.query(query="test", top_n=page_size)
    page2_results = await index.query(query="test", top_n=page_size, offset=page_size)
    page1and2_results = await index.query(query="test", top_n=2 * page_size)

    assert (
        page1_results == page1and2_results[:page_size]
    ), "First page should match start of all results"
    assert (
        page2_results == page1and2_results[page_size : page_size * 2]
    ), "Second page should match second slice of all results"


@pytest.mark.asyncio
async def test_empty_index_without_index_rebuild(agent_test_settings: Settings):
    """Test that empty index and `rebuild_index=False` lead to a RuntimeError."""
    agent_test_settings.agent = AgentSettings(index=IndexSettings())  # empty index
    agent_test_settings.agent.rebuild_index = False
    with pytest.raises(RuntimeError, match=r"Index .* was empty, please rebuild it."):
        await agent_query(
            query="Are COVID-19 vaccines effective?",
            settings=agent_test_settings,
            agent_type=FAKE_AGENT_TYPE,
            force_index_rebuild=False,
        )


class TestClinicalTrialSearchTool:
    @pytest.mark.asyncio
    async def test_continuation(self) -> None:
        docs = Docs()
        state = EnvironmentState(
            docs=docs, session=PQASession(question=""), status_fn=clinical_trial_status
        )
        tool = ClinicalTrialsSearch(
            search_count=4,  # Keep low for speed
            settings=Settings(),
        )
        result = await tool.clinical_trials_search("Covid-19 vaccines", state)
        # 4 trials + the metadata context = 5
        assert len(state.docs.docs) == 5, "Search did not return enough trials"
        assert re.search(pattern=CLINICAL_STATUS_SEARCH_REGEX_PATTERN, string=result)
        match = re.search(r"Clinical Trial Count=(\d+)", result)
        assert match
        trial_count = int(match.group(1))
        assert trial_count == len(state.docs.docs)

        # Check continuation of the search
        result = await tool.clinical_trials_search("Covid-19 vaccines", state)
        assert len(state.docs.docs) > trial_count, "Search was unable to continue"


@pytest.mark.timeout(60 * 7)  # Extended from global 5-min timeout
@pytest.mark.asyncio
async def test_index_build_concurrency(agent_test_settings: Settings) -> None:

    high_concurrency_settings = agent_test_settings.model_copy(deep=True)
    high_concurrency_settings.agent.index.name = "high_concurrency"
    high_concurrency_settings.agent.index.concurrency = 3
    high_concurrency_settings.agent.index.batch_size = 3
    with patch.object(
        SearchIndex, "save_index", side_effect=SearchIndex.save_index, autospec=True
    ) as mock_save_index:
        start_time = time.perf_counter()
        await get_directory_index(settings=high_concurrency_settings)
        high_concurrency_duration = time.perf_counter() - start_time
    high_batch_save_count = mock_save_index.call_count

    low_concurrency_settings = agent_test_settings.model_copy(deep=True)
    low_concurrency_settings.agent.index.name = "low_concurrency"
    low_concurrency_settings.agent.index.concurrency = 1
    low_concurrency_settings.agent.index.batch_size = 1
    with patch.object(
        SearchIndex, "save_index", side_effect=SearchIndex.save_index, autospec=True
    ) as mock_save_index:
        start_time = time.perf_counter()
        await get_directory_index(settings=low_concurrency_settings)
        low_concurrency_duration = time.perf_counter() - start_time
    low_batch_save_count = mock_save_index.call_count

    assert high_concurrency_duration * 1.1 < low_concurrency_duration, (
        "Expected high concurrency to be faster, but took"
        f" {high_concurrency_duration:.2f}s compared to {low_concurrency_duration:.2f}s"
    )
    assert high_batch_save_count < low_batch_save_count, (
        "Expected fewer save_index with high batch size, but got"
        f" {high_batch_save_count} vs {low_batch_save_count}"
    )


@pytest.mark.asyncio
@pytest.mark.offline
async def test_env_from_name(subtests: SubTests) -> None:
    assert "paperqa" in Environment.available()

    with subtests.test(msg="only-task"):
        env = Environment.from_name(  # type: ignore[var-annotated]
            "paperqa", "How can you use XAI for chemical property prediction?"
        )
        assert isinstance(env, PaperQAEnvironment)
        with pytest.raises(ValueError, match="configured"):
            await env.get_id()

    with subtests.test(msg="env-kwargs"):
        env = Environment.from_name(
            "paperqa",
            query="How can you use XAI for chemical property prediction?",
            settings=Settings(),
            docs=Docs(),
        )
        assert isinstance(env, PaperQAEnvironment)


@pytest.mark.asyncio
@pytest.mark.offline
async def test_search_index_json_storage_and_rejects_unsafe_pickle(
    tmp_path: Path,
) -> None:
    index = SearchIndex(index_name="safe_idx", index_directory=tmp_path)
    assert index.storage == SearchDocumentStorage.JSON_DOCS_COMPRESSED
    assert index.allow_unsafe_pickle is False

    docs = Docs()
    doc = DocDetails(
        docname="Test2025",
        citation="Test (2025)",
        dockey="doc1",
        title="Test Paper",
        year=2025,
    )
    docs.docs["doc1"] = doc
    docs.docnames.add("Test2025")
    text = Text(
        text="Materials property band gap 1.5 eV.",
        name="Test2025 p1",
        doc=doc,
        embedding=[0.25, 0.75],
    )
    docs.texts.append(text)
    await docs.texts_index.add_texts_and_embeddings([text])

    await index.add_document(
        {
            "file_location": "paper.pdf",
            "body": text.text,
            "title": "Test Paper",
            "year": "2025",
        },
        document=docs,
    )
    await index.save_index()

    # Verify files.zip is valid compressed JSON, not pickle
    file_index_bytes = await (await index.file_index_filename).read_bytes()
    assert json.loads(zlib.decompress(file_index_bytes).decode("utf-8")) == {
        "paper.pdf": index.filehash(text.text)
    }

    reloaded = SearchIndex(index_name="safe_idx", index_directory=tmp_path)
    results = await reloaded.query("band gap")
    assert len(results) == 1
    assert results[0] == docs

    # Empty texts_index (as produced by Docs.aadd_texts before _build_texts_index)
    # must stay empty after JSON reload so subsequent indexing does not duplicate chunks,
    # and integer DocKeys must preserve their type rather than becoming strings.
    empty_ti_docs = Docs()
    int_doc = DocDetails(
        docname="Int2025",
        citation="Int (2025)",
        dockey=42,
        title="Integer Key Paper",
        year=2025,
    )
    empty_ti_docs.docs[42] = int_doc
    empty_ti_docs.docnames.add("Int2025")
    empty_ti_text = Text(
        text="Perovskite tolerance factor.",
        name="Int2025 p1",
        doc=int_doc,
        embedding=[0.5, 0.5],
    )
    empty_ti_docs.texts.append(empty_ti_text)
    await index.add_document(
        {
            "file_location": "int_key.pdf",
            "body": empty_ti_text.text,
            "title": "Integer Key Paper",
            "year": "2025",
        },
        document=empty_ti_docs,
    )
    await index.save_index()
    reloaded_int = await SearchIndex(
        index_name="safe_idx", index_directory=tmp_path
    ).get_saved_object("int_key.pdf")
    assert isinstance(reloaded_int, Docs)
    assert reloaded_int == empty_ti_docs
    assert 42 in reloaded_int.docs
    assert isinstance(reloaded_int.texts_index, type(empty_ti_docs.texts_index))
    assert reloaded_int.texts_index.texts == []

    # Both 1 and "1" DocKeys (plus unsupported custom keys) must be handled cleanly
    mixed_key_docs = Docs()
    mixed_key_docs.docs[1] = DocDetails(docname="A", citation="A", dockey=1)
    mixed_key_docs.docs["1"] = DocDetails(docname="B", citation="B", dockey="1")
    encoded_mixed = SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(
        mixed_key_docs
    )
    decoded_mixed = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        encoded_mixed
    )
    assert isinstance(decoded_mixed, Docs)
    assert decoded_mixed == mixed_key_docs
    assert 1 in decoded_mixed.docs
    assert "1" in decoded_mixed.docs

    bad_key_docs = Docs()
    bad_key_docs.docs[1, 2] = DocDetails(docname="C", citation="C", dockey="c")
    with pytest.raises(ValueError, match="Unsupported DocKey type"):
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(bad_key_docs)

    # UUID DocKeys preserve type across dict keys, nested doc.dockey, texts, and deleted_dockeys
    uid = uuid4()
    del_uid = uuid4()
    uuid_docs = Docs()
    uuid_doc = Doc(docname="UUID2025", citation="UUID (2025)", dockey=uid)
    assert uuid_doc.dockey == uid
    uuid_docs.docs[uid] = uuid_doc
    uuid_docs.docnames.add("UUID2025")
    uuid_docs.deleted_dockeys.add(del_uid)
    uuid_text = Text(text="Solid electrolyte.", name="UUID2025 p1", doc=uuid_doc)
    uuid_docs.texts.append(uuid_text)
    encoded_uuid = SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(uuid_docs)
    decoded_uuid = cast(
        Docs, SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(encoded_uuid)
    )
    assert decoded_uuid == uuid_docs
    assert uid in decoded_uuid.docs
    assert isinstance(decoded_uuid.docs[uid].dockey, type(uid))
    assert decoded_uuid.texts[0].doc.dockey == uid
    assert del_uid in decoded_uuid.deleted_dockeys
    decoded_uuid.delete(dockey=uid)
    assert uid in decoded_uuid.deleted_dockeys

    # Non-Docs BaseModels serialize cleanly without invoking Docs validation
    single_doc = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(uuid_doc)
    )
    assert isinstance(single_doc, Doc)
    assert single_doc.dockey == uid

    class CustomRecord(BaseModel):
        label: str
        score: float

    custom_payload = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(
            CustomRecord(label="gap", score=3.4)
        )
    )
    assert custom_payload == {"label": "gap", "score": 3.4}

    class DocsLikeModel(BaseModel):
        docs: dict[str, str]
        texts: list[str]

    docs_like_payload = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(
            DocsLikeModel(docs={"a": "b"}, texts=["x"])
        )
    )
    assert type(docs_like_payload) is dict
    assert docs_like_payload == {"docs": {"a": "b"}, "texts": ["x"]}

    # Poisoning files.zip or docs storage with pickle must fail without executing __reduce__
    marker = tmp_path / "pwned.txt"

    class ExploitPayload:
        def __reduce__(self):
            return (Path.write_text, (marker, "pwned"))

    poisoned_index = SearchIndex(index_name="poison_idx", index_directory=tmp_path)
    file_index_path = await poisoned_index.file_index_filename
    await file_index_path.write_bytes(zlib.compress(pickle.dumps(ExploitPayload())))
    with pytest.raises(ValueError, match="allow_unsafe_pickle=False"):
        _ = await poisoned_index.index_files
    assert not marker.exists()

    with pytest.raises(ValueError, match="allow_unsafe_pickle=False"):
        SearchDocumentStorage.PICKLE_COMPRESSED.read_from_string(
            zlib.compress(pickle.dumps(ExploitPayload()))
        )
    assert not marker.exists()

    # get_directory_index(build=False) refuses legacy pickled files.zip,
    # while build=True clears and rebuilds it with JSON storage.
    paper_dir = tmp_path / "papers"
    paper_dir.mkdir()
    rebuild_settings = Settings(
        agent=AgentSettings(
            index=IndexSettings(
                paper_directory=paper_dir,
                index_directory=tmp_path,
                name="legacy_rebuild_idx",
            )
        )
    )
    legacy_rebuild_index = SearchIndex(
        index_name="legacy_rebuild_idx", index_directory=tmp_path
    )
    legacy_rebuild_path = await legacy_rebuild_index.file_index_filename
    await legacy_rebuild_path.write_bytes(zlib.compress(pickle.dumps({"old.pdf": "1"})))
    with pytest.raises(ValueError, match="allow_unsafe_pickle=False"):
        await get_directory_index(settings=rebuild_settings, build=False)
    rebuilt_index = await get_directory_index(settings=rebuild_settings, build=True)
    assert await rebuilt_index.index_files == {}
    assert not await legacy_rebuild_path.exists()

    # Trusted legacy pickle loading reads both legacy files.zip and {hash}.zip docs,
    # even alongside newly saved JSON_DOCS_COMPRESSED entries.
    legacy_writer = SearchIndex(
        index_name="legacy_idx",
        index_directory=tmp_path,
        storage=SearchDocumentStorage.PICKLE_COMPRESSED,
        allow_unsafe_pickle=True,
    )
    await legacy_writer.add_document(
        {
            "file_location": "a.pdf",
            "body": text.text,
            "title": "Legacy",
            "year": "2024",
        },
        document=docs,
    )
    await legacy_writer.save_index()
    legacy_path = await legacy_writer.file_index_filename
    await legacy_path.write_bytes(
        zlib.compress(pickle.dumps({"a.pdf": legacy_writer.filehash(text.text)}))
    )

    blocked_reader = SearchIndex(index_name="legacy_idx", index_directory=tmp_path)
    with pytest.raises(ValueError, match="allow_unsafe_pickle=False"):
        await blocked_reader.index_files

    legacy_reader = SearchIndex(
        index_name="legacy_idx",
        index_directory=tmp_path,
        allow_unsafe_pickle=True,
    )
    assert await legacy_reader.get_saved_object("a.pdf") == docs
    await legacy_reader.add_document(
        {
            "file_location": "b.pdf",
            "body": empty_ti_text.text,
            "title": "New JSON",
            "year": "2025",
        },
        document=empty_ti_docs,
    )
    await legacy_reader.save_index()

    mixed_reader = SearchIndex(
        index_name="legacy_idx",
        index_directory=tmp_path,
        allow_unsafe_pickle=True,
    )
    assert await mixed_reader.get_saved_object("a.pdf") == docs
    assert await mixed_reader.get_saved_object("b.pdf") == empty_ti_docs
    # Without opt-in, a remaining .zip doc blob raises UnsafePickleError instead of FileNotFoundError
    strict_reader = SearchIndex(index_name="legacy_idx", index_directory=tmp_path)
    assert await strict_reader.get_saved_object("b.pdf") == empty_ti_docs
    with pytest.raises(ValueError, match="allow_unsafe_pickle=False"):
        await strict_reader.get_saved_object("a.pdf")

    # Unique docnames (even when DocDetails.key != docname) and ParsedMedia tuple/bytes
    # info survive compressed JSON round-trip cleanly.
    colliding_doc = DocDetails(
        dockey="k-collide",
        docname="Smith2020",
        key="Smith2020",
        citation="Smith (2020)",
    )
    colliding_doc.docname = "Smith2020a"
    media_item = ParsedMedia(
        index=0,
        data=b"png-bytes",
        info={
            "bbox": (1.0, 2.0, 3.0, 4.0),
            "irect": (0, 0, 10, 10),
            "info_hashable": "media-1",
            "raw_meta": b"\x01\x02",
        },
    )
    media_text = Text(
        text="Chunk with media",
        name="Smith2020a p1",
        doc=colliding_doc,
        media=[media_item],
    )
    rich_docs = Docs(docs={"k-collide": colliding_doc}, texts=[media_text])
    rich_restored = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(rich_docs)
    )
    assert isinstance(rich_restored, Docs)
    assert rich_restored == rich_docs
    assert rich_restored.docs["k-collide"].docname == "Smith2020a"
    assert rich_restored.texts[0].doc.docname == "Smith2020a"
    assert isinstance(rich_restored.texts[0].media[0].info["bbox"], tuple)
    assert rich_restored.texts[0].media[0].info["raw_meta"] == b"\x01\x02"

    # Legacy pickled files.zip on a JSON_MODEL_DUMP index (like answers) is safely
    # recovered from Tantivy + JSON docs without invoking pickle.loads().
    answers_index = SearchIndex(
        fields=[*SearchIndex.REQUIRED_FIELDS, "question"],
        index_name="answers_legacy_idx",
        index_directory=tmp_path,
        storage=SearchDocumentStorage.JSON_MODEL_DUMP,
    )
    await answers_index.add_document(
        {"file_location": "sess-1", "body": "Answer body", "question": "Q1"},
        document=CustomRecord(label="ans", score=1.0),
    )
    await answers_index.save_index()
    answers_files_path = await answers_index.file_index_filename
    await answers_files_path.write_bytes(zlib.compress(pickle.dumps(ExploitPayload())))
    recovered_answers = SearchIndex(
        fields=[*SearchIndex.REQUIRED_FIELDS, "question"],
        index_name="answers_legacy_idx",
        index_directory=tmp_path,
        storage=SearchDocumentStorage.JSON_MODEL_DUMP,
    )
    assert await recovered_answers.get_saved_object("sess-1") == {
        "label": "ans",
        "score": 1.0,
    }
    assert not marker.exists()

    # Rebuilding a legacy index clears _OPENED_INDEX_CACHE so stale handles are not reused.
    cached_legacy = SearchIndex(
        index_name="cached_rebuild_idx", index_directory=tmp_path
    )
    await cached_legacy.add_document(
        {"file_location": "old.pdf", "body": "Old body", "title": "Old", "year": "2020"}
    )
    await cached_legacy.save_index()
    cached_legacy_path = await cached_legacy.file_index_filename
    await cached_legacy_path.write_bytes(zlib.compress(pickle.dumps({"old.pdf": "1"})))
    cached_settings = Settings(
        agent=AgentSettings(
            index=IndexSettings(
                paper_directory=paper_dir,
                index_directory=tmp_path,
                name="cached_rebuild_idx",
            )
        )
    )
    rebuilt_cached = await get_directory_index(settings=cached_settings, build=True)
    assert await rebuilt_cached.count == 0
    reopened_cached = SearchIndex(
        index_name="cached_rebuild_idx", index_directory=tmp_path
    )
    assert await reopened_cached.count == 0

    # Partial pickle migration (JSON files.zip pointing to leftover .zip blob)
    # still triggers rebuild on default sync.
    partial_idx = SearchIndex(index_name="partial_mig_idx", index_directory=tmp_path)
    partial_docs_dir = await partial_idx.docs_index_directory
    await partial_idx.add_document(
        {
            "file_location": "old.pdf",
            "body": "Legacy body",
            "title": "Old",
            "year": "2020",
        }
    )
    await partial_idx.save_index()
    old_hash = partial_idx.filehash("Legacy body")
    await (partial_docs_dir / f"{old_hash}.zip").write_bytes(
        zlib.compress(pickle.dumps(docs))
    )
    partial_settings = Settings(
        agent=AgentSettings(
            index=IndexSettings(
                paper_directory=paper_dir,
                index_directory=tmp_path,
                name="partial_mig_idx",
            )
        )
    )
    rebuilt_partial = await get_directory_index(settings=partial_settings, build=True)
    assert await rebuilt_partial.index_files == {}
    assert not await (partial_docs_dir / f"{old_hash}.zip").exists()

    # remove_from_index must not delete a blob still referenced by another file_location.
    shared_idx = SearchIndex(index_name="shared_blob_idx", index_directory=tmp_path)
    await shared_idx.add_document(
        {
            "file_location": "dup1.pdf",
            "body": text.text,
            "title": "Dup1",
            "year": "2025",
        },
        document=docs,
    )
    await shared_idx.add_document(
        {
            "file_location": "dup2.pdf",
            "body": text.text,
            "title": "Dup2",
            "year": "2025",
        },
        document=docs,
    )
    await shared_idx.save_index()
    shared_hash = shared_idx.filehash(text.text)
    shared_blob = (await shared_idx.docs_index_directory) / f"{shared_hash}.json.zlib"
    await shared_idx.remove_from_index("dup1.pdf")
    assert await shared_blob.exists()
    assert await shared_idx.get_saved_object("dup2.pdf") == docs
    await shared_idx.remove_from_index("dup2.pdf")
    assert not await shared_blob.exists()

    # Read-only answers recovery must succeed without failing on write permission errors.
    ro_answers = SearchIndex(
        fields=[*SearchIndex.REQUIRED_FIELDS, "question"],
        index_name="answers_ro_idx",
        index_directory=tmp_path,
        storage=SearchDocumentStorage.JSON_MODEL_DUMP,
    )
    await ro_answers.add_document(
        {"file_location": "sess-ro", "body": "Read-only ans", "question": "Q-ro"},
        document=CustomRecord(label="ro", score=2.0),
    )
    await ro_answers.save_index()
    ro_files_zip = await ro_answers.file_index_filename
    await ro_files_zip.write_bytes(zlib.compress(pickle.dumps({"sess-ro": "deadbeef"})))
    os.chmod(ro_files_zip, 0o444)
    try:
        ro_reader = SearchIndex(
            fields=[*SearchIndex.REQUIRED_FIELDS, "question"],
            index_name="answers_ro_idx",
            index_directory=tmp_path,
            storage=SearchDocumentStorage.JSON_MODEL_DUMP,
        )
        assert await ro_reader.get_saved_object("sess-ro") == {
            "label": "ro",
            "score": 2.0,
        }
    finally:
        os.chmod(ro_files_zip, 0o644)

    # Custom indexable objects (e.g. PyMuPDF IRect) in ParsedMedia.info and dict
    # payloads with extra keys beside __pqa_type__ survive round-trip cleanly.
    class RectLike:
        def __init__(self, coords: tuple[int, ...]) -> None:
            self._coords = coords

        def __len__(self) -> int:
            return len(self._coords)

        def __getitem__(self, idx: int) -> int:
            return self._coords[idx]

    extra_media = ParsedMedia(
        index=0,
        data=b"png",
        info={
            "info_hashable": "rect-case",
            "user_dict": {"__pqa_type__": "tuple", "value": [1], "extra": 2},
        },
    )
    extra_media.info["irect_obj"] = RectLike((1, 2, 3, 4))  # type: ignore[assignment]
    rect_text = Text(text="Rect", name="R1", doc=colliding_doc, media=[extra_media])
    rect_docs = Docs(docs={"k-collide": colliding_doc}, texts=[rect_text])
    rect_restored = SearchDocumentStorage.JSON_DOCS_COMPRESSED.read_from_string(
        SearchDocumentStorage.JSON_DOCS_COMPRESSED.write_to_string(rect_docs)
    )
    assert isinstance(rect_restored, Docs)
    assert rect_restored.texts[0].media[0].info["irect_obj"] == (1, 2, 3, 4)
    assert rect_restored.texts[0].media[0].info["user_dict"] == {
        "__pqa_type__": "tuple",
        "value": [1],
        "extra": 2,
    }
