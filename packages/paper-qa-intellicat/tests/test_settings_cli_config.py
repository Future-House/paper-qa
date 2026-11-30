# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
import json
from pathlib import Path

import httpx
import pytest
from paperqa import Settings

from paperqa_intellicat import cli
from paperqa_intellicat.annotate import annotate_state, clear_state
from paperqa_intellicat.config import IntellicatConfig, get_config
from paperqa_intellicat.dossier import IntellicatClient
from paperqa_intellicat.settings import (
    AGENT_ADDENDUM,
    CALLBACK_EVENT,
    SUMMARY_ADDENDUM,
    SYSTEM_ADDENDUM,
    intellicat_settings,
)

pytestmark = pytest.mark.offline

# --- config ------------------------------------------------------------------------------------


def test_config_from_environment() -> None:
    cfg = IntellicatConfig.from_env(
        {
            "INTELLICAT_API_KEY": "k",
            "INTELLICAT_API_BASE_URL": "https://example.org/",
            "INTELLICAT_CACHE_DIR": "/var/cache/x",
            "INTELLICAT_OPENALEX_REFERENCES": "True",
            "INTELLICAT_GROUPING": "modularity",
        }
    )
    assert cfg.active
    assert cfg.base_url == "https://example.org"
    assert cfg.cache_dir == Path("/var/cache/x")
    assert cfg.openalex_references
    assert cfg.grouping == "modularity"
    assert not IntellicatConfig.from_env({}).active


def test_config_never_shows_keys() -> None:
    shown = repr(IntellicatConfig(api_key="secret", openalex_api_key="oa-secret"))
    assert "secret" not in shown
    assert shown.count("<set>") == 2


# --- settings ----------------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", [SUMMARY_ADDENDUM, SYSTEM_ADDENDUM, AGENT_ADDENDUM])
def test_addenda_are_safe_inside_format_templates(prompt: str) -> None:
    assert prompt.format() == prompt  # no stray braces


def test_settings(api_key: str) -> None:
    s = intellicat_settings(grouping="modularity")
    assert (
        s.parsing.parse_pdf is Settings().parsing.parse_pdf
    )  # papers parsed as without us
    assert s.agent.callbacks[CALLBACK_EVENT] == [annotate_state]
    assert isinstance(s, Settings)
    assert s.prompts.summary_json_system.endswith(SUMMARY_ADDENDUM)
    assert s.agent.agent_system_prompt.endswith(AGENT_ADDENDUM)
    assert callable(s.custom_context_serializer)
    with pytest.raises(ValueError, match="Unknown grouping"):
        intellicat_settings(grouping="nope")


# --- command line ------------------------------------------------------------------------------


def test_cli_needs_a_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["field", "10.1234/a"]) == 2
    assert "INTELLICAT_API_KEY" in capsys.readouterr().err


def test_cli_field(monkeypatch: pytest.MonkeyPatch, capsys, api_key: str) -> None:
    from test_field import the_field

    from paperqa_intellicat import field as field_module
    from paperqa_intellicat.field import build_field

    async def field_of(dois, grouping=None):
        papers, lineage = the_field()
        return build_field(papers, lineage, grouping)

    monkeypatch.setattr(field_module, "field_of", field_of)
    assert cli.main(["field", "10.8/p0", "--grouping", "lineage"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("10/10 papers on record; contamination")
    assert "Strand A:" in out


def test_cli_dossier(monkeypatch: pytest.MonkeyPatch, capsys, api_key: str) -> None:
    from test_notes import dossier

    from paperqa_intellicat import dossier as dossier_module

    async def get_dossier(doi):
        return dossier()

    monkeypatch.setattr(dossier_module, "get_dossier", get_dossier)
    assert cli.main(["dossier", "10.9/paper"]) == 0
    assert "credibility record for THIS paper" in capsys.readouterr().out
    assert cli.main(["dossier", "10.9/paper", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["doi"] == "10.9/paper"


# --- the HTTP client ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_batches_retries_and_keys_by_normalized_doi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
            )
        dois = json.loads(request.content)["dois"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "hit": d != "10.1234/miss",
                        "normalized_doi": d.lower(),
                        "evidence": {"doi": d},
                    }
                    for d in dois
                ]
            },
        )

    dois = [f"10.1234/W{i}" for i in range(120)] + ["10.1234/miss"]
    async with IntellicatClient("k", transport=httpx.MockTransport(handler)) as client:
        got = await client.score(dois)
    assert len(requests) == 1 + 3  # one rate-limited, then three batches of up to 50
    assert all(r.headers["X-API-Key"] == "k" for r in requests)
    assert all(r.url.path == "/api/v1/score/batch" for r in requests)
    assert len(got) == 120
    assert got["10.1234/w7"] == {"doi": "10.1234/W7"}


@pytest.mark.asyncio
async def test_client_gives_up_after_repeated_rate_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    transport = httpx.MockTransport(lambda _: httpx.Response(429))
    async with IntellicatClient("k", transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.score(["10.1234/a"])


def test_default_config_is_inactive() -> None:
    assert not get_config().active


@pytest.mark.asyncio
async def test_client_side_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import time

    monkeypatch.setenv("INTELLICAT_MAX_RPS", "50")
    monkeypatch.setenv("INTELLICAT_MAX_CONCURRENT", "2")
    active, peak = 0, 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, json={"results": []})

    t0 = time.perf_counter()
    async with IntellicatClient("k", transport=httpx.MockTransport(handler)) as client:
        await client.score([f"10.1234/w{i}" for i in range(500)])  # 10 batches
    assert peak <= 2
    assert time.perf_counter() - t0 >= 9 / 50  # ten requests, at most 50 a second


# --- `ask` ---------------------------------------------------------------------------------------


@pytest.fixture
def pqa_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import paperqa.settings
    import paperqa.utils

    (tmp_path / "settings").mkdir()
    for module in (paperqa.utils, paperqa.settings):
        monkeypatch.setattr(module, "pqa_directory", lambda name: tmp_path / name)
    return tmp_path


def _ask_args(*argv: str):
    import argparse

    parsed: dict = {}

    def capture(args: argparse.Namespace) -> int:
        parsed["args"] = args
        return 0

    real = cli._ask
    cli._ask = capture
    try:
        cli.main(["ask", "q", *argv])
    finally:
        cli._ask = real
    return parsed["args"]


def test_ask_settings_layer_overrides_and_intellicat(
    tmp_path: Path, api_key: str
) -> None:
    args = _ask_args(
        "--paper-dir", str(tmp_path),
        "--llm", "m-answer",
        "--summary-llm", "m-summary",
        "--embedding", "m-embed",
        "--set", "parsing.multimodal=false",
        "--set", "agent.index.concurrency=1",
    )  # fmt: skip
    s = cli.ask_settings(args)
    assert (s.llm, s.summary_llm, s.embedding) == ("m-answer", "m-summary", "m-embed")
    assert s.agent.agent_llm == "m-answer"
    assert s.parsing.multimodal is False
    assert s.agent.index.concurrency == 1
    assert str(s.agent.index.paper_directory) == str(tmp_path.resolve())
    assert s.agent.callbacks[CALLBACK_EVENT] == [annotate_state]
    assert s.prompts.system.endswith(SYSTEM_ADDENDUM)
    assert s.custom_context_serializer is not None


def test_ask_starts_from_a_named_preset(pqa_home: Path, api_key: str) -> None:
    (pqa_home / "settings" / "mine.json").write_text(
        json.dumps({"prompts": {"system": "My system prompt."}})
    )
    s = cli.ask_settings(_ask_args("--settings", "mine"))
    assert s.prompts.system == "My system prompt." + SYSTEM_ADDENDUM
    assert s.agent.callbacks[CALLBACK_EVENT] == [annotate_state]


def test_ask_rejects_a_malformed_set(api_key: str) -> None:
    with pytest.raises(SystemExit, match="key=value"):
        cli.ask_settings(_ask_args("--set", "nonsense"))


def test_cli_ask_runs_paperqas_agent(
    monkeypatch: pytest.MonkeyPatch, capsys, api_key: str, tmp_path: Path
) -> None:
    import importlib
    from types import SimpleNamespace

    agents_main = importlib.import_module(
        "paperqa.agents.main"
    )  # `paperqa.agents.main` is
    # also a function name, so attribute access would find the function

    seen = {}

    async def agent_query(question, settings, agent_type=None):
        seen["question"], seen["settings"] = question, settings
        return SimpleNamespace(
            session=SimpleNamespace(formatted_answer="Answer [1].", answer="Answer.")
        )

    monkeypatch.setattr(agents_main, "agent_query", agent_query)
    assert cli.main(["ask", "Why?", "--paper-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "Answer [1]."
    assert seen["question"] == "Why?"
    assert seen["settings"].custom_context_serializer is not None


# --- intellicat_settings keeps what the user set ------------------------------------------------


def test_settings_append_to_the_users_own_prompts(api_key: str) -> None:
    base = Settings(prompts={"system": "My system prompt."})
    base.agent.agent_system_prompt = "My agent prompt."
    s = intellicat_settings(base)
    assert s.prompts.system == "My system prompt." + SYSTEM_ADDENDUM
    assert s.agent.agent_system_prompt == "My agent prompt." + AGENT_ADDENDUM
    again = intellicat_settings(s)  # applying twice adds the guidance once
    assert again.prompts.system == s.prompts.system


def test_settings_keep_callbacks_and_chain_a_custom_serializer(api_key: str) -> None:
    from paperqa_intellicat.brief import is_intellicat_serializer

    async def mine(settings, contexts, question, pre_str):
        return "my context"

    base = Settings()
    base.custom_context_serializer = mine

    def done(state):
        return None

    base.agent.callbacks = {"gen_answer_completed": [done]}
    s = intellicat_settings(base)
    assert is_intellicat_serializer(s.custom_context_serializer)
    assert s.agent.callbacks == {
        "gen_answer_completed": [done, clear_state],
        CALLBACK_EVENT: [annotate_state],
    }
    again = intellicat_settings(s)
    assert again.agent.callbacks[CALLBACK_EVENT] == [annotate_state]  # added once
    assert again.agent.callbacks["gen_answer_completed"] == [done, clear_state]
    assert (
        again.custom_context_serializer is s.custom_context_serializer
    )  # not wrapped twice


@pytest.mark.asyncio
async def test_chained_serializer_puts_the_brief_before_the_users_context(
    api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paperqa_intellicat import brief as brief_module

    async def mine(settings, contexts, question, pre_str):
        return "my context"

    async def field_brief(gathered, used, grouping):
        return "BRIEF"

    monkeypatch.setattr(brief_module, "field_brief", field_brief)
    base = Settings()
    base.custom_context_serializer = mine
    s = intellicat_settings(base)
    assert await s.custom_context_serializer(s, [], "q", None) == "BRIEF\n\nmy context"


def test_nested_overrides_keep_the_rest(api_key: str) -> None:
    s = intellicat_settings(parsing={"multimodal": False}, llm="m")
    assert s.parsing.multimodal is False
    assert s.llm == "m"
    assert s.agent.callbacks[CALLBACK_EVENT] == [annotate_state]
    assert (
        s.parsing.reader_config["chunk_chars"]
        == Settings().parsing.reader_config["chunk_chars"]
    )


def test_without_a_key_settings_are_left_alone() -> None:
    base = Settings()
    s = intellicat_settings(base)
    assert s.prompts.system == base.prompts.system
    assert not s.agent.callbacks
    assert s.custom_context_serializer is None


# --- `pqa`, with Intellicat ----------------------------------------------------------------------


def _pqa(monkeypatch: pytest.MonkeyPatch, *argv: str) -> dict:
    import paperqa.agents

    seen: dict = {}

    def ask(query, settings):
        seen["query"], seen["settings"] = query, settings

    def build_index(name, directory, settings):
        seen["index"], seen["directory"], seen["settings"] = name, directory, settings

    monkeypatch.setattr(paperqa.agents, "ask", ask)
    monkeypatch.setattr(paperqa.agents, "build_index", build_index)
    monkeypatch.setattr(
        "sys.argv", ["paperqa-intellicat", "pqa", "--bogus"]
    )  # never read
    seen["code"] = cli.main(["pqa", *argv])
    return seen


def test_pqa_is_paperqas_command_line_with_intellicat(
    monkeypatch: pytest.MonkeyPatch, api_key: str
) -> None:
    seen = _pqa(
        monkeypatch,
        "--settings", "fast",
        "--llm", "my-model",
        "--parsing.multimodal", "false",
        "ask", "Why?",
    )  # fmt: skip
    s = seen["settings"]
    assert seen["code"] == 0
    assert seen["query"] == "Why?"
    assert s.llm == "my-model"  # PaperQA's own settings flags
    assert s.parsing.multimodal is False
    assert s.summary_llm == Settings.from_name("fast").summary_llm  # the named preset
    assert s.agent.callbacks[CALLBACK_EVENT] == [annotate_state]
    assert s.prompts.system.endswith(SYSTEM_ADDENDUM)
    assert s.custom_context_serializer is not None


def test_pqa_defaults_and_index(monkeypatch: pytest.MonkeyPatch, api_key: str) -> None:
    seen = _pqa(monkeypatch, "index", "papers/")
    assert (seen["index"], seen["directory"]) == ("default", "papers/")
    hq = Settings.from_name("high_quality")  # pqa's default preset
    assert seen["settings"].answer.evidence_k == hq.answer.evidence_k


def test_pqa_without_a_key_is_plain_pqa(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _pqa(monkeypatch, "--settings", "fast", "ask", "Why?")
    assert not seen["settings"].agent.callbacks
    assert seen["settings"].custom_context_serializer is None


def test_pqa_without_arguments_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["pqa"]) == 2
    assert "PaperQA CLI, with Intellicat" in capsys.readouterr().out


def test_pqa_save_writes_plain_paperqa_settings(
    pqa_home: Path, api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import paperqa.agents

    monkeypatch.setattr(paperqa.agents, "pqa_directory", lambda name: pqa_home / name)
    monkeypatch.setattr("sys.argv", ["paperqa-intellicat", "pqa", "--bogus"])
    assert cli.main(["pqa", "--settings", "fast", "save", "mine"]) == 0
    saved = json.loads((pqa_home / "settings" / "mine.json").read_text())
    assert saved["summary_llm"] == Settings.from_name("fast").summary_llm
    assert SYSTEM_ADDENDUM not in (saved["prompts"]["system"] or "")  # added when used


@pytest.mark.parametrize("with_key", [True, False])
def test_pqa_view_mentions_the_layer_only_when_it_is_there(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    with_key: bool,
) -> None:
    if with_key:
        monkeypatch.setenv("INTELLICAT_API_KEY", "test-key")
    monkeypatch.setattr("sys.argv", ["paperqa-intellicat", "pqa", "--bogus"])
    assert cli.main(["pqa", "--settings", "fast", "view"]) == 0
    assert ("Intellicat callbacks" in capsys.readouterr().err) is with_key


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "retried"),
    [
        (httpx.Response(429, headers={"Retry-After": "2"}), True),
        (httpx.Response(503, headers={"Retry-After": "7"}), True),
        (httpx.Response(502), False),
        (httpx.Response(500), False),
    ],
    ids=["429", "503", "502", "500"],
)
async def test_client_repeats_only_what_the_api_says_to(
    monkeypatch: pytest.MonkeyPatch, first: httpx.Response, retried: bool
) -> None:
    """429 and 503 processed and billed nothing: wait Retry-After (plus jitter), repeat."""
    import asyncio

    waits: list[float] = []

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", record_wait)
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            return first
        return httpx.Response(200, json={"results": []})

    async with IntellicatClient("k", transport=httpx.MockTransport(handler)) as client:
        if retried:
            await client.score(["10.1234/a"])
            after = float(first.headers["Retry-After"])
            retry_waits = [w for w in waits if w >= 1]  # not the 1/50 s pacing
            assert len(retry_waits) == 1
            assert after <= retry_waits[0] <= after + 0.5
        else:
            with pytest.raises(httpx.HTTPStatusError):
                await client.score(["10.1234/a"])
    assert len(sent) == (2 if retried else 1)


@pytest.mark.asyncio
async def test_client_repeats_a_request_that_timed_out() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"results": []})

    async with IntellicatClient("k", transport=httpx.MockTransport(handler)) as client:
        assert await client.score(["10.1234/a"]) == {}
    assert len(sent) == 2


def test_ask_with_the_default_settings_name(tmp_path: Path, api_key: str) -> None:
    """PaperQA builds "default" by name only for its own CLI; `ask` builds it directly."""
    args = _ask_args("--paper-dir", str(tmp_path), "--settings", "default")
    s = cli.ask_settings(args)
    assert s.prompts.system.endswith(SYSTEM_ADDENDUM)
