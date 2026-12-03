import logging

import httpx
import pytest

from paperqa_intellicat import openalex

pytestmark = pytest.mark.offline
TITLE_OF = openalex.title_of  # conftest stubs it for every test; this module tests it


def fake_openalex(works: dict[str, list[str]], ids: dict[str, str], fail: bool = False):
    """A MockTransport for OpenAlex /works that records each request's query parameters.

    `works` maps paper DOIs to their referenced W-ids; `ids` maps W-ids to DOIs.
    """
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        if fail:
            return httpx.Response(500, json={"error": "boom"})
        kind, _, values = params["filter"].partition(":")
        wanted = values.split("|")
        if kind == "doi":
            results = [
                {
                    "doi": f"https://doi.org/{d}",
                    "referenced_works": [f"https://openalex.org/{w}" for w in works[d]],
                }
                for d in wanted
                if d in works
            ]
        else:
            results = [
                {"id": f"https://openalex.org/{w}", "doi": f"https://doi.org/{ids[w]}"}
                for w in wanted
                if w in ids
            ]
        return httpx.Response(200, json={"results": results})

    return httpx.MockTransport(handler), seen


@pytest.mark.asyncio
async def test_one_paper_two_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENALEX_MAILTO", "someone@example.org")
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-key")
    transport, seen = fake_openalex(
        {"10.1/p": ["W1", "W2", "W3"]}, {"W1": "10.1/A", "W3": "10.1/c"}
    )
    await openalex.fetch(["10.1/P"], transport=transport)
    assert await openalex.reference_dois("10.1/p") == ["10.1/a", "10.1/c"]
    assert len(seen) == 2
    assert seen[0]["select"] == "doi,referenced_works"
    assert seen[1]["select"] == "id,doi"
    assert all(
        s["mailto"] == "someone@example.org" and s["api_key"] == "oa-key" for s in seen
    )


@pytest.mark.asyncio
async def test_budget_is_shared_fairly_across_papers() -> None:
    works = {f"10.1/p{i}": [f"W{i}_{j}" for j in range(150)] for i in range(3)}
    ids = {w: f"10.2/{w.lower()}" for refs in works.values() for w in refs}
    transport, seen = fake_openalex(works, ids)
    await openalex.fetch(list(works), max_batches=3, transport=transport)
    assert len(seen) == 3  # one for the records, two for 200 of the 450 references
    got = [await openalex.reference_dois(d) for d in works]
    assert [len(g) for g in got] in ([67, 67, 66], [67, 66, 67], [66, 67, 67])


@pytest.mark.asyncio
async def test_papers_openalex_lacks_are_not_asked_again() -> None:
    transport, seen = fake_openalex({}, {})
    await openalex.fetch(["10.1/missing"], transport=transport)
    await openalex.fetch(["10.1/missing"], transport=transport)
    assert len(seen) == 1
    assert await openalex.reference_dois("10.1/missing") is None


@pytest.mark.asyncio
async def test_failure_is_quiet_and_never_logs_the_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-oa-key")
    transport, _ = fake_openalex({}, {}, fail=True)
    with caplog.at_level(logging.WARNING):
        await openalex.fetch(["10.1/p"], transport=transport)
    assert "secret-oa-key" not in caplog.text
    assert "500" in caplog.text


def test_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not openalex.enabled()
    monkeypatch.setenv("INTELLICAT_OPENALEX_REFERENCES", "yes")
    assert openalex.enabled()


@pytest.mark.asyncio
async def test_complete_lists_are_kept_on_disk_and_partial_ones_are_not() -> None:
    works = {"10.1/small": ["W1"], "10.1/big": [f"W{i}" for i in range(2, 300)]}
    ids = {w: f"10.2/{w.lower()}" for refs in works.values() for w in refs}
    transport, _ = fake_openalex(works, ids)
    await openalex.fetch(
        list(works), max_batches=2, transport=transport
    )  # records + 100 ids
    openalex.clear_memory_cache()
    transport2, seen2 = fake_openalex(works, ids)
    await openalex.fetch(["10.1/small"], transport=transport2)
    assert not seen2  # read from disk
    assert await openalex.reference_dois("10.1/small") == ["10.2/w1"]
    await openalex.fetch(["10.1/big"], transport=transport2)
    assert seen2  # cut short before: looked up again


@pytest.mark.asyncio
async def test_only_lists_looked_up_in_full_are_complete() -> None:
    works = {"10.1/small": ["W1"], "10.1/big": [f"W{i}" for i in range(2, 300)]}
    ids = {w: f"10.2/{w.lower()}" for refs in works.values() for w in refs}
    transport, _ = fake_openalex(works, ids)
    await openalex.fetch(list(works), max_batches=2, transport=transport)
    assert openalex.complete("10.1/small")
    assert not openalex.complete("10.1/big")  # cut short: used, but not kept


@pytest.mark.asyncio
async def test_one_papers_list_cut_by_its_own_budget_is_final() -> None:
    """A long list cut by the per-paper budget would be cut at the same place again."""
    works = {"10.1/review": [f"W{i}" for i in range(250)]}
    ids = {w: f"10.2/{w.lower()}" for w in works["10.1/review"]}
    transport, _ = fake_openalex(works, ids)
    await openalex.fetch(["10.1/review"], transport=transport)
    assert openalex.complete("10.1/review")
    assert len(await openalex.reference_dois("10.1/review") or []) == 200
    openalex.clear_memory_cache()
    transport2, seen2 = fake_openalex(works, ids)
    await openalex.fetch(["10.1/review"], transport=transport2)
    assert not seen2  # read from disk: no second lookup


@pytest.mark.asyncio
async def test_title_lookups_are_repeated_after_a_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(openalex.asyncio, "sleep", no_wait)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={"display_name": "A title"})

    title = await TITLE_OF("10.1/x", transport=httpx.MockTransport(handler))
    assert title == "A title"
    assert calls["n"] == 2
