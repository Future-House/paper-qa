# pylint: disable=import-error  # sibling test modules
import json
from pathlib import Path

import pytest
from conftest import FakeScoreClient, finding, notice, record

from paperqa_intellicat import dossier as dossier_module
from paperqa_intellicat import openalex, severity
from paperqa_intellicat.dossier import (
    build_dossier,
    cached_dossier,
    doi_for_dockey,
    get_dossier,
    known_identity,
    own_doi_order,
    remember_identity,
    status_of,
    variants,
)

pytestmark = pytest.mark.offline

ROOT = "10.1000/root"
RETRACTED = "10.1000/retracted"  # cited directly; retracted for image manipulation
FLAGGED = "10.1000/flagged"  # cited directly; assessed, possible falsification
DEEP = "10.1000/deep"  # cited by FLAGGED; retracted, no stated reason
REVIEW = "10.1000/review"  # a flagged review
CLEAN = "10.1000/clean"  # unflagged
PREMISE = "10.1000/premise"  # flagged only for its premise


def field_records() -> list[dict]:
    return [
        record(ROOT, cci=60, flagged=[RETRACTED, FLAGGED, REVIEW, PREMISE]),
        record(
            RETRACTED,
            retracted=True,
            findings=[notice("retraction", ["Manipulation of Images"])],
            author="Rhea Retract",
            year=2006,
        ),
        record(
            FLAGGED,
            cci=20,
            findings=[finding(mode="caveat:Falsification")],
            flagged=[DEEP],
        ),
        record(DEEP, retracted=True),
        record(
            REVIEW,
            cci=40,
            review_similarity=0.99,
            findings=[finding(mode="caveat:Falsification")],
            flagged=[DEEP],
        ),
        record(CLEAN, cci=100, flagged=[DEEP]),
        record(
            PREMISE, cci=30, findings=[finding(mode="caveat:HomeopathicPharmacology")]
        ),
    ]


@pytest.mark.parametrize(
    ("ev", "status"),
    [
        (record("x", retracted=True, cci=99), "retracted"),
        (record("x"), "not_scored"),
        (record("x", cci=49), "flagged"),
        (record("x", cci=70), "caution"),
        (record("x", cci=95), "least_concern"),
        (record("x", cci=100), "no_flags"),
        (record("x", cci=95, topi=0.06), "caution"),
        (record("x", cci=100, dori=0.05), "caution"),
    ],
)
def test_status_of(ev: dict, status: str) -> None:
    assert status_of(ev) == status


@pytest.mark.asyncio
async def test_walk_two_steps_back() -> None:
    d = await build_dossier(FakeScoreClient(field_records()), ROOT)
    assert d.found
    assert d.references_from == "intellicat"
    assert next(w.doi for w in d.direct) == RETRACTED  # retracted first
    assert {w.doi for w in d.direct} == {RETRACTED, FLAGGED, REVIEW, PREMISE}
    by_doi = {w.doi: w for w in d.discredited}
    # Not discredited: a review (it relays) and a work flagged only for its premise.
    assert set(by_doi) == {RETRACTED, FLAGGED, DEEP}
    assert by_doi[RETRACTED].depths == [1]
    assert by_doi[RETRACTED].inherited == pytest.approx(
        1.0 * dossier_module.DEPTH_WEIGHT[1]
    )
    # DEEP: one path through FLAGGED, one through the review (reviews relay in full by default).
    assert by_doi[DEEP].depths == [2]
    assert by_doi[DEEP].paths == pytest.approx(2.0)
    assert by_doi[DEEP].inherited == pytest.approx(
        1 - (1 - 0.8 * dossier_module.DEPTH_WEIGHT[2]) ** 2
    )
    # Which of the paper's own references the paths come through, and which are reviews.
    assert by_doi[RETRACTED].via == [RETRACTED]
    assert d.cites(by_doi[RETRACTED])
    assert by_doi[DEEP].via == [FLAGGED, REVIEW]
    assert not d.cites(by_doi[DEEP])
    assert [(r.doi, r.is_review) for r in d.through(by_doi[DEEP])] == [
        (FLAGGED, False),
        (REVIEW, True),
    ]
    keep = 1.0
    for w in d.discredited:
        keep *= 1 - w.inherited
    assert d.inherited_concern == pytest.approx(1 - keep)
    assert d.discredited[0].inherited >= d.discredited[-1].inherited


@pytest.mark.asyncio
async def test_unknown_paper() -> None:
    d = await build_dossier(FakeScoreClient([]), ROOT)
    assert not d.found
    assert d.paper is None


@pytest.mark.asyncio
async def test_full_reference_list_passes_through_clean_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = [record(ROOT, cci=100), *field_records()[1:]]

    async def refs(doi: str) -> list[str]:
        assert doi == ROOT
        return [CLEAN]

    monkeypatch.setattr(openalex, "reference_dois", refs)
    monkeypatch.setattr(openalex, "complete", lambda _doi: True)
    client = FakeScoreClient(records)
    without = await build_dossier(client, ROOT)
    assert without.discredited == []
    with_refs = await build_dossier(client, ROOT, all_references=True)
    assert with_refs.references_from == "intellicat+openalex"
    assert [(w.doi, w.depths) for w in with_refs.discredited] == [(DEEP, [2])]
    assert (
        with_refs.direct == []
    )  # the clean reference is a path, not a flagged citation


@pytest.mark.asyncio
async def test_openalex_unavailable_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refs(doi: str) -> None:
        return None

    monkeypatch.setattr(openalex, "reference_dois", refs)
    d = await build_dossier(FakeScoreClient(field_records()), ROOT, all_references=True)
    assert d.references_from == "intellicat"
    assert {w.doi for w in d.discredited} == {RETRACTED, FLAGGED, DEEP}


@pytest.mark.asyncio
async def test_get_dossier_needs_a_key() -> None:
    assert await get_dossier(ROOT) is None


@pytest.mark.asyncio
async def test_get_dossier_caches_in_memory_and_on_disk(serve, isolated) -> None:
    fake = serve(field_records())
    first = await get_dossier(ROOT.upper())
    assert first is not None
    assert first.doi == ROOT
    n = len(fake.requests)
    assert await get_dossier(ROOT) is first
    dossier_module.clear_memory_cache()
    again = await get_dossier(ROOT)
    assert again == first
    assert len(fake.requests) == n  # served from disk
    assert cached_dossier(ROOT) == first
    on_disk = json.loads(next(isolated.glob("*root*.json")).read_text())
    assert on_disk["schema_version"] == dossier_module.SCHEMA_VERSION


@pytest.mark.asyncio
async def test_cached_dossier_rebuilt_when_full_references_are_wanted(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(field_records())

    async def refs(doi: str) -> list[str]:
        return []

    monkeypatch.setattr(openalex, "reference_dois", refs)
    monkeypatch.setattr(openalex, "complete", lambda _doi: True)
    plain = await get_dossier(ROOT, all_references=False)
    assert plain.references_from == "intellicat"
    full = await get_dossier(ROOT, all_references=True)
    assert full.references_from == "intellicat+openalex"
    # A dossier built from full references also serves plain requests.
    assert await get_dossier(ROOT, all_references=False) is full


@pytest.mark.asyncio
async def test_stale_schema_is_rebuilt(serve, isolated) -> None:
    fake = serve(field_records())
    await get_dossier(ROOT)
    path = next(isolated.glob("*root*.json"))
    data = json.loads(path.read_text())
    data["schema_version"] = 0
    path.write_text(json.dumps(data))
    dossier_module.clear_memory_cache()
    n = len(fake.requests)
    await get_dossier(ROOT)
    assert len(fake.requests) > n
    # An entry from before schema versions existed (no key at all) is stale too.
    data = json.loads(path.read_text())
    del data["schema_version"]
    path.write_text(json.dumps(data))
    dossier_module.clear_memory_cache()
    n = len(fake.requests)
    await get_dossier(ROOT)
    assert len(fake.requests) > n


def test_own_doi_order_puts_notices_last() -> None:
    hits = {
        "10.1000/paper": record("10.1000/paper", notice_doi="10.1000/notice"),
        "10.1000/notice": record("10.1000/notice", title="Retraction Note: A study"),
    }
    proposed = ["10.1000/notice", "10.1000/unknown", "10.1000/paper"]
    assert own_doi_order(proposed, hits) == ["10.1000/paper", "10.1000/notice"]


def test_variants_trim_run_on_text() -> None:
    assert variants("10.5555/abc19323article") == [
        "10.5555/abc19323article",
        "10.5555/abc19323",
    ]


def test_identity_registry_round_trip(isolated: Path) -> None:
    assert known_identity("abc") == (False, None)
    remember_identity("abc", "10.1000/x")
    remember_identity("def", None)  # Intellicat has no record: kept like any answer
    assert known_identity("abc") == (True, "10.1000/x")
    assert known_identity("def") == (True, None)
    assert doi_for_dockey("abc") == "10.1000/x"
    reg = json.loads((isolated / "dockeys.json").read_text())
    assert set(reg["abc"]) == {"doi", "checked"}  # identifiers only


def test_identities_expire_with_the_cache_period(isolated: Path) -> None:
    old = "2026-01-01T00:00:00+00:00"
    isolated.mkdir(parents=True, exist_ok=True)
    (isolated / "dockeys.json").write_text(
        json.dumps({"k1": {"doi": "10.1000/x", "checked": old}})
    )
    assert known_identity("k1") == (False, None)  # older than INTELLICAT_CACHE_DAYS


def test_unverified_entries_from_earlier_versions_are_ignored(isolated: Path) -> None:
    (isolated).mkdir(parents=True, exist_ok=True)
    (isolated / "dockeys.json").write_text(
        json.dumps(
            {"k1": "10.5555/a", "k2": {"doi": "10.5555/b", "notes_retrieved": None}}
        )
    )
    assert known_identity("k1") == (False, None)
    assert known_identity("k2") == (False, None)


@pytest.mark.asyncio
async def test_review_relay_is_a_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTELLICAT_REVIEW_RELAY", "0.5")
    d = await build_dossier(FakeScoreClient(field_records()), ROOT)
    deep = next(w for w in d.discredited if w.doi == DEEP)
    assert deep.paths == pytest.approx(1.5)
    monkeypatch.setenv("INTELLICAT_REVIEW_RELAY", "2")
    with pytest.raises(ValueError, match="between 0 and 1"):
        await build_dossier(FakeScoreClient(field_records()), ROOT)


@pytest.mark.asyncio
async def test_a_partial_reference_list_serves_the_process_and_is_redone_by_the_next(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAlex gave the list, then rate-limited resolving it: no rebuild loop, retried later."""
    fake = serve(field_records())
    lists = {"n": 0}

    async def refs(doi: str) -> list[str]:
        lists["n"] += 1
        return []  # what came back before the rate limit

    monkeypatch.setattr(openalex, "reference_dois", refs)
    monkeypatch.setattr(openalex, "complete", lambda _doi: False)
    first = await get_dossier(ROOT, all_references=True)
    assert first.references_from == "intellicat+openalex"
    assert not first.references_complete
    n = len(fake.requests)
    assert await get_dossier(ROOT, all_references=True) is first  # no walk per call
    assert len(fake.requests) == n
    dossier_module.clear_memory_cache()  # the next process
    monkeypatch.setattr(openalex, "complete", lambda _doi: True)  # OpenAlex works again
    again = await get_dossier(ROOT, all_references=True)
    assert again.references_complete
    assert lists["n"] == 2


@pytest.mark.asyncio
async def test_a_paper_openalex_does_not_know_is_complete_on_disk(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = serve(field_records())

    async def refs(doi: str) -> None:
        return None

    monkeypatch.setattr(openalex, "reference_dois", refs)
    monkeypatch.setattr(
        openalex, "complete", lambda _doi: True
    )  # it said "no such work"
    await get_dossier(ROOT, all_references=True)
    dossier_module.clear_memory_cache()
    n = len(fake.requests)
    d = await get_dossier(ROOT, all_references=True)
    assert d.references_from == "intellicat"
    assert len(fake.requests) == n  # served from disk


@pytest.mark.asyncio
async def test_no_caching_reads_live_and_keeps_nothing(
    serve, isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INTELLICAT_CACHE_DAYS", "0")
    fake = serve(field_records())
    first = await get_dossier(ROOT)
    n = len(fake.requests)
    assert await get_dossier(ROOT) is first  # read once for the answer being made
    assert len(fake.requests) == n
    dossier_module.forget_answer()  # the answer is made
    await get_dossier(ROOT)
    assert len(fake.requests) == 2 * n  # the next answer reads live again
    assert not list(isolated.glob("*.json"))  # not even the data version
    remember_identity("abc", ROOT)
    assert known_identity("abc") == (True, ROOT)  # the same paper at answer time
    assert not (isolated / "dockeys.json").exists()


@pytest.mark.asyncio
async def test_no_record_is_asked_again_after_the_retry_period(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = serve([])
    assert not (await get_dossier(ROOT)).found
    await get_dossier(ROOT)
    assert len(fake.requests) == 1  # "no record" stands
    remember_identity("abc", None)
    assert known_identity("abc") == (True, None)
    monkeypatch.setenv("INTELLICAT_NO_RECORD_RETRY_HOURS", "0")
    await get_dossier(ROOT)
    assert len(fake.requests) == 2
    assert known_identity("abc") == (False, None)
    remember_identity("def", "10.1000/x")
    assert known_identity("def") == (True, "10.1000/x")  # a DOI is not affected


@pytest.mark.parametrize(
    ("ev", "reason"),
    [
        (record("x", cci=0, nri=1.0), "direct"),
        (record("x", cci=50, nri=1.0), "strand"),
        (record("x", cci=50, nri=1.0, findings=[finding()]), None),  # its own finding
        (record("x", cci=100), None),
        (record("x", cci=40, nri=0.2, topi=0.3), None),  # its own text screen
        (record("x", retracted=True, nri=1.0), None),
    ],
)
def test_flagged_for_what_it_cites_alone(ev: dict, reason: str | None) -> None:
    assert severity.citing_of(ev) == reason


@pytest.mark.asyncio
async def test_uncached_records_last_no_longer_than_an_answer(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer that never completes never calls forget_answer: the record still expires."""
    monkeypatch.setenv("INTELLICAT_CACHE_DAYS", "0")
    fake = serve(field_records())
    first = await get_dossier(ROOT)
    n = len(fake.requests)
    dossier_module._live[ROOT] = first.model_copy(
        update={"retrieved": "2026-01-01T00:00:00+00:00"}
    )
    await get_dossier(ROOT)
    assert len(fake.requests) == 2 * n  # read live again


def test_uncached_no_record_stands_for_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without caching, "no record" is not asked again on every evidence pass of an answer."""
    monkeypatch.setenv("INTELLICAT_CACHE_DAYS", "0")
    remember_identity("abc", None)
    assert known_identity("abc") == (True, None)
    dossier_module.forget_answer()
    assert known_identity("abc") == (False, None)  # the next answer asks again
