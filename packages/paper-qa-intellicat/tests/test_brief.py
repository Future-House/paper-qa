# pylint: disable=import-error,redefined-outer-name  # pytest fixtures; sibling test modules
import pytest
from paperqa import Settings
from paperqa.types import Context, Doc, Text
from test_field import the_field

from paperqa_intellicat import brief as brief_module
from paperqa_intellicat.brief import BRIEF_OPEN, make_context_serializer, render_brief
from paperqa_intellicat.dossier import remember_identity
from paperqa_intellicat.field import build_field
from paperqa_intellicat.notes import CLOSE

pytestmark = pytest.mark.offline


@pytest.fixture
def report():
    papers, lineage = the_field()
    return build_field(papers, lineage)


def test_brief_lists_strands_members_and_outsiders(report) -> None:
    text = render_brief(
        report,
        {"10.8/p0": ["Smith2010"], "10.8/p6": ["Jones2012"], "10.8/p9": ["Clean2015"]},
    )
    assert text.startswith(
        f"{BRIEF_OPEN}these sources belong to a literature that is heavily"
    )
    assert text.endswith(CLOSE)
    lines = text.splitlines()
    a = lines.index(next(line for line in lines if line.startswith("Strand A:")))
    assert "(retracted)" in lines[a]
    assert "2 linked works, 2 with public notices (2 retracted)" in lines[a]
    assert lines[a + 1].startswith("  What its leading works are about: “A study")
    assert lines[a + 2] == "  Sources building on it: Smith2010 (directly)."
    assert lines[a + 3] == (
        "  Most of what Smith2010 inherits from discredited work comes from this strand."
    )
    assert "  Sources building on it: Jones2012 (directly)." in lines
    assert "Sources outside every strand: Clean2015." in lines
    assert "only as sound as the strand's works" in text
    assert "with less confidence" in text


def test_brief_names_the_reviews_a_source_reaches_a_strand_through() -> None:
    from test_field import A1, paper, work

    from paperqa_intellicat.dossier import Reference

    papers, lineage = the_field()
    via_review = paper("10.8/p8", work(A1, 0.2, depth=2))
    via_review.references = {
        "10.9/review": Reference(
            doi="10.9/review",
            short="Hoe et al. 2021",
            status="flagged",
            is_review=True,
        )
    }
    papers[8] = via_review
    text = render_brief(build_field(papers, lineage), {"10.8/p8": ["Trial2023"]})
    assert "Trial2023 (through reviews Hoe et al. 2021)" in text


def test_brief_says_when_nothing_is_independent(report) -> None:
    text = render_brief(report, {"10.8/p0": ["Smith2010"]})
    assert "none — all the cited evidence builds on the strands" in text


def test_no_brief_for_a_background_field() -> None:
    papers, lineage = the_field()
    rep = build_field(papers[-2:], lineage)  # the thin and the clean paper only
    assert render_brief(rep, {"10.8/p9": ["Clean2015"]}) == ""


def context(name: str, dockey: str, score: int = 8) -> Context:
    doc = Doc(docname=name, citation=f"{name}, Journal of Tests", dockey=dockey)
    return Context(
        context=f"Summary of {name}.",
        question="q",
        text=Text(text="chunk", name=f"{name} chunk 1", doc=doc),
        score=score,
    )


@pytest.mark.asyncio
async def test_serializer_prepends_the_brief(
    report, monkeypatch: pytest.MonkeyPatch
) -> None:
    remember_identity("k0", "10.8/p0")
    remember_identity("k9", "10.8/p9")
    seen = {}

    async def field_of(dois, grouping=None):
        seen["dois"], seen["grouping"] = list(dois), grouping
        return report

    monkeypatch.setattr(brief_module, "field_of", field_of)
    serialize = make_context_serializer("lineage")
    out = await serialize(
        Settings(), [context("Smith2010", "k0"), context("Clean2015", "k9")], "q", None
    )
    assert out.startswith(BRIEF_OPEN)
    assert "Summary of Smith2010." in out
    assert "Sources outside every strand: Clean2015." in out
    assert set(seen["dois"]) == {"10.8/p0", "10.8/p9"}
    assert seen["grouping"].name == "lineage"


@pytest.mark.asyncio
async def test_serializer_survives_intellicat_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remember_identity("k0", "10.8/p0")

    async def field_of(dois, grouping=None):
        raise RuntimeError("Intellicat is down")

    monkeypatch.setattr(brief_module, "field_of", field_of)
    contexts = [context("Smith2010", "k0")]
    out = await make_context_serializer()(Settings(), contexts, "q", None)
    assert out == await Settings().context_serializer(contexts, "q", None)


def test_sources_without_a_record_are_not_called_independent(report) -> None:
    text = render_brief(
        report, {"10.8/p0": ["Smith2010"], "10.8/unknown": ["Mystery2019"]}
    )
    assert "could not check: Mystery2019" in text
    assert (
        "Sources outside every strand: none." in text
    )  # not "all builds on the strands"


def test_systemic_brief_states_counts_and_no_groups() -> None:
    from paperqa_intellicat.field import FieldReport

    rep = FieldReport(
        papers=10, covered=10, contamination=0.0, band="background", profile="systemic",
        own_papers=4, own_share=0.4,
    )  # fmt: skip
    text = render_brief(rep, {})
    assert "4 of its 10 papers here carry integrity findings" in text
    assert "groups" not in text
    assert "is background" not in text  # no contradiction with the profile


@pytest.mark.asyncio
async def test_brief_gives_up_on_a_slow_api(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    import asyncio
    import logging

    remember_identity("k0", "10.8/p0")
    monkeypatch.setenv("INTELLICAT_BRIEF_TIMEOUT", "0.05")

    async def field_of(dois, grouping=None):
        await asyncio.sleep(5)

    monkeypatch.setattr(brief_module, "field_of", field_of)
    with caplog.at_level(logging.WARNING):
        out = await brief_module.field_brief([], [context("Smith2010", "k0")])
    assert out == ""
    assert "timed out" in caplog.text


def test_no_brief_when_the_field_is_at_background_level(report) -> None:
    rep = report.model_copy(update={"band": "background", "profile": "focal"})
    assert render_brief(rep, {"10.8/p0": ["Smith2010"]}) == ""
