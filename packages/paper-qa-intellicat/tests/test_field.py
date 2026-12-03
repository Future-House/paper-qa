# pylint: disable=redefined-outer-name  # pytest fixtures; sibling test modules
import pytest

from paperqa_intellicat.dossier import Dossier, Work
from paperqa_intellicat.field import (
    FLAGGED_ONLY,
    FULL_REFERENCES,
    MIN_STRAND_CONCERN,
    band_of,
    build_field,
    profile_of,
    thresholds_for,
)
from paperqa_intellicat.strands import StrandEvidence

pytestmark = pytest.mark.offline

PUBLIC = ["retraction 2020 for misconduct with data or images, per the public notice"]
ASSESSED = [
    "potential image manipulation: possible falsification (Intellicat assessment)"
]


def work(doi: str, inherited: float, depth: int = 1, public: bool = True) -> Work:
    return Work(
        doi=doi,
        status="retracted" if public else "flagged",
        basis=PUBLIC if public else ASSESSED,
        inherited=inherited,
        depths=[depth],
        via=[doi] if depth == 1 else ["10.9/review"],
        first_author=f"Author {doi[-2:]}",
        title=f"A study of {doi}",
        year=2001,
    )


def paper(doi: str, *works: Work, status: str = "least_concern", **kw) -> Dossier:
    return Dossier(
        doi=doi,
        found=True,
        paper=Work(doi=doi, status=status, **kw),
        discredited=list(works),
        inherited_concern=1 - _keep(works),
    )


def _keep(works) -> float:
    k = 1.0
    for w in works:
        k *= 1 - w.inherited
    return k


A1, A2, B1 = "10.9/a1", "10.9/a2", "10.9/b1"


def the_field() -> tuple[list[Dossier], dict[str, Dossier]]:
    """A ten-paper field with two strands.

    Six papers build on A1, four of them also on A2 (which cites A1); two on B1 (assessment
    only); one reaches A1 only thinly, two steps away; one is clean.
    """
    papers = [
        *(paper(f"10.8/p{i}", work(A1, 0.1), work(A2, 0.1)) for i in range(4)),
        *(paper(f"10.8/p{i}", work(A1, 0.1)) for i in (4, 5)),
        *(paper(f"10.8/p{i}", work(B1, 0.1, public=False)) for i in (6, 7)),
        paper("10.8/p8", work(A1, 0.01, depth=2)),
        paper("10.8/p9"),
    ]
    lineage = {
        A1: Dossier(doi=A1, found=True),
        A2: Dossier(doi=A2, found=True, direct=[work(A1, 0.0)]),
        B1: Dossier(doi=B1, found=True),
    }
    return papers, lineage


def test_strands_contamination_and_profile() -> None:
    papers, lineage = the_field()
    rep = build_field(papers, lineage)
    assert rep.covered == 10
    assert [sorted(w.doi for w in s.works) for s in rep.strands] == [[A1, A2], [B1]]
    a = rep.strands[0]
    assert a.retracted == 2
    assert a.public == 2
    # A: four papers at 1-(0.9*0.9), two at 0.1, one at 0.01; B: assessments, discounted.
    mass_a = 4 * 0.19 + 2 * 0.1 + 0.01
    mass_b = 2 * 0.25 * 0.1
    assert rep.contamination == pytest.approx((mass_a + mass_b) / 10)
    assert rep.band == "heavily contaminated"
    assert rep.profile == "focal"
    assert a.share == pytest.approx(mass_a / (8 * 0.1 + 4 * 0.1 + 0.01))


def test_membership_needs_a_direct_citation_or_enough_concern() -> None:
    papers, lineage = the_field()
    rep = build_field(papers, lineage)
    by_doi = {m.doi: m for m in rep.members}
    assert by_doi["10.8/p0"].strands == [0]
    assert by_doi["10.8/p6"].strands == [1]
    assert by_doi["10.8/p8"].strands == []  # 0.01, two steps away: not dependent
    assert by_doi["10.8/p9"].strands == []
    assert rep.strands[0].papers_building == 6
    # Enough concern makes a member even without a direct citation.
    papers[8] = paper("10.8/p8", work(A1, MIN_STRAND_CONCERN, depth=2))
    assert {m.doi: m for m in build_field(papers, lineage).members}[
        "10.8/p8"
    ].strands == [0]


def test_grouping_is_pluggable() -> None:
    class Singletons:
        name = "singletons"

        def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
            return [[w] for w in evidence.works]

    papers, lineage = the_field()
    rep = build_field(papers, lineage, grouping=Singletons())
    assert sorted(len(s.works) for s in rep.strands) == [1, 1, 1]


def test_a_broken_grouping_is_refused() -> None:
    class Forgetful:
        name = "forgetful"

        def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
            return [list(evidence.works)[1:]]

    papers, lineage = the_field()
    with pytest.raises(ValueError, match="exactly once"):
        build_field(papers, lineage, grouping=Forgetful())


def test_without_lineage_each_work_stands_alone() -> None:
    papers, _ = the_field()
    assert len(build_field(papers).strands) == 3


def test_works_few_papers_build_on_are_not_grouped() -> None:
    rep = build_field([paper("10.8/p0", work(A1, 0.2)), paper("10.8/p1")])
    assert not rep.strands
    assert rep.contamination == 0.0
    assert rep.band == "background"


def test_systemic_profile_from_the_field_own_papers() -> None:
    own = {"modes": ["caveat:Falsification"]}
    papers = [paper(f"10.8/q{i}", status="flagged", **own) for i in range(3)]
    papers += [paper(f"10.8/r{i}") for i in range(7)]
    rep = build_field(papers)
    assert rep.own_share == pytest.approx(0.3)
    assert rep.profile == "systemic"


@pytest.mark.parametrize(
    ("c", "band"),
    [
        (0.0, "background"),
        (FLAGGED_ONLY.contaminated, "contaminated"),
        (FLAGGED_ONLY.heavily_contaminated, "heavily contaminated"),
    ],
)
def test_band_edges(c: float, band: str) -> None:
    assert band_of(c) == band


def test_profiles() -> None:
    assert profile_of(0.05, 0.5, 0, 20) == "focal"
    assert profile_of(0.05, 0.05, 0, 20) == "diffuse"
    assert profile_of(0.001, 0.5, 0, 20) == "none"
    assert profile_of(0.001, 0.05, 10, 20) == "systemic"


def test_one_paper_is_not_a_systemic_field() -> None:
    """A share alone is not a pattern: one paper in six must not make the field systemic."""
    assert profile_of(0.001, 0.05, 1, 6) == "none"
    assert profile_of(0.001, 0.05, 2, 6) == "none"
    assert profile_of(0.001, 0.05, 3, 6) == "systemic"
    assert profile_of(0.001, 0.05, 3, 40) == "none"  # 3 of 40 is under the share


def test_readme_custom_grouping_example() -> None:
    """The custom grouping shown in README.md works as written."""

    class ByOverlap:
        name = "by-overlap"

        def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
            strands: list[list[str]] = []
            for work in evidence.works:  # most built-on first
                home = next(
                    (s for s in strands if evidence.overlap(s[0], work) >= 0.5), None
                )
                if home is None:
                    strands.append([work])
                else:
                    home.append(work)
            return strands

    papers, lineage = the_field()
    rep = build_field(papers, lineage, grouping=ByOverlap())
    # A1 and A2 share four of A1's seven papers (4/7 >= 0.5); B1 shares none.
    assert [sorted(w.doi for w in s.works) for s in rep.strands] == [[A1, A2], [B1]]


def test_full_reference_walks_use_their_own_thresholds() -> None:
    papers, _ = the_field()
    assert thresholds_for(papers) is FLAGGED_ONLY
    full = [
        p.model_copy(update={"references_from": "intellicat+openalex"}) for p in papers
    ]
    assert thresholds_for(full) is FULL_REFERENCES
    assert (
        thresholds_for(full[:4] + papers[4:]) is FLAGGED_ONLY
    )  # a minority does not switch
    between = (FLAGGED_ONLY.contaminated + FULL_REFERENCES.contaminated) / 2
    assert band_of(between, FLAGGED_ONLY) == "contaminated"
    assert band_of(between, FULL_REFERENCES) == "background"


def test_strand_labels_name_retracted_works_first() -> None:
    from paperqa_intellicat.field import Strand

    assessed = work("10.9/x1", 0.1, public=False).model_copy(
        update={"first_author": "Ann Oddly"}
    )
    retracted = work("10.9/x2", 0.1).model_copy(update={"first_author": "Bo Rex"})
    strand = Strand(
        works=[assessed, retracted], papers_building=2, breadth=0.2, share=0.5
    )
    assert strand.label() == "Rex et al. 2001 (retracted), Oddly et al. 2001"
