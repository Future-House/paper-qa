import pytest

from paperqa_intellicat.dossier import Dossier, Reference, Work
from paperqa_intellicat.notes import CLOSE, OPEN, full_note

pytestmark = pytest.mark.offline

DOE = Work(
    doi="10.9/doe",
    status="retracted",
    first_author="Jane Doé",
    year=2006,
    venue="J. Example",
    basis=["retraction 2024 for misconduct with data or images, per the public notice"],
    paths=2,
    depths=[1],
    inherited=0.1,
    via=["10.9/doe"],
)
ROE = Work(
    doi="10.9/roe",
    status="flagged",
    first_author="John Roe",
    year=2008,
    basis=["ethical concern (Intellicat assessment)"],
    paths=2,
    depths=[2],
    inherited=0.01,
    via=["10.9/review"],
)


def dossier(status: str = "flagged", basis: list[str] | None = None, **kw) -> Dossier:
    paper = Work(doi="10.9/paper", status=status, basis=basis or [], **kw)
    return Dossier(
        doi="10.9/paper",
        found=True,
        data_version="test",
        paper=paper,
        flagged_references_total=1,
        direct=[DOE],
        discredited=[DOE, ROE],
        inherited_concern=0.11,
        references={
            "10.9/review": Reference(
                doi="10.9/review",
                short="Hoe et al. 2021",
                status="flagged",
                is_review=True,
            )
        },
    )


def test_full_note_for_a_paper_that_builds_on_a_retraction() -> None:
    note = full_note(dossier())
    assert note.startswith(f"{OPEN}credibility record for THIS paper (10.9/paper).")
    assert note.endswith(f"(Intellicat data test){CLOSE}")
    assert "no finding of its own" in note
    assert (
        "It cites 1 flagged work(s) itself, including: Doé et al. 2006, J. Example [RETRACTED"
        in note
    )
    assert (
        "Further back, through works it cites, its cited support leads to: Roe et al. 2008"
        " [flagged: ethical concern (Intellicat assessment)] (via reviews Hoe et al. 2021)."
        in note
    )
    assert "about what this paper takes from earlier work" in note


def test_full_note_for_a_retracted_paper_with_a_disputed_premise() -> None:
    note = full_note(
        dossier(
            status="retracted",
            basis=["retraction 2020, per the public notice"],
            premise=["homeopathic premise"],
        )
    )
    assert "This paper is RETRACTED: retraction 2020" in note
    assert "Its premise is also disputed: homeopathic premise." in note
    assert "takes from earlier work" not in note  # its own results are in question


def test_no_notes_for_a_clean_paper() -> None:
    clean = Dossier(
        doi="10.9/x", found=True, paper=Work(doi="10.9/x", status="no_flags")
    )
    assert full_note(clean) == ""
    assert full_note(Dossier(doi="10.9/y", found=False)) == ""


def test_unflagged_paper_with_discredited_ancestry_is_worded_consistently() -> None:
    note = full_note(dossier(status="no_flags"))
    assert (
        "Intellicat rates it 'no flags'. The concerns below are about work it builds on."
        in note
    )
    assert "because of the evidence it builds on" not in note
    flagged_ref = Work(
        doi="10.9/hoe", status="flagged", first_author="Max Hoe", year=2021
    )
    d = dossier()
    d.direct = [flagged_ref]
    assert "[flagged: because of the works it cites]" in full_note(d)


def test_each_work_gets_its_own_route() -> None:
    """A review leading to one work must not be credited with leading to another."""
    moe = Work(
        doi="10.9/moe",
        status="retracted",
        first_author="Ann Moe",
        year=2010,
        basis=["retraction 2024, per the public notice"],
        depths=[2],
        inherited=0.02,
        via=["10.9/poe"],
    )
    d = dossier()
    d.discredited = [DOE, moe, ROE]
    d.references["10.9/poe"] = Reference(
        doi="10.9/poe", short="Poe et al. 2015", status="flagged", is_review=False
    )
    full = full_note(d)
    assert (
        "Moe et al. 2010 [RETRACTED: retraction 2024, per the public notice] (via Poe et al. 2015)"
        in full
    )
    assert "(via reviews Hoe et al. 2021)" in full


def test_no_note_for_a_clean_paper_with_background_links() -> None:
    """A clean paper whose links to discredited work are the background of any literature."""
    faint = dossier(status="no_flags").model_copy(update={"inherited_concern": 0.02})
    assert full_note(faint) == ""
    marked = dossier(status="no_flags").model_copy(update={"inherited_concern": 0.18})
    assert full_note(marked).startswith(
        OPEN
    )  # e.g. a clean trial citing flagged reviews
