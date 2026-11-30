# pylint: disable=import-error  # sibling test modules
import pytest
from conftest import finding, notice, record

from paperqa_intellicat.severity import (
    basis_of,
    concern_of,
    finding_kind,
    is_review,
    modes_of,
    notice_class,
    premise_of,
    reason_class,
    severity_of,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("Falsification/Fabrication of Data", "misconduct_data"),
        ("Manipulation of Images", "misconduct_data"),
        ("Paper Mill", "misconduct_data"),
        ("Concerns/Issues About Image", "data_concern"),
        ("Results Not Reproducible", "data_concern"),
        ("Error in Analyses", "honest_error"),
        ("Duplication of Article", "misconduct_other"),
        ("Plagiarism of Text", "misconduct_other"),
        ("Copyright Claims", "none"),
    ],
)
def test_reason_class(reason: str, expected: str) -> None:
    assert reason_class(reason) == expected


def test_notice_class_takes_the_gravest_reason_and_ignores_noise() -> None:
    assert (
        notice_class(["Error in Data", "Manipulation of Images"]) == "misconduct_data"
    )
    assert (
        notice_class(["Upgrade/Update of Prior Notice", "Date of Article Unknown"])
        is None
    )
    assert notice_class([]) is None


@pytest.mark.parametrize(
    ("f", "kind"),
    [
        (notice("retraction", ["Manipulation of Images"]), 1.0),
        (notice("expression_of_concern", ["Concerns/Issues About Data"]), 0.8 * 0.7),
        (notice("correction", ["Error in Figure"]), 0.4 * 0.5),
        (notice("retraction", []), 0.8),  # no stated reason
        (finding(mode="caveat:Falsification"), 1.0),
        (finding(mode="caveat:Falsification", grade="detected"), 0.6),
        (finding(mode="caveat:ExecutionLevelFailure"), 0.5),
        (finding(mode="caveat:TextPlagiarism"), 0.2),
        (
            finding(mode="caveat:HomeopathicPharmacology"),
            0.0,
        ),  # premise: not propagated
        (finding(code="data_concern"), 0.8),  # no mode: by code
        (finding(code="something_new"), 0.5),  # unknown code
    ],
)
def test_finding_kind(f: dict, kind: float) -> None:
    assert finding_kind(f) == pytest.approx(kind)


def test_concern_of() -> None:
    assert concern_of(record("10.1/a", retracted=True, cci=90)) == 1.0
    assert concern_of(record("10.1/a", cci=40)) == pytest.approx(0.3)
    assert concern_of(record("10.1/a", cci=120)) == 0.0
    assert concern_of(record("10.1/a")) == 0.25  # flagged, but unscored


def test_severity_is_concern_times_the_gravest_kind() -> None:
    ev = record(
        "10.1/a",
        cci=20,
        findings=[
            finding(mode="caveat:TextPlagiarism"),
            finding(mode="caveat:Falsification"),
        ],
    )
    assert severity_of(ev) == pytest.approx(0.4 * 1.0)


def test_retraction_without_a_notice_record_still_counts() -> None:
    assert severity_of(record("10.1/a", retracted=True)) == pytest.approx(0.8)


def test_a_review_is_not_discredited_by_assessments() -> None:
    """A review relays what it cites: assessments of it are not counted."""
    ev = record(
        "10.1/a",
        cci=10,
        review_similarity=0.99,
        findings=[finding(mode="caveat:Falsification")],
    )
    assert is_review(ev)
    assert severity_of(ev) == 0.0
    assert not is_review(record("10.1/b", review_similarity=0.98))
    assert not is_review(record("10.1/c", review_similarity=0.95))


def test_a_retracted_review_is_discredited_by_its_own_record() -> None:
    retracted = record(
        "10.1/r",
        retracted=True,
        review_similarity=0.99,
        findings=[notice(reasons=["Falsification/Fabrication of Data"])],
    )
    assert severity_of(retracted) == pytest.approx(1.0)
    no_record = record("10.1/s", retracted=True, review_similarity=0.99)
    assert severity_of(no_record) == pytest.approx(0.8)  # retracted, reasons unstated


def test_premise_and_modes() -> None:
    ev = record(
        "10.1/a",
        cci=30,
        findings=[
            finding(mode="caveat:AntiEvidenceMedicine"),
            finding(mode="caveat:StatisticalMalpractice"),
        ],
    )
    assert premise_of(ev) == ["practice contrary to the evidence"]
    assert modes_of(ev) == [
        "caveat:AntiEvidenceMedicine",
        "caveat:StatisticalMalpractice",
    ]


def test_basis_of_a_retraction_names_class_reasons_and_source() -> None:
    ev = record(
        "10.1/a",
        retracted=True,
        findings=[
            notice(
                "retraction",
                [
                    "Upgrade/Update of Prior Notice",
                    "Investigation by Journal",
                    "Manipulation of Images",
                ],
            )
        ],
    )
    basis = basis_of(ev)[0]
    assert basis.startswith(
        "retraction 2024 for misconduct with data or images (manipulation"
    )
    assert "upgrade" not in basis
    assert "investigation by journal" in basis
    assert basis.endswith("per the public notice")


def test_basis_of_an_assessment_adds_the_mode_once() -> None:
    ev = record(
        "10.1/a",
        cci=30,
        findings=[
            finding(mode="caveat:Falsification", label="Potential image manipulation"),
            finding(
                mode="caveat:Falsification", label="Possible falsification of data"
            ),
        ],
    )
    assert basis_of(ev) == [
        "potential image manipulation: possible falsification (Intellicat assessment)",
        "possible falsification of data (Intellicat assessment)",
    ]


def test_basis_of_retraction_flag_without_record() -> None:
    ev = record("10.1/a", retracted=True, retraction_date="2023-02-01")
    assert basis_of(ev) == ["retraction 2023, per the public notice"]
