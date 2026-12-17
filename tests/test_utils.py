import pytest

from paperqa.utils import citation_to_docname, parse_enrichment_irrelevance

pytestmark = pytest.mark.offline


def test_citation_to_docname_acronym_title() -> None:
    citation = "CD47/SIRP\u03b1 axis: bridging innate and adaptive immunity, 2022"
    assert citation_to_docname(citation) == "CD472022"


def test_citation_to_docname_non_text_fallback_is_deterministic() -> None:
    # Contrived edge-case input chosen to guarantee the final fallback branch:
    # - no TitleCase token (e.g., "Smith")
    # - no acronym token (e.g., "CD47")
    # This models malformed/placeholder citation text from extraction failures.
    citation = "___, n.d."
    first = citation_to_docname(citation)
    second = citation_to_docname(citation)

    assert first == second, (
        "Expected deterministic fallback: identical malformed input should yield the "
        "same docname each call (regression guard against random/UUID-based suffixes)."
    )
    assert first.startswith("Doc"), (
        "Expected malformed citations to use the explicit final fallback format "
        "'Doc<hash8>' (for example, Docc7acc74a)."
    )


@pytest.mark.parametrize(
    ("enrichment", "expected_irrelevant", "expected_text"),
    [
        ("RELEVANT: A bar chart.", False, "A bar chart."),
        ("IRRELEVANT: A journal logo.", True, "A journal logo."),
        ("**RELEVANT:** A bar chart.", False, "A bar chart."),
        ("*IRRELEVANT:* A journal logo.", True, "A journal logo."),
        ("**IRRELEVANT**: A journal logo.", True, "A journal logo."),
        ("**RELEVANT**: A bar chart.", False, "A bar chart."),
        ("Irrelevant: A journal logo.", True, "A journal logo."),
        ("relevant: A bar chart.", False, "A bar chart."),
        ("\n IRRELEVANT: A journal logo.", True, "A journal logo."),
        ("  **IRRELEVANT:** A journal logo.", True, "A journal logo."),
        ("IRRELEVANT : A journal logo.", True, "A journal logo."),
        # No label: conservatively assume relevant and keep the text
        ("A bar chart.", False, "A bar chart."),
        (
            "Relevantly, this chart shows growth.",
            False,
            "Relevantly, this chart shows growth.",
        ),
    ],
)
def test_parse_enrichment_irrelevance(
    enrichment: str, expected_irrelevant: bool, expected_text: str
) -> None:
    assert parse_enrichment_irrelevance(enrichment) == (
        expected_irrelevant,
        expected_text,
    )
