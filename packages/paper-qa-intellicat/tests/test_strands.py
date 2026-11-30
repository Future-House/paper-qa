# pylint: disable=redefined-outer-name  # pytest fixtures; sibling test modules
import pytest

from paperqa_intellicat.strands import (
    GROUPINGS,
    Grouping,
    LineageGrouping,
    ModularityGrouping,
    StrandEvidence,
    check_partition,
    default_grouping,
    resolve_grouping,
)

pytestmark = pytest.mark.offline


def evidence(
    works: str, links: list[str], uptake: dict[str, str] | None = None
) -> StrandEvidence:
    """Compact notation: works "abcd", links ["ab", "bc"], uptake {"a": "pq"}."""
    return StrandEvidence(
        works=tuple(works),
        links=frozenset(tuple(sorted(pair)) for pair in links),
        uptake={w: frozenset((uptake or {}).get(w, "")) for w in works},
    )


def test_lineage_groups_connected_works() -> None:
    ev = evidence("abcde", ["ab", "bc", "dz"])  # "z" is not a candidate: ignored
    assert check_partition(ev, LineageGrouping()(ev)) == [["a", "b", "c"], ["d"], ["e"]]


def test_lineage_is_deterministic_under_reordering() -> None:
    one = evidence("abcd", ["cd", "ab"])
    two = evidence("dcba", ["ab", "cd"])
    assert check_partition(one, LineageGrouping()(one)) == check_partition(
        two, LineageGrouping()(two)
    )


def test_overlap_is_jaccard_of_uptake() -> None:
    ev = evidence("ab", [], {"a": "pqr", "b": "qrs"})
    assert ev.overlap("a", "b") == pytest.approx(2 / 4)
    assert ev.overlap("a", "unknown") == 0.0


def test_modularity_splits_weakly_joined_groups() -> None:
    pytest.importorskip("networkx")
    ev = evidence(
        "abcdef",
        ["ab", "bc", "ac", "de", "ef", "df", "cd"],  # two triangles, one bridge
    )
    strands = check_partition(ev, ModularityGrouping()(ev))
    assert strands == [["a", "b", "c"], ["d", "e", "f"]]


def test_modularity_uses_shared_uptake() -> None:
    pytest.importorskip("networkx")
    ev = evidence("abcd", [], {"a": "pq", "b": "pq", "c": "xy", "d": "xy"})
    assert check_partition(ev, ModularityGrouping()(ev)) == [["a", "b"], ["c", "d"]]


@pytest.mark.parametrize(
    "bad",
    [
        [["a", "b"]],  # misses c
        [["a", "b"], ["b", "c"]],  # b twice
        [["a", "b", "c", "x"]],  # x is not a candidate
    ],
)
def test_check_partition_rejects_non_partitions(bad: list[list[str]]) -> None:
    with pytest.raises(ValueError, match="exactly once"):
        check_partition(evidence("abc", []), bad)


def test_check_partition_drops_empty_strands_and_sorts() -> None:
    assert check_partition(evidence("abc", []), [[], ["c"], ["b", "a"]]) == [
        ["a", "b"],
        ["c"],
    ]


def test_resolve_grouping() -> None:
    assert isinstance(resolve_grouping(None), LineageGrouping)
    assert isinstance(resolve_grouping("modularity"), ModularityGrouping)
    custom = LineageGrouping()
    assert resolve_grouping(custom) is custom
    with pytest.raises(ValueError, match="Unknown grouping"):
        resolve_grouping("nope")
    with pytest.raises(TypeError):
        resolve_grouping(object())  # type: ignore[arg-type]


def test_default_grouping_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTELLICAT_GROUPING", "modularity")
    assert isinstance(default_grouping(), ModularityGrouping)


def test_a_custom_grouping_satisfies_the_protocol() -> None:
    class Singletons:
        name = "singletons"

        def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
            return [[w] for w in evidence.works]

    assert isinstance(Singletons(), Grouping)
    assert set(GROUPINGS) == {"lineage", "modularity"}
