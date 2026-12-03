"""Grouping a field's discredited works into strands.

A *grouping* is any callable that takes the evidence about a field's candidate works and returns
a partition of them. Field scoring (field.py) depends only on this contract, so a grouping can
be replaced without touching anything else:

    from paperqa_intellicat.strands import Grouping, StrandEvidence

    class MyGrouping:
        name = "mine"

        def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
            ...

    report = await field_of(dois, grouping=MyGrouping())

Two groupings ship:

- `LineageGrouping` (the default): works linked by flagged citations between them, directly or
  through other candidate works, form one strand. Simple, deterministic, and explainable in one
  sentence.
- `ModularityGrouping`: Louvain communities over those links plus shared uptake (works that
  largely the same papers of the field build on). Tighter strands in large fields. Needs
  networkx (`pip install paper-qa-intellicat[modularity]`).

Groupings are also registered by name (`GROUPINGS`), and `INTELLICAT_GROUPING` selects the
default one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

__all__ = [
    "GROUPINGS",
    "Grouping",
    "LineageGrouping",
    "ModularityGrouping",
    "StrandEvidence",
    "check_partition",
    "default_grouping",
    "resolve_grouping",
]


@dataclass(frozen=True)
class StrandEvidence:
    """What a grouping may use. All works are identified by lowercase DOI.

    Attributes:
        works: The candidate works to group, most built-on first.
        links: Unordered pairs of candidate works where one lists the other among its flagged
            references. Each pair is stored sorted, so (a, b) with a < b.
        uptake: For each candidate work, the field's papers that build on it.
    """

    works: Sequence[str]
    links: frozenset[tuple[str, str]] = frozenset()
    uptake: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def overlap(self, a: str, b: str) -> float:
        """Shared uptake of two works: Jaccard overlap of the papers building on each."""
        pa, pb = self.uptake.get(a, frozenset()), self.uptake.get(b, frozenset())
        union = len(pa | pb)
        return len(pa & pb) / union if union else 0.0


@runtime_checkable
class Grouping(Protocol):
    """Partitions candidate works into strands.

    Must return every work of `evidence.works` exactly once, and nothing else; the order of
    strands and of works within them does not matter. Must be deterministic.
    """

    name: str

    def __call__(self, evidence: StrandEvidence) -> list[list[str]]: ...


def check_partition(
    evidence: StrandEvidence, strands: list[list[str]]
) -> list[list[str]]:
    """Return `strands` sorted canonically, or raise if they are not a partition of the works."""
    seen: list[str] = [w for s in strands for w in s]
    if len(seen) != len(set(seen)) or set(seen) != set(evidence.works):
        raise ValueError(
            "A grouping must return every candidate work exactly once"
            f" ({len(set(evidence.works))} works, got {len(seen)} entries,"
            f" {len(set(seen))} distinct)."
        )
    return sorted((sorted(s) for s in strands if s), key=lambda s: (-len(s), s[0]))


class LineageGrouping:
    """Works connected by flagged citations between them form one strand."""

    name = "lineage"

    def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
        parent = {w: w for w in evidence.works}

        def root(w: str) -> str:
            while parent[w] != w:
                parent[w] = parent[parent[w]]
                w = parent[w]
            return w

        for a, b in evidence.links:
            if a in parent and b in parent:
                ra, rb = root(a), root(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        groups: dict[str, list[str]] = {}
        for w in evidence.works:
            groups.setdefault(root(w), []).append(w)
        return list(groups.values())


class ModularityGrouping:
    """Louvain communities over flagged-citation links and shared uptake."""

    name = "modularity"

    def __init__(
        self, min_overlap: float = 0.2, link_weight: float = 1.0, seed: int = 7
    ):
        self.min_overlap = min_overlap
        self.link_weight = link_weight
        self.seed = seed

    def __call__(self, evidence: StrandEvidence) -> list[list[str]]:
        try:
            import networkx as nx
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "ModularityGrouping needs networkx: pip install paper-qa-intellicat[modularity]"
            ) from e
        g = nx.Graph()
        g.add_nodes_from(evidence.works)

        def add(a: str, b: str, w: float) -> None:
            g.add_edge(
                a, b, weight=g.get_edge_data(a, b, {"weight": 0.0})["weight"] + w
            )

        for a, b in evidence.links:
            if g.has_node(a) and g.has_node(b):
                add(a, b, self.link_weight)
        works = list(evidence.works)
        for i, a in enumerate(works):
            for b in works[i + 1 :]:
                if (j := evidence.overlap(a, b)) >= self.min_overlap:
                    add(a, b, j)
        return [
            list(c)
            for c in nx.community.louvain_communities(
                g, weight="weight", seed=self.seed
            )
        ]


GROUPINGS: dict[str, Callable[[], Grouping]] = {
    LineageGrouping.name: LineageGrouping,
    ModularityGrouping.name: ModularityGrouping,
}


def resolve_grouping(grouping: Grouping | str | None) -> Grouping:
    """A grouping given as an instance, a registered name, or None (the default)."""
    if grouping is None:
        return default_grouping()
    if isinstance(grouping, str):
        try:
            return GROUPINGS[grouping]()
        except KeyError:
            raise ValueError(
                f"Unknown grouping {grouping!r}; known: {', '.join(sorted(GROUPINGS))}."
            ) from None
    if not isinstance(grouping, Grouping):
        raise TypeError(f"{grouping!r} does not implement the Grouping protocol.")
    return grouping


def default_grouping() -> Grouping:
    """The grouping named by INTELLICAT_GROUPING, else lineage."""
    from .config import get_config

    return resolve_grouping(get_config().grouping)
