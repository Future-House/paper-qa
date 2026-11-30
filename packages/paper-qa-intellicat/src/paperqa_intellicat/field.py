"""Field contamination: how findings on a few works spread through a body of literature.

Each paper inherits concern from the discredited works its citations lead back to (see
dossier.py). Across a set of papers (a field), the works enough of the field builds on are
grouped into strands by paper structure alone. How they are grouped is pluggable (strands.py);
by default, works linked by flagged citations between them form one strand.

A field is contaminated when what it inherits concentrates on a few strands, rather than
spreading thinly over the background of flagged works every literature cites. Concern inherited
from works with a public notice (retraction, expression of concern) counts in full; concern from
works with only an assessment is discounted. The brief then tells the model that, in a
contaminated field, even claims from papers with no finding of their own deserve less trust: if
a field's results were robust, fabricated ones would not have been needed, or would not have
gone unnoticed.

Everything here is computed client-side from the public Runtime API's per-work records; no
author data is used.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, Field

from . import openalex
from .dossier import Dossier, Reference, Work, cached_dossier, get_dossier
from .strands import Grouping, StrandEvidence, check_partition, resolve_grouping

logger = logging.getLogger(__name__)

MIN_UPTAKE_SHARE = (
    0.015  # a work must be built on by this share of the field (and >= 2 papers)
)
ASSESSED_DISCOUNT = (
    0.25  # concern from works with only an assessment, vs a public notice
)
# A paper builds on a strand when it cites one of its works directly, or inherits at least this
# much concern from it; a trace through a review or two of the field does not make it dependent.
MIN_STRAND_CONCERN = 0.05
TOP_STRANDS = 3
# A field is "systemic" when at least this share of its own papers, and at least this many,
# carry fabrication-type findings of their own: one such paper is not a pattern.
SYSTEMIC_OWN_SHARE = 0.15
SYSTEMIC_MIN_PAPERS = 3


@dataclass(frozen=True)
class Thresholds:
    """Band edges and the focal profile's share, for one way of building dossiers.

    Walks that start from full reference lists reach more, so every field inherits more and the
    edges sit higher. How to set them to taste: docs/intellicat/weights.md.
    """

    heavily_contaminated: float
    contaminated: float
    focal_share: (
        float  # the top strands carry at least this share of all inherited concern
    )

    @property
    def bands(self) -> list[tuple[float, str]]:
        return [
            (self.heavily_contaminated, "heavily contaminated"),
            (self.contaminated, "contaminated"),
            (0.0, "background"),
        ]


# Walks over Intellicat's flagged references only.
FLAGGED_ONLY = Thresholds(
    heavily_contaminated=0.06, contaminated=0.010, focal_share=0.18
)
# Walks from full reference lists (OpenAlex), which reach more.
FULL_REFERENCES = Thresholds(
    heavily_contaminated=0.08, contaminated=0.015, focal_share=0.20
)


def is_public(w: Work) -> bool:
    return any(b.endswith("per the public notice") for b in w.basis)


class Strand(BaseModel):
    works: list[Work]  # most built-on first
    papers_building: int
    breadth: float  # share of the field's papers building on the strand
    share: (
        float  # share of the field's inherited concern it carries, documented-weighted
    )

    @property
    def retracted(self) -> int:
        return sum(w.status == "retracted" for w in self.works)

    @property
    def public(self) -> int:
        return sum(is_public(w) for w in self.works)

    def label(self, show: int = 3) -> str:
        """Named by its works, never by people.

        Retracted works first, then other works with a public notice, then the rest, each most
        built-on first.
        """
        named = sorted(
            self.works, key=lambda w: (w.status != "retracted", not is_public(w))
        )
        head = ", ".join(
            f"{w.short}{' (retracted)' if w.status == 'retracted' else ''}"
            for w in named[:show]
        )
        more = len(self.works) - show
        return head + (f" and {more} related works" if more > 0 else "")

    def leading_titles(self, show: int = 3, width: int = 110) -> list[str]:
        """The titles of its most built-on works: what the linked works are about."""
        out = []
        for w in self.works:
            if w.title and len(out) < show:
                t = (
                    w.title
                    if len(w.title) <= width
                    else w.title[: width - 1].rstrip() + "…"
                )
                out.append(f"“{t}” ({w.short})")
        return out


class StrandLink(BaseModel):
    """How one paper of the field builds on one strand."""

    concern: float  # the concern the paper inherits from the strand
    share: float  # that concern's share of all the paper inherits, 0 to 1
    cites: bool  # it cites one of the strand's works itself
    reviews: list[str] = Field(default_factory=list)  # reviews it cites that lead there


class PaperInField(BaseModel):
    doi: str
    short: str
    own_status: str
    inherited_concern: float
    strands: list[int] = Field(default_factory=list)  # indices into FieldReport.strands
    links: dict[int, StrandLink] = Field(default_factory=dict)  # by index into strands


class FieldReport(BaseModel):
    papers: int  # papers asked about
    covered: int  # papers Intellicat holds a record for
    contamination: (
        float  # mean documented-weighted concern per paper from the top strands
    )
    band: str
    profile: str  # focal | diffuse | systemic | none
    concentration: float = (
        0.0  # share of all the field's inherited concern the top strands carry
    )
    own_share: float = (
        0.0  # share of the field's papers with fabrication-type findings of their own
    )
    own_papers: int = 0  # how many papers that is
    strands: list[Strand] = Field(default_factory=list)  # by share, largest first
    members: list[PaperInField] = Field(default_factory=list)  # by inherited concern
    unknown: list[str] = Field(
        default_factory=list
    )  # DOIs Intellicat holds no record for
    failed: list[str] = Field(
        default_factory=list
    )  # DOIs whose record could not be fetched


FABRICATION_MODES = {
    "caveat:Falsification",
    "caveat:DataMisconduct",
    "caveat:PapermillOperation",
    "caveat:SystematicFraudulentProduction",
    "caveat:CompromisedPeerReview",
}


def _fabrication_type(w: Work) -> bool:
    """A finding of its own that results may have been made up: by its modes or its notice."""
    return w.status in {"retracted", "flagged"} and (
        bool(FABRICATION_MODES & set(w.modes))
        or any("misconduct with data" in b for b in w.basis)
    )


def thresholds_for(dossiers: Iterable[Dossier]) -> Thresholds:
    """FULL_REFERENCES when most of the papers were walked from full reference lists."""
    found = [d for d in dossiers if d.found]
    full = sum(d.references_from != "intellicat" for d in found)
    return FULL_REFERENCES if found and full * 2 > len(found) else FLAGGED_ONLY


def band_of(contamination: float, thresholds: Thresholds = FLAGGED_ONLY) -> str:
    return next(label for edge, label in thresholds.bands if contamination >= edge)


def is_systemic(own_papers: int, covered: int) -> bool:
    """Enough of the field's own papers, in share and in number, have fabrication-type findings."""
    return (
        own_papers >= SYSTEMIC_MIN_PAPERS
        and own_papers / max(covered, 1) >= SYSTEMIC_OWN_SHARE
    )


def profile_of(
    contamination: float,
    concentration: float,
    own_papers: int,
    covered: int,
    thresholds: Thresholds = FLAGGED_ONLY,
) -> str:
    if (
        concentration >= thresholds.focal_share
        and contamination >= thresholds.contaminated
    ):
        return "focal"
    if is_systemic(own_papers, covered):
        return "systemic"  # many of its own papers compromised, no single source behind them
    return "diffuse" if contamination >= thresholds.contaminated else "none"


def _uptake(covered: list[Dossier]) -> tuple[dict[str, Work], dict[str, set[str]]]:
    """Each discredited work, and the field's papers that build on it."""
    works: dict[str, Work] = {}
    uptake: dict[str, set[str]] = defaultdict(set)
    for d in covered:
        for w in d.discredited:
            works.setdefault(w.doi, w)
            uptake[w.doi].add(d.doi)
    return works, uptake


def _by_uptake(members: list[Work], uptake: dict[str, set[str]]) -> list[Work]:
    """Most cited by the sources first."""
    return sorted(members, key=lambda w: -len(uptake[w.doi]))


def _candidates(uptake: dict[str, set[str]], n: int) -> list[str]:
    """Discredited works enough of the field builds on to be grouped, most built-on first."""
    floor = max(2, round(MIN_UPTAKE_SHARE * n))
    return sorted(
        (s for s in uptake if len(uptake[s]) >= floor),
        key=lambda s: (-len(uptake[s]), s),
    )


def strand_evidence(
    candidates: list[str],
    uptake: dict[str, set[str]],
    lineage: Mapping[str, Dossier | None] | None = None,
) -> StrandEvidence:
    """The evidence a grouping works from; `lineage` maps candidates to their own dossiers."""
    in_set = set(candidates)
    links = {
        (min(s, w.doi), max(s, w.doi))
        for s in candidates
        if (sd := (lineage or {}).get(s)) and sd.found
        for w in sd.direct
        if w.doi in in_set and w.doi != s
    }
    return StrandEvidence(
        works=tuple(candidates),
        links=frozenset(links),
        uptake={s: frozenset(uptake[s]) for s in candidates},
    )


def build_field(
    dossiers: Iterable[Dossier],
    lineage: Mapping[str, Dossier | None] | None = None,
    grouping: Grouping | str | None = None,
) -> FieldReport:
    """Group the field's discredited works into strands and score its contamination.

    `lineage` maps candidate works' DOIs to their own dossiers (for the links between them).
    `grouping` decides the strands (see strands.py); by default, linked works form a strand.
    """
    ds = list(dossiers)
    covered = [d for d in ds if d.found and d.paper]
    n = len(covered) or 1
    works, uptake = _uptake(covered)
    cand = _candidates(uptake, n)

    evidence = strand_evidence(cand, uptake, lineage)
    comms = check_partition(evidence, resolve_grouping(grouping)(evidence))
    cid = {s: i for i, c in enumerate(comms) for s in c}

    mass: defaultdict[int, float] = defaultdict(float)
    hit: Counter[int] = Counter()
    paper_links: dict[str, dict[int, StrandLink]] = {}
    total = 0.0
    for d in covered:
        keep: dict[int, float] = defaultdict(lambda: 1.0)
        raw_keep: dict[int, float] = defaultdict(
            lambda: 1.0
        )  # undiscounted, for shares
        cites: set[int] = set()
        through: dict[int, dict[str, Reference]] = defaultdict(dict)
        for w in d.discredited:
            total += w.inherited
            if w.doi in cid:
                k = cid[w.doi]
                f = 1.0 if is_public(w) else ASSESSED_DISCOUNT
                keep[k] *= 1 - f * w.inherited
                raw_keep[k] *= 1 - w.inherited
                if d.cites(w):
                    cites.add(k)
                through[k].update((r.doi, r) for r in d.through(w))
        builds_on = [
            k for k, v in keep.items() if k in cites or 1 - v >= MIN_STRAND_CONCERN
        ]
        for k, v in keep.items():
            mass[k] += 1 - v
        hit.update(builds_on)
        own = d.inherited_concern or 1.0
        paper_links[d.doi] = {
            k: StrandLink(
                concern=1 - keep[k],
                share=min(1.0, (1 - raw_keep[k]) / own),
                cites=k in cites,
                reviews=sorted(r.short for r in through[k].values() if r.is_review),
            )
            for k in sorted(builds_on, key=keep.__getitem__)
        }
    total = total or 1.0

    order = sorted(mass, key=lambda k: -mass[k])  # stable: ties keep first-seen order
    rank = {k: i for i, k in enumerate(order)}
    strands = [
        Strand(
            works=_by_uptake([works[s] for s in comms[k]], uptake),
            papers_building=hit[k],
            breadth=hit[k] / n,
            share=mass[k] / total,
        )
        for k in order
    ]
    concentration = sum(c.share for c in strands[:TOP_STRANDS])
    contamination = sum(mass[k] for k in order[:TOP_STRANDS]) / n
    own_papers = sum(1 for d in covered if d.paper and _fabrication_type(d.paper))
    th = thresholds_for(covered)
    members = [
        PaperInField(
            doi=d.doi,
            short=d.paper.short,
            own_status=d.paper.status,
            inherited_concern=d.inherited_concern,
            strands=[rank[k] for k in paper_links.get(d.doi, {})],
            links={rank[k]: link for k, link in paper_links.get(d.doi, {}).items()},
        )
        for d in covered
        if d.paper
    ]
    members.sort(key=lambda m: -m.inherited_concern)
    return FieldReport(
        papers=len(ds),
        covered=len(covered),
        contamination=contamination,
        band=band_of(contamination, th),
        profile=profile_of(contamination, concentration, own_papers, len(covered), th),
        concentration=concentration,
        own_share=own_papers / n,
        own_papers=own_papers,
        strands=strands,
        members=members,
        unknown=sorted(d.doi for d in ds if not d.found),
    )


async def field_of(
    dois: Iterable[str], concurrency: int = 8, grouping: Grouping | str | None = None
) -> FieldReport:
    """Fetch dossiers for the papers and their candidate works, then build the field.

    With OpenAlex enabled, the papers' reference lists are looked up together first, in a few
    batches. Candidate works are linked through Intellicat's flagged lists alone: a link between
    two discredited works is a flagged reference by definition.
    """
    sem = asyncio.Semaphore(concurrency)
    papers = list(dict.fromkeys(d.lower() for d in dois))
    if openalex.enabled():
        await openalex.fetch(
            [
                x
                for x in papers
                if not ((c := cached_dossier(x)) and c.references_from != "intellicat")
            ]
        )

    failed: list[str] = []

    async def one(doi: str, all_references: bool | None = None) -> Dossier | None:
        async with sem:
            try:
                return await get_dossier(doi, all_references)
            except Exception as e:  # one bad record must not sink the field
                status = getattr(getattr(e, "response", None), "status_code", "")
                what = f"{type(e).__name__} {status}".rstrip()
                logger.warning(f"Intellicat: could not fetch {doi} ({what})")
                failed.append(doi)
                return None

    ds = [d for d in await asyncio.gather(*(one(x) for x in papers)) if d]
    asked_failed = sorted(failed)
    covered = [d for d in ds if d.found and d.paper]
    cand = _candidates(_uptake(covered)[1], len(covered) or 1)
    cand_ds = await asyncio.gather(*(one(s, all_references=False) for s in cand))
    report = build_field(ds, dict(zip(cand, cand_ds, strict=True)), grouping)
    report.papers = len(papers)
    report.failed = asked_failed
    return report
