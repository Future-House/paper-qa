"""Render a dossier as the note appended to a paper's citation (see annotate.py).

Notes are delimited with ⟦Intellicat: … ⟧ so prompts can refer to them and they are easy to strip.
"""

from __future__ import annotations

from .dossier import DEPTH_WEIGHT, Dossier, Work

OPEN, CLOSE = "⟦Intellicat: ", "⟧"


def _ground(w: Work, n: int = 2) -> str:
    if w.basis:
        return "; ".join(w.basis[:n])
    return f"because {w.reason}" if w.reason else "because of the works it cites"


def _item(w: Work) -> str:
    venue = f", {w.venue}" if w.venue else ""
    return f"{w.short}{venue} [{w.headline}: {_ground(w)}]"


# A clean paper gets a note only if it inherits at least what citing one clearly discredited
# work directly passes on (severity 0.5 at depth 1). Below that its links to discredited work
# are the background of any literature, and a note would only distract.
NOTE_FROM = DEPTH_WEIGHT[1] * 0.5


def _concern(d: Dossier) -> bool:
    if not d.paper:
        return False
    if d.paper.status in {"retracted", "flagged", "caution"}:
        return True
    return d.inherited_concern >= NOTE_FROM


def _beyond(d: Dossier, n: int) -> list[Work]:
    """The gravest discredited works the paper does not cite itself."""
    return [w for w in d.discredited if not d.cites(w)][:n]


def _route(d: Dossier, w: Work, n: int = 2) -> str:
    """How the paper reaches `w`, a work it does not cite: through which of its references.

    Reviews are named first (they gather a field's claims and pass them on). Each work gets its
    own route: pooling them would say "through reviews" of a work no review leads to.
    """
    refs = d.through(w)
    reviews = sorted(r.short for r in refs if r.is_review)
    others = sorted(r.short for r in refs if not r.is_review)
    if reviews:
        more = len(refs) - min(n, len(reviews))
        return f"via reviews {', '.join(reviews[:n])}" + (
            f" and {more} more" if more > 0 else ""
        )
    if others:
        more = len(others) - n
        return f"via {', '.join(others[:n])}" + (
            f" and {more} more" if more > 0 else ""
        )
    return "via works it cites"


def _has_review_route(d: Dossier, w: Work) -> bool:
    return any(r.is_review for r in d.through(w))


def full_note(d: Dossier) -> str:
    """The note on a paper's citation: its record in three tiers, compactly.

    The paper's own record; the flagged works it cites; and the discredited works further
    back, with the works it cites that lead there (reviews named first: they gather a field's
    claims and pass them on).
    """
    if not d.found or not d.paper or not _concern(d):
        return ""
    p = d.paper
    lines = [f"{OPEN}credibility record for THIS paper ({p.doi})."]
    if p.status == "retracted":
        lines.append(f"This paper is RETRACTED: {_ground(p, 3)}.")
    elif p.basis:
        lines.append(f"This paper carries its own findings: {_ground(p, 3)}.")
    else:
        lines.append(
            f"This paper has no finding of its own; Intellicat rates it '{p.headline}'"
            + (
                f" because {p.reason}."
                if p.reason
                else (
                    " because of the evidence it builds on."
                    if p.status in {"flagged", "caution"}
                    else ". The concerns below are about work it builds on."
                )
            )
        )
    if p.premise:
        lines.append(f"Its premise is also disputed: {'; '.join(p.premise)}.")
    if d.direct:
        lines.append(
            f"It cites {d.flagged_references_total or len(d.direct)} flagged work(s) itself,"
            f" including: {'; '.join(_item(w) for w in d.direct[:3])}."
        )
    if beyond := _beyond(d, 3):
        lines.append(
            "Further back, through works it cites, its cited support leads to: "
            + "; ".join(f"{_item(w)} ({_route(d, w)})" for w in beyond)
            + "."
        )
    if not p.basis and p.status != "retracted":
        lines.append(
            "These concerns are about what this paper takes from earlier work: its"
            " rationale, background or mechanism."
        )
    retrieved = f", retrieved {d.retrieved[:10]}" if d.retrieved else ""
    lines.append(f"(Intellicat data {d.data_version or 'current'}{retrieved}){CLOSE}")
    return " ".join(lines)
