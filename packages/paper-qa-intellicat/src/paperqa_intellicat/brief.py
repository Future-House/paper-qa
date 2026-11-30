"""Answer-time field brief: how the evidence behind an answer sits in a contaminated field.

`intellicat_context_serializer` is a PaperQA `custom_context_serializer`. It builds PaperQA's
own answer context unchanged, then puts in front of it a brief computed over the papers the
evidence comes from: which strands of discredited work they build on, which sources share a
strand (and so are one line of evidence, not several), and which stand outside all of them.
"""

from __future__ import annotations

import logging
import string
import weakref
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .annotate import (
    MARK,
    RECORD_FIELD,
    finish_contexts,
    is_source,
    note_contexts,
    source_context,
    source_header,
    within_limit,
)
from .annotate import _key as registry_key
from .config import get_config
from .dossier import doi_for_dockey
from .field import FieldReport, StrandLink, field_of, is_systemic
from .notes import CLOSE
from .strands import Grouping, resolve_grouping

if TYPE_CHECKING:
    from paperqa.settings import AsyncContextSerializer, Settings
    from paperqa.types import Context

logger = logging.getLogger(__name__)

BRIEF_OPEN = "⟦Intellicat field brief: "
PROFILE_WORDS = {
    "focal": (
        "What it builds on that is discredited runs mostly through a few strands of"
        " linked works, listed below."
    ),
    "diffuse": (
        "What it builds on that is discredited is spread over many works; the main"
        " strands are listed below."
    ),
    "systemic": (
        "Its problem lies in its own papers: {own} of its {covered} papers here carry"
        " integrity findings of their own (retraction notices or Intellicat assessments), so"
        " no source in it should be taken at face value."
    ),
    "none": (
        "What it builds on that is discredited is at the background level of most"
        " literatures."
    ),
}
MAX_STRANDS = 3
MIN_SHARE = (
    0.03  # strands carrying less of the concern are not worth the model's attention
)


def _doi_of(c: Context) -> str | None:
    """The DOI the paper was identified as (identity.py); None if it has no record.

    Never PaperQA's metadata DOI on its own: its title-based lookup can match a different
    record, and the identification checks the DOI against the paper's printed title.
    """
    return doi_for_dockey(registry_key(c.text.doc))


MOST = 0.5  # a strand carries "most" of what a source inherits at this share


def _names(xs: list[str], n: int = 3) -> str:
    more = len(xs) - n
    return ", ".join(xs[:n]) + (f" and {more} more" if more > 0 else "")


def _how(link: StrandLink) -> str:
    """How a source reaches a strand: directly, and through which reviews (aggregation points)."""
    via = f"reviews {_names(link.reviews, 2)}" if link.reviews else ""
    if link.cites:
        return f"directly and through {via}" if via else "directly"
    return f"through {via}" if via else "through works it cites"


def _opening(rep: FieldReport) -> str:
    words = PROFILE_WORDS[rep.profile].format(own=rep.own_papers, covered=rep.covered)
    if rep.profile == "systemic" and rep.band == "background":
        # What it inherits is at background level; its problem is its own papers.
        return f"{BRIEF_OPEN}these sources belong to a literature with a problem of its own. {words}"
    return (
        f"{BRIEF_OPEN}these sources belong to a literature that is {rep.band}. {words}"
    )


def render_brief(rep: FieldReport, sources: dict[str, list[str]]) -> str:
    """`sources` maps each paper's DOI to the source names the answer may cite for it."""
    by_doi = {m.doi: m for m in rep.members}
    shown = [
        (letter, c)
        for letter, c in zip(
            string.ascii_uppercase, rep.strands[:MAX_STRANDS], strict=False
        )
        if c.share >= MIN_SHARE
    ]
    if rep.profile != "systemic" and (not shown or rep.band == "background"):
        return ""  # nothing beyond the background of any literature
    lines = [_opening(rep)]
    if is_systemic(rep.own_papers, rep.covered) and rep.profile != "systemic":
        lines.append(
            f"{rep.own_papers} of its {rep.covered} papers here themselves carry integrity"
            " findings of their own (retraction notices or Intellicat assessments)."
        )
    in_strand: set[str] = set()
    for letter, c in shown:
        idx = rep.strands.index(c)
        notices = (
            f", {c.public} with public notices ({c.retracted} retracted)"
            if c.public
            else ""
        )
        lines.append(
            f"Strand {letter}: {c.label()} — {len(c.works)} linked works{notices}."
        )
        if titles := c.leading_titles():
            lines.append(f"  What its leading works are about: {'; '.join(titles)}.")
        builders, mostly = [], []
        for doi, names in sources.items():
            link = by_doi.get(doi, _NONE).links.get(idx)
            if link is None:
                continue
            in_strand.add(doi)
            builders += [f"{n} ({_how(link)})" for n in names]
            if link.share >= MOST:
                mostly += names
        lines.append(
            "  Sources building on it: "
            + ("; ".join(sorted(builders)) if builders else "none of those cited")
            + "."
        )
        if mostly:
            lines.append(
                f"  Most of what {_names(sorted(mostly), 6)} inherit"
                f"{'s' if len(mostly) == 1 else ''} from discredited work comes from this strand."
            )
    outside = sorted(
        {
            n
            for doi, ns in sources.items()
            if doi in by_doi and doi not in in_strand
            for n in ns
        }
    )
    unchecked = sorted(
        {n for doi, ns in sources.items() if doi not in by_doi for n in ns}
    )
    if unchecked:
        lines.append(
            "Sources Intellicat holds no record for, or could not check: "
            + ", ".join(unchecked)
            + " (not known to be independent of the strands; nothing is known either way)."
        )
    lines.extend(
        (
            "Sources outside every strand: "
            + (
                ", ".join(outside)
                if outside
                else (
                    "none"
                    if unchecked
                    else "none — all the cited evidence builds on the strands"
                )
            )
            + ".",
            "How to use this: a strand is a body of linked works, and the sources that build on"
            " it share its premise: they are one line of evidence. A source that reaches a strand"
            " through several reviews takes the premise from the field at large. A mechanism that"
            " comes from a strand is only as sound as the strand's works; where sources outside"
            " the strands support it, say so."
            + (
                " In a literature this contaminated, weigh even sources without findings of"
                " their own with less confidence."
                if rep.band != "background"
                else ""
            )
            + CLOSE,
        )
    )
    return "\n".join(lines)


async def field_brief(
    gathered: Sequence[Context],
    used: Sequence[Context],
    grouping: Grouping | str | None = None,
) -> str:
    """The field is measured over all gathered evidence; only `used` sources are listed."""
    sources: dict[str, list[str]] = defaultdict(list)
    for c in used:
        if doi := _doi_of(c):
            name = c.text.doc.docname
            if name not in sources[doi]:
                sources[doi].append(name)
    if not sources:
        return ""
    field_dois = [*sources, *(d for c in gathered if (d := _doi_of(c)))]
    timeout = get_config().brief_timeout
    try:
        rep = await within_limit(field_of(field_dois, grouping=grouping), timeout)
    except TimeoutError:
        logger.warning(
            f"Intellicat: field brief timed out after {timeout:g} s; answering without it"
        )
        return ""
    except Exception:  # Intellicat being unavailable must never break an answer
        logger.exception("Intellicat: field brief failed")
        return ""
    return render_brief(rep, sources)


def make_context_serializer(
    grouping: Grouping | str | None = None,
    inner: AsyncContextSerializer | None = None,
) -> AsyncContextSerializer:
    """A PaperQA `custom_context_serializer` that prepends the field brief.

    It also takes the Intellicat notes off the evidence's citations (see annotate.py) and
    attaches the records as `Context.intellicat`.

    `grouping` decides how discredited works are grouped into strands (see strands.py).
    `inner` builds the context the brief is put in front of: a serializer the settings already
    had, else PaperQA's own.
    """
    resolved = resolve_grouping(grouping)

    async def serialize(
        settings: Settings,
        contexts: Sequence[Context],
        question: str,
        pre_str: str | None,
    ) -> str:
        evidence = [c for c in contexts if not is_source(c)]
        if isinstance(
            contexts, list
        ):  # the session's own list: drop an earlier source entry
            contexts[:] = evidence
        # Fresh notes on the evidence's own copies of the papers (see annotate.py).
        dossiers = await note_contexts(evidence)
        if inner is not None:
            context_str = await inner(settings, evidence, question, pre_str)
        else:
            plain = settings.model_copy(update={"custom_context_serializer": None})
            context_str = await plain.context_serializer(evidence, question, pre_str)
        used = [c for c in evidence if c.id in context_str]
        brief = await field_brief(evidence, used, resolved)
        noted = MARK in context_str
        # The answer's reference list is built after this: plain citations there, and the
        # records as data on each piece of evidence.
        finish_contexts(evidence, dossiers)
        records = [r for c in used if (r := getattr(c, RECORD_FIELD, None))]
        if not (brief or noted) or not records:
            return f"{brief}\n\n{context_str}" if brief else context_str
        source = source_context(records, question)
        if isinstance(contexts, list):
            contexts.append(source)
        context_str = _add_valid_key(context_str, source.id)
        parts = [source_header(source), brief, context_str]
        return "\n\n".join(p for p in parts if p)

    _SERIALIZERS.add(serialize)
    return serialize


_SERIALIZERS: weakref.WeakSet[object] = weakref.WeakSet()
_VALID_KEYS = "Valid Keys: "


def _add_valid_key(context_str: str, key: str) -> str:
    """Add the Intellicat key to PaperQA's list of keys the answer may cite."""
    head, sep, tail = context_str.rpartition(_VALID_KEYS)
    if sep:
        return (
            f"{head}{sep}{tail.rstrip()}, {key}"
            if tail.strip()
            else f"{head}{sep}{key}"
        )
    return f"{context_str}\n\n{_VALID_KEYS}{key}"


def is_intellicat_serializer(fn: object) -> bool:
    """Whether `fn` already adds the brief (so it is not wrapped twice)."""
    try:
        return fn in _SERIALIZERS
    except TypeError:  # not weakly referenceable, so not one of ours
        return False


async def intellicat_context_serializer(
    settings: Settings, contexts: Sequence[Context], question: str, pre_str: str | None
) -> str:
    """The context serializer with the default grouping (`INTELLICAT_GROUPING`, else lineage)."""
    return await make_context_serializer()(settings, contexts, question, pre_str)


class _NoMember:
    strands: list[int] = []  # noqa: RUF012
    links: dict[int, StrandLink] = {}  # noqa: RUF012


_NONE = _NoMember()
