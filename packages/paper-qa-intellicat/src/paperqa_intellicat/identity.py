"""Which work a paper is: its own DOI, where the paper prints it, checked against its title.

A paper's text is full of DOIs, most of them of the works it cites. Taking the first DOI
Intellicat knows would give a clean paper the record of a retracted work it merely cites. So:

1. Candidates come first from where a paper names itself (its file name, the head of its first
   page, a running header or footer, i.e. a DOI repeated across chunks), then from any other
   DOI in its first chunks (where a DOI printed at the foot of the first page lands), and
   PaperQA's metadata DOI last.
2. A candidate Intellicat holds a record for is accepted only if the work's title, as OpenAlex
   records it, matches a title printed at the head of the paper (token overlap, at least
   TITLE_MATCH); for PaperQA's metadata DOI, anywhere in the paper's first chunks. A cited
   work rarely passes: its title is not printed at the head.
3. The first candidate that passes is the paper's DOI, with one exception: if the metadata DOI
   passes too, with a different title, the paper is about another work it names at its head
   (a commentary, a reply), and the metadata DOI is its own. If none passes, the paper has no
   record, and gets no note.

The outcome, a DOI or "no record", is kept in the registry (dossier.py) for the same period as
any Intellicat record. A check that could not be made (Intellicat or OpenAlex unreachable) is
not kept, so it is made again next time.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import dossier, openalex
from .config import get_config
from .dossier import api_key, own_doi_order, variants

if TYPE_CHECKING:
    from paperqa.types import Doc

DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"<>,;“”]+", re.IGNORECASE)
HEAD_CHARS = (
    3000  # the head of the first page: where a paper prints its own title and DOI
)
TITLE_LINES = 4  # a printed title may wrap over this many lines
TITLE_MATCH = (
    0.54  # token overlap (Jaccard) a record's title needs with a printed title
)
MAX_CANDIDATES = 20  # DOIs, variants included, sent to Intellicat to identify one paper
FUNDER_PREFIX = "10.13039/"  # Crossref funder ids look like DOIs but name funders


def _clean(doi: str) -> str:
    return doi.lower().removeprefix("https://doi.org/").rstrip(".)]},:;")


def _tokens(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).lower()
    plain = re.sub(
        r"^\s*(?:(?:retracted|retraction|withdrawn|withdrawal)(?:\s+(?:notice|of))?\s*[:\-\u2013\u2014]\s*)+",
        "",
        plain,
    )
    return set(re.findall(r"[a-z0-9]+", plain))


def title_similarity(left: str, right: str) -> float:
    """Shared tokens over all tokens of both, so a short generic title cannot match a long one."""
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def printed_titles(text: str, limit: int | None = HEAD_CHARS) -> list[str]:
    """Runs of up to TITLE_LINES consecutive lines in the first `limit` characters of `text`.

    A wide run of spaces counts as a line break too: PDF text of a two-column page can put
    the title and the neighboring column on one line.
    """
    lines = [
        x.strip()
        for line in text[:limit].splitlines()
        for x in re.split(r"\s{3,}", line)
        if x.strip()
    ]
    return [
        " ".join(lines[i : i + n])
        for i in range(len(lines))
        for n in range(1, TITLE_LINES + 1)
        if i + n <= len(lines)
    ]


def matches_printed_title(title: str, anchors: Iterable[str]) -> bool:
    return any(title_similarity(title, a) >= TITLE_MATCH for a in anchors)


def candidates(doc: Doc, chunks: Sequence[str]) -> list[str]:
    """Candidate DOIs, most telling first, at most MAX_CANDIDATES (variants included).

    First where a paper names itself: its file name, the head of its first page, a running
    header or footer (a DOI in more than one chunk). Then any other DOI in its first chunks,
    which includes a DOI printed at the foot of the first page (chunks do not keep page
    boundaries) but also DOIs it cites: those rarely pass the title check, since the cited
    work's title is not printed at the head of the paper. PaperQA's metadata DOI comes last,
    always included: its title lookup can match another record with the same title.
    """
    named: list[str] = []
    location = getattr(doc, "file_location", None)
    if location and (m := re.match(r"(10\.\d{4,9})_(.+)", Path(str(location)).stem)):
        named.append(f"{m.group(1)}/{m.group(2).replace('_', '/')}")
    if chunks:
        named += DOI_RE.findall(chunks[0][:HEAD_CHARS])
    per_chunk = Counter(
        d for c in chunks for d in {_clean(x) for x in DOI_RE.findall(c)}
    )
    named += [d for d, n in per_chunk.items() if n > 1]
    elsewhere = [d for c in chunks for d in DOI_RE.findall(c)]
    metadata = [doi] if (doi := getattr(doc, "doi", None)) else []

    def expand(dois: Iterable[str]) -> list[str]:
        cleaned = (_clean(x) for x in dois)
        return list(
            dict.fromkeys(
                v
                for c in cleaned
                if not c.startswith(FUNDER_PREFIX)
                for v in variants(c)
            )
        )

    last = expand(metadata)
    out: list[str] = []
    for v in expand([*named, *elsewhere]):
        if v not in last and len(out) < MAX_CANDIDATES - len(last):
            out.append(v)
    return out + last


async def identify_paper(doc: Doc, chunks: Sequence[str]) -> str | None:
    """The paper's own DOI, or None when no candidate is both known and its title matches.

    Raises httpx.HTTPError or IntellicatError when Intellicat or OpenAlex cannot be asked.
    """
    key = api_key()
    proposed = candidates(doc, chunks)
    anchors = printed_titles(chunks[0]) if chunks else []
    if not key or not proposed or not chunks:
        return None
    # PaperQA's metadata DOI was found from the paper's own title, so its title may be matched
    # anywhere in the first chunks: a reprint can open with the end of the previous article.
    # A DOI printed on the page needs its title at the head: cited titles appear further down.
    metadata = set(variants(d)) if (d := getattr(doc, "doi", None)) else set()
    wide = printed_titles("\n".join(chunks), limit=None) if metadata else []
    asked = tuple(proposed)
    hits = _hits.get(asked)
    if hits is None:
        async with dossier.IntellicatClient(key) as client:
            hits = await client.score(proposed)
        if get_config().caching:  # an OpenAlex failure below must not bill this again
            _hits[asked] = hits
    doi = await _choose(proposed, hits, anchors, wide, metadata)
    _hits.pop(asked, None)  # checked: the registry keeps the outcome from here on
    return doi


async def _choose(
    proposed: list[str],
    hits: dict[str, dict[str, Any]],
    anchors: list[str],
    wide: list[str],
    metadata: set[str],
) -> str | None:
    """The paper's DOI among the candidates Intellicat knows (see the module docstring, 3)."""
    checked: dict[str, str | None] = {}

    async def passes(doi: str) -> str | None:
        if doi not in checked:
            title = await openalex.title_of(doi) or _title(hits[doi])
            ok = title and matches_printed_title(
                title, wide if doi in metadata else anchors
            )
            checked[doi] = title if ok else None
        return checked[doi]

    order = own_doi_order(proposed, hits)
    for doi in order:
        if (title := await passes(doi)) is None:
            continue
        if doi in metadata:
            return doi
        # A commentary or reply names the work it discusses at its head: if the metadata DOI
        # passes too, under another title, it is the paper's own. Under the same title it is a
        # twin record (a conference abstract), and the printed DOI stands.
        for own in (d for d in order if d in metadata):
            own_title = await passes(own)
            if own_title and title_similarity(own_title, title) < TITLE_MATCH:
                return own
        return doi
    return None


# Intellicat's answer to a paper's candidates, kept until the paper is identified: a title
# check that fails (OpenAlex unreachable) is made again without billing the same request.
_hits: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}


def clear_memory_cache() -> None:
    _hits.clear()


def _title(evidence: dict[str, Any]) -> str | None:
    t = evidence.get("title")
    return t if isinstance(t, str) else None
