# paper-qa-intellicat

Research-integrity evidence from [Intellicat](https://app.intellicat.ai) for
[PaperQA](https://github.com/Future-House/paper-qa).

PaperQA answers questions from the scientific literature. Some of that literature is unreliable:
retracted, under an expression of concern, or built on work that is. This package tells PaperQA's
models what Intellicat knows about each source and about the work it rests on, so that answers say
when a conclusion rests on discredited evidence, and whether the sources behind it are really
independent.

It does three things, all without changing PaperQA itself:

1. **Notes on citations.** When evidence is gathered for a question, each paper is matched to its
   Intellicat record, and a short `⟦Intellicat: …⟧` note is added to its citation: whether the
   paper itself is retracted or flagged and why, which flagged works it cites, and which
   discredited works its evidence leads back to. PaperQA shows a paper's citation to the model
   that summarizes each excerpt and next to each piece of evidence in the answer context, as it
   does with its own "RETRACTED ARTICLE" mark. The papers' text and PaperQA's index are never
   changed, and the answer's reference list shows the plain citations.
2. **A field brief at answer time.** Before the answer is written, the papers behind the evidence
   are measured as a field: how contaminated the literature is, which _strands_ of linked
   discredited work the sources build on, which sources share a strand (one line of evidence, not
   several), and which stand outside every strand.
3. **Prompts** that tell PaperQA's summary, answer and agent models what the notes and the brief
   mean, and how to weigh them.

In the answer, Intellicat is a source of its own: the notes and the brief are cited with an
Intellicat key, and the reference list shows "Intellicat Runtime credibility records, data
version …; retrieved …". Applications also get the records as data: each piece of evidence in the answer session carries
its paper's Intellicat record as `context.intellicat` (status, CCI, grounds or, for a paper
flagged for what it cites alone, the reason; flagged references,
discredited works further back, data version and retrieval time).

```text
⟦Intellicat field brief: these sources belong to a literature that is heavily
contaminated. What it builds on that is discredited runs mostly through a few
strands of linked works, listed below.
Strand A: Doe et al. 2006 (retracted), Roe et al. 2004, … — 12 linked works,
3 with public notices (3 retracted).
  What its leading works are about: “…”
  Sources building on it: Poe et al. 2014 (directly), Moe et al. 2016
  (through reviews Hoe et al. 2011).
Sources outside every strand: Zoe et al. 2023.
Sources that build on the same strand are one line of evidence, not independent
confirmation. …⟧
```

(An illustrative example; names are fictional.)

## Installation

In the PaperQA repository, `uv sync` installs it with the other workspace packages. It is not
part of PaperQA's release workflow yet; whether and when it is published to PyPI is the PaperQA
maintainers' decision. Once it is:

```bash
pip install paper-qa-intellicat
# optional: the modularity-based strand grouping
pip install "paper-qa-intellicat[modularity]"
```

You need an Intellicat Runtime API key: set `INTELLICAT_API_KEY`. Without a key the package stays
inactive and PaperQA behaves exactly as without it.

## Usage

### Python API

Agent mode, PaperQA's default way of answering from a folder of papers:

```python
import asyncio

from paperqa.agents.main import agent_query
from paperqa_intellicat import intellicat_settings

# or intellicat_settings(base=my_settings, grouping="lineage")
settings = intellicat_settings()
settings.agent.index.paper_directory = "papers/"
question = "Do amyloid-β oligomers cause memory loss?"
response = asyncio.run(agent_query(question, settings=settings))
print(response.session.formatted_answer)
for context in response.session.contexts:  # the records behind the evidence, as data
    print(context.text.name, getattr(context, "intellicat", None))
```

The settings register two PaperQA agent callbacks: `gather_evidence_initialized` adds the notes
when evidence is gathered, and `gen_answer_completed` takes them off once the answer is made. With
a `Docs` collection you query yourself, there is no agent: query inside `annotated(docs)`, which
puts the notes on and takes them off again, also when the query fails:

```python
from paperqa import Docs
from paperqa_intellicat import annotated, intellicat_settings


async def main() -> None:
    settings = intellicat_settings()
    docs = Docs()
    for path in ("paper1.pdf", "paper2.pdf"):
        await docs.aadd(path, settings=settings)
    question = "Do amyloid-β oligomers cause memory loss?"
    async with annotated(docs):  # no note outlives the question it was looked up for
        session = await docs.aquery(question, settings=settings)
    print(session.formatted_answer)


asyncio.run(main())
```

`intellicat_settings(base, **overrides)` keeps everything in `base`: its own prompts (the
Intellicat guidance is appended to them), its callbacks (ours are added), and any context
serializer of its own (the brief is put in front of what it produces). Overrides are merged
section by section, so `intellicat_settings(base, parsing={"multimodal": False})` changes one
parsing setting and keeps the rest. Without `INTELLICAT_API_KEY` nothing Intellicat is added:
the result equals `base` with the overrides applied.

### Command line

`paperqa-intellicat ask` runs PaperQA's own agent over a folder of papers, with the notes, the
prompts and the field brief. It needs `INTELLICAT_API_KEY` and the keys of the model providers
PaperQA is set up to use (OpenAI's, by default):

```bash
paperqa-intellicat ask "Do amyloid-β oligomers cause memory loss?" --paper-dir papers/
```

It starts from PaperQA's default settings, or from a preset with `--settings NAME` (for example
`high_quality`). `--llm`, `--summary-llm` and `--embedding` choose models (`--llm` also sets the
agent's model), and `--set KEY=VALUE` sets any other PaperQA setting, for example
`--set parsing.multimodal=false` or `--set agent.index.concurrency=1`.

Two PaperQA settings often need changing on the command line:

- **Models other than OpenAI's.** PaperQA's defaults are OpenAI models, including the one that
  describes figures while parsing (`parsing.enrichment_llm`). With another provider, set it too,
  or turn figure parsing off:

  ```bash
  paperqa-intellicat ask "…" --paper-dir papers/ \
      --llm openrouter/openai/gpt-6.1-sol --summary-llm openrouter/openai/gpt-6-luna \
      --embedding openrouter/openai/text-embedding-3-small \
      --set parsing.multimodal=false
  ```

- **No Semantic Scholar key.** PaperQA's metadata lookups share Semantic Scholar's public rate
  limit, and a rate-limited lookup currently ends the index build. Set
  `SEMANTIC_SCHOLAR_API_KEY`, or index one paper at a time with
  `--set agent.index.concurrency=1`. A paper that failed stays skipped until its index (in
  `~/.pqa/indexes/`) is deleted.

`paperqa-intellicat pqa` is PaperQA's own `pqa` command line with Intellicat added: the same
commands (`ask`, `index`, `search`, `view`, `save`), defaults and settings flags. `save` writes
the PaperQA settings without the Intellicat layer, which a settings file cannot hold; it is added
again when they are used with `paperqa-intellicat pqa -s NAME`.

```bash
paperqa-intellicat pqa --settings high_quality --parsing.multimodal false \
    ask "Do amyloid-β oligomers cause memory loss?"
```

Plain `pqa` cannot load this package: the callback and the context serializer are Python
objects, and PaperQA resolves only the PDF parser by name in a settings file. Papers are parsed and indexed exactly as
without the package, so `pqa` and `paperqa-intellicat pqa` share an index.

To inspect what the integration knows about papers:

```bash
paperqa-intellicat dossier 10.1/a                # the note on a paper's citation
paperqa-intellicat field 10.1/a 10.1/b 10.1/c    # the brief for a set of papers
```

## Configuration

Configuration is read from the environment. The weights and thresholds behind the brief are
module constants, described in `docs/intellicat/weights.md` in the PaperQA repository.

| Variable                                                | Default                       | Meaning                                                                                                                         |
| ------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `INTELLICAT_API_KEY`                                    | none (inactive)               | Intellicat Runtime API key                                                                                                      |
| `INTELLICAT_API_BASE_URL`                               | `https://app.intellicat.ai`   | API base URL                                                                                                                    |
| `INTELLICAT_CACHE_DIR`                                  | `~/.cache/paperqa-intellicat` | Where dossiers are cached                                                                                                       |
| `INTELLICAT_OPENALEX_REFERENCES`                        | off                           | Start the citation walk from full OpenAlex reference lists                                                                      |
| `INTELLICAT_GROUPING`                                   | `lineage`                     | How discredited works are grouped into strands                                                                                  |
| `INTELLICAT_REVIEW_RELAY`                               | `1`                           | How much a review passes on of what it cites, 0 to 1                                                                            |
| `INTELLICAT_MAX_RPS`, `INTELLICAT_MAX_CONCURRENT`       | `50`, `50`                    | Client-side limits on batch requests to the Intellicat API                                                                      |
| `INTELLICAT_CACHE_DAYS`                                 | `30` (the maximum)            | How long a cached record is used before it is fetched again; `0` writes nothing to disk and reads records live, once per answer |
| `INTELLICAT_NO_RECORD_RETRY_HOURS`                      | `48`                          | How long "Intellicat has no record" stands before the paper is looked up again                                                  |
| `INTELLICAT_LOOKUP_TIMEOUT`, `INTELLICAT_BRIEF_TIMEOUT` | `60`, `30`                    | Seconds one paper's lookup, and the brief, may take                                                                             |
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO`                   | none                          | Shared with PaperQA's own OpenAlex client                                                                                       |

## How it works

Everything is computed client-side from the public Intellicat Runtime API
(`POST /api/v1/score/batch`). Only identifiers are sent (DOIs, and OpenAlex work ids). No author data is used: works are grouped by the
citations between them, never by who wrote them; names appear only to label works.

### 1. How strongly a work's own findings discredit it (`severity.py`)

**Severity = concern × kind.**

- _Concern_: how bad the work's record is. A retraction counts in full; otherwise the distance of
  its Credibility Index (CCI) from 100, at half weight.
- _Kind_: whether its problem is the kind that contaminates work built on it.
  - For an Intellicat assessment or automated screen, kind comes from its
    [CAVEAT](https://w3id.org/caveat) unreliability mode and its grade. Possible falsification,
    data misconduct, paper-mill production and compromised peer review count in full; flawed
    execution and statistical malpractice at half; text plagiarism, citation manipulation and
    undisclosed interests hardly at all. Automated screens count at 0.6 of an assessment.
  - For a public notice (retraction, expression of concern, correction), kind comes from the
    notice's stated reasons, classed as misconduct with data or images, concerns about the data,
    honest error, other misconduct, or administrative reasons, and from the notice type.
  - Findings that dispute a work's _premise_ (implausible or anti-evidence premises) are reported,
    but not passed on: they are a different problem from unreliable data.
- Reviews (Intellicat's `review_similarity` above 0.98) gather a field's claims and pass them on:
  they relay what they cite in full (adjustable with `INTELLICAT_REVIEW_RELAY`), and the notes and
  brief name them as the points where a source takes its premise from the field. A review is
  discredited only by its own public record (a retracted review is); assessments of a review are
  not counted, since it reports others' results rather than its own.
- A work with no finding of its own can still be flagged, for what it cites. Its note and record
  say how: Intellicat damps a work's network risk by how many citation steps away it first meets
  discredited work, so a CCI below 50 means it _cites discredited work directly_ (works that are
  retracted or carry findings of their own), and 50 or above that it _belongs to a strand of
  discredited work_, reached through the works it cites. Severity stays 0: such a work passes
  nothing on itself.

### 2. What a paper builds on (`dossier.py`)

For each paper, the walk follows the flagged references Intellicat lists for it, and theirs, two
citation steps back. Every discredited work it reaches passes some of its problem on:
`inherited = 1 − Π(1 − severity × w_depth)` over citation paths (`w_1 = 0.10`, `w_2 = 0.015`).
A paper's _inherited concern_ combines these the same way. The walk also records which of the
paper's own references each path goes through, so the notes can say precisely how a paper reaches
discredited work: what it cites itself, and what lies further back, through which reviews.

Intellicat lists only _flagged_ references, so on its own the walk cannot pass through a clean
reference (a paper cites a clean review, which cites a retracted study). With
`INTELLICAT_OPENALEX_REFERENCES=1` the walk starts from the paper's full reference list, taken from
OpenAlex, and can. OpenAlex supplies citation links only, in a few batched requests (at most 3 per
paper, 6 per answer); every work is still judged by Intellicat alone, and any failure falls back to
the Intellicat-only walk.

### 3. Strands and fields (`strands.py`, `field.py`)

Across the papers behind an answer, the discredited works that at least two of them (and 1.5% of
them) build on are grouped into **strands**. By default, works linked by flagged citations between
them, directly or through each other, form one strand (`LineageGrouping`).

For each strand, the brief gives the titles of its leading works (what the linked works are
about), how each source reaches it (directly, and through which reviews), and which sources take
most of what they inherit from it. The answer prompt then has the model identify the mechanism the
claimed effect depends on, say whether it rests on discredited work, judge the reported effects
against that basis, and open with a one-sentence verdict.

**On a clean literature the answer reads as PaperQA's own.** A paper gets a note only if its own
record is flagged, or it inherits at least what citing one clearly discredited work directly
passes on (0.05); the brief is left out when the field is at background level; and every
Intellicat instruction in the prompts applies only when a note or the brief is present.

A paper **builds on** a strand if it cites one of its works directly, or inherits at least 0.05
from it; a thin trace through a review or two does not make it dependent.

**Contamination** is the mean concern per paper inherited from the three largest strands, with
concern from works with only an assessment discounted to a quarter of a public notice. It is banded
as _background_, _contaminated_ or _heavily contaminated_, and the **profile** says how it is
organized: _focal_ (a few strands carry most of it), _diffuse_, or _systemic_ (at least three of
the field's own papers, and at least 15% of them, carry findings of their own of fabrication, falsification
or related misconduct, from retraction notices or Intellicat assessments). There are two sets of thresholds, for walks over flagged references
only and for walks from full reference lists (which reach more, so their band edges sit higher);
the field uses the set that matches how most of its papers were walked. Every weight and threshold, what it does,
and how to set it to your own taste is described in
`docs/intellicat/weights.md` in the PaperQA repository.

### 4. Plugging in another grouping

The grouping is the only part of the field model that decides strands, and it is behind a
protocol. A grouping receives the candidate works, the flagged-citation links between them and,
for each, the papers that build on it; it returns a partition:

```python
from paperqa_intellicat import StrandEvidence, intellicat_settings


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


settings = intellicat_settings(grouping=ByOverlap())
```

Two groupings ship: `lineage` (the default) and `modularity` (Louvain communities over the links
and shared uptake; needs the `modularity` extra). `INTELLICAT_GROUPING` picks one by name.

## Data, privacy and caching

**What leaves the machine.** Only identifiers. To Intellicat, `POST /api/v1/score/batch` with the key
in the `X-API-Key` header:

- to identify a paper not identified within the cache period: the candidate DOIs of "Which paper
  is which" (from its file name, first two chunks and PaperQA's metadata), up to 20;
- for each identified paper, the DOIs its citation walk visits (unless cached);
- when an answer is written: the DOIs of the papers behind the evidence, and of the discredited
  works they build on (mostly cached by then).

To OpenAlex, with PaperQA's `OPENALEX_API_KEY` and `OPENALEX_MAILTO` if set (the key is a query
parameter there, as OpenAlex expects it; the package keeps it out of httpx's log lines):

- to identify a paper: one singleton request (`/works/doi:…`, the title only) for each of its
  candidate DOIs Intellicat knows, until one matches;
- with `INTELLICAT_OPENALEX_REFERENCES=1`: the papers' DOIs, and OpenAlex work ids, to fetch
  reference lists.

No text of the papers, no question and no answer is sent.

**What is kept.** Under `INTELLICAT_CACHE_DIR`: one JSON dossier per paper, OpenAlex reference
lists, the data version Intellicat last served, and a registry from each paper's file MD5 to
what it was identified as, its DOI or "no record" (identifiers only). Files are created readable
by their owner only. Intellicat scores are licensed data: keep the cache private.

**Which paper is which.** A paper's text is full of DOIs, mostly of the works it cites, and taking
the first one Intellicat knows would give a clean paper the record of a retracted work it merely
cites. So candidates are tried in order: first where a paper names itself (its file name, the
head of its first page, a running header or footer, i.e. a DOI repeated across its first
chunks), then any other DOI in its first two chunks (which holds a DOI printed at the foot of the
first page), and PaperQA's metadata DOI last, since its title lookup can match another record
with the same title. A candidate Intellicat knows is accepted only if the work's title, as
OpenAlex records it (else as Intellicat does), matches a title printed at the head of the paper:
token overlap of at least 0.54. A cited work rarely passes: its title is not printed there.
PaperQA's metadata DOI, found from the paper's own title, may match its title anywhere in the
first two chunks, as in a reprint whose first page opens with the end of the previous article.
The first candidate that passes is taken, unless the metadata DOI passes too under a different
title: the paper is then a commentary or reply naming the work it discusses at its head, and the
metadata DOI is its own. If none passes, the paper has no record and gets no note. The outcome is
kept: a DOI like any record, for `INTELLICAT_CACHE_DAYS`; "no record" for
`INTELLICAT_NO_RECORD_RETRY_HOURS` (default 48), after which the paper is looked up again if it
comes up. A check that could not be made (a service unreachable) is not kept; Intellicat's answer
to it is reused when it is made again.

**Freshness: a record is used as a current input for at most 30 days after it was fetched.**
Intellicat's terms license a returned record for use as a current input to an autonomous or
runtime workflow for 30 days from retrieval; after that, a fresh record must be fetched before it
is used again. Every cached dossier carries the time it was fetched, and is reused only within
`INTELLICAT_CACHE_DAYS` of it (default and maximum 30; lower it to refresh sooner; `0` writes
nothing to disk, and records are read live once per answer), then fetched again. A dossier is also rebuilt once any response has come from a data version other than the
one it was built from. The notes are made per question from these dossiers and taken off again
once the answer is made; when the answer context is built, the notes are made afresh on the
evidence's own copies of the papers. Nothing is written into PaperQA's paper index.

Keeping records is a different matter from using them: the 30 days are not a deletion
requirement. Answers, sessions with their `context.intellicat` records, and logs may be kept as
records of what was answered, with the retrieval date each record carries. PaperQA's agent does
keep them: it saves every finished session, summaries and records included, in its answers index
(`~/.pqa/indexes/answers`). PaperQA does not feed past answers back to the models on its own; if
you do (for example by searching `--index answers` and passing the result into a new question),
records older than 30 days in them must not be used as a current input.

OpenAlex reference lists are not Intellicat records, but expire on the same schedule.

**Requests and failure.** Batch requests are paced at 50 a second, at most 50 at once, within
the API's limits per key (`INTELLICAT_MAX_RPS`, `INTELLICAT_MAX_CONCURRENT`). As the API asks of
clients, a request turned away with `429` or `503` (nothing processed or billed) is sent again
after `Retry-After` plus a little jitter, and one that times out after 30 s is sent again, up to
five attempts. If Intellicat still cannot be used, is slower than `INTELLICAT_LOOKUP_TIMEOUT` or
`INTELLICAT_BRIEF_TIMEOUT`, or answers with something unusable, the papers concerned keep their
plain citations and the answer comes without a brief; PaperQA is not interrupted. A lookup past
its time limit finishes in the background and is cached, so the next pass has it; one that
failed is made again next time.

## Limitations

- The walk sees at most 100 flagged references per work (the API's list limit), and goes two
  steps back.
- A paper is matched to Intellicat only by a DOI from its file name, its first two chunks or
  PaperQA's metadata, and only if the title matches (see "Which paper is which"). Papers without
  one, or whose title is not in their first chunks, get no notes.
- The notes reach the models; they do not change which papers PaperQA retrieves or how it ranks
  evidence. The agent's model sees them through the evidence summaries.
- The answer model sees at most `answer.answer_max_sources` pieces of evidence (5 by default),
  the highest-scoring; raise it to let more through.
- The summary guidance is written for PaperQA's default JSON summaries. With
  `prompts.use_json=False` the summary model still sees the notes, with only the answer model's
  guidance; with `answer.evidence_skip_summary=True` there are no summaries, and only the answer
  model reads the notes.
- PaperQA removes parenthetical citations containing a year from evidence summaries
  (`strip_citations`). The summary guidance asks for work labels without parentheses, but a
  model that writes "(Doe et al., 2006)" anyway loses that label from its summary.
- The field brief is computed over the papers PaperQA retrieved for the question, so it describes
  the evidence at hand, not the whole literature.

## Development

```bash
uv sync  # installs every workspace package, this one included
uv run pytest packages/paper-qa-intellicat
```

The tests use synthetic records only and make no network calls; HTTP behavior (failures,
malformed responses, what is sent) is tested through `httpx.MockTransport`.

## PDF parsing

This package parses no PDFs and depends on no PDF library: papers are parsed and indexed exactly
as PaperQA would without it, with whichever parser it is configured with.

## License

Apache License 2.0, like PaperQA. Copyright 2026 Edison Scientific, Inc. See [LICENSE](LICENSE).

Developed by [Intellicat](https://intellicat.ai). The package is open source; the Intellicat
Runtime API it calls, and the data it returns, are licensed separately and need an Intellicat
API key.
