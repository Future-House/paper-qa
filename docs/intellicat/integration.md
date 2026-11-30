# Intellicat × PaperQA: integration design

The workspace package `packages/paper-qa-intellicat` adds [Intellicat](https://intellicat.ai)
credibility records to PaperQA, with no change to PaperQA's core. Its README covers installation,
usage, configuration and the method in detail. This note records the design decisions: which of
PaperQA's extension points the integration uses and why, and how it uses the Intellicat Runtime
API.

## 1. What it adds

PaperQA's models get, alongside the evidence:

1. **Notes on citations**: whether a source is retracted or flagged and on what grounds, which
   flagged works it cites, and which discredited works its evidence leads back to (up to two
   citation steps). They are looked up when evidence is gathered and added to the paper's
   citation, which PaperQA shows to the summary and answer models; the papers' text and the index
   are untouched.
2. **A field brief at answer time**: how contaminated the literature behind the answer is, which
   strands of linked discredited work the sources build on, which sources share a strand (one line
   of evidence, not several), and which stand outside every strand.
3. **Prompts** for the summary, answer and agent models that explain the notes and the brief,
   have the answer judge the claimed effect against the mechanism it depends on, and (for the
   agent) direct it to look for evidence independent of the strands. They apply only when a note
   or the brief is present: a clean paper gets no note unless it inherits at least what citing
   one clearly discredited work passes on, and a field at background level gets no brief, so on a
   clean literature the answer reads as PaperQA's own.
4. **Records as data** for applications: each piece of evidence in the answer session carries its
   paper's record as `Context.intellicat`.

## 2. Extension points used, and why

### 2.1 How PaperQA handles external metadata today

- **Metadata clients** (`src/paperqa/clients/`): `MetadataProvider`s resolve a DOI or title into
  `DocDetails`; `MetadataPostProcessor`s add fields to the merged result (JUFO journal quality,
  the Retraction Watch CSV). Each works on one document at a time, with no knowledge of the others.
- **Only one route into prompts:** `DocDetails.formatted_citation`, a hard-coded property (used
  in evidence summarization, answer generation and the agent's search display). Retracted works get
  `**RETRACTED ARTICLE**`; everything else gets a citation-count and journal-tier sentence.
- **Ranking:** none. Contexts are ranked by the LLM's relevance score only.
- **Configuration gap:** clients reach the metadata lookup only through `Docs.aadd(clients=...)`.
  The agent's index builder (`agents/search.py`) passes none, so agent users cannot enable any
  non-default client (ours, OpenAlex, Unpaywall or the retraction check).

### 2.2 Why not a metadata client

A `MetadataPostProcessor` was the first design. It fits PaperQA's conventions, but it cannot
deliver what matters here without core changes:

- it can only set fields on one document, and `formatted_citation` cannot carry them into prompts;
- it cannot see the other sources of an answer, so it cannot say which of them share a line of
  evidence;
- it cannot be enabled in agent mode (2.1);
- it runs when a paper is indexed, so its result would be stored in the index and outlive the 30
  days a record may be used for (section 3).

An earlier version wrapped the PDF parser and wrote the notes into the papers' text. That reached
the models, but stored the notes in the index (so they had to be expired there), changed what was
embedded and retrieved, and let the answer cite a note as if it were the paper's own text. The
integration now uses these extension points, at question time:

| Extension point | Used for |
|---|---|
| `agent.callbacks["gather_evidence_initialized"]` | Before evidence is gathered, each paper in the session is identified (section 3.1) and a note is added to its citation (`Doc.citation`), which PaperQA puts into the summary prompt. Old notes are taken off first; one pass per collection is in flight, and concurrent callers join it (unless its notes were cleared since it started). `annotated(docs)` does the same for a `Docs` collection queried directly |
| `agent.callbacks["gen_answer_completed"]` | Takes every note off the collection once the answer is made, so no note outlives its question. `annotated(docs)` does this on leaving, also on error |
| `prompts.summary_json_system`, `prompts.system` | Explain the notes and the brief to the summary and answer models |
| `agent.agent_system_prompt` | Field-level guidance for the agent |
| `custom_context_serializer` | Puts fresh notes on the evidence's own copies of the papers (PaperQA copies each paper into its evidence and, for a paper with metadata, rebuilds the copy's citation), so the answer model reads each note next to the evidence it qualifies. Puts the field brief in front of PaperQA's own answer context. Once the context is built, it takes the notes off the citations again (so the reference list shows plain citations), attaches each record to its evidence as `Context.intellicat` (`Context` allows extra fields), and adds Intellicat as a source of its own: a context with its own key, which the notes and the brief are cited by, listed in the references with the data version and retrieval date |

The callbacks and the serializer are Python objects, which PaperQA cannot load from a settings
file, so users select the integration through the Python API (`intellicat_settings`), or on the
command line with `paperqa-intellicat ask`, which runs PaperQA's own `agent_query` with the full
settings, or with `paperqa-intellicat pqa`, PaperQA's own command line (same commands and flags)
with the Intellicat layer added. Plain `pqa` cannot load it, since a settings file can name a PDF
parser but not these hooks. Papers are parsed and indexed exactly as without the package, so the same
index serves questions with and without it.

Other PaperQA extensions follow the same pattern: separate workspace packages (`paper-qa-pymupdf`,
`-pypdf`, `-docling`, `-nemotron`) that plug in through settings, know nothing of each other, and,
where needed, call their own remote service.

### 2.3 PDF parsing and licensing

The package parses no PDFs and depends on no PDF library; choosing, and licensing, a parser stays
with PaperQA and its users. The package is Apache-2.0, like PaperQA.

## 3. Use of the Intellicat Runtime API

- **Endpoint:** `POST /api/v1/score/batch` with `metadata: true` (50 identifiers per request),
  authenticated with `X-API-Key`. Nothing else is called.
- **Read from each evidence record:** identity and display fields (DOI, title, date, first and
  last author names for labels only, venue); `cci`, `nri`, `topi`, `dori`, `is_retracted`,
  `retraction_date`, `retraction_notice_doi`, `review_similarity`; from the `integrity` facet, each
  finding's `code`, `grade`, `label`, CAVEAT `mode` and public `record` (type, date, stated
  reasons), `flagged_references` and `data_version`.
- **How severity is graded** (concern × kind): CAVEAT modes and grades for assessments and
  screens; stated reasons (Retraction Watch classes) and notice type for public notices; premise
  findings reported but not passed on. Reviews (`review_similarity` above 0.98) relay what they
  cite in full: they are where a source takes its premise from the field, and the notes and brief
  name them. A review is discredited only by its own public record (a retracted review is), not by
  assessments. A paper flagged for what it cites alone (no finding of its own) is told apart by
  its CCI: Intellicat damps a paper's network risk by how far away it first meets discredited
  work, so a CCI below 50 means it cites such work directly, and 50 or above that it belongs to a
  strand of it, reached through the works it cites. The weights and thresholds, and how to set
  them to taste, are in `weights.md`.
- **Requests:** about three rounds per paper not yet cached (identifying it, the paper, then
  each citation step), paced on the client side within the API's limits per key (50 batch
  requests a second, at most 50 at once, configurable). As the API documents, `429` and `503`
  (nothing processed or billed) are repeated after `Retry-After` plus jitter, and a request that
  times out (30 s) is repeated, up to five attempts; anything else is logged with its HTTP status.
- **Failure:** without a key the package is inactive and `intellicat_settings` adds nothing. If
  the API cannot be used, is slow (a time limit per paper and per answer) or answers with
  something unusable, the papers concerned keep their plain citations and the answer comes
  without a brief. PaperQA is not interrupted, and the next question tries again. These paths are
  tested through `httpx.MockTransport`.
- **Freshness, within Intellicat's terms:** a returned record may be used as a current input for 30
  days from retrieval; after that it must be fetched again before it is used again. Retention is
  not limited (records in sessions, logs and reports may be kept, with their retrieval date).
  Dossiers (one JSON file per paper, schema-versioned, with the time they were fetched) are reused
  only within `INTELLICAT_CACHE_DAYS` (default and maximum 30), and rebuilt sooner once any
  response comes from another data version than theirs (the version last served is kept with the
  cache). Notes are made from them per question, put on the evidence afresh at answer time, and
  never stored. A registry from file MD5 to what the paper was identified as (its DOI, or "no
  record"; identifiers only) expires on the same schedule. "No record", for a paper or a DOI, is
  asked again once `INTELLICAT_NO_RECORD_RETRY_HOURS` (default 48) have passed, if the paper comes
  up again. With `INTELLICAT_CACHE_DAYS=0` nothing goes to disk: records are read live once per
  answer, held in memory until the answer is made, and only what a paper was identified as
  outlives it, so the answer is about the same paper as its evidence. Files are created readable by their owner only.

### 3.1 Which paper is which

A paper's text is full of DOIs, mostly of the works it cites; taking the first one Intellicat knows
would give a clean paper the record of a retracted work it cites. PaperQA's chunks keep no page
layout, so candidates are tried in order: first where a paper names itself (file name, head of the
first page, a running header or footer, i.e. a DOI repeated across chunks), then any other DOI in
the first two chunks (where a DOI printed at the foot of the first page lands), and PaperQA's
metadata DOI last (its title lookup can match a same-titled record, such as a conference abstract).
A candidate Intellicat knows is accepted only if the work's title, from one OpenAlex singleton
request (else from Intellicat's record), matches a title printed at the head of the paper (for the
metadata DOI, anywhere in the first two chunks, as in a reprint): token overlap (Jaccard) of at
least 0.54. The first candidate that passes is taken, unless the metadata DOI passes too under a
different title: then the paper is a commentary or reply naming the work it discusses at its head,
and the metadata DOI is its own. Otherwise the paper has no record and no note. A check that could
not be made is not kept, and Intellicat's answer to it is reused when it is made again; OpenAlex
title lookups are paced and repeated after a rate limit.

### 3.2 Optional: full reference lists from OpenAlex

Intellicat lists only a work's flagged references, so a walk over them alone cannot pass through a
clean intermediate (a paper cites a clean review, which cites a retracted study). With
`INTELLICAT_OPENALEX_REFERENCES=1`, the walk starts from the paper's full OpenAlex reference list.
OpenAlex supplies citation links only, in at most 3 requests per paper and 6 per answer, using
PaperQA's own `OPENALEX_API_KEY` and `OPENALEX_MAILTO`, and kept on disk once looked up: in full,
or, for a single paper, as far as its budget goes (its first 200 or so references). A list cut
short by a failed request, or by an answer's shared budget, is used for the rest of the process
and looked up again by the next one.
Every work is still judged by Intellicat.
Band thresholds differ between the two modes, since full lists reach more.

## 4. Data handling

- No author data is used: works are grouped by the citations between them, and names only label
  works.
- Only identifiers leave the machine. To Intellicat, DOIs: to identify a paper, the candidate DOIs of section 3.1 (up to
  20); the DOIs its citation walk visits; and at answer time, the DOIs of the papers behind the
  evidence. To OpenAlex: one singleton title request per candidate Intellicat knows, while
  identifying a paper; with the reference-list option on, DOIs and OpenAlex ids. PaperQA's
  OpenAlex key, if set, goes as a query parameter and is kept out of httpx's log lines. No paper
  text, question or answer is sent.
- Tests use synthetic records only and cannot reach a real service (the base URLs point to
  `.invalid` hosts); no real score data is committed.
