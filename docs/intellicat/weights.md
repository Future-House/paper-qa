# Intellicat × PaperQA: weights, thresholds and cutoffs

Developed by [Intellicat](https://intellicat.ai) for PaperQA; the package is Apache-2.0, like PaperQA
(`packages/paper-qa-intellicat`).

Everything the integration says about a paper or a field is computed on the client, from the
per-work records of the Intellicat Runtime API, with a small set of named constants. This document
lists them, explains what each one does and what moves when it changes, and describes how to set
them to your own taste. It also answers the question we are most often asked: what cutoff do we
recommend?

The values shipped with the package are Intellicat's defaults: a reasonable starting point for
general literature search. A deployment with a different idea of "contaminated" (stricter for
clinical guidance, looser for exploratory search) should adjust them, following section 4.

## 1. The recommended cutoff

There are three different questions behind "what cutoff?", and they have different answers.

**Should a paper be excluded from the evidence?** By default, no: qualify it, do not drop it. A
flagged paper is often still the best evidence on its question, and an answer that silently drops
it is harder to check than one that says why it is weak. That is what the package does: notes and
prompts tell the model to name the concern next to the claim. If a deployment must exclude, we
recommend excluding only papers discredited by **their own public record**:

- retracted (`status == "retracted"`), or
- carrying a public notice whose stated reasons are misconduct with data or images, or concerns
  about the data (`severity.notice_class` returns `misconduct_data` or `data_concern`).

Papers flagged only by an Intellicat assessment or an automated screen should be qualified, not
excluded: an assessment is evidence, not a verdict.

**Which papers count as a concern at all?** Intellicat's own ratings, which the package takes
from the record's Credibility Index (CCI) and indices unchanged:

| Rating | Rule | Use |
|---|---|---|
| retracted | `is_retracted` | concern; candidate for exclusion |
| flagged | CCI below 50 | concern: name the ground |
| caution | CCI 50–89, or ToPI/DORI at or above 0.05 | mention when the claim leans on it |
| least concern | CCI 90–99 | no note |
| no flags | CCI 100 | no note |

These mirror how Intellicat itself rates works; change them only if Intellicat changes its ratings.

**When is a paper's evidence compromised by what it builds on?** There is no per-paper cutoff on
inherited concern, by design. Inherited concern bears on what a paper takes from earlier work (its
rationale, background or mechanism), not on what it measured itself, so it qualifies a claim and
never excludes a paper. Two thresholds do apply:

- a paper **builds on** a strand when it cites one of its works directly, or inherits at least
  `MIN_STRAND_CONCERN` (0.05) from it;
- a literature is **contaminated** or **heavily contaminated** above the band edges in section
  3.5. These are the cutoffs to tune if you want the brief to speak up sooner or later.

## 2. How the numbers fit together

```text
each work's API record
  ├─► status (CCI bands)                                   dossier.py
  └─► severity = concern × kind                            severity.py
each paper: walk its citations two steps back
  └─► inherited, per discredited work it reaches           dossier.py
      (reviews relay at INTELLICAT_REVIEW_RELAY)
the sources of one answer
  └─► strands ─► contamination, band, profile              field.py
      └─► the brief: what is shown, and how                brief.py
```

with, for each discredited work w reached at depth d by `paths` citation paths,
`inherited_w = 1 − Π (1 − severity_w × DEPTH_WEIGHT[d]) ^ paths`.

Two consequences matter when tuning:

- **Severity and walk weights set the scale of contamination.** Raising any of them raises every
  field's contamination, so band edges calibrated before the change no longer mean the same thing.
  Recalibrate the edges (section 4) after changing anything in 3.1–3.3.
- **Dossiers store their computed severity and inherited concern.** After changing a weight in
  3.1–3.3, delete the cache directory (`INTELLICAT_CACHE_DIR`) so dossiers are rebuilt.

## 3. Inventory

Constants are module-level names in `paperqa_intellicat`; the module is given for each group.

### 3.1 Concern: how bad a work's record is (`severity.py`)

| Name | Value | Meaning | Raising it |
|---|---|---|---|
| retraction | 1.0 | A retracted work's concern | (fixed: the maximum) |
| `NON_RETRACTED_SCALE` | 0.5 | Other works: `0.5 × (100 − CCI) / 100` | makes non-retracted flagged works weigh closer to retractions |
| `UNSCORED_CONCERN` | 0.25 | A concern without a CCI in hand | counts unscored works more |

### 3.2 Kind: whether a problem contaminates work built on it (`severity.py`)

Severity is concern times the gravest kind among a work's findings.

**Public notices** (`grade == "documented"`): the gravest class among the stated reasons, times
the notice type.

| `CLASS_WEIGHT` | Value | | `RECORD_FACTOR` | Value |
|---|---|---|---|---|
| misconduct with data or images | 1.0 | | retraction | 1.0 |
| concerns about the data | 0.8 | | expression of concern | 0.7 |
| honest error | 0.4 | | correction | 0.5 |
| duplicated text or publication | 0.3 | | other notice types | 0.5 |
| administrative only | 0.1 | | | |

A notice that states no reasons counts as `UNSTATED_REASON_WEIGHT` (0.8). Reasons are classed by
`REASON_CLASSES` (substrings of Retraction Watch reasons).

**Assessments and screens**: the finding's CAVEAT mode (`MODE_WEIGHT`), or without a mode its
code (`CODE_WEIGHT`, unknown codes `UNKNOWN_CODE_WEIGHT` = 0.5), times its grade
(`GRADE_FACTOR`: assessed 1.0, detected 0.6).

| `MODE_WEIGHT` | Value |
|---|---|
| falsification, data misconduct, paper-mill production, systematically generated content, compromised peer review | 1.0 |
| flawed execution, statistical malpractice | 0.5 |
| text plagiarism, citation manipulation, undisclosed conflict of interest | 0.2 |
| premise findings (`PREMISE_MODES`) | 0: reported, never passed on |

Lowering a kind makes that problem pass less onto work citing it; it does not change how the
flagged work's own note reads.

### 3.3 The citation walk (`dossier.py`, `severity.py`)

| Name | Value | Meaning | Raising it |
|---|---|---|---|
| `DEPTH_WEIGHT[1]` | 0.10 | What one direct citation of a discredited work passes on, per unit of severity | direct citations count more against a paper |
| `DEPTH_WEIGHT[2]` | 0.015 | The same for a work two citation steps back | the wider literature counts more; the main lever on how "field-like" contamination is |
| `INTELLICAT_REVIEW_RELAY` | 1.0 | How much a review passes on of what it cites (environment variable) | 1.0 treats reviews as the field's aggregation points; 0.75 or 0.5 discounts review-heavy literatures |
| `REVIEW_SIMILARITY_ABOVE` | 0.98 | `review_similarity` above which a work is treated as a review | lowering it treats more works as reviews (they relay, and only their own public record discredits them) |
| depth | 2 | Citation steps walked | not a constant: a third step multiplies requests and mostly adds background |

`inherited = 1 − Π (1 − severity × DEPTH_WEIGHT[depth])^paths`: every citation path is an
independent chance that the problem reaches the paper. The ratio of the two depth weights decides
how much a paper's own citations matter against the literature behind them.

### 3.4 Strands (`field.py`)

| Name | Value | Meaning | Raising it |
|---|---|---|---|
| `MIN_UPTAKE_SHARE` | 0.015 | A discredited work joins a strand only if this share of the sources (and at least 2) build on it | fewer, larger strands; one-off citations ignored |
| `MIN_STRAND_CONCERN` | 0.05 | A source builds on a strand if it cites a strand work, or inherits at least this much from it | fewer sources counted as dependent on a strand |
| `ASSESSED_DISCOUNT` | 0.25 | Concern from works with only an assessment, relative to a public notice | assessments count closer to public records in contamination |
| `TOP_STRANDS` | 3 | Strands whose mass makes up contamination | contamination counts more of the diffuse tail |

### 3.5 Bands and profiles (`field.py`)

Contamination is the mean concern per source inherited from the `TOP_STRANDS` largest strands.
The band edges depend on how dossiers were built, because full reference lists reach more:

| `Thresholds` | contaminated | heavily contaminated | focal share |
|---|---|---|---|
| `FLAGGED_ONLY` (Intellicat's flagged lists) | 0.010 | 0.06 | 0.18 |
| `FULL_REFERENCES` (`INTELLICAT_OPENALEX_REFERENCES=1`) | 0.015 | 0.08 | 0.20 |

The **profile** says how contamination is organized: _focal_ when the top strands carry at least
the focal share of everything inherited (and the band is at least contaminated); _systemic_ when at
least `SYSTEMIC_MIN_PAPERS` (3) of the sources, and at least `SYSTEMIC_OWN_SHARE` (15%) of them,
carry fabrication-type findings of their own; otherwise _diffuse_ or _none_.

### 3.6 What the brief shows (`brief.py`)

| Name | Value | Meaning |
|---|---|---|
| `MAX_STRANDS` | 3 | Strands listed |
| `MIN_SHARE` | 0.03 | Strands carrying less of the inherited concern are not listed |
| `MOST` | 0.5 | "Most of what X inherits comes from this strand" from this share |

These change what the model is told, not any measure.

## 4. Setting them to taste

The band edges are the part most deployments will want to own. A procedure:

1. **Decide what the bands should mean for you.** For example: "contaminated" should fire on
   literatures where a body of work your field already considers unreliable is still being built
   on, and stay quiet on everyday literatures.
2. **Assemble reference sets of DOIs.** A few literatures you consider sound (controls) and a few
   you consider compromised, 30–50 papers each, drawn the way your users' evidence is drawn (for
   example, the papers your PaperQA index returns for typical questions in that area).
3. **Measure them** with the mode you deploy (OpenAlex lists on or off), and also on random samples
   of the size of an answer's evidence (10–15 sources):

   ```python
   import asyncio, random
   from paperqa_intellicat.field import field_of

   async def measure(dois: list[str], samples: int = 50, size: int = 15):
       whole = await field_of(dois)
       parts = [await field_of(random.sample(dois, size)) for _ in range(samples)]
       return whole.contamination, sorted(p.contamination for p in parts)

   controls = {name: asyncio.run(measure(dois)) for name, dois in control_sets.items()}
   problems = {name: asyncio.run(measure(dois)) for name, dois in problem_sets.items()}
   ```

   Dossiers are cached, so the samples cost requests only for the first pass over each paper
   (roughly three rounds of requests per new paper, more with OpenAlex on).
4. **Place the edges.** Put `contaminated` between the controls' 90th percentile and the
   compromised literatures' 10th percentile on samples; put `heavily contaminated` where you would
   want the brief to tell the model to treat even unflagged sources with suspicion. Set the focal
   share from the compromised literatures whose problem you know to sit in a few works.
5. **Recheck after changing any weight in 3.1–3.3**, with the cache cleared: they change the scale.

To use your values, set them before the first answer:

```python
from paperqa_intellicat import field, severity

field.FLAGGED_ONLY = field.Thresholds(
    heavily_contaminated=0.05, contaminated=0.008, focal_share=0.18
)
severity.MODE_WEIGHT["caveat:StatisticalMalpractice"] = 0.7  # then clear the cache
```

`INTELLICAT_REVIEW_RELAY` is the one weight exposed as an environment variable, because it is the
one most often worth changing per field: in literatures carried by reviews, a relay of 0.75 keeps
a few widely cited reviews from dominating contamination.
