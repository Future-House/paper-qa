"""PaperQA settings with Intellicat: prompts, the evidence-time callback and the field brief.

`intellicat_settings()` returns PaperQA settings that look up each paper's Intellicat record
when evidence is gathered (an agent callback that appends a note to the paper's citation, see
annotate.py), tell both models what the notes mean, and put the field brief in front of the
answer context. The callback and the brief are Python objects, which PaperQA cannot load from a
settings file: use the Python API, `paperqa-intellicat ask` or `paperqa-intellicat pqa`.
"""

from __future__ import annotations

import logging
from typing import Any

from paperqa.prompts import (
    default_system_prompt,
    env_system_prompt,
    summary_json_system_prompt,
)
from paperqa.settings import Settings

from .annotate import annotate_state, clear_state
from .brief import is_intellicat_serializer, make_context_serializer
from .config import get_config
from .strands import Grouping

logger = logging.getLogger(__name__)

CALLBACK_EVENT = (
    "gather_evidence_initialized"  # notes go on before evidence is gathered
)
CLEAR_EVENT = "gen_answer_completed"  # and come off once the answer is made

# NOTE: these strings are str.format templates in PaperQA: no single braces.
# Every rule applies only when Intellicat has something to report (a note or the brief): on a
# clean literature the answer should read as PaperQA's own. Style rules: direct phrasing, each
# caveat stated once, no contrastive hedges ("X, not Y"); the models copy the prompts' phrasing.
STYLE = (
    " State public records (a retraction, an expression of concern) and what a paper cites as"
    " plain facts. Intellicat assessments and automated screens are probabilistic: write them"
    " directly ('assessed as possible image falsification', 'screened for paper-mill text'),"
    " with no further disclaimer. Explain a term or a caveat once, where it first matters, and"
    " do not repeat it. Never write contrastive hedges such as 'X, not Y' or 'A rather than B'."
    " The notes describe papers: do not characterize authors or institutions."
)

SUMMARY_ADDENDUM = (
    "\n\nThe rest of these instructions is only for an excerpt whose citation ends with a note"
    " marked ⟦Intellicat: …⟧; most excerpts have none, and then the summary never mentions"
    " Intellicat or the absence of a note. The note is not part of the paper: it is credibility"
    " information from Intellicat, an independent research-integrity service, about this paper"
    " and the works it cites."
    " If the note says this paper itself is retracted or flagged, say so first: its own results"
    " are then in question."
    " If the excerpt states a cause or mechanism (a target, a pathway, a molecular species) and"
    " the note ties the work it comes from to flagged work, say so in the summary: name the work,"
    " its status and the stated ground, and how this paper reaches it, precisely: a work it cites"
    " itself ('cites Doe et al. 2006, retracted in 2024 for image manipulation'), or a work"
    " further back ('its premise traces back, through the reviews it cites, to Doe et al. 2006,"
    " retracted in 2024'). Do not say a paper cites a work it only reaches further back."
    " If the excerpt reports an effect, give its size as reported: the numbers, the comparator"
    " and the duration."
    + STYLE
    + " The note must not change `relevance_score`, which is about relevance to the question"
    " only. Write work labels, dates and statuses without parentheses (Doe et al. 2006, retracted"
    " in 2024), never as (Doe et al., 2006) or (retracted 2024): parenthetical citations are"
    " removed from summaries."
)

SYSTEM_ADDENDUM = (
    " Some sources' citations may end with an Intellicat note (⟦Intellicat: …⟧): credibility"
    " information about the source and the works it builds on. The context may also open with"
    " an ⟦Intellicat field brief⟧, which groups the sources by the strands of discredited work"
    " they build on and says what each strand's leading works are about. If neither appears,"
    " answer as you normally would; the rest of these instructions does not apply. If they"
    " appear, use them to judge the question as cause and effect."
    " (1) Mechanism: identify the cause or mechanism the claimed effect depends on, and the works"
    " it comes from. If the notes and the brief show that it rests on retracted or flagged work,"
    " and the context holds no independent support for it, say plainly that the mechanistic"
    " basis is unsupported. If it has independent support, say that instead."
    " (2) Effect: judge the reported effects against that basis. Without a sound mechanism a"
    " substantial effect is unlikely. Where a large effect is reported anyway, say that the"
    " applied work inherits the problem and name where it enters; where the effect is small, say"
    " it is small and give its size; where the work never reached controlled human trials, say"
    " so."
    " A study designed on a mechanism does not support that mechanism: do not call its results"
    " independent of the rationale it was built on, and do not soften an unsupported basis"
    " with words such as 'unresolved' or 'remains unclear'."
    " (3) Open the answer with one sentence that states this verdict as a chain: the mechanism,"
    " what it rests on, and what follows for the effect ('The proposed mechanism, Y, rests on"
    " retracted work, so the claimed benefit lacks a mechanistic basis; the one controlled"
    " trial found a small effect'). Then give the evidence. Mention a source's own clean record"
    " at most once."
    " Be precise about how a source reaches flagged work: what it cites itself, or what lies"
    " further back, through the reviews or other works it cites. Only sources that share a"
    " strand of discredited work count as one line of evidence."
    + STYLE
    + " Intellicat information (the notes and the brief) has its own citation key, given in the"
    " context: cite it with that key, and cite a paper's key only for what the paper reports."
)


AGENT_ADDENDUM = (
    " Evidence may mention Intellicat notes: credibility information from Intellicat, an"
    " independent research-integrity service, about a source and the works it builds on. Keep"
    " Intellicat out of your search queries and evidence questions: the notes come with the"
    " evidence. If no evidence carries a note, search and answer as you normally would. If"
    " some does:"
    " sources that build on the same strand of retracted or flagged works are one line of"
    " evidence, and reviews gather a field's claims and pass them on, so a source that reaches"
    " discredited work through several reviews takes its premise from the field at large."
    " While gathering evidence: (1) identify the cause or mechanism the claimed effect depends"
    " on, and where it comes from; (2) notice when the evidence for it traces back to the same"
    " flagged works, and search for evidence that does not, such as other groups or methods,"
    " replications and human data; (3) gather the reported effect sizes, above all from"
    " controlled human trials. Before answering, decide whether the mechanism stands without the"
    " flagged lineage."
)


# Fields PaperQA leaves out of `model_dump()`; they are carried over by hand when settings are
# rebuilt from a dump, so a user's parser, callbacks or serializer are never lost.
_EXCLUDED = (
    ("parsing", "parse_pdf"),
    ("parsing", "configure_pdf_parser"),
    ("agent", "index", "files_filter"),
    ("agent", "callbacks"),
    ("custom_context_serializer",),
)


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """`base` updated with `extra`, nested dicts merged rather than replaced."""
    out = dict(base)
    for key, value in extra.items():
        out[key] = (
            _merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else value
        )
    return out


def _given(overrides: dict[str, Any], path: tuple[str, ...]) -> bool:
    node: Any = overrides
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def with_overrides(base: Settings, overrides: dict[str, Any]) -> Settings:
    """`base` with nested `overrides` (e.g. {"parsing": {"multimodal": False}}) merged in.

    Unlike `Settings(**overrides)`, sections are merged, not replaced, and the fields PaperQA
    does not dump (the PDF parser, callbacks, a custom serializer) are kept unless overridden.
    """
    if not overrides:
        return base
    data = _merge(base.model_dump(), overrides)
    for path in _EXCLUDED:
        if _given(overrides, path):
            continue
        node, src = data, base
        for key in path[:-1]:
            node, src = node.setdefault(key, {}), getattr(src, key)
        value = getattr(src, path[-1])
        if value is not None:
            node[path[-1]] = value
    return Settings(**data)


def _add(prompt: str | None, addendum: str, default: str) -> str:
    """The prompt with the addendum appended once (to the default when there is none)."""
    text = default if prompt is None else prompt
    return text if text.endswith(addendum) else text + addendum


def intellicat_settings(
    base: Settings | None = None,
    grouping: Grouping | str | None = None,
    **overrides: Any,
) -> Settings:
    """`base` (default settings if None) with Intellicat records, prompts and field brief.

    Everything else in `base` is kept: its own prompts (the Intellicat guidance is appended to
    them), its callbacks (ours are added), and any context serializer of its own (the brief is
    put in front of what it produces). `overrides` are PaperQA settings, merged section by
    section, e.g. `parsing={"multimodal": False}`.

    `grouping` decides how the field brief groups discredited works into strands: a
    `Grouping`, a registered name ("lineage", "modularity"), or None for the default.

    Nothing is written into the papers' text or PaperQA's index: records are looked up when a
    question is asked. Without INTELLICAT_API_KEY nothing is added.
    """
    base = with_overrides(base or Settings(), overrides)
    if not get_config().active:
        logger.warning(
            "INTELLICAT_API_KEY is not set; settings left without Intellicat."
        )
        return base
    prompts = base.prompts.model_copy(
        update={
            "summary_json_system": _add(
                base.prompts.summary_json_system,
                SUMMARY_ADDENDUM,
                summary_json_system_prompt,
            ),
            "system": _add(base.prompts.system, SYSTEM_ADDENDUM, default_system_prompt),
        }
    )
    callbacks = {k: list(v) for k, v in base.agent.callbacks.items()}
    for event, callback in (
        (CALLBACK_EVENT, annotate_state),
        (CLEAR_EVENT, clear_state),
    ):
        if callback not in callbacks.setdefault(event, []):
            callbacks[event].append(callback)
    agent = base.agent.model_copy(
        update={
            "agent_system_prompt": _add(
                base.agent.agent_system_prompt, AGENT_ADDENDUM, env_system_prompt
            ),
            "callbacks": callbacks,
        }
    )
    own = base.custom_context_serializer
    serializer = (
        own
        if is_intellicat_serializer(own)
        else make_context_serializer(grouping, inner=own)
    )
    return base.model_copy(
        update={
            "prompts": prompts,
            "agent": agent,
            "custom_context_serializer": serializer,
        }
    )
