"""How strongly a work's own findings discredit it, and how to say why.

Severity is what a work passes on to the works that cite it. It is the product of two parts:

- **concern**: how bad the work's record is overall. A retraction counts in full; otherwise the
  distance of its CCI from 100, at half weight (Intellicat weighs a retraction twice the lowest CCI).
- **kind**: whether its problem is the kind that contaminates other work. Results that may have
  been made up or doctored count in full; honest error, flawed execution or statistics less;
  text plagiarism, citation games or undisclosed interests hardly at all. Findings about a
  work's premise (homeopathy, physically implausible claims) are a different problem: they are
  reported, but not propagated.

For an assessment or screen, the kind comes from its CAVEAT unreliability mode (or, without one,
its finding code). For a public notice, it comes from the notice's stated reasons, classed the
way Retraction Watch reasons are commonly grouped: misconduct with data or images, other
misconduct (duplicated text or publication), concerns about the data, honest error, or none of
these (administrative reasons).
"""

from __future__ import annotations

from typing import Any

# --- public notices: Retraction Watch reasons ----------------------------------------------------

# Class of a stated reason, first match wins. Lowercase substrings of Retraction Watch reasons.
REASON_CLASSES: list[tuple[str, tuple[str, ...]]] = [
    (
        "misconduct_data",
        (
            "falsification",
            "fabrication",
            "manipulation of",
            "duplication of data",
            "duplication of/in image",
            "duplication of image",
            "plagiarism of data",
            "plagiarism of image",
            "paper mill",
            "hoax",
            "euphemisms for misconduct",
            "misconduct",
            "fake peer review",
            "randomly generated",
        ),
    ),
    (
        "data_concern",
        (
            "concerns/issues about data",
            "concerns/issues about image",
            "concerns/issues about results",
            "concerns/issues about methods",
            "unreliable",
            "not reproducible",
            "original data and/or images not provided",
        ),
    ),
    ("honest_error", ("error in", "contamination of", "sabotage of")),
    (
        "misconduct_other",
        (
            "duplication of/in article",
            "duplication of article",
            "duplication of text",
            "euphemisms for duplication",
            "plagiarism",
        ),
    ),
]
CLASS_WEIGHT = {
    "misconduct_data": 1.0,
    "data_concern": 0.8,
    "honest_error": 0.4,
    "misconduct_other": 0.3,
    "none": 0.1,  # only administrative reasons: copyright, authorship, legal, ...
}
CLASS_WORDS = {
    "misconduct_data": "misconduct with data or images",
    "data_concern": "concerns about the data",
    "honest_error": "error",
    "misconduct_other": "duplicated text or publication",
}
UNSTATED_REASON_WEIGHT = 0.8  # a notice that states no reasons
RECORD_FACTOR = {"retraction": 1.0, "expression_of_concern": 0.7, "correction": 0.5}
# Reasons that say nothing about the work (shown neither as grounds nor counted).
_NOISE = ("upgrade/update", "notice -", "date of", "retract and replace")

# --- assessments and screens: CAVEAT modes ------------------------------------------------------

MODE_WEIGHT = {
    # results may have been made up or doctored
    "caveat:Falsification": 1.0,
    "caveat:DataMisconduct": 1.0,
    "caveat:PapermillOperation": 1.0,
    "caveat:SystematicFraudulentProduction": 1.0,
    "caveat:CompromisedPeerReview": 1.0,
    # results unreliable, not necessarily dishonest
    "caveat:ExecutionLevelFailure": 0.5,
    "caveat:StatisticalMalpractice": 0.5,
    # misconduct that does not bear on the results
    "caveat:TextPlagiarism": 0.2,
    "caveat:CitationManipulation": 0.2,
    "caveat:UndisclosedConflictOfInterest": 0.2,
}
# A failed premise is not contamination: reported, not propagated.
PREMISE_MODES = {
    "caveat:PremiseLevelFailure",
    "caveat:AntiEvidenceMedicine",
    "caveat:HomeopathicPharmacology",
}
MODE_WORDS = {
    "caveat:Falsification": "possible falsification",
    "caveat:DataMisconduct": "data misconduct",
    "caveat:PapermillOperation": "paper-mill production",
    "caveat:SystematicFraudulentProduction": "systematically generated content",
    "caveat:CompromisedPeerReview": "compromised peer review",
    "caveat:ExecutionLevelFailure": "flawed execution",
    "caveat:StatisticalMalpractice": "statistical malpractice",
    "caveat:TextPlagiarism": "text plagiarism",
    "caveat:CitationManipulation": "citation manipulation",
    "caveat:UndisclosedConflictOfInterest": "undisclosed conflict of interest",
    "caveat:PremiseLevelFailure": "implausible premise",
    "caveat:AntiEvidenceMedicine": "practice contrary to the evidence",
    "caveat:HomeopathicPharmacology": "homeopathic premise",
}
# Findings without a CAVEAT mode, by code.
CODE_WEIGHT = {
    "data_misconduct": 1.0,
    "computer_generated_text": 1.0,
    "data_concern": 0.8,
    "data_reliability": 0.6,
    "tortured_phrases": 0.6,  # a paper-mill marker
    "problematic_cell_lines": 0.5,
    "problematic_antibodies": 0.5,
    "sequence_errors": 0.5,
    "manual_review": 0.5,
    "ethical_concern": 0.3,
}
UNKNOWN_CODE_WEIGHT = 0.5
GRADE_FACTOR = {"assessed": 1.0, "detected": 0.6}
GRADE_WORDS = {"assessed": "Intellicat assessment", "detected": "automated screen"}

NON_RETRACTED_SCALE = 0.5  # a retraction weighs twice the lowest CCI
UNSCORED_CONCERN = 0.25  # flagged, but no CCI in hand
REVIEW_SIMILARITY_ABOVE = 0.98  # strict: only works that are clearly reviews


def _findings(ev: dict[str, Any]) -> list[dict[str, Any]]:
    return (ev.get("integrity") or {}).get("findings") or []


def reason_class(reason: str) -> str:
    r = reason.lower()
    return next(
        (c for c, words in REASON_CLASSES if any(w in r for w in words)), "none"
    )


def notice_class(reasons: list[str]) -> str | None:
    """The gravest class among a notice's reasons; None when it states none."""
    meaningful = [
        r for r in reasons if isinstance(r, str) and not r.lower().startswith(_NOISE)
    ]
    if not meaningful:
        return None
    return max((reason_class(r) for r in meaningful), key=CLASS_WEIGHT.__getitem__)


def finding_kind(f: dict[str, Any]) -> float:
    """0-1: how strongly this finding, if true, contaminates work that builds on it."""
    grade = f.get("grade")
    if grade == "documented":
        rec = f.get("record") or {}
        cls = notice_class(rec.get("stated_reasons") or [])
        weight = UNSTATED_REASON_WEIGHT if cls is None else CLASS_WEIGHT[cls]
        weight = max(
            weight, CODE_WEIGHT.get(f.get("code", ""), 0.0) if cls is None else 0.0
        )
        return weight * RECORD_FACTOR.get(rec.get("type", ""), 0.5)
    mode = (f.get("caveat") or {}).get("mode")
    if mode in PREMISE_MODES:
        return 0.0
    weight = (
        MODE_WEIGHT.get(mode, UNKNOWN_CODE_WEIGHT)
        if mode
        else CODE_WEIGHT.get(f.get("code", ""), UNKNOWN_CODE_WEIGHT)
    )
    return weight * GRADE_FACTOR.get(grade or "", 0.0)


def concern_of(ev: dict[str, Any]) -> float:
    if ev.get("is_retracted"):
        return 1.0
    cci = ev.get("cci")
    if not isinstance(cci, (int, float)):
        return UNSCORED_CONCERN
    return NON_RETRACTED_SCALE * min(1.0, max(0.0, (100 - cci) / 100))


def is_review(ev: dict[str, Any]) -> bool:
    sim = ev.get("review_similarity")
    return isinstance(sim, (int, float)) and sim > REVIEW_SIMILARITY_ABOVE


def severity_of(ev: dict[str, Any]) -> float:
    """0-1: concern x kind; 0 for a work with no finding.

    A review relays what it cites rather than originating evidence, so assessments and screens
    of it are not counted: only its own public record is (a retracted review is discredited).
    """
    findings = _findings(ev)
    if is_review(ev):
        findings = [f for f in findings if f.get("grade") == "documented"]
    kinds = [finding_kind(f) for f in findings]
    if ev.get("is_retracted") and not any(
        (f.get("record") or {}).get("type") == "retraction" for f in _findings(ev)
    ):
        kinds.append(UNSTATED_REASON_WEIGHT)
    return concern_of(ev) * max(kinds, default=0.0)


def premise_of(ev: dict[str, Any]) -> list[str]:
    """Findings that dispute the work's premise rather than its data."""
    return [
        MODE_WORDS[m]
        for f in _findings(ev)
        if (m := (f.get("caveat") or {}).get("mode")) in PREMISE_MODES
    ]


# A work flagged for what it cites alone (no finding, no ToPI or DORI): Intellicat's CCI is then
# 100 - 100 x NRI_eff, where NRI_eff is NRI damped by how many citation steps away the work
# first meets a discredited one (halved from two steps). So its CCI falls below 50 only if it
# directly cites a work that is retracted or carries a finding of its own.
DIRECT_CITING_BELOW = 50
CITING_WORDS = {
    "direct": (
        "it cites discredited work, including works that are retracted or carry findings"
        " of their own"
    ),
    "strand": (
        "it belongs to a strand of discredited work: it reaches such work through the"
        " works it cites"
    ),
}


def citing_of(ev: dict[str, Any]) -> str | None:
    """For a work flagged by what it cites alone, how: "direct" or "strand" (CITING_WORDS)."""
    cci, nri = ev.get("cci"), ev.get("nri")
    if (
        ev.get("is_retracted")
        or _findings(ev)
        or ev.get("topi") is not None
        or ev.get("dori") is not None
        or not isinstance(nri, (int, float))
        or not isinstance(cci, (int, float))
        or cci >= 100  # noqa: PLR2004  # no flags
    ):
        return None
    return "direct" if cci < DIRECT_CITING_BELOW else "strand"


def modes_of(ev: dict[str, Any]) -> list[str]:
    return sorted(
        {m for f in _findings(ev) if (m := (f.get("caveat") or {}).get("mode"))}
    )


_SHORT_WORD = 4


def _label_with_mode(f: dict[str, Any]) -> str:
    label = str(f.get("label") or f.get("code") or "finding").replace("_", " ").lower()
    words = MODE_WORDS.get((f.get("caveat") or {}).get("mode") or "")
    # Add the mode's words unless the label already says them (ignoring short words).
    if not words or any(w in label for w in words.split() if len(w) > _SHORT_WORD):
        return label
    return f"{label}: {words}"


def basis_of(ev: dict[str, Any]) -> list[str]:
    """Concrete grounds for concern, gravest first: public records, then assessments, screens."""
    out: list[str] = []
    for f in _findings(ev):
        rec = f.get("record")
        if f.get("grade") == "documented" and isinstance(rec, dict):
            kind = str(rec.get("type") or "notice").replace("_", " ")
            when = f" {str(rec['date'])[:4]}" if rec.get("date") else ""
            reasons = [
                r
                for r in rec.get("stated_reasons") or []
                if isinstance(r, str) and not r.lower().startswith(_NOISE)
            ]
            cls = notice_class(reasons)
            # The reasons that carry the class first, then the rest (investigations included).
            reasons.sort(key=lambda r: -CLASS_WEIGHT[reason_class(r)])
            why = f" for {CLASS_WORDS[cls]}" if cls in CLASS_WORDS else ""
            listed = f" ({'; '.join(reasons[:4]).lower()})" if reasons else ""
            out.append(f"{kind}{when}{why}{listed}, per the public notice")
        elif f.get("grade") in GRADE_WORDS and (f.get("label") or f.get("code")):
            out.append(f"{_label_with_mode(f)} ({GRADE_WORDS[f['grade']]})")
    if ev.get("is_retracted") and not any(b.startswith("retraction") for b in out):
        year = (ev.get("retraction_date") or "")[:4]
        out.insert(0, f"retraction{' ' + year if year else ''}, per the public notice")
    return out
