"""Intellicat credibility evidence for PaperQA.

Quick start (Python API, everything on)::

    from paperqa import Docs
    from paperqa_intellicat import annotated, intellicat_settings

    settings = intellicat_settings()
    docs = Docs()
    await docs.aadd("paper.pdf", settings=settings)
    async with annotated(docs):  # the agent does this itself, when it gathers evidence
        session = await docs.aquery("What causes ...?", settings=settings)
    session.contexts[0].intellicat  # the record behind each piece of evidence, as data

See the package README for configuration and for how the evidence is computed.
"""

from .annotate import annotated
from .settings import intellicat_settings
from .strands import Grouping, StrandEvidence

try:
    from .version import __version__
except ImportError:  # pragma: no cover - only before the first build
    __version__ = "0.0.0"

# Grouping and StrandEvidence are for writing a grouping of one's own (see the README).
__all__ = [
    "Grouping",
    "StrandEvidence",
    "__version__",
    "annotated",
    "intellicat_settings",
]
