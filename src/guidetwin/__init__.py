"""GuideTwin: a small, guideline-aware clinical decision support demo.

The whole project answers one question end to end: given a patient described in
free text plus a little structured data, and a set of clinical guidelines written
in plain language, how do you produce a recommendation that is explainable, that
can be traced back to the guideline rule and the patient facts behind it, and that
is checked for safety before anyone sees it.

It is deliberately split into small, independently testable pieces that mirror the
flow of the pipeline:

    patient text + structured fields
        -> extraction        (free text -> structured patient state)
        -> knowledge          (RAG over guideline text + a small rule graph)
        -> reasoning          (fire the matching rules over the patient state)
        -> safety             (hard checks before anything is surfaced)
        -> explain            (a traceable, plain-language recommendation)

An orchestrator (the "agent") runs those stages in a fixed, readable order and
records every step it took, so the path from input to recommendation is auditable.

Nothing here touches real patient data. The sample notes are synthetic, the
guidelines are a small hand-written teaching subset, and no recommendation is
validated. See the README for the (important) caveats.
"""

from .config import Settings, get_settings
from .schema import (
    AgentTrace,
    GuidelineRule,
    PatientState,
    Recommendation,
    SafetyFinding,
)

__all__ = [
    "Settings",
    "get_settings",
    "PatientState",
    "GuidelineRule",
    "Recommendation",
    "SafetyFinding",
    "AgentTrace",
]

__version__ = "0.1.0"
