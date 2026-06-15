"""Module 5: turn a recommendation into a readable, traceable explanation.

This is the function I would actually demo. Given a recommendation, it produces a
short plain-language explanation that names three things: what is being suggested,
which patient facts triggered it (straight from the reasoning engine), and which
guideline passage backs it (straight from retrieval). That triple, suggestion plus
trigger plus citation, is the whole point of a decision-support system that has to
be auditable: a reader can follow the recommendation back to the rule and the
facts behind it.

The explanation is deliberately honest about what it is describing: a rule firing
over a synthetic patient against a hand-written guideline subset, not validated
clinical advice.
"""

from __future__ import annotations

from typing import List

from ..schema import (
    DecisionResult,
    Recommendation,
    SafetyFinding,
    Severity,
)


def explain_recommendation(rec: Recommendation) -> str:
    """Compose the plain-language explanation for one recommendation."""
    parts: List[str] = []

    strength = rec.strength.value
    parts.append(f"Suggestion ({strength}): {rec.text}")

    if rec.triggered_by:
        parts.append("This was triggered because " + _join(rec.triggered_by) + ".")

    if rec.citations:
        top = rec.citations[0]
        where = f"{top.source}" + (f", {top.section}" if top.section else "")
        parts.append(
            f"It is grounded in a guideline passage ({where}, retrieval score "
            f"{top.score:.2f}): \"{top.snippet}\""
        )
    else:
        parts.append("No guideline passage was retrieved to support it, so treat it as unverified.")

    if rec.safety:
        notes = [f.message for f in rec.safety]
        parts.append("Safety: " + " ".join(notes))

    if not rec.surfaced:
        parts.append("This recommendation was held back by a safety check and is not surfaced as is.")

    return " ".join(parts)


def summarize_decision(result: DecisionResult) -> str:
    """A short narrative summarising the whole decision for one patient."""
    state = result.state
    parts: List[str] = []

    who = []
    if state.age is not None:
        who.append(f"{state.age}-year-old")
    if state.sex:
        who.append(state.sex)
    descriptor = " ".join(who) if who else "patient"
    condition = state.condition or "an unspecified condition"
    parts.append(f"This is a synthetic {descriptor} with {condition}.")

    surfaced = result.surfaced()
    blocked = [r for r in result.recommendations if not r.surfaced]
    parts.append(
        f"The pipeline surfaced {len(surfaced)} recommendation"
        f"{'' if len(surfaced) == 1 else 's'}"
        + (f" and held back {len(blocked)} on safety grounds." if blocked else ".")
    )

    blocks = [f for f in result.safety if f.severity == Severity.BLOCK and f.rule_id is None]
    if blocks:
        parts.append(blocks[0].message)

    parts.append(
        "This describes rules firing over a synthetic patient against a hand-written "
        "guideline subset, not validated clinical advice."
    )
    return " ".join(parts)


def _join(items: List[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
