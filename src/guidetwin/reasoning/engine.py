"""Module 3: the reasoning engine.

This is the deterministic core that decides which guideline rules apply to a
patient. It is intentionally simple and fully auditable: every rule is a small set
of typed conditions, and the engine evaluates them one by one against the
PatientState. When a rule fires, the engine records exactly which patient facts
satisfied it, so the recommendation can later say "this fired because the patient
is stage IV and the condition is NSCLC" rather than just asserting itself.

Why a transparent rule engine rather than asking an LLM to reason freely: in a
clinical decision-support setting, a recommendation has to be traceable to a known
rule and a known fact. A rule engine gives that for free. The LLM in this project
sits upstream (turning messy text into structured facts), and the guideline
knowledge sits in the rules and the retrieval, so the reasoning step stays
deterministic and checkable. That separation is the safety story of the design.

Each condition key is small and typed (see ``guidelines.py`` for the vocabulary).
Unknown keys are ignored rather than silently failing a rule, so adding a new
condition type is a forward-compatible change.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..config import Settings, get_settings
from ..schema import GuidelineRule, PatientState, Recommendation


def evaluate_rule(rule: GuidelineRule, state: PatientState) -> Tuple[bool, List[str]]:
    """Evaluate one rule against a state.

    Returns (fired, reasons) where ``reasons`` lists the human-readable patient
    facts that satisfied the rule. All conditions are ANDed: a rule fires only if
    every condition it specifies is met. If any condition is specified but cannot
    be evaluated (for example a measurement the note never mentioned), the rule
    does not fire, because acting on an absent fact would be unsafe.
    """
    c = rule.conditions
    reasons: List[str] = []

    # condition match
    if "condition" in c:
        if not state.condition or state.condition.lower() != str(c["condition"]).lower():
            return False, []
        reasons.append(f"condition is {state.condition}")

    # age bounds
    if "min_age" in c:
        if state.age is None or state.age < int(c["min_age"]):
            return False, []
        reasons.append(f"age {state.age} >= {c['min_age']}")
    if "max_age" in c:
        if state.age is None or state.age > int(c["max_age"]):
            return False, []
        reasons.append(f"age {state.age} <= {c['max_age']}")

    # sex
    if "sex" in c:
        if not state.sex or state.sex.lower() != str(c["sex"]).lower():
            return False, []
        reasons.append(f"sex is {state.sex}")

    # stage membership
    if "stage_in" in c:
        allowed = [str(s).upper() for s in c["stage_in"]]
        if not state.stage or state.stage.upper() not in allowed:
            return False, []
        reasons.append(f"stage {state.stage} in {allowed}")

    # numeric thresholds: less-than
    for name, thresh in c.get("measurement_lt", {}).items():
        val = state.measurements.get(name)
        if val is None or not (val < float(thresh)):
            return False, []
        reasons.append(f"{name} {val} < {thresh}")

    # numeric thresholds: greater-or-equal
    for name, thresh in c.get("measurement_ge", {}).items():
        val = state.measurements.get(name)
        if val is None or not (val >= float(thresh)):
            return False, []
        reasons.append(f"{name} {val} >= {thresh}")

    # boolean flags that must be true
    for name in c.get("flag_true", []):
        if not state.flags.get(name, False):
            return False, []
        reasons.append(f"{name} is present")

    # boolean flags that must be false (or absent)
    for name in c.get("flag_false", []):
        if state.flags.get(name, False):
            return False, []
        reasons.append(f"{name} is absent")

    # A rule with no conditions at all never fires on its own; that would be a
    # configuration mistake, not a recommendation.
    if not reasons:
        return False, []

    return True, reasons


class RuleEngine:
    """Fires a set of guideline rules over a patient state."""

    def __init__(self, rules: List[GuidelineRule], settings: Settings | None = None):
        self.rules = rules
        self.settings = settings or get_settings()

    def evaluate(self, state: PatientState) -> List[Recommendation]:
        """Return one Recommendation per fired rule (citations added later).

        Recommendations are sorted so that stronger guidance comes first, capped at
        the configured maximum so a broad note cannot flood the output.
        """
        fired: List[Recommendation] = []
        for rule in self.rules:
            ok, reasons = evaluate_rule(rule, state)
            if not ok:
                continue
            fired.append(
                Recommendation(
                    rule_id=rule.rule_id,
                    text=rule.recommend_text,
                    strength=rule.strength,
                    condition_topic=rule.condition_topic,
                    triggered_by=reasons,
                )
            )

        order = {"strong": 0, "conditional": 1, "informational": 2}
        fired.sort(key=lambda r: order.get(r.strength.value, 9))
        return fired[: self.settings.max_recommendations]
