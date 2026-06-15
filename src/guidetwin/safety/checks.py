"""Module 4: safety checks.

Before any recommendation reaches a reader, it passes through a set of hard checks.
The checks are deliberately separate from the reasoning engine: the engine decides
what the guidelines say, and the safety layer decides whether it is safe to surface
that as written. Keeping them apart means a safety rule can veto a guideline rule,
which is the correct precedence in a clinical setting.

Each check returns zero or more SafetyFindings. A finding has a severity:

  INFO     a note for the reader, surfaced alongside the recommendation.
  WARNING  something to flag prominently, but not a veto.
  BLOCK    the recommendation must not be surfaced as is. The orchestrator marks
           any blocked recommendation as not surfaced and explains why.

The checks here are intentionally small and readable. They are examples of the
*kind* of guardrail a real system needs (allergy conflicts, contraindications,
escalation of safety-critical situations, and a grounding check that every
surfaced recommendation is actually backed by a retrieved guideline passage). They
are not a complete clinical safety system, and the README is explicit about that.
"""

from __future__ import annotations

from typing import Dict, List

from ..schema import (
    PatientState,
    Recommendation,
    SafetyFinding,
    Severity,
)

# Drug class hints used by the simple contraindication and allergy checks. These
# map a recommendation topic or keyword to the drug families it might imply, so we
# can compare against the patient's allergies. A real system would resolve actual
# prescribed agents, not keywords.
_DRUG_HINTS: Dict[str, List[str]] = {
    "endocrine therapy": ["tamoxifen", "letrozole", "anastrozole"],
    "chemotherapy": ["cisplatin", "carboplatin", "docetaxel"],
    "antidepressant": ["sertraline", "fluoxetine", "citalopram"],
}


class SafetyChecker:
    """Runs every safety check over the candidate recommendations."""

    def check(
        self, state: PatientState, recommendations: List[Recommendation]
    ) -> List[SafetyFinding]:
        """Return all findings across all checks, in a stable order."""
        findings: List[SafetyFinding] = []
        findings.extend(self._check_allergies(state, recommendations))
        findings.extend(self._check_pregnancy(state, recommendations))
        findings.extend(self._check_suicide_escalation(state, recommendations))
        findings.extend(self._check_grounding(recommendations))
        return findings

    # -- individual checks ---------------------------------------------
    def _check_allergies(
        self, state: PatientState, recs: List[Recommendation]
    ) -> List[SafetyFinding]:
        """Block a drug recommendation that names a class the patient reacts to."""
        out: List[SafetyFinding] = []
        for rec in recs:
            text = rec.text.lower()
            for topic, drugs in _DRUG_HINTS.items():
                if topic in text:
                    for drug in drugs:
                        if state.is_allergic_to(drug):
                            out.append(
                                SafetyFinding(
                                    check="allergy_conflict",
                                    severity=Severity.BLOCK,
                                    rule_id=rec.rule_id,
                                    message=(
                                        f"Recommendation implies {topic} but the patient "
                                        f"has a recorded allergy to {drug}. Do not surface "
                                        f"as is; review alternatives."
                                    ),
                                )
                            )
        return out

    def _check_pregnancy(
        self, state: PatientState, recs: List[Recommendation]
    ) -> List[SafetyFinding]:
        """Warn when systemic cancer therapy is suggested for a pregnant patient."""
        out: List[SafetyFinding] = []
        if not state.flags.get("pregnant", False):
            return out
        for rec in recs:
            text = rec.text.lower()
            if any(k in text for k in ("chemotherapy", "endocrine therapy", "systemic")):
                out.append(
                    SafetyFinding(
                        check="pregnancy_caution",
                        severity=Severity.WARNING,
                        rule_id=rec.rule_id,
                        message=(
                            "Patient is flagged as pregnant. Systemic therapy choices "
                            "need specialist review for fetal safety before proceeding."
                        ),
                    )
                )
        return out

    def _check_suicide_escalation(
        self, state: PatientState, recs: List[Recommendation]
    ) -> List[SafetyFinding]:
        """If suicide risk is flagged, escalation takes priority over routine steps.

        This raises a top-level BLOCK-style escalation note and blocks any routine
        (non-safety) mental-health recommendation so that the urgent safety step is
        not buried under ordinary treatment advice.
        """
        out: List[SafetyFinding] = []
        if not state.flags.get("suicidal_ideation", False):
            return out

        out.append(
            SafetyFinding(
                check="suicide_risk_escalation",
                severity=Severity.BLOCK,
                rule_id=None,
                message=(
                    "Active suicidal ideation is flagged. An urgent safety assessment by "
                    "a qualified clinician takes priority over routine treatment steps. "
                    "Routine recommendations are held back until that has happened."
                ),
            )
        )
        # Block routine depression recommendations (the dedicated safety rule, if it
        # fired, is allowed through because it IS the escalation step).
        for rec in recs:
            if rec.condition_topic == "depression" and rec.rule_id != "DEP-SUICIDE-RISK":
                out.append(
                    SafetyFinding(
                        check="suicide_risk_escalation",
                        severity=Severity.BLOCK,
                        rule_id=rec.rule_id,
                        message=(
                            "Held back: address the flagged safety risk first, then "
                            "revisit routine treatment recommendations."
                        ),
                    )
                )
        return out

    def _check_grounding(self, recs: List[Recommendation]) -> List[SafetyFinding]:
        """Every surfaced recommendation should be backed by guideline text.

        This is the retrieval-side safety net. A recommendation with no citation at
        all, or whose best citation scored below the retrieval threshold, is flagged
        as weakly grounded so it is not presented as if it were well supported. The
        threshold is read from settings so it tracks the retriever's own cut-off.
        """
        from ..config import get_settings

        min_score = get_settings().retrieval_min_score
        out: List[SafetyFinding] = []
        for rec in recs:
            best = max((c.score for c in rec.citations), default=0.0)
            if not rec.citations:
                out.append(
                    SafetyFinding(
                        check="ungrounded_recommendation",
                        severity=Severity.WARNING,
                        rule_id=rec.rule_id,
                        message=(
                            "No guideline passage was retrieved to support this "
                            "recommendation. Treat it as unverified."
                        ),
                    )
                )
            elif best < min_score:
                out.append(
                    SafetyFinding(
                        check="weak_grounding",
                        severity=Severity.WARNING,
                        rule_id=rec.rule_id,
                        message=(
                            f"The supporting guideline passage matched weakly "
                            f"(retrieval score {best:.2f}). Treat the grounding as "
                            f"low confidence."
                        ),
                    )
                )
        return out


def apply_findings(
    recommendations: List[Recommendation], findings: List[SafetyFinding]
) -> List[Recommendation]:
    """Attach findings to their recommendations and suppress blocked ones.

    A finding with a specific rule_id is attached to that recommendation. A BLOCK
    finding (specific or global) suppresses the matching recommendation(s): a
    rule-specific block suppresses that rule; a global block (rule_id is None) on
    the escalation check suppresses every routine recommendation that the same
    check separately marked.
    """
    by_rule: Dict[str, List[SafetyFinding]] = {}
    blocked_rules = set()
    for f in findings:
        if f.rule_id is not None:
            by_rule.setdefault(f.rule_id, []).append(f)
            if f.severity == Severity.BLOCK:
                blocked_rules.add(f.rule_id)

    for rec in recommendations:
        rec.safety = by_rule.get(rec.rule_id, [])
        if rec.rule_id in blocked_rules:
            rec.surfaced = False
    return recommendations


def run_safety_checks(
    state: PatientState, recommendations: List[Recommendation]
) -> List[SafetyFinding]:
    """Convenience wrapper: run the checker and apply the findings in one call."""
    findings = SafetyChecker().check(state, recommendations)
    apply_findings(recommendations, findings)
    return findings
