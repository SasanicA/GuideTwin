"""Tests for the safety layer.

The safety layer can veto a recommendation, so these check the three behaviours
that matter most: a drug-allergy conflict blocks the recommendation, a flagged
suicide risk escalates and holds back routine mental-health recommendations, and
an ungrounded recommendation (no citation) is flagged.
"""

from __future__ import annotations

from guidetwin.safety.checks import SafetyChecker, apply_findings, run_safety_checks
from guidetwin.schema import (
    Citation,
    PatientState,
    Recommendation,
    Severity,
    Strength,
)


def _rec(rule_id, text, topic="test", cited=True):
    cites = [Citation(rule_id=rule_id, title="t", source="s", score=0.5, snippet="x")] if cited else []
    return Recommendation(
        rule_id=rule_id,
        text=text,
        strength=Strength.STRONG,
        condition_topic=topic,
        citations=cites,
    )


def test_allergy_conflict_blocks_recommendation():
    state = PatientState(patient_id="p", condition="breast cancer", allergies=["tamoxifen"])
    recs = [_rec("BREAST-ENDOCRINE", "Offer adjuvant endocrine therapy and plan duration.", "breast cancer")]
    findings = run_safety_checks(state, recs)
    assert any(f.check == "allergy_conflict" and f.severity == Severity.BLOCK for f in findings)
    assert recs[0].surfaced is False


def test_no_allergy_no_block():
    state = PatientState(patient_id="p", condition="breast cancer", allergies=["penicillin"])
    recs = [_rec("BREAST-ENDOCRINE", "Offer adjuvant endocrine therapy and plan duration.", "breast cancer")]
    run_safety_checks(state, recs)
    assert recs[0].surfaced is True


def test_suicide_escalation_holds_routine_recs():
    state = PatientState(patient_id="p", condition="depression", flags={"suicidal_ideation": True})
    routine = _rec("DEP-FIRSTLINE", "Offer psychotherapy or an antidepressant.", "depression")
    safety_rule = _rec("DEP-SUICIDE-RISK", "Carry out an urgent safety assessment.", "depression")
    recs = [routine, safety_rule]
    findings = run_safety_checks(state, recs)

    # a global escalation block must be present
    assert any(f.check == "suicide_risk_escalation" and f.rule_id is None for f in findings)
    # routine first-line recommendation is held back
    assert routine.surfaced is False
    # the dedicated safety rule is allowed through (it IS the escalation step)
    assert safety_rule.surfaced is True


def test_grounding_flags_uncited_recommendation():
    state = PatientState(patient_id="p", condition="depression")
    rec = _rec("DEP-FIRSTLINE", "Offer psychotherapy.", "depression", cited=False)
    findings = SafetyChecker().check(state, [rec])
    apply_findings([rec], findings)
    assert any(f.check == "ungrounded_recommendation" and f.severity == Severity.WARNING for f in findings)
    # a warning does not suppress the recommendation
    assert rec.surfaced is True


def test_pregnancy_warning_on_systemic_therapy():
    state = PatientState(patient_id="p", condition="breast cancer", flags={"pregnant": True})
    rec = _rec("BREAST-ENDOCRINE", "Offer adjuvant endocrine therapy.", "breast cancer")
    findings = SafetyChecker().check(state, [rec])
    assert any(f.check == "pregnancy_caution" and f.severity == Severity.WARNING for f in findings)
