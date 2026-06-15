"""Tests for the reasoning engine.

The engine is the deterministic core, so it gets the most careful tests: rules
fire only when every condition is met, an absent fact never satisfies a condition,
and the facts that triggered a rule are recorded for the explanation.
"""

from __future__ import annotations

from guidetwin.data.guideline_store import load_rules
from guidetwin.reasoning.engine import RuleEngine, evaluate_rule
from guidetwin.schema import GuidelineRule, PatientState, Strength


def _rule(**conditions) -> GuidelineRule:
    return GuidelineRule(
        rule_id="TEST",
        title="test rule",
        condition_topic="test",
        when_text="when",
        recommend_text="do the thing",
        strength=Strength.CONDITIONAL,
        conditions=conditions,
        text="test rule body",
    )


def test_condition_match_required():
    rule = _rule(condition="depression")
    fired, reasons = evaluate_rule(rule, PatientState(patient_id="p", condition="depression"))
    assert fired and any("condition" in r for r in reasons)
    fired2, _ = evaluate_rule(rule, PatientState(patient_id="p", condition="breast cancer"))
    assert not fired2


def test_absent_measurement_does_not_fire():
    rule = _rule(measurement_lt={"egfr": 45})
    # eGFR not mentioned -> rule must not fire (acting on an absent fact is unsafe)
    fired, _ = evaluate_rule(rule, PatientState(patient_id="p"))
    assert not fired
    fired2, reasons = evaluate_rule(rule, PatientState(patient_id="p", measurements={"egfr": 38}))
    assert fired2 and any("egfr" in r for r in reasons)


def test_measurement_ge_threshold():
    rule = _rule(condition="depression", measurement_ge={"phq9": 10})
    s = PatientState(patient_id="p", condition="depression", measurements={"phq9": 9})
    assert not evaluate_rule(rule, s)[0]
    s2 = PatientState(patient_id="p", condition="depression", measurements={"phq9": 10})
    assert evaluate_rule(rule, s2)[0]


def test_age_bounds():
    rule = _rule(condition="depression", max_age=24)
    young = PatientState(patient_id="p", condition="depression", age=22)
    old = PatientState(patient_id="p", condition="depression", age=40)
    assert evaluate_rule(rule, young)[0]
    assert not evaluate_rule(rule, old)[0]
    # missing age cannot satisfy an age bound
    no_age = PatientState(patient_id="p", condition="depression")
    assert not evaluate_rule(rule, no_age)[0]


def test_stage_membership():
    rule = _rule(condition="non-small cell lung cancer", stage_in=["III", "IV"])
    s = PatientState(patient_id="p", condition="non-small cell lung cancer", stage="IV")
    assert evaluate_rule(rule, s)[0]
    s2 = PatientState(patient_id="p", condition="non-small cell lung cancer", stage="II")
    assert not evaluate_rule(rule, s2)[0]


def test_flag_true_and_false():
    rule = _rule(flag_true=["suicidal_ideation"])
    s = PatientState(patient_id="p", flags={"suicidal_ideation": True})
    assert evaluate_rule(rule, s)[0]
    s2 = PatientState(patient_id="p", flags={"suicidal_ideation": False})
    assert not evaluate_rule(rule, s2)[0]

    rule_false = _rule(condition="depression", flag_false=["pregnant"])
    s3 = PatientState(patient_id="p", condition="depression")
    assert evaluate_rule(rule_false, s3)[0]  # absent flag counts as false
    s4 = PatientState(patient_id="p", condition="depression", flags={"pregnant": True})
    assert not evaluate_rule(rule_false, s4)[0]


def test_empty_conditions_never_fire():
    rule = _rule()  # no conditions at all
    assert not evaluate_rule(rule, PatientState(patient_id="p"))[0]


def test_engine_orders_strong_first_and_caps():
    rules = load_rules()
    engine = RuleEngine(rules)
    # A stage IV NSCLC patient with low eGFR should fire molecular testing (strong)
    # and renal dose review (strong), among others.
    state = PatientState(
        patient_id="p1",
        age=64,
        sex="male",
        condition="non-small cell lung cancer",
        stage="IV",
        measurements={"egfr": 38},
    )
    recs = engine.evaluate(state)
    assert recs, "expected at least one recommendation"
    # strong recommendations must come before conditional ones
    strengths = [r.strength.value for r in recs]
    assert strengths == sorted(strengths, key=lambda s: {"strong": 0, "conditional": 1, "informational": 2}[s])
    ids = {r.rule_id for r in recs}
    assert "LUNG-MOLECULAR" in ids
    assert "RENAL-DOSE-REVIEW" in ids
