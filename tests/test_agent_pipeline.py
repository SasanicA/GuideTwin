"""End-to-end tests for the orchestrator and the full pipeline.

These run the whole decision plan (extract -> scope -> reason -> ground -> safety
-> explain) on the synthetic notes, in lexical retrieval mode, and check the two
properties that matter for a decision-support demo: the output is internally
consistent, and every surfaced recommendation is traceable (it has both the
patient facts that triggered it and a guideline citation).
"""

from __future__ import annotations

from guidetwin.agent.orchestrator import DecisionAgent
from guidetwin.data.guideline_store import load_rules
from guidetwin.explain.narrative import explain_recommendation, summarize_decision
from guidetwin.extraction import StateExtractor
from guidetwin.knowledge.graph import GuidelineGraph
from guidetwin.knowledge.retriever import GuidelineRetriever
from guidetwin.reasoning.engine import RuleEngine
from guidetwin.safety.checks import SafetyChecker


def _offline_agent() -> DecisionAgent:
    """An agent that never touches the network: rules extractor + lexical retrieval."""
    rules = load_rules()
    return DecisionAgent(
        rules=rules,
        extractor=StateExtractor(prefer_llm=False),
        retriever=GuidelineRetriever(rules, use_embeddings=False),
        graph=GuidelineGraph(rules),
        engine=RuleEngine(rules),
        checker=SafetyChecker(),
    )


LUNG_NOTE = (
    "A 64-year-old man was diagnosed with stage IV non-small cell lung cancer. "
    "No molecular profiling has been performed yet. Recent eGFR was 38. "
    "No known drug allergies."
)

SUICIDE_NOTE = (
    "A 39-year-old patient with depression expressed active suicidal ideation. "
    "PHQ-9 was 21. Currently taking sertraline."
)


def test_full_run_produces_trace_with_all_steps():
    agent = _offline_agent()
    result = agent.run("p1", LUNG_NOTE)
    step_names = [s.name for s in result.trace.steps]
    assert step_names == ["extract", "scope", "reason", "ground", "safety", "explain"]


def test_lung_patient_recommendations_are_traceable():
    agent = _offline_agent()
    result = agent.run("p1", LUNG_NOTE)
    surfaced = result.surfaced()
    assert surfaced, "expected at least one surfaced recommendation"
    for rec in surfaced:
        # every surfaced recommendation must have a trigger and a citation
        assert rec.triggered_by, f"{rec.rule_id} has no trigger"
        assert rec.citations, f"{rec.rule_id} has no citation"
        # and a usable plain-language explanation
        text = explain_recommendation(rec)
        assert "Suggestion" in text and rec.rule_id


def test_lung_patient_fires_expected_rules():
    agent = _offline_agent()
    result = agent.run("p1", LUNG_NOTE)
    ids = {r.rule_id for r in result.recommendations}
    assert "LUNG-MOLECULAR" in ids
    assert "RENAL-DOSE-REVIEW" in ids


def test_suicide_note_escalates_and_holds_routine():
    agent = _offline_agent()
    result = agent.run("p5", SUICIDE_NOTE)
    # global escalation present
    assert any(f.check == "suicide_risk_escalation" and f.rule_id is None for f in result.safety)
    # the routine first-line recommendation must not be surfaced
    surfaced_ids = {r.rule_id for r in result.surfaced()}
    assert "DEP-FIRSTLINE" not in surfaced_ids
    # the safety/escalation rule itself should be surfaced
    assert "DEP-SUICIDE-RISK" in surfaced_ids


def test_summary_is_nonempty_and_honest():
    agent = _offline_agent()
    result = agent.run("p1", LUNG_NOTE)
    summary = summarize_decision(result)
    assert isinstance(summary, str) and len(summary) > 0
    assert "synthetic" in summary.lower()


def test_decision_serializes_to_json():
    agent = _offline_agent()
    result = agent.run("p1", LUNG_NOTE)
    payload = result.model_dump_json()
    assert "recommendations" in payload and "trace" in payload


def test_on_disk_rule_is_loaded():
    # the example data/guidelines/extra_rules.json adds a prostate rule
    rules = load_rules()
    ids = {r.rule_id for r in rules}
    assert "PROSTATE-ADT-MONITORING" in ids
