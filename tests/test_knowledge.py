"""Tests for the knowledge layer: retrieval and the rule graph.

Retrieval is tested in lexical mode (use_embeddings=False) so it never needs a
model download and stays deterministic. The graph tests check the structure and
the candidate pre-filter.
"""

from __future__ import annotations

from guidetwin.data.guideline_store import load_rules
from guidetwin.knowledge.graph import GuidelineGraph
from guidetwin.knowledge.retriever import GuidelineRetriever, state_to_query
from guidetwin.schema import PatientState


def test_retriever_lexical_mode_runs_offline():
    rules = load_rules()
    r = GuidelineRetriever(rules, use_embeddings=False)
    assert r.mode == "lexical"


def test_retrieval_ranks_relevant_rule_first():
    rules = load_rules()
    r = GuidelineRetriever(rules, use_embeddings=False)
    cites = r.retrieve("advanced non-small cell lung cancer molecular profiling egfr", top_k=3, min_score=0.0)
    assert cites
    # the molecular testing rule should be the top hit for this query
    assert cites[0].rule_id == "LUNG-MOLECULAR"
    assert cites[0].score >= cites[-1].score  # sorted descending


def test_retrieval_respects_min_score():
    rules = load_rules()
    r = GuidelineRetriever(rules, use_embeddings=False)
    # a nonsense query should clear out under a high threshold
    cites = r.retrieve("xyzzy plugh frobnicate", top_k=5, min_score=0.9)
    assert cites == []


def test_state_to_query_uses_structured_facts():
    state = PatientState(
        patient_id="p",
        condition="non-small cell lung cancer",
        stage="IV",
        measurements={"egfr": 38},
        flags={"autoimmune_active": True},
    )
    q = state_to_query(state)
    assert "non-small cell lung cancer" in q
    assert "stage IV" in q
    assert "egfr" in q
    assert "autoimmune active" in q


def test_graph_structure():
    rules = load_rules()
    g = GuidelineGraph(rules)
    summary = g.summary()
    assert summary["n_nodes"] > 0
    assert summary["n_edges"] > 0
    assert summary["by_kind"].get("rule", 0) == len(rules)
    # depression should be one of the conditions
    assert any(c == "depression" for c in g.conditions())


def test_graph_candidate_prefilter():
    rules = load_rules()
    g = GuidelineGraph(rules)
    state = PatientState(
        patient_id="p",
        condition="non-small cell lung cancer",
        stage="IV",
        measurements={"egfr": 38},
    )
    candidates = g.candidate_rules(state)
    ids = {r.rule_id for r in candidates}
    # NSCLC rules and the egfr-driven renal rule should be candidates
    assert "LUNG-MOLECULAR" in ids
    assert "RENAL-DOSE-REVIEW" in ids
    # a breast-only rule should not be a candidate for a lung patient
    assert "BREAST-ENDOCRINE" not in ids


def test_graph_dependency_labels():
    rules = load_rules()
    g = GuidelineGraph(rules)
    labels = g.dependency_labels("RENAL-DOSE-REVIEW")
    assert any("measurement:egfr" == l for l in labels)
