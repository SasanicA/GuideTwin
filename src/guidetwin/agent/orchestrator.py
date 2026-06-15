"""The orchestrator: a small, deterministic agent over the pipeline stages.

"Agent" here means something specific and modest: a component that decides, step
by step, which tool to run next, runs it, records what happened, and uses the
result to choose the following step. It is not an open-ended LLM agent, and that is
deliberate. In a clinical decision-support setting you want the orchestration to be
fixed, inspectable, and reproducible, so this agent follows a known plan and writes
an AgentTrace as it goes. Every run produces the same ordered set of steps, and the
trace is the audit log of the decision.

The plan is:

  1. extract        free text + structured input -> PatientState
  2. scope          use the knowledge graph to pick candidate rules for the state
  3. reason         fire the matching rules, recording what triggered each
  4. ground (RAG)   retrieve a guideline passage for each fired rule
  5. safety         run the hard checks and suppress anything blocked
  6. explain        attach plain-language, traceable explanations

The single tools the agent calls (the extractor, the retriever, the graph, the
rule engine, the safety checker) are the same objects the tests exercise directly,
so the agent adds orchestration and an audit trail without hiding any logic.
"""

from __future__ import annotations

from typing import List, Optional

from ..config import Settings, get_settings
from ..data.guideline_store import load_rules
from ..explain.narrative import explain_recommendation
from ..extraction import StateExtractor
from ..knowledge.graph import GuidelineGraph
from ..knowledge.retriever import GuidelineRetriever, state_to_query
from ..reasoning.engine import RuleEngine
from ..safety.checks import SafetyChecker, apply_findings
from ..schema import (
    AgentTrace,
    DecisionResult,
    GuidelineRule,
    PatientState,
    Recommendation,
)


class DecisionAgent:
    """Runs the fixed decision plan and records an audit trace.

    The components can be passed in (so the app and the tests can build them once
    and reuse them) or left to construct themselves on first use.
    """

    def __init__(
        self,
        rules: Optional[List[GuidelineRule]] = None,
        extractor: Optional[StateExtractor] = None,
        retriever: Optional[GuidelineRetriever] = None,
        graph: Optional[GuidelineGraph] = None,
        engine: Optional[RuleEngine] = None,
        checker: Optional[SafetyChecker] = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.rules = rules if rules is not None else load_rules()
        self.extractor = extractor or StateExtractor()
        self.retriever = retriever or GuidelineRetriever(self.rules)
        self.graph = graph or GuidelineGraph(self.rules)
        self.engine = engine or RuleEngine(self.rules)
        self.checker = checker or SafetyChecker()

    # -- the plan -------------------------------------------------------
    def run(self, patient_id: str, note_text: str) -> DecisionResult:
        """Execute the full decision plan for one note and return the result."""
        trace = AgentTrace(patient_id=patient_id)

        # 1. extract
        state = self.extractor.extract(patient_id, note_text)
        trace.add(
            "extract",
            f"condition={state.condition or 'unknown'}, stage={state.stage or '-'}, "
            f"{len(state.measurements)} measurements, {len(state.flags)} flags",
            backend="ollama" if self.extractor._ollama_available() else "rules",
            condition=state.condition,
        )

        # 2. scope candidate rules via the knowledge graph
        candidates = self.graph.candidate_rules(state)
        trace.add(
            "scope",
            f"{len(candidates)} candidate rule(s) of {len(self.rules)} via the rule graph",
            graph=self.graph.summary(),
            candidate_ids=[r.rule_id for r in candidates],
        )

        # 3. reason: fire the candidate rules
        scoped_engine = RuleEngine(candidates, settings=self.settings)
        recommendations = scoped_engine.evaluate(state)
        trace.add(
            "reason",
            f"{len(recommendations)} rule(s) fired",
            fired_ids=[r.rule_id for r in recommendations],
        )

        # 4. ground each recommendation with retrieval (RAG)
        query = state_to_query(state)
        self._ground(recommendations, query)
        trace.add(
            "ground",
            f"retrieval mode={self.retriever.mode}, citations attached per recommendation",
            query=query,
            mode=self.retriever.mode,
        )

        # 5. safety
        findings = self.checker.check(state, recommendations)
        apply_findings(recommendations, findings)
        n_block = sum(1 for f in findings if f.severity.value == "block")
        n_held = sum(1 for r in recommendations if not r.surfaced)
        trace.add(
            "safety",
            f"{len(findings)} finding(s), {n_block} block-level, {n_held} recommendation(s) held back",
            findings=[f.check for f in findings],
        )

        # 6. explain
        for rec in recommendations:
            # The narrative is computed on demand elsewhere too; we touch it here so
            # the trace can confirm every recommendation has a usable explanation.
            _ = explain_recommendation(rec)
        trace.add(
            "explain",
            f"explanations ready for {len(recommendations)} recommendation(s)",
        )

        return DecisionResult(
            patient_id=patient_id,
            state=state,
            recommendations=recommendations,
            safety=findings,
            trace=trace,
        )

    # -- helpers --------------------------------------------------------
    def _ground(self, recommendations: List[Recommendation], query: str) -> None:
        """Attach the supporting guideline passage to each fired recommendation.

        A rule fired because its structured conditions matched the patient, so its
        own guideline passage is the source we cite. The retrieval step's job here
        is to attach that passage together with a similarity score that shows how
        strongly the patient context matches the passage text, for transparency.

        To make that score meaningful per rule, we build a small per-rule query
        from the patient state plus the rule's dependency facts taken from the
        knowledge graph (for example the renal rule's query is enriched with
        "kidney function egfr"). This is where the graph and the retriever work
        together: the graph says what a rule depends on, and the retriever scores
        the match. A fired rule always carries its own passage; the score is
        informational, not a gate.
        """
        from ..schema import Citation

        rules_by_id = {r.rule_id: r for r in self.rules}
        for rec in recommendations:
            rule = rules_by_id.get(rec.rule_id)
            if rule is None:
                rec.citations = []
                continue
            enriched = self._rule_query(query, rec.rule_id)
            score = self.retriever.score_for_rule(enriched, rec.rule_id)
            rec.citations = [
                Citation(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    source=rule.source,
                    section=rule.section,
                    score=round(float(score), 4),
                    snippet=_first_sentence(rule.text),
                )
            ]

    def _rule_query(self, base_query: str, rule_id: str) -> str:
        """Enrich the patient query with a rule's dependency labels from the graph.

        The graph stores each rule's dependencies as nodes like "measurement:egfr"
        or "flag:suicidal_ideation". We turn those into a few extra query words so
        the retrieval score for that rule reflects its own subject matter, not just
        the patient's headline condition.
        """
        extra: List[str] = []
        for label in self.graph.dependency_labels(rule_id):
            kind, _, name = label.partition(":")
            name = name.replace("_", " ")
            if name and name != "stage":
                extra.append(name)
            if name == "egfr":
                extra.append("kidney function renal clearance")
            if name == "phq9":
                extra.append("depression severity")
            if name == "suicidal ideation":
                extra.append("suicide safety")
        return (base_query + " " + " ".join(extra)).strip()


def _first_sentence(text: str) -> str:
    import re

    text = text.strip()
    m = re.search(r"(.+?[.!?])(\s|$)", text)
    return m.group(1).strip() if m else text[:160]


def run_decision(patient_id: str, note_text: str, agent: Optional[DecisionAgent] = None) -> DecisionResult:
    """Convenience wrapper: build a default agent if needed and run one note."""
    agent = agent or DecisionAgent()
    return agent.run(patient_id, note_text)
