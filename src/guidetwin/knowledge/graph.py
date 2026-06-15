"""A small knowledge graph over the guideline rules.

This is the structured counterpart to the RAG retriever. Where retrieval ranks
free text by similarity, the graph captures the explicit structure of the rule
base: which conditions exist, which rules belong to them, and which measurements,
flags, and stages each rule depends on. It is deliberately minimal and readable,
built with NetworkX, and it is used for two concrete things:

  1. Lookup: given a condition, find the candidate rules quickly, and given a
     patient state, find which rules are even worth evaluating because at least
     one of the facts they depend on is present.
  2. Explanation: list, for a fired rule, the exact dependency nodes (the
     measurement, flag, or stage facts) that connect it to the patient.

The node types are kept simple: "condition", "rule", "measurement", "flag",
"stage". Edges connect a condition to its rules, and a rule to each fact it
depends on. None of this is a real ontology; it is a teaching structure that makes
the rule base inspectable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from ..schema import GuidelineRule, PatientState


class GuidelineGraph:
    """A directed graph of conditions, rules, and the facts rules depend on."""

    def __init__(self, rules: List[GuidelineRule]):
        import networkx as nx

        self.rules = {r.rule_id: r for r in rules}
        self.g = nx.DiGraph()
        self._build()

    def _build(self) -> None:
        for rule in self.rules.values():
            rule_node = ("rule", rule.rule_id)
            self.g.add_node(rule_node, kind="rule", title=rule.title)

            topic = rule.condition_topic
            cond_node = ("condition", topic)
            self.g.add_node(cond_node, kind="condition", label=topic)
            self.g.add_edge(cond_node, rule_node, kind="has_rule")

            for fact_node in self._dependency_nodes(rule):
                self.g.add_node(fact_node, kind=fact_node[0])
                self.g.add_edge(rule_node, fact_node, kind="depends_on")

    @staticmethod
    def _dependency_nodes(rule: GuidelineRule) -> List[tuple]:
        """The fact nodes a rule depends on, derived from its conditions block."""
        nodes: List[tuple] = []
        c = rule.conditions
        for key in ("measurement_lt", "measurement_ge"):
            for name in c.get(key, {}):
                nodes.append(("measurement", name))
        for key in ("flag_true", "flag_false"):
            for name in c.get(key, []):
                nodes.append(("flag", name))
        if "stage_in" in c:
            nodes.append(("stage", "stage"))
        if "min_age" in c or "max_age" in c:
            nodes.append(("measurement", "age"))
        return nodes

    # -- queries --------------------------------------------------------
    def conditions(self) -> List[str]:
        return [n[1] for n, d in self.g.nodes(data=True) if d.get("kind") == "condition"]

    def rules_for_condition(self, topic: Optional[str]) -> List[GuidelineRule]:
        """Rules attached to a condition node, plus any condition-agnostic rules."""
        out: List[GuidelineRule] = []
        for rule in self.rules.values():
            pinned = rule.conditions.get("condition")
            if pinned is None:
                out.append(rule)
            elif topic and str(pinned).lower() == topic.lower():
                out.append(rule)
            elif topic is None:
                out.append(rule)
        return out

    def candidate_rules(self, state: PatientState) -> List[GuidelineRule]:
        """Rules worth evaluating for this state.

        A rule is a candidate if it is condition-agnostic, if its condition matches
        the patient, or if at least one fact it depends on is present in the state.
        This is a cheap pre-filter; the reasoner still checks every condition.
        """
        present = self._present_facts(state)
        out: List[GuidelineRule] = []
        for rule in self.rules.values():
            pinned = rule.conditions.get("condition")
            if pinned is None:
                out.append(rule)
                continue
            if state.condition and str(pinned).lower() == state.condition.lower():
                out.append(rule)
                continue
            deps = {n for n in self._dependency_nodes(rule)}
            if deps & present:
                out.append(rule)
        return out

    def dependency_labels(self, rule_id: str) -> List[str]:
        """Readable names of the facts a rule depends on (for explanations)."""
        rule = self.rules.get(rule_id)
        if rule is None:
            return []
        labels: List[str] = []
        for kind, name in self._dependency_nodes(rule):
            labels.append(f"{kind}:{name}")
        return labels

    @staticmethod
    def _present_facts(state: PatientState) -> Set[tuple]:
        present: Set[tuple] = set()
        for name in state.measurements:
            present.add(("measurement", name))
        if state.age is not None:
            present.add(("measurement", "age"))
        for name, on in state.flags.items():
            if on:
                present.add(("flag", name))
        if state.stage:
            present.add(("stage", "stage"))
        return present

    def summary(self) -> Dict[str, Any]:
        """A tiny summary of the graph, handy for the trace and tests."""
        kinds: Dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            kinds[d.get("kind", "?")] = kinds.get(d.get("kind", "?"), 0) + 1
        return {
            "n_nodes": self.g.number_of_nodes(),
            "n_edges": self.g.number_of_edges(),
            "by_kind": kinds,
        }
