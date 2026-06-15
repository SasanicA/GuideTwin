"""Inspect the knowledge layer: the rule graph and what retrieval returns.

Useful when you want to see the rule base structure or debug why a passage was or
was not retrieved for a query.

    python scripts/inspect_knowledge.py
    python scripts/inspect_knowledge.py --query "stage IV non-small cell lung cancer egfr 38"
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from guidetwin.data.guideline_store import load_rules  # noqa: E402
from guidetwin.knowledge.graph import GuidelineGraph  # noqa: E402
from guidetwin.knowledge.retriever import GuidelineRetriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the GuideTwin knowledge layer.")
    parser.add_argument(
        "--query",
        default="stage IV non-small cell lung cancer egfr 38",
        help="Retrieval query to test.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    rules = load_rules()
    graph = GuidelineGraph(rules)
    retriever = GuidelineRetriever(rules)

    print("Rule graph summary:")
    print(" ", graph.summary())
    print("\nConditions in the graph:")
    for cond in sorted(graph.conditions()):
        ids = [r.rule_id for r in graph.rules_for_condition(cond) if r.condition_topic == cond]
        print(f"  {cond}: {ids}")

    print(f"\nRetrieval ({retriever.mode}) for query:\n  {args.query!r}\n")
    for c in retriever.retrieve(args.query, top_k=args.top_k, min_score=0.0):
        print(f"  {c.score:5.2f}  {c.rule_id:24s} {c.title}")


if __name__ == "__main__":
    main()
