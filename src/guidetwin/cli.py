"""Console-script entry point for GuideTwin.

This is what the ``guidetwin-demo`` command runs once the package is installed.
It is the same demonstration as the top-level ``demo.py`` script (which simply
calls into here), kept inside the package so it is importable from anywhere, not
only from the repository root.
"""

from __future__ import annotations

from .agent.orchestrator import DecisionAgent
from .config import get_settings
from .data.note_loader import load_notes
from .pipeline import run_pipeline


def main() -> None:
    """Run the full pipeline over every sample note and write the artifacts."""
    settings = get_settings()
    settings.ensure_dirs()

    print("=" * 64)
    print("GuideTwin demo")
    print("=" * 64)

    print("\n[1/2] Building the decision agent (rules, graph, retriever) ...")
    agent = DecisionAgent()
    print(f"      rules loaded       : {len(agent.rules)}")
    print(f"      extraction backend : {'Ollama' if agent.extractor._ollama_available() else 'rule-based'}")
    print(f"      retrieval mode     : {agent.retriever.mode}")
    print(f"      rule graph         : {agent.graph.summary()}")

    print("\n[2/2] Processing notes ...\n")
    for patient_id, text in load_notes():
        result = run_pipeline(patient_id, text, agent=agent)
        decision = result.decision

        print(f"--- {patient_id} ---------------------------------------------")
        print(
            f"  state: condition={decision.state.condition or 'unknown'}, "
            f"stage={decision.state.stage or '-'}, "
            f"measurements={decision.state.measurements or '{}'}"
        )
        for rec in decision.recommendations:
            mark = "[surfaced]" if rec.surfaced else "[held back]"
            cite = rec.citations[0].title if rec.citations else "no citation"
            print(f"  {mark} {rec.rule_id} ({rec.strength.value}): {rec.text[:60]}...")
            print(f"            grounded in: {cite}")
        held = [r for r in decision.recommendations if not r.surfaced]
        if held:
            print(f"  {len(held)} recommendation(s) held back on safety grounds.")
        print(f"  artifacts: {result.json_path.name}, {result.html_path.name}\n")

    print(f"All artifacts written to: {settings.output_dir}")
    print("Open any *_decision.html to see the full traceable report.")


if __name__ == "__main__":
    main()
