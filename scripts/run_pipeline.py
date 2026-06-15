"""Run the decision pipeline over every sample note and write all artifacts.

    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --patients data/patients --output examples/output
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from guidetwin.agent.orchestrator import DecisionAgent  # noqa: E402
from guidetwin.config import get_settings  # noqa: E402
from guidetwin.data.note_loader import load_notes  # noqa: E402
from guidetwin.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GuideTwin over all sample notes.")
    parser.add_argument("--patients", default=None, help="Directory of .txt notes.")
    parser.add_argument("--output", default=None, help="Where to write artifacts.")
    args = parser.parse_args()

    settings = get_settings()
    if args.output:
        # Settings is frozen; the simplest override is the environment variable
        # the app reads, but for the script we just point ensure_dirs at the path.
        os.environ["GUIDETWIN_OUTPUT"] = args.output
    settings.ensure_dirs()

    agent = DecisionAgent()
    print(f"[guidetwin] rules={len(agent.rules)} retrieval={agent.retriever.mode}")

    notes = load_notes(args.patients)
    for patient_id, text in notes:
        result = run_pipeline(patient_id, text, agent=agent)
        n_surf = len(result.decision.surfaced())
        n_total = len(result.decision.recommendations)
        print(f"  {patient_id}: {n_surf}/{n_total} surfaced -> {result.html_path}")

    print(f"[guidetwin] done. Artifacts in {settings.output_dir}")


if __name__ == "__main__":
    main()
