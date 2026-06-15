"""End-to-end pipeline orchestration.

One function, run_pipeline(), wires the agent together for a single note so that
demo.py, the tests, and the app all share exactly the same code path. The agent
does the real work; this layer just owns where the outputs go.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .agent.orchestrator import DecisionAgent
from .config import get_settings
from .explain.report import write_decision_html
from .schema import DecisionResult


@dataclass
class PipelineResult:
    decision: DecisionResult
    json_path: Path | None = None
    html_path: Path | None = None


def run_pipeline(
    patient_id: str,
    note_text: str,
    agent: Optional[DecisionAgent] = None,
    write_outputs: bool = True,
) -> PipelineResult:
    """Run the full decision pipeline for one note, optionally writing artifacts."""
    settings = get_settings()
    agent = agent or DecisionAgent()

    decision = agent.run(patient_id, note_text)
    result = PipelineResult(decision=decision)

    if write_outputs:
        out = settings.output_dir
        out.mkdir(parents=True, exist_ok=True)
        result.json_path = _write_json(decision, out / f"{patient_id}_decision.json")
        result.html_path = write_decision_html(decision, out / f"{patient_id}_decision.html")

    return result


def _write_json(decision: DecisionResult, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(decision.model_dump_json(indent=2), encoding="utf-8")
    return path
