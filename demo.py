"""One-click demo: `python demo.py`.

Runs the full GuideTwin pipeline on every sample note in data/patients/, prints a
short summary per patient, and writes a JSON decision and an HTML report into
examples/output/.

Works with zero external services: if Ollama is not running it uses the
rule-based extractor; if Sentence-BERT is not installed it uses lexical retrieval.
So this script always produces output.

This file just makes the package importable from a fresh checkout (no install
needed) and then calls the same entry point as the ``guidetwin-demo`` command.
"""

from __future__ import annotations

import os
import sys

# Make the package importable straight from a checkout (no install needed).
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from guidetwin.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
