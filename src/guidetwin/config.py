"""Central configuration.

Everything you might reasonably want to tweak from the outside lives here, so the
rest of the code never hardcodes a model name or a folder path. Values can be
overridden with environment variables (handy for CI or for pointing at a real
Ollama host), but the defaults are chosen so that ``python demo.py`` just works
with nothing installed beyond the core dependencies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# The project root is two levels up from this file: src/guidetwin/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Frozen so it behaves like a read-only config object."""

    # --- Data locations -------------------------------------------------
    patients_dir: Path = PROJECT_ROOT / "data" / "patients"
    guidelines_dir: Path = PROJECT_ROOT / "data" / "guidelines"
    output_dir: Path = PROJECT_ROOT / "examples" / "output"

    # --- LLM (Ollama) extraction ---------------------------------------
    # If Ollama is running locally we use it; otherwise the extractor falls back
    # to a deterministic rule-based parser so the demo never hard-fails. Clinical
    # text is sensitive, so the LLM path is local and offline by design.
    ollama_host: str = os.environ.get("GUIDETWIN_OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = os.environ.get("GUIDETWIN_OLLAMA_MODEL", "gemma3")
    ollama_timeout_s: float = float(os.environ.get("GUIDETWIN_OLLAMA_TIMEOUT", "60"))
    ollama_retries: int = int(os.environ.get("GUIDETWIN_OLLAMA_RETRIES", "2"))

    # --- Retrieval (RAG) ------------------------------------------------
    # all-MiniLM-L6-v2 is small (~80 MB) and fast. If sentence-transformers or its
    # weights are unavailable, retrieval falls back to a transparent lexical
    # scorer over the same guideline text, so CI and the offline demo always work.
    embedding_model: str = os.environ.get(
        "GUIDETWIN_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    retrieval_top_k: int = int(os.environ.get("GUIDETWIN_TOP_K", "3"))
    retrieval_min_score: float = float(os.environ.get("GUIDETWIN_MIN_SCORE", "0.15"))

    # --- Reasoning ------------------------------------------------------
    # A hard ceiling on how many recommendations one patient can produce, so a
    # broad note cannot flood the output. Purely a demo guardrail.
    max_recommendations: int = int(os.environ.get("GUIDETWIN_MAX_RECS", "8"))

    seed: int = int(os.environ.get("GUIDETWIN_SEED", "42"))

    def ensure_dirs(self) -> None:
        """Create output directories if they do not exist yet."""
        self.output_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (so we build it only once)."""
    return Settings()
