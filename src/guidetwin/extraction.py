"""Module 1: extract a structured patient state from free text.

Two extraction backends share one interface, exactly as in OncoTimeline:

  * LLM backend (Ollama): builds a strict prompt, calls a local model
    (gemma3 / llama3 / mistral), retries on failure, and validates the returned
    JSON against the Pydantic PatientState schema. Local and offline, because
    clinical text is sensitive and should not leave the machine.

  * Rule-based fallback: a deterministic parser for the common note patterns. It
    exists so the demo always produces output even with no model installed, and so
    the unit tests have something reproducible to check.

The extractor tries the LLM first (if reachable) and falls back automatically.
That mirrors how you would actually de-risk a clinical pipeline: a fast, auditable
rule layer underneath a more capable but less predictable model.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import requests

from .config import Settings, get_settings
from .schema import PatientState

# --- Canonical conditions the rule parser can recognise ----------------
# Surface form -> canonical condition label used by the rules.
_CONDITION_CUES: Dict[str, str] = {
    "non-small cell lung cancer": "non-small cell lung cancer",
    "nsclc": "non-small cell lung cancer",
    "lung cancer": "non-small cell lung cancer",
    "breast cancer": "breast cancer",
    "breast carcinoma": "breast cancer",
    "colorectal cancer": "colorectal cancer",
    "colon cancer": "colorectal cancer",
    "rectal cancer": "colorectal cancer",
    "depression": "depression",
    "major depressive disorder": "depression",
    "depressive disorder": "depression",
}

# Medication names the parser will pick up into the medications list.
_MED_CUES = [
    "amlodipine", "sertraline", "fluoxetine", "citalopram", "cisplatin",
    "carboplatin", "pembrolizumab", "docetaxel", "tamoxifen", "letrozole",
]

# Cue phrases that set boolean flags on the state.
_FLAG_CUES: Dict[str, List[str]] = {
    "suicidal_ideation": ["suicidal ideation", "suicidal intent", "wants to end"],
    "autoimmune_active": ["active autoimmune", "autoimmune flare"],
    "hormone_receptor_positive": [
        "hormone-receptor-positive", "hormone receptor positive", "er positive",
        "er-positive", "estrogen receptor positive",
    ],
    "pregnant": ["pregnant", "pregnancy"],
}

# The strict prompt handed to the local LLM.
_SYSTEM_PROMPT = """You are a clinical information extraction system.
Read the clinical note and extract a single structured patient state.

Return ONLY a JSON object. No prose, no markdown fences. Use these fields:
  "age": integer or null
  "sex": "male" | "female" | null
  "condition": short canonical label or null (e.g. "non-small cell lung cancer",
               "breast cancer", "colorectal cancer", "depression")
  "stage": roman numeral string or null (e.g. "III", "IV")
  "measurements": object of name->number (e.g. {"egfr": 38, "phq9": 16})
  "flags": object of name->boolean (e.g. {"suicidal_ideation": true})
  "medications": array of lowercase drug names
  "allergies": array of lowercase allergen names
  "problems": array of short problem strings
  "findings": array of short finding strings

Example:
{"age":64,"sex":"male","condition":"non-small cell lung cancer","stage":"IV",
 "measurements":{"egfr":38},"flags":{},"medications":["amlodipine"],
 "allergies":[],"problems":["metastatic disease"],"findings":[]}
"""


class StateExtractor:
    """Extracts a PatientState from note text, LLM-first with a rule fallback."""

    def __init__(self, settings: Settings | None = None, prefer_llm: bool = True):
        self.settings = settings or get_settings()
        self.prefer_llm = prefer_llm

    # -- public API -----------------------------------------------------
    def extract(self, patient_id: str, text: str) -> PatientState:
        """Return a validated PatientState for one note."""
        if self.prefer_llm and self._ollama_available():
            try:
                state = self._extract_with_llm(patient_id, text)
                if state is not None:
                    return state
            except Exception as exc:  # noqa: BLE001 - fall back on anything
                print(f"[extractor] LLM extraction failed ({exc}); using rule-based fallback.")
        return self._extract_with_rules(patient_id, text)

    # -- Ollama backend -------------------------------------------------
    def _ollama_available(self) -> bool:
        try:
            r = requests.get(f"{self.settings.ollama_host}/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _extract_with_llm(self, patient_id: str, text: str) -> Optional[PatientState]:
        prompt = f"{_SYSTEM_PROMPT}\n\nClinical note:\n{text}\n\nJSON:"
        last_err: Exception | None = None
        for attempt in range(self.settings.ollama_retries + 1):
            try:
                resp = requests.post(
                    f"{self.settings.ollama_host}/api/generate",
                    json={
                        "model": self.settings.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.0},
                    },
                    timeout=self.settings.ollama_timeout_s,
                )
                resp.raise_for_status()
                raw = resp.json().get("response", "")
                return self._parse_json_state(patient_id, raw, text)
            except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
                last_err = exc
                print(f"[extractor] attempt {attempt + 1} failed: {exc}")
        raise RuntimeError(f"LLM extraction exhausted retries: {last_err}")

    @staticmethod
    def _parse_json_state(patient_id: str, raw: str, source_text: str) -> PatientState:
        """Be forgiving about what the model returns, strict about validation.

        Models love to wrap JSON in fences or add a sentence before it, so we grab
        the first {...} block, parse it, then validate through Pydantic. A bad
        object raises, which the caller catches and falls back from.
        """
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("no JSON object found in model output")
        data = json.loads(match.group(0))
        data["patient_id"] = patient_id
        data["source_text"] = source_text
        return PatientState(**data)

    # -- Rule-based backend --------------------------------------------
    def _extract_with_rules(self, patient_id: str, text: str) -> PatientState:
        """Deterministic parser for the common note shapes.

        It is intentionally transparent: every field it sets can be traced to a
        cue in the text. It does not try to be clever, only predictable.
        """
        low = text.lower()

        age = self._find_age(low)
        sex = self._find_sex(low)
        condition = self._find_condition(low)
        stage = self._find_stage(low)
        measurements = self._find_measurements(low)
        flags = self._find_flags(low)
        medications = [m for m in _MED_CUES if m in low]
        allergies = self._find_allergies(low)
        problems = self._find_problems(low)

        return PatientState(
            patient_id=patient_id,
            age=age,
            sex=sex,
            condition=condition,
            stage=stage,
            measurements=measurements,
            flags=flags,
            medications=medications,
            allergies=allergies,
            problems=problems,
            findings=[],
            source_text=text,
        )

    # -- small field finders -------------------------------------------
    @staticmethod
    def _find_age(low: str) -> Optional[int]:
        m = re.search(r"(\d{1,3})[ -]year[ -]old", low)
        return int(m.group(1)) if m else None

    @staticmethod
    def _find_sex(low: str) -> Optional[str]:
        if re.search(r"\b(woman|female|she|her)\b", low):
            return "female"
        if re.search(r"\b(man|male|\bhe\b|his|him)\b", low):
            return "male"
        return None

    @staticmethod
    def _find_condition(low: str) -> Optional[str]:
        # Longest cue wins, so "non-small cell lung cancer" beats "lung cancer".
        best: Optional[str] = None
        best_len = 0
        for cue, canonical in _CONDITION_CUES.items():
            if cue in low and len(cue) > best_len:
                best, best_len = canonical, len(cue)
        return best

    @staticmethod
    def _find_stage(low: str) -> Optional[str]:
        m = re.search(r"stage\s+(iv|iii|ii|i|[1-4])\b", low)
        if not m:
            return None
        raw = m.group(1)
        mapping = {"1": "I", "2": "II", "3": "III", "4": "IV"}
        return mapping.get(raw, raw.upper())

    @staticmethod
    def _find_measurements(low: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        egfr = re.search(r"egfr\s*(?:of|was|=|:)?\s*(\d{1,3}(?:\.\d+)?)", low)
        if egfr:
            out["egfr"] = float(egfr.group(1))
        # PHQ-9 may be written with the score after the label ("PHQ-9 of 16",
        # "PHQ-9 questionnaire scored 16") or before it ("scored 16 on PHQ-9").
        # Allow a generous window for intervening words, but require the number to
        # be a standalone 1-2 digit token (a PHQ-9 score is 0-27).
        phq = re.search(r"phq[- ]?9\b[^0-9]{0,30}\b(\d{1,2})\b", low)
        if not phq:
            phq = re.search(r"\b(\d{1,2})\b[^0-9]{0,20}phq[- ]?9", low)
        if phq:
            out["phq9"] = float(phq.group(1))
        ldh = re.search(r"\bldh\b[^0-9]{0,12}(\d{2,4})", low)
        if ldh:
            out["ldh"] = float(ldh.group(1))
        return out

    @staticmethod
    def _find_flags(low: str) -> Dict[str, bool]:
        flags: Dict[str, bool] = {}
        for flag, cues in _FLAG_CUES.items():
            if any(c in low for c in cues):
                # "no current suicidal ideation" should not set the flag.
                if flag == "suicidal_ideation" and re.search(
                    r"no (current )?(active )?suicidal", low
                ):
                    continue
                flags[flag] = True
        return flags

    @staticmethod
    def _find_allergies(low: str) -> List[str]:
        if re.search(r"no known (drug )?allerg", low):
            return []
        out: List[str] = []
        for m in re.finditer(r"allerg\w*\s+to\s+([a-z][a-z\- ]+)", low):
            token = m.group(1).strip().split()[0]
            out.append(token)
        return out

    @staticmethod
    def _find_problems(low: str) -> List[str]:
        problems: List[str] = []
        if "metastatic" in low:
            problems.append("metastatic disease")
        if "hypertension" in low:
            problems.append("hypertension")
        if "lymph node" in low:
            problems.append("lymph node involvement")
        return problems
