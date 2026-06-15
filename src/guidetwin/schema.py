"""Data model for the whole pipeline.

We use Pydantic v2 for the same two reasons OncoTimeline does: it validates the
structure that comes back from the extractor (so a malformed LLM response becomes
a clean, catchable error instead of a mystery crash later), and it gives us free
serialization to and from JSON for the exports and the app.

Keeping the schema in one place means every module agrees on what a "patient
state", a "rule", and a "recommendation" are, which avoids the classic bug where
two stages quietly disagree about field names.

The three objects that travel through the pipeline are:

  PatientState   what we know about the patient, after extraction.
  GuidelineRule  one machine-readable rule lifted from a guideline document.
  Recommendation what the system suggests, with the rule and facts behind it.

Plus two supporting objects: SafetyFinding (one issue the safety layer raised) and
AgentTrace (the ordered log of what the orchestrator did).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    """How strongly a safety finding should be treated."""

    INFO = "info"
    WARNING = "warning"
    BLOCK = "block"  # a block means the recommendation must not be surfaced as is


class Strength(str, Enum):
    """A coarse strength label for a recommendation, in the spirit of guideline
    grading (strong / conditional). It is illustrative, not a real GRADE rating."""

    STRONG = "strong"
    CONDITIONAL = "conditional"
    INFORMATIONAL = "informational"


class PatientState(BaseModel):
    """Everything the pipeline knows about one patient after extraction.

    The free-text fields (``problems``, ``findings``) carry the messy clinical
    language; the structured fields carry the few values a guideline rule actually
    tests against. Optional fields are genuinely optional: a note may simply not
    mention an ejection fraction, and "not mentioned" is different from "normal".
    """

    patient_id: str

    # Structured, queryable facts. These are what the rules read.
    age: Optional[int] = None
    sex: Optional[str] = None  # "male" | "female" | None
    condition: Optional[str] = None  # a canonical condition label, set by extraction
    stage: Optional[str] = None  # e.g. cancer stage, where it applies

    # A small bag of named numeric measurements (e.g. {"egfr": 38, "ldh": 280}).
    measurements: Dict[str, float] = Field(default_factory=dict)

    # Named yes/no flags the rules can test (e.g. {"pregnant": True}).
    flags: Dict[str, bool] = Field(default_factory=dict)

    # Current medications and known allergies, lower-cased on the way in.
    medications: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)

    # The free-text problem list and findings, kept so explanations can quote the
    # source language and so harmonization has something to map.
    problems: List[str] = Field(default_factory=list)
    findings: List[str] = Field(default_factory=list)

    # The raw note, kept for traceability.
    source_text: Optional[str] = None

    @field_validator("sex")
    @classmethod
    def _normalize_sex(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip().lower()
        if v in {"m", "male", "man"}:
            return "male"
        if v in {"f", "female", "woman"}:
            return "female"
        return v or None

    @field_validator("medications", "allergies")
    @classmethod
    def _lower_list(cls, v: List[str]) -> List[str]:
        return [s.strip().lower() for s in v if s and s.strip()]

    def has_medication(self, name: str) -> bool:
        name = name.lower()
        return any(name in m for m in self.medications)

    def is_allergic_to(self, name: str) -> bool:
        name = name.lower()
        return any(name in a for a in self.allergies)


class GuidelineRule(BaseModel):
    """One machine-readable rule, lifted from a guideline document.

    A rule has a human-readable ``when`` / ``recommend`` pair (what a clinician
    would read in the guideline) and a small, structured ``conditions`` block that
    the reasoner can actually evaluate against a PatientState. Keeping both means
    the rule stays auditable: the structured part is what fires, and the text part
    is what we show and trace back to.
    """

    rule_id: str
    title: str
    condition_topic: str  # the canonical condition this rule is about

    # Plain-language statement, the way it reads in the guideline document.
    when_text: str
    recommend_text: str

    strength: Strength = Strength.CONDITIONAL

    # Structured, evaluable conditions. Each key is a small typed test. The schema
    # is intentionally narrow (this is a teaching subset, not a rules engine):
    #   condition: str                 patient.condition must equal this
    #   min_age / max_age: int         inclusive bounds on age
    #   sex: str                       required sex
    #   measurement_lt / _ge: {name: value}  numeric thresholds
    #   flag_true / flag_false: [name]        required boolean flags
    #   stage_in: [str]                allowed stages
    conditions: Dict[str, Any] = Field(default_factory=dict)

    # The guideline this came from, for the citation in the explanation.
    source: str = "synthetic guideline"
    section: Optional[str] = None

    # Free-text body used by the retriever (so RAG and the graph share one source).
    text: str = ""


class Citation(BaseModel):
    """A single retrieved guideline passage backing a recommendation."""

    rule_id: str
    title: str
    source: str
    section: Optional[str] = None
    score: float = 0.0  # retrieval similarity that surfaced this passage
    snippet: str = ""


class SafetyFinding(BaseModel):
    """One issue raised by the safety layer about a candidate recommendation."""

    check: str  # the name of the check that fired
    severity: Severity
    message: str
    rule_id: Optional[str] = None  # the recommendation this is about, if specific


class Recommendation(BaseModel):
    """A single suggestion produced by the pipeline, with its provenance.

    ``triggered_by`` lists the patient facts that made the rule fire, and
    ``citations`` lists the guideline passages retrieved for it. Together they are
    the "why" behind the recommendation, which is the whole point of the project.
    """

    rule_id: str
    text: str
    strength: Strength
    condition_topic: str

    triggered_by: List[str] = Field(default_factory=list)  # patient-fact strings
    citations: List[Citation] = Field(default_factory=list)
    safety: List[SafetyFinding] = Field(default_factory=list)

    # Set by the safety layer: False means a BLOCK finding suppressed it.
    surfaced: bool = True


class AgentStep(BaseModel):
    """One step the orchestrator took, recorded for the audit trail."""

    name: str
    summary: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class AgentTrace(BaseModel):
    """The ordered log of everything the orchestrator did for one patient.

    This is what makes the run auditable: read it top to bottom and you can see
    exactly which stages ran, what each produced, and why a recommendation did or
    did not end up surfaced.
    """

    patient_id: str
    steps: List[AgentStep] = Field(default_factory=list)

    def add(self, name: str, summary: str, **detail: Any) -> None:
        self.steps.append(AgentStep(name=name, summary=summary, detail=detail))


class DecisionResult(BaseModel):
    """The full output of one pipeline run: state, recommendations, and the trace."""

    patient_id: str
    state: PatientState
    recommendations: List[Recommendation] = Field(default_factory=list)
    safety: List[SafetyFinding] = Field(default_factory=list)
    trace: AgentTrace

    def surfaced(self) -> List[Recommendation]:
        return [r for r in self.recommendations if r.surfaced]
