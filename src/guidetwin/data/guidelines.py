"""A small, hand-written guideline rule registry.

This is the part that makes the project recognisably clinical rather than just
"some retrieval over text". Each rule carries both halves a real guideline-based
system needs: a plain-language ``when`` / ``recommend`` statement (what a clinician
reads) and a small structured ``conditions`` block (what the reasoner evaluates
against a PatientState).

To be clear for anyone reading the repo: these rules are a small, hand-written
teaching subset written for this project. They are loosely inspired by the shape
of real oncology and mental-health guidance, but the thresholds and wording are
made up. They are NOT a validated guideline source. A real system would ingest
actual guideline documents (for example through a curated, versioned guideline
repository) and would keep provenance, effective dates, and a real grading. The
point here is to show the mechanism: a structured rule that fires on patient
facts, retrieved alongside its source text, and surfaced with a citation.

The free-text ``text`` field is what the RAG retriever indexes, so the retriever
and the rule graph share exactly one source of truth.
"""

from __future__ import annotations

from typing import List

from ..schema import GuidelineRule, Strength

# --- The registry ------------------------------------------------------
# Kept intentionally compact and readable. Extend it by adding GuidelineRule rows.
# Conditions vocabulary (all optional, all ANDed together):
#   condition: str                 patient.condition must equal this
#   min_age / max_age: int         inclusive bounds on age
#   sex: str                       required sex
#   stage_in: [str]                allowed stages
#   measurement_ge / _lt: {k: v}   numeric thresholds on patient.measurements
#   flag_true / flag_false: [str]  required boolean flags

RULES: List[GuidelineRule] = [
    # ---------------------------------------------------------------
    # Lung cancer
    # ---------------------------------------------------------------
    GuidelineRule(
        rule_id="LUNG-MOLECULAR",
        title="Molecular testing in advanced NSCLC",
        condition_topic="non-small cell lung cancer",
        when_text=(
            "For a patient with advanced or metastatic non-small cell lung cancer "
            "(stage III or IV)."
        ),
        recommend_text=(
            "Order broad molecular profiling (including EGFR, ALK, ROS1, and PD-L1) "
            "before selecting first-line systemic therapy, so that targeted options "
            "are not missed."
        ),
        strength=Strength.STRONG,
        conditions={
            "condition": "non-small cell lung cancer",
            "stage_in": ["III", "IV"],
        },
        source="Synthetic Oncology Guideline (teaching subset)",
        section="NSCLC / systemic therapy",
        text=(
            "In advanced non-small cell lung cancer, broad molecular profiling is "
            "recommended before first-line systemic therapy. Testing should cover "
            "common actionable drivers such as EGFR, ALK, and ROS1, and PD-L1 "
            "expression should be assessed to inform immunotherapy decisions. "
            "Starting systemic therapy without molecular results risks missing a "
            "targetable alteration. Applies to stage III and stage IV disease."
        ),
    ),
    GuidelineRule(
        rule_id="LUNG-IO-CONTRAINDICATION",
        title="Caution with immunotherapy and active autoimmune disease",
        condition_topic="non-small cell lung cancer",
        when_text=(
            "For a lung cancer patient being considered for immune checkpoint "
            "inhibitor therapy who has active autoimmune disease."
        ),
        recommend_text=(
            "Review the immunotherapy decision with caution and involve the relevant "
            "specialist, because checkpoint inhibitors can worsen active autoimmune "
            "conditions."
        ),
        strength=Strength.CONDITIONAL,
        conditions={
            "condition": "non-small cell lung cancer",
            "flag_true": ["autoimmune_active"],
        },
        source="Synthetic Oncology Guideline (teaching subset)",
        section="NSCLC / immunotherapy safety",
        text=(
            "Immune checkpoint inhibitors can exacerbate active autoimmune disease. "
            "In patients with an active autoimmune condition, the decision to start "
            "checkpoint inhibitor therapy should be made cautiously and in "
            "consultation with the relevant specialist, weighing the risk of an "
            "autoimmune flare against the expected oncological benefit."
        ),
    ),
    # ---------------------------------------------------------------
    # Breast cancer
    # ---------------------------------------------------------------
    GuidelineRule(
        rule_id="BREAST-ENDOCRINE",
        title="Endocrine therapy in hormone-receptor-positive breast cancer",
        condition_topic="breast cancer",
        when_text=(
            "For a patient with hormone-receptor-positive breast cancer after "
            "primary treatment."
        ),
        recommend_text=(
            "Offer adjuvant endocrine therapy and plan the expected duration, since "
            "it lowers the risk of recurrence in hormone-receptor-positive disease."
        ),
        strength=Strength.STRONG,
        conditions={
            "condition": "breast cancer",
            "flag_true": ["hormone_receptor_positive"],
        },
        source="Synthetic Oncology Guideline (teaching subset)",
        section="Breast / adjuvant therapy",
        text=(
            "Adjuvant endocrine therapy is recommended for hormone-receptor-positive "
            "breast cancer after primary treatment, because it reduces the risk of "
            "recurrence. The choice of agent and the planned duration depend on "
            "menopausal status and recurrence risk."
        ),
    ),
    GuidelineRule(
        rule_id="BREAST-SURVEILLANCE",
        title="Post-treatment surveillance in breast cancer",
        condition_topic="breast cancer",
        when_text="For a breast cancer patient who has completed primary treatment.",
        recommend_text=(
            "Arrange regular clinical follow-up and annual imaging of the remaining "
            "breast tissue, rather than routine intensive whole-body imaging."
        ),
        strength=Strength.CONDITIONAL,
        conditions={"condition": "breast cancer"},
        source="Synthetic Oncology Guideline (teaching subset)",
        section="Breast / surveillance",
        text=(
            "After completing primary treatment for breast cancer, surveillance "
            "should consist of regular clinical examination and annual mammography "
            "of any remaining breast tissue. Routine intensive whole-body imaging in "
            "asymptomatic patients is not recommended, as it has not been shown to "
            "improve outcomes and increases false positives."
        ),
    ),
    # ---------------------------------------------------------------
    # Colorectal cancer
    # ---------------------------------------------------------------
    GuidelineRule(
        rule_id="CRC-ADJUVANT",
        title="Adjuvant chemotherapy in stage III colorectal cancer",
        condition_topic="colorectal cancer",
        when_text="For a patient with resected stage III colorectal cancer.",
        recommend_text=(
            "Discuss adjuvant chemotherapy after surgery, as it improves survival in "
            "stage III disease."
        ),
        strength=Strength.STRONG,
        conditions={"condition": "colorectal cancer", "stage_in": ["III"]},
        source="Synthetic Oncology Guideline (teaching subset)",
        section="Colorectal / adjuvant therapy",
        text=(
            "Adjuvant chemotherapy after curative resection improves survival in "
            "stage III colorectal cancer and should be discussed with the patient. "
            "The regimen and duration depend on patient fitness and risk features."
        ),
    ),
    # ---------------------------------------------------------------
    # Renal-dose safety (cross-cutting, oncology supportive care)
    # ---------------------------------------------------------------
    GuidelineRule(
        rule_id="RENAL-DOSE-REVIEW",
        title="Dose review in reduced kidney function",
        condition_topic="general",
        when_text=(
            "For any patient with reduced kidney function (eGFR below 45) who is on "
            "renally cleared therapy."
        ),
        recommend_text=(
            "Review and adjust the dose of renally cleared drugs and avoid "
            "nephrotoxic combinations, because reduced clearance raises the risk of "
            "toxicity."
        ),
        strength=Strength.STRONG,
        conditions={"measurement_lt": {"egfr": 45.0}},
        source="Synthetic Supportive Care Guideline (teaching subset)",
        section="Supportive care / renal dosing",
        text=(
            "Reduced kidney function lowers the clearance of many drugs and their "
            "metabolites. When the estimated glomerular filtration rate is below 45, "
            "the dose of renally cleared agents should be reviewed and adjusted, and "
            "nephrotoxic combinations should be avoided, to reduce the risk of "
            "accumulation and toxicity."
        ),
    ),
    # ---------------------------------------------------------------
    # Depression (mental health, the second ResPECT domain)
    # ---------------------------------------------------------------
    GuidelineRule(
        rule_id="DEP-FIRSTLINE",
        title="First-line treatment of moderate depression",
        condition_topic="depression",
        when_text=(
            "For an adult with moderate major depressive disorder (for example a "
            "PHQ-9 score of 10 or above)."
        ),
        recommend_text=(
            "Offer evidence-based psychotherapy, an antidepressant, or both, chosen "
            "together with the patient based on preference and prior response."
        ),
        strength=Strength.STRONG,
        conditions={
            "condition": "depression",
            "min_age": 18,
            "measurement_ge": {"phq9": 10.0},
        },
        source="Synthetic Mental Health Guideline (teaching subset)",
        section="Depression / first-line",
        text=(
            "For adults with moderate major depressive disorder, first-line options "
            "include evidence-based psychotherapy, antidepressant medication, or a "
            "combination. The choice should be shared with the patient and take into "
            "account symptom severity, prior treatment response, and preference. A "
            "PHQ-9 score of 10 or above is consistent with at least moderate "
            "severity."
        ),
    ),
    GuidelineRule(
        rule_id="DEP-SUICIDE-RISK",
        title="Safety review when suicide risk is flagged",
        condition_topic="depression",
        when_text=(
            "For any patient whose record flags active suicidal ideation or intent."
        ),
        recommend_text=(
            "Carry out an urgent safety assessment with a qualified clinician before "
            "any routine treatment step, and follow local crisis pathways."
        ),
        strength=Strength.STRONG,
        conditions={"flag_true": ["suicidal_ideation"]},
        source="Synthetic Mental Health Guideline (teaching subset)",
        section="Depression / safety",
        text=(
            "Active suicidal ideation or intent requires an urgent safety assessment "
            "by a qualified clinician and takes priority over routine treatment "
            "steps. Local crisis and escalation pathways should be followed. This is "
            "a safety-critical situation, not a routine outpatient decision."
        ),
    ),
    GuidelineRule(
        rule_id="DEP-SSRI-AGE-CAUTION",
        title="Extra caution with antidepressants in young patients",
        condition_topic="depression",
        when_text=(
            "For a patient under 25 starting an antidepressant."
        ),
        recommend_text=(
            "Arrange close follow-up in the first weeks of treatment, since younger "
            "patients warrant closer monitoring after starting an antidepressant."
        ),
        strength=Strength.CONDITIONAL,
        conditions={"condition": "depression", "max_age": 24},
        source="Synthetic Mental Health Guideline (teaching subset)",
        section="Depression / monitoring",
        text=(
            "Patients under 25 who start an antidepressant warrant closer monitoring "
            "in the early weeks of treatment. Arrange close follow-up to review "
            "response, side effects, and any change in mood or safety, especially "
            "soon after starting or changing the dose."
        ),
    ),
]


def all_rules() -> List[GuidelineRule]:
    """Return every rule in the registry."""
    return RULES


def rules_by_topic(topic: str) -> List[GuidelineRule]:
    """Return rules whose condition_topic matches (case-insensitive)."""
    topic = topic.lower()
    return [r for r in RULES if r.condition_topic.lower() == topic]
