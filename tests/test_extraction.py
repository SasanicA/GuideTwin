"""Tests for the schema and the rule-based extractor.

These cover the deterministic extraction path (no Ollama, no downloads), plus the
small validators on the patient state, so they run anywhere.
"""

from __future__ import annotations

import pytest

from guidetwin.extraction import StateExtractor
from guidetwin.schema import PatientState, Severity, Strength


# --- schema -----------------------------------------------------------
def test_sex_is_normalized():
    s = PatientState(patient_id="p", sex="Woman")
    assert s.sex == "female"
    s2 = PatientState(patient_id="p", sex="M")
    assert s2.sex == "male"


def test_medications_and_allergies_lowercased():
    s = PatientState(patient_id="p", medications=["Sertraline", " Amlodipine "], allergies=["Penicillin"])
    assert s.medications == ["sertraline", "amlodipine"]
    assert s.allergies == ["penicillin"]


def test_allergy_and_medication_helpers():
    s = PatientState(patient_id="p", medications=["sertraline"], allergies=["penicillin"])
    assert s.has_medication("sertraline")
    assert s.is_allergic_to("penicillin")
    assert not s.is_allergic_to("aspirin")


def test_enums_exist():
    assert Severity.BLOCK.value == "block"
    assert Strength.STRONG.value == "strong"


# --- extraction (rule-based) -----------------------------------------
def test_extract_lung_cancer_state():
    text = (
        "A 64-year-old man was diagnosed with stage IV non-small cell lung cancer. "
        "Recent eGFR was 38. No known drug allergies."
    )
    state = StateExtractor(prefer_llm=False).extract("p1", text)
    assert state.age == 64
    assert state.sex == "male"
    assert state.condition == "non-small cell lung cancer"
    assert state.stage == "IV"
    assert state.measurements.get("egfr") == 38.0
    assert state.allergies == []


def test_extract_depression_phq9_and_no_suicidal_flag():
    text = (
        "A 22-year-old patient with depression scored 16 on PHQ-9. "
        "There is no current suicidal ideation."
    )
    state = StateExtractor(prefer_llm=False).extract("p4", text)
    assert state.condition == "depression"
    assert state.age == 22
    assert state.measurements.get("phq9") == 16.0
    # "no current suicidal ideation" must NOT set the flag
    assert state.flags.get("suicidal_ideation", False) is False


def test_extract_sets_suicidal_flag_when_present():
    text = "Patient with depression expressed active suicidal ideation. PHQ-9 was 21."
    state = StateExtractor(prefer_llm=False).extract("p5", text)
    assert state.flags.get("suicidal_ideation") is True
    assert state.measurements.get("phq9") == 21.0


def test_extract_allergy_named():
    text = "A 54-year-old woman with breast cancer has an allergy to penicillin."
    state = StateExtractor(prefer_llm=False).extract("p2", text)
    assert "penicillin" in state.allergies


def test_extract_longest_condition_wins():
    text = "Patient with non-small cell lung cancer."
    state = StateExtractor(prefer_llm=False).extract("p", text)
    # should resolve to the full label, not the shorter "lung cancer"
    assert state.condition == "non-small cell lung cancer"


@pytest.mark.parametrize(
    "text,expected_stage",
    [
        ("stage III colorectal cancer", "III"),
        ("Stage 4 disease", "IV"),
        ("stage II breast cancer", "II"),
    ],
)
def test_stage_parsing(text, expected_stage):
    state = StateExtractor(prefer_llm=False).extract("p", text)
    assert state.stage == expected_stage
