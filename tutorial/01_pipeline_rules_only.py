# =====================================================================
#  01_pipeline_rules_only.py
# =====================================================================
#
#  A tiny, dependency-free version of the GuideTwin pipeline. It does the
#  same steps as the full project, but with the simplest possible code, so
#  the whole flow fits on one page and is easy to follow.
#
#  Run it with:  python tutorial/01_pipeline_rules_only.py
#  It needs nothing installed: no torch, no sentence-transformers, no
#  internet. Plain Python.
#
#  The full project replaces two of these simple pieces with real methods:
#     the word-overlap retriever   -> a Sentence-BERT embedding retriever
#     the hard-coded extractor      -> an optional local LLM extractor
#  The shape of the pipeline is identical. This file is the place to
#  understand the logic before reading the model-based version.
#
#  The one idea to take away: a recommendation is only useful if you can
#  trace it back to the rule that fired and the patient facts that fired it,
#  and if a safety check gets the last word. Everything here is built around
#  that triple of suggestion, trigger, and source, plus a safety gate.
#
#  Synthetic data only. Not for clinical use.
# =====================================================================


# ---------------------------------------------------------------------
# STEP 0: the clinical note (free text, as a clinician might write it)
# ---------------------------------------------------------------------
NOTE = """
A 64-year-old man was diagnosed with stage IV non-small cell lung cancer.
No molecular profiling has been performed yet.
Recent eGFR was 38.
No known drug allergies.
"""


# ---------------------------------------------------------------------
# A tiny guideline rule base
# ---------------------------------------------------------------------
# Each rule has a plain-language statement (what a clinician reads) and a
# small "conditions" dict the engine can actually check against the patient
# facts. The "text" is what the retriever searches over. In the full project
# this lives in data/guidelines.py and is a larger hand-written subset.
RULES = [
    {
        "id": "LUNG-MOLECULAR",
        "topic": "non-small cell lung cancer",
        "recommend": "Order broad molecular profiling before first-line therapy.",
        "strength": "strong",
        "conditions": {"condition": "non-small cell lung cancer", "stage_in": ["III", "IV"]},
        "text": ("In advanced non-small cell lung cancer, broad molecular profiling "
                 "is recommended before first-line systemic therapy, covering EGFR, "
                 "ALK, ROS1, and PD-L1. Applies to stage III and IV disease."),
    },
    {
        "id": "RENAL-DOSE-REVIEW",
        "topic": "general",
        "recommend": "Review and adjust the dose of renally cleared drugs.",
        "strength": "strong",
        "conditions": {"measurement_lt": {"egfr": 45}},
        "text": ("Reduced kidney function lowers drug clearance. When eGFR is below "
                 "45, review and adjust the dose of renally cleared agents and avoid "
                 "nephrotoxic combinations."),
    },
    {
        "id": "DEP-FIRSTLINE",
        "topic": "depression",
        "recommend": "Offer psychotherapy, an antidepressant, or both.",
        "strength": "strong",
        "conditions": {"condition": "depression", "min_age": 18, "measurement_ge": {"phq9": 10}},
        "text": ("For adults with moderate depression (PHQ-9 of 10 or above), "
                 "first-line options are psychotherapy, an antidepressant, or both."),
    },
]


# ---------------------------------------------------------------------
# STEP 1: extraction (free text -> a structured patient state)
# ---------------------------------------------------------------------
# We look for a few cues. Every field we set can be traced to the text. In
# the full project this is a deterministic parser with an optional local LLM
# in front of it. Here it is just plain string checks.
def extract(note_text):
    low = note_text.lower()
    state = {"condition": None, "stage": None, "age": None,
             "measurements": {}, "allergies": []}

    # condition (longest match wins, so we check the full label first)
    for cue, canonical in [
        ("non-small cell lung cancer", "non-small cell lung cancer"),
        ("lung cancer", "non-small cell lung cancer"),
        ("breast cancer", "breast cancer"),
        ("depression", "depression"),
    ]:
        if cue in low:
            state["condition"] = canonical
            break

    # age
    import re
    m = re.search(r"(\d{1,3})[ -]year[ -]old", low)
    if m:
        state["age"] = int(m.group(1))

    # stage
    m = re.search(r"stage\s+(iv|iii|ii|i|[1-4])", low)
    if m:
        state["stage"] = {"1": "I", "2": "II", "3": "III", "4": "IV"}.get(m.group(1), m.group(1).upper())

    # measurements
    m = re.search(r"egfr\s*(?:of|was|=|:)?\s*(\d{1,3})", low)
    if m:
        state["measurements"]["egfr"] = float(m.group(1))
    m = re.search(r"phq[- ]?9[^0-9]{0,12}(\d{1,2})", low)
    if m:
        state["measurements"]["phq9"] = float(m.group(1))

    # allergies
    if "no known" not in low:
        for m in re.finditer(r"allerg\w*\s+to\s+([a-z]+)", low):
            state["allergies"].append(m.group(1))

    return state


# ---------------------------------------------------------------------
# STEP 2: the reasoning engine (which rules fire, and why)
# ---------------------------------------------------------------------
# A rule fires only if EVERY condition is met. An absent fact never
# satisfies a condition, because acting on something the note never said
# would be unsafe. We return the reasons so we can explain the decision.
def rule_fires(rule, state):
    c = rule["conditions"]
    reasons = []

    if "condition" in c:
        if state["condition"] != c["condition"]:
            return False, []
        reasons.append(f"condition is {state['condition']}")
    if "min_age" in c:
        if state["age"] is None or state["age"] < c["min_age"]:
            return False, []
        reasons.append(f"age {state['age']} >= {c['min_age']}")
    if "stage_in" in c:
        if state["stage"] not in c["stage_in"]:
            return False, []
        reasons.append(f"stage {state['stage']} in {c['stage_in']}")
    for name, thresh in c.get("measurement_lt", {}).items():
        val = state["measurements"].get(name)
        if val is None or not (val < thresh):
            return False, []
        reasons.append(f"{name} {val} < {thresh}")
    for name, thresh in c.get("measurement_ge", {}).items():
        val = state["measurements"].get(name)
        if val is None or not (val >= thresh):
            return False, []
        reasons.append(f"{name} {val} >= {thresh}")

    if not reasons:
        return False, []
    return True, reasons


def reason(state):
    fired = []
    for rule in RULES:
        ok, reasons = rule_fires(rule, state)
        if ok:
            fired.append({"rule": rule, "reasons": reasons})
    return fired


# ---------------------------------------------------------------------
# STEP 3: retrieval / grounding (find the guideline passage behind a rule)
# ---------------------------------------------------------------------
# This is the toy version of RAG. We score each rule's text against a query
# built from the patient facts using simple word overlap, and attach the
# best-matching passage as the citation. The full project swaps this word
# overlap for Sentence-BERT meaning vectors.
def tokenize(text):
    import re
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def overlap_score(query_tokens, text):
    text_tokens = tokenize(text)
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens | text_tokens)


def state_to_query(state):
    parts = []
    if state["condition"]:
        parts.append(state["condition"])
    if state["stage"]:
        parts.append("stage " + state["stage"])
    parts += list(state["measurements"].keys())
    return " ".join(parts)


def ground(fired, state):
    query_tokens = tokenize(state_to_query(state))
    for item in fired:
        # the citation for a rule is its own passage, scored against the query
        score = overlap_score(query_tokens, item["rule"]["text"])
        item["citation"] = {"id": item["rule"]["id"], "score": score,
                            "snippet": item["rule"]["text"].split(".")[0] + "."}
    return fired


# ---------------------------------------------------------------------
# STEP 4: safety (the last word, can hold a recommendation back)
# ---------------------------------------------------------------------
# A drug-allergy conflict blocks the matching recommendation. This is a tiny
# example of the safety gate; the full project has several checks and an
# escalation path for flagged suicide risk.
DRUG_HINTS = {"endocrine therapy": ["tamoxifen", "letrozole"],
              "chemotherapy": ["cisplatin", "carboplatin"]}


def safety(fired, state):
    findings = []
    for item in fired:
        text = item["rule"]["recommend"].lower()
        item["surfaced"] = True
        for topic, drugs in DRUG_HINTS.items():
            if topic in text:
                for drug in drugs:
                    if any(drug in a for a in state["allergies"]):
                        item["surfaced"] = False
                        findings.append(f"BLOCK {item['rule']['id']}: allergy to {drug}")
    return fired, findings


# ---------------------------------------------------------------------
# STEP 5: explain (the traceable, plain-language recommendation)
# ---------------------------------------------------------------------
def explain(item):
    rule = item["rule"]
    line = f"[{rule['strength']}] {rule['recommend']}"
    line += "  Triggered by: " + ", ".join(item["reasons"]) + "."
    c = item["citation"]
    line += f"  Grounded in {c['id']} (score {c['score']:.2f}): {c['snippet']}"
    if not item["surfaced"]:
        line += "  (held back by a safety check)"
    return line


# ---------------------------------------------------------------------
# Run the whole thing
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  GuideTwin tutorial 1: rules only")
    print("=" * 60)

    print("\nThe clinical note:")
    print(NOTE.strip())

    state = extract(NOTE)
    print("\n[1] Extracted patient state:")
    for k, v in state.items():
        print(f"      {k}: {v}")

    fired = reason(state)
    print(f"\n[2] {len(fired)} rule(s) fired:")
    for item in fired:
        print(f"      {item['rule']['id']}  because {', '.join(item['reasons'])}")

    fired = ground(fired, state)
    print("\n[3] Each fired rule grounded in its guideline passage (word-overlap score).")

    fired, findings = safety(fired, state)
    print(f"\n[4] Safety: {len(findings)} block-level finding(s).")
    for f in findings:
        print(f"      {f}")

    print("\n[5] Recommendations (traceable):")
    for item in fired:
        print("   -", explain(item))

    print("\nThe takeaway: every recommendation carries its trigger and its source,")
    print("and the safety gate can hold one back. The full project keeps this exact")
    print("shape and swaps the word-overlap retriever for real embeddings.")
