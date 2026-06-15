# =====================================================================
#  02_pipeline_with_models.py
# =====================================================================
#
#  The same pipeline as tutorial 01, but now the retrieval step uses real
#  sentence embeddings (Sentence-BERT, all-MiniLM-L6-v2) instead of the toy
#  word-overlap scorer. Everything else (extraction, the rule engine, the
#  safety gate, the explanation) is unchanged, which is the whole point:
#  the model only changes HOW we find the guideline passage, not the shape
#  of the decision.
#
#  Run it with:  python tutorial/02_pipeline_with_models.py
#
#  This tutorial will use the real model if sentence-transformers (and its
#  weights) are available. If they are not, it falls back to the same word
#  overlap as tutorial 01 and tells you so, so the file always runs. To get
#  the real embeddings:
#
#      pip:  python -m pip install sentence-transformers
#      uv:   uv pip install sentence-transformers
#
#  Why embeddings matter here: word overlap only matches shared words, so a
#  query that says "kidney function" would miss a passage that says "renal
#  clearance". Sentence embeddings place both near each other in meaning
#  space, so retrieval is robust to paraphrase. That is exactly the behaviour
#  you want when matching a messy patient description to guideline language.
#
#  Synthetic data only. Not for clinical use.
# =====================================================================

import re


# ---------------------------------------------------------------------
# The note and the rule base are the same as tutorial 01
# ---------------------------------------------------------------------
NOTE = """
A 64-year-old man was diagnosed with stage IV non-small cell lung cancer.
No molecular profiling has been performed yet.
Recent eGFR was 38.
No known drug allergies.
"""

RULES = [
    {
        "id": "LUNG-MOLECULAR",
        "recommend": "Order broad molecular profiling before first-line therapy.",
        "strength": "strong",
        "conditions": {"condition": "non-small cell lung cancer", "stage_in": ["III", "IV"]},
        "text": ("In advanced non-small cell lung cancer, broad molecular profiling "
                 "is recommended before first-line systemic therapy, covering EGFR, "
                 "ALK, ROS1, and PD-L1. Applies to stage III and IV disease."),
    },
    {
        "id": "RENAL-DOSE-REVIEW",
        "recommend": "Review and adjust the dose of renally cleared drugs.",
        "strength": "strong",
        "conditions": {"measurement_lt": {"egfr": 45}},
        "text": ("Reduced kidney function lowers drug clearance. When eGFR is below "
                 "45, review and adjust the dose of renally cleared agents and avoid "
                 "nephrotoxic combinations."),
    },
    {
        "id": "DEP-FIRSTLINE",
        "recommend": "Offer psychotherapy, an antidepressant, or both.",
        "strength": "strong",
        "conditions": {"condition": "depression", "min_age": 18, "measurement_ge": {"phq9": 10}},
        "text": ("For adults with moderate depression (PHQ-9 of 10 or above), "
                 "first-line options are psychotherapy, an antidepressant, or both."),
    },
]


# ---------------------------------------------------------------------
# STEP 1: extraction (unchanged from tutorial 01)
# ---------------------------------------------------------------------
def extract(note_text):
    low = note_text.lower()
    state = {"condition": None, "stage": None, "age": None,
             "measurements": {}, "allergies": []}
    for cue, canonical in [
        ("non-small cell lung cancer", "non-small cell lung cancer"),
        ("lung cancer", "non-small cell lung cancer"),
        ("depression", "depression"),
    ]:
        if cue in low:
            state["condition"] = canonical
            break
    m = re.search(r"(\d{1,3})[ -]year[ -]old", low)
    if m:
        state["age"] = int(m.group(1))
    m = re.search(r"stage\s+(iv|iii|ii|i|[1-4])", low)
    if m:
        state["stage"] = {"1": "I", "2": "II", "3": "III", "4": "IV"}.get(m.group(1), m.group(1).upper())
    m = re.search(r"egfr\s*(?:of|was|=|:)?\s*(\d{1,3})", low)
    if m:
        state["measurements"]["egfr"] = float(m.group(1))
    m = re.search(r"phq[- ]?9[^0-9]{0,12}(\d{1,2})", low)
    if m:
        state["measurements"]["phq9"] = float(m.group(1))
    if "no known" not in low:
        for m in re.finditer(r"allerg\w*\s+to\s+([a-z]+)", low):
            state["allergies"].append(m.group(1))
    return state


# ---------------------------------------------------------------------
# STEP 2: the reasoning engine (unchanged from tutorial 01)
# ---------------------------------------------------------------------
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
# STEP 3: retrieval, now with a real embedding model (this is the change)
# ---------------------------------------------------------------------
# We try to load Sentence-BERT. If it is there, we embed the guideline
# passages once and the patient query at run time, and rank passages by
# cosine similarity. If it is not there, we fall back to the same word
# overlap as tutorial 01, so this file always runs.
class Retriever:
    def __init__(self, rules):
        self.rules = rules
        self.model = None
        self.passage_vectors = None
        self._try_load()

    def _try_load(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            passages = [r["text"] for r in self.rules]
            self.passage_vectors = self.model.encode(
                passages, convert_to_numpy=True, normalize_embeddings=True)
            print("      retrieval mode: embeddings (all-MiniLM-L6-v2)")
        except Exception as exc:
            print(f"      retrieval mode: lexical fallback ({type(exc).__name__}: sentence-transformers not available)")
            self.model = None

    @property
    def mode(self):
        return "embedding" if self.model is not None else "lexical"

    def score(self, query, rule_index):
        if self.model is not None:
            import numpy as np
            q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
            return float(np.dot(self.passage_vectors[rule_index], q))
        # lexical fallback: word overlap (same as tutorial 01)
        qt = set(re.findall(r"[a-z0-9]+", query.lower()))
        tt = set(re.findall(r"[a-z0-9]+", self.rules[rule_index]["text"].lower()))
        if not qt or not tt:
            return 0.0
        return len(qt & tt) / len(qt | tt)


def state_to_query(state):
    parts = []
    if state["condition"]:
        parts.append(state["condition"])
    if state["stage"]:
        parts.append("stage " + state["stage"])
    parts += list(state["measurements"].keys())
    return " ".join(parts)


def ground(fired, state, retriever):
    query = state_to_query(state)
    for item in fired:
        idx = next(i for i, r in enumerate(RULES) if r["id"] == item["rule"]["id"])
        score = retriever.score(query, idx)
        item["citation"] = {"id": item["rule"]["id"], "score": score,
                            "snippet": item["rule"]["text"].split(".")[0] + "."}
    return fired


# ---------------------------------------------------------------------
# STEP 4: safety (unchanged from tutorial 01)
# ---------------------------------------------------------------------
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
# STEP 5: explain (unchanged from tutorial 01)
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
    print("  GuideTwin tutorial 2: with a real retrieval model")
    print("=" * 60)

    print("\nLoading the retriever ...")
    retriever = Retriever(RULES)

    print("\nThe clinical note:")
    print(NOTE.strip())

    state = extract(NOTE)
    print("\n[1] Extracted patient state:")
    for k, v in state.items():
        print(f"      {k}: {v}")

    fired = reason(state)
    print(f"\n[2] {len(fired)} rule(s) fired.")

    fired = ground(fired, state, retriever)
    print(f"\n[3] Grounded each rule with the {retriever.mode} retriever.")

    fired, findings = safety(fired, state)
    print(f"\n[4] Safety: {len(findings)} block-level finding(s).")

    print("\n[5] Recommendations (traceable):")
    for item in fired:
        print("   -", explain(item))

    print("\nThe takeaway: swapping word overlap for Sentence-BERT changed only the")
    print("retrieval step. The structured reasoning and the safety gate are identical,")
    print("which is what keeps the decision auditable no matter how retrieval is done.")
    print("\nIn the full project this same idea lives in")
    print("src/guidetwin/knowledge/retriever.py, with the lexical scorer as a built-in")
    print("fallback so the tests and the demo always run offline.")
