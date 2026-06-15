# GuideTwin

**Guideline-aware clinical decision support, end to end, on synthetic data.**

GuideTwin takes a patient described in free text plus a few structured values,
reads a set of clinical guidelines written in plain language, and produces
recommendations that are *traceable* (you can see the rule that fired and the
patient facts behind it), *grounded* (each recommendation cites the guideline
passage that supports it), and *safety-checked* (hard checks run before anything
is surfaced). A small orchestrator runs the steps in a fixed order and records
everything it did, so the path from note to recommendation is auditable.

GuideTwin is the decision-support piece of a small clinical-AI portfolio: given a
patient state and a guideline, what should be suggested, and why.

> **Not for clinical use.** Everything here is synthetic. The patient notes are
> made up, the guideline rules are a small hand-written teaching subset (not a
> validated guideline source), and no recommendation has been clinically
> validated. This is a research and demonstration project. It is not a medical
> device and must not be used to make decisions about real patients.

![GuideTwin viewer](docs/screenshot.png)

<!-- The Streamlit viewer running on sample patient_001 with embedding retrieval.
     Regenerate by running the app and saving a screenshot to docs/screenshot.png. -->

## What it does

Given one patient note, GuideTwin runs six steps:

1. **Extraction.** Free text becomes a structured `PatientState` (condition,
   stage, age, measurements like eGFR or PHQ-9, flags, medications, allergies).
   This is the only step where a language model is used, and it is optional: a
   local LLM (via Ollama) is tried first if available, with a deterministic
   rule-based parser as the fallback.
2. **Scope.** A small knowledge graph over the rules picks the candidate rules
   worth evaluating for this patient, so the reasoner is not handed the whole
   rule base for every note.
3. **Reason.** A deterministic rule engine evaluates each candidate rule's
   structured conditions against the state and records exactly which facts fired
   it.
4. **Ground (RAG).** A retriever finds the guideline passage that supports each
   fired rule and attaches it as a citation, with a similarity score. The
   retrieval query for a rule is enriched with that rule's dependency facts taken
   from the knowledge graph, so the graph and the retriever work together.
5. **Safety.** Hard checks run over the candidate recommendations: drug-allergy
   conflicts, a contraindication warning, an escalation path when suicide risk is
   flagged, and a grounding check. A blocking finding suppresses a recommendation.
6. **Explain.** Each recommendation is turned into a plain-language explanation
   that names the suggestion, the patient facts that triggered it, and the
   guideline passage that backs it.

## What a recommendation is, and is not

A surfaced recommendation is **a guideline rule that matched this patient's
structured facts, with the supporting guideline passage attached.** It is *not* a
prediction, a diagnosis, or advice. The strength label (strong / conditional) is
illustrative and is not a real GRADE rating. The retrieval score shows how well
the patient context matched the guideline text; it is only meaningful relative to
other passages in this small corpus.

## How to run

The demo works with **nothing installed beyond the core dependencies**: if Ollama
is not running it uses the rule-based extractor, and if Sentence-BERT is not
installed it uses a built-in lexical retriever. So the steps below always produce
output offline.

Pick one of the two tracks below (uv or pip) and stay on it. The commands are the
same idea in both; only the tool differs.

### Track A: with uv (recommended)

```bash
uv venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
uv pip install -e .
uv run python demo.py
```

### Track B: with pip

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
python -m pip install -e .
python demo.py
```

Either way you should see a short summary per patient printed to the terminal, and
two files per patient written into `examples/output/`.

### Optional: real sentence embeddings for retrieval (RAG)

By default retrieval uses a built-in lexical scorer, which needs no download. To
use real sentence embeddings (`all-MiniLM-L6-v2`) instead:

```bash
uv pip install -e ".[embeddings]"          # uv
# python -m pip install -e ".[embeddings]" # pip
```

After installing it, **just run the demo again** (or the app); there is no extra
flag to set. The retriever picks up the model automatically, and you will see
`retrieval mode: embedding` in the output instead of `lexical`. The first run
downloads the model (about 80 MB), so it needs internet that one time; after that
it works offline. If the download cannot happen (no internet, or a firewall), the
retriever quietly falls back to the lexical scorer and still runs.

```bash
uv run python demo.py            # uv
# python demo.py                 # pip
```

#### Lexical fallback vs embeddings: what actually changes

Switching from the lexical fallback to real embeddings does not change the
medicine. Across all five sample patients the same rules fire, in the same order,
with the same triggers, and the same surfaced or held-back outcomes. The only
thing that changes is the retrieval score, which is uniformly higher with
embeddings because the model matches meaning rather than shared words. The ranking
and the decision stay the same. This is the intended behaviour: the offline
fallback is faithful, and embeddings mainly sharpen the grounding confidence.

The table below is the actual retrieval score for each fired rule under both
modes, from the same sample run:

| Patient | Rule | Decision | Lexical score | Embedding score |
| --- | --- | --- | --- | --- |
| patient_001 | LUNG-MOLECULAR | surfaced | 0.38 | 0.52 |
| patient_001 | RENAL-DOSE-REVIEW | surfaced | 0.17 | 0.39 |
| patient_002 | BREAST-ENDOCRINE | surfaced | 0.57 | 0.64 |
| patient_002 | BREAST-SURVEILLANCE | surfaced | 0.18 | 0.33 |
| patient_003 | CRC-ADJUVANT | surfaced | 0.32 | 0.48 |
| patient_004 | DEP-FIRSTLINE | surfaced | 0.16 | 0.58 |
| patient_004 | DEP-SSRI-AGE-CAUTION | surfaced | 0.05 | 0.33 |
| patient_005 | DEP-FIRSTLINE | held back (safety) | 0.14 | 0.54 |
| patient_005 | DEP-SUICIDE-RISK | surfaced | 0.33 | 0.63 |

Every score goes up, no decision changes, and the order within each patient is
preserved. The same numbers as a bar chart (each `#` is 0.02; `*` marks the one
recommendation held back on safety grounds):

```text
score 0.0                            0.64   (each # = 0.02)
p1 LUNG-MOLECULAR     lex 0.38 |###################             |
                      emb 0.52 |##########################      |
p1 RENAL-DOSE-REVIEW  lex 0.17 |########                        |
                      emb 0.39 |####################            |
p2 BREAST-ENDOCRINE   lex 0.57 |############################    |
                      emb 0.64 |################################|
p2 BREAST-SURVEILL.   lex 0.18 |#########                       |
                      emb 0.33 |################                |
p3 CRC-ADJUVANT       lex 0.32 |################                |
                      emb 0.48 |########################        |
p4 DEP-FIRSTLINE      lex 0.16 |########                        |
                      emb 0.58 |#############################   |
p4 DEP-SSRI-AGE-CAUT  lex 0.05 |##                              |
                      emb 0.33 |################                |
p5 DEP-FIRSTLINE*     lex 0.14 |#######                         |
                      emb 0.54 |###########################     |
p5 DEP-SUICIDE-RISK   lex 0.33 |################                |
                      emb 0.63 |################################|
```

One knock-on effect is worth knowing: the safety layer raises a `weak_grounding`
warning when the best supporting passage scores below the retrieval threshold
(0.15 by default). Because embedding scores are higher, a recommendation flagged as
weakly grounded under the lexical fallback can clear the threshold under embeddings
and lose that warning. This actually happens here: patient_004's
`DEP-SSRI-AGE-CAUTION` scores 0.05 under the lexical fallback (below 0.15, so it is
flagged as low confidence) but 0.33 with embeddings (no warning). The
recommendation itself is identical in both runs; only the confidence note differs.

### Optional: the Streamlit viewer

```bash
uv pip install -e ".[app]"                              # uv
uv run streamlit run src/guidetwin/app/streamlit_app.py
```

```bash
python -m pip install -e ".[app]"                       # pip
streamlit run src/guidetwin/app/streamlit_app.py
```

Pick a sample note or paste your own, click Run, and see the recommendations with
their triggers and citations, the extracted state, the safety findings, and the
agent trace side by side.

Two small notes about the first launch:

- The very first time you run Streamlit it may ask for an email address. This is
  Streamlit's own prompt, not part of GuideTwin. You can leave it blank and press
  Enter to continue. The project also ships a small Streamlit config
  (`.streamlit/config.toml`) that turns this prompt off, so on a fresh checkout you
  should not be asked at all.
- The app loads the rules, the graph, and the retriever once on startup, so the
  first page takes a moment before the sidebar appears. A loading spinner is shown
  while this happens.

### Optional: an LLM for extraction

If you have [Ollama](https://ollama.com) running locally with a model pulled (for
example `ollama pull gemma3`), GuideTwin will use it for the extraction step
automatically. Point it elsewhere with `GUIDETWIN_OLLAMA_HOST` and
`GUIDETWIN_OLLAMA_MODEL`. Nothing leaves your machine.

### Run the tests

```bash
uv pip install -e ".[dev]"               # uv
uv run pytest
```

```bash
python -m pip install -e ".[dev]"        # pip
pytest
```

The tests run fully offline: no network, no model downloads.

### Troubleshooting

- **A long list of `torchvision` "ModuleNotFoundError" lines when launching the
  app.** These are harmless. They come from Streamlit's file watcher inspecting
  every `transformers` module it can find (installed as part of the embeddings
  extra), some of which expect `torchvision` for image models GuideTwin never
  uses. The shipped `.streamlit/config.toml` sets the watcher to polling, which
  suppresses them. If you still see them, they do not affect the app: the page
  loads and runs normally.
- **Streamlit asks for an email on first launch.** Leave it blank and press Enter.
  The shipped config disables this prompt on a fresh checkout.
- **`retrieval mode: lexical` even after installing the embeddings extra.** The
  model download needs internet the first time. If it cannot reach the model host,
  the retriever falls back to the lexical scorer on purpose, so the demo never
  hard-fails. Run again once you have a connection.

## What the run produces

`python demo.py` processes every note in `data/patients/` and writes two files per
patient into `examples/output/`:

- `<patient>_decision.json`: the full result (state, recommendations with triggers
  and citations, safety findings, and the agent trace) as JSON.
- `<patient>_decision.html`: a self-contained, readable report of the same thing.

If you want to see what these look like without running anything, a committed
snapshot of all five patients (generated with embedding retrieval) is in
`examples/sample_output/`. Open any `*_decision.html` in a browser.

## How the pipeline works

```mermaid
flowchart TD
    A[Patient note<br/>free text] --> B[Extraction<br/>LLM optional, rules fallback]
    B --> C[Scope<br/>knowledge graph]
    C --> D[Reason<br/>rule engine]
    D --> E[Ground / RAG<br/>retriever + graph facts]
    E --> F[Safety<br/>hard checks]
    F --> G[Explain<br/>traceable recommendation]
    G --> H[(JSON + HTML report)]
```

The design choice that matters: the language model only does the messy
text-to-facts step at the front. The guideline knowledge lives in the rules and
the retrieval, the reasoning is a deterministic rule engine, and the safety layer
has the last word and can veto a recommendation. That separation is what keeps the
output auditable, which is the whole point of decision support that a clinician
could actually inspect.

## Methods and tools

- **Data model:** Pydantic v2, so every stage agrees on the shape of a state, a
  rule, and a recommendation, and malformed model output becomes a clean error.
- **Extraction:** optional local LLM via Ollama (strict JSON prompt, validated
  against the schema) with a deterministic rule-based fallback.
- **Retrieval (RAG):** Sentence-BERT (`all-MiniLM-L6-v2`) cosine similarity over
  the guideline text, with a transparent lexical (TF-IDF cosine) fallback so it
  runs offline.
- **Knowledge graph:** a small NetworkX graph of conditions, rules, and the facts
  each rule depends on, used to pre-filter rules and to enrich retrieval queries.
- **Reasoning:** a deterministic, fully auditable rule engine.
- **Safety:** a set of hard checks with severities (info / warning / block).
- **Orchestration:** a small, deterministic agent with a fixed plan and a full
  audit trace.
- **Viewer:** Streamlit.

## Want to understand the logic first?

Read [`tutorial/`](tutorial/). Two short scripts build the same pipeline on one
page each: `01_pipeline_rules_only.py` (no dependencies, a toy retriever) and
`02_pipeline_with_models.py` (the same flow with real Sentence-BERT). They are the
fastest way to see how the pieces fit before reading the package.

## Limitations (read these)

- The guideline rules are a small, hand-written teaching subset. They are loosely
  inspired by the shape of real oncology and mental-health guidance, but the
  thresholds and wording are made up and are not validated. A real system would
  ingest actual, versioned guideline documents with provenance and effective
  dates.
- The extractor recognises a fixed set of conditions, measurements, and cues. It
  is a demonstration parser, not a clinical NLP system.
- The safety checks are illustrative examples of the *kind* of guardrail a real
  system needs (allergy conflicts, contraindications, escalation, grounding), not
  a complete safety system.
- Retrieval scores are only comparable within this small corpus.
- There is no patient identity, no longitudinal modelling, and no integration with
  any real record system. Inputs are synthetic notes only.

## Sample data

The notes in `data/patients/` are entirely synthetic and were written for this
project to exercise the rules and the safety checks. They do not describe real
people. `data/guidelines/extra_rules.json` shows how to add or override rules from
disk without editing code.

## Author

Sasan Ardaneh. Portfolio: [sasanica.com](https://sasanica.com).

## License

MIT. See [LICENSE](LICENSE).
