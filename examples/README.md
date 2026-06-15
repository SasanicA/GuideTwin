# Examples

Running the demo writes its output here.

```bash
python demo.py
```

This processes every synthetic note in `../data/patients/` and writes two files
per patient into `output/` (created on first run, and git-ignored):

- `<patient>_decision.json`: the complete `DecisionResult` as JSON. It contains
  the extracted patient state, every recommendation with its `triggered_by` facts
  and its guideline `citations`, the `safety` findings, and the full `trace` of
  what the orchestrator did at each step. This is the machine-readable artifact.
- `<patient>_decision.html`: a self-contained, human-readable report of the same
  decision. It opens in any browser with no server and no internet, and lays out
  the state, the recommendations (with their triggers, citations, and any safety
  notes), the global safety findings, the plain-language explanations, and the
  agent trace.

Both are regenerated each run. Nothing here is real or validated: the notes are
synthetic and the guideline rules are a hand-written teaching subset. See the
top-level README for the full caveats.

## Pre-generated sample output

`sample_output/` holds a committed copy of the artifacts for all five sample
patients, generated with embedding retrieval (the `[embeddings]` extra), so you
can see exactly what a run produces without installing or running anything. Open
any `sample_output/<patient>_decision.html` in a browser.

These are a snapshot for reference. Your own `output/` (created when you run the
demo) is the live, regenerated version, and is git-ignored.
