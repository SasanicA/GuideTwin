# GuideTwin tutorials

Two small, self-contained scripts that build up the same pipeline the full
project uses, so you can understand the logic before reading the package.

Read them in order:

1. **`01_pipeline_rules_only.py`** runs the entire decision flow (extract,
   reason, ground, safety, explain) in plain Python with no dependencies and no
   internet. The retriever is a toy word-overlap scorer. Start here.

2. **`02_pipeline_with_models.py`** is the same pipeline with one change: the
   retrieval step uses real sentence embeddings (Sentence-BERT,
   `all-MiniLM-L6-v2`). If the model is not installed it falls back to the toy
   scorer and says so, so it always runs. This shows that the model changes only
   *how* a guideline passage is found, not the shape of the decision.

Run either one directly:

```bash
python tutorial/01_pipeline_rules_only.py
python tutorial/02_pipeline_with_models.py
```

## How the tutorials map to the full project

Each simple piece in the tutorials corresponds to a real module in `src/guidetwin/`:

| Tutorial step        | Full project module                         |
| -------------------- | ------------------------------------------- |
| `extract()`          | `guidetwin/extraction.py`                   |
| the `RULES` list     | `guidetwin/data/guidelines.py`              |
| `rule_fires()`       | `guidetwin/reasoning/engine.py`             |
| `Retriever` / `ground()` | `guidetwin/knowledge/retriever.py`      |
| (rule lookup)        | `guidetwin/knowledge/graph.py`              |
| `safety()`           | `guidetwin/safety/checks.py`                |
| `explain()`          | `guidetwin/explain/narrative.py`            |
| the `__main__` block | `guidetwin/agent/orchestrator.py`           |

The full project adds the things a one-page script leaves out: a validated data
model (Pydantic), an optional local LLM in front of the rule-based extractor, a
small knowledge graph used to pre-filter rules, several safety checks with an
escalation path, an audit trace of every step, HTML and JSON reports, and a
Streamlit viewer.

## A note on the numbers

Everything here is synthetic. The patient notes are made up, the guideline rules
are a small hand-written teaching subset, and the retrieval scores are only
meaningful relative to each other. Nothing in these tutorials is validated
clinical advice.
