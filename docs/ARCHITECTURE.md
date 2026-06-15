# GuideTwin architecture

This is the design companion to the README. The README says what GuideTwin does
and how to run it; this explains why it is built the way it is.

## The one idea

A clinical decision-support recommendation is only useful if a person can inspect
it: which rule fired, on what patient facts, backed by which guideline passage,
and was it safe to surface. GuideTwin is organised entirely around making that
chain explicit and auditable. Every design decision below follows from that.

## Data flow

```
note (free text + structured fields)
  -> extraction        -> PatientState        (the only LLM step, and it is optional)
  -> scope (graph)      -> candidate rules
  -> reason (engine)    -> Recommendations + the facts that triggered each
  -> ground (retriever) -> a guideline Citation per recommendation
  -> safety (checks)    -> SafetyFindings, blocked recommendations suppressed
  -> explain            -> plain-language, traceable text
  => DecisionResult (state + recommendations + safety + an AgentTrace)
```

The orchestrator (`agent/orchestrator.py`) runs these in a fixed order and writes
an `AgentStep` to the trace at each stage. Read the trace top to bottom and you
have the full account of the decision.

## Why the LLM sits only at the front

The language model does exactly one job: turn messy clinical text into a
structured `PatientState`. It never decides what to recommend. That decision is a
deterministic rule engine over a structured state, which means it is reproducible
and inspectable. If you removed the LLM entirely (the default, when Ollama is not
running), the rule-based extractor produces the same kind of state and the rest of
the pipeline is unchanged. Keeping generation at the boundary, and keeping
reasoning and safety deterministic, is the core safety argument of the design.

## The schema is the contract

`schema.py` defines `PatientState`, `GuidelineRule`, `Recommendation`,
`SafetyFinding`, and the `AgentTrace`. Every module imports from here, so the
stages cannot quietly disagree about field names, and a malformed LLM response
becomes a clean Pydantic validation error at the boundary rather than a confusing
failure three stages later. It also gives free JSON serialization for the exports
and the app.

## RAG and the knowledge graph, and how they cooperate

The project deliberately uses **both** a retrieval layer and a graph, because they
answer different questions:

- **Retrieval (`knowledge/retriever.py`)** answers "which guideline text supports
  this?" It embeds the free-text body of every rule (Sentence-BERT, with a lexical
  fallback) and ranks passages by similarity to a query built from the patient
  state. This is the grounding/citation mechanism.
- **The graph (`knowledge/graph.py`)** answers "which rules are even relevant, and
  what does each rule depend on?" It is a small NetworkX graph of conditions,
  rules, and the measurement/flag/stage facts each rule depends on.

They cooperate in two concrete places. First, the graph pre-filters the rule base
to candidates before reasoning, so the engine is not handed every rule for every
note. Second, when grounding a fired rule, the retrieval query is *enriched with
that rule's dependency facts taken from the graph* (for example the renal-dose
rule's query gains "kidney function renal clearance"), so the similarity score
reflects the rule's own subject matter rather than only the patient's headline
condition. That is why a rule that fired on eGFR still retrieves a meaningful
score even though the note only said "eGFR 38".

## Reasoning: deterministic and honest about absence

`reasoning/engine.py` evaluates a rule's structured `conditions` against the
state. Two rules of the engine matter most:

- All conditions are ANDed. A rule fires only if every condition it states is met.
- An absent fact never satisfies a condition. If a rule needs eGFR and the note
  never mentioned it, the rule does not fire. Acting on a value you do not have is
  unsafe, so "unknown" is treated as "not satisfied", never as a pass.

The engine records a human-readable reason for each satisfied condition, which
becomes the `triggered_by` list on the recommendation and, later, the "why" in the
explanation.

## Safety has the last word

`safety/checks.py` runs after reasoning, not inside it, so a safety rule can
override a guideline rule, which is the correct precedence. Findings carry a
severity:

- `info` / `warning` are surfaced alongside the recommendation.
- `block` suppresses the recommendation (its `surfaced` flag is set to false) and
  the explanation says why.

The escalation check is the clearest example: if suicidal ideation is flagged, the
checker raises a global block-level escalation note and holds back routine
mental-health recommendations, so the urgent safety step is not buried under
ordinary treatment advice. The dedicated safety rule (the one that says "do an
urgent safety assessment") is allowed through, because it *is* the escalation.

## The agent is small on purpose

"Agent" here is a component that runs tools in a planned order, records what it
did, and uses each result to choose the next step. It is not an open-ended LLM
agent, and that is deliberate: in a clinical setting you want orchestration to be
fixed, reproducible, and inspectable. The same tool objects the agent calls (the
extractor, retriever, graph, engine, checker) are the ones the unit tests exercise
directly, so the agent adds an audit trail without hiding any logic.

## Extending it

- **Add a rule:** add a `GuidelineRule` to `data/guidelines.py`, or drop a JSON
  file in `data/guidelines/` (it overrides a registry rule with the same id). Give
  it both the plain-language `when`/`recommend` text and a structured `conditions`
  block, and a `text` body for retrieval.
- **Add a measurement or flag:** the extractor's field finders and the rule
  `conditions` vocabulary are the two places to touch. The engine ignores unknown
  condition keys rather than failing, so this is forward-compatible.
- **Add a safety check:** add a method to `SafetyChecker` that returns
  `SafetyFinding`s. Return `block` to suppress, `warning`/`info` to annotate.
- **Swap the retriever or extractor:** both are plain classes with a small
  interface and can be passed into `DecisionAgent`, so a real vector store or a
  different model is a drop-in change.

## What this is not

It is not validated, not a medical device, and not connected to any real data. The
guidelines are a hand-written teaching subset. See the limitations section of the
README.
