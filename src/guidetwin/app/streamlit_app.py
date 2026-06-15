"""A small Streamlit viewer for GuideTwin.

Paste or pick a synthetic patient note, run the decision pipeline, and see the
extracted state, the recommendations with their triggers and guideline citations,
the safety findings, and the agent trace. The interesting part is that every
recommendation is traceable: you can see the patient facts that fired the rule and
the guideline passage that grounds it, side by side.

This is a Streamlit app, so it must be launched with the "streamlit run" command,
not with plain "python". First install the optional app extra, then run it:

    pip:  python -m pip install -e ".[app]"
          streamlit run src/guidetwin/app/streamlit_app.py

    uv:   uv pip install -e ".[app]"
          uv run streamlit run src/guidetwin/app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when Streamlit runs this file directly.
_HERE = Path(__file__).resolve()
_SRC_ROOT = _HERE.parents[2]  # .../src
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Streamlit is an optional dependency (the "app" extra). If it is missing, or if
# the file was launched with plain "python", explain the right command instead of
# dumping a raw import error.
try:
    import streamlit as st  # noqa: E402
except ModuleNotFoundError:
    print("Streamlit is not installed. It is an optional extra. Install it and then")
    print("launch this file with the 'streamlit run' command (not plain python):\n")
    print("  pip:  python -m pip install -e \".[app]\"")
    print("        streamlit run src/guidetwin/app/streamlit_app.py\n")
    print("  uv:   uv pip install -e \".[app]\"")
    print("        uv run streamlit run src/guidetwin/app/streamlit_app.py")
    sys.exit(1)

from guidetwin.agent.orchestrator import DecisionAgent  # noqa: E402
from guidetwin.config import get_settings  # noqa: E402
from guidetwin.data.note_loader import load_notes  # noqa: E402
from guidetwin.explain.narrative import explain_recommendation, summarize_decision  # noqa: E402

_SEVERITY_COLOR = {"info": "#5c6bc0", "warning": "#e08600", "block": "#b00020"}


@st.cache_resource(show_spinner="Loading GuideTwin (rules, graph, retriever) ...")
def load_agent():
    """Build the decision agent once (loads the rules, graph, and retriever)."""
    return DecisionAgent()


@st.cache_data(show_spinner=False)
def load_sample_notes():
    try:
        return dict(load_notes())
    except Exception:
        return {}


def main() -> None:
    st.set_page_config(page_title="GuideTwin", layout="wide")
    st.title("GuideTwin: guideline-aware decision support (synthetic)")
    st.caption("Synthetic data only. A research prototype against a hand-written guideline subset, not for clinical use.")

    with st.spinner("Loading GuideTwin (rules, graph, retriever) ..."):
        agent = load_agent()
        samples = load_sample_notes()

    # Sidebar: choose a sample note or write your own.
    st.sidebar.markdown("**Patient note**")
    names = ["(write my own)"] + sorted(samples.keys())
    choice = st.sidebar.selectbox("Sample note", names)
    default_text = samples.get(choice, "") if choice != "(write my own)" else (
        "A 64-year-old man was diagnosed with stage IV non-small cell lung cancer.\n"
        "No molecular profiling has been performed yet. Recent eGFR was 38."
    )
    note = st.sidebar.text_area("Note text", value=default_text, height=220)
    patient_id = choice if choice != "(write my own)" else "custom_patient"
    run = st.sidebar.button("Run decision", type="primary")

    st.sidebar.markdown(f"Retrieval mode: `{agent.retriever.mode}`")
    st.sidebar.caption(
        "Embedding mode needs sentence-transformers; otherwise a transparent "
        "lexical scorer is used. Both are offline."
    )

    if not run:
        st.info("Pick a sample note or write your own in the sidebar, then click Run decision.")
        return

    with st.spinner("Running the decision pipeline ..."):
        decision = agent.run(patient_id, note)

    st.subheader("Summary")
    st.write(summarize_decision(decision))

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Recommendations")
        if not decision.recommendations:
            st.write("No recommendations were produced for this note.")
        for rec in decision.recommendations:
            held = "" if rec.surfaced else "  (held back by safety)"
            header = f"{rec.rule_id} - {rec.strength.value}{held}"
            with st.expander(header, expanded=rec.surfaced):
                st.markdown(f"**{rec.text}**")
                if rec.triggered_by:
                    st.markdown("Triggered by: " + ", ".join(rec.triggered_by))
                if rec.citations:
                    c = rec.citations[0]
                    where = c.source + (f" / {c.section}" if c.section else "")
                    st.markdown(f"Guideline: {where} (score {c.score:.2f})")
                    st.caption(c.snippet)
                else:
                    st.markdown(":orange[No guideline passage retrieved (unverified).]")
                for f in rec.safety:
                    st.markdown(
                        f":{'red' if f.severity.value == 'block' else 'orange'}"
                        f"[[{f.severity.value}] {f.message}]"
                    )

    with right:
        st.subheader("Extracted patient state")
        s = decision.state
        st.json(
            {
                "age": s.age,
                "sex": s.sex,
                "condition": s.condition,
                "stage": s.stage,
                "measurements": s.measurements,
                "flags": {k: v for k, v in s.flags.items() if v},
                "medications": s.medications,
                "allergies": s.allergies,
            }
        )

        global_safety = [f for f in decision.safety if f.rule_id is None]
        if global_safety:
            st.subheader("Global safety findings")
            for f in global_safety:
                st.markdown(
                    f":{'red' if f.severity.value == 'block' else 'orange'}"
                    f"[[{f.severity.value}] {f.message}]"
                )

        st.subheader("Agent trace")
        for i, step in enumerate(decision.trace.steps, start=1):
            st.markdown(f"**{i}. {step.name}** - {step.summary}")


main()
