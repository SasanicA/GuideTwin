"""Module 6: a self-contained HTML report for one patient's decision.

It lays out the extracted patient state, every recommendation with its triggers
and its guideline citation, the safety findings, and the agent trace. The styling
is plain and inline so the file works offline and opens anywhere, matching the
report style used in OncoTimeline. This is a demonstration artifact on synthetic
data, and the page says so.
"""

from __future__ import annotations

import html
from pathlib import Path

from ..schema import DecisionResult, Severity
from .narrative import explain_recommendation, summarize_decision

_SEVERITY_COLOR = {
    Severity.INFO: "#5c6bc0",
    Severity.WARNING: "#e08600",
    Severity.BLOCK: "#b00020",
}


def write_decision_html(result: DecisionResult, path: str | Path) -> Path:
    """Write the decision report to ``path`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = result.state
    summary = html.escape(summarize_decision(result))

    state_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in _state_items(result)
        if v not in (None, [], {}, "")
    )

    rec_blocks = []
    for rec in result.recommendations:
        held = "" if rec.surfaced else " (held back by safety)"
        color = "#0a7d33" if rec.surfaced else "#b00020"
        triggers = "".join(f"<li>{html.escape(t)}</li>" for t in rec.triggered_by)
        cites = "".join(
            f"<li>{html.escape(c.title)} - {html.escape(c.source)}"
            f"{(' / ' + html.escape(c.section)) if c.section else ''} "
            f"(score {c.score:.2f})<br><span class='snip'>{html.escape(c.snippet)}</span></li>"
            for c in rec.citations
        )
        safety = "".join(
            f"<li style='color:{_SEVERITY_COLOR.get(f.severity, '#333')}'>"
            f"[{f.severity.value}] {html.escape(f.message)}</li>"
            for f in rec.safety
        )
        rec_blocks.append(
            f"""
            <div class="rec" style="border-left:5px solid {color}">
              <div class="rec-head">{html.escape(rec.rule_id)} - {html.escape(rec.strength.value)}{held}</div>
              <p>{html.escape(rec.text)}</p>
              <details open><summary>Why (triggered by)</summary><ul>{triggers or '<li>n/a</li>'}</ul></details>
              <details><summary>Guideline citations</summary><ul>{cites or '<li>none retrieved</li>'}</ul></details>
              {('<details open><summary>Safety</summary><ul>' + safety + '</ul></details>') if safety else ''}
            </div>"""
        )
    recs_html = "".join(rec_blocks) or "<p>No recommendations were produced.</p>"

    global_safety = [f for f in result.safety if f.rule_id is None]
    safety_rows = "".join(
        f"<tr><td style='color:{_SEVERITY_COLOR.get(f.severity, '#333')}'>{f.severity.value}</td>"
        f"<td>{html.escape(f.check)}</td><td>{html.escape(f.message)}</td></tr>"
        for f in global_safety
    )
    safety_block = (
        f"<h2>Global safety findings</h2><table>"
        f"<tr><th>Severity</th><th>Check</th><th>Message</th></tr>{safety_rows}</table>"
        if safety_rows
        else ""
    )

    trace_rows = "".join(
        f"<tr><td>{i + 1}</td><td>{html.escape(s.name)}</td><td>{html.escape(s.summary)}</td></tr>"
        for i, s in enumerate(result.trace.steps)
    )

    narr_rows = "".join(
        f"<li>{html.escape(explain_recommendation(r))}</li>" for r in result.recommendations
    )

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>GuideTwin decision - {html.escape(result.patient_id)}</title>
<style>
 body{{font-family:system-ui,Arial,sans-serif;margin:2rem;color:#1a2238;max-width:980px}}
 h1{{color:#2b3a67}} h2{{color:#2b3a67;margin-top:1.6rem}}
 table{{border-collapse:collapse;margin:.6rem 0;width:100%}}
 td,th{{border:1px solid #d0d7e2;padding:6px 10px;font-size:14px;text-align:left;vertical-align:top}}
 th{{background:#eef2f8}}
 .rec{{background:#f7f9fc;padding:.6rem 1rem;margin:.8rem 0;border-radius:4px}}
 .rec-head{{font-weight:700;color:#2b3a67}}
 .snip{{color:#555;font-style:italic}}
 details{{margin:.3rem 0}} summary{{cursor:pointer;color:#2b3a67}}
 .note{{color:#777;font-size:12px;margin-top:2rem}}
</style></head><body>
<h1>GuideTwin decision - patient {html.escape(result.patient_id)}</h1>
<p>{summary}</p>

<h2>Extracted patient state</h2>
<table><tr><th>Field</th><th>Value</th></tr>{state_rows}</table>

<h2>Recommendations</h2>
{recs_html}

{safety_block}

<h2>Plain-language explanations</h2>
<ul>{narr_rows or '<li>none</li>'}</ul>

<h2>Agent trace (what the orchestrator did)</h2>
<table><tr><th>#</th><th>Step</th><th>Summary</th></tr>{trace_rows}</table>

<p class="note">Demonstration on synthetic data against a hand-written guideline
subset. Not a medical device and not validated. Do not use for clinical decisions.</p>
</body></html>"""

    path.write_text(page, encoding="utf-8")
    return path


def _state_items(result: DecisionResult):
    s = result.state
    return [
        ("patient_id", s.patient_id),
        ("age", s.age),
        ("sex", s.sex),
        ("condition", s.condition),
        ("stage", s.stage),
        ("measurements", ", ".join(f"{k}={v}" for k, v in s.measurements.items())),
        ("flags", ", ".join(k for k, on in s.flags.items() if on)),
        ("medications", ", ".join(s.medications)),
        ("allergies", ", ".join(s.allergies)),
        ("problems", ", ".join(s.problems)),
    ]
