"""Explainability: traceable, plain-language explanations and an HTML report."""

from .narrative import explain_recommendation, summarize_decision
from .report import write_decision_html

__all__ = ["explain_recommendation", "summarize_decision", "write_decision_html"]
