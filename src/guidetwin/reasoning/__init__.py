"""Reasoning layer: evaluate guideline rules against a patient state."""

from .engine import RuleEngine, evaluate_rule

__all__ = ["RuleEngine", "evaluate_rule"]
