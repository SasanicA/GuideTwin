"""Safety layer: hard checks run before any recommendation is surfaced."""

from .checks import SafetyChecker, run_safety_checks

__all__ = ["SafetyChecker", "run_safety_checks"]
