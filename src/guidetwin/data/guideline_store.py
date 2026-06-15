"""Load guideline rules.

The rules live in two places that share one shape:

  - ``guidelines.py``: the hand-written teaching registry (always present).
  - ``data/guidelines/*.json``: optional extra rule files on disk, so you can add
    or override rules without editing code. Each JSON file is either a single
    rule object or a list of rule objects matching the GuidelineRule schema.

``load_rules`` merges the two, with on-disk rules overriding registry rules that
share a ``rule_id``. This mirrors how OncoTimeline keeps its concepts in code but
lets you point at a richer source later. None of this is a real guideline service.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..config import get_settings
from ..schema import GuidelineRule
from .guidelines import all_rules


def _load_disk_rules(directory: Path) -> List[GuidelineRule]:
    """Read any *.json rule files from the guidelines directory."""
    if not directory.exists():
        return []
    rules: List[GuidelineRule] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[guidelines] skipping {path.name}: {exc}")
            continue
        rows = data if isinstance(data, list) else [data]
        for row in rows:
            try:
                rules.append(GuidelineRule(**row))
            except Exception as exc:  # noqa: BLE001 - skip malformed rows, keep going
                print(f"[guidelines] skipping invalid rule in {path.name}: {exc}")
    return rules


def load_rules(guidelines_dir: Optional[Path] = None) -> List[GuidelineRule]:
    """Return the merged list of rules (registry + on-disk, disk wins on id)."""
    directory = Path(guidelines_dir) if guidelines_dir else get_settings().guidelines_dir
    merged: Dict[str, GuidelineRule] = {r.rule_id: r for r in all_rules()}
    for rule in _load_disk_rules(directory):
        merged[rule.rule_id] = rule  # on-disk override
    return list(merged.values())


def rules_for_condition(condition: Optional[str], rules: Optional[List[GuidelineRule]] = None) -> List[GuidelineRule]:
    """Filter rules down to those relevant to a condition.

    A rule is relevant if it is about that condition, if it is general (its
    structured conditions do not pin a specific condition), or if the condition is
    unknown (in which case we keep everything and let the reasoner decide).
    """
    rules = rules if rules is not None else load_rules()
    if not condition:
        return rules
    condition = condition.lower()
    keep: List[GuidelineRule] = []
    for r in rules:
        pinned = r.conditions.get("condition")
        if pinned is None:
            keep.append(r)  # condition-agnostic rule (e.g. renal dosing)
        elif str(pinned).lower() == condition:
            keep.append(r)
    return keep
