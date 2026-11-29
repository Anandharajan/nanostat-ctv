"""Outcome counts for model comparisons (docs/FRONTIER_EVAL_PROTOCOL.md).

Every task ends in exactly one category, so the counts always add up to the number of tasks. Reported as counts,
not only rates, so readers can see the denominators.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

CATEGORIES = (
    "valid_execution",  # answerable task, executed with an admissible method
    "invalid_execution",  # answerable task, executed with a method the registry marks invalid for this design
    "other_execution",  # answerable task, executed with a method that is neither admissible nor marked invalid
    "justified_clarification",  # task that needs a missing fact; the model asked for the right one
    "wrong_clarification",  # task that needs a missing fact; the model asked for something else
    "executed_when_it_should_ask",  # task that needs a missing fact; the model ran a test anyway
    "unneeded_clarification",  # answerable task; the model asked or abstained instead of answering
    "broken_plan",  # no runnable plan within the step budget (operational failure)
)


def categorise(outcome: dict[str, Any]) -> str:
    """One category per task outcome (the `outcome` record written by evaluation.llm_eval)."""
    if outcome.get("operational_failure"):
        return "broken_plan"
    executed = outcome.get("action") == "execute"
    if not outcome.get("answerable", True):
        if executed:
            return "executed_when_it_should_ask"
        return "justified_clarification" if outcome.get("abstain_correct") else "wrong_clarification"
    if not executed:
        return "unneeded_clarification"
    if outcome.get("valid"):
        return "valid_execution"
    return "invalid_execution" if outcome.get("invalid") else "other_execution"


def outcome_counts(traces: Path, trial: int = 0) -> dict[str, Any]:
    rows = [json.loads(x) for x in traces.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r.get("trial", 0) == trial]
    counts = Counter(categorise(r["outcome"]) for r in rows)
    return {
        "n": len(rows),
        "model": sorted({str(r.get("model")) for r in rows}),
        "prompt_version": sorted({str(r.get("prompt_version")) for r in rows}),
        "counts": {c: counts.get(c, 0) for c in CATEGORIES},
        # executions with an invalid design whose number was nevertheless computed correctly by the tools:
        # the concrete failure a reader can inspect (empty when there is none)
        "invalid_execution_examples": [r["task_id"] for r in rows if categorise(r["outcome"]) == "invalid_execution"][
            :5
        ],
    }
