"""Outcome categories for model comparisons: one per task, always adding up to n."""

from __future__ import annotations

import json

from evaluation.outcomes import CATEGORIES, categorise, outcome_counts


def _o(**kw):
    base = {
        "answerable": True,
        "action": "execute",
        "valid": False,
        "invalid": False,
        "abstain_correct": None,
        "operational_failure": None,
    }
    return {**base, **kw}


def test_each_case_lands_in_one_category():
    assert categorise(_o(operational_failure="bad_plan_json")) == "broken_plan"
    assert categorise(_o(valid=True)) == "valid_execution"
    assert categorise(_o(invalid=True)) == "invalid_execution"
    assert categorise(_o()) == "other_execution"
    assert categorise(_o(action="clarify")) == "unneeded_clarification"
    assert categorise(_o(answerable=False, action="clarify", abstain_correct=True)) == "justified_clarification"
    assert categorise(_o(answerable=False, action="clarify", abstain_correct=False)) == "wrong_clarification"
    assert categorise(_o(answerable=False)) == "executed_when_it_should_ask"


def test_counts_add_up(tmp_path):
    rows = [
        _o(valid=True),
        _o(invalid=True),
        _o(operational_failure="x"),
        _o(answerable=False, action="abstain", abstain_correct=True),
    ]
    f = tmp_path / "t.jsonl"
    f.write_text(
        "\n".join(
            json.dumps({"task_id": f"t{i}", "trial": 0, "model": "m", "prompt_version": "v", "outcome": r})
            for i, r in enumerate(rows)
        ),
        encoding="utf-8",
    )
    r = outcome_counts(f)
    assert r["n"] == 4 and sum(r["counts"].values()) == 4 and set(r["counts"]) == set(CATEGORIES)
    assert r["invalid_execution_examples"] == ["t1"]
