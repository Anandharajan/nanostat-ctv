"""The frozen frontier_v1 case set must stay byte-identical to its manifest (docs/FRONTIER_EVAL_PROTOCOL.md)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from nanostat.schemas import TaskRecord

ROOT = Path(__file__).resolve().parents[2] / "benchmark" / "frontier_v1"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_frozen_set_matches_manifest():
    m = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    assert _sha(ROOT / "tasks.jsonl") == m["tasks_sha256"]
    for name, h in m["data_sha256"].items():
        assert _sha(ROOT / "data" / name) == h
    assert m["counts"] == {"paired": 20, "independent": 20, "underspecified": 20}
    assert len(m["keys_sha256_commitment"]) == 64 and m["keys_review"].startswith("PENDING")


def test_tasks_load_and_point_at_their_data():
    idx = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    tasks = [TaskRecord.model_validate_json(x) for x in (ROOT / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [t.task_id for t in tasks] == [i["task_id"] for i in idx]
    assert Counter(i["kind"] for i in idx) == Counter({"paired": 20, "independent": 20, "underspecified": 20})
    for t in tasks:
        assert not pd.read_csv(ROOT / t.data_ref).empty
