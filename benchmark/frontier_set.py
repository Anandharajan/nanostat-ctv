"""Freeze a small held-out case set for comparing models (docs/FRONTIER_EVAL_PROTOCOL.md).

Selects, deterministically, paired / independent two-group / underspecified tasks from a factory's LOCKED TEST
split, copies the tasks and their CSVs into a self-contained folder, and writes the answer keys to a private file
that is NOT committed. Only the keys' SHA-256 is published (a commitment), so a later reader can check the key was
not edited after models were run, without putting expected decisions where future models could train on them.

    python -m benchmark.frontier_set --data <factory dir> --out benchmark/frontier_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

from benchmark.keys import load_keys
from nanostat.schemas import TaskRecord

# kind -> (how many, cells or reason codes to rotate through)
PLAN = {
    "paired": (20, ["paired/continuous/none", "paired/continuous/heavy_outliers"]),
    "independent": (
        20,
        [
            "independent_two_group/continuous/none",
            "independent_two_group/continuous/heavy_outliers",
            "independent_two_group/continuous/unequal_variance",
        ],
    ),
    "underspecified": (20, ["missing_pair_id", "no_admissible_method"]),
}


def _kind_and_slot(key) -> tuple[str, str] | None:  # type: ignore[no-untyped-def]
    if key.abstain_target is not None:
        return "underspecified", key.abstain_target["reason_code"]
    if key.gold_model is not None or key.design is None:
        return None
    if key.design.value == "paired":
        return "paired", key.policy_cell
    if key.design.value == "independent_two_group":
        return "independent", key.policy_cell
    return None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(data_dir: Path, out: Path, private_keys: Path) -> dict:
    keys = load_keys(data_dir / "keys" / "keys.jsonl")
    pools: dict[tuple[str, str], list[TaskRecord]] = defaultdict(list)
    for line in (data_dir / "tasks" / "test.jsonl").read_text(encoding="utf-8").splitlines():
        t = TaskRecord.model_validate_json(line)
        ks = _kind_and_slot(keys[t.task_id])
        if ks:
            pools[ks].append(t)
    chosen: list[tuple[str, TaskRecord]] = []
    for kind, (n, slots) in PLAN.items():
        queues = {s: sorted(pools[(kind, s)], key=lambda t: t.task_id) for s in slots}
        picked: list[TaskRecord] = []
        while len(picked) < n and any(queues.values()):  # round-robin over cells, then fill from what is left
            for s in slots:
                if queues[s] and len(picked) < n:
                    picked.append(queues[s].pop(0))
        if len(picked) < n:
            raise ValueError(f"only {len(picked)} {kind} tasks in the test split (need {n})")
        chosen += [(kind, t) for t in picked]

    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    private_keys.parent.mkdir(parents=True, exist_ok=True)
    lines, key_lines, index = [], [], []
    for kind, t in chosen:
        src = data_dir / t.data_ref
        dst = Path("data") / src.name
        # LF line endings everywhere (bytes, not text mode): the published hashes must not depend on the OS
        (out / dst).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        t2 = t.model_copy(update={"data_ref": dst.as_posix()})
        lines.append(t2.model_dump_json())
        key_lines.append(keys[t.task_id].model_dump_json())
        index.append({"task_id": t.task_id, "kind": kind})
    (out / "tasks.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    (out / "index.json").write_bytes(json.dumps(index, indent=1).encode("utf-8"))
    private_keys.write_bytes(("\n".join(key_lines) + "\n").encode("utf-8"))
    manifest = {
        "source": "pilot factory, seed 20261126, LOCKED TEST split",
        "counts": {k: sum(1 for i in index if i["kind"] == k) for k in PLAN},
        "tasks_sha256": _sha(out / "tasks.jsonl"),
        "data_sha256": {p.name: _sha(p) for p in sorted((out / "data").iterdir())},
        "keys_sha256_commitment": _sha(private_keys),
        "keys_review": "PENDING statistician review",
    }
    (out / "MANIFEST.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("benchmark/frontier_v1"), type=Path)
    ap.add_argument("--keys-out", default=Path("keys/frontier_v1_keys.jsonl"), type=Path)
    a = ap.parse_args()
    m = build(a.data, a.out, a.keys_out)
    print(json.dumps({k: v for k, v in m.items() if k != "data_sha256"}, indent=1))


if __name__ == "__main__":
    main()
