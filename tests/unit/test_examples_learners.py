"""The README's "Try your own question" recipe must keep producing what it documents."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

from nanostat.controller import run_analysis
from nanostat.schemas import Study

EX = Path(__file__).resolve().parents[2] / "examples"
Q = "Did the same learners score higher after training?"


def _study(name: str) -> Study:
    return Study.model_validate(json.loads((EX / name).read_text(encoding="utf-8")))


def test_learners_paired_runs_as_documented():
    df = pd.read_csv(EX / "learners_paired.csv")
    assert df.shape == (48, 3) and df["learner_id"].nunique() == 24
    rec = run_analysis(Q, _study("learners_paired_study.json"), df)
    r = rec.result
    assert r.action.value == "execute" and r.method == "paired_t"
    assert r.p_value == pytest.approx(0.00253446, rel=1e-4)
    assert r.effect == pytest.approx(4.07917, rel=1e-4)


def test_ignoring_the_pairing_erases_the_finding():
    df = pd.read_csv(EX / "learners_paired.csv")
    w = df.pivot(index="learner_id", columns="occasion", values="score")
    unpaired = stats.ttest_ind(w["after"], w["before"], equal_var=False, alternative="greater").pvalue
    assert unpaired == pytest.approx(0.127, abs=0.002)  # README: "p from 0.0025 to 0.13"


def test_missing_id_column_asks_instead_of_guessing():
    df = pd.read_csv(EX / "learners_paired.csv").drop(columns="learner_id")
    rec = run_analysis(Q, _study("learners_nopair_study.json"), df)
    assert rec.result.action.value == "clarify"
    assert rec.result.reason_code.value == "missing_pair_id"


def test_id_column_is_detected_when_only_the_mapping_is_missing():
    df = pd.read_csv(EX / "learners_paired.csv")
    rec = run_analysis(Q, _study("learners_nopair_study.json"), df)
    assert rec.result.method == "paired_t"
