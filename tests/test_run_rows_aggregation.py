"""src/experiment/batch_rt.py の反復集計（aggregate_reps / aggregate_rep_rows / summary_cols / rep_cols）の TDD。設計 projects/exp006/03。

sim を回さず合成 rep dict で検算。exp005 非破壊（既定＝従来と同一列・n_reps=1 で byte 一致）を固定する。
"""
from __future__ import annotations

from dataclasses import fields

import pytest

from src.experiment.batch_rt import aggregate_rep_rows, aggregate_reps, rep_cols, summary_cols
from src.sim_rt.metrics import Metrics


def test_aggregate_reps_mean_std_median():                      # T1: 集計の数学
    reps = [{"eff": 0.8, "wait_s": 100.0, "total_crates": 10},
            {"eff": 0.6, "wait_s": 300.0, "total_crates": 10}]
    a = aggregate_reps(reps, 2, with_std=True, with_median=True)
    assert a["eff"] == pytest.approx(0.7)                        # mean
    assert a["eff_std"] == pytest.approx(0.1)                    # pstdev([0.8,0.6])=0.1
    assert a["wait_s_median"] == pytest.approx(200.0)           # median
    assert a["total_crates"] == pytest.approx(10.0)             # 定数列も mean（=10）


def test_aggregate_reps_std_zero_when_single():                 # T2: n_reps=1 は std=0（決定論）
    a = aggregate_reps([{"eff": 0.9}], 1, with_std=True)
    assert a["eff"] == pytest.approx(0.9) and a["eff_std"] == 0.0


def test_summary_cols_default_matches_current():                # T3: exp005 非破壊（既定＝現行 _COLS）
    expected = ["cond", "training", "method", "n_reps", "eff_std"] + [f.name for f in fields(Metrics)]
    assert summary_cols() == expected


def test_summary_cols_with_std_adds_every_metric():             # T4: with_std は全 Metrics に _std
    cols = summary_cols(with_std=True)
    for f in fields(Metrics):
        assert f"{f.name}_std" in cols
    assert "eff_std" in cols and "p95_wait_s_std" in cols


def test_rep_cols_labels_plus_metrics():                        # T5: per-rep 列＝ラベル＋Metrics
    cols = rep_cols()
    assert cols[:5] == ["cond", "training", "method", "rep", "seed"]
    assert {f.name for f in fields(Metrics)} <= set(cols)


def test_aggregate_rep_rows_groups_by_cell():                   # T6: per-rep 行を (cond,training,method) で畳む
    reps = [{"cond": "C2", "training": "overhead", "method": "fifo", "rep": 0, "seed": 0, "eff": 0.8, "wait_s": 100.0},
            {"cond": "C2", "training": "overhead", "method": "fifo", "rep": 1, "seed": 1, "eff": 0.6, "wait_s": 300.0}]
    out = aggregate_rep_rows(reps, with_std=True)
    assert len(out) == 1
    r = out[0]
    assert (r["cond"], r["training"], r["method"], r["n_reps"]) == ("C2", "overhead", "fifo", 2)
    assert r["eff"] == pytest.approx(0.7) and r["eff_std"] == pytest.approx(0.1)
