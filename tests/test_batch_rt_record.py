"""batch_rt の record_plan/harvest_mode 拡張（設計04 §3.5）の TDD: rows byte 不変・rep 0 のみ記録・既定は現行同値。"""
from __future__ import annotations

import pytest

from src.experiment import batch_rt, recording
from tests._recording import small_setup


@pytest.fixture(autouse=True)
def _serial(monkeypatch):
    """テストは直列（SIM_WORKERS=1）＝小 sim を pool 起動コストなしで速く回す（結果は CRN で並列と同一）。"""
    monkeypatch.setenv("SIM_WORKERS", "1")


def test_rep_rows_unchanged_and_rep0_only(tmp_path):
    """rows 不変（record_plan 有無で byte 等価）＋ 記録は rep 0 のみ（バンドル数＝plan セル数・来歴＝基点 seed）。"""
    setup, tspecs, conds, rspec = small_setup()
    plan = recording.build_record_plan(rspec, setup, conds, tspecs, tmp_path, u=0.1, include_viz=False)
    args = (setup, conds, setup.methods, setup.rt.dt, setup.rt.max_time)
    base = batch_rt.rep_rows(*args, u=0.1, seed=0, n_reps=2)
    rec = batch_rt.rep_rows(*args, u=0.1, seed=0, n_reps=2, record_plan=plan)
    assert rec == base                                             # 返り行は byte 不変（記録は受動）
    bundles = sorted(tmp_path.rglob("*.pkl.gz"))
    assert len(bundles) == len(plan) == 2                          # rep 0 のみ＝セルごとに 1 バンドル
    for p in bundles:
        b = recording.load(p)
        assert b.seed == 0 and b.u == 0.1 and b.harvest_mode == "zone"   # 来歴＝rep 0（基点 seed）


def test_run_rows_unchanged_with_plan(tmp_path):
    """run_rows 経路（exp004/007）も同じ: record_plan 有無で集計行は byte 等価・バンドルが揃う。"""
    setup, tspecs, conds, rspec = small_setup()
    plan = recording.build_record_plan(rspec, setup, conds, tspecs, tmp_path, u=0.0, include_viz=False)
    args = (setup, conds, setup.methods, setup.rt.dt, setup.rt.max_time)
    base = batch_rt.run_rows(*args, u=0.0, seed=0, n_reps=1)
    rec = batch_rt.run_rows(*args, u=0.0, seed=0, n_reps=1, record_plan=plan)
    assert rec == base
    assert len(list(tmp_path.rglob("*.pkl.gz"))) == len(plan)


def test_rep_rows_harvest_mode_kwarg():
    """rep_rows の harvest_mode 引数化（"zone" 直書きの撤去・修正点5）: adjacent は zone と別の走りになる。"""
    setup, _tspecs, conds, _rspec = small_setup(("fifo",))
    args = (setup, conds, setup.methods, setup.rt.dt, setup.rt.max_time)
    zone = batch_rt.rep_rows(*args, u=0.0, seed=0, n_reps=1)                        # 既定＝現行と同一挙動
    adj = batch_rt.rep_rows(*args, u=0.0, seed=0, n_reps=1, harvest_mode="adjacent")
    assert zone != adj                                             # 割当が違う＝指標が変わる（同一なら素通しされていない）
