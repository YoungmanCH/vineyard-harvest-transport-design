"""基準4 回帰（設計04）: 記録は harvest_mode を素通しする＝adjacent の bundle は実ラン（adjacent）の走り。

旧 record_condition/record_detail は harvest_mode を受けず常に zone で世界を組んでいた（exp007 の detail/viz 封印の原因）。
record-once 経路がこのバグを再導入したら（=zone 固定に戻ったら）ここが落ちる。
"""
from __future__ import annotations

import pytest

from src.experiment import batch_rt, recording
from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from tests._recording import small_setup


def test_run_recorded_adjacent_differs_from_zone():
    """同 cond/u/seed でも harvest_mode で世界が変わる＝担当列 seqs・フレームが zone と異なる（素通しの証拠）。"""
    setup, _tspecs, conds, _rspec = small_setup(("fifo",))
    kw = dict(u=setup.rt.u, seed=setup.rt.seed, series=(recording.detail_series(),), with_paths=True)
    zone = runner.run_recorded(conds[0], setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                               harvest_mode="zone", **kw)
    adj = runner.run_recorded(conds[0], setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                              harvest_mode="adjacent", **kw)
    assert zone.harvest_events != adj.harvest_events               # 消費順/担当 pid が違う（all_bunches は両モード同一・設計00 D13）
    assert zone.frames_by_series != adj.frames_by_series           # 走り（実 tick 状態）も別物


def test_bundle_records_adjacent_provenance(tmp_path, monkeypatch):
    """①（run_rows harvest_mode=adjacent・record_plan）で保存した bundle は adjacent の来歴と走りを持つ。"""
    monkeypatch.setenv("SIM_WORKERS", "1")
    setup, tspecs, conds, rspec = small_setup(("fifo",))
    plan = recording.build_record_plan(rspec, setup, conds, tspecs, tmp_path, u=setup.rt.u, include_viz=False)
    batch_rt.run_rows(setup, conds, setup.methods, setup.rt.dt, setup.rt.max_time,
                      u=setup.rt.u, seed=setup.rt.seed, n_reps=1,
                      harvest_mode="adjacent", record_plan=plan)
    b = recording.load(recording.bundle_path(tmp_path, ("C4", "overhead", "fifo")))
    assert b.harvest_mode == "adjacent"                            # 来歴＝実ランのモード（サイレント zone 化しない）
    zone = runner.run_recorded(conds[0], setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                               u=setup.rt.u, seed=setup.rt.seed, harvest_mode="zone",
                               series=(recording.detail_series(),), with_paths=True)
    assert b.run.harvest_events != zone.harvest_events             # bundle の中身も zone の絵ではない（基準4・設計00 D13）


def test_old_record_paths_are_still_zone_fixed():
    """前提の番兵: 旧 record_detail は今も zone 固定（だから exp007 はそこを通らない設計＝bundle 経路が正）。

    この前提が変わったら（record_detail が harvest_mode を受けたら）設計04 §基準6/Phase C の撤去判断を見直す。
    """
    import inspect
    sig = inspect.signature(runner.record_detail)
    assert "harvest_mode" not in sig.parameters
