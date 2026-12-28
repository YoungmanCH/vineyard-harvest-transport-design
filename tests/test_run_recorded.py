"""run_recorded（設計04 §3.3）の TDD: 記録の無副作用・detail/viz 系列の byte 等価・win 窓ゲート（等価連鎖 §4）。"""
from __future__ import annotations

import pytest

from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from src.sim_rt.recorder import SeriesSpec
from tests._recording import small_setup

_DETAIL = SeriesSpec(20, None)


@pytest.fixture(scope="module")
def ctx():
    setup, _tspecs, conds, _rspec = small_setup(("fifo",))
    return setup, conds[0], setup.rt.dt, setup.rt.max_time


def test_metrics_unchanged_zone_and_adjacent(ctx):
    """リンク1: run_recorded.metrics == run_condition（受動記録＝無副作用。zone/adjacent 両方＝基準4 の前提）。"""
    setup, cond, dt, mt = ctx
    for mode in ("zone", "adjacent"):
        base = runner.run_condition(cond, setup, get_policy("fifo"), dt, mt,
                                    u=0.1, seed=3, harvest_mode=mode)
        rec = runner.run_recorded(cond, setup, get_policy("fifo"), dt, mt,
                                  u=0.1, seed=3, harvest_mode=mode,
                                  series=(_DETAIL,), with_paths=True)
        assert rec.metrics == base


def test_detail_series_equals_record_detail(ctx):
    """リンク2: detail 系列の frames/tracks/events/metrics が record_detail と完全一致（PathRecorder 同梱が要）。"""
    setup, cond, dt, mt = ctx
    m, trace, ev, world = runner.record_detail(cond, setup, get_policy("fifo"), dt, mt,
                                               u=setup.rt.u, seed=setup.rt.seed, frame_stride=20)
    rec = runner.run_recorded(cond, setup, get_policy("fifo"), dt, mt,
                              u=setup.rt.u, seed=setup.rt.seed,
                              series=(_DETAIL,), with_paths=True)
    assert rec.frames_by_series[_DETAIL] == trace.frames
    assert rec.picker_tracks == trace.picker_tracks
    assert rec.robot_tracks == trace.robot_tracks
    assert list(rec.events) == ev
    assert rec.metrics == m
    assert rec.harvest_events == trace.harvest_events and rec.lane_pitch == trace.lane_pitch


def test_viz_series_equals_record_condition_full_and_win(ctx):
    """リンク3: viz full/win 系列の frames が record_condition(stride, window) と完全一致（多系列でも sim 1 回）。"""
    setup, cond, dt, mt = ctx
    m_full, tr_full = runner.record_condition(cond, setup, get_policy("fifo"), dt, mt,
                                              u=setup.rt.u, seed=setup.rt.seed, stride=50)
    win = (0.0, m_full.makespan_s / 2)
    _m, tr_win = runner.record_condition(cond, setup, get_policy("fifo"), dt, mt,
                                         u=setup.rt.u, seed=setup.rt.seed, stride=1, window=win)
    rec = runner.run_recorded(cond, setup, get_policy("fifo"), dt, mt,
                              u=setup.rt.u, seed=setup.rt.seed,
                              series=(SeriesSpec(1, win), SeriesSpec(50, None)), with_paths=False)
    assert rec.frames_by_series[SeriesSpec(50, None)] == tr_full.frames
    assert rec.frames_by_series[SeriesSpec(1, win)] == tr_win.frames
    assert rec.picker_tracks == () and rec.robot_tracks == ()      # viz 用途＝PathRecorder なし


def test_win_gate_no_out_of_window_terminal_frame(ctx):
    """窓が完走前に閉じる系列は finalize しない（record_condition と同一の窓ゲート＝窓外終端フレームを混ぜない）。"""
    setup, cond, dt, mt = ctx
    m_full, _ = runner.record_condition(cond, setup, get_policy("fifo"), dt, mt,
                                        u=setup.rt.u, seed=setup.rt.seed, stride=50)
    win = (0.0, m_full.makespan_s / 4)                             # 完走（clock.t≒makespan）より手前で閉じる窓
    _m, tr_win = runner.record_condition(cond, setup, get_policy("fifo"), dt, mt,
                                         u=setup.rt.u, seed=setup.rt.seed, stride=1, window=win)
    rec = runner.run_recorded(cond, setup, get_policy("fifo"), dt, mt,
                              u=setup.rt.u, seed=setup.rt.seed, series=(SeriesSpec(1, win),))
    frames = rec.frames_by_series[SeriesSpec(1, win)]
    assert frames == tr_win.frames                                 # 同数・同時刻（余分な終端が無い）
    assert frames[-1].t <= win[1]                                  # 窓外のフレームが混入していない
