"""cea03（積載 κ × 台数 R の掃引）: 台数の格子、設定、巡回ごとの箱数と次の行き先の記録、横切れない棚の確かめ。

計画は CEA/experiments/projects/03-milkrun-sweep/plan.md。シミュレーターの動きは cea02 のまま（足すのは記録だけ）。
"""
from __future__ import annotations

import math

import pytest

from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.domain.training import lane_pitch_of
from src.experiment.kappa_sweep import KappaRun, base_name, grid_setup, robot_grid
from src.experiment.records import check_columns
from src.sim_rt import agents, engine
from src.sim_rt.clock import Clock
from src.sim_rt.policy import Nearest, PredictiveAdaptive
from src.sim_rt.state import P, R, PickerRT, RobotRT, World
from tests.test_cea02_milkrun import _phys, _phys_c, _run_real, _waiting_world

EXP = "cea03_milkrun_sweep"


# ===== 設定と台数の格子 =====
def test_setup_is_cea02_physics_with_a_robot_axis():
    s, ref = load_setup(EXP), load_setup("cea02_milkrun")
    assert isinstance(s, Cea02Setup)
    for part in ("robot", "picker", "crate", "dispatch", "breaks", "rt"):
        assert getattr(s, part) == getattr(ref, part)                    # 物理・方式の設定・反復は 02 と同じ
    assert (s.u_levels, s.harvest_modes, s.methods) == (ref.u_levels, ref.harvest_modes, ref.methods)
    assert [c.name for c in s.conditions] == ["S1", "M3"]
    assert (s.kappa.levels, s.kappa.robots) == ([1, 2, 5], [1, 2, 3])
    assert s.trainings == ["overhead", "overhead_nocross", "vsp"]
    assert ref.kappa.robots == []                                        # 02 は台数を振らない
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 540                                                      # 2 × 3 × 3 × 3 × 2 × 5


def test_robot_grid_overrides_only_the_robot_count():
    s = load_setup(EXP)
    grid = robot_grid(s.conditions, s.kappa.robots)
    assert [(c.name, c.robots) for c in grid] == [("S1R1", 1), ("S1R2", 2), ("S1R3", 3),
                                                  ("M3R1", 1), ("M3R2", 2), ("M3R3", 3)]
    for c in grid:
        src = next(x for x in s.conditions if x.name == base_name(c.name))
        assert (c.width, c.length, c.pickers) == (src.width, src.length, src.pickers)
    assert [base_name(x) for x in ("S1R1", "M3R12", "M3", "R2", "L")] == ["S1", "M3", "M3", "R2", "L"]
    ref = load_setup("cea02_milkrun")                                    # 台数の軸が空なら、区画はそのまま
    assert grid_setup(ref).conditions == ref.conditions


def test_trellises_of_cea03():
    tr = load_training_specs(EXP)
    mk = lambda spec: Condition(name="t", scale="t", field=Field(30.0, 40.0), N=2, R=1, training=spec)
    assert {k: lane_pitch_of(mk(v)).kind for k, v in tr.items()} == {
        "overhead": "open", "overhead_nocross": "row", "vsp": "aisle"}
    a, b = tr["overhead"], tr["overhead_nocross"]                        # 横切れるかどうか以外は同じ値
    assert (a.crop_yield, a.row_spacing, a.vine_spacing, a.bunch_mass, a.canopy) == (
        b.crop_yield, b.row_spacing, b.vine_spacing, b.bunch_mass, b.canopy)
    assert tr["vsp"] == load_training_specs("cea02_milkrun")["vsp"]


def test_report_columns_exist_in_records():
    report = load_report(EXP, KappaReportSpec)
    from src.analysis.kappa import KappaCellAgg
    check_columns({"runs": (report.columns.runs, KappaRun), "cells": (report.columns.cells, KappaCellAgg)})
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(report.columns.runs + report.columns.cells)   # 式の列は出さない


# ===== 記録 (c): 巡回ごとの箱数 =====
def _run_waiting(n: int, kappa: int) -> RobotRT:
    """満杯で待つ n 人を、積載 κ のロボット 1 台が近い順に回る（速さ 10 m/s・交換 0 s）。"""
    w, phys, c = _waiting_world(n), _phys(kappa), Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Nearest(), c.t, c.dt)
        c.tick()
    return w.robots[0]


@pytest.mark.parametrize("n,kappa,sizes", [(3, 1, (3, 0, 0)), (3, 2, (1, 1, 0)), (3, 5, (0, 0, 1)),
                                           (5, 3, (0, 1, 1)), (2, 2, (0, 1, 0))])
def test_tour_sizes_are_counted(n, kappa, sizes):
    r = _run_waiting(n, kappa)                              # 例: 3 人・κ=2 → 2 箱の巡回 1 回と 1 箱の巡回 1 回
    assert (r.n_tours_1, r.n_tours_2, r.n_tours_3p) == sizes
    assert r.n_tours_1 + r.n_tours_2 + r.n_tours_3p == r.n_tours
    assert r.n_served == n


# ===== 記録 (d): 空きを残した交換の後の行き先 =====
def test_next_destination_after_an_exchange_with_room():
    r = _run_waiting(2, 3)                                  # 2 人・κ=3: 1 人目の後は 2 人目（満杯で待つ）へ、2 人目の後は拠点へ
    assert (r.n_next_full, r.n_next_early, r.n_next_depot) == (1, 0, 1)
    assert r.wait_seen == 1                                 # 1 回目に数えた時は 2 人目が待っている。2 回目は誰も待っていない
    assert r.due_seen == 0                                  # 最寄り（反応型）の配車は、期限を数えない
    assert not r.room_pending
    r = _run_waiting(3, 1)                                  # κ=1 は空きを残さないので、何も数えない
    assert (r.n_next_full, r.n_next_early, r.n_next_depot, r.wait_seen) == (0, 0, 0, 0)


def test_next_destination_counts_a_picker_who_is_not_full_yet():
    """空きを残したロボットが、満杯前の人（出る期限が来た人）へ向かうと、early に数える。"""
    t = PickerRT(pos=(0.0, 30.0), seq=(), crate_kg=9.9, pick_left=5.0, phase=P.PICKING)   # あと 1 s で満杯
    r = RobotRT(pos=(0.0, 20.0), phase=R.AT_PICKUP, bin_count=1, carrying_kg=10.0, room_pending=True)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(t,), robots=(r,))
    phys = _phys_c(3)
    PredictiveAdaptive().dispatch(w, phys, 0.0)             # 満杯の見込み 1 s ≤ 拠点からの走行 3 s → 期限が来ている
    assert (r.phase, r.serving) == (R.TO_PICKUP, 0)
    agents.step_robot(w, 0, phys, 0.5)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot, r.wait_seen) == (0, 1, 0, 0)
    assert (w.n_due_now, r.due_seen) == (1, 1)              # 期限が来ている満杯前の人は 1 人（このロボットの相手）


def test_records_add_up_in_a_real_run():
    """小さな圃場の 1 試行で、数えた回数どうしの関係が合う（κ = 3）。"""
    w, m = _run_real("vsp", "predictive_adaptive_reject", 3, 0.5, exp=EXP)
    assert m.n_tours_1 + m.n_tours_2 + m.n_tours_3p == m.n_tours
    assert m.n_tours_1 + 2 * m.n_tours_2 + 3 * m.n_tours_3p == m.n_exchanges        # κ = 3 なので 3 箱以上 = 3 箱
    n_next = m.n_next_full + m.n_next_early + m.n_next_depot
    assert n_next == m.n_exchanges - m.n_tours_3p            # 空きを残した交換 = 全部の交換 − 満載になった交換
    assert m.n_next_depot <= m.n_tours_1 + m.n_tours_2       # 拠点へ向かった回数は、空きを残して降ろした巡回の数まで
    assert 0.0 <= m.waiting_at_next <= len(w.pickers)
    assert 0.0 <= m.due_at_next <= len(w.pickers)
    assert not any(r.room_pending for r in w.robots)


# ===== 横切れない棚（row）で積載 > 1 を回す: 刻みの一致と、毎 tick の見張り =====
@pytest.mark.parametrize("method", ["predictive_adaptive", "predictive_adaptive_reject"])
def test_dt05_matches_dt005_without_crossing(method):
    _, a = _run_real("overhead_nocross", method, 3, 0.5, exp=EXP)
    _, b = _run_real("overhead_nocross", method, 3, 0.05, exp=EXP)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)     # 02 と同じ基準（02 計画 §6.24）


def test_nobody_crosses_the_rows_mid_field_without_crossing():
    """横切れない棚では、畝の途中（0 < y < H）で畝の帯をまたぐ動きが 1 回も無い。荷台は κ を超えない。"""
    rw = 30.0 / math.floor(30.0 / load_training_specs(EXP)["overhead_nocross"].row_spacing)
    h, bad, prev = 40.0, [], []
    band = lambda x: math.floor(x / rw)

    def probe(w):
        now = [p.pos for p in w.pickers] + [r.pos for r in w.robots]
        for a, b in zip(prev, now):
            if 0 < a[1] < h and 0 < b[1] < h and band(a[0]) != band(b[0]):
                bad.append(f"畝の途中で帯をまたいだ {a} {b}")
        prev[:] = now
        for r in w.robots:
            if r.bin_count > 3:
                bad.append(f"荷台が κ を超えた {r.bin_count}")

    w, m = _run_real("overhead_nocross", "predictive_adaptive_reject", 3, 0.5, probe=probe, exp=EXP)
    assert bad == []
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))
    assert m.n_tours < m.n_exchanges                         # 2 箱以上の巡回がある
