"""cea07（置き運用）: 設定、箱を置く動き、箱を集める動き、配車、記録、置き運用でない方式が変わらないこと、
動かして確かめる 3 つ（刻みの一致・足し算との一致・毎 tick の見張り）。

計画は CEA/experiments/projects/07-crate-buffer/plan.md。期待値は計画書 §6.13 の手計算。
"""
from __future__ import annotations

import math
from dataclasses import fields
from types import SimpleNamespace

import pytest

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain import geometry
from src.domain.models.field import Field
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory
from src.experiment.records import check_columns
from src.sim_rt import agents, engine
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import Metrics, _peak_overlap, metrics
from src.sim_rt.policy import GroundOldest, _unclaimed_ground, get_policy
from src.sim_rt.state import GroundCrate, P, R, PickerRT, Request, RobotRT, World
from tests.test_cea02_milkrun import _run_real

EXP = "cea07_crate_buffer"
EXP03 = "cea03_milkrun_sweep"


# ===== 設定 =====
def test_setup_is_cea03_with_the_drop_operation():
    s, ref = load_setup(EXP), load_setup(EXP03)
    assert isinstance(s, Cea02Setup)
    for part in ("conditions", "kappa", "crate", "breaks", "rt"):
        assert getattr(s, part) == getattr(ref, part)                    # 区画・台数・積載・反復は 03 と同じ
    assert ref.dispatch.second_robot and s.dispatch == ref.dispatch.model_copy(update={"second_robot": False})   # 配車は、2 台めだけが違う（cea15 F19）
    assert s.robot == ref.robot.model_copy(update={"ground_load_time": 10.0})
    assert s.picker == ref.picker.model_copy(update={"drop_time": 10.0})
    assert (ref.robot.ground_load_time, ref.picker.drop_time) == (0.0, 0.0)   # 03 は書いていない＝既定の 0
    assert (s.u_levels, s.harvest_modes, s.trainings, s.robot_speed_levels) == (
        ref.u_levels, ref.harvest_modes, ref.trainings, ref.robot_speed_levels)
    assert s.methods == ["ground_oldest"]
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 270                                                      # 2 × 3 × 3 × 3 × 1 × 5
    assert load_training_specs(EXP) == load_training_specs(EXP03)        # 仕立ての値は 03 と同じ
    assert isinstance(get_policy("ground_oldest"), GroundOldest)


def test_report_columns_exist_in_records():
    report = load_report(EXP, KappaReportSpec)
    check_columns({"runs": (report.columns.runs, KappaRun), "cells": (report.columns.cells, KappaCellAgg)})
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(report.columns.runs + report.columns.cells)   # 式の列は出さない
    assert report.viz_cells == [] and report.figures.methods == ["ground_oldest"]


# ===== 手組みの世界（x = 0 の 1 本の線の上。距離は y の差） =====
def _phys(kappa: int, speed: float = 10.0):
    """置く 10 s・積む 1 箱 10 s・降ろす 1 箱 10 s・手前で止まる距離 0。摘む速さは作業者ごとに与える。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _world(pickers: tuple[PickerRT, ...], robots: tuple[RobotRT, ...]) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers, robots=robots)


def _picker(crate_kg: float, pick_left: float) -> PickerRT:
    """(0, 40) で摘んでいる 1 人。摘む速さ 0.125 kg/s（1 tick で 0.0625 kg。2 進数でちょうど表せる値）。"""
    return PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=crate_kg, pick_left=pick_left, phase=P.PICKING,
                    rate_kg_s=0.125)


def _steps(w: World, phys, c: Clock, pol: GroundOldest, n: int) -> None:
    for _ in range(n):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()


def _run(w: World, phys) -> Clock:
    c, pol = Clock(dt=0.5), GroundOldest()
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


# ===== 動かして確かめる 2: 足し算との一致（1 人・1 台・1 箱） =====
def test_one_crate_matches_the_sum():
    """(0, 40) の 1 人が 30.25 s に満杯。ロボットは拠点 (0, 0) から 10 m/s。

    足し算: 置く 30.25。ロボットは 30.25 に出て 40 ÷ 10 = 4 s → 積み始め 34.25。積む 10 s → 44.25。戻る 4 s →
    拠点 48.25。降ろす 10 s → 58.25。滞留 = 48.25 − 30.25 = 18 s（行き 4 + 積む 10 + 帰り 4）。
    作業者は 30.25 から 10 s 置いて 40.25 に終わる。待ちは 0。
    """
    p, r = _picker(crate_kg=6.21875, pick_left=3.78125), RobotRT(pos=(0.0, 0.0))   # 3.78125 kg ÷ 0.125 = 30.25 s
    w, phys, c, pol = _world((p,), (r,)), _phys(1), Clock(dt=0.5), GroundOldest()
    _steps(w, phys, c, pol, 61)                             # 61 tick 目（30.0〜30.5 s）の途中で満杯
    assert w.ground == [GroundCrate(0, 0, (0.0, 40.0), 10.0, 30.25)]
    assert (p.phase, p.busy_s, p.credit_s, p.crates, p.crate_kg) == (P.EXCHANGING, 10.0, 0.25, 1, 0.0)
    assert p.phase_s[P.WAITING] == 0.0 and p.waits == [] and w.requests == []
    assert r.target is w.ground[0] and r.phase is R.TO_PICKUP
    assert r.pos == (0.0, 2.5) and r.busy_total_s == 0.25   # 置かれた 30.25 から 0.25 s だけ動いた（2.5 m）
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    assert c.t == 58.5                                      # 降ろし終わり 58.25 の tick の終わり
    ((cid, t_put, t_load, t_depot),) = w.crate_log
    assert cid == 0 and t_put == 30.25
    assert (t_load, t_depot) == pytest.approx((34.25, 48.25), abs=1e-9)
    assert p.phase is P.DONE and p.waits == []
    assert (p.phase_s[P.PICKING], p.phase_s[P.WAITING]) == (30.25, 0.0)
    assert p.phase_s[P.EXCHANGING] == pytest.approx(10.0, abs=1e-9)
    assert (r.n_served, r.n_tours, r.n_tours_1, r.bin_count, r.bin_log) == (1, 1, 1, 0, [])
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 40.0), abs=1e-9)
    assert r.busy_total_s == pytest.approx(28.0, abs=1e-9)  # 行き 4 + 積む 10 + 帰り 4 + 降ろす 10
    assert w.delivered_kg == 10.0 and w.ground == [] and w.n_dropped == 1
    m = metrics(w, c)
    assert (m.n_ground, m.total_crates, m.n_exchanges, m.n_self, m.wait_s) == (1, 1, 1, 0, 0.0)
    assert (m.dwell_mean_s, m.dwell_p95_s, m.dwell_max_s) == pytest.approx((18.0, 18.0, 18.0), abs=1e-9)
    assert m.ground_mean_s == pytest.approx(4.0, abs=1e-9)
    assert (m.ground_peak, m.out_peak) == (1, 1)
    assert m.harvest_end_s == pytest.approx(40.25, abs=1e-9) and m.makespan_s == 58.5


# ===== 置く動き =====
def test_last_partial_crate_is_put_down_and_the_picker_finishes():
    """最後の端数の箱（5.03125 kg）も置く。0.25 s に摘み終わり、10 s 置いて 10.25 s に終わる。"""
    p, r = _picker(crate_kg=5.0, pick_left=0.03125), RobotRT(pos=(0.0, 0.0))
    w = _world((p,), (r,))
    c = _run(w, _phys(1))
    ((cid, t_put, t_load, t_depot),) = w.crate_log          # 0.25 に置く → 4.25 積み始め → 14.25 → 拠点 18.25 → 28.25
    assert (cid, t_put) == (0, 0.25)
    assert (t_load, t_depot) == pytest.approx((4.25, 18.25), abs=1e-9)
    assert c.t == 28.5
    assert (p.phase, p.crates, p.carried_kg, p.fills, p.waits) == (P.DONE, 1, 5.03125, [], [])
    assert w.delivered_kg == 5.03125
    assert metrics(w, c).harvest_end_s == pytest.approx(10.25, abs=1e-9)


def test_start_drop_keeps_an_older_wait_as_one_event():
    """前の tick から待っていた人に呼ぶと、待ちは外さず 1 件として確定し、箱は tick の終わりに置いたとみなす。"""
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=10.0, phase=P.WAITING, cur_wait_s=3.0, wait_tick_s=0.5)
    p.phase_s[P.WAITING] = 3.0
    w = _world((p,), (RobotRT(pos=(0.0, 0.0)),))
    w.requests.append(Request(0, p.pos))
    w.tick_end = 10.0
    agents.start_drop(w, 0, _phys(1))
    assert (p.waits, p.cur_wait_s, p.credit_s, p.phase_s[P.WAITING]) == ([3.0], 0.0, 0.0, 3.0)
    assert w.ground == [GroundCrate(0, 0, (0.0, 40.0), 10.0, 10.0)] and w.fresh == {0: 0.0}
    assert (p.phase, p.busy_s, p.crates, p.carried_kg, p.crate_kg) == (P.EXCHANGING, 10.0, 1, 10.0, 0.0)
    assert w.requests == [] and w.n_dropped == 1


# ===== 集める動き: 箱が置かれる前には動かない =====
def test_robot_finishing_its_unloading_waits_until_the_crate_is_put():
    """降ろし終わりが 0.125 s、箱が置かれるのが 0.25 s の tick。ロボットは 0.25 s から動く（2.5 m）。

    置かれる前の 0.125 s は稼働に数えない: 稼働 = 降ろす 0.125 + 動く 0.25 = 0.375 s。
    """
    p = _picker(crate_kg=9.96875, pick_left=0.03125)        # 0.03125 kg ÷ 0.125 = 0.25 s で満杯
    r = RobotRT(pos=(0.0, 0.0), busy_s=0.125, ready=False)  # 拠点で降ろしている途中
    w = _world((p,), (r,))
    engine.step(w, _phys(1), GroundOldest(), 0.0, 0.5)
    assert w.ground[0].t_put == 0.25 and r.target is w.ground[0]
    assert r.pos == (0.0, 2.5) and r.travel_empty_m == 2.5  # 置かれる前から動けば 3.75 m になる
    assert r.busy_total_s == 0.375


def test_crate_put_at_the_end_of_a_tick_is_approached_from_the_next_tick():
    """tick の終わりちょうどに満杯になった箱へは、その tick には動かない。次の tick に 0.5 s 分（5 m）動く。"""
    p, r = _picker(crate_kg=9.9375, pick_left=0.0625), RobotRT(pos=(0.0, 0.0))   # 0.0625 kg ÷ 0.125 = 0.5 s
    w, phys, c, pol = _world((p,), (r,)), _phys(1), Clock(dt=0.5), GroundOldest()
    _steps(w, phys, c, pol, 1)
    assert w.ground[0].t_put == 0.5 and w.fresh == {0: 0.0}
    assert r.target is w.ground[0] and r.pos == (0.0, 0.0) and r.busy_total_s == 0.0
    assert p.phase is P.EXCHANGING and p.phase_s[P.PICKING] == 0.5 and p.credit_s == 0.0
    _steps(w, phys, c, pol, 1)
    assert r.pos == (0.0, 5.0) and r.busy_total_s == 0.5


# ===== 集める動き: 積載と巡回（畝に箱だけがある世界。0.5 m/s） =====
def _ground_world(n: int) -> World:
    """(0, 20) と (0, 40) に、0 s に置かれた箱（n 箱まで）。作業者はいない。ロボットは拠点に 1 台。"""
    w = _world((), (RobotRT(pos=(0.0, 0.0)),))
    w.ground = [GroundCrate(i, 0, (0.0, 20.0 * (i + 1)), 10.0, 0.0) for i in range(n)]
    w.n_dropped = n
    return w


@pytest.mark.parametrize("kappa,n,log,sizes,end", [
    # 積載 2・2 箱: 40 s で 1 箱目 → 積む 10 → 20 m 先へ 40 s（90 s）→ 積む 10 → 拠点へ 80 s（180 s）→ 降ろす 20 → 200
    (2, 2, [(0, 0.0, 40.0, 180.0), (1, 0.0, 90.0, 180.0)], (0, 1, 0), 200.0),
    # 積載 1・2 箱: 1 箱目 40 → 50 → 拠点 90 → 降ろす 10（100）→ 2 箱目へ 80 s（180）→ 190 → 拠点 270 → 280
    (1, 2, [(0, 0.0, 40.0, 90.0), (1, 0.0, 180.0, 270.0)], (2, 0, 0), 280.0),
    # 積載 2・1 箱: 次の箱が無いので 1 箱で戻る。40 → 50 → 拠点 90 → 降ろす 10 → 100
    (2, 1, [(0, 0.0, 40.0, 90.0)], (1, 0, 0), 100.0),
])
def test_tours_of_crates_match_the_sum(kappa, n, log, sizes, end):
    w = _ground_world(n)
    c = _run(w, _phys(kappa, speed=0.5))
    r = w.robots[0]
    assert [x[0] for x in w.crate_log] == [x[0] for x in log]
    for got, want in zip(w.crate_log, log):
        assert got == pytest.approx(want, abs=1e-6)
    assert (r.n_tours_1, r.n_tours_2, r.n_tours_3p) == sizes and r.n_served == n
    assert end - 1e-6 <= c.t <= end + 0.5 + 1e-6            # 終わりは tick の終わり（最大 0.5 s）
    assert w.delivered_kg == pytest.approx(10.0 * n) and w.ground == []


def test_backlog_and_dwell_of_two_crates_in_two_tours():
    """積載 1・2 箱（上の 2 つ目）の記録: 滞留 90 s と 270 s。畝で待つ箱は最大 2、拠点に着くまでの箱も最大 2。"""
    w = _ground_world(2)
    m = metrics(w, _run(w, _phys(1, speed=0.5)))
    assert (m.dwell_mean_s, m.dwell_max_s) == pytest.approx((180.0, 270.0), abs=1e-6)
    assert m.dwell_p95_s == pytest.approx(261.0, abs=1e-6)  # 90 + (270 − 90) × 0.95
    assert m.ground_mean_s == pytest.approx(110.0, abs=1e-6)   # (40 + 180) ÷ 2
    assert (m.ground_peak, m.out_peak, m.n_ground) == (2, 2, 2)


def test_peak_overlap():
    assert _peak_overlap([]) == 0
    assert _peak_overlap([(0.0, 10.0), (5.0, 15.0), (10.0, 20.0)]) == 2   # 10 s では、終わる方を先に数える
    assert _peak_overlap([(0.0, 10.0), (10.0, 20.0)]) == 1
    assert _peak_overlap([(0.0, 5.0)] * 3) == 3
    assert _peak_overlap([(3.0, 3.0)]) == 0                 # 長さ 0 の区間は数えない


# ===== 配車: 置かれた順に、最も早く着ける空きロボットへ =====
def test_oldest_crate_goes_to_the_robot_that_arrives_first():
    r0, r1 = RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 60.0))
    w = _world((), (r0, r1))
    w.ground = [GroundCrate(0, 0, (0.0, 50.0), 10.0, 0.0), GroundCrate(1, 0, (0.0, 10.0), 10.0, 1.0)]
    w.n_dropped = 2
    pol, phys = GroundOldest(), _phys(1)
    pol.dispatch(w, phys, 0.0)
    assert (r1.target.cid, r0.target.cid) == (0, 1)         # 古い箱 0 は r1（10 m・1 s）へ。r0 は 50 m・5 s。箱 1 は残りの r0 へ
    assert r0.phase is R.TO_PICKUP and r1.phase is R.TO_PICKUP
    w.ground.append(GroundCrate(2, 0, (0.0, 5.0), 10.0, 2.0))
    w.n_dropped = 3
    pol.dispatch(w, phys, 0.5)
    assert (r1.target.cid, r0.target.cid) == (0, 1)         # 当てた後は付け替えない
    assert [c.cid for c in _unclaimed_ground(w)] == [2]     # 箱 2 は、ロボットが空くまで残る


def test_remaining_handling_time_counts_when_choosing_the_robot():
    """着ける時刻 = 積み降ろしの残り + 走る時間（0.5 m/s）。満載で拠点へ運んでいる途中のロボットは空きに入らない。"""
    hauling = RobotRT(pos=(0.0, 30.0), phase=R.TO_DEPOT, bin_count=2, carrying_kg=20.0)   # cea15 F11: 満載（積載 2 箱）
    unloading = RobotRT(pos=(0.0, 0.0), busy_s=30.0, ready=False)       # 拠点で降ろしている（残り 30 s）
    a, b = RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))             # 拠点で待機している 2 台
    w = _world((), (hauling, unloading, a, b))
    w.ground = [GroundCrate(0, 0, (0.0, 40.0), 10.0, 0.0)]
    w.n_dropped = 1
    GroundOldest().dispatch(w, _phys(2, speed=0.5), 0.0)
    # 降ろしている 1 台は 30 + 40 ÷ 0.5 = 110 s、待機の 2 台は 80 s。同じなら番号の若い a
    assert a.target is w.ground[0] and [x.target for x in (hauling, unloading, b)] == [None, None, None]

    loading = RobotRT(pos=(0.0, 35.0), phase=R.AT_PICKUP, busy_s=10.0, bin_count=1, carrying_kg=10.0, ready=False)
    idle = RobotRT(pos=(0.0, 0.0))
    w = _world((), (idle, loading))
    w.ground = [GroundCrate(1, 0, (0.0, 40.0), 10.0, 5.0)]
    w.n_dropped = 2
    GroundOldest().dispatch(w, _phys(2, speed=0.5), 0.0)
    # 近くで積んでいる 1 台は 10 + 5 ÷ 0.5 = 20 s、拠点の 1 台は 80 s
    assert loading.target is w.ground[0] and idle.target is None


# ===== セルの集計 =====
def test_cell_aggregate_of_the_crate_columns():
    def run(rep: int, **kw) -> KappaRun:
        vals = {f.name: 0 for f in fields(Metrics)} | {"total_crates": 1} | kw
        return KappaRun(cell=KappaCell("S1", "vsp", "adjacent", 0.5, 0.1, "ground_oldest", 2, 8, 1),
                        rep=rep, seed=rep, design=KappaTheory(0.0, 0.0, 0.0), metrics=Metrics(**vals))
    (c,) = aggregate([
        run(0, makespan_s=7200.0, harvest_end_s=3600.0, dwell_mean_s=120.0, dwell_p95_s=300.0,
            dwell_max_s=600.0, ground_mean_s=60.0, ground_peak=2, out_peak=3),
        run(1, makespan_s=7200.0, harvest_end_s=5400.0, dwell_mean_s=240.0, dwell_p95_s=300.0,
            dwell_max_s=1200.0, ground_mean_s=120.0, ground_peak=4, out_peak=5)])
    assert (c.dwell_mean_min, c.dwell_p95_min, c.dwell_max_min, c.ground_mean_min) == (3.0, 5.0, 15.0, 1.5)
    assert (c.ground_peak, c.out_peak, c.harvest_end_h, c.tail_min, c.makespan_h) == (3.0, 4.0, 1.25, 45.0, 2.0)


# ===== 置き運用でない方式は、足した物に触らない =====
def test_other_methods_leave_the_ground_untouched():
    w, m = _run_real("vsp", "predictive_adaptive_reject", 3, 0.5, exp=EXP03)
    assert w.ground == [] and w.n_dropped == 0 and w.crate_log == [] and w.fresh == {}
    assert all(r.target is None and r.bin_log == [] for r in w.robots)
    assert (m.n_ground, m.dwell_mean_s, m.dwell_p95_s, m.dwell_max_s, m.ground_mean_s) == (0, 0.0, 0.0, 0.0, 0.0)
    assert (m.ground_peak, m.out_peak) == (0, 0)
    last_done = min(p.phase_s[P.DONE] for p in w.pickers)
    assert m.harvest_end_s == pytest.approx(m.makespan_s - last_done) and 0.0 < m.harvest_end_s <= m.makespan_s


# ===== 作業者の動きは、台数と積載に依らない =====
def test_pickers_do_not_depend_on_the_robots():
    wa, a = _run_real("vsp", "ground_oldest", 1, 0.5, r=1, exp=EXP)
    wb, b = _run_real("vsp", "ground_oldest", 5, 0.5, r=3, exp=EXP)
    put = lambda w: sorted((cid, t_put) for cid, t_put, _t_load, _t_depot in w.crate_log)
    assert put(wa) == put(wb) and len(put(wa)) == a.total_crates == b.total_crates   # 置いた時刻が厳密に同じ
    assert a.harvest_end_s == pytest.approx(b.harvest_end_s, abs=1e-6)
    for pa, pb in zip(wa.pickers, wb.pickers):
        assert (pa.crates, pa.carried_kg, pa.travel_m) == (pb.crates, pb.carried_kg, pb.travel_m)
        assert pa.phase_s[P.PICKING] == pb.phase_s[P.PICKING] and pa.phase_s[P.MOVING] == pb.phase_s[P.MOVING]


# ===== 動かして確かめる 1: 刻みの一致 =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("kappa", [1, 3])
def test_dt05_matches_dt005_with_crates_on_the_ground(training, kappa):
    _, a = _run_real(training, "ground_oldest", kappa, 0.5, exp=EXP)
    _, b = _run_real(training, "ground_oldest", kappa, 0.05, exp=EXP)
    assert a.total_crates == b.total_crates
    assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)   # 02 の待ちと同じ基準


# ===== 動かして確かめる 3: 毎 tick の見張り（積載 3 箱） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("n_robots", [1, 2])
def test_no_impossible_moves_with_crates_on_the_ground(training, n_robots, monkeypatch):
    rw = 30.0 / math.floor(30.0 / load_training_specs(EXP)[training].row_spacing)
    h, vsp, bad, n_load = 40.0, training == "vsp", [], [0]
    orig = agents._collect

    def collect(w, rid, phys, budget):
        r = w.robots[rid]
        c, before, pos0 = r.target, r.n_served, r.pos
        used = orig(w, rid, phys, budget)
        if c.cid in w.fresh and budget > w.fresh[c.cid] + 1e-9 and r.pos != pos0:
            bad.append(f"箱が置かれる前に動いた {c.cid}")
        if r.n_served > before:
            n_load[0] += 1
            if geometry.field_distance(r.pos, c.pos, w.field.H, w.vehicle_pitch) > phys.robot.pickup_radius + 1e-6:
                bad.append(f"離れた箱を積んだ {r.pos} {c.pos}")
            if vsp and 0 < c.pos[1] < h and round(r.pos[0] / rw) != round(c.pos[0] / rw):
                bad.append(f"樹冠越しに積んだ {r.pos} {c.pos}")
        return used

    monkeypatch.setattr(agents, "_collect", collect)

    def probe(w):
        for p in w.pickers:
            if p.phase in (P.WAITING, P.SELF_TO_DEPOT, P.SELF_RETURN) or p.phase_s[P.WAITING] > 1e-9:
                bad.append(f"作業者が待った・自分で運んだ {p.phase}")
        if w.n_dropped != len(w.ground) + sum(r.bin_count for r in w.robots) + len(w.crate_log):
            bad.append("箱の数が合わない（置いた数 ≠ 畝 + 荷台 + 拠点）")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")
        targets = [r.target.cid for r in w.robots if r.target is not None]
        if len(targets) != len(set(targets)):
            bad.append("2 台が同じ箱へ向かっている")
        on_ground = {c.cid for c in w.ground}
        for r in w.robots:
            if r.serving is not None:
                bad.append("ロボットが人へ向かっている")
            if r.target is not None and (r.target.cid not in on_ground or r.phase is not R.TO_PICKUP):
                bad.append("畝に無い箱へ向かっている・相が合わない")
            if r.bin_count > 3 or len(r.bin_log) != r.bin_count:
                bad.append(f"荷台が合わない {r.bin_count} {len(r.bin_log)}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")

    w, m = _run_real(training, "ground_oldest", 3, 0.5, r=n_robots, probe=probe, exp=EXP)
    assert bad == []
    assert n_load[0] == m.n_ground == m.total_crates == m.n_exchanges == m.n_crates_eff > 0 and m.n_self == 0
    assert m.wait_s == pytest.approx(0.0, abs=1e-9) and m.max_wait_s == 0.0
    assert sorted(cid for cid, *_ in w.crate_log) == list(range(m.n_ground))
    # 置かれた tick に、もう手前にいたロボットが積み始めると、2 つの時刻は 1e-9 s 以下の幅で前後しうる（計画 §6.12.10 の 4）
    assert all(t_put <= t_load + 1e-6 and t_load <= t_depot for _cid, t_put, t_load, t_depot in w.crate_log)
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))    # 届いた量 = 手放した量
    assert m.harvest_end_s <= m.makespan_s
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
        assert p.phase_s[P.EXCHANGING] == pytest.approx(10.0 * p.crates, abs=1e-6)  # 置く 10 s × 箱数
    if n_robots == 1:
        assert m.n_tours < m.n_exchanges                                            # 2 箱以上の巡回がある
