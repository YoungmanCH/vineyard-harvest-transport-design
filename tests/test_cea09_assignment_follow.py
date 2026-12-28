"""cea09（ロボットの担当の決め方: 区域固定・追従）: 設定、組の分け方、区域固定の配車、追従の「載せる・付く・待つ・置く」、
今ある方式が変わらないこと、動かして確かめる 3 つ（刻みの一致・足し算との一致・毎 tick の見張り）、
畝の箱と付いているロボットを動画に描くこと、F2 の調査（置く直前の状態の控え方・分け方と、戻りと満杯が同じ tick に重なる場面）。

計画は CEA/experiments/projects/09-assignment-follow/plan.md。期待値は計画書 §6.14 の手計算。
"""
from __future__ import annotations

import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.analysis.kappa import KappaCellAgg
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain import assignment, geometry
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import KappaRun, base_name, grid_setup, tree_setup
from src.experiment.records import check_columns
from src.sim_rt import agents, engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import Follow, FollowDrop, PredictiveAdaptive, ZonePredictiveAdaptive, get_policy
from src.sim_rt.recorder import FrameRecorder
from src.sim_rt.state import GroundCrate, P, R, PickerRT, Request, RobotRT, UnitBoard, World
from src.sim_rt.trace import Frame, PickerSnap, RobotSnap, RtTrace

ZONE, PAIR = "cea09_zone", "cea09_pair"
EXP03 = "cea03_milkrun_sweep"


# ===== 設定 =====
def test_setups_are_cea03_with_the_assignment_methods():
    z, p, ref = load_setup(ZONE), load_setup(PAIR), load_setup(EXP03)
    assert isinstance(z, Cea02Setup) and isinstance(p, Cea02Setup)
    for s in (z, p):                                                     # 積載・物理・反復は 03 と同じ
        for part in ("crate", "breaks", "rt"):
            assert getattr(s, part) == getattr(ref, part)
        assert s.kappa.levels == ref.kappa.levels == [1, 2, 5]
        assert (s.u_levels, s.harvest_modes, s.trainings, s.robot_speed_levels) == (
            ref.u_levels, ref.harvest_modes, ref.trainings, ref.robot_speed_levels)
    # 配車: 台数 = 人数は 03 と同じ。区域固定は 1 組 1 台で、2 台め（cea15 F19）だけを書かない
    assert ref.dispatch.second_robot and p.dispatch == ref.dispatch
    assert z.dispatch == ref.dispatch.model_copy(update={"second_robot": False})
    # 区域固定の 2・3 台: 区画・物理は 03 のまま。台数は 2・3、方式は区域固定の 1 つ
    assert z.conditions == ref.conditions and (z.robot, z.picker) == (ref.robot, ref.picker)
    assert z.kappa.robots == [2, 3] and z.methods == ["zone_predictive_adaptive"]
    # 台数 = 人数: 広さと人数は 03 のまま、台数を人数に合わせる。F2 が使う 2 つの時間を足す
    assert [(c.name, c.width, c.length, c.pickers, c.robots) for c in p.conditions] == [
        ("S1R8", 60.0, 40.0, 8, 8), ("M3R5", 100.0, 100.0, 5, 5)]
    assert [(c.width, c.length, c.pickers) for c in p.conditions] == [
        (c.width, c.length, c.pickers) for c in ref.conditions]
    assert p.kappa.robots == [] and [c.name for c in grid_setup(p).conditions] == ["S1R8", "M3R5"]
    assert [base_name(c.name) for c in p.conditions] == ["S1", "M3"]
    assert p.robot == ref.robot.model_copy(update={"ground_load_time": 10.0})
    assert p.picker == ref.picker.model_copy(update={"drop_time": 10.0})
    assert p.methods == ["predictive_adaptive", "zone_predictive_adaptive", "follow_f1", "follow_f2"]
    n_zone = (len(z.conditions) * len(z.kappa.robots) * len(z.kappa.levels) * len(z.trainings)
              * len(z.methods) * z.rt.n_reps)
    n_pair = len(p.conditions) * len(p.kappa.levels) * len(p.trainings) * len(p.methods) * p.rt.n_reps
    assert (n_zone, n_pair, n_zone + n_pair) == (180, 360, 540)          # 2×2×3×3×1×5、2×3×3×4×5
    assert load_training_specs(ZONE) == load_training_specs(PAIR) == load_training_specs(EXP03)
    assert isinstance(get_policy("zone_predictive_adaptive"), ZonePredictiveAdaptive)
    assert type(get_policy("follow_f1")) is Follow and type(get_policy("follow_f2")) is FollowDrop
    assert ZonePredictiveAdaptive.grouped is True
    assert [getattr(get_policy(m), "grouped", False) for m in p.methods] == [False, True, False, False]


def test_report_columns_exist_in_records():
    for exp, methods, field, method in ((ZONE, ["zone_predictive_adaptive"], "M3R3", "zone_predictive_adaptive"),
                                        (PAIR, load_setup(PAIR).methods, "M3R5", "follow_f1")):
        report = load_report(exp, KappaReportSpec)
        check_columns({"runs": (report.columns.runs, KappaRun), "cells": (report.columns.cells, KappaCellAgg)})
        assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(report.columns.runs + report.columns.cells)
        assert report.figures.methods == methods
        assert [(c.field, c.method) for c in report.viz_cells] == [(field, method)]
    a, b = load_report(ZONE, KappaReportSpec), load_report(PAIR, KappaReportSpec)
    assert a.columns == b.columns                                        # 2 つの結果を、同じ列で並べる


# ===== 組の分け方（純関数） =====
def test_picker_groups():
    assert assignment.picker_groups(8, 3) == (0, 0, 0, 1, 1, 1, 2, 2)    # 3・3・2 人
    assert assignment.picker_groups(8, 2) == (0, 0, 0, 0, 1, 1, 1, 1)
    assert assignment.picker_groups(5, 2) == (0, 0, 0, 1, 1)             # 3・2 人
    assert assignment.picker_groups(5, 3) == (0, 0, 1, 1, 2)             # 2・2・1 人
    assert assignment.picker_groups(5, 5) == (0, 1, 2, 3, 4)             # 1 人に 1 台
    assert assignment.picker_groups(8, 1) == (0,) * 8                    # 1 台なら組は 1 つ
    assert assignment.picker_groups(2, 3) == (0, 1)                      # 台数が多ければ、後ろの組は 0 人


def test_unit_groups():
    g = assignment.picker_groups
    # S1 の棚: 15 単位・8 人。分け前は 2,2,2,2,2,2,2,1
    assert assignment.unit_groups(15, g(8, 2)) == (0,) * 8 + (1,) * 7
    assert assignment.unit_groups(15, g(8, 3)) == (0,) * 6 + (1,) * 6 + (2,) * 3
    assert assignment.unit_groups(15, g(8, 8)) == (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7)
    # M3 の棚: 25 単位・5 人（5 つずつ）。S1 の垣根: 48 単位・8 人（6 つずつ）
    assert assignment.unit_groups(25, g(5, 2)) == (0,) * 15 + (1,) * 10
    assert assignment.unit_groups(25, g(5, 3)) == (0,) * 10 + (1,) * 10 + (2,) * 5
    assert assignment.unit_groups(48, g(8, 3)) == (0,) * 18 + (1,) * 18 + (2,) * 12
    assert assignment.unit_groups(3, g(5, 5)) == (0, 1, 2)               # 単位が人数より少ない: 後ろの 2 人は 0
    assert assignment.unit_groups(7, g(4, 1)) == (0,) * 7                # 1 台: 全部が組 0


def _units4() -> tuple[HarvestUnit, ...]:
    """x = 0.5・1.5・2.5・3.5 の 4 本の畝（y = 1〜9）。畝幅 1 m。"""
    return tuple(HarvestUnit(key=(k, 0), bunches=(Bunch(k + 0.5, 1.0, 1.0), Bunch(k + 0.5, 9.0, 1.0)),
                             near=(k + 0.5, 1.0), far=(k + 0.5, 9.0)) for k in range(4))


def test_board_claims_only_units_of_the_group():
    field, units = Field(4.0, 10.0), _units4()
    board = UnitBoard(units=units, taken=[False] * 4, owner=(0, 0, 1, 1))
    assert board.claim_nearest((0.0, 0.0), field, 1.0, 1) == (units[2], False)   # 組 1 のうち近い方（組 0 は近くても取らない）
    assert board.any_free(1) and board.claim_nearest((0.0, 0.0), field, 1.0, 1) == (units[3], False)
    assert not board.any_free(1) and board.claim_nearest((0.0, 0.0), field, 1.0, 1) is None
    assert board.any_free() and board.any_free(0)
    assert board.claim_nearest((0.0, 0.0), field, 1.0) == (units[0], False)      # 組を渡さなければ、従来どおり全部から
    assert board.claim_nearest((0.0, 0.0), field, 1.0, 0) == (units[1], False)
    assert not board.any_free() and not board.any_free(0)
    plain = UnitBoard(units=units, taken=[False] * 4)                            # 区域を分けない台帳（owner は空）
    assert plain.owner == () and plain.any_free()
    assert plain.claim_nearest((0.0, 0.0), field, 1.0) == (units[0], False)


def _phys_real(exp: str, kappa: int, speed: float | None = None):
    s = load_setup(exp)
    return tree_setup(s, "adjacent", s.base_speed if speed is None else speed, 0.1, kappa)


def _small(exp: str, training: str, n: int, r: int) -> Condition:
    return Condition(name="t", scale="t", field=Field(W=30.0, H=40.0), N=n, R=r,
                     training=load_training_specs(exp)[training])


def test_grouped_world_splits_the_units_and_seats_each_picker_in_its_zone():
    """30 × 40 m の棚は畝 7 本。4 人・2 台 → 組は (0,0,1,1)、分け前は 2,2,2,1 → 組 0 が畝 0〜3、組 1 が畝 4〜6。"""
    cond, phys = _small(ZONE, "overhead_nocross", 4, 2), _phys_real(ZONE, 1)
    w = runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent", grouped=True)
    assert w.groups == (0, 0, 1, 1) and w.board.owner == (0, 0, 0, 0, 1, 1, 1)
    assert [w.group_of(i) for i in range(4)] == [0, 0, 1, 1]
    assert w.board.taken == [True, True, False, False, True, True, False]        # 各人は自分の組の、拠点に近い畝から
    assert [p.seq == w.board.units[k].bunches for p, k in zip(w.pickers, (0, 1, 4, 5))] == [True] * 4
    v = runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")   # 区域を分けない（従来）
    assert v.groups == () and v.board.owner == () and v.group_of(2) is None
    assert v.board.taken == [True, True, True, True, False, False, False]
    assert [p.rate_kg_s for p in w.pickers] == [p.rate_kg_s for p in v.pickers]  # 人ごとの速さは同じ（同じ種）


# ===== 手組みの世界（x = 0 の 1 本の線の上。距離は y の差） =====
def _phys(kappa: int, speed: float = 10.0):
    """置く 10 s・積む 1 箱 10 s・降ろす 1 箱 10 s・手前で止まる距離 0。摘む速さは作業者ごとに与える。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, full_order="fifo"),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _world(pickers: tuple[PickerRT, ...], robots: tuple[RobotRT, ...]) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers, robots=robots)


def _picker(crate_kg: float, pick_left: float, y: float = 40.0) -> PickerRT:
    """(0, y) で摘んでいる 1 人。摘む速さ 0.125 kg/s（1 tick で 0.0625 kg。2 進数でちょうど表せる値）。"""
    return PickerRT(pos=(0.0, y), seq=(), crate_kg=crate_kg, pick_left=pick_left, phase=P.PICKING,
                    rate_kg_s=0.125)


def _steps(w: World, phys, c: Clock, pol, n: int, erec: CrateEventRecorder | None = None) -> None:
    for _ in range(n):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        if erec is not None:
            erec.capture(w, c.t)


def _finish(w: World, phys, c: Clock, pol, erec: CrateEventRecorder | None = None) -> None:
    while not engine.done(w) and c.t < 1e6:
        _steps(w, phys, c, pol, 1, erec)
    if erec is not None:
        erec.finalize(w, c.t)


# ===== 区域固定の配車 =====
def _zone_world(waiting: tuple[int, ...]) -> World:
    """(0, 10)・(0, 20)・(0, 30)・(0, 40) の 4 人。waiting の人は満杯で待っている（並びの順に満杯になった）。2 台は拠点。"""
    ps = tuple(PickerRT(pos=(0.0, 10.0 * (i + 1)), seq=(), crate_kg=10.0, phase=P.WAITING) if i in waiting
               else _picker(0.0, 10.0, y=10.0 * (i + 1)) for i in range(4))
    w = _world(ps, (RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))))
    w.requests = [Request(i, ps[i].pos) for i in waiting]
    return w


def test_zone_robot_serves_only_its_own_group():
    """組は (0,0,1,1)。作業者 2 が先、作業者 1 が後に満杯。区域固定は、ロボット 0 → 作業者 1、ロボット 1 → 作業者 2。
    共有（History）は、満杯になった順に近いロボットから当てるので、ロボット 0 → 作業者 2、ロボット 1 → 作業者 1。"""
    phys = _phys(1)
    w = _zone_world((2, 1))
    w.groups = (0, 0, 1, 1)
    ZonePredictiveAdaptive().dispatch(w, phys, 0.0)
    assert [(r.serving, r.phase) for r in w.robots] == [(1, R.TO_PICKUP), (2, R.TO_PICKUP)] and w.n_due_now == 0
    v = _zone_world((2, 1))
    PredictiveAdaptive().dispatch(v, phys, 0.0)
    assert [(r.serving, r.phase) for r in v.robots] == [(2, R.TO_PICKUP), (1, R.TO_PICKUP)]


def test_zone_robot_does_not_help_another_group():
    """満杯は組 1 の作業者 2 だけ。区域固定のロボット 0 は、空いていても拠点で待つ。共有ならロボット 0 が向かう。"""
    phys = _phys(1)
    w = _zone_world((2,))
    w.groups = (0, 0, 1, 1)
    ZonePredictiveAdaptive().dispatch(w, phys, 0.0)
    assert [(r.serving, r.phase) for r in w.robots] == [(None, R.IDLE), (2, R.TO_PICKUP)]
    v = _zone_world((2,))
    PredictiveAdaptive().dispatch(v, phys, 0.0)
    assert [(r.serving, r.phase) for r in v.robots] == [(2, R.TO_PICKUP), (None, R.IDLE)]


def test_zone_policy_needs_a_grouped_world():
    with pytest.raises(ValueError):
        ZonePredictiveAdaptive().dispatch(_zone_world((2,)), _phys(1), 0.0)     # 組の無い世界


# ===== 追従: 摘む物がまだあるか =====
def test_more_to_pick():
    two = (Bunch(0.0, 1.0, 1.0), Bunch(0.0, 2.0, 1.0))
    w = _world((PickerRT(pos=(0.0, 1.0), seq=two, pick_left=0.1),      # 今の房の残りがある
                PickerRT(pos=(0.0, 1.0), seq=two, i=0),                # 今の房は摘み終えた。次の房がある
                PickerRT(pos=(0.0, 2.0), seq=two, i=1),                # 最後の房を摘み終えた
                PickerRT(pos=(0.0, 2.0), seq=two, i=2)), ())           # 単位を終えて番号も進んだ（最後の端数の箱）
    assert [agents.more_to_pick(w, i) for i in range(4)] == [True, True, False, False]
    assert agents.nothing_left(w, 2, _phys(1)) is False                # 収穫単位の無い世界の判定は、摘み終えた房も数える
    units = _units4()[:2]
    w.board = UnitBoard(units=units, taken=[True, False])              # 空いている単位が 1 つ残っている
    assert agents.more_to_pick(w, 2) is True
    w.board = UnitBoard(units=units, taken=[True, False], owner=(0, 1))
    w.groups = (0, 0, 0, 1)                                            # 区域固定: 空いているのは組 1 の単位だけ
    assert [agents.more_to_pick(w, 2), agents.more_to_pick(w, 3)] == [False, True]
    w.board = UnitBoard(units=units, taken=[True, True], owner=(0, 1))
    assert agents.more_to_pick(w, 3) is False


# ===== 追従: 荷台に載せる（agents.start_load） =====
def _held(kappa_used: int, pick_left: float, *, crate_kg: float = 10.0, waited: float = 0.25) -> World:
    """(0, 40) で、箱を持って止まった 1 人（この tick の途中に満杯。tick の終わりまで 0.25 s）と、そばに付いた 1 台。"""
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=crate_kg, pick_left=pick_left, phase=P.WAITING,
                 cur_wait_s=waited, wait_tick_s=0.25, rate_kg_s=0.125)
    p.phase_s[P.WAITING] = waited
    r = RobotRT(pos=(0.0, 40.0), phase=R.TO_PICKUP, mate=0, attached=True, bin_count=kappa_used,
                carrying_kg=10.0 * kappa_used, ready=False)
    w = _world((p,), (r,))
    w.requests.append(Request(0, p.pos))
    return w


def test_start_load_with_room_left_goes_on_picking():
    w = _held(0, 5.0)
    agents.start_load(w, 0, 0, _phys(3), wait_for_return=True)
    p, r = w.pickers[0], w.robots[0]
    assert (p.phase, p.resumed, p.credit_s, p.waits, p.cur_wait_s, p.phase_s[P.WAITING]) == (
        P.PICKING, 1, 0.25, [0.0], 0.0, 0.0)
    assert (p.crates, p.carried_kg, p.crate_kg) == (1, 10.0, 0.0) and w.requests == []
    assert (r.bin_count, r.carrying_kg, r.n_served, r.leave_s, r.attached, r.phase) == (
        1, 10.0, 1, None, True, R.TO_PICKUP)


def test_start_load_filling_the_bed_sends_the_robot_and_f1_waits():
    w = _held(1, 5.0)                                                  # 積載 2・荷台に 1 箱 → この箱で満載
    agents.start_load(w, 0, 0, _phys(2), wait_for_return=True)
    p, r = w.pickers[0], w.robots[0]
    assert (p.phase, p.resumed, p.credit_s, p.waits, p.cur_wait_s, p.phase_s[P.WAITING]) == (
        P.WAITING, 0, 0.0, [], 0.25, 0.25)                             # 箱を持たずに待つ。待ちは満杯の時刻から続く
    assert (p.crates, p.carried_kg, p.crate_kg) == (1, 10.0, 0.0) and w.requests == []
    assert (r.bin_count, r.carrying_kg, r.n_served, r.leave_s) == (2, 20.0, 1, 0.25)
    assert (r.attached, r.phase) == (True, R.TO_PICKUP)                # 離れるのは _escort（ロボットの番）


def test_start_load_filling_the_bed_in_f2_goes_on_picking():
    w = _held(1, 5.0)
    agents.start_load(w, 0, 0, _phys(2), wait_for_return=False)
    p, r = w.pickers[0], w.robots[0]
    assert (p.phase, p.resumed, p.credit_s, p.waits, p.phase_s[P.WAITING]) == (P.PICKING, 1, 0.25, [0.0], 0.0)
    assert (r.bin_count, r.leave_s) == (2, 0.25)


def test_start_load_of_the_last_crate_sends_the_robot_without_waiting():
    w = _held(0, 0.0, crate_kg=5.0)                                    # 摘む物が無い。端数 5 kg の箱。荷台は空（積載 3）
    agents.start_load(w, 0, 0, _phys(3), wait_for_return=True)
    p, r = w.pickers[0], w.robots[0]
    assert (p.phase, p.resumed, p.credit_s, p.waits) == (P.PICKING, 1, 0.25, [0.0])   # 次の _pick が DONE にする
    assert (p.crates, p.carried_kg) == (1, 5.0)
    assert (r.bin_count, r.carrying_kg, r.leave_s) == (1, 5.0, 0.25)


def test_start_load_keeps_an_older_wait_as_one_event():
    """前の tick から待っていた人に呼ぶと、待ちは外さず 1 件として確定する。ロボットは tick の終わりに出る（0 秒前）。"""
    w = _held(0, 5.0, waited=3.0)
    agents.start_load(w, 0, 0, _phys(1), wait_for_return=False)
    p, r = w.pickers[0], w.robots[0]
    assert (p.phase, p.credit_s, p.waits, p.cur_wait_s, p.phase_s[P.WAITING]) == (P.PICKING, 0.0, [3.0], 0.0, 3.0)
    assert (r.bin_count, r.leave_s) == (1, 0.0)


# ===== 追従の配車 =====
def test_follow_needs_one_robot_per_picker():
    w = _world((_picker(0.0, 1.0),), (RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))))
    with pytest.raises(ValueError):
        Follow().dispatch(w, _phys(1), 0.0)


def test_first_tick_attaches_each_robot_to_its_picker():
    done = PickerRT(pos=(0.0, 0.0), seq=(), phase=P.DONE)             # 初めから摘む物が無い人
    w = _world((_picker(0.0, 1.0), done), (RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))))
    Follow().dispatch(w, _phys(1), 0.0)
    assert [(r.mate, r.attached, r.phase, r.serving) for r in w.robots] == [
        (0, True, R.TO_PICKUP, None), (1, False, R.IDLE, None)]


# ===== 動かして確かめる 2: 足し算との一致（追従 F1。1 人・1 台・積載 2 箱） =====
def test_f1_matches_the_sum():
    """(0, 40) の 1 人。30.25 s・110.25 s に満杯、そのあと端数 5 kg。ロボットは初めからそばにいる。10 m/s。

    足し算: 1 箱目 30.25（載せて続ける）。2 箱目 110.25 で満載 → ロボットは 110.25 に出て、4 s で拠点（114.25）、
    2 箱を降ろす 20 s（134.25）、4 s で戻る（138.25）。作業者はその 28 s を待つ。138.25 から 5 kg を 40 s で摘み
    178.25 に終わる。端数の箱を載せたロボットは 178.25 に出て、拠点 182.25、降ろす 10 s で 192.25。
    """
    p, r = _picker(crate_kg=6.21875, pick_left=18.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, erec = _world((p,), (r,)), _phys(2), Clock(dt=0.5), Follow(), CrateEventRecorder()
    erec.capture(w, c.t)
    _steps(w, phys, c, pol, 61, erec)                       # 61 tick 目（30.0〜30.5 s）の途中、30.25 s に 1 箱目が満杯
    assert (r.mate, r.attached, r.bin_count, r.carrying_kg, r.n_served, r.leave_s) == (0, True, 1, 10.0, 1, None)
    assert (p.phase, p.credit_s, p.crates, p.crate_kg, p.waits, p.resumed) == (P.PICKING, 0.25, 1, 0.0, [0.0], 1)
    assert p.phase_s[P.WAITING] == 0.0 and w.requests == [] and r.pos == (0.0, 40.0)
    _steps(w, phys, c, pol, 160, erec)                      # 221 tick 目（110.0〜110.5 s）の途中、110.25 s に 2 箱目で満載
    assert (p.phase, p.crate_kg, p.crates, p.cur_wait_s, p.credit_s, p.waits) == (P.WAITING, 0.0, 2, 0.25, 0.0, [0.0])
    assert (r.attached, r.phase, r.bin_count, r.leave_s) == (False, R.TO_DEPOT, 2, None)
    assert r.pos == (0.0, 37.5)                             # 110.25 s に出て 0.25 s 走った（2.5 m）。tick の頭から走れば 35.0
    _finish(w, phys, c, pol, erec)
    assert c.t == 192.5                                     # 降ろし終わり 192.25 の tick の終わり
    assert p.phase is P.DONE and p.waits == pytest.approx([0.0, 28.0, 0.0], abs=1e-9)
    assert (p.crates, p.carried_kg, w.delivered_kg, p.resumed) == (3, 25.0, 25.0, 3)
    assert (p.phase_s[P.PICKING], p.phase_s[P.EXCHANGING]) == (150.25, 0.0)
    assert (p.phase_s[P.WAITING], p.phase_s[P.DONE]) == pytest.approx((28.0, 14.25), abs=1e-9)
    assert (r.n_served, r.n_tours, r.n_tours_1, r.n_tours_2, r.bin_count, r.attached) == (3, 2, 1, 1, 0, False)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 80.0), abs=1e-9)
    assert r.busy_total_s == pytest.approx(192.25, abs=1e-9)   # 初めから降ろし終わりまで、付く・走る・降ろすのどれか
    assert w.ground == [] and w.n_dropped == 0 and w.crate_log == []
    m = metrics(w, c, erec.events)
    assert (m.total_crates, m.n_exchanges, m.n_self, m.n_tours, m.n_ground, m.n_crates_eff) == (3, 3, 0, 2, 0, 3)
    assert (m.wait_s, m.mean_wait_s, m.max_wait_s) == pytest.approx((28.0, 28.0 / 3, 28.0), abs=1e-9)
    assert m.harvest_end_s == pytest.approx(178.25, abs=1e-9) and m.makespan_s == 192.5
    # 箱ごとの記録: 1・3 箱目は満杯と同じ tick に手放した（非収穫 0 秒）。2 箱目は 110.5 → 138.5 の 28 s
    assert [(e.t_full, e.t_done, e.mode) for e in erec.events] == [
        (30.5, 30.5, "robot"), (110.5, 138.5, "robot"), (178.5, 178.5, "robot")]
    assert [e.harvest_s for e in erec.events] == pytest.approx([30.25, 80.0, 40.0], abs=1e-9)
    assert m.eff == pytest.approx((1.0 + 80.0 / 108.0 + 1.0) / 3, abs=1e-9)


def test_f2_goes_on_picking_while_the_robot_is_away():
    """上と同じ世界を F2 で。満載で出た後も待たずに摘む: 110.25 + 40 = 150.25 に摘み終わる。ロボットは 138.25 に戻って
    いるので、端数の箱は荷台に載る（畝には置かない）。150.25 に出て、拠点 154.25、降ろす 10 s で 164.25。"""
    p, r = _picker(crate_kg=6.21875, pick_left=18.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, erec = _world((p,), (r,)), _phys(2), Clock(dt=0.5), FollowDrop(), CrateEventRecorder()
    erec.capture(w, c.t)
    _finish(w, phys, c, pol, erec)
    assert c.t == 164.5
    assert p.phase is P.DONE and p.waits == [0.0, 0.0, 0.0]
    assert (p.phase_s[P.PICKING], p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (150.25, 0.0, 0.0)
    assert (p.crates, p.carried_kg, w.delivered_kg) == (3, 25.0, 25.0)
    assert w.n_dropped == 0 and w.crate_log == [] and w.ground == []
    assert (r.n_served, r.n_tours, r.n_tours_1, r.n_tours_2) == (3, 2, 1, 1)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 80.0), abs=1e-9)
    m = metrics(w, c, erec.events)
    assert (m.total_crates, m.n_exchanges, m.n_self, m.n_ground, m.n_crates_eff, m.wait_s) == (3, 3, 0, 0, 3, 0.0)
    assert m.harvest_end_s == pytest.approx(150.25, abs=1e-9) and m.eff == 1.0
    assert all(e.t_full == e.t_done for e in erec.events)   # 3 箱とも、非収穫 0 秒


def test_f2_puts_crates_down_while_the_robot_is_away():
    """積載 1 箱・0.5 m/s（片道 80 s）。ロボットは 1 箱ごとに拠点へ行き、その間に次の箱が満杯になる。

    足し算: 1 箱目 30.25 に載せる → ロボットは拠点 110.25・降ろす 10 s（120.25）。2 箱目は 110.25 に満杯 → 畝に置く
    （10 s。120.25 から摘む）。ロボットは 120.25 に出て、箱 0 に 200.25、積む 10 s（210.25）、拠点 290.25、降ろし 300.25。
    3 箱目は 200.25 に満杯 → 置く（210.25 から摘む）。端数 5 kg は 250.25 に摘み終わり → 置く（260.25 に終わる）。
    ロボットは 300.25 → 箱 1 に 380.25 → 390.25 → 拠点 470.25 → 480.25 → 箱 2 に 560.25 → 570.25 → 拠点 650.25 → 660.25。
    """
    p, r = _picker(crate_kg=6.21875, pick_left=28.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, erec = _world((p,), (r,)), _phys(1, speed=0.5), Clock(dt=0.5), FollowDrop(), CrateEventRecorder()
    erec.capture(w, c.t)
    _finish(w, phys, c, pol, erec)
    assert c.t == 660.5
    log = [(0, 110.25, 200.25, 290.25), (1, 200.25, 380.25, 470.25), (2, 250.25, 560.25, 650.25)]
    assert [x[0] for x in w.crate_log] == [0, 1, 2] and [x[1] for x in w.crate_log] == [110.25, 200.25, 250.25]
    for got, want in zip(w.crate_log, log):
        assert got == pytest.approx(want, abs=1e-6)
    assert (p.crates, p.carried_kg, w.delivered_kg, w.n_dropped) == (4, 35.0, 35.0, 3)
    assert p.phase is P.DONE and p.waits == [0.0] and p.phase_s[P.WAITING] == 0.0   # 待ちの記録は、荷台に載せた 1 箱の分だけ
    assert p.phase_s[P.PICKING] == 230.25 and p.phase_s[P.EXCHANGING] == pytest.approx(30.0, abs=1e-9)
    assert (r.n_served, r.n_tours, r.n_tours_1, r.attached, r.bin_count) == (4, 4, 4, False, 0)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((120.0, 160.0), abs=1e-6)
    m = metrics(w, c, erec.events)
    assert (m.n_ground, m.total_crates, m.n_exchanges, m.n_self, m.n_crates_eff, m.wait_s) == (3, 4, 4, 0, 4, 0.0)
    assert m.harvest_end_s == pytest.approx(260.25, abs=1e-9)
    assert (m.dwell_mean_s, m.dwell_max_s) == pytest.approx((850.0 / 3, 400.0), abs=1e-6)   # 180・270・400
    assert m.ground_mean_s == pytest.approx(580.0 / 3, abs=1e-6)                             # 90・180・310
    assert (m.ground_peak, m.out_peak) == (2, 3)


def test_f2_robot_loads_the_put_crate_before_rejoining():
    """戻ったロボットは、相手が置いた箱を積んでから付く。付いた後は、満杯の箱が荷台に載る（積載 2 箱・10 m/s）。

    始まり: ロボットは拠点。相手（(0, 40)）が置いた箱 0 が (0, 20) にある。
    足し算: 箱 0 へ 2 s、積む 10 s（12.0）。相手へ 2 s（14.0）で付く。30.25 に満杯 → 載せて満載 → 拠点 34.25、
    2 箱を降ろす 20 s（54.25）。相手は 0.5 kg を 4 s で摘み 34.25 に終わる。ロボットがいないので端数の箱を置く
    （44.25 に終わる）。ロボットは 54.25 → 箱 1 に 58.25 → 積む（68.25）→ 拠点 72.25 → 降ろす 10 s で 82.25。
    """
    p = _picker(crate_kg=6.21875, pick_left=4.28125)
    p.crates, p.carried_kg = 1, 10.0                        # 箱 0 は、もう手放した分
    r = RobotRT(pos=(0.0, 0.0), mate=0)                     # 拠点で降ろし終えた所（付いていない）
    w, phys, c, pol = _world((p,), (r,)), _phys(2), Clock(dt=0.5), FollowDrop()
    w.ground, w.n_dropped = [GroundCrate(0, 0, (0.0, 20.0), 10.0, 0.0)], 1
    _steps(w, phys, c, pol, 4)                              # 2.0 s: 箱 0 に着いて積み始める
    assert (r.phase, r.bin_count, r.busy_s, r.attached, w.ground) == (R.AT_PICKUP, 1, 10.0, False, [])
    _steps(w, phys, c, pol, 24)                             # 14.0 s: 相手のそばに着いて付く
    assert (r.attached, r.pos, r.bin_count, r.phase) == (True, (0.0, 40.0), 1, R.TO_PICKUP)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((20.0, 20.0), abs=1e-9)
    _finish(w, phys, c, pol)
    assert c.t == 82.5
    assert [x[0] for x in w.crate_log] == [0, 1]
    for got, want in zip(w.crate_log, [(0, 0.0, 2.0, 34.25), (1, 34.25, 58.25, 72.25)]):
        assert got == pytest.approx(want, abs=1e-9)
    assert (r.n_served, r.n_tours, r.n_tours_1, r.n_tours_2, r.attached) == (3, 2, 1, 1, False)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((60.0, 100.0), abs=1e-9)
    assert (p.crates, p.carried_kg, w.delivered_kg, w.n_dropped) == (3, 20.5, 20.5, 2)
    assert p.phase is P.DONE and p.waits == [0.0] and p.phase_s[P.WAITING] == 0.0
    assert p.phase_s[P.PICKING] == 34.25 and p.phase_s[P.EXCHANGING] == pytest.approx(10.0, abs=1e-9)
    assert metrics(w, c).harvest_end_s == pytest.approx(44.25, abs=1e-9)


# ===== 小さな圃場（30 × 40 m）で 1 試行を回す =====
def _run09(training: str, method: str, kappa: int, dt: float, *, n: int, r: int, exp: str,
           speed: float | None = None, probe=None):
    """02 の _run_real と同じ形。区域固定の配車には区域つきの世界を渡し、ロボットの速さを変えられる。
    (世界, 指標, 箱ごとの記録) を返す。"""
    phys, pol = _phys_real(exp, kappa, speed), get_policy(method)
    w = runner.build_world(_small(exp, training, n, r), phys, u=0.1, seed=0, harvest_mode="adjacent",
                           grouped=getattr(pol, "grouped", False))
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events), erec.events


# ===== 区域固定の 1 台は、共有と同じ =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_zone_with_one_robot_equals_shared(training):
    _, a, _ = _run09(training, "zone_predictive_adaptive", 3, 0.5, n=4, r=1, exp=ZONE)
    _, b, _ = _run09(training, "predictive_adaptive", 3, 0.5, n=4, r=1, exp=ZONE)
    assert asdict(a) == asdict(b)                           # 指標の全部の列が厳密に同じ


# ===== 今ある方式は、足した物に触らない =====
def test_other_methods_leave_the_new_state_untouched():
    w, m, events = _run09("vsp", "predictive_adaptive_reject", 3, 0.5, n=4, r=1, exp=EXP03)
    assert w.groups == () and w.board.owner == ()
    assert all((r.mate, r.attached, r.leave_s, r.load_on_return) == (None, False, None, False) for r in w.robots)
    assert len(events) == m.total_crates == m.n_crates_eff
    assert all(e.t_done > e.t_full for e in events)         # 満杯と同じ tick に閉じる記録（追従だけの道）は 1 件も無い


# ===== 動かして確かめる 1: 刻みの一致 =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method,exp,r,kappa,speed", [
    ("zone_predictive_adaptive", ZONE, 2, 3, None),
    ("follow_f1", PAIR, 4, 2, None),
    ("follow_f2", PAIR, 4, 2, 0.05),                        # ロボットを遅くして、畝に置く・積む動きを通す
])
def test_dt05_matches_dt005(training, method, exp, r, kappa, speed):
    _, a, _ = _run09(training, method, kappa, 0.5, n=4, r=r, exp=exp, speed=speed)
    _, b, _ = _run09(training, method, kappa, 0.05, n=4, r=r, exp=exp, speed=speed)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
    assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)      # 02 の待ちと同じ基準
    assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)   # 07 の滞留と同じ基準（置かなければ 0）


# ===== 動かして確かめる 3: 毎 tick の見張り（区域固定。4 人・2 台・積載 3 箱） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_no_impossible_moves_in_zones(training, monkeypatch):
    rw = 30.0 / math.floor(30.0 / load_training_specs(ZONE)[training].row_spacing)
    h, vsp, bad, n_ex, unit_of = 40.0, training == "vsp", [], [0], {}
    orig = agents._pickup

    def pickup(w, rid, phys, budget):
        r = w.robots[rid]
        pid, before = r.serving, r.n_served
        used = orig(w, rid, phys, budget)
        if w.groups[pid] != rid:
            bad.append(f"ほかの組の人へ向かった {rid} {pid}")
        if r.n_served > before:
            n_ex[0] += 1
            p = w.pickers[pid]
            if vsp and 0 < p.pos[1] < h and round(r.pos[0] / rw) != round(p.pos[0] / rw):
                bad.append(f"樹冠越しの受け渡し {r.pos} {p.pos}")
        return used

    monkeypatch.setattr(agents, "_pickup", pickup)

    def probe(w):
        if not unit_of:
            unit_of.update({id(b): k for k, u in enumerate(w.board.units) for b in u.bunches})
        for pid, p in enumerate(w.pickers):
            if p.seq and w.board.owner[unit_of[id(p.seq[0])]] != w.groups[pid]:
                bad.append(f"ほかの組の単位を摘んでいる {pid}")
        for rid, r in enumerate(w.robots):
            if r.serving is not None and w.groups[r.serving] != rid:
                bad.append(f"ほかの組の人を受け持っている {rid} {r.serving}")
            if r.bin_count > 3:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")

    w, m, _ = _run09(training, "zone_predictive_adaptive", 3, 0.5, n=4, r=2, exp=ZONE, probe=probe)
    assert bad == [] and n_ex[0] > 0
    assert w.groups == (0, 0, 1, 1) and all(w.board.taken)                          # 全部の単位を摘み終えた
    assert m.n_crates_eff == m.total_crates == m.n_exchanges == n_ex[0] and m.n_self == 0
    assert all(r.n_served > 0 for r in w.robots)                                    # 2 台とも働いた
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))    # 届いた量 = 手放した量
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)


# ===== 動かして確かめる 3: 毎 tick の見張り（追従。4 人・4 台・積載 2 箱） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method,speed", [("follow_f1", None), ("follow_f2", None), ("follow_f2", 0.05)])
def test_no_impossible_moves_while_following(training, method, speed, monkeypatch):
    rw = 30.0 / math.floor(30.0 / load_training_specs(PAIR)[training].row_spacing)
    h, vsp, f2, kappa, radius = 40.0, training == "vsp", method == "follow_f2", 2, 2.0
    side = lambda x: math.floor(x / rw - 0.5)               # 垣根: 樹冠の線 (k+0.5)·rw で分けた通路の番号
    far = lambda y: min(y, h - y) > 1.0                     # 枕地から 1 m より離れている
    across = lambda a, b: vsp and 0 < a[1] < h and 0 < b[1] < h and round(a[0] / rw) != round(b[0] / rw)
    bad, prev, n_leave, loads, n_meet = [], [], [0], {}, [0]
    orig_escort, orig_load, orig_drop = agents._escort, agents.start_load, agents.start_drop

    def escort(w, rid, phys, budget):
        r = w.robots[rid]
        was, leave, n0 = r.attached, r.leave_s, sum(loads.values())
        used = orig_escort(w, rid, phys, budget)
        if sum(loads.values()) != n0:                       # (f9): 戻り着いて、その場で箱を載せた
            n_meet[0] += 1
            p = w.pickers[r.mate]
            if not f2 or was or r.leave_s is not None or r.load_on_return or r.attached == (r.phase is R.TO_DEPOT):
                bad.append(f"戻り着いて載せた時の状態が合わない {rid} {was} {r.leave_s} {r.attached} {r.phase}")
            if geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch) > radius + 1e-6 or across(r.pos, p.pos):
                bad.append(f"離れた所・樹冠越しに載せた {r.pos} {p.pos}")
        if was and leave is not None:                       # 箱が載って、拠点へ出た
            n_leave[0] += 1
            p = w.pickers[r.mate]
            if geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch) > radius + 1e-6:
                bad.append(f"離れた所から拠点へ出た {r.pos} {p.pos}")
            if r.attached or r.phase is not R.TO_DEPOT or abs(used - max(0.0, budget - leave)) > 1e-9:
                bad.append(f"拠点へ出る時刻・相が合わない {used} {budget} {leave}")
            if across(r.pos, p.pos):
                bad.append(f"樹冠越しに載せた {r.pos} {p.pos}")
        return used

    def load(w, pid, rid, phys, wait_for_return, arrived_s=None):
        loads[pid] = loads.get(pid, 0) + 1
        if pid != rid or not w.robots[rid].attached or w.pickers[pid].crate_kg <= 0.0:
            bad.append(f"付いていないロボット・空の箱を載せた {pid} {rid}")
        orig_load(w, pid, rid, phys, wait_for_return, arrived_s)

    def drop(w, pid, phys):
        from run_cea09_check import look
        if look(w, pid, phys, 0.5)["kind"] in ("same_tick", "soon"):   # (f9): すぐ着くなら、置かないはず
            bad.append(f"すぐ着くロボットがいるのに置いた {pid}")
        orig_drop(w, pid, phys)

    monkeypatch.setattr(agents, "_escort", escort)
    monkeypatch.setattr(agents, "start_load", load)
    monkeypatch.setattr(agents, "start_drop", drop)

    def probe(w):
        now = [p.pos for p in w.pickers] + [r.pos for r in w.robots]
        for a, b in zip(prev, now):
            if vsp and far(a[1]) and far(b[1]) and side(a[0]) != side(b[0]):
                bad.append(f"畝の途中で樹冠を越えた {a} {b}")
        prev[:] = now
        for i, (p, r) in enumerate(zip(w.pickers, w.robots)):
            mine = [c for c in w.ground if c.pid == i]
            held = f2 and p.phase is P.WAITING and p.crate_kg > 1e-9      # F2: すぐ戻るロボットを、箱を持って待っている
            if r.mate != i or r.serving is not None or r.leave_s is not None or r.load_on_return != held:
                bad.append(f"相手・担当・出る印が合わない {i}")
            if r.attached:
                if geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch) > radius + 1e-6:
                    bad.append(f"付いているのに離れている {r.pos} {p.pos}")
                if r.target is not None or mine or r.phase is not R.TO_PICKUP or p.phase is P.DONE:
                    bad.append(f"付いている時の状態が合わない {i}")
                if across(r.pos, p.pos):
                    bad.append(f"樹冠をはさんで付いている {r.pos} {p.pos}")
            if p.phase is P.WAITING and ((not f2 and p.crate_kg > 1e-9) or (f2 and p.crate_kg <= 1e-9) or r.attached):
                bad.append(f"待つはずのない所で待っている {i}")   # 待つのは、ロボットがいない間だけ。F1 は箱を持たず、F2 は箱を持つ
            if p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN):
                bad.append(f"自分で運んでいる {i}")
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if r.target is not None and (r.target.pid != i or r.target not in w.ground):
                bad.append(f"ほかの人の箱・畝に無い箱へ向かっている {i}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")
        if not f2 and (w.ground or w.n_dropped):
            bad.append("F1 なのに畝に箱がある")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")

    w, m, events = _run09(training, method, kappa, 0.5, n=4, r=4, exp=PAIR, speed=speed, probe=probe)
    n_load = sum(loads.values())
    assert bad == [] and n_load > 0 and n_leave[0] > 0
    assert m.total_crates == m.n_exchanges == m.n_crates_eff == len(events) > 0 and m.n_self == 0
    assert n_load + m.n_ground == m.total_crates                                    # 箱は、荷台に載せたか、畝に置いたか
    assert sum(len(p.waits) for p in w.pickers) == n_load                           # 載せた 1 箱に、待ち 1 件
    assert w.ground == [] and sorted(cid for cid, *_ in w.crate_log) == list(range(m.n_ground))
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))    # 届いた量 = 手放した量
    assert all(r.n_served > 0 and not r.attached and r.bin_count == 0 for r in w.robots)
    for i, p in enumerate(w.pickers):
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
        assert p.phase_s[P.EXCHANGING] == pytest.approx(10.0 * (p.crates - loads.get(i, 0)), abs=1e-6)   # 置く 10 s × 置いた箱数
    if not f2:
        assert m.n_ground == 0 and m.wait_s > 0.0 and m.max_wait_s > 0.0            # F1: 満載で出るたびに待つ
        assert sum(e.t_done > e.t_full for e in events) == sum(1 for p in w.pickers for x in p.waits if x > 1e-9)
    else:
        assert m.max_wait_s < 10.0                                                  # F2: 待つのは、置く時間（10 s）より短い間だけ
        if speed is not None:
            assert m.n_ground > 0                                                   # 遅いロボット: 戻る前に次の箱が満杯になり、畝に置く


# ===== 畝の箱を動画に描く =====
def test_frames_carry_the_crates_on_the_ground():
    """F2 で畝に置く世界（test_f2_puts_crates_down_while_the_robot_is_away と同じ）を、毎 tick 記録する。

    畝の箱は、置かれた tick の終わりから、ロボットが積み始める tick の頭まで、フレームに映る。箱 0 は 110.25 に
    置かれ 200.25 に積み始め、箱 1 は 200.25〜380.25、箱 2 は 250.25〜560.25（計画 §6.14）。
    """
    p, r = _picker(crate_kg=6.21875, pick_left=28.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, rec = _world((p,), (r,)), _phys(1, speed=0.5), Clock(dt=0.5), FollowDrop(), FrameRecorder()
    rec.capture(w, c.t)
    _finish(w, phys, c, pol, rec)
    assert len(rec.frames) == 1322 and rec.frames[-1].t == 660.5        # 0, 0.5, …, 660.5
    n = lambda t: len(rec.frames[round(t / 0.5)].ground)
    assert [n(t) for t in (110.0, 110.5, 200.0, 200.5, 250.0, 250.5, 380.0, 380.5, 560.0, 560.5, 660.5)] == [
        0, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0]
    assert rec.frames[round(250.5 / 0.5)].ground == ((0.0, 40.0), (0.0, 40.0))
    assert Frame(0.0, (), ()).ground == ()                               # 畝の箱を渡さない作り方（今あるコード）は空
    old = Frame.__new__(Frame)                                           # 畝の箱の項目を持たずに保存された、古い記録のフレーム
    old.__dict__.update({"t": 0.0, "pickers": (), "robots": ()})
    assert old.ground == ()


def test_frames_have_no_ground_crates_without_putting():
    """箱を置かない方式（追従 F1）の記録では、どのフレームも畝の箱が空。"""
    p, r = _picker(crate_kg=6.21875, pick_left=18.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, rec = _world((p,), (r,)), _phys(2), Clock(dt=0.5), Follow(), FrameRecorder()
    rec.capture(w, c.t)
    _finish(w, phys, c, pol, rec)
    assert len(rec.frames) == 386 and all(fr.ground == () for fr in rec.frames)   # 0, 0.5, …, 192.5


def test_animation_draws_ground_crates_only_when_present():
    import matplotlib.pyplot as plt
    from src.analysis import viz_rt

    def trace(ground):
        frames = tuple(Frame(t=float(k), pickers=(PickerSnap((1.0, 2.0), P.PICKING, 0, 0.0),),
                             robots=(RobotSnap((0.5, 0.5), R.TO_PICKUP, 0.0),), ground=ground[k]) for k in range(2))
        return RtTrace(field_W=50.0, field_H=60.0, depot=(0.0, 0.0), frames=frames, makespan=2.0)

    fig, anim = viz_rt.build_animation(trace([(), ((3.0, 4.0), (5.0, 6.0))]), "t")
    with_ground = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
    assert with_ground[-1] == "crate put on the ground"
    bunch, ground, pickers, robots, clock = anim._func(1)                 # 2 枚目: 畝に 2 箱
    assert ground.get_offsets().tolist() == [[3.0, 4.0], [5.0, 6.0]]
    assert clock.get_text() == "t =  0.00 h   crates on the ground: 2"
    assert ground.get_zorder() > pickers.get_zorder() and ground.get_zorder() < robots.get_zorder()
    assert anim._func(0)[1].get_offsets().tolist() == []                  # 1 枚目: 畝に箱なし
    assert anim._func(0)[-1].get_text() == "t =  0.00 h   crates on the ground: 0"
    plt.close(fig)

    fig, anim = viz_rt.build_animation(trace([(), ()]), "t")             # 畝の箱が 1 つも映らない記録
    without = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
    assert without == with_ground[:-1]                                    # 凡例は従来のまま
    arts = anim._func(1)
    assert len(arts) == 4 and arts[-1].get_text() == "t =  0.00 h"        # 三角も箱数も足さない
    plt.close(fig)


def test_frames_and_colors_show_the_attached_robot():
    """追従 F1 の足し算の世界（test_f1_matches_the_sum と同じ）。付いているのは、初め〜110.25 と 138.25〜178.25。"""
    from src.analysis.viz_style import FOLLOW_ATTACHED_COLOR, _ROBOT_COLOR, _ROBOT_WAIT_COLOR, robot_color
    p, r = _picker(crate_kg=6.21875, pick_left=18.78125), RobotRT(pos=(0.0, 40.0))
    w, phys, c, pol, rec = _world((p,), (r,)), _phys(2), Clock(dt=0.5), Follow(), FrameRecorder()
    rec.capture(w, c.t)
    _finish(w, phys, c, pol, rec)
    on = lambda t: rec.frames[round(t / 0.5)].robots[0].attached
    assert [on(t) for t in (0.0, 0.5, 110.0, 110.5, 138.0, 138.5, 178.0, 178.5, 192.5)] == [
        False, True, True, False, False, True, True, False, False]       # 0 s は、配車がまだ 1 回も走っていない
    assert RobotSnap((0.0, 0.0), R.TO_PICKUP, 0.0).attached is False      # 付いているかを渡さない作り方（今あるコード）は偽
    old = RobotSnap.__new__(RobotSnap)                                    # 項目を持たずに保存された、古い記録のロボット
    old.__dict__.update({"pos": (0.0, 0.0), "phase": R.TO_PICKUP, "carrying_kg": 0.0, "waiting_at_picker": False})
    assert old.attached is False and robot_color(old) == _ROBOT_COLOR[R.TO_PICKUP]
    assert robot_color(RobotSnap((0.0, 0.0), R.TO_PICKUP, 0.0, False, True)) == FOLLOW_ATTACHED_COLOR
    assert robot_color(RobotSnap((0.0, 0.0), R.TO_PICKUP, 10.0, True, True)) == FOLLOW_ATTACHED_COLOR   # 付いている色が先
    assert robot_color(RobotSnap((0.0, 0.0), R.TO_PICKUP, 0.0, True)) == _ROBOT_WAIT_COLOR                # 従来のまま
    assert robot_color(RobotSnap((0.0, 0.0), R.TO_DEPOT, 10.0)) == _ROBOT_COLOR[R.TO_DEPOT]
    assert FOLLOW_ATTACHED_COLOR not in set(_ROBOT_COLOR.values()) | {_ROBOT_WAIT_COLOR}


def test_animation_adds_the_attached_legend_only_when_a_robot_is_attached():
    import matplotlib.pyplot as plt
    from src.analysis import viz_rt

    def trace(attached, ground=()):
        frames = tuple(Frame(t=float(k), pickers=(PickerSnap((1.0, 2.0), P.PICKING, 0, 0.0),),
                             robots=(RobotSnap((0.5, 0.5), R.TO_PICKUP, 0.0, False, attached[k]),), ground=ground)
                       for k in range(2))
        return RtTrace(field_W=50.0, field_H=60.0, depot=(0.0, 0.0), frames=frames, makespan=2.0)

    def legend(tr):
        fig, _anim = viz_rt.build_animation(tr, "t")
        out = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
        plt.close(fig)
        return out

    plain = legend(trace([False, False]))                                  # 付いているロボットが映らない記録: 従来の凡例
    assert legend(trace([False, True])) == plain + ["robot: attached to its picker (following)"]
    assert legend(trace([False, True], ground=((3.0, 4.0),))) == plain + [
        "crate put on the ground", "robot: attached to its picker (following)"]   # 両方ある時は、畝の箱が先


# ===== F2 の調査: 置く直前の状態の控え方と、戻りと満杯が同じ tick に重なる場面 =====
def test_check_script_lists_the_f2_trials_of_the_run():
    from run_cea09_check import trials
    ts = trials(load_setup(PAIR))
    assert len(ts) == 90 and len(set(ts)) == 90                           # 区画 2 × 仕立て 3 × 積載 3 × 反復 5
    assert ts[0] == ("S1R8", "overhead", 1, 0) and ts[-1] == ("M3R5", "vsp", 5, 4)


def _watched(w: World, phys, c: Clock, pol, n: int) -> list[dict]:
    """n tick 進める間に置かれた箱の、置く直前の状態（調査のスクリプトと同じ控え方）。"""
    from run_cea09_check import watch
    drops: list[dict] = []
    orig = watch(drops, c.dt)
    try:
        _steps(w, phys, c, pol, n)
    finally:
        agents.start_drop = orig
    return drops


def test_f2_loads_the_crate_when_the_robot_returns_just_before_the_fill():
    """ロボットの戻りと満杯が同じ tick に重なり、ロボットの方が早い時（要件 (f9)。計画 §6.14）。

    作業者は (2, 40)。箱は 40.375 s に満杯。ロボットは (2, 17.875) から 0.5 m/s で戻る。手前 2 m まで 20.125 m で、
    40.25 s に着く。どちらも 81 tick 目（40.0〜40.5 s）の中で、ロボットの方が 0.125 s 早い。
    配車は箱を置かない。ロボットは 40.25 に着いて付き、40.375 に箱が荷台に載る（0 秒。積載 2 箱で、空きが残る）。
    作業者は止まらずに 40.375 から次の箱を摘み、120.375 に満杯 → 載せて満載 → ロボットは拠点へ出る。
    """
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    assert _watched(w, phys, c, pol, 80) == []                            # 40.0 s まで: 置かない
    assert r.pos == pytest.approx((2.0, 37.875), abs=1e-9) and not r.attached
    assert _watched(w, phys, c, pol, 1) == []                             # 81 tick 目: 置かない
    assert w.ground == [] and w.n_dropped == 0 and w.requests == []
    assert (r.attached, r.phase, r.leave_s, r.load_on_return, r.target, r.bin_count, r.n_served, r.carrying_kg) == (
        True, R.TO_PICKUP, None, False, None, 1, 1, 10.0)
    assert r.pos == pytest.approx((2.0, 38.0), abs=1e-9)                  # 手前 2 m に着いて、そのまま付いている
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((20.125, 0.0), abs=1e-9)   # 着くまでは空車
    assert (p.phase, p.crates, p.carried_kg, p.crate_kg, p.credit_s, p.waits, p.resumed) == (
        P.PICKING, 1, 10.0, 0.0, 0.125, [0.0], 1)                         # 40.375 から摘む（0.125 s を次の tick へ）
    assert (p.phase_s[P.PICKING], p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (40.375, 0.0, 0.0)
    _steps(w, phys, c, pol, 1)                                            # 82 tick 目: 0.5 + 0.125 s 摘む
    assert p.crate_kg == 0.078125 and r.attached
    assert _watched(w, phys, c, pol, 159) == []                           # 120.5 s まで。120.375 に 2 箱目が載って満載
    assert c.t == 120.5 and (r.phase, r.bin_count, r.attached, r.leave_s) == (R.TO_DEPOT, 2, False, None)
    assert (p.phase, p.crates, p.waits, w.n_dropped) == (P.PICKING, 2, [0.0, 0.0], 0)
    assert (p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (0.0, 0.0)


def test_f2_robot_that_returns_just_before_the_fill_leaves_when_the_bed_is_full():
    """上と同じ場面を、積載 1 箱で。40.25 に着き、40.375 に箱が載って満載 → その時刻に拠点へ出る（残り 0.125 s 走る）。"""
    from run_cea09_check import demo_world
    w, phys = demo_world()
    phys.robot.bin_capacity = 1
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    assert _watched(w, phys, c, pol, 81) == []
    assert w.ground == [] and w.n_dropped == 0
    assert (r.phase, r.attached, r.leave_s, r.load_on_return, r.bin_count, r.carrying_kg) == (
        R.TO_DEPOT, False, None, False, 1, 10.0)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((20.125, 0.0625), abs=1e-9)   # 0.125 s × 0.5 m/s
    assert r.busy_total_s == pytest.approx(40.5, abs=1e-9)                # 走る・付いている・運ぶ、で 81 tick 分
    assert (p.phase, p.crates, p.credit_s, p.waits) == (P.PICKING, 1, 0.125, [0.0])
    assert (p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (0.0, 0.0)


def test_f2_loads_the_last_crate_when_the_robot_returns_just_before_it():
    """同じ場面で、40.375 にできるのが最後の端数の箱（7.046875 kg）の時。置かずに載せ、ロボットは拠点へ出て、作業者は終える。"""
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    p.crate_kg, p.pick_left = 2.0, 5.046875                               # 40.375 s に摘む物が無くなる（0.125 kg/s）
    assert _watched(w, phys, c, pol, 81) == []
    assert w.ground == [] and w.n_dropped == 0
    assert (r.phase, r.attached, r.leave_s, r.bin_count, r.carrying_kg) == (R.TO_DEPOT, False, None, 1, 7.046875)
    assert (p.crates, p.carried_kg, p.waits, p.credit_s) == (1, 7.046875, [0.0], 0.125)
    _steps(w, phys, c, pol, 1)
    assert p.phase is P.DONE and (p.phase_s[P.PICKING], p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (40.375, 0.0, 0.0)


def test_f2_loads_the_crate_when_return_and_fill_tie_at_the_end_of_the_tick():
    """着く時刻と箱ができる時刻が、どちらも tick の終わり（40.5 s）の時。置かずに載せる。積載 1 箱なので、40.5 に拠点へ出る。

    箱は初めに 4.9375 kg（40.5 s に満杯）。ロボットは (2, 17.75) から（手前 2 m まで 20.25 m。40.5 s に着く）。
    出る印（leave_s）を次の tick に持ち越さない: 82 tick 目の 0.5 s を、まるごと拠点へ走る（0.25 m）。
    """
    from run_cea09_check import demo_world
    w, phys = demo_world()
    phys.robot.bin_capacity = 1
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    p.crate_kg, r.pos = 4.9375, (2.0, 17.75)
    assert _watched(w, phys, c, pol, 81) == []
    assert w.n_dropped == 0 and r.pos == pytest.approx((2.0, 38.0), abs=1e-9)
    assert (r.phase, r.attached, r.leave_s, r.bin_count) == (R.TO_DEPOT, False, None, 1)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((20.25, 0.0), abs=1e-9)
    assert (p.phase, p.credit_s, p.waits, p.phase_s[P.PICKING], p.phase_s[P.WAITING]) == (P.PICKING, 0.0, [0.0], 40.5, 0.0)
    _steps(w, phys, c, pol, 1)
    assert r.travel_loaded_m == pytest.approx(0.25, abs=1e-9) and p.crate_kg == 0.0625


def test_f2_loads_the_crate_when_the_robot_beside_finishes_loading():
    """相手のそば（1 m）で前の箱を積んでいるロボット。箱ができるのは 40.375 s。

    積み終わりが 40.25 s（箱より先）: 積み終えた時に付き、40.375 に箱が載る。荷台は 2 箱で満載 → その時刻に拠点へ出る。
    積み終わりが 40.5 s（箱の 0.125 s 後）: 作業者は箱を持って 0.125 s 待ち、40.5 に載る（置けば 10 s）。
    """
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    r.pos, r.busy_s, r.bin_count, r.carrying_kg = (2.0, 39.0), 40.25, 1, 10.0
    assert _watched(w, phys, c, pol, 81) == []
    assert w.ground == [] and w.n_dropped == 0
    assert (r.phase, r.attached, r.leave_s, r.load_on_return, r.bin_count, r.carrying_kg) == (
        R.TO_DEPOT, False, None, False, 2, 20.0)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((0.0, 0.0625), abs=1e-9)
    assert r.busy_total_s == pytest.approx(40.5, abs=1e-9)
    assert (p.phase, p.crates, p.credit_s, p.waits, p.phase_s[P.WAITING]) == (P.PICKING, 1, 0.125, [0.0], 0.0)

    v, phys = demo_world()
    q, r2, c2 = v.pickers[0], v.robots[0], Clock(dt=0.5)
    r2.pos, r2.busy_s, r2.bin_count, r2.carrying_kg = (2.0, 39.0), 40.5, 1, 10.0
    assert _watched(v, phys, c2, pol, 81) == []                           # 81 tick 目: 置かずに、箱を持って待つ
    assert (q.phase, q.crate_kg, r2.load_on_return, r2.attached, r2.busy_s) == (P.WAITING, 10.0, True, False, 0.0)
    assert _watched(v, phys, c2, pol, 1) == []                            # 82 tick 目の頭（40.5）に積み終えて、載る
    assert v.n_dropped == 0 and (r2.phase, r2.bin_count, r2.load_on_return, r2.leave_s) == (R.TO_DEPOT, 2, False, None)
    assert r2.travel_loaded_m == pytest.approx(0.25, abs=1e-9)            # 40.5 に出て、0.5 s 走った
    assert (q.phase, q.waits, q.credit_s, q.phase_s[P.WAITING], q.phase_s[P.EXCHANGING]) == (P.PICKING, [0.125], 0.5, 0.125, 0.0)


def test_f2_waits_for_a_robot_that_arrives_just_after_the_fill():
    """ロボットが 0.125 m 遠いと、着くのは 40.5 s で、箱（40.375 s）より 0.125 s 後。置かずに待ち、40.5 に載る。"""
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p, r = w.pickers[0], w.robots[0]
    r.pos = (2.0, 17.75)
    assert _watched(w, phys, Clock(dt=0.5), FollowDrop(), 81) == []
    assert w.n_dropped == 0 and (r.attached, r.load_on_return, r.bin_count) == (True, False, 1)
    assert r.pos == pytest.approx((2.0, 38.0), abs=1e-9)
    assert (p.phase, p.crates, p.waits, p.credit_s, p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (
        P.PICKING, 1, [0.125], 0.0, 0.125, 0.0)


def test_f2_waits_several_ticks_when_the_robot_is_closer_than_the_put_time():
    """ロボットが (2, 13.875) から戻る。手前 2 m まで 24.125 m で、着くのは 48.25 s。箱（40.375 s）から 7.875 s 後。

    置く時間（10 s）より短いので、置かずに箱を持って待つ。48.25 に載る。待ちは 7.875 s の 1 件。
    """
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p, r, c, pol = w.pickers[0], w.robots[0], Clock(dt=0.5), FollowDrop()
    r.pos = (2.0, 13.875)
    assert _watched(w, phys, c, pol, 81) == []
    assert (p.phase, p.crate_kg, p.cur_wait_s, r.load_on_return, r.attached) == (P.WAITING, 10.0, 0.125, True, False)
    assert _watched(w, phys, c, pol, 15) == []                            # 48.0 s まで: 待ち続ける
    assert (p.phase, p.cur_wait_s, r.load_on_return, r.attached) == (P.WAITING, 7.625, True, False)
    assert _watched(w, phys, c, pol, 1) == []                             # 97 tick 目: 48.25 に着いて載る
    assert c.t == 48.5 and w.n_dropped == 0
    assert (r.attached, r.load_on_return, r.bin_count, r.leave_s) == (True, False, 1, None)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((24.125, 0.0), abs=1e-9)
    assert (p.phase, p.crates, p.waits, p.credit_s, p.phase_s[P.WAITING], p.phase_s[P.EXCHANGING]) == (
        P.PICKING, 1, [7.875], 0.25, 7.875, 0.0)


def test_f2_puts_the_crate_down_when_the_wait_would_be_as_long_as_putting():
    """ロボットが (2, 12.8125) から戻る。着くのは 50.375 s で、箱（40.375 s）からちょうど 10 s 後。置く時間と同じなので、置く。"""
    from run_cea09_check import demo_world
    w, phys = demo_world()
    r = w.robots[0]
    r.pos = (2.0, 12.8125)
    (d,) = _watched(w, phys, Clock(dt=0.5), FollowDrop(), 81)
    assert (d["heading"], d["same_tick"], d["kind"], d["arrive_s"], d["fill_s"], d["wait_s"]) == (
        True, False, "away", 10.375, 0.375, 10.0)
    assert w.n_dropped == 1 and w.pickers[0].phase is P.EXCHANGING
    assert r.load_on_return is False and r.target is w.ground[0]


def _held_now(robot: RobotRT, *, waited: float = 0.25, since_before: float = 0.0, ground=()) -> bool:
    """(2, 40) の作業者が、この tick（100.0〜100.5 s）の終わりの waited 秒前に箱ができて止まっている時の、配車の判断。

    手前で止まる距離 2 m・0.5 m/s・積載 2 箱・置く時間 10 s（demo_world の物理）。since_before は、前の tick までに待っていた秒。
    """
    from run_cea09_check import demo_world
    w, phys = demo_world()
    p = PickerRT(pos=(2.0, 40.0), seq=(), crate_kg=10.0, pick_left=5.0, phase=P.WAITING,
                 cur_wait_s=since_before + waited, wait_tick_s=waited, rate_kg_s=0.125)
    w.pickers, w.robots, w.tick_end, w.ground = (p,), (robot,), 100.5, list(ground)
    return FollowDrop._load_on_return(w, phys, 100.0, 0, 2)


def test_load_on_return_is_true_when_the_robot_gets_back_sooner_than_putting_takes():
    """配車の判断（要件 (f9)）の分かれ道。箱ができたのは、tick の頭から 0.25 s。待ち = 着くまでの秒 − 0.25。"""
    back = lambda y, **kw: RobotRT(pos=(2.0, y), phase=R.TO_PICKUP, mate=0, ready=False, **kw)   # 相手のそばへ戻る途中
    assert _held_now(back(37.9)) is True                    # 残り 0.1 m → 0.2 s に着く。箱（0.25 s）より先
    assert _held_now(back(37.875)) is True                  # 0.25 s。箱とちょうど同じ時刻
    assert _held_now(back(37.8125)) is True                 # 0.375 s。箱の 0.125 s 後 → 待つ
    assert _held_now(back(33.0)) is True                    # 残り 5 m → 10.0 s。待ち 9.75 s（10 s より短い）
    assert _held_now(back(32.875)) is False                 # 残り 5.125 m → 10.25 s。待ち 10.0 s → 置く
    assert _held_now(back(39.0, busy_s=9.0)) is True        # そばで積んでいる。残り 9.0 s → 待ち 8.75 s
    assert _held_now(back(39.0, busy_s=10.25)) is False     # 残り 10.25 s → 待ち 10.0 s → 置く
    assert _held_now(RobotRT(pos=(2.0, 39.0), mate=0, ready=False)) is True           # 相が IDLE でも、配車が相手のそばへ向かわせる
    assert _held_now(RobotRT(pos=(2.0, 39.0), phase=R.AT_PICKUP, mate=0, busy_s=9.75, bin_count=1, ready=False)) is True
    assert _held_now(back(37.9, bin_count=1)) is True       # 荷台に 1 箱（積載 2 箱）。空きがある
    assert _held_now(back(37.9, bin_count=2)) is False      # 荷台に空きが無い
    assert _held_now(back(37.9, leave_s=0.1)) is False      # 拠点へ出る印がある
    assert _held_now(RobotRT(pos=(2.0, 37.9), phase=R.TO_DEPOT, mate=0, bin_count=2, ready=False)) is False   # 運んでいる
    old = GroundCrate(7, 0, (2.0, 30.0), 10.0, 90.0)
    assert _held_now(back(37.9, target=old), ground=(old,)) is False                  # 畝の箱へ向かっている
    assert _held_now(back(37.9), ground=(old,)) is False                              # 相手が置いた箱が畝にある（先に積む）
    assert _held_now(back(37.9), ground=(GroundCrate(8, 1, (2.0, 30.0), 10.0, 90.0),)) is True   # ほかの人の箱は関係ない
    assert _held_now(back(37.9), since_before=0.5) is False                           # 前の tick に「置く」と決めた形（印が偽）
    assert _held_now(back(37.9, load_on_return=True), since_before=0.5) is True       # 前の tick に「待つ」と決めた（待ち続ける）
    assert _held_now(back(37.9, bin_count=1, bin_log=[(7, 90.25, 95.0)])) is False    # 前の箱を 100.25 に置き終えたばかり
    assert _held_now(back(37.9, bin_count=1, bin_log=[(7, 90.0, 95.0)])) is True      # 置き終えたのは 100.0（前の tick の終わり）


def test_escort_eta_counts_the_load_time_and_the_run_to_the_stop():
    """相手のそばに着くまでの秒 = 荷役の残り ＋（道のり − 2 m）÷ 0.5 m/s。もう手前にいれば、荷役の残りだけ。"""
    from run_cea09_check import demo_world
    w, phys = demo_world()                                  # 作業者 (2, 40)・ロボット (2, 17.875)
    r = w.robots[0]
    assert agents.escort_eta(w, 0, phys) == 40.25           # 20.125 m ÷ 0.5
    r.busy_s = 9.5
    assert agents.escort_eta(w, 0, phys) == 49.75
    r.pos = (2.0, 39.0)
    assert agents.escort_eta(w, 0, phys) == 9.5             # 1 m の所: 走らない
    r.pos, r.busy_s = (2.0, 38.0), 0.0
    assert agents.escort_eta(w, 0, phys) == 0.0             # ちょうど手前 2 m


def _put_now(robot: RobotRT) -> dict:
    """(2, 40) の作業者が、この tick の 0.25 s に満杯の箱を持って止まった所で、置く直前の控えを取る（世界は動かさない）。"""
    from run_cea09_check import demo_world, look
    w, phys = demo_world()
    p = PickerRT(pos=(2.0, 40.0), seq=(), crate_kg=10.0, pick_left=5.0, phase=P.WAITING, cur_wait_s=0.25,
                 wait_tick_s=0.25, rate_kg_s=0.125)
    w.pickers, w.robots, w.tick_end = (p,), (robot,), 100.5
    return look(w, 0, phys, 0.5)


def test_put_crates_are_sorted_by_what_the_robot_was_doing():
    """置いた時のロボットの様子の 4 つの分け方（手前で止まる距離 2 m・0.5 m/s・置く時間 10 s）。箱ができたのは 0.25 s。"""
    back = lambda y, busy=0.0: RobotRT(pos=(2.0, y), phase=R.TO_PICKUP, mate=0, busy_s=busy, ready=False)   # 戻る途中
    d = _put_now(back(37.9))                               # 残り 0.1 m → 0.2 s に着ける。箱ができる 0.25 s より前
    assert (d["kind"], d["same_tick"], d["heading"]) == ("same_tick", True, True)
    assert (d["t_put"], d["fill_s"], d["kg"], d["last"]) == (100.25, 0.25, 10.0, False)
    d = _put_now(back(33.5))                               # 残り 4.5 m → 9.0 s。待ちは 8.75 s で、置く 10 s より短い
    assert (d["kind"], d["same_tick"]) == ("soon", False) and d["wait_s"] == pytest.approx(8.75, abs=1e-9)
    d = _put_now(back(32.875))                             # 残り 5.125 m → 10.25 s。待ちは 10.0 s で、置く 10 s より短くない
    assert d["kind"] == "away" and d["wait_s"] == pytest.approx(10.0, abs=1e-9)
    d = _put_now(back(39.0, busy=9.0))                     # そば（1 m）で前の箱を積んでいる。積み終わりまで 9.0 s → 待ち 8.75 s
    assert (d["kind"], d["arrive_s"]) == ("soon", 9.0)
    loading = RobotRT(pos=(2.0, 39.0), phase=R.AT_PICKUP, mate=0, busy_s=9.75, bin_count=1, ready=False)
    d = _put_now(loading)                                  # 前の tick に積み始めた（行き先は、まだこの tick の配車が決めていない）
    assert (d["kind"], d["heading"], d["arrive_s"], d["wait_s"], d["robot_bins"]) == ("near", False, "", "", 1)
    crate = GroundCrate(7, 0, (2.0, 39.5), 10.0, 90.0)
    going = RobotRT(pos=(2.0, 38.5), phase=R.TO_PICKUP, mate=0, target=crate, ready=False)
    d = _put_now(going)                                    # 相手の前の箱へ向かっていて、1.5 m の所にいる
    assert (d["kind"], d["heading"], d["robot_has_target"]) == ("near", False, True)
    hauling = RobotRT(pos=(2.0, 10.0), phase=R.TO_DEPOT, mate=0, bin_count=2, carrying_kg=20.0, ready=False)
    d = _put_now(hauling)                                  # 拠点へ運んでいる（30 m 先）
    assert (d["kind"], d["heading"], d["dist_m"], d["robot_phase"]) == ("away", False, 30.0, "TO_DEPOT")
    leaving = RobotRT(pos=(2.0, 39.0), phase=R.TO_DEPOT, mate=0, bin_count=2, carrying_kg=20.0, ready=False)
    d = _put_now(leaving)                                  # 満載で出たばかり（1 m の所）。そばにいるが、載せられない
    assert (d["kind"], d["heading"], d["dist_m"], d["robot_bins"]) == ("away", False, 1.0, 2)
    d = _put_now(RobotRT(pos=(2.0, 39.0), mate=0, ready=False))   # 相が IDLE（拠点に着いた次の tick の相）。そばでも「離れていた」
    assert (d["kind"], d["robot_phase"]) == ("away", "IDLE")


def test_scenes_are_chosen_by_the_rule_of_the_plan():
    """動画にする場面の選び方（計画 §2 の (v3)）。一覧の並びのまま、決まりどおりに選ぶ。"""
    from run_cea09_check import scenes

    def row(cond, r, training, kappa, rep, t_put, t_load, t_depot, same):
        return {"cond": cond, "R": r, "training": training, "kappa": kappa, "rep": rep, "t_put": t_put,
                "t_load": t_load, "t_depot": t_depot, "same_tick": same}

    rows = [row("S1", "8", "vsp", "1", "0", "50.25", "60.0", "70.5", "False"),            # S1 の最初の 1 箱
            row("S1", "8", "vsp", "1", "1", "1000.25", "1100.5", "1300.75", "False"),
            row("M3", "5", "overhead", "2", "3", "100.25", "100.5", "900.0", "True"),     # 重なって置いた箱
            row("M3", "5", "overhead", "2", "3", "5000.5", "5600.0", "5999.0", "False")]  # M3 の、重なりでない最初の 1 箱
    assert scenes(rows) == [
        ["video", "--field", "S1R8", "--training", "vsp", "--kappa", "1", "--rep", "0",
         "--window", "0", "101", "--label", "drop_s1", "--speedup", "16"],       # 50.25 − 120 は 0 より前 → 0。70.5 + 30 → 101
        ["video", "--field", "M3R5", "--training", "overhead", "--kappa", "2", "--rep", "3",
         "--window", "4880", "6029", "--label", "drop_m3", "--speedup", "16"],   # 5000.5 − 120 → 4880。5999 + 30 = 6029
        ["video", "--field", "M3R5", "--training", "overhead", "--kappa", "2", "--rep", "3",
         "--window", "80", "121", "--label", "same_tick_1", "--speedup", "1"]]   # 100.25 − 20 → 80。100.5 + 20 → 121
    assert scenes(rows[:2]) == [scenes(rows)[0], ["demo"]]                       # M3 に箱が無く、重なりも無い → S1 と、手で組んだ場面
    assert scenes([]) == [["demo"]]

