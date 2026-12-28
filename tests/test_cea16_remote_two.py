"""cea16-2（遠隔操作で 1 人が 2 台を受け持つ。同時に走らせるのは 1 台）の確かめ。

計画は CEA/experiments/projects/16-2-remote-two-vehicles/plan.md。期待値は計画書 §9 の手計算。
手組みの世界は線の上（x = 0。拠点は (0, 0)。台の速さ 1 m/s・手前で止まる距離 0・交換 0 s・拠点で降ろす 1 箱 10 s）。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import run_cea16_remote_two as run
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import RemoteCase, RemoteReportSpec
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.experiment.records import check_columns
from src.sim_rt import engine, remote, runner, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.kinematics import EPS
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import SelfTransport, get_policy
from src.sim_rt.state import P, PickerRT, R, Request, RobotRT, World
from tests.test_cea15_early import _phys as _base

EXP = "cea16_remote_two"


# ===== 設定 =====

def test_setup_gives_the_planned_trials():
    """計画 §3.3: 1 人 1 台 48・1 人 2 台 32 × 2・刻みの一致 24 = 136。"""
    t = run.n_trials(load_setup(EXP))
    assert t == {"solo": 48, "pair_sw0": 32, "pair_sw10": 32, "dt_check": 24}
    assert sum(t.values()) == 136


def test_report_columns_exist():
    rep = load_report(EXP, RemoteReportSpec)
    check_columns({"runs": (rep.columns.runs, run.RemoteRun), "cells": (rep.columns.cells, run.RemoteCell),
                   "dt": (rep.columns.dt, run.DtRow)})


def test_case_setup_changes_only_the_case_values():
    s = load_setup(EXP)
    c = next(x for x in s.remote.cases if x.name == "pair_sw10")
    t = run.case_setup(s, c)
    assert (t.robot.per_operator, t.robot.switch_time) == (2, 10.0)
    assert (t.kappa.levels, t.kappa.robots) == ([1, 5], [2, 4])
    assert (s.robot.per_operator, s.robot.switch_time) == (1, 0.0)          # 元は変えない
    assert t.robot.model_copy(update={"per_operator": 1, "switch_time": 0.0}) == s.robot


def test_dt_tasks_follow_the_cells():
    """刻みの一致の試行は、組 × 1 人の台数（1・2）× 刻み（0.5・0.05）の順。種は rt.seed、積載 1、切り替え 10 s。"""
    s = load_setup(EXP)
    tasks = run.dt_tasks(s, load_training_specs(EXP))
    assert len(tasks) == 24
    heads = [h for h, _ in tasks]
    assert heads[0] == ("S1", "overhead", 2, 1, 10.0, 1, 0, 0.05)
    assert heads[2] == ("S1", "overhead", 2, 2, 10.0, 1, 0, 0.05)
    assert heads[-1] == ("M3", "vsp", 4, 2, 10.0, 1, 0, 0.05)
    assert [t[3] for _, t in tasks[:4]] == [0.5, 0.05, 0.5, 0.05]
    for (cond_name, training, robots, per, *_), t in tasks:
        cond, phys = t[0], t[1]
        assert (cond.field.W, cond.R, cond.training.name) == (
            {"S1": 60.0, "M3": 100.0}[cond_name], robots, training)
        assert (phys.robot.per_operator, phys.robot.bin_capacity, t[6]) == (per, 1, 0)


@pytest.mark.parametrize("bad", [{"per_operator": 2, "robots": [1, 2]}, {"per_operator": 3, "robots": [3]}])
def test_odd_robots_or_three_per_operator_are_stopped_when_read(bad):
    with pytest.raises(ValidationError):
        RemoteCase(name="x", switch_time=0.0, kappa=[1], **bad)


# ===== 組と、止める組み合わせ（計画 §2 の (a)・(d)） =====

def _world(n_robots: int, per: int = 2, switch: float = 0.0, robots=None, pickers=()) -> tuple[World, SimpleNamespace]:
    ph = _base(speed=1.0)
    ph.robot.per_operator, ph.robot.switch_time = per, switch
    ph.picker.self_carry_crates = 1
    rs = robots if robots is not None else tuple(RobotRT(pos=(0.0, 0.0)) for _ in range(n_robots))
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=tuple(pickers), robots=tuple(rs))
    remote.install(w, ph)
    return w, ph


def test_robots_are_paired_in_order():
    w, _ = _world(4)
    assert [o.robots for o in w.operators] == [(0, 1), (2, 3)]
    assert [r.op for r in w.robots] == [0, 0, 1, 1]


def test_one_per_operator_installs_nothing():
    w, _ = _world(3, per=1)
    assert w.operators == () and all(r.op is None for r in w.robots)


def test_odd_robots_are_stopped_when_the_world_is_built():
    with pytest.raises(ValueError, match="倍数"):
        _world(3)


@pytest.mark.parametrize("change, match", [
    (lambda w, ph: setattr(w, "traffic", object()), "混雑"),
    (lambda w, ph: setattr(w, "carts", (object(),)), "手押し運搬車"),
    (lambda w, ph: setattr(w, "depot_run", object()), "拠点を動かす"),
    (lambda w, ph: setattr(ph.picker, "help", SimpleNamespace(enabled=True)), "手伝い"),
    (lambda w, ph: setattr(ph.picker, "self_carry_crates", 2), "2 箱運び"),
    (lambda w, ph: setattr(ph.robot, "overrides", {0: object()}), "台ごとの値"),
    (lambda w, ph: setattr(ph.breaks, "enabled", True), "休憩"),
    (lambda w, ph: setattr(ph.dispatch, "second_robot", True), "2 台め"),
    (lambda w, ph: setattr(ph.dispatch, "early", "legacy"), "early"),
    (lambda w, ph: setattr(ph.dispatch, "full_order", "nearest"), "early"),
])
def test_unchecked_combinations_are_stopped(change, match):
    w, ph = _world(2)
    change(w, ph)
    with pytest.raises(ValueError, match=match):
        remote.check(w, ph, get_policy("predictive_adaptive_reject"))


def test_blocks_are_stopped_by_check_blocks():
    """21 の通れない所は runner.check_blocks が止める（「分けるだけ」は世界の道に点が無く、世界からは見えない）。"""
    w, ph = _world(2)
    with pytest.raises(ValueError, match="遠隔操作"):
        runner.check_blocks(SimpleNamespace(blocks=object()), w, ph, get_policy("predictive_adaptive_reject"))


@pytest.mark.parametrize("method", ["predictive_adaptive", "ground_oldest", "follow_f1", "zone_predictive_adaptive", "self_transport"])
def test_other_policies_are_stopped(method):
    w, ph = _world(2)
    with pytest.raises(ValueError, match="History-gate"):
        remote.check(w, ph, get_policy(method))


def test_the_planned_form_passes_and_one_per_operator_is_never_checked():
    w, ph = _world(2)
    remote.check(w, ph, get_policy("predictive_adaptive_reject"))
    w1, ph1 = _world(2, per=1)
    w1.traffic = object()
    remote.check(w1, ph1, SelfTransport())                    # 1 人 1 台は何も見ない


# ===== 手組みの足し算（計画 §9.1。2 人が満杯で待ち、台 0 が人 0、台 1 が人 1 へ向かう） =====

class _NoDispatch:
    """配車しない（台の行き先は、手で書いた物だけ）。"""
    def dispatch(self, w, phys, t):
        pass


def _two_waiting(y0: float, y1: float, per: int, switch: float):
    """(0, y0)・(0, y1) で、最後の箱が満杯になって待つ 2 人。台 0 → 人 0、台 1 → 人 1。"""
    ps = tuple(PickerRT(pos=(0.0, y), seq=(Bunch(0.0, y, 10.0),), i=1, crate_kg=10.0, pick_left=0.0,
                        phase=P.WAITING, rate_kg_s=0.5) for y in (y0, y1))
    rs = tuple(RobotRT(pos=(0.0, 0.0), phase=R.TO_PICKUP, serving=k) for k in (0, 1))
    w, ph = _world(2, per=per, switch=switch, robots=rs, pickers=ps)
    w.requests.extend(Request(k, p.pos) for k, p in enumerate(ps))
    w.full_out = 2
    return w, ph


def _run(w: World, ph, dt: float = 0.5):
    """回して、毎 tick の見張り（計画 §2 の 10）の外れを bad に積む。"""
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    bad: list[tuple] = []
    seen = _Watch(w)
    while not engine.done(w) and c.t < 10_000.0:
        engine.step(w, ph, _NoDispatch(), c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        bad += seen.tick(w)
    erec.finalize(w, c.t)
    return metrics(w, c, erec.events), bad


class _Watch:
    """毎 tick の見張り（計画 §2 の 10）。tick の終わりに読む。

      a. 同じ人の 2 台が、同じ tick に動かない。
      b. 人を持っていない台が、その tick に動いたなら、その tick のうちに人を放している（走り終えた台）。
         走りの途中で tick を終えた台（op_moving）は、人を持っている。
      c. 人を待っている台は、荷役中でない。
      d. 人が空いた（持つ台が無い）tick の終わりに、先頭で待っていた台（先に待ち始めた方。同じ時刻なら番号の小さい方）は、
         次の tick の終わりには、人を持つか、待っていない（相方が止まったのに、人をもらえない事が無い）。
      e. 人を待っている台があるのに、人を持つ台が、走りの途中でも、切り替えを待ってもいない事が無い。
    あわせて、台が続けて人を待った秒のいちばん長い値（longest）を数える。
    """
    def __init__(self, w: World):
        self.pos = [r.pos for r in w.robots]
        self.free_wait: set[int] = set()
        self.longest = 0.0

    def tick(self, w: World) -> list[tuple]:
        bad: list[tuple] = []
        moved = [k for k, r in enumerate(w.robots) if r.pos != self.pos[k]]
        for k, o in enumerate(w.operators):
            mine = [q for q in moved if q in o.robots]
            if len(mine) > 1:
                bad.append(("a", w.tick_end, mine))
            for q in o.robots:
                r = w.robots[q]
                if r.op_moving and o.holder != q:
                    bad.append(("b", w.tick_end, q))
                waiting = r.op_since is not None
                if waiting:
                    self.longest = max(self.longest, w.tick_end - r.op_since)
                if waiting and r.busy_s > EPS:
                    bad.append(("c", w.tick_end, q))
                if q in self.free_wait and waiting and o.holder != q:
                    bad.append(("d", w.tick_end, q))
                if waiting and o.holder not in (None, q):
                    h = w.robots[o.holder]
                    if not (h.op_moving or (h.op_since is not None and o.ready_at > w.tick_end - EPS)):
                        bad.append(("e", w.tick_end, q))
        self.free_wait = set()
        for o in w.operators:
            line = sorted((w.robots[q].op_since, q) for q in o.robots if w.robots[q].op_since is not None)
            if o.holder is None and line:
                self.free_wait.add(line[0][1])
        self.pos = [r.pos for r in w.robots]
        return bad


@pytest.mark.parametrize("y0, switch, makespan, op_wait, drive", [
    (10.0, 0.0, 70.0, 40.0, 60.0),        # §9.1 の 1: 着くのが tick の終わり、切り替え 0 s
    (10.0, 10.0, 100.0, 90.0, 60.0),      # §9.1 の 2: 同じで、切り替え 10 s
    (10.25, 0.0, 71.0, 41.25, 60.5),      # §9.1 の 3: tick の途中に着く、切り替え 0 s
    (10.25, 10.0, 100.5, 90.5, 60.5),     # §9.1 の 4: tick の途中に着く、切り替え 10 s
])
def test_two_robots_share_one_operator(y0, switch, makespan, op_wait, drive):
    w, ph = _two_waiting(y0, 20.0, 2, switch)
    m, bad = _run(w, ph)
    assert bad == []
    assert m.makespan_s == pytest.approx(makespan)
    assert m.op_wait_s == pytest.approx(op_wait)
    assert m.op_drive_s == pytest.approx(drive)
    assert (m.n_op_switch, m.n_operators, m.total_crates, m.n_exchanges) == (3, 1, 2, 2)
    assert m.operator_h == pytest.approx(makespan / 3600.0)
    assert m.util_less_op == pytest.approx(m.util - op_wait / 2 / makespan)


@pytest.mark.parametrize("y0, makespan", [(10.0, 50.0), (10.25, 50.0)])
def test_one_per_operator_runs_both_at_once(y0, makespan):
    """§9.1 の 5: 1 人 1 台は、2 台が同時に走る（人を待たない）。"""
    w, ph = _two_waiting(y0, 20.0, 1, 10.0)
    m, bad = _run(w, ph)
    assert bad == []
    assert m.makespan_s == pytest.approx(makespan)
    assert (m.op_wait_s, m.op_drive_s, m.n_op_switch, m.n_operators) == (0.0, 0.0, 0, 2)
    assert m.util_less_op == m.util


# ===== 人が空くまでの見込み（計画 §9.2） =====

def _holding():
    """台 1 が人を持って (0, 30) から拠点へ走っている。台 0 は (0, 20) で満載、拠点へ走りたいが待っている。"""
    rs = (RobotRT(pos=(0.0, 20.0), phase=R.TO_DEPOT, bin_count=1, carrying_kg=10.0),
          RobotRT(pos=(0.0, 30.0), phase=R.RETURNING))
    w, ph = _world(2, switch=10.0, robots=rs)
    o = w.operators[0]
    o.holder = o.attending = 1
    w.robots[1].op_moving = True
    w.robots[0].op_since = 5.0
    w.tick_start = w.tick_end = 40.0
    return w, ph


def test_free_in_counts_the_mate_run_and_the_switch():
    """台 0 が走り出せるのは、台 1 が拠点に着く 30 s と、切り替え 10 s の後（40 s）。"""
    w, ph = _holding()
    assert remote.op_free_in(w, w.robots[0], ph) == pytest.approx(40.0)
    assert remote.ready_in(w, w.robots[0], ph) == pytest.approx(40.0)
    assert remote.ready_in(w, w.robots[1], ph) == pytest.approx(0.0)          # 人を持っている
    w.robots[0].busy_s = 50.0
    assert remote.ready_in(w, w.robots[0], ph) == pytest.approx(50.0)         # 荷役の残りの方が長い


def test_committed_slot_waits_for_the_operator():
    """配車が当て直さない満載の台 0 は、40 s 後に走り出し、20 s 走って、1 箱 10 s 降ろす = 70 s。"""
    w, ph = _holding()
    d = lambda a, b: abs(a[1] - b[1])
    slot = transport_choice._committed_slot(w, ph, w.robots[0], {}, d)
    assert slot.t == pytest.approx(70.0)


def test_free_in_of_a_free_operator_follows_the_three_times():
    """人が空いていて、前に台 1 が 35 s に着いた（その tick の終わり 35.5 s）。切り替え 10 s なら 45 s から走れる。"""
    w, ph = _world(2, switch=10.0)
    o = w.operators[0]
    o.attending, o.used_until, o.arrived_at = 1, 35.5, 35.0
    w.tick_start = 40.0
    assert remote.op_free_in(w, w.robots[0], ph) == pytest.approx(5.0)
    assert remote.op_free_in(w, w.robots[1], ph) == pytest.approx(0.0)       # 同じ台が続けるなら 0


def test_one_per_operator_ready_in_is_busy_s():
    w, ph = _world(2, per=1)
    w.robots[0].busy_s = 7.25
    assert remote.ready_in(w, w.robots[0], ph) == 7.25


# ===== 動かして確かめる（小さい圃場。History-gate。計画 §10.1） =====

def _real_run(per: int, switch: float, training: str, dt: float = 0.5, kappa: int = 1, robots: int = 2,
              seed: int = 0, watch: bool = True):
    setup = load_setup(EXP)
    case = RemoteCase(name="t", per_operator=per, switch_time=switch, robots=[robots], kappa=[kappa])
    s = tree_setup(run.case_setup(setup, case), "adjacent", setup.base_speed, 0.1, kappa)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=40.0), N=4, R=robots,
                     training=load_training_specs(EXP)[training])
    pol = get_policy("predictive_adaptive_reject")
    w = runner.build_world(cond, s, u=0.1, seed=seed, harvest_mode="adjacent")
    remote.check(w, s, pol)
    clock, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, clock.t)
    seen, bad = _Watch(w), []
    while not engine.done(w) and clock.t < s.rt.max_time:
        engine.step(w, s, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
        if watch:
            bad += seen.tick(w)
    erec.finalize(w, clock.t)
    return w, metrics(w, clock, erec.events), bad, seen.longest


@pytest.mark.parametrize("training, switch, kappa, robots", [
    ("overhead", 0.0, 1, 2), ("vsp", 0.0, 1, 2), ("overhead", 10.0, 1, 2), ("vsp", 10.0, 5, 2),
    ("overhead", 10.0, 1, 4)])
def test_small_field_has_no_impossible_move(training, switch, kappa, robots):
    w, m, bad, longest = _real_run(2, switch, training, kappa=kappa, robots=robots)
    assert bad == []
    assert m.op_wait_s > 0.0 and m.n_op_switch > 0
    assert m.n_operators == robots // 2
    # 人を待つ秒の上限（計画 §8.4）: 相方の 1 回の走り（圃場の端から端の道 W + 2H を走る秒）＋ 切り替え 2 回 ＋ 2 tick
    v = load_setup(EXP).base_speed
    assert longest <= (w.field.W + 2 * w.field.H) / v + 2 * switch + 2 * 0.5


@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_pair_delivers_the_same_crop_as_solo(training):
    """同じ圃場・同じ種なら、1 人 2 台も 1 人 1 台も、届く量・箱の数は同じ（摘む量は運び方に依らない）。"""
    _, solo, _, _ = _real_run(1, 0.0, training, watch=False)
    _, pair, _, _ = _real_run(2, 10.0, training, watch=False)
    assert pair.delivered_kg == pytest.approx(solo.delivered_kg)
    assert pair.total_crates == solo.total_crates
    assert solo.op_wait_s == 0.0 and solo.n_operators == 2 and pair.n_operators == 1


# 刻みの一致（小さい圃場）。基準は 0.1%。外れた時は、緩めずに計画書を直してから扱いを決める（計画 §10.1）。
@pytest.mark.parametrize("per, switch, training", [(1, 0.0, "overhead"), (2, 0.0, "overhead"),
                                                   (2, 10.0, "overhead"), (2, 10.0, "vsp")])
def test_dt05_matches_dt005(per, switch, training):
    _, a, _, _ = _real_run(per, switch, training, 0.5, watch=False)
    _, b, _, _ = _real_run(per, switch, training, 0.05, watch=False)
    assert a.total_crates == b.total_crates
    assert a.delivered_kg == pytest.approx(b.delivered_kg)
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
