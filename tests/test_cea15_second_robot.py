"""cea15 F19（15-9）: 最後の端数の箱に 2 台めを先に出す直しの確かめ。dispatch.second_robot。

見込み（predict.forecast の two・_end_after）、配車の前半と後半（policy._early_plan・_match）、受け渡し（agents._pickup）、
自分で運ぶかの見積り（transport_choice._committed_slot）、足し算との一致、2 台めが必ず出る手組みの場面の毎 tick の見張り、
2 台めが出ない小さい圃場の毎 tick の見張り。刻みの確かめは run_cea15_second_robot.py dt で回す（テストには置かない）。
計画は CEA/experiments/projects/15-sim-fixes/F19-second-robot.md。期待値は計画書の §6.5（手計算）。
世界は x = 0 の 1 本の線の上に組む（距離は y の差。拠点は (0, 0)）。箱は 10 kg。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import run_cea15_order
import run_cea15_second_robot as run
from src.config.loader import load_training_specs
from src.config.schema import DispatchParams
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import grid_setup, tree_setup
from src.sim_rt import agents, engine, helping, predict, runner, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import PredictiveAdaptive, get_policy, second_on
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, UnitBoard, World
from src.domain.condition import Condition


def _phys(kappa: int = 1, speed: float = 10.0, exchange: float = 3.0, second: bool = True):
    """降ろす 1 箱 10 s・手前で止まる距離 0・歩く 1 m/s。公称の収穫速度は 180 箱/h（10 kg の箱で 0.5 kg/s）。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=180.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order="fifo",
                                 early="path", second_robot=second),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _unit(k: int, y0: float, y1: float, n: int = 2, kg: float = 0.0) -> HarvestUnit:
    """(0, y0) から (0, y1) まで、房を n 個、等間隔に並べた収穫単位。房 1 つは kg。"""
    ys = [y0 + (y1 - y0) * j / (n - 1) for j in range(n)]
    return HarvestUnit((k, 0), tuple(Bunch(0.0, y, kg) for y in ys), (0.0, y0), (0.0, y1))


A = _unit(0, 10.0, 20.0)          # 作業者が今いる単位（10 m。房 2 つ）
B = _unit(1, 60.0, 70.0)          # 次の単位（10 m）。A の終わり (0, 20) から 40 m
B4 = _unit(1, 60.0, 64.0)         # 次の単位（4 m）


def _world(pickers, robots=(), units=(A, B), taken=(True, False), rho: float = 1.0) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=tuple(pickers), robots=tuple(robots),
                 board=UnitBoard(units=tuple(units), taken=list(taken)), yield_per_m=rho)


def _picking(crate: float = 6.0, kg: float = 0.0) -> PickerRT:
    """単位 A の (0, 12) で摘んでいる 1 人。箱の中身は crate kg、今の房の残りは 1 kg。列の房は kg ずつ。"""
    seq = tuple(Bunch(b.x, b.y, kg) for b in A.bunches)
    return PickerRT(pos=(0.0, 12.0), seq=seq, i=1, crate_kg=crate, pick_left=1.0, phase=P.PICKING)


def _after(f: predict.Forecast):
    return None if f.after is None else (f.after[0], *f.after[1])


# ===== 見込み（predict.forecast の two・_end_after。計画 §6.5.1）。摘む速さ 0.5 kg/s、平均の収量 1 kg/m、交換 3 s =====
# 今の単位の中は 0.5 kg/m（房 2 つの単位なので (B − U) ÷ B = 0.5）。今の箱: 空き 4 kg ≤ 1 + 8 m × 0.5 = 5 kg で、8 s 後に満杯。
# 満杯の後、今の単位に 5 − 4 = 1 kg 残る。
def test_end_crate_in_the_same_unit():
    w = _world([_picking()], taken=(True, True))
    f = predict.forecast(w, _phys(), 0, 0.5, two=True)
    assert (f.dt, f.last) == (pytest.approx(8.0), False)
    # 8 + 交換 3 + 1 kg ÷ 0.5 = 13 s。空き単位が無く、手伝いなし。箱に 1 kg（房の平均 0 kg より多い）。場所は単位の終わり
    assert _after(f) == pytest.approx((13.0, 0.0, 20.0))


def test_end_crate_in_the_next_unit():
    w = _world([_picking()], units=(A, B4))
    f = predict.forecast(w, _phys(), 0, 0.5, two=True)
    # 13 s（上と同じ）で空き 9 kg。(0, 20) → (0, 60) を 40 s 歩き、4 m × 1 kg/m = 4 kg < 9 kg を 8 s。空き単位が無い。
    # 13 + 40 + 8 = 61 s。箱に 5 kg。場所は B4 の終わり (0, 64)
    assert _after(f) == pytest.approx((61.0, 0.0, 64.0))


def test_no_end_crate_when_another_full_crate_follows():
    w = _world([_picking()])                                              # 次の単位 B は 10 m × 1 kg/m = 10 kg ≥ 空き 9 kg
    assert predict.forecast(w, _phys(), 0, 0.5, two=True).after is None
    v = _world([_picking(crate=0.0)], taken=(True, True))                 # 空き 10 kg ≥ 5 kg: 今の箱が最後の箱
    g = predict.forecast(v, _phys(), 0, 0.5, two=True)
    assert g.last and g.after is None


def test_no_end_crate_when_the_rest_goes_on_the_full_crate():
    w = _world([_picking(kg=1.0)], taken=(True, True))                    # 房の平均 1 kg。箱に入る見込み 1 kg ≤ 1 kg
    assert predict.forecast(w, _phys(), 0, 0.5, two=True).after is None
    v = _world([_picking(kg=0.99)], taken=(True, True))                   # 1 kg > 0.99 kg: 端数の箱
    assert _after(predict.forecast(v, _phys(), 0, 0.5, two=True)) == pytest.approx((13.0, 0.0, 20.0))


def test_no_end_crate_for_a_person_who_moves_to_help(monkeypatch):
    w = _world([_picking()], taken=(True, True))
    seen = []
    monkeypatch.setattr(predict, "_help_hop", lambda w, phys, pid, at, after_s: seen.append((at, after_s)) or ((0.0, 90.0), (0.0, 80.0)))
    f = predict.forecast(w, _phys(), 0, 0.5, two=True)
    assert f.after is None                                                # 手伝いへ移る（要件 (7)）
    assert seen == [((0.0, 20.0), pytest.approx(13.0))]                   # 今の箱の満杯の後の、単位の終わりで見る


def test_forecast_without_two_is_unchanged():
    for units, taken in (((A, B4), (True, False)), ((A,), (True,)), ((A, B), (True, False))):
        w = _world([_picking()], units=units, taken=taken)
        f0 = predict.forecast(w, _phys(), 0, 0.5)
        f1 = predict.forecast(w, _phys(), 0, 0.5, two=True)
        assert f0.after is None and (f0.dt, f0.place, f0.last) == (f1.dt, f1.place, f1.last)


# ===== 配車（policy._early_plan・_match。計画 §6.5.2）。作業者は上の (0, 12)、次の箱の見込みは 13 s 後に (0, 20) =====
def _two(kappa: int = 1, speed: float = 1.0, bin1: int = 0):
    """1 台めは (0, 18) で作業者へ向かう。2 台めは拠点で待つ。"""
    r1 = RobotRT(pos=(0.0, 18.0), phase=R.TO_PICKUP, serving=0, goal=(0.0, 18.0), bin_count=bin1,
                 carrying_kg=10.0 * bin1)
    r2 = RobotRT(pos=(0.0, 0.0))
    return _world([_picking()], (r1, r2), taken=(True, True)), r1, r2


def test_second_goes_when_its_slack_is_gone():
    w, r1, r2 = _two()
    e = PredictiveAdaptive()._early_plan(w, _phys(speed=1.0), 0.0)
    # 2 台め: 拠点から (0, 20) まで 20 s。余裕 = 13 − 20 = −7 ≤ 0 → 出す
    assert e.pairs == [] and e.kept == {0} and [(i, r is r2) for i, r in e.seconds] == [(0, True)]
    assert e.after == {0: pytest.approx(13.0)} and e.goal2 == {0: (0.0, 20.0)} and e.due == [0]


def test_no_second_while_it_has_slack():
    w, r1, r2 = _two()
    e = PredictiveAdaptive()._early_plan(w, _phys(speed=10.0), 0.0)       # 20 m ÷ 10 = 2 s。余裕 11 > 0
    assert e.seconds == [] and e.second == []


def test_no_second_when_the_first_keeps_room():
    w, r1, r2 = _two(bin1=0)
    assert PredictiveAdaptive()._early_plan(w, _phys(kappa=2, speed=1.0), 0.0).seconds == []   # 0 + 1 < 2: 1 台めが待てる
    w, r1, r2 = _two(bin1=1)
    e = PredictiveAdaptive()._early_plan(w, _phys(kappa=2, speed=1.0), 0.0)   # 1 + 1 ≥ 2: 受け取ると満載
    assert [r is r2 for _, r in e.seconds] == [True]


def test_no_second_without_a_first_and_not_when_off():
    w, r1, r2 = _two()
    r1.phase, r1.serving, r1.goal, r1.pos = R.IDLE, None, None, (0.0, 0.0)
    e = PredictiveAdaptive()._early_plan(w, _phys(speed=1.0), 0.0)
    assert e.seconds == [] and len(e.pairs) == 1                          # 1 台めを出す（同じ tick に 2 台めは出さない）
    w, r1, r2 = _two()
    e = PredictiveAdaptive()._early_plan(w, _phys(speed=1.0, second=False), 0.0)
    assert (e.seconds, e.second, e.after, e.goal2) == ([], [], {}, {})


def test_second_is_freed_before_an_early_first_for_a_full_person():
    w, r1, r2 = _two()
    r2.phase, r2.serving, r2.second, r2.pos = R.TO_PICKUP, 0, True, (0.0, 5.0)
    q = PickerRT(pos=(0.0, 30.0), seq=A.bunches, i=1, crate_kg=10.0, phase=P.WAITING)   # 満杯で待つ人。向かう台が無い
    w = World(field=w.field, box_kg=10.0, pickers=(w.pickers[0], q), robots=(r1, r2), board=w.board, yield_per_m=1.0)
    w.requests.append(Request(1, q.pos))
    e = PredictiveAdaptive()._early_plan(w, _phys(speed=1.0), 0.0)
    assert [(i, r is r2) for i, r in e.pairs] == [(1, True)] and e.kept == {0} and e.second == []


def test_match_writes_the_role_the_goal_and_the_count():
    w, r1, r2 = _two()
    pol, phys = PredictiveAdaptive(), _phys(speed=1.0)
    pol.dispatch(w, phys, 0.0)
    assert (r2.serving, r2.phase, r2.second, r2.goal, r2.n_second) == (0, R.TO_PICKUP, True, (0.0, 20.0), 1)
    assert (r1.second, r1.goal) == (False, (0.0, 18.0))
    pol.dispatch(w, phys, 0.0)                                            # 向かい続ける（数えるのは出した時だけ）
    assert (r2.serving, r2.second, r2.n_second) == (0, True, 1)
    w.pickers[0].crate_kg = 0.0                                           # 見込みが外れた: 今の箱が最後の箱（空き 10 kg > 摘める 5 kg）
    pol.dispatch(w, phys, 0.0)
    # 次の箱の見込みが無くなっても、2 台めは向かい続ける（付け替えない。要件 (6)）。行き先は、今の箱が尽きる場所 (0, 20)
    assert (r2.serving, r2.second, r2.goal, r2.n_second) == (0, True, (0.0, 20.0), 1)
    assert r1.goal == (0.0, 20.0)


def test_first_leaves_and_the_second_becomes_the_first():
    w, r1, r2 = _two()
    pol, phys = PredictiveAdaptive(), _phys(speed=1.0)
    pol.dispatch(w, phys, 0.0)
    r1.serving, r1.phase, r1.goal = None, R.TO_DEPOT, None                # 1 台めが受け取って、満載で拠点へ
    r1.bin_count, r1.carrying_kg = 1, 10.0
    pol.dispatch(w, phys, 0.0)
    assert (r2.serving, r2.second, r2.goal) == (0, False, (0.0, 18.0))    # 2 台めが 1 台めになり、今の箱の場所へ


def test_setting_and_the_traffic_world():
    assert DispatchParams(wait_aware_dwell_weight=1.0).second_robot is False
    with pytest.raises(ValueError, match="second_robot"):
        DispatchParams(wait_aware_dwell_weight=1.0, full_order="fifo", second_robot=True)   # early: legacy
    assert DispatchParams(wait_aware_dwell_weight=1.0, full_order="fifo", early="path", second_robot=True).second_robot
    assert not second_on(SimpleNamespace(robot=None)) and second_on(_phys())


# ===== 受け渡し（agents._pickup） =====
def test_whoever_is_there_takes_the_crate_and_drops_the_role():
    w, r1, r2 = _two()
    p = w.pickers[0]
    r2.phase, r2.serving, r2.second, r2.pos, r2.goal = R.TO_PICKUP, 0, True, (0.0, 12.0), (0.0, 20.0)
    p.crate_kg, p.phase = 10.0, P.WAITING                                 # 満杯で待つ。2 台めがそばにいる（要件 (5)）
    p.wait_tick_s = p.cur_wait_s = p.phase_s[P.WAITING] = 0.5
    agents._pickup(w, 1, _phys(), 0.5)
    assert (r2.serving, r2.second, r2.n_served) == (None, False, 1) and p.phase is P.EXCHANGING
    assert r1.serving == 0                                                # 1 台めが、次の箱（端数の箱）を受け取る


def test_second_role_wait_is_counted():
    r = RobotRT(pos=(0.0, 20.0), phase=R.TO_PICKUP, serving=0, goal=(0.0, 20.0), second=True)
    w = _world([_picking()], (r,), taken=(True, True))
    agents._pickup(w, 0, _phys(), 0.5)
    assert (r.wait_empty_s, r.wait_second_s) == (0.5, 0.5)
    r.second = False
    agents._pickup(w, 0, _phys(), 0.5)
    assert (r.wait_empty_s, r.wait_second_s) == (1.0, 0.5)


# ===== 自分で運ぶかの見積り（transport_choice._committed_slot。計画 §6.5.3） =====
def test_committed_slot_of_a_second_uses_the_end_crate():
    w, r1, r2 = _two()
    r2.phase, r2.serving, r2.second, r2.goal = R.TO_PICKUP, 0, True, (0.0, 20.0)
    d = lambda a, b: abs(a[1] - b[1])
    phys = _phys(speed=1.0)
    # 着くのは 20 s 後、次の箱が尽きるのは 13 s 後 → 20 s。交換 3 s。積載 1 で満載 → 拠点へ 20 s、降ろす 10 s
    assert transport_choice._committed_slot(w, phys, r2, {0: 8.0}, d, {0: 13.0}).t == pytest.approx(53.0)
    r2.second = False                                                     # 1 台めなら、今までと同じ（fill）
    assert transport_choice._committed_slot(w, phys, r2, {0: 8.0}, d, {0: 13.0}).t == pytest.approx(53.0)
    r2.pos, r2.second = (0.0, 19.0), True                                 # 1 s で着く: 次の箱を待つ 13 s
    assert transport_choice._committed_slot(w, phys, r2, {0: 8.0}, d, {0: 13.0}).t == pytest.approx(13.0 + 3.0 + 20.0 + 10.0)
    r2.second = False                                                     # 1 台め: 今の箱 8 s
    assert transport_choice._committed_slot(w, phys, r2, {0: 8.0}, d, {0: 13.0}).t == pytest.approx(8.0 + 3.0 + 20.0 + 10.0)


# ===== 足し算（1 人・2 台・積載 1・10 m/s・交換 4 s。計画 §6.5.4） =====
def _line(second: bool):
    seq = tuple(Bunch(0.0, 1000.0 + 5.0 * j, 4.0) for j in range(4))     # (0, 1000) から 5 m おきに 4 kg の房 4 つ
    unit = HarvestUnit((0, 0), seq, (0.0, 1000.0), (0.0, 1015.0))
    p = PickerRT(pos=(0.0, 1000.0), seq=seq, i=0, pick_left=4.0, phase=P.PICKING, rate_kg_s=0.5)
    r0, r1 = RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))
    w = World(field=Field(10.0, 1100.0), box_kg=10.0, pickers=(p,), robots=(r0, r1),
              board=UnitBoard(units=(unit,), taken=[True]), yield_per_m=16.0 / 15.0)
    return w, _phys(speed=10.0, exchange=4.0, second=second)


def _finish(w: World, phys) -> Clock:
    c, pol = Clock(dt=0.5), PredictiveAdaptive()
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


def test_second_robot_matches_the_sum():
    w, phys = _line(True)
    c = _finish(w, phys)
    p, (r0, r1) = w.pickers[0], w.robots
    assert c.t == 237.5
    assert p.waits == [71.0, 0.0] and p.phase is P.DONE
    assert (r0.n_served, r1.n_served, r0.n_second, r1.n_second) == (1, 1, 0, 1)
    assert (r0.second, r1.second, r1.wait_second_s) == (False, False, 0.0)
    assert (p.crates, w.delivered_kg) == (2, pytest.approx(16.0))


def test_without_the_second_robot_the_sum_is_the_old_one():
    w, phys = _line(False)
    c = _finish(w, phys)
    p, (r0, r1) = w.pickers[0], w.robots
    assert c.t == 318.0
    assert p.waits == [71.0, 80.5]
    assert (r0.n_served, r1.n_served, r0.n_second, r1.n_second) == (1, 1, 0, 0)


# ===== 毎 tick の見張り（要件 (10)）。見張りの型は run_cea15_second_robot.watched（動きは変えない） =====
# 2 台めが必ず出る手組みの場面（足し算の _line）を、最後まで毎 tick 見る。見張りを付けても、足し算の値は変わらない。
def test_watched_line_scene_to_the_end():
    w, phys = _line(True)
    bad: list = []
    c, pol = Clock(dt=0.5), run.watched(PredictiveAdaptive)(bad)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    assert bad == []
    assert w.robots[1].n_second == 1                                       # 2 台めの道を通った（前提）
    assert c.t == 237.5 and w.pickers[0].waits == [71.0, 0.0]              # 見張りなしの足し算と同じ


# 見張りの型は、手伝いありの検査（helping.check）を通り、型の名前は元の配車と同じ。
def test_watched_passes_the_help_check():
    setup = run.load_setup("cea12_help_harvest")
    s_lv = run.level_setup(setup, next(x for x in setup.help_sweep.levels if x.enabled))
    grid = grid_setup(s_lv)
    phys = tree_setup(grid, "adjacent", s_lv.robot_speed_levels[0], s_lv.u_levels[0], 1)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=40.0), N=4, R=2,
                     training=load_training_specs("cea12_help_harvest")["vsp"])
    pol = run.watched(type(get_policy(run.GATE)))([])
    w = runner.build_world(cond, phys, u=s_lv.u_levels[0], seed=0, harvest_mode="adjacent")
    helping.check(w, phys, pol)                                            # 止まらない
    assert type(pol).__name__ == type(get_policy(run.GATE)).__name__


# 2 台めが出ない世界の見張り（小さい圃場 30 × 40 m・4 人・2 台）。30 × 40 m でも 30 × 150 m でも、
# 2 台めは 1 回も出なかった（2026-12-24 に写しで数えた。02 の棚・垣根、12 の垣根の手伝いなし・あり）。
# 出る条件の手計算は計画書 §3.2。ここでは、second_robot を真にしても、ありえない動きが出ず、摘んだ物が全部着くことだけを見る。
def _small(exp: str, training: str, help_on: bool = False):
    if exp == "12":
        setup = run.load_setup("cea12_help_harvest")
        s_lv = run.level_setup(setup, next(x for x in setup.help_sweep.levels if x.enabled == help_on))
        specs = load_training_specs("cea12_help_harvest")
    else:
        s_lv = run_cea15_order.setup_for("cea02_milkrun", "fifo")
        specs = load_training_specs("cea02_milkrun")
    grid = grid_setup(s_lv)
    phys = tree_setup(grid, "adjacent", s_lv.robot_speed_levels[0], s_lv.u_levels[0], 1)
    phys = phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True})})
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=40.0), N=4, R=2, training=specs[training])
    bad: list = []
    pol = run.watched(type(get_policy(run.GATE)))(bad)
    w = runner.build_world(cond, phys, u=s_lv.u_levels[0], seed=0, harvest_mode="adjacent")
    clock, erec = Clock(dt=0.5), CrateEventRecorder()
    erec.capture(w, clock.t)
    while not engine.done(w) and clock.t < phys.rt.max_time:
        engine.step(w, phys, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
    erec.finalize(w, clock.t)
    return w, metrics(w, clock, erec.events), bad


@pytest.mark.parametrize("exp, training, help_on", [("02", "overhead", False), ("02", "vsp", False),
                                                    ("12", "vsp", False), ("12", "vsp", True)])
def test_small_field_has_no_impossible_move(exp, training, help_on):
    w, m, bad = _small(exp, training, help_on)
    assert bad == []
    picked = sum(b.mass for u in w.board.units for b in u.bunches)
    assert m.delivered_kg == pytest.approx(picked)                         # 摘んだ物は、全部拠点に着く
    assert all(r.serving is None and not r.second for r in w.robots)


def test_jobs():
    assert len(run.JOBS) == 156 and len(run.DT_JOBS) == 6
