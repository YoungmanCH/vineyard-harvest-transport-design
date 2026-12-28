"""cea15 F22: 追従（F1・F2）を、混雑の世界で使う。期待値は、計画書 F22 §8.2 の手計算。"""
from __future__ import annotations

import pytest

from run_cea22_f22 import F1, F2, GATE_PAIRS, GROUND_PAIRS, HARD, BunchProbe, NearCount
from src.domain.models.bunch import Bunch
from src.sim_rt import engine, traffic
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, early
from tests import _world15 as W
from tests.monitor15 import Monitor, rules_from

W038, W060, W132 = (0.38, 0.53), (0.60, 0.89), (1.32, 2.023)


def _scene(size: tuple[float, float], training: str, x: float, y: float, robot: tuple[float, float],
           kappa: int = 1, attached: bool = True):
    """人 0 が (x, y) にいて +y へ 1 m おきに 1 房 1 kg を摘む（20 房）。台 0 は、その人の後ろの robot にいる。
    ほかの 7 人は終えていて、7 台は拠点。空いた単位は無い。"""
    phys = W.phys_fix(kappa, size)
    w = W.lane_world(phys, training, r=8)
    w.board.taken[:] = [True] * len(w.board.taken)
    for p in w.pickers:
        p.phase = P.DONE
    w.robots[0].serving, w.robots[0].phase = None, R.IDLE
    W.enter(w, 0, robot)
    p, r = w.pickers[0], w.robots[0]
    p.seq = tuple(Bunch(x, y + j, 1.0) for j in range(20))
    p.i, p.pos, p.phase, p.pick_left, p.crate_kg, p.rate_kg_s = 0, (x, y), P.PICKING, 1.0, 0.0, W.RATE
    r.mate, r.attached, r.phase = 0, attached, R.TO_PICKUP
    return w, phys


def _full(w: World, waited: float) -> None:
    p = w.pickers[0]
    p.phase, p.crate_kg, p.cur_wait_s, p.wait_tick_s = P.WAITING, w.box_kg, waited, min(waited, 0.5)


@pytest.mark.parametrize("size, y0, ys, near", [
    (W038, 9.185, (9.435, 9.685, 9.935, 10.185), (True, True, True, True)),
    (W060, 9.005, (9.255, 9.505, 9.755, 10.005), (True, False, False, True))])
def test_robot_follows_at_its_own_speed(size: tuple, y0: float, ys: tuple, near: tuple) -> None:
    """§8.2 の 1。"""
    w, phys = _scene(size, "vsp_r20", 3.2, 10.0, (4.0, y0))
    p, pol = w.pickers[0], get_policy(F1)
    p.i, p.phase, p.pick_left = 1, P.MOVING, 0.0
    for n, (y, ok) in enumerate(zip(ys, near)):
        engine.step(w, phys, pol, n * 0.5, 0.5)
        assert W.at(w.robots[0].pos, 4.0, y) and w.robots[0].attached is ok, n


def test_f1_loads_only_when_the_robot_is_beside() -> None:
    """§8.2 の 2。"""
    w, phys = _scene(W060, "vsp_r20", 3.2, 11.0, (4.0, 9.505), kappa=2, attached=False)
    _full(w, 3.0)
    p, r, pol = w.pickers[0], w.robots[0], get_policy(F1)
    want = ((9.755, False, 0), (9.8, True, 0), (None, True, 1))
    for n, (y, ok, bins) in enumerate(want):
        engine.step(w, phys, pol, n * 0.5, 0.5)
        assert (r.attached, r.bin_count) == (ok, bins), n
        assert y is None or r.pos[1] == pytest.approx(y, abs=1e-6), n
    assert p.phase is P.PICKING and p.crate_kg == 0.0


@pytest.mark.parametrize("method, body, training, stops", [
    (F2, W132, "vsp_r20", True), (F1, W132, "vsp_r20", False), (F2, W132, "vsp_r25", False),
    (F2, W060, "vsp_r20", False)])
def test_f2_is_stopped_only_when_a_crate_cannot_be_passed(method: str, body: tuple, training: str, stops: bool) -> None:
    """§8.2 の 3。"""
    w = W.build(W.phys_fix(1, body), training, r=8)
    if stops:
        with pytest.raises(ValueError, match="F2"):
            traffic.check_policy(w, get_policy(method))
    else:
        traffic.check_policy(w, get_policy(method))


@pytest.mark.parametrize("robots", [8, 1])
def test_robot_enters_at_once_from_the_side_already_picked(robots: int) -> None:
    """§8.2 の 4。1 台の時は、人をいつも止めない機体（always_in）。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r25", r=robots)
    p, r = w.pickers[0], w.robots[0]
    p.seq = tuple(Bunch(3.95, 30.0 + j, 1.0) for j in range(9))
    p.i, p.pos, p.phase, p.pick_left, p.rate_kg_s = 0, (3.95, 30.0), P.PICKING, 1.0, W.RATE
    r.pos, r.mate, r.goal = (5.0, 40.0), 0, p.pos
    traffic.begin_tick(w, 0.5)
    assert w.traffic.rules.always_in is (robots == 1)
    job = early.job_of(w, w.traffic, 0, p.pos, 2.0)
    assert W.at(job.D, 5.0, 29.185) and job.e_in == 0.0


def test_robot_that_gave_way_comes_back_just_in_time() -> None:
    """§8.2 の 5。"""
    w, _ = _scene(W060, "vsp_r20", 3.2, 20.0, (4.0, 5.0))
    p, r, tr = w.pickers[0], w.robots[0], w.traffic
    r.serving, r.goal, r.pos, tr.at[0] = 0, p.pos, (4.0, 0.0), None   # 入口の枕地の上（通路の外）
    traffic.begin_tick(w, 0.5)
    assert early.job_of(w, tr, 0, p.pos, 2.0).e_in == 0.0         # 覚えが無い: すぐ入る
    decide.commit(tr, 0, early.GAVE, 0)
    job = early.job_of(w, tr, 0, p.pos, 2.0)
    assert W.at(job.D, 4.0, 0.0) and job.e_in is None             # 満杯まで 1028.6 s > 走る 36.0 s: 入口で待つ
    p.crate_kg = w.box_kg - 0.5                                   # 満杯まで 25.7 s ≤ 36.0 s: 入る
    job = early.job_of(w, tr, 0, p.pos, 2.0)
    assert W.at(job.D, 4.0, 19.005) and job.e_in == 0.0


@pytest.mark.parametrize("waited, keep", [(9.5, True), (10.0, False)])
def test_f2_puts_the_crate_down_when_the_wait_reaches_the_put_time(waited: float, keep: bool) -> None:
    """§8.2 の 6。"""
    w, phys = _scene(W038, "vsp_r20", 3.2, 20.0, (4.0, 17.3), attached=False)
    r, pol = w.robots[0], get_policy(F2)
    traffic.begin_tick(w, 0.5)
    w.tick_end = 0.5
    _full(w, 0.5)
    assert early.follow_eta(w, 0, 2.0) == pytest.approx(3.0, abs=1e-3)
    assert pol._load_on_return(w, phys, 0.0, 0, 1)
    r.load_on_return = True
    _full(w, waited)
    assert pol._load_on_return(w, phys, 0.0, 0, 1) is keep


def test_f2_robot_that_arrives_and_fills_leaves_in_the_next_tick() -> None:
    """§8.2 の 7。"""
    w, phys = _scene(W038, "vsp_r20", 3.2, 20.0, (4.0, 18.6), attached=False)
    _full(w, 1.0)
    p, r, pol = w.pickers[0], w.robots[0], get_policy(F2)
    r.load_on_return = True
    engine.step(w, phys, pol, 0.0, 0.5)
    assert r.pos[1] == pytest.approx(18.8, abs=1e-6)
    assert (r.phase, r.bin_count, r.serving, r.leave_s, r.load_on_return) == (R.TO_DEPOT, 1, None, None, False)
    assert p.phase is P.PICKING
    engine.step(w, phys, pol, 0.5, 0.5)
    assert r.pos[1] == pytest.approx(18.55, abs=1e-6)


def test_the_mark_to_load_does_not_stay_after_loading() -> None:
    """§8.2 の 8。"""
    w, phys = _scene(W038, "vsp_r20", 3.2, 20.0, (4.0, 18.9), kappa=2)
    _full(w, 1.0)
    r = w.robots[0]
    r.load_on_return = True
    engine.step(w, phys, get_policy(F2), 0.0, 0.5)
    assert (r.bin_count, r.load_on_return, r.attached) == (1, False, True)


def test_monitor_allows_only_leaving_after_an_instant_handover() -> None:
    """§8.2 の 10。"""
    def count(ys: tuple[float, ...], gave: bool) -> dict:
        w, phys = _scene(W132, "vsp_r25", 3.95, 20.0, (5.0, 21.2))
        p, r, mon = w.pickers[0], w.robots[0], Monitor(rules_from(w, phys))
        mon(w, 0.0)
        for n, y in enumerate(ys):
            if gave and n == 0:
                p.handed_kg += 10.0
            r.phase, r.serving, r.pos = R.TO_DEPOT, None, (5.0, y)
            mon(w, (n + 1) * 0.5)
        return mon.summary()

    assert [count((20.95, 21.2, 21.45), True)[k] for k in ("V1", "V1h")] == [0, 0]    # 着いて載せ、離れる
    assert count((20.95, 21.2, 21.45), False)["V1"] == 3                              # 受け渡しが無ければ、外れ
    assert count((20.95, 20.7, 20.45), True)["V1h"] == 2                              # 載せた後に、相手へ寄る
    assert count((20.95, 19.05, 18.8), True)["V1h"] >= 1                              # 載せた後に、相手を通り越す


@pytest.mark.parametrize("method, body, training",
                         [(F1, *p) for p in GATE_PAIRS] + [(F2, *p) for p in GROUND_PAIRS])
def test_small_field_with_following_has_no_impossible_moves(method: str, body: str, training: str) -> None:
    """§8.2 の 9。"""
    phys = W.phys_real(body, "kg10")
    bad: list = []
    seen: dict = {}

    def probe(w: World, t: float) -> None:
        if not seen:
            seen["mon"], seen["bunch"], seen["near"] = Monitor(rules_from(w, phys)), BunchProbe(bad), NearCount()
        for one in seen.values():
            one(w, t)

    w, m, _ = W.run_small(training, method, phys, r=4, probe=probe)
    got = seen["mon"].summary()
    assert bad == [] and {k: got[k] for k in HARD} == dict.fromkeys(HARD, 0), got["first"]
    assert seen["near"].n >= 1 and not w.traffic.stalled and engine.done(w)
    assert w.delivered_kg == pytest.approx(seen["bunch"].total, abs=1e-6)
    assert all(r.serving is None for r in w.robots)
