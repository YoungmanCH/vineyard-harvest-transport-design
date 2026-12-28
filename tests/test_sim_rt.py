"""回帰: 動態エンジン（sim_rt）を 1ピッカー1ロボ構成で検証（複数化後も単数を壊さない）。

A 部品・B FSM・C 解析オラクル/性質・D 端。複数化後の World は pickers/robots タプルなので 1 要素で使う。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain import geometry
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.sim_rt import agents, engine
from src.sim_rt import kinematics as kin
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import Fifo
from src.sim_rt.state import P, PickerRT, RobotRT, World


def _phys(speed=10.0, exchange=0.0, unload=0.0, harvest_rate=36.0, walk=1.0, capacity=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0),
        crate=SimpleNamespace(capacity=capacity),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0),   # 既定 OFF（doc04 付録A）
    )


def _bunches(n, mass, x=0.0, y=100.0):
    return tuple(Bunch(x, y, mass) for _ in range(n))


def _world(seq, picker=(0.0, 100.0), depot=(0.0, 0.0), cap=10.0):
    return World(field=Field(10.0, 200.0, depot), box_kg=cap,
                 pickers=(PickerRT(pos=picker, seq=seq),), robots=(RobotRT(pos=depot),))


def _run(seq, phys, dt=0.5, **kw):
    w = _world(seq, **kw)
    c = Clock(dt=dt)
    engine.run(w, phys, Fifo(), c, max_t=1e9)
    return w, c


def _run_ev(seq, phys, dt=0.5, **kw):
    """_run に per-crate 記録を足し (w, clock, events) を返す（eff は箱効率＝events 由来・doc05）。"""
    from src.sim_rt.events import CrateEventRecorder
    w = _world(seq, **kw)
    c = Clock(dt=dt)
    erec = CrateEventRecorder()
    engine.run(w, phys, Fifo(), c, max_t=1e9, recorder=erec)
    erec.finalize(w, c.t)
    return w, c, erec.events


# ===== A. 部品（単体）=====
def test_advance_same_lane():
    pos, arrived = kin.advance((0.0, 0.0), (0.0, 10.0), 200.0, 4.0)
    assert pos == (0.0, 4.0) and not arrived


def test_advance_arrives_and_snaps():
    pos, arrived = kin.advance((0.0, 0.0), (0.0, 10.0), 200.0, 999.0)
    assert pos == (0.0, 10.0) and arrived


def test_advance_step_zero():
    pos, arrived = kin.advance((0.0, 0.0), (0.0, 10.0), 200.0, 0.0)
    assert pos == (0.0, 0.0) and not arrived


def test_advance_via_headland_arclength_matches_field_distance():
    a, b = (1.0, 5.0), (3.0, 7.0)
    d = geometry.field_distance(a, b, 200.0)
    pos, arrived = kin.advance(a, b, 200.0, d)
    assert arrived and pos == b
    half, arrived2 = kin.advance(a, b, 200.0, d / 2)
    assert not arrived2 and half != b


def test_pick_rate_conversion():
    assert kin.pick_rate(_phys(harvest_rate=36.0, capacity=10.0)) == pytest.approx(0.1)


def test_clock_tick():
    c = Clock(dt=0.5)
    c.tick()
    c.tick()
    assert c.t == pytest.approx(1.0)


# ===== B. FSM 遷移（agents・1体）=====
def test_picker_moves_then_picks():
    phys = _phys(walk=10.0)
    w = _world(_bunches(1, 10.0), picker=(0.0, 0.0))
    agents.step_picker(w, 0, phys, 0.0, 0.5)
    assert w.pickers[0].phase is P.MOVING and w.pickers[0].pos != (0.0, 0.0)


def test_picker_waits_when_crate_full_and_no_robot():
    phys = _phys()
    w = _world(_bunches(3, 10.0))
    for _ in range(100_000):
        agents.step_picker(w, 0, phys, 0.0, 0.5)          # ロボを動かさない
        if w.pickers[0].phase is P.WAITING:
            break
    assert w.pickers[0].phase is P.WAITING and w.requests


def test_invariant_one_crate_in_flight():
    """全 tick で picker が PICKING のとき未処理要求は無い（在荷クレート ≤1）。"""
    phys = _phys()
    w = _world(_bunches(5, 10.0))
    c = Clock(0.5)
    while not engine.done(w) and c.t < 1e9:
        engine.step(w, phys, Fifo(), c.t, c.dt)
        c.tick()
        assert not (w.pickers[0].phase is P.PICKING and w.requests)


# ===== C. 統合・性質（解析オラクル）=====
def test_oracle_picker_bound():
    phys = _phys(speed=10.0, exchange=0.0, unload=0.0, harvest_rate=36.0, capacity=10.0)
    w, c, ev = _run_ev(_bunches(80, 10.0), phys, dt=0.25)    # F=100, T1=10, R=20<F
    assert metrics(w, c, ev).eff == pytest.approx(100.0 / 110.0, rel=0.03)   # 箱効率 100/(100+待ち10)（doc05）


def test_oracle_robot_bound():
    phys = _phys(speed=10.0, exchange=200.0, unload=0.0, harvest_rate=36.0, capacity=10.0)
    w, c, ev = _run_ev(_bunches(80, 10.0), phys, dt=0.25)    # F=100, 交換200（doc05: 作業者も交換で拘束＝A）
    # doc05/A: 作業者も交換 200s 拘束されるので箱の非収穫＝待ち10＋交換200＝210、eff≈100/310（旧 100/220 は非拘束モデル）
    assert metrics(w, c, ev).eff == pytest.approx(100.0 / 310.0, rel=0.03)


def test_dt_convergence():
    phys = _phys(speed=10.0, harvest_rate=36.0, capacity=10.0)
    target = 100.0 / 110.0
    def err(dt): return abs(metrics(*_run_ev(_bunches(80, 10.0), phys, dt=dt)).eff - target)
    assert err(0.5) < err(4.0)


def test_determinism():
    phys = _phys()
    a = metrics(*_run(_bunches(20, 10.0), phys, dt=0.5))
    b = metrics(*_run(_bunches(20, 10.0), phys, dt=0.5))
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg


def test_mass_conserved_exact():
    w, _ = _run(_bunches(10, 10.0), _phys(), dt=0.5, cap=10.0)
    assert w.delivered_kg == pytest.approx(100.0)


def test_mass_conserved_partial_last_box():
    w, _ = _run(_bunches(3, 7.0), _phys(), dt=0.5, cap=10.0)
    assert w.delivered_kg == pytest.approx(21.0)


def test_visits_all_bunches():
    w, _ = _run(_bunches(15, 10.0), _phys(), dt=0.5)
    assert w.pickers[0].i == 15


def test_travel_metrics_robot_roundtrips():
    w, c = _run(_bunches(10, 10.0), _phys(speed=10.0), dt=0.5)
    m = metrics(w, c)
    assert m.robot_travel_m == pytest.approx(2000.0)   # 2·100·10
    assert m.picker_travel_m == pytest.approx(0.0)


def test_picker_travel_when_bunches_spread():
    seq = (Bunch(0.0, 10.0, 10.0), Bunch(0.0, 20.0, 10.0))
    w, c = _run(seq, _phys(walk=10.0), dt=0.5, picker=(0.0, 0.0))
    assert metrics(w, c).picker_travel_m > 0.0


# ===== D. 端（edge）=====
def test_edge_T1_zero_eff_near_one():
    phys = _phys(speed=10.0, exchange=0.0, unload=0.0, harvest_rate=36.0, capacity=10.0)
    w, c, ev = _run_ev(_bunches(80, 10.0), phys, dt=0.25, depot=(0.0, 100.0))   # depot=picker → T1=0
    assert metrics(w, c, ev).eff > 0.98                       # 待ち0・交換0 → 箱効率≈1（doc05）


def test_edge_bunch_smaller_than_capacity():
    w, _ = _run(_bunches(20, 2.0), _phys(), dt=0.5, cap=10.0)
    assert w.delivered_kg == pytest.approx(40.0) and w.pickers[0].i == 20


def test_edge_bunch_larger_than_capacity():
    w, _ = _run(_bunches(2, 25.0), _phys(), dt=0.5, cap=10.0)
    assert w.delivered_kg == pytest.approx(50.0) and w.pickers[0].i == 2


def test_edge_single_bunch():
    w, _ = _run(_bunches(1, 10.0), _phys(), dt=0.5)
    assert w.delivered_kg == pytest.approx(10.0)


def test_edge_robot_one_tick_arrival():
    w, _ = _run(_bunches(10, 10.0), _phys(speed=1e6), dt=0.5)
    assert w.delivered_kg == pytest.approx(100.0)
