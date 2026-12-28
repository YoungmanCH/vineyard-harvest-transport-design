"""巡回型 round_robin の検証。

DES round_robin と同形＝depot 距離順の共通ルートを R 台が位相をずらして掃く（需要非依存・cyclic patrolling）。
新しい robot 状態なし（TO_PICKUP 再利用＋agents._pickup の満杯 gate でサービス、policy が route と前進を管理）。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.policy import RoundRobin, get_policy
from src.sim_rt.state import P


def _phys(speed=2.0, exchange=0.0, unload=0.0, harvest_rate=360.0, walk=1.0, capacity=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n=3, r=1, w=24.0, h=12.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


_TOTAL = 6 * 4 * (1.6 * 4.0 * 3.0)     # M=⌊24/4⌋·k=⌊12/3⌋·yield_per_vine = 460.8 kg


def test_get_policy_round_robin():
    assert isinstance(get_policy("round_robin"), RoundRobin)


def test_completes_and_conserves():
    """1 ロボが巡回で全 picker（N=3）を順に捌く＝特定個人に固定されず全量回収・完走。"""
    m = runner.run_condition(_cond(n=3, r=1), _phys(), RoundRobin(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.delivered_kg == pytest.approx(_TOTAL)


def test_all_pickers_done_and_route_covers_all():
    w = runner.build_world(_cond(n=3, r=1), _phys(), u=0.0, seed=0)
    c = Clock(0.5)
    engine.run(w, _phys(), RoundRobin(), c, 1e9)
    assert engine.done(w) and all(p.phase is P.DONE for p in w.pickers)


def test_phase_offset_spreads_robots():
    """R=2 は共通ルートを位相差で配置＝初回 dispatch で2台の担当が異なる（同一 picker に固定しない）。"""
    w = runner.build_world(_cond(n=4, r=2), _phys(), u=0.0, seed=0)
    RoundRobin().dispatch(w, _phys(), 0.0)        # 初回＝lazy setup（位相配置）
    assert w.robots[0].serving is not None and w.robots[1].serving is not None
    assert w.robots[0].serving != w.robots[1].serving


def test_n1_degenerate():
    """N=1（1 picker）でも周回して完走（縮退）。"""
    m = runner.run_condition(_cond(n=1, r=1), _phys(), RoundRobin(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.delivered_kg == pytest.approx(_TOTAL)


def test_two_robots_complete():
    m = runner.run_condition(_cond(n=4, r=2), _phys(), RoundRobin(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.delivered_kg == pytest.approx(_TOTAL)


def test_determinism():
    def run():
        return runner.run_condition(_cond(n=3, r=1), _phys(), RoundRobin(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    a, b = run(), run()
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg


# ===== 固有挙動（reactive と区別＝巡回そのもの）=====
def test_roams_before_any_full():
    """巡回型は満杯が無くてもルートを動く（reactive=depot 待機 と明確に区別）。"""
    phys = _phys()
    w_rr = runner.build_world(_cond(n=3, r=1), phys, u=0.0, seed=0)
    w_fifo = runner.build_world(_cond(n=3, r=1), phys, u=0.0, seed=0)
    rr, fifo = RoundRobin(), get_policy("fifo")
    c = Clock(0.5)
    for _ in range(3):                                  # まだどの picker も満杯でない序盤
        engine.step(w_rr, phys, rr, c.t, 0.5)
        engine.step(w_fifo, phys, fifo, c.t, 0.5)
        c.tick()
    assert w_rr.robots[0].pos != w_rr.field.depot       # 巡回型は depot を離れて巡回（roam）
    assert w_fifo.robots[0].pos == w_fifo.field.depot   # reactive は満杯が無いので depot 待機


def test_advance_is_cyclic_and_skips_done():
    """_advance は _order を循環前進し、DONE の picker は飛ばす（巡回の核）。"""
    rr = RoundRobin()
    w = runner.build_world(_cond(n=3, r=1), _phys(), u=0.0, seed=0)
    rr.dispatch(w, _phys(), 0.0)                        # setup
    start = rr._pos[0]
    rr._advance(w, 0)
    assert rr._pos[0] == (start + 1) % len(rr._order)   # 次へ循環
    assert w.robots[0].serving == rr._order[rr._pos[0]]
    # 次の picker を DONE にして advance → 飛ばしてさらに次へ
    skipped = rr._order[(rr._pos[0] + 1) % len(rr._order)]
    w.pickers[skipped].phase = P.DONE
    rr._advance(w, 0)
    assert w.robots[0].serving != skipped


def test_harness_wires_round_robin():
    """harness の run_rows が round_robin で回り、移動指標込みの行を返す（小規模）。"""
    from src.experiment import batch_rt
    rows = batch_rt.run_rows(_phys(), [_cond(n=3, r=1)], ["round_robin"], dt=0.5, max_time=1e9)
    assert len(rows) == 1 and rows[0]["delivered_kg"] == pytest.approx(_TOTAL)
