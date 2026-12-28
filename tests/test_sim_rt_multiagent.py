"""複数エージェント・配車方針・runner（レイアウト↔World 接続）の L3 テスト。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import Fifo, Nearest
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, World


def _phys(speed=10.0, exchange=0.0, unload=0.0, harvest_rate=360.0, walk=1.0, capacity=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0),
        crate=SimpleNamespace(capacity=capacity),
    )


def _pk(seq=()):
    return PickerRT(pos=(0.0, 0.0), seq=seq)


# ===== 配車方針（単体）=====
def test_fifo_picks_oldest_request():
    w = World(field=Field(100.0, 200.0, (0.0, 0.0)), box_kg=10.0,
              pickers=(_pk(), _pk()), robots=(RobotRT(pos=(0.0, 0.0)),),
              requests=[Request(1, (0.0, 150.0)), Request(0, (0.0, 50.0))])  # 1 が先に発生
    Fifo().dispatch(w, _phys(), 0.0)
    assert w.robots[0].serving == 1 and w.robots[0].phase is R.TO_PICKUP


def test_nearest_picks_closest_request():
    w = World(field=Field(100.0, 200.0, (0.0, 0.0)), box_kg=10.0,
              pickers=(_pk(), _pk()), robots=(RobotRT(pos=(0.0, 0.0)),),
              requests=[Request(0, (0.0, 50.0)), Request(1, (0.0, 150.0))])
    Nearest().dispatch(w, _phys(), 0.0)
    assert w.robots[0].serving == 0          # (0,50) の方が近い


def test_two_robots_claim_distinct_requests():
    w = World(field=Field(100.0, 200.0, (0.0, 0.0)), box_kg=10.0,
              pickers=(_pk(), _pk()), robots=(RobotRT(pos=(0.0, 0.0)), RobotRT(pos=(0.0, 0.0))),
              requests=[Request(0, (0.0, 50.0)), Request(1, (0.0, 150.0))])
    Fifo().dispatch(w, _phys(), 0.0)
    assert {w.robots[0].serving, w.robots[1].serving} == {0, 1}   # 同じ要求を二重取りしない


# ===== 複数ピッカー（保存・決定論）=====
def _multi_world(n_pickers=3, n_bunches=5, n_robots=1):
    pickers = tuple(PickerRT(pos=(0.0, 100.0), seq=tuple(Bunch(0.0, 100.0, 10.0) for _ in range(n_bunches)))
                    for _ in range(n_pickers))
    robots = tuple(RobotRT(pos=(0.0, 0.0)) for _ in range(n_robots))
    return World(field=Field(10.0, 200.0, (0.0, 0.0)), box_kg=10.0, pickers=pickers, robots=robots)


def test_multi_picker_mass_conserved():
    w = _multi_world(n_pickers=3, n_bunches=5)
    c = Clock(0.5)
    engine.run(w, _phys(), Fifo(), c, 1e9)
    assert w.delivered_kg == pytest.approx(150.0)         # 3·5·10
    assert all(p.phase is P.DONE for p in w.pickers)


def test_multi_two_robots_complete():
    w = _multi_world(n_pickers=4, n_bunches=4, n_robots=2)
    c = Clock(0.5)
    engine.run(w, _phys(), Nearest(), c, 1e9)
    assert w.delivered_kg == pytest.approx(160.0) and engine.done(w)


def test_multi_determinism():
    def run():
        w = _multi_world(n_pickers=3, n_bunches=4)
        c = Clock(0.5)
        engine.run(w, _phys(), Fifo(), c, 1e9)
        return metrics(w, c)
    a, b = run(), run()
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg


# ===== runner（レイアウト↔World 接続）=====
def _cond(n=2, r=1, w=20.0, h=12.0):
    spec = TrainingSpec(name="overhead", topology="overhead", crop_yield=1.6,
                        row_spacing=4.0, vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def test_runner_builds_world_from_condition():
    cond = _cond(n=2)
    w = runner.build_world(cond, _phys(), u=0.0, seed=0)
    # M=5 畝 × k=4 株 = 20 樹を 2 ピッカーへ（果房は canopy/質量から）
    assert len(w.pickers) == 2
    total_bunches = sum(len(p.seq) for p in w.pickers)
    assert total_bunches > 0


def test_runner_conservation_end_to_end():
    cond = _cond(n=2, r=1)
    m = runner.run_condition(cond, _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    # 反収×面積 = M·k·yield_per_vine = 5·4·(1.6·4·3) = 384
    assert m.delivered_kg == pytest.approx(384.0)
    assert m.makespan_s > 0.0
