"""sim_rt 配車 reactive 3方式（fifo/nearest_neighbor/wait_aware）＋ canopy 移動差の検証。

核は test_canopy_movement_difference（DES では出ない「線↔面の移動差」が sim_rt で出る）。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.policy import Fifo, Nearest, WaitAware, get_policy
from src.sim_rt.state import P, PickerRT, Request, RobotRT, World


def _phys(speed=10.0, exchange=0.0, unload=0.0, harvest_rate=360.0, walk=1.0,
          capacity=10.0, dwell_w=1.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=dwell_w),
    )


def _cond(canopy: Canopy, n=2, r=1):
    spec = TrainingSpec(name="overhead", topology="overhead", crop_yield=1.6,
                        row_spacing=4.0, vine_spacing=3.0, canopy=canopy, bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(20.0, 12.0), N=n, R=r, training=spec)


# ===== ① registry =====
def test_get_policy_reactive_only():
    assert isinstance(get_policy("fifo"), Fifo)
    assert isinstance(get_policy("nearest_neighbor"), Nearest)
    assert isinstance(get_policy("wait_aware"), WaitAware)
    with pytest.raises(ValueError):
        get_policy("bogus_method")         # 未知の方式は明示エラー（9方式すべて対応済み）


# ===== ② wait_aware =====
def test_wait_aware_prefers_long_waiter():
    """近いが待ち0(pid0) と 遠いが待ち大(pid1) → cost=travel−w·dwell で pid1 を選ぶ。"""
    p0 = PickerRT(pos=(0.0, 30.0), seq=())
    p1 = PickerRT(pos=(0.0, 90.0), seq=())
    p1.phase_s[P.WAITING] = 100.0    # 旧 wait_s=100（待ち相の累積）
    w = World(field=Field(100.0, 200.0, (0.0, 0.0)), box_kg=10.0, pickers=(p0, p1),
              robots=(RobotRT(pos=(0.0, 0.0)),),
              requests=[Request(0, (0.0, 30.0)), Request(1, (0.0, 90.0))])
    WaitAware().dispatch(w, _phys(speed=10.0, dwell_w=1.0), 0.0)   # cost0=3, cost1=9−100=−91
    assert w.robots[0].serving == 1


def test_wait_aware_zero_weight_is_nearest_like():
    """w=0 なら travel のみ＝近い方(pid0)。"""
    p0 = PickerRT(pos=(0.0, 30.0), seq=())
    p1 = PickerRT(pos=(0.0, 90.0), seq=())
    p1.phase_s[P.WAITING] = 100.0    # 旧 wait_s=100（待ち相の累積）
    w = World(field=Field(100.0, 200.0, (0.0, 0.0)), box_kg=10.0, pickers=(p0, p1),
              robots=(RobotRT(pos=(0.0, 0.0)),),
              requests=[Request(0, (0.0, 30.0)), Request(1, (0.0, 90.0))])
    WaitAware().dispatch(w, _phys(speed=10.0, dwell_w=0.0), 0.0)
    assert w.robots[0].serving == 0


# ===== ③★ canopy 移動差（本テストの核）=====
def test_canopy_movement_difference():
    """canopy だけ変えた同一仕立てで、幅広 canopy（面）は細線（線）より picker 移動が増える。収量は同じ。"""
    phys = _phys()
    line = runner.run_condition(_cond(Canopy(0.3, 3.0)), phys, Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    area = runner.run_condition(_cond(Canopy(2.5, 3.0)), phys, Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert area.picker_travel_m > line.picker_travel_m
    assert line.delivered_kg == pytest.approx(area.delivered_kg)


# ===== ④ harness =====
def test_three_reactive_methods_complete():
    phys = _phys()
    for method in ("fifo", "nearest_neighbor", "wait_aware"):
        m = runner.run_condition(_cond(Canopy(0.3, 3.0)), phys, get_policy(method), dt=0.5, max_time=1e9, u=0.0, seed=0)
        assert m.delivered_kg > 0.0 and m.makespan_s > 0.0


def test_sim_rt_harness_run_rows():
    """harness の中核 run_rows: 1 条件 × 3方式 → 移動指標込みの行が出る（小規模・高速）。"""
    from src.experiment import batch_rt
    rows = batch_rt.run_rows(_phys(), [_cond(Canopy(0.3, 3.0))],
                                  ["fifo", "nearest_neighbor", "wait_aware"], dt=0.5, max_time=1e9)
    assert len(rows) == 3
    assert all({"picker_travel_m", "robot_travel_m", "eff", "delivered_kg"} <= set(r) for r in rows)
    assert all(r["delivered_kg"] > 0.0 for r in rows)
