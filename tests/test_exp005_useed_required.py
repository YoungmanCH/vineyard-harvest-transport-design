"""設計書 04 設計1/T1: runner 入口の u/seed は必須（既定撤去）＝yaml を唯一の源に強制する。

u/seed 無しで呼ぶと TypeError（＝渡し忘れが即エラー）。record_condition/record_detail/build_world も同様。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.policy import Fifo


def _phys():
    return SimpleNamespace(
        robot=SimpleNamespace(speed=2.0, exchange_time=10.0, unload_time=10.0, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=180.0, walk_speed_mean=1.0, carry_speed_factor=1.0, self_unload_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0),
    )


def _cond(n=3, r=1):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(24.0, 12.0), N=n, R=r, training=spec)


def test_t1_run_condition_requires_u_seed():
    with pytest.raises(TypeError):
        runner.run_condition(_cond(), _phys(), Fifo(), 0.5, 1e7)          # u/seed 無し


def test_t1_build_world_requires_u_seed():
    with pytest.raises(TypeError):
        runner.build_world(_cond(), _phys())                              # u/seed 無し


def test_t1_record_detail_requires_u_seed():
    with pytest.raises(TypeError):
        runner.record_detail(_cond(), _phys(), Fifo(), 0.5, 1e7, frame_stride=1)   # u/seed 無し


def test_t1_record_condition_requires_u_seed():
    with pytest.raises(TypeError):
        runner.record_condition(_cond(), _phys(), Fifo(), 0.5, 1e7, stride=1)      # u/seed 無し


def test_t1_explicit_u_seed_ok():
    m = runner.run_condition(_cond(), _phys(), Fifo(), 0.5, 1e7, u=0.0, seed=0)    # 明示すれば通る
    assert m.makespan_s > 0
