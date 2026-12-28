"""doc25: per-entity 一次データ化の不変条件。

集計 ≡ Σ個別（[24] の箱数バグを素通りさせない）／時間保存（Σphase_s=makespan）／自己運搬はロボ距離0／
delivered_kg は完走時に物理アンカー（w.delivered_kg）と一致。
"""
from __future__ import annotations

from statistics import fmean
from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.metrics import picker_stats, robot_stats
from src.sim_rt.policy import Fifo, SelfTransport


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=180.0, walk=1.0,
          capacity=10.0, self_unload=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0, self_unload_time=self_unload),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n=3, r=1, w=24.0, h=12.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def _run(policy, **cond_kw):
    return runner.record_detail(_cond(**cond_kw), _phys(), policy, 0.5, 1e9, frame_stride=10**9, u=0.0, seed=0)


def test_aggregate_equals_per_entity():
    m, _, _, w = _run(Fifo())
    ps, rs = picker_stats(w, m.makespan_s), robot_stats(w, m.makespan_s)
    assert m.total_crates == sum(p.crates for p in ps)                    # 作業者別箱数の和 ＝ 総箱数
    assert m.delivered_kg == pytest.approx(sum(p.carried_kg for p in ps))
    assert m.picker_travel_m == pytest.approx(sum(p.travel_m for p in ps))
    assert m.robot_travel_m == pytest.approx(sum(r.travel_m for r in rs))
    assert m.n_exchanges == sum(r.n_served for r in rs)
    assert m.n_self == m.total_crates - m.n_exchanges
    assert m.eff_span_macro == pytest.approx(fmean(p.eff for p in ps))   # 作業者 macro=Σper-entity（doc05: eff は箱効率へ再定義）
    assert 0.0 <= m.eff <= 1.0                                            # 箱効率（Peng・CrateEvent 由来）
    assert m.n_crates_eff == m.total_crates                              # 箱効率の母数＝総箱数


def test_picker_time_is_conserved():
    m, _, _, w = _run(Fifo())
    assert m.makespan_s > 0
    for p in picker_stats(w, m.makespan_s):
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s)     # 全 tick がどれか1相に account
        assert p.active_s + p.idle_s == pytest.approx(m.makespan_s)
        assert p.active_eff >= p.eff - 1e-9                               # active ≤ makespan
        assert 0.0 <= p.eff <= 1.0


def test_self_transport_has_no_robot_distance():
    m, _, _, w = _run(SelfTransport())
    rs = robot_stats(w, m.makespan_s)
    assert all(r.travel_empty_m == 0.0 and r.travel_loaded_m == 0.0 for r in rs)
    assert m.n_exchanges == 0 and m.n_self == m.total_crates


def test_delivered_kg_matches_physical_anchor():
    m, _, _, w = _run(Fifo())
    assert m.delivered_kg == pytest.approx(w.delivered_kg)                # 完走時：手放し ≡ デポ到着


def test_robot_util_and_deadhead_in_range():
    m, _, _, w = _run(Fifo(), n=8, r=1, w=60.0, h=40.0)
    for r in robot_stats(w, m.makespan_s):
        assert 0.0 <= r.util <= 1.0
        assert 0.0 <= r.deadhead <= 1.0
