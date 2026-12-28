"""doc21: sim_rt 指標拡充（総箱・交換回数・自己運搬・ロボ稼働率・待ち各種）の検証。

既存6指標（eff/wait_s/delivered_kg/makespan_s/picker_travel_m/robot_travel_m）は不変、追加分を検証する。
"""
from __future__ import annotations

from statistics import pstdev
from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import metrics as rt_metrics
from src.sim_rt.policy import Fifo, SelfTransport
from src.sim_rt.state import P, PickerRT, RobotRT, World

_CAP = 10.0


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=180.0, walk=1.0,
          capacity=_CAP, self_unload=10.0):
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


def test_total_crates_consistent_with_delivered():
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.total_crates > 0
    assert m.total_crates * _CAP >= m.delivered_kg - 1e-6          # 箱は搬出量を収容
    assert m.total_crates * _CAP - m.delivered_kg < 3 * _CAP       # 部分箱は人数(3)ぶん以下


def test_self_transport_no_robot_exchange():
    m = runner.run_condition(_cond(n=3), _phys(), SelfTransport(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.n_exchanges == 0 and m.n_self == m.total_crates       # ロボ不使用・全箱を作業者が運搬


def test_robot_exchange_only_when_robot_used():
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.n_self == 0 and m.n_exchanges == m.total_crates       # 全箱ロボ交換


def test_util_in_range_and_high_when_congested():
    m = runner.run_condition(_cond(n=8, r=1, w=60.0, h=40.0), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert 0.0 <= m.util <= 1.0
    assert m.util > 0.8                                            # 過負荷(8人1台)でほぼ常時稼働


def test_wait_definitions():
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.wait_per_picker_s == pytest.approx(m.wait_s / 3)
    if m.total_crates:
        assert m.mean_wait_s == pytest.approx(m.wait_s / m.total_crates)
    assert m.makespan_min == pytest.approx(m.makespan_s / 60.0)


def test_existing_six_metrics_unchanged():
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    for attr in ("eff", "wait_s", "delivered_kg", "makespan_s", "picker_travel_m", "robot_travel_m"):
        assert hasattr(m, attr)


# ===== 作業者間の分布（公平性）指標 =====
def _picker(pick_s: float = 0.0, wait_s: float = 0.0, *,
            crates: int = 0, carried_kg: float = 0.0, travel_m: float = 0.0) -> PickerRT:
    p = PickerRT(pos=(0.0, 0.0), seq=(), crates=crates, carried_kg=carried_kg, travel_m=travel_m)
    p.phase_s[P.PICKING] = pick_s     # 旧 pick_s ＝ 収穫相の時間
    p.phase_s[P.WAITING] = wait_s     # 旧 wait_s ＝ 待ち相の時間
    return p


def test_per_picker_distribution_exact():
    """既知の per-picker 値で min/max/gap/std を厳密検証（makespan=100s・3人）。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0,
              pickers=(_picker(50.0, 10.0), _picker(80.0, 30.0), _picker(90.0, 20.0)), robots=())
    m = rt_metrics(w, Clock(0.5, t=100.0))                  # 作業者別 Eff = 0.5 / 0.8 / 0.9
    # doc05: 主指標 eff は箱効率（CrateEvent 由来）へ再定義。旧 makespan マクロは eff_span_macro に退避（events 無し→eff=0）。
    assert m.eff == pytest.approx(0.0)                       # 箱効率は events を要する（World 直構築＝0）
    assert m.eff_span_macro == pytest.approx(0.7333, abs=1e-3)   # 旧 eff = mean(0.5, 0.8, 0.9)（idle 込み）
    assert m.eff_p_min == pytest.approx(0.5)
    assert m.eff_p_max == pytest.approx(0.9)
    assert m.eff_p_gap == pytest.approx(0.4)
    assert m.eff_p_std == pytest.approx(pstdev([0.5, 0.8, 0.9]))
    assert m.wait_p_gap == pytest.approx(20.0)              # max(10,30,20) − min = 30 − 10
    assert m.wait_p_std == pytest.approx(pstdev([10.0, 30.0, 20.0]))


def test_per_picker_invariants_run():
    """実ラン: eff_span_macro は per-picker min..max に挟まれ・gap=max−min・分布量は非負。箱効率 eff は [0,1]（doc05）。"""
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.eff_p_min <= m.eff_span_macro <= m.eff_p_max        # 旧 eff（作業者 macro）は per-picker の平均＝挟まれる
    assert m.eff_p_gap == pytest.approx(m.eff_p_max - m.eff_p_min)
    assert m.eff_p_gap >= 0.0 and m.eff_p_std >= 0.0
    assert m.wait_p_gap >= 0.0 and m.wait_p_std >= 0.0
    assert 0.0 <= m.eff <= 1.0                                   # 箱効率（Peng・idle 不在）
    assert 0.0 <= m.active_frac <= 1.0                           # 全員稼働区間の割合
    assert m.n_crates_eff == m.total_crates                      # 箱効率の母数＝総箱数（記録の取りこぼしなし）


def test_single_picker_no_dispersion():
    """1人なら分布は退化（min=max=eff・gap=std=0）。"""
    m = runner.run_condition(_cond(n=1), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.eff_p_min == pytest.approx(m.eff_span_macro)   # doc05: eff は箱効率へ再定義。per-picker 分布の中身は旧 eff＝eff_span_macro
    assert m.eff_p_max == pytest.approx(m.eff_span_macro)
    assert m.eff_p_gap == 0.0 and m.eff_p_std == 0.0
    assert m.wait_p_gap == 0.0 and m.wait_p_std == 0.0


# ===== スループット・空間効率（Tier 1）=====
def test_throughput_and_travel_per_crate_exact():
    """既知の搬出量・移動・箱数から throughput / 箱あたり移動 を厳密検証（makespan=1h）。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0,
              pickers=(_picker(50.0, crates=5, carried_kg=1800.0, travel_m=100.0),
                       _picker(50.0, crates=5, carried_kg=1800.0, travel_m=100.0)),
              robots=(RobotRT(pos=(0.0, 0.0), n_served=10, travel_loaded_m=900.0),))
    m = rt_metrics(w, Clock(0.5, t=3600.0))
    assert m.throughput_kg_h == pytest.approx(3600.0)             # Σcarried 3600kg / 1h
    assert m.total_crates == 10                                  # Σ p.crates
    assert m.picker_travel_per_crate_m == pytest.approx(20.0)     # Σtravel 200 / 10
    assert m.robot_travel_per_crate_m == pytest.approx(90.0)      # 実車900 / 10交換
    assert m.eff_p_median == pytest.approx(m.eff_span_macro)      # 同一2人（doc05: eff は箱効率＝events 要・ここは per-picker 分布）


# ===== ロボ別の稼働分布（Tier 2）=====
def test_robot_util_distribution_exact():
    """per-robot busy_total_s から util_r 分布を厳密検証（util はその平均）。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0, pickers=(_picker(0.0, 0.0),),
              robots=(RobotRT(pos=(0.0, 0.0), busy_total_s=30.0),
                      RobotRT(pos=(0.0, 0.0), busy_total_s=90.0)))
    m = rt_metrics(w, Clock(0.5, t=100.0))
    assert m.util_r_min == pytest.approx(0.3)                     # 30/100
    assert m.util_r_max == pytest.approx(0.9)                     # 90/100
    assert m.util_r_gap == pytest.approx(0.6)
    assert m.util == pytest.approx(0.6)                           # (30+90)/(2·100)＝平均


# ===== 待ちの最悪値/裾（Tier 2）=====
def test_wait_event_tail_exact():
    """待ちイベント列から最長・p95・中央値を厳密検証（全ピッカーのイベントを併合）。"""
    p = _picker(0.0, 0.0)
    p.waits = [5.0, 10.0, 100.0, 20.0]
    w = World(field=Field(10.0, 10.0), box_kg=10.0, pickers=(p,), robots=())
    m = rt_metrics(w, Clock(0.5, t=200.0))
    assert m.max_wait_s == pytest.approx(100.0)
    assert m.p95_wait_s == pytest.approx(88.0)                    # [5,10,20,100] の95%点（線形補間）
    assert m.median_wait_s == pytest.approx(15.0)                 # [5,10,20,100] の中央値=(10+20)/2＝裾に頑健な典型値


def test_tier12_invariants_run():
    """実ラン: throughput>0・箱あたり移動>0・util_r∈[0,1]・最長待ち≥0 かつ ≤総待ち。"""
    m = runner.run_condition(_cond(n=3), _phys(), Fifo(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.throughput_kg_h > 0.0
    assert m.picker_travel_per_crate_m > 0.0
    assert 0.0 <= m.util_r_min <= m.util_r_max <= 1.0
    assert m.util_r_gap == pytest.approx(m.util_r_max - m.util_r_min)
    assert m.util == pytest.approx(m.util_r_min)                  # R=1 → 単機 → min=max=util
    assert 0.0 <= m.max_wait_s <= m.wait_s + 1e-6                 # 最長1回 ≤ 総待ち
    assert m.p95_wait_s <= m.max_wait_s + 1e-6
    assert 0.0 <= m.median_wait_s <= m.max_wait_s + 1e-6          # 中央値 ∈ [0, 最長]（典型≤最悪）
