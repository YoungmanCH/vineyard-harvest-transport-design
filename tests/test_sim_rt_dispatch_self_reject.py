"""自己運搬(self_transport) と reject(wait_aware_reject) の検証。

self_transport＝全箱を作業者が depot へ往復運搬（ロボ不使用）／wait_aware_reject＝自分で運ぶ方が速い箱だけ
自己運搬し残りは wait_aware（混雑時に発火）。経済性は transport_choice 純関数。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import engine, runner, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import (
    OracleReject,
    PredictiveOracle,
    SelfTransport,
    WaitAwareReject,
    get_policy,
)
from src.sim_rt.state import P, PickerRT, R, Request, RobotRT, World


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=360.0, walk=1.0,
          capacity=10.0, self_unload=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0, self_unload_time=self_unload),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n: int = 2, r: int = 1, w: float = 24.0, h: float = 12.0) -> Condition:
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


_TOTAL = 6 * 4 * (1.6 * 4.0 * 3.0)      # M·k·yield_per_vine = 460.8 kg


def test_get_policy_b4():
    assert isinstance(get_policy("self_transport"), SelfTransport)
    assert isinstance(get_policy("wait_aware_reject"), WaitAwareReject)


def test_self_transport_no_robot_used():
    w = runner.build_world(_cond(n=2, r=1), _phys(), u=0.0, seed=0)
    engine.run(w, _phys(), SelfTransport(), Clock(0.5), 1e9)
    assert w.delivered_kg == pytest.approx(_TOTAL)
    assert all(rb.phase is R.IDLE and rb.carrying_kg == 0.0 for rb in w.robots)   # ロボ不使用
    assert all(p.phase is P.DONE for p in w.pickers)


def test_self_transport_picker_travels_robot_idle():
    m = runner.run_condition(_cond(n=2, r=1), _phys(), SelfTransport(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.delivered_kg == pytest.approx(_TOTAL)
    assert m.picker_travel_m > 0.0 and m.robot_travel_m == 0.0      # 往復walk のみ・ロボ移動0


def test_self_carry_time_legs():
    """最終箱は片道・残量ありは往復（one_way=10/walk1, self_unload=5）。"""
    depot = (0.0, 0.0)

    def world(pick_left: float, rest: int) -> World:
        p = PickerRT(pos=(0.0, 10.0), seq=tuple(Bunch(0.0, 0.0, 1.0) for _ in range(rest)),
                     i=0, crate_kg=10.0, pick_left=pick_left)
        return World(field=Field(50.0, 100.0, depot), box_kg=10.0, pickers=(p,), robots=(RobotRT(pos=depot),))
    phys = _phys(walk=1.0, self_unload=5.0)
    assert transport_choice.self_carry_time(world(0.0, 0), phys, 0) == pytest.approx(10.0 + 5.0)   # 片道
    assert transport_choice.self_carry_time(world(2.0, 3), phys, 0) == pytest.approx(20.0 + 5.0)   # 往復


def test_reject_false_when_idle_robot():
    """空きロボがあれば自己運搬は得でない（ロボ利用＝reject 不発）。"""
    p = PickerRT(pos=(0.0, 10.0), seq=(), crate_kg=10.0)
    w = World(field=Field(50.0, 100.0, (0.0, 0.0)), box_kg=10.0, pickers=(p,),
              robots=(RobotRT(pos=(0.0, 0.0)),), requests=[Request(0, (0.0, 10.0))])
    phys = _phys(speed=10.0, walk=1.0, exchange=1.0, unload=1.0, self_unload=1.0)
    assert not transport_choice.self_carry_beats_robot(w, phys, 0)


def test_reject_true_when_congested():
    """ロボが遠く塞がり・低速なら自己運搬の方が速い（reject 発火）。"""
    far = PickerRT(pos=(0.0, 90.0), seq=(Bunch(0.0, 90.0, 10.0),), crate_kg=10.0)
    me = PickerRT(pos=(0.0, 5.0), seq=(), crate_kg=10.0)
    rob = RobotRT(pos=(0.0, 0.0), phase=R.TO_PICKUP, serving=0)
    w = World(field=Field(50.0, 100.0, (0.0, 0.0)), box_kg=10.0, pickers=(far, me), robots=(rob,),
              requests=[Request(0, (0.0, 90.0)), Request(1, (0.0, 5.0))])
    phys = _phys(speed=0.5, walk=2.0, exchange=10.0, unload=10.0, self_unload=1.0)
    assert transport_choice.self_carry_beats_robot(w, phys, 1)


def test_wait_aware_reject_completes():
    m = runner.run_condition(_cond(n=2, r=1), _phys(), WaitAwareReject(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.delivered_kg == pytest.approx(_TOTAL)


def test_determinism():
    a = runner.run_condition(_cond(n=2, r=1), _phys(), SelfTransport(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    b = runner.run_condition(_cond(n=2, r=1), _phys(), SelfTransport(), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg


# ===== H15：oracle-reject（方式10）= reject 前パス ＋ 完全予測配車（設計書 projects/exp005/02）=====

def test_apply_reject_gate_fires_on_congested():
    """T1: 抽出した reject 前パスが、混雑時に『自分で運ぶ方が速い』満杯 picker を自己運搬へ回す。"""
    far = PickerRT(pos=(0.0, 90.0), seq=(Bunch(0.0, 90.0, 10.0),), crate_kg=10.0, phase=P.WAITING)
    me = PickerRT(pos=(0.0, 5.0), seq=(), crate_kg=10.0, phase=P.WAITING)
    rob = RobotRT(pos=(0.0, 0.0), phase=R.TO_PICKUP, serving=0)
    w = World(field=Field(50.0, 100.0, (0.0, 0.0)), box_kg=10.0, pickers=(far, me), robots=(rob,),
              requests=[Request(0, (0.0, 90.0)), Request(1, (0.0, 5.0))])
    phys = _phys(speed=0.5, walk=2.0, exchange=10.0, unload=10.0, self_unload=1.0)

    transport_choice.apply_reject_gate(w, phys)

    assert me.phase is P.SELF_TO_DEPOT                       # 自分で運ぶ picker は自己運搬へ
    assert all(q.pid != 1 for q in w.requests)              # その要求は取り下げ（ロボ配車から外れる）


def test_apply_reject_gate_noop_when_idle_robot():
    """T1: 空きロボがあれば自己運搬は得でない＝前パスは何もしない（byte 中立の要）。"""
    p = PickerRT(pos=(0.0, 10.0), seq=(), crate_kg=10.0, phase=P.WAITING)
    w = World(field=Field(50.0, 100.0, (0.0, 0.0)), box_kg=10.0, pickers=(p,),
              robots=(RobotRT(pos=(0.0, 0.0)),), requests=[Request(0, (0.0, 10.0))])
    phys = _phys(speed=10.0, walk=1.0, exchange=1.0, unload=1.0, self_unload=1.0)

    transport_choice.apply_reject_gate(w, phys)

    assert p.phase is P.WAITING                              # 不発火（満杯のまま）
    assert [q.pid for q in w.requests] == [0]               # 要求は残る


def test_get_policy_oracle_reject():
    """T2: 方式名 'oracle_reject' が OracleReject を返し、Protocol（dispatch）準拠。"""
    p = get_policy("oracle_reject")
    assert isinstance(p, OracleReject)
    assert isinstance(p, PredictiveOracle)                  # 継承＝rate 推定と配車本体を再実装しない
    assert callable(getattr(p, "dispatch", None))


def test_oracle_reject_ignores_self_transporting_picker():
    """T7(単tick): 予測配車が自己運搬中(SELF_TO_DEPOT)の picker にロボを割り当てない（幻の追跡を断つ・§2.1）。"""
    p0 = PickerRT(pos=(0.0, 90.0), seq=(), crate_kg=10.0, phase=P.SELF_TO_DEPOT)   # 自分で運搬中（満杯保持）
    p1 = PickerRT(pos=(0.0, 5.0), seq=(), crate_kg=3.0, phase=P.PICKING)           # 収穫中（真の未来 need）
    p0.rate_kg_s = p1.rate_kg_s = 1.0
    rob = RobotRT(pos=(0.0, 0.0), phase=R.IDLE)
    w = World(field=Field(50.0, 100.0, (0.0, 0.0)), box_kg=10.0, pickers=(p0, p1), robots=(rob,), requests=[])
    phys = _phys(speed=0.5, exchange=10.0, unload=10.0)

    OracleReject().dispatch(w, phys, 100.0)

    for r in w.robots:
        if r.serving is not None:
            assert w.pickers[r.serving].phase not in (P.SELF_TO_DEPOT, P.SELF_RETURN)   # 自己運搬中は狙わない


class _NoSelfChase:
    """テスト用ラッパ: inner の配車後、自己運搬中(SELF_*)の picker を serving に持つロボがいれば計上する。"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.violations = 0

    def dispatch(self, w: World, phys, t: float) -> None:
        self.inner.dispatch(w, phys, t)
        for r in w.robots:
            if r.serving is not None and w.pickers[r.serving].phase in (P.SELF_TO_DEPOT, P.SELF_RETURN):
                self.violations += 1


def test_oracle_reject_never_chases_self_picker_over_run():
    """T7(run): 過負荷の全 run を通して、自己運搬中の picker を追うロボが 1 度も現れない（§2.1 の要）。"""
    cond = _cond(n=8, r=1, w=60.0, h=40.0)
    phys = _phys(speed=0.5, exchange=10.0, unload=10.0, walk=1.0)
    checked = _NoSelfChase(get_policy("oracle_reject"))
    w = runner.build_world(cond, phys, u=0.0, seed=0)
    clock = Clock(dt=0.5)
    engine.run(w, phys, checked, clock, 1e9)
    m = metrics(w, clock)
    assert m.n_self > 0                                     # reject が実際に発火（テストが空でない）
    assert checked.violations == 0                         # 自己運搬中を 1 度も追わない


def test_predictive_variants_never_self_transport():
    """T7(byte一致の根拠): reject の無い予測3変種では SELF_* が起きない＝cand の SELF_* 除外は no-op。"""
    cond = _cond(n=8, r=1, w=60.0, h=40.0)
    phys = _phys(speed=0.5, exchange=10.0, unload=10.0, walk=1.0)
    for name in ("predictive", "predictive_oracle", "predictive_adaptive"):
        m = runner.run_condition(cond, phys, get_policy(name), dt=0.5, max_time=1e9, u=0.0, seed=0)
        assert m.n_self == 0, name                          # 自己運搬が起きない＝除外節は不発＝byte 中立


def test_oracle_reject_low_rho_matches_oracle():
    """T3: 低 ρ（ロボ潤沢×高速）では reject 不発火（n_self==0）で eff が predictive_oracle と一致。"""
    cond, phys = _cond(n=2, r=4), _phys(speed=8.0)          # 2 人に 4 台・高速＝ロボが常に有利
    a = runner.run_condition(cond, phys, get_policy("oracle_reject"), dt=0.5, max_time=1e9, u=0.0, seed=0)
    b = runner.run_condition(cond, phys, get_policy("predictive_oracle"), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert a.n_self == 0                                    # 余計な自己運搬を起こさない
    assert a.eff == pytest.approx(b.eff)                    # oracle と一致
    assert a.delivered_kg == pytest.approx(b.delivered_kg)


def test_oracle_reject_overload_fires_and_completes():
    """T4: 過負荷（多人数×1 低速ロボ）で reject 発火（n_self>0）、かつ全量搬出（保存則）。"""
    cond = _cond(n=8, r=1, w=60.0, h=40.0)
    phys = _phys(speed=0.5, exchange=10.0, unload=10.0, walk=1.0)
    m = runner.run_condition(cond, phys, get_policy("oracle_reject"), dt=0.5, max_time=1e9, u=0.0, seed=0)
    ref = runner.run_condition(cond, phys, get_policy("predictive_oracle"), dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.n_self > 0                                     # reject 発火
    assert m.delivered_kg == pytest.approx(ref.delivered_kg)   # どの方式でも総量は同じ＝完了


def test_exp005_registers_oracle_reject():
    """T6: exp005 config に方式10 として登録され、表示ラベルがある（available＋表生成が落ちない）。"""
    from src.analysis.report import load_report_spec
    from src.config import load_setup

    assert isinstance(get_policy("oracle_reject"), OracleReject)   # available（get_policy が解決）
    setup = load_setup("exp005")
    assert "oracle_reject" in setup.methods and len(setup.methods) == 10
    rspec = load_report_spec("exp005")
    assert "oracle_reject" in rspec.method_label and len(rspec.methods) == 10
