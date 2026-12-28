"""予測型3種（predictive/predictive_oracle/predictive_adaptive）の検証。

核: u=0 で3変種は同一（個人差なし＝縮退）／u>0 で別物（rate 推定の差）／早着で待ちが reactive より増えない
／同 seed で決定論。収量は u に依らず保存。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.config import load_setup, load_training_specs
from src.experiment.runner import expand_by_training
from src.sim_rt import agents, engine, runner
from src.sim_rt import kinematics as kin
from src.sim_rt.clock import Clock
from src.sim_rt.policy import (
    Predictive, PredictiveAdaptive, PredictiveOracle, _dispatch_order, get_policy)
from src.sim_rt.state import P, R


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=120.0, walk=1.0, capacity=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n=4, r=1, w=30.0, h=30.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def _run(method, u, seed=0, r=1):
    return runner.run_condition(_cond(r=r), _phys(), get_policy(method), dt=0.5, max_time=1e9, u=u, seed=seed)


_TOTAL = 7 * 10 * (1.6 * 4.0 * 3.0)     # M=⌊30/4⌋·k=⌊30/3⌋·yield_per_vine = 1344 kg


def test_get_policy_predictive():
    assert isinstance(get_policy("predictive"), Predictive)
    assert isinstance(get_policy("predictive_oracle"), PredictiveOracle)
    assert isinstance(get_policy("predictive_adaptive"), PredictiveAdaptive)


def test_variants_identical_at_u0():
    """u=0（個人差なし）＝予測 rate の差が消え3変種が完全一致（縮退）。"""
    p, o, a = _run("predictive", 0.0), _run("predictive_oracle", 0.0), _run("predictive_adaptive", 0.0)
    assert p.makespan_s == o.makespan_s == a.makespan_s
    assert p.eff == pytest.approx(o.eff) == pytest.approx(a.eff)


def test_variants_differ_at_u_positive():
    """u>0（個人差あり）＝rate 推定の違いで3変種が別物になる（待ちに差）。収量は保存。

    予測の先回りが効くには「ロボに余裕」が要る＝R≥2 で評価する（R=1 過負荷は満杯を反応的に
    捌くだけで rate が効かず3変種は一致＝新設計の正しい帰結・doc29）。
    """
    p, o, a = _run("predictive", 0.3, r=3), _run("predictive_oracle", 0.3, r=3), _run("predictive_adaptive", 0.3, r=3)
    waits = {round(m.wait_s, 3) for m in (p, o, a)}
    assert len(waits) >= 2                             # 全部同じではない（rate 推定が効く）
    # 変更（cea01 改訂 2）: 「oracle の待ち ≤ predictive の待ち」は 1 つの種の向きを固定していただけなので消した。
    #   種 0〜15 で oracle の待ちが少ないのは 8/16、差は −287〜+130 s（平均 −53 s）で、向きは種で揺れる
    #   （CEA/experiments/projects/01-crew-size/plan.md §9.8）
    for m in (p, o, a):
        assert m.delivered_kg == pytest.approx(_TOTAL)   # u に依らず収量保存


def test_adaptive_rate_converges_to_true():
    """履歴推定 adaptive は箱蓄積で各 picker の真 rate へ収束（predictive=平均のまま）＝§9 の本来の主張。"""
    w = runner.build_world(_cond(), _phys(), u=0.3, seed=0)
    c = Clock(0.5)
    for _ in range(4000):                       # 各 picker が複数箱を満たすまで進める
        engine.step(w, _phys(), get_policy("fifo"), c.t, c.dt)
        c.tick()
    phys = _phys()
    for i, p in enumerate(w.pickers):
        assert p.fills                                              # 観測あり
        assert PredictiveAdaptive()._rate(w, phys, i) == pytest.approx(p.rate_kg_s, rel=0.02)  # 真値へ
        assert Predictive()._rate(w, phys, i) == pytest.approx(kin.pick_rate(phys))            # 平均のまま


def test_predictive_reduces_wait_vs_fifo():
    """早着（pre-position）で、予測型の待ちは reactive(fifo) より増えない（通常は減る）。"""
    f = _run("fifo", 0.0)
    o = _run("predictive_oracle", 0.0)
    assert o.wait_s <= f.wait_s + 1e-6


def test_determinism_with_seed():
    a = _run("predictive_oracle", 0.3, seed=7)
    b = _run("predictive_oracle", 0.3, seed=7)
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg


# ===== doc29: 単一規則 need↔robot マッチング（欠陥A 距離ベース先発・欠陥B 畑で IDLE 凍結なし）=====

_VARIANTS = ("predictive", "predictive_oracle", "predictive_adaptive")
_REGIMES = [(3, 1), (5, 3), (12, 12), (8, 1)]   # C1/C2/C3/C4 の N/R 規模（dispatch 挙動の代表域）


def _run_to(world, phys, method, max_ticks, dt=0.5):
    """world を done か max_ticks まで進める（各 tick 後に yield＝不変条件の検査点）。"""
    c = Clock(dt)
    pol = get_policy(method)
    for _ in range(max_ticks):
        if engine.done(world):
            return
        engine.step(world, phys, pol, c.t, c.dt)
        c.tick()
        yield


# --- 欠陥A の核：urgency 順（純関数・条件/変種に非依存）---
@pytest.mark.parametrize("now, full, cand, expected", [
    (80.0, [], [(0, 100.0, 5.0), (1, 100.0, 30.0)], [1]),         # far(dep70)到来・near(dep95)未→far のみ
    (96.0, [], [(0, 100.0, 5.0), (1, 100.0, 30.0)], [1, 0]),      # 両方到来→dep 昇順 far→near（距離ベース先発）
    (96.0, [2], [(0, 100.0, 5.0), (1, 100.0, 30.0)], [2, 1, 0]),  # 満杯は予測候補より常に先
    (50.0, [], [(0, 100.0, 5.0), (1, 100.0, 30.0)], []),          # 未到来は空
])
def test_dispatch_order(now, full, cand, expected):
    assert _dispatch_order(now, full, cand) == expected


# --- 欠陥B：全 N/R 規模(C1-C4 相当)×全変種×u で「IDLE は必ず depot」（畑で凍結しない）---
@pytest.mark.parametrize("n, r", _REGIMES)
@pytest.mark.parametrize("method", _VARIANTS)
@pytest.mark.parametrize("u", [0.0, 0.2])
def test_no_idle_robot_off_depot(n, r, method, u):
    w = runner.build_world(_cond(n=n, r=r), _phys(), u=u, seed=0)
    for _ in _run_to(w, _phys(), method, 4000):
        for rb in w.robots:
            if rb.phase is R.IDLE:
                assert rb.pos == w.field.depot, (n, r, method, u)


# --- 欠陥B：実条件 C1–C4×(overhead/vsp) でも IDLE は depot のみ（run_exp004 と同経路）---
def test_no_idle_off_depot_real_conditions():
    setup = load_setup("exp004")
    trainings = load_training_specs("exp004")
    conds = expand_by_training(setup, trainings, setup.trainings)
    for cond in conds:                                   # C1..C4 × overhead/vsp
        w = runner.build_world(cond, setup, u=0.0, seed=0)
        for _ in _run_to(w, setup, "predictive_oracle", 3000, dt=setup.rt.dt):
            for rb in w.robots:
                if rb.phase is R.IDLE:
                    assert rb.pos == w.field.depot, (cond.name, cond.training.name)


# --- 欠陥A の挙動：R=N の予測型は遠端も待たせない（1箱あたり待ちが反応型より激減＝飢餓なし）---
@pytest.mark.parametrize("method", _VARIANTS)
def test_u0_no_distance_starvation_vs_fifo(method):
    ph = _phys()
    m = runner.run_condition(_cond(n=4, r=4), ph, get_policy(method),
                             dt=0.5, max_time=1e9, u=0.0, seed=0)
    f = runner.run_condition(_cond(n=4, r=4), ph, get_policy("fifo"),
                             dt=0.5, max_time=1e9, u=0.0, seed=0)
    assert m.mean_wait_s < f.mean_wait_s                 # 予測の先回りで1箱待ちが激減
    assert m.mean_wait_s < ph.robot.exchange_time        # ほぼ待たない＝遠端飢餓が無い（旧実装は距離で発散）


# --- 単一規則の安定性：u=0・R≥N ではコミットが満杯まで不変（再割当 churn ゼロ）---
def test_no_reassignment_churn_at_u0_RgeN():
    w = runner.build_world(_cond(n=6, r=6), _phys(), u=0.0, seed=0)
    prev: dict[int, int | None] = {}
    for _ in _run_to(w, _phys(), "predictive_oracle", 3000):
        for rid, rb in enumerate(w.robots):
            cur = rb.serving if rb.phase is R.TO_PICKUP else None
            if cur is not None and prev.get(rid) is not None and prev[rid] != cur:
                pytest.fail(f"robot {rid} reassigned {prev[rid]}->{cur} (churn at u=0 R>=N)")
            prev[rid] = cur


# --- 欠陥B の機構：need を失った「畑の中」のロボは IDLE 据置でなく RETURNING で帰す ---
def test_dispatch_routes_needless_midfield_robot_to_returning():
    """畑の中で picker を追走中(TO_PICKUP)のロボが、担当が DONE になり need が消えたとき、
    その場 IDLE（＝欠陥B）でなく RETURNING（depot へ空帰還）になる。pass3 の core を直接検証。"""
    w = runner.build_world(_cond(n=1, r=1), _phys(), u=0.0, seed=0)
    r = w.robots[0]
    r.pos, r.phase, r.serving = w.pickers[0].pos, R.TO_PICKUP, 0   # 畑の中で追走中
    assert r.pos != w.field.depot                                 # 前提：depot ではない地点
    w.pickers[0].phase = P.DONE                                   # 担当が完了＝need が消える
    get_policy("predictive_oracle").dispatch(w, _phys(), 100.0)
    assert r.serving is None and r.phase is R.RETURNING           # その場 IDLE でなく帰還


# --- 欠陥B の完了：RETURNING のロボは depot へ帰着し IDLE になる（取り残されない）---
def test_return_home_brings_robot_to_depot_idle():
    """RETURNING のロボを step_robot で進めると depot へ snap して IDLE になり、空走を計上する。"""
    w = runner.build_world(_cond(n=1, r=1), _phys(), u=0.0, seed=0)
    r = w.robots[0]
    r.pos, r.phase, r.serving = w.pickers[0].pos, R.RETURNING, None
    assert r.pos != w.field.depot
    for _ in range(10000):
        agents.step_robot(w, 0, _phys(), 0.5)
        if r.phase is R.IDLE:
            break
    assert r.phase is R.IDLE and r.pos == w.field.depot           # depot へ帰着し IDLE
    assert r.travel_empty_m > 0.0                                 # 空走(deadhead)として計上
