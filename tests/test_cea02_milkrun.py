"""cea02（複数箱の巡回集荷）: 幾何の横断、巡回の不変量、κ=1 の回帰、設計式、設定、要件 A〜E、動かして確かめる 3 つ。

計画は CEA/experiments/projects/02-milkrun/plan.md。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain import geometry, theory
from src.domain.models.field import Field
from src.experiment.kappa_sweep import KappaRun, with_kappa
from src.experiment.records import check_columns
from src.sim_rt import engine
from src.sim_rt.clock import Clock
from src.sim_rt.policy import Fifo, Nearest, PredictiveAdaptive, PredictiveAdaptiveReject
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, World
from src.sim_rt.transport_choice import robot_service_time, takes_full_next
from tests._world import CONDITIONS, SPEC
from tests.make_cea02_golden import golden_cases, run_case

GOLDEN = Path(__file__).resolve().parent / "data" / "cea02_golden.json"
EXP = "cea02_milkrun"


# ===== 幾何（cross_rows の引数） =====
def test_same_lane_unchanged_by_cross_rows():
    a, b = (1.0, 10.0), (1.5, 50.0)
    assert (geometry.field_distance(a, b, 100.0, 4.0)
            == geometry.field_distance(a, b, 100.0, 4.0, cross_rows=True))


def test_cross_rows_never_longer_than_detour_and_strictly_shorter_mid_field():
    a, b = (2.0, 50.0), (30.0, 50.0)                       # 100×100・中央の別畝（設計書 §1.3 の数値例）
    detour = geometry.field_distance(a, b, 100.0, 4.0)
    direct = geometry.field_distance(a, b, 100.0, 4.0, cross_rows=True)
    assert direct == pytest.approx(28.0) and detour == pytest.approx(128.0)
    assert direct < detour
    edge = ((2.0, 0.0), (30.0, 0.0))                        # 畝端では一致
    assert (geometry.field_distance(*edge, 100.0, 4.0)
            == geometry.field_distance(*edge, 100.0, 4.0, cross_rows=True))


def test_field_path_cross_rows_is_an_l_shape():
    path = geometry.field_path((2.0, 50.0), (30.0, 60.0), 100.0, 4.0, cross_rows=True)
    assert path == ((2.0, 50.0), (2.0, 60.0), (30.0, 60.0))


def test_avg_hop_distance():
    f = Field(W=100.0, H=100.0)
    assert geometry.avg_hop_distance(f, cross_rows=True) == pytest.approx(200.0 / 3)    # 横切る: W/3 + H/3
    assert geometry.avg_hop_distance(f) == pytest.approx(100.0)                         # 枕地を回る: W/3 + 2H/3


# ===== 設計式 =====
def test_t_tour_reduces_to_t_cycle_and_mu_increases_with_kappa():
    c = CONDITIONS["C2"]
    assert theory.t_tour(c, SPEC, 1) == pytest.approx(theory.t_cycle(c, SPEC))
    assert theory.mu_per_r_tour(c, SPEC, 1) == pytest.approx(theory.mu_per_r(c, SPEC))
    mus = [theory.mu_per_r_tour(c, SPEC, k) for k in (1, 2, 3, 5)]
    assert mus == sorted(mus) and mus[0] < mus[-1]
    assert theory.rho_tour(c, SPEC, 3) < theory.rho_tour(c, SPEC, 1)


# ===== 巡回の不変量（World 手組み） =====
def _phys(kappa: int, speed: float = 10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=0.0, unload_time=0.0, pickup_radius=0.0,
                              overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _waiting_world(n_pickers: int, kappa_unused: int = 0) -> World:
    """満杯で待つ作業者 n 人（担当果房なし＝交換後に DONE）と depot のロボ 1 台。"""
    pickers = tuple(PickerRT(pos=(0.0, 20.0 * (i + 1)), seq=(), crate_kg=10.0, phase=P.WAITING)
                    for i in range(n_pickers))
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers,
              robots=(RobotRT(pos=(0.0, 0.0)),))
    for i, p in enumerate(pickers):
        w.requests.append(Request(i, p.pos))
    return w


@pytest.mark.parametrize("kappa,n,expect_tours", [(1, 3, 3), (2, 3, 2), (3, 3, 1), (5, 3, 1)])
def test_milkrun_bin_never_exceeds_kappa_and_mass_is_conserved(kappa, n, expect_tours):
    w = _waiting_world(n)
    phys = _phys(kappa)
    max_bin = 0
    c = Clock(dt=0.5)
    policy = Nearest()
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, policy, c.t, c.dt)
        c.tick()
        max_bin = max(max_bin, w.robots[0].bin_count)
    assert engine.done(w)
    assert max_bin <= kappa
    assert w.delivered_kg == pytest.approx(10.0 * n)
    assert w.robots[0].n_tours == expect_tours
    assert w.robots[0].n_served == n


def test_at_pickup_falls_back_to_depot_when_nothing_pending():
    """ビンに空きがあっても保留が無ければ、交換後に depot へ向かう（畑に取り残さない）。"""
    w = _waiting_world(1)
    phys = _phys(kappa=3)
    c = Clock(dt=0.5)
    seen_at_pickup = False
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Fifo(), c.t, c.dt)
        c.tick()
        seen_at_pickup |= w.robots[0].phase is R.AT_PICKUP
    assert engine.done(w) and w.robots[0].phase is R.IDLE
    assert w.robots[0].n_tours == 1


def test_predictive_policy_sends_loaded_free_robot_to_depot():
    """予測型で need が無い余剰ロボは、積荷があれば RETURNING でなく TO_DEPOT へ。"""
    w = _waiting_world(1)
    phys = _phys(kappa=3)
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, PredictiveAdaptive(), c.t, c.dt)
        c.tick()
    assert engine.done(w) and w.delivered_kg == pytest.approx(10.0)


# ===== 見積りの方式（legacy・rollout） =====
def _phys_gate(kappa: int, estimate: str):
    ph = _phys(kappa)
    ph.dispatch = SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate=estimate)
    return ph


def test_gate_legacy_is_default_and_unchanged():
    """dispatch に gate_estimate が無い（旧テストの物理）/legacy は従来式に落ちる。"""
    w = _waiting_world(4)
    legacy = robot_service_time(w, _phys_gate(1, "legacy"), pid=3)
    assert robot_service_time(w, _phys(1), pid=3) == legacy


def test_gate_rollout_uses_actual_positions_and_bin():
    """先読み: 先行する箱の実位置で時刻を積み、κ が大きいほど depot 往復が減って短くなる。"""
    w = _waiting_world(4)                                  # 箱は y=20,40,60,80・ロボは depot (0,0)・v=10
    t1 = robot_service_time(w, _phys_gate(1, "rollout"), pid=3)
    t3 = robot_service_time(w, _phys_gate(3, "rollout"), pid=3)
    # κ=1: 20→depot, 40→depot, 60→depot（各往復）, そのあと 80 へ = (40+80+120)/10 + 80/10 = 32 s
    assert t1 == pytest.approx(32.0)
    # κ=3: 20→40→60（ホップ 20+20）で満杯 → depot（60）→ 80 へ = (20+20+20+60)/10 + 80/10 = 20 s
    assert t3 == pytest.approx(20.0)
    assert t3 < t1


# ===== 設定を書かない時の一致（golden） =====
@pytest.mark.parametrize("case", golden_cases(), ids=lambda c: "/".join(c))
def test_kappa1_matches_golden(case):
    """bin_capacity=1・robot_cross_rows=False（既定）で、01 の土台（fix/cea01-base）の結果と Metrics 全列が厳密一致。"""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    got, want = run_case(*case), golden["/".join(case)]
    assert got["n_tours"] == got["n_tours_1"] == got["n_exchanges"]   # 02・03 で足した列。κ=1 では 1 巡回 1 箱
    assert (got["n_tours_2"], got["n_tours_3p"], got["n_next_full"], got["n_next_early"],
            got["n_next_depot"], got["waiting_at_next"], got["due_at_next"]) == (0, 0, 0, 0, 0, 0.0, 0.0)
    assert {k: got[k] for k in want} == want               # 基準（01 の土台）にある列は、全部同じ値


# ===== 設定 =====
def test_setup_matches_cea01_physics_except_the_cea02_items():
    """物理は 01 と同じ。違うのは、拠点で降ろす時間（1 箱 10 s）・見積り（先読み）・配車の順（満杯になった順）・
    満杯前の人へロボットを出す決まり（cea15。見込んだ場所へ、ロボットの今の場所から）だけ。"""
    s, ref = load_setup(EXP), load_setup("cea01_crew_size", variant="A")
    assert isinstance(s, Cea02Setup)
    for part in ("picker", "crate", "breaks"):
        assert getattr(s, part) == getattr(ref, part)
    skip = {"bin_capacity", "unload_time", "unload_time_per_crate"}
    assert s.robot.model_dump(exclude=skip) == ref.robot.model_dump(exclude=skip)
    assert (s.robot.unload_time, s.robot.unload_time_per_crate) == (0.0, 10.0)       # κ=1 で 01 と同じ 10 s
    assert ref.robot.unload_time + ref.robot.unload_time_per_crate == 10.0
    assert (s.dispatch.gate_estimate, s.dispatch.full_order, s.dispatch.early) == ("rollout", "fifo", "path")
    assert (ref.dispatch.gate_estimate, ref.dispatch.full_order, ref.dispatch.early) == ("legacy", "pid", "legacy")   # 既定＝01 の動き
    assert s.u_levels == ref.u_levels == [0.1] and s.rt == ref.rt                    # ばらつき・反復は 01 と同じ
    assert s.harvest_modes == ["adjacent"] and s.trainings == ["overhead", "vsp"]
    assert s.robot.bin_capacity == 1 and s.kappa.levels == [1, 2, 3, 5, 10]


def test_training_flag_only_overhead_crosses_rows():
    tr = load_training_specs(EXP)
    assert tr["overhead"].robot_cross_rows is True and tr["vsp"].robot_cross_rows is False
    assert set(tr) == {"overhead", "vsp"}                                           # 横切れない棚は 03 で回す
    assert all(t.robot_cross_rows is False for t in load_training_specs("cea01_crew_size").values())


def test_with_kappa_overrides_only_bin_capacity():
    s = load_setup(EXP)
    k = with_kappa(s, 3)
    assert k.robot.bin_capacity == 3 and s.robot.bin_capacity == 1
    assert (k.robot.model_dump(exclude={"bin_capacity"})
            == s.robot.model_dump(exclude={"bin_capacity"}))


def test_report_columns_exist_in_records():
    report = load_report(EXP, KappaReportSpec)
    from src.analysis.kappa import KappaCellAgg
    check_columns({"runs": (report.columns.runs, KappaRun),
                   "cells": (report.columns.cells, KappaCellAgg)})
    assert report.regression is None and report.columns.regression == []           # 会議版とは突き合わせない


# ===== 要件 (B): 棚の下は人もロボットも横切る =====
def test_open_lanes_are_direct_for_people_and_robots():
    from src.domain.geometry import LanePitch, vehicle_lanes
    lp, h = LanePitch(4.0, "open"), 100.0
    a, b = (2.0, 30.0), (14.0, 70.0)                                               # 3 畝離れた 2 点
    assert geometry.field_distance(a, b, h, lp) == pytest.approx(52.0)             # 縦 40 + 横 12（枕地を回らない）
    assert geometry.field_path(a, b, h, lp) == (a, (2.0, 70.0), b)
    assert vehicle_lanes(lp) is lp                                                 # ロボットも同じ道
    # 横切れない棚（row）は近い枕地を回る: 下へ 30 + 横へ 12 + 上へ 70 = 112
    assert geometry.field_distance(a, b, h, LanePitch(4.0, "row")) == pytest.approx(30.0 + 12.0 + 70.0)


def test_trellis_decides_the_lanes():
    from dataclasses import replace
    from src.domain.condition import Condition
    from src.domain.training import lane_pitch_of
    tr = load_training_specs(EXP)
    mk = lambda name, spec: Condition(name="t", scale="t", field=Field(30.0, 40.0), N=2, R=1, training=spec)
    assert lane_pitch_of(mk("overhead", tr["overhead"])).kind == "open"
    assert lane_pitch_of(mk("vsp", tr["vsp"])).kind == "aisle"
    closed = replace(tr["overhead"], robot_cross_rows=False)
    assert lane_pitch_of(mk("overhead", closed)).kind == "row"                     # 既定（01 の棚）
    with pytest.raises(ValueError):
        lane_pitch_of(mk("vsp", replace(tr["vsp"], robot_cross_rows=True)))


# ===== 要件 (C): 見積りは実際の位置から =====
def _phys_c(kappa: int, speed: float = 10.0):
    ph = _phys(kappa, speed)
    ph.dispatch = SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order="fifo")
    return ph


def test_rollout_takes_a_nearby_robot_with_room_from_where_it_is():
    """荷台に空きを残して近くにいるロボット（AT_PICKUP）は、今の場所から来ると見る（拠点へ戻ってからではない）。"""
    w = _waiting_world(1)                                  # 作業者 0 は (0, 20) で満杯。v = 10
    r = w.robots[0]
    r.pos, r.phase, r.bin_count, r.carrying_kg = (0.0, 30.0), R.AT_PICKUP, 1, 10.0   # 10 m 先・荷台 1/3
    assert takes_full_next(w, r)
    assert robot_service_time(w, _phys_c(3), pid=0) == pytest.approx(10.0 / 10.0)  # 10 m ÷ 10 m/s（交換 0 s）
    r.phase = R.TO_DEPOT                                   # 拠点へ向かっている。荷台に空きがあるので、今の場所から来る（cea15 F11）
    assert not takes_full_next(w, r) and takes_full_next(w, r, 3)
    assert robot_service_time(w, _phys_c(3), pid=0) == pytest.approx(10.0 / 10.0)
    r.bin_count, r.carrying_kg = 3, 30.0                   # 満載で拠点へ向かっている → 拠点で降ろしてから来る
    assert not takes_full_next(w, r, 3)
    assert robot_service_time(w, _phys_c(3), pid=0) == pytest.approx(30.0 / 10.0 + 20.0 / 10.0)


def test_rollout_counts_only_crates_that_filled_earlier():
    """先読みは、自分より先に満杯になった箱だけを前に数える。"""
    w = _waiting_world(4)                                  # 満杯の順は 0, 1, 2, 3（y = 20, 40, 60, 80）
    first = robot_service_time(w, _phys_c(1), pid=0)       # 自分が最初 → 拠点から 20 m
    assert first == pytest.approx(20.0 / 10.0)
    second = robot_service_time(w, _phys_c(1), pid=1)      # 0 番を拾って拠点へ戻り、40 m 先へ
    assert second == pytest.approx((20.0 + 20.0) / 10.0 + 40.0 / 10.0)


def _early_world() -> World:
    """M（0 番）は (0, 20) で満杯。T（1 番）は (0, 30) で摘んでいて、あと 1 s で満杯（出る期限は過ぎている）。
    ロボット 0 は T へ早出し中で (0, 25)。ロボット 1 は拠点で待つ。速さ 10 m/s・交換 0 s。"""
    m = PickerRT(pos=(0.0, 20.0), seq=(), crate_kg=10.0, phase=P.WAITING)
    t = PickerRT(pos=(0.0, 30.0), seq=(), crate_kg=9.9, phase=P.PICKING)
    early = RobotRT(pos=(0.0, 25.0), phase=R.TO_PICKUP, serving=1)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(m, t),
              robots=(early, RobotRT(pos=(0.0, 0.0))))
    w.requests.append(Request(0, m.pos))
    return w


def test_rollout_follows_the_dispatch_for_a_robot_sent_out_early():
    """満杯前の人へ向かうロボットは、配車が付け替える時だけ「今の場所から来る」と見る。"""
    phys, pol = _phys_c(3), PredictiveAdaptiveReject()
    w = _early_world()                                     # 2 台とも動かせる → T は上位に残り、早出しは続く
    eta = robot_service_time(w, phys, 0, pol.gate_view(w, phys, 0.0))
    assert eta == pytest.approx(20.0 / 10.0)               # 来るのは拠点のロボット（5 m 先の早出しではない）
    pol.dispatch(w, phys, 0.0)
    assert (w.robots[0].serving, w.robots[1].serving) == (1, 0)     # 配車も同じ
    w = _early_world()                                     # もう 1 台が満載で運んでいる → 動かせるのは 1 台
    busy = w.robots[1]
    busy.pos, busy.phase, busy.bin_count, busy.carrying_kg = (0.0, 90.0), R.TO_DEPOT, 3, 30.0   # cea15 F11: 満載（積載 3 箱）
    eta = robot_service_time(w, phys, 0, pol.gate_view(w, phys, 0.0))
    assert eta == pytest.approx(5.0 / 10.0)                # 早出しのロボットが 5 m 先から来る
    pol.dispatch(w, phys, 0.0)
    assert w.robots[0].serving == 0                        # 配車も、満杯の M へ付け替える


# ===== 要件 (D): 配車は満杯になった順。満杯の人へ向かうロボットは付け替えない =====
def test_fifo_serves_in_fill_order_and_keeps_the_commitment():
    w = _waiting_world(3)
    w.requests = [Request(2, w.pickers[2].pos), Request(0, w.pickers[0].pos), Request(1, w.pickers[1].pos)]
    phys = _phys_c(1)
    pol = PredictiveAdaptive()
    pol.dispatch(w, phys, 0.0)
    assert w.robots[0].serving == 2                        # 番号の小さい 0 ではなく、先に満杯になった 2 へ
    # 並びを入れ替えて 2 を上位（1 台なので先頭 1 人）から外しても、満杯の人へ向かうロボットは付け替えない
    w.requests = [Request(i, w.pickers[i].pos) for i in (0, 1, 2)]
    pol.dispatch(w, phys, 0.5)
    assert w.robots[0].serving == 2 and w.robots[0].phase is R.TO_PICKUP
    old = _phys(1)                                         # 既定（pid）は番号の小さい順＝01 の動き
    w2 = _waiting_world(3)
    w2.requests = [Request(2, w2.pickers[2].pos), Request(0, w2.pickers[0].pos), Request(1, w2.pickers[1].pos)]
    PredictiveAdaptive().dispatch(w2, old, 0.0)
    assert w2.robots[0].serving == 0


# ===== 要件 (A): 交換が済むまで次の相手を待つ。配車が見る前に拠点へ向かわない =====
def test_robot_with_room_waits_for_the_next_need_until_the_exchange_ends():
    w = _waiting_world(1)
    w.requests.clear()
    w.pickers[0].phase = P.DONE                            # 回る相手がいない
    r = w.robots[0]
    r.pos, r.phase, r.bin_count, r.carrying_kg, r.busy_s = (0.0, 20.0), R.AT_PICKUP, 1, 10.0, 5.0
    PredictiveAdaptive().dispatch(w, _phys_c(3), 0.0)
    assert r.phase is R.AT_PICKUP and r.serving is None    # 交換の途中は、その場で待つ
    r.busy_s = 0.0
    PredictiveAdaptive().dispatch(w, _phys_c(3), 0.5)
    assert r.phase is R.TO_DEPOT                           # 交換が済んで相手がいなければ、積んでいる分で拠点へ


def test_robot_is_offered_to_dispatch_before_it_leaves_for_the_depot():
    """交換が刻みの途中で済んでも（交換 0 s・着くのが刻みの途中）、次の配車が見る前に拠点へ向かわない。"""
    w = _waiting_world(2)                                  # (0, 20) と (0, 40) で満杯の 2 人
    phys = _phys(2, speed=6.0)                             # 1 刻み 3 m。20 m 先へは 7 刻み目の途中で着く
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Nearest(), c.t, c.dt)
        c.tick()
    assert w.robots[0].n_served == 2 and w.robots[0].n_tours == 1   # 2 人目に寄ってから拠点へ


# ===== 要件 (E): 拠点で降ろす時間は 1 箱ごと =====
@pytest.mark.parametrize("kappa", [1, 3])
def test_unload_takes_time_per_crate(kappa):
    w = _waiting_world(kappa)
    phys = _phys(kappa)
    phys.robot.unload_time, phys.robot.unload_time_per_crate = 0.0, 10.0
    c, busy_at_depot = Clock(dt=0.5), 0.0
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Nearest(), c.t, c.dt)
        c.tick()
        r = w.robots[0]
        if r.phase is R.IDLE and r.busy_s > 0.0:
            busy_at_depot += c.dt
    assert w.robots[0].n_tours == 1
    assert busy_at_depot == pytest.approx(10.0 * kappa, abs=0.5)                    # κ 箱 × 10 s


# ===== 動かして確かめる 1: 刻みの収束（κ > 1） =====
def _real(u: float, kappa: int, exp: str = EXP):
    from src.experiment.kappa_sweep import tree_setup
    s = load_setup(exp)
    return tree_setup(s, "adjacent", s.base_speed, u, kappa)


def _run_real(training: str, method: str, kappa: int, dt: float, n: int = 4, r: int = 1, probe=None,
              exp: str = EXP, field: Field | None = None):
    from src.domain.condition import Condition
    from src.sim_rt import runner
    from src.sim_rt.events import CrateEventRecorder
    from src.sim_rt.metrics import metrics
    from src.sim_rt.policy import get_policy
    phys = _real(0.1, kappa, exp)
    cond = Condition(name="t", scale="t", field=field or Field(W=30.0, H=40.0), N=n, R=r,
                     training=load_training_specs(exp)[training])
    w = runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", ["predictive_adaptive", "predictive_adaptive_reject"])
def test_dt05_matches_dt005_with_tours(training, method):
    _, a = _run_real(training, method, 3, 0.5)
    _, b = _run_real(training, method, 3, 0.05)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    # 平均の待ちは 0.5 s 以内、または 2% 以内。予測型は、出る期限が刻みより近い 2 人の間でロボットの行き先が
    # 入れ替わることがあり（01 から変えていない決まり）、入れ替わりが 1 回違うと 0.5 s を少し超える（計画 §6.24）
    assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 2: 足し算との一致（2 人を 1 巡回で回る） =====
def test_one_tour_of_two_crates_matches_the_sum():
    """拠点 → 20 m 先の人 → 40 m 先の人 → 拠点。0.5 m/s・交換 10 s・1 箱 10 s で降ろす。

    足し算: 走る (20 + 20 + 40) ÷ 0.5 = 160 s、交換 2 × 10 = 20 s、降ろす 2 × 10 = 20 s → 200 s。
    """
    w = _waiting_world(2)                                  # (0, 20) と (0, 40) で満杯の 2 人
    phys = _phys(2, speed=0.5)
    phys.robot.exchange_time, phys.robot.unload_time, phys.robot.unload_time_per_crate = 10.0, 0.0, 10.0
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Nearest(), c.t, c.dt)
        c.tick()
    assert w.robots[0].n_tours == 1 and w.robots[0].n_served == 2
    assert 200.0 - 1e-6 <= c.t <= 200.0 + 0.5 + 1e-6       # 終わりは tick の終わり（最大 0.5 s）


# ===== 動かして確かめる 3: 毎 tick の見張り（κ = 3） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_no_impossible_moves_with_tours(training, monkeypatch):
    import math
    from src.sim_rt import agents
    rw = 30.0 / math.floor(30.0 / load_training_specs(EXP)[training].row_spacing)
    h, vsp, bad, prev, n_ex = 40.0, training == "vsp", [], [], [0]
    orig = agents._pickup

    def pickup(w, rid, phys, budget):
        r = w.robots[rid]
        pid, before = r.serving, r.n_served
        used = orig(w, rid, phys, budget)
        if r.n_served > before:
            n_ex[0] += 1
            p = w.pickers[pid]
            if vsp and 0 < p.pos[1] < h and round(r.pos[0] / rw) != round(p.pos[0] / rw):
                bad.append(f"樹冠越しの受け渡し {r.pos} {p.pos}")
        return used

    monkeypatch.setattr(agents, "_pickup", pickup)

    def probe(w):
        now = [p.pos for p in w.pickers]
        for a, b in zip(prev, now):
            if vsp and 0 < a[1] < h and 0 < b[1] < h and math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5):
                bad.append(f"人が畝の途中で樹冠を越えた {a} {b}")
        prev[:] = now
        for r in w.robots:
            if r.bin_count > 3:
                bad.append(f"荷台が κ を超えた {r.bin_count}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")

    w, m = _run_real(training, "predictive_adaptive_reject", 3, 0.5, probe=probe)
    assert bad == [] and n_ex[0] > 0
    assert m.n_crates_eff == m.total_crates                                         # 箱の記録の件数 = 箱数
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))    # 届いた量 = 手放した量
    assert sum(r.n_tours for r in w.robots) < sum(r.n_served for r in w.robots)     # 2 箱以上の巡回がある
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
