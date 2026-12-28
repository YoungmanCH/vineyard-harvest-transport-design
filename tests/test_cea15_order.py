"""cea15 F14（15-5: 配車の順の決まり。満杯になった順・近い順・待ちを見た順）の確かめ。

設定の検査、配車（先に出す配車・置き運用）の当て方、自分で運ぶかの見積り、足し算との一致、刻みの一致、毎 tick の見張り。
計画は CEA/experiments/projects/15-sim-fixes/F14-dispatch-order.md。期待値は計画書 §6.6 の手計算。
手組みの世界は x = 0 の 1 本の線の上（距離は y の差。拠点は (0, 0)）。ロボットは 10 m/s、箱は 10 kg。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.config.loader import load_setup, load_training_specs
from src.config.schema import DispatchParams
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import GroundOldest, PredictiveAdaptive, get_policy
from src.sim_rt.state import GroundCrate, P, R, PickerRT, Request, RobotRT, World
from src.sim_rt.transport_choice import _rollout_service_time, best_pair

EXP07 = "cea07_crate_buffer"
ORDERS = ("fifo", "nearest", "wait_aware")
HIST, GATE, GROUND = "predictive_adaptive", "predictive_adaptive_reject", "ground_oldest"


def _phys(order: str, kappa: int):
    """交換 0 s・降ろす 1 箱 10 s・積む 1 箱 10 s・手前で止まる距離 0・重み 1.0。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=10.0, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=56.25, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order=order, early="path"),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _world(pickers: tuple[PickerRT, ...], robots: tuple[RobotRT, ...]) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers, robots=robots)


def _two_robots() -> tuple[RobotRT, RobotRT]:
    """0 番は拠点で待機。1 番は (0, 50) で、1 箱積んで次の相手を待っている（荷台に空きがある）。"""
    return (RobotRT(pos=(0.0, 0.0)),
            RobotRT(pos=(0.0, 50.0), phase=R.AT_PICKUP, bin_count=1, carrying_kg=10.0, ready=False))


def _three_waiting() -> World:
    """満杯で待つ 3 人。0 番 (0, 90) は 30 s、1 番 (0, 45) は 2 s、2 番 (0, 8) は 1 s 待っている（満杯になった順）。"""
    ps = tuple(PickerRT(pos=(0.0, y), seq=(), crate_kg=10.0, phase=P.WAITING, cur_wait_s=wait)
               for y, wait in ((90.0, 30.0), (45.0, 2.0), (8.0, 1.0)))
    w = _world(ps, _two_robots())
    w.requests.extend(Request(i, p.pos) for i, p in enumerate(ps))
    return w


# ===== 設定の検査（(s1)(s2)） =====
@pytest.mark.parametrize("order", ORDERS)
def test_path_accepts_the_three_orders(order):
    assert DispatchParams(wait_aware_dwell_weight=1.0, full_order=order, early="path").full_order == order


@pytest.mark.parametrize("order", ["nearest", "wait_aware"])
def test_new_orders_need_path(order):
    with pytest.raises(ValueError, match="early: path と一緒に使う"):
        DispatchParams(wait_aware_dwell_weight=1.0, full_order=order)                 # early の既定は legacy


def test_path_still_rejects_pid():
    with pytest.raises(ValueError, match="full_order: fifo"):
        DispatchParams(wait_aware_dwell_weight=1.0, early="path")                     # full_order の既定は pid


def test_best_pair_breaks_ties_by_item_then_robot():
    assert best_pair(2, 2, lambda k, j: 1.0) == (0, 0)
    assert best_pair(2, 2, lambda k, j: 0.0 if (k, j) == (1, 0) else 1.0) == (1, 0)
    assert best_pair(2, 2, lambda k, j: 0.0 if k == 1 else 1.0) == (1, 0)             # 同じ値なら、番号の小さいロボット


# ===== 先に出す配車: 満杯で待つ人の当て方（計画 §6.6.1） =====
@pytest.mark.parametrize("order,serving", [("fifo", [1, 0]), ("nearest", [2, 1]), ("wait_aware", [2, 0])])
def test_history_pairs_waiting_pickers_by_the_order(order, serving):
    w = _three_waiting()
    PredictiveAdaptive().dispatch(w, _phys(order, 3), 0.0)
    assert [r.serving for r in w.robots] == serving
    assert all(r.phase is R.TO_PICKUP and r.goal is None and r.n_recalled == 0 for r in w.robots)


# ===== 自分で運ぶかの見積り: 配車と同じ順でたどる（計画 §6.6.2） =====
@pytest.mark.parametrize("order,want", [("fifo", (4.0, 4.5, 12.2)), ("nearest", (5.0, 0.5, 0.8)),
                                        ("wait_aware", (4.0, 4.5, 0.8))])
def test_estimate_follows_the_order(order, want):
    w, phys = _three_waiting(), _phys(order, 3)
    got = tuple(_rollout_service_time(w, phys, pid, ([0, 1], {})) for pid in range(3))
    assert got == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("order,want", [("fifo", (9.0, 13.5, 17.2)), ("nearest", (9.0, 4.5, 0.8)),
                                        ("wait_aware", (9.0, 13.5, 17.2))])
def test_estimate_picks_by_the_order_among_those_left(order, want):
    """ロボットは拠点の 1 台だけ。後の段（空いたロボットに、残りの 2 人から選ぶ）を通る（計画 §6.6.2 の後半）。"""
    w, phys = _three_waiting(), _phys(order, 3)
    w.robots = (RobotRT(pos=(0.0, 0.0)),)
    got = tuple(_rollout_service_time(w, phys, pid, ([0], {})) for pid in range(3))
    assert got == pytest.approx(want, abs=1e-9)


# ===== 置き運用: 畝の箱の当て方（計画 §6.6.3） =====
def _three_crates() -> tuple[World, list[GroundCrate]]:
    """畝の箱 3 つ。0 番 (0, 90) は時刻 0、1 番 (0, 45) は 28、2 番 (0, 8) は 29 に置かれた。配車は時刻 30。"""
    cs = [GroundCrate(0, 0, (0.0, 90.0), 10.0, 0.0), GroundCrate(1, 0, (0.0, 45.0), 10.0, 28.0),
          GroundCrate(2, 0, (0.0, 8.0), 10.0, 29.0)]
    w = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), _two_robots())
    w.ground, w.n_dropped = list(cs), 3
    return w, cs


@pytest.mark.parametrize("order,target", [("fifo", [1, 0]), ("nearest", [2, 1]), ("wait_aware", [2, 0])])
def test_ground_pairs_crates_by_the_order(order, target):
    w, cs = _three_crates()
    GroundOldest().dispatch(w, _phys(order, 3), 30.0)
    assert [r.target.cid for r in w.robots] == target
    assert all(r.phase is R.TO_PICKUP for r in w.robots)


# ===== 近い順は、組でいちばん近い所から決める（ロボットの番号順に取るのではない。計画 §6.6.5） =====
def test_nearest_takes_the_closest_pair_first():
    ps = tuple(PickerRT(pos=(0.0, y), seq=(), crate_kg=10.0, phase=P.WAITING, cur_wait_s=wait)
               for y, wait in ((90.0, 30.0), (45.0, 2.0)))
    w = _world(ps, _two_robots())
    w.requests.extend(Request(i, p.pos) for i, p in enumerate(ps))
    PredictiveAdaptive().dispatch(w, _phys("nearest", 3), 0.0)
    assert [r.serving for r in w.robots] == [0, 1]                        # 0 番のロボットは、近い 1 番の人を取らない
    g, cs = _three_crates()
    g.ground = cs[:2]
    GroundOldest().dispatch(g, _phys("nearest", 3), 30.0)
    assert [r.target.cid for r in g.robots] == [0, 1]


# ===== 見積りの新しい枝: 交換の秒・満載で拠点へ戻る・積み降ろしの残り・ロボット無し・要求の無い人（計画 §6.6.6） =====
def test_estimate_counts_exchange_unloading_and_the_robots_remaining_work():
    w, phys = _three_waiting(), _phys("nearest", 1)
    phys.robot.exchange_time = 10.0
    w.robots[1].bin_count, w.robots[1].carrying_kg, w.robots[1].busy_s = 0, 0.0, 2.0
    got = tuple(_rollout_service_time(w, phys, pid, ([0, 1], {})) for pid in range(3))
    assert got == pytest.approx((40.6, 12.5, 10.8), abs=1e-9)


def test_estimate_without_robots_and_for_one_with_no_request():
    w, phys = _three_waiting(), _phys("nearest", 3)
    w.requests = [q for q in w.requests if q.pid != 2]                    # 2 番の人の要求が無くても、最後に足して数える
    assert _rollout_service_time(w, phys, 2, ([0, 1], {})) == pytest.approx(0.8, abs=1e-9)
    none = _world(w.pickers, ())
    none.requests = list(w.requests)
    assert _rollout_service_time(none, phys, 0, ([], {})) == math.inf


# ===== 動かして確かめる: 足し算との一致（置き運用・1 台・積載 1 箱。計画 §6.6.4） =====
@pytest.mark.parametrize("order,log", [
    ("fifo", [(0, -30.0, 9.0, 28.0), (1, 0.0, 40.0, 52.0)]),
    ("nearest", [(1, 0.0, 2.0, 14.0), (0, -30.0, 33.0, 52.0)]),
    ("wait_aware", [(0, -30.0, 9.0, 28.0), (1, 0.0, 40.0, 52.0)])])
def test_ground_collects_in_the_order_and_matches_the_sum(order, log):
    """畝の箱 2 つ（0 番は (0, 90) に 30 s 前から、1 番は (0, 20) に今）を、拠点の 1 台が 1 箱ずつ運ぶ。"""
    r = RobotRT(pos=(0.0, 0.0))
    w, phys = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), (r,)), _phys(order, 1)
    w.ground = [GroundCrate(0, 0, (0.0, 90.0), 10.0, -30.0), GroundCrate(1, 0, (0.0, 20.0), 10.0, 0.0)]
    w.n_dropped = 2
    c, pol = Clock(dt=0.5), GroundOldest()
    while not engine.done(w) and c.t < 1e4:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    assert c.t == 62.0                                                    # 順によらず、走る距離の合計は同じ
    assert len(w.crate_log) == 2
    for got, want in zip(w.crate_log, log):
        assert got == pytest.approx(want, abs=1e-9)
    assert (r.n_served, r.n_tours, r.bin_count, w.delivered_kg) == (2, 2, 0, 20.0)


# ===== 動かして確かめる: 小さな圃場（30 × 40 m・8 人・1 台・積載 2 箱・u = 0.1・種 0） =====
# 台数を足りなくして、満杯で待つ人・畝の箱が 2 つ以上残る場面を作る（4 人・積載 5 箱では、順が効く場面が起きなかった）。
SMALL_KAPPA = 2


def _run_small(training: str, method: str, order: str, dt: float, probe=None):
    s = tree_setup(load_setup(EXP07), "adjacent", 0.5, 0.1, SMALL_KAPPA)
    s = s.model_copy(update={"dispatch": s.dispatch.model_copy(update={"full_order": order})})
    cond = Condition(name="t", scale="t", field=Field(30.0, 40.0), N=8, R=1,
                     training=load_training_specs(EXP07)[training])
    w = runner.build_world(cond, s, u=0.1, seed=0, harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < s.rt.max_time:
        engine.step(w, s, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# 限界（計画書 §6.8・result.md）: 下の 3 つは、刻み 0.5 s と 0.05 s で結果が合わない。刻み 0.5 s より近い 2 つの
# 出来事（ロボットが空く・人が満杯になる）の順が、刻みで入れ替わる場面があるため（確かめ 2026-12-22: 棚 t = 1119.40 と
# 1119.53、垣根 t = 8134.35 と 8134.59）。見込みの式の誤りではない。刻みは会議版から固定なので、変えない。テストは
# 消さず、条件も許容も変えずに、外れる物として印を付ける（strict: 通るようになったら、気づけるように落とす）。
_TICK_ORDER = "刻み 0.5 s より近い 2 つの出来事の順が、刻みで入れ替わる（限界。棚 t = 1119.40・1119.53、垣根 t = 8134.35・8134.59）"
_LIMIT = {("overhead", HIST, "nearest"), ("vsp", GATE, "nearest"), ("vsp", GATE, "wait_aware")}
SMALL = [(tr, m, o) for tr in ("overhead", "vsp") for m in (HIST, GATE, GROUND) for o in ("nearest", "wait_aware")]
SMALL_DT = [pytest.param(*c, marks=pytest.mark.xfail(strict=True, reason=_TICK_ORDER)) if c in _LIMIT else c
            for c in SMALL]              # 印は、刻みの一致のテストだけに付ける（SMALL は、ほかのテストも使う）


@pytest.mark.parametrize("training,method,order", SMALL_DT)
def test_dt05_matches_dt005_with_the_new_orders(training, method, order):
    _, a = _run_small(training, method, order, 0.5)
    _, b = _run_small(training, method, order, 0.05)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    if method == GROUND:                                                  # 07 と同じ基準
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                 # 02 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [HIST, GROUND])
def test_the_order_changes_the_run_in_the_small_field(training, method):
    """小さな圃場で、順の決まりが実際に効いている（満杯になった順と近い順で、結果が違う）。

    History-gate は入れない: 待ちが長い人は自分で運ぶので、満杯で待つ人が 2 人以上残る場面が、この圃場では起きない。
    """
    _, a = _run_small(training, method, "fifo", 0.5)
    _, b = _run_small(training, method, "nearest", 0.5)
    assert (a.makespan_s, a.mean_wait_s, a.n_tours, a.robot_travel_m) != (
        b.makespan_s, b.mean_wait_s, b.n_tours, b.robot_travel_m)


@pytest.mark.parametrize("method", [HIST, GROUND])
def test_wait_aware_changes_the_run_in_the_small_field(method):
    """小さな圃場（垣根）で、待ちを見た順が、満杯になった順とも、近い順とも違う結果になる（この分かれ道が効いている）。

    棚は入れない: この圃場の棚では、待ちの差が走る秒の差より大きく、待ちを見た順は、満杯になった順と同じ結果になる。
    """
    got = {}
    for order in ORDERS:
        _, a = _run_small("vsp", method, order, 0.5)
        got[order] = (a.makespan_s, a.mean_wait_s, a.dwell_mean_s, a.n_tours, a.robot_travel_m)
    assert got["wait_aware"] != got["fifo"] and got["wait_aware"] != got["nearest"]


@pytest.mark.parametrize("training,method,order", SMALL)
def test_no_impossible_moves_with_the_new_orders(training, method, order):
    kappa, bad = SMALL_KAPPA, []

    def probe(w):
        claimed = [r.serving for r in w.robots if r.serving is not None]
        if len(claimed) != len(set(claimed)):
            bad.append("1 人に 2 台が向かっている")
        targets = [r.target.cid for r in w.robots if r.target is not None]
        if len(targets) != len(set(targets)):
            bad.append("1 つの箱に 2 台が向かっている")
        for r in w.robots:
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if r.bin_count >= kappa and (r.serving is not None or r.target is not None):
                bad.append("満載のロボットが、次の相手・箱へ向かっている")
        mass = sum(x.kg for x in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")

    w, m = _run_small(training, method, order, 0.5, probe)
    assert bad == []
    assert engine.done(w) and w.ground == [] and all(r.bin_count == 0 for r in w.robots)
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))
    assert m.total_crates > 0
