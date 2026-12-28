"""cea15 F11（荷台に空きを残して拠点へ向かうロボットを、途中から次の相手・箱へ向かわせる）の確かめ。

配車の決まり（先に出す配車・置き運用・反応型）、自分で運ぶかの見積り、足し算との一致、毎 tick の見張り。
計画は CEA/experiments/projects/15-sim-fixes/F11-recall-partial-load.md。期待値は計画書 §6.7 の手計算。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config.loader import load_setup, load_training_specs
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.sim_rt import agents, engine, policy, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import Fifo, GroundOldest, PredictiveAdaptive, get_policy
from src.sim_rt.state import GroundCrate, P, R, PickerRT, Request, RobotRT, World
from src.sim_rt.transport_choice import robot_service_time, takes_full_next

EXP07 = "cea07_crate_buffer"


# ===== 手組みの世界（x = 0 の 1 本の線の上。距離は y の差。拠点は (0, 0)） =====
def _phys(kappa: int, speed: float = 10.0, exchange: float = 0.0):
    """降ろす 1 箱 10 s・置く 10 s・積む 1 箱 10 s・手前で止まる距離 0。配車は満杯になった順・見積りは先読み。

    公称の収穫速度は 56.25 箱/h（10 kg の箱で 0.15625 kg/s = 64 s に 1 箱。2 進数でちょうど表せる値）。
    """
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=56.25, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order="fifo"),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _world(pickers: tuple[PickerRT, ...], robots: tuple[RobotRT, ...]) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers, robots=robots)


def _full(y: float) -> PickerRT:
    """(0, y) で、満杯の箱を持って待っている 1 人。"""
    return PickerRT(pos=(0.0, y), seq=(), crate_kg=10.0, phase=P.WAITING)


def _to_depot(y: float, bins: int) -> RobotRT:
    """(0, y) を、箱を bins 個積んで拠点へ向かっているロボット。"""
    return RobotRT(pos=(0.0, y), phase=R.TO_DEPOT, bin_count=bins, carrying_kg=10.0 * bins, ready=False)


def _waiting_world(*robots: RobotRT) -> World:
    w = _world((_full(20.0),), robots)
    w.requests.append(Request(0, (0.0, 20.0)))
    return w


# ===== 先に出す配車（History）: 空きのあるロボットは、拠点へ向かう途中でも当てる =====
def test_history_sends_a_robot_with_room_back_from_its_way_to_the_depot():
    w = _waiting_world(_to_depot(30.0, 1))
    r = w.robots[0]
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert (r.serving, r.phase, r.n_recalled, r.bin_count, r.carrying_kg) == (0, R.TO_PICKUP, 1, 1, 10.0)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot) == (0, 0, 0)   # 「拠点」と数えていない拠点行きは、数え直さない
    v = _waiting_world(_to_depot(30.0, 1))
    q = v.robots[0]
    q.n_next_depot, q.noted_depot = 1, True                               # この拠点行きを「拠点」と数えてある
    PredictiveAdaptive().dispatch(v, _phys(3), 0.0)
    assert (q.n_next_full, q.n_next_early, q.n_next_depot, q.noted_depot, q.n_recalled) == (1, 0, 0, False, 1)


@pytest.mark.parametrize("kappa,bins", [(3, 3), (1, 1), (2, 2)])
def test_history_does_not_turn_back_a_full_robot(kappa, bins):
    """満載のロボットは、従来どおり拠点へ運ぶ。積載 1 箱では、箱を積んだロボットはいつも満載。"""
    w = _waiting_world(_to_depot(30.0, bins))
    r = w.robots[0]
    PredictiveAdaptive().dispatch(w, _phys(kappa), 0.0)
    assert (r.serving, r.phase, r.n_recalled) == (None, R.TO_DEPOT, 0)


def test_history_leaves_the_robot_on_its_way_when_nobody_needs_it():
    w = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), (_to_depot(30.0, 1),))
    r = w.robots[0]
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert (r.serving, r.phase, r.n_recalled) == (None, R.TO_DEPOT, 0)


def test_history_prefers_the_nearer_robot_when_both_can_go():
    """当てるのは、相手にいちばん近いロボット（従来の決まり）。遠くで拠点へ向かうロボットより、拠点のロボットが近い。"""
    w = _waiting_world(_to_depot(90.0, 1), RobotRT(pos=(0.0, 0.0)))
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert [(r.serving, r.phase, r.n_recalled) for r in w.robots] == [
        (None, R.TO_DEPOT, 0), (0, R.TO_PICKUP, 0)]                       # 70 m 先より、20 m 先の拠点から
    w = _waiting_world(_to_depot(30.0, 1), RobotRT(pos=(0.0, 0.0)))
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert [(r.serving, r.phase, r.n_recalled) for r in w.robots] == [
        (0, R.TO_PICKUP, 1), (None, R.IDLE, 0)]                           # 10 m 先の、拠点へ向かう途中のロボットから


# ===== 置き運用・反応型: 同じ決まり =====
def test_ground_sends_a_robot_with_room_back_to_a_new_crate():
    c = GroundCrate(0, 0, (0.0, 20.0), 10.0, 0.0)
    w = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), (_to_depot(30.0, 1),))
    w.ground, w.n_dropped = [c], 1
    r = w.robots[0]
    GroundOldest().dispatch(w, _phys(3), 0.0)
    assert (r.target, r.phase, r.n_recalled, r.serving) == (c, R.TO_PICKUP, 1, None)
    full = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), (_to_depot(30.0, 3),))
    full.ground, full.n_dropped = [c], 1
    GroundOldest().dispatch(full, _phys(3), 0.0)
    assert (full.robots[0].target, full.robots[0].phase, full.robots[0].n_recalled) == (None, R.TO_DEPOT, 0)


def test_ground_takes_the_robot_that_gets_there_first():
    """当てるのは、いちばん早く積み始められるロボット（従来の決まり）。70 m 先の途中のロボットより、拠点のロボット。"""
    c = GroundCrate(0, 0, (0.0, 20.0), 10.0, 0.0)
    w = _world((PickerRT(pos=(0.0, 20.0), seq=(), phase=P.DONE),), (_to_depot(90.0, 1), RobotRT(pos=(0.0, 0.0))))
    w.ground, w.n_dropped = [c], 1
    GroundOldest().dispatch(w, _phys(3), 0.0)
    assert [(r.target, r.phase) for r in w.robots] == [(None, R.TO_DEPOT), (c, R.TO_PICKUP)]


def test_reactive_dispatch_follows_the_same_rule():
    w = _waiting_world(_to_depot(30.0, 1))
    Fifo().dispatch(w, _phys(3), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase, w.robots[0].n_recalled) == (0, R.TO_PICKUP, 1)
    v = _waiting_world(_to_depot(30.0, 1))
    Fifo().dispatch(v, _phys(1), 0.0)                                     # 積載 1 箱: 満載なので当てない（従来と同じ）
    assert (v.robots[0].serving, v.robots[0].phase) == (None, R.TO_DEPOT)


# ===== 自分で運ぶかの見積り: 空きのあるロボットは、今の場所から来ると見る =====
def test_estimate_counts_a_robot_with_room_from_where_it_is():
    w = _waiting_world(_to_depot(30.0, 1))                                # 作業者は (0, 20)。ロボットは 10 m 先
    r, phys = w.robots[0], _phys(3)
    assert takes_full_next(w, r, 3) and not takes_full_next(w, r)         # 積載を渡した時だけ、当てられると見る
    assert robot_service_time(w, phys, pid=0) == pytest.approx(10.0 / 10.0)           # 10 m ÷ 10 m/s（交換 0 s）
    assert robot_service_time(w, phys, 0, PredictiveAdaptive().gate_view(w, phys, 0.0)) == pytest.approx(1.0)
    r.bin_count, r.carrying_kg = 3, 30.0                                  # 満載: 拠点で 3 箱降ろしてから来る
    assert not takes_full_next(w, r, 3)
    assert robot_service_time(w, phys, pid=0) == pytest.approx(30.0 / 10.0 + 30.0 + 20.0 / 10.0)
    assert robot_service_time(w, phys, 0, PredictiveAdaptive().gate_view(w, phys, 0.0)) == pytest.approx(35.0)


# ===== 動かして確かめる: 足し算との一致 =====
def _picker2() -> PickerRT:
    """(0, 40) で摘む 1 人。0.15625 kg/s（64 s に 1 箱）。摘む物は 20 kg（2 箱）。"""
    return PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=0.0, pick_left=20.0, phase=P.PICKING, rate_kg_s=0.15625)


def _finish(w: World, phys, pol) -> tuple[Clock, CrateEventRecorder]:
    c, erec = Clock(dt=0.5), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
    erec.finalize(w, c.t)
    return c, erec


def test_history_turns_back_for_the_next_crate_and_matches_the_sum():
    """1 人・1 台・積載 2 箱・1 m/s・交換 10 s。1 箱目の後、拠点へ向かう途中で次の箱の期限が来て、引き返す。

    足し算（計画 §6.7）: 拠点を 23.5 に出て 63.5 に着く。64.0 に満杯、交換 64〜74。相手がいないので 74.0 に拠点へ。
    97.5 に次の箱の期限（満杯の見込み 137.5 − 拠点からの 40 s）。その時ロボットは y = 16.5（23.5 m 進んだ所）。
    引き返して 121.0 に着き、138.0 の満杯を待つ。交換 138〜148 で満載。拠点 188.0、2 箱降ろして 208.0。
    """
    p, r = _picker2(), RobotRT(pos=(0.0, 0.0))
    w, phys = _world((p,), (r,)), _phys(2, speed=1.0, exchange=10.0)
    c, erec = _finish(w, phys, PredictiveAdaptive())
    assert c.t == 208.0
    assert (r.n_recalled, r.n_served, r.n_tours, r.n_tours_2, r.bin_count, r.phase) == (1, 2, 1, 1, 0, R.IDLE)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot, r.noted_depot) == (0, 1, 0, False)   # 拠点 → 満杯前の人、に数え直した
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 23.5 + 23.5 + 40.0), abs=1e-9)
    assert p.phase is P.DONE and p.waits == [0.0, 0.0]                    # 2 箱とも、ロボットが先に着いて待っていた
    assert (p.phase_s[P.PICKING], p.phase_s[P.EXCHANGING], p.phase_s[P.WAITING]) == (128.0, 20.0, 0.0)
    assert (p.crates, p.carried_kg, w.delivered_kg) == (2, 20.0, 20.0)
    m = metrics(w, c, erec.events)
    assert (m.total_crates, m.n_exchanges, m.n_tours, m.wait_s) == (2, 2, 1, 0.0)
    assert m.harvest_end_s == pytest.approx(148.0, abs=1e-9)
    assert [(e.t_full, e.t_done) for e in erec.events] == [(64.0, 74.0), (138.0, 148.0)]


def test_history_turning_point_is_where_the_sum_says():
    """上の場面の途中。97.5 の配車で引き返す。98.0 の時点で、ロボットは y = 17.0 にいて、相手へ向かっている。"""
    p, r = _picker2(), RobotRT(pos=(0.0, 0.0))
    w, phys, c, pol = _world((p,), (r,)), _phys(2, speed=1.0, exchange=10.0), Clock(dt=0.5), PredictiveAdaptive()

    def to(t: float) -> None:
        while c.t < t:
            engine.step(w, phys, pol, c.t, c.dt)
            c.tick()

    to(74.0)
    assert (r.phase, r.busy_s, r.bin_count, r.pos, r.serving) == (R.AT_PICKUP, 0.0, 1, (0.0, 40.0), None)
    to(97.5)
    assert (r.phase, r.n_recalled) == (R.TO_DEPOT, 0) and r.pos == pytest.approx((0.0, 16.5), abs=1e-9)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot, r.noted_depot) == (0, 0, 1, True)    # 74.0 に「拠点」と数えた
    to(98.0)
    assert (r.phase, r.serving, r.n_recalled, r.bin_count) == (R.TO_PICKUP, 0, 1, 1)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot, r.noted_depot) == (0, 1, 0, False)
    assert r.pos == pytest.approx((0.0, 17.0), abs=1e-9)
    to(121.0)
    assert r.pos == pytest.approx((0.0, 40.0), abs=1e-9) and p.phase is P.PICKING   # 着いて、満杯を待つ
    to(148.0)
    assert (r.phase, r.bin_count, p.phase) == (R.TO_DEPOT, 2, P.PICKING)  # 満載で拠点へ（作業者は、次の tick に終える）


def test_ground_turns_back_for_a_new_crate_and_matches_the_sum():
    """置き運用・1 人・1 台・積載 2 箱・1 m/s。1 箱目を積んだ後、拠点へ向かう途中で 2 箱目が置かれ、引き返す。

    足し算（計画 §6.7）: 1 箱目は 64.0 に置かれる。ロボットは 64.0 に出て 104.0 に着き、積む（〜114.0）。畝に箱が無いので
    拠点へ。138.0 に 2 箱目が置かれる。ロボットは、その tick は置かれる時刻まで動かず、y = 16.5 から引き返す。
    161.5 に着き、積む（〜171.5）。満載で拠点 211.5、2 箱降ろして 231.5。
    """
    p, r = _picker2(), RobotRT(pos=(0.0, 0.0))
    w, phys = _world((p,), (r,)), _phys(2, speed=1.0)
    c, _ = _finish(w, phys, GroundOldest())
    assert c.t == 231.5
    assert (r.n_recalled, r.n_served, r.n_tours, r.n_tours_2, r.bin_count) == (1, 2, 1, 1, 0)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot) == (0, 0, 0)   # 置き運用は、交換の後の行き先を数えない
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 23.5 + 23.5 + 40.0), abs=1e-9)
    assert [x[0] for x in w.crate_log] == [0, 1]
    for got, want in zip(w.crate_log, [(0, 64.0, 104.0, 211.5), (1, 138.0, 161.5, 211.5)]):
        assert got == pytest.approx(want, abs=1e-9)
    assert p.phase is P.DONE and p.waits == [] and p.phase_s[P.WAITING] == 0.0
    assert (p.phase_s[P.PICKING], p.phase_s[P.EXCHANGING]) == (128.0, 20.0)
    assert (p.crates, w.n_dropped, w.delivered_kg) == (2, 2, 20.0)


# ===== 動かして確かめる: 毎 tick の見張り（小さな圃場・4 人・1 台・積載 5 箱） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method,early", [("predictive_adaptive_reject", "path"), ("predictive_adaptive_reject", "legacy"),
                                          ("ground_oldest", "path")])
def test_no_impossible_recalls_in_a_small_field(training, method, early, monkeypatch):
    kappa = 5
    s = tree_setup(load_setup(EXP07), "adjacent", 0.5, 0.1, kappa)
    s = s.model_copy(update={"dispatch": s.dispatch.model_copy(update={"early": early})})   # 設定は path。古い決まりでも回す
    cond = Condition(name="t", scale="t", field=Field(30.0, 40.0), N=4, R=1,
                     training=load_training_specs(EXP07)[training])
    pol = get_policy(method)
    w = runner.build_world(cond, s, u=0.1, seed=0, harvest_mode="adjacent")
    bad: list[str] = []
    orig = policy._recall

    def recall(w_, r, pid=None):
        if r.phase is R.TO_DEPOT and (r.bin_count >= kappa or r.bin_count < 1 or r.serving is not None
                                      or r.target is not None or r.busy_s > 1e-9):
            bad.append(f"呼び戻せないロボットを呼び戻した {r.bin_count} {r.serving} {r.busy_s}")
        orig(w_, r, pid)

    monkeypatch.setattr(policy, "_recall", recall)
    c, erec = Clock(dt=s.rt.dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < s.rt.max_time:
        engine.step(w, s, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        for r in w.robots:
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if r.bin_count >= kappa and (r.serving is not None or r.target is not None):
                bad.append("満載のロボットが、次の相手・箱へ向かっている")
            if r.phase is R.TO_DEPOT and (r.serving is not None or r.target is not None):
                bad.append("拠点へ向かう相のまま、相手・箱を持っている")
            if min(r.n_next_full, r.n_next_early, r.n_next_depot) < 0:
                bad.append("空きを残した交換の後の行き先の数が、負になった")
        mass = sum(x.kg for x in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")
    erec.finalize(w, c.t)
    m = metrics(w, c, erec.events)
    assert bad == []
    assert engine.done(w) and w.ground == [] and all(r.bin_count == 0 for r in w.robots)
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))
    assert m.total_crates > 0
    if (method, early) != ("predictive_adaptive_reject", "path"):   # 新しい決まりの先に出す配車は、拠点に寄ると間に合わない時は初めから
        assert sum(r.n_recalled for r in w.robots) > 0          #   直接向かうので、呼び戻しは起きないことがある。ほかは 1 回以上起きる
    n_next = m.n_next_full + m.n_next_early + m.n_next_depot
    if method == "ground_oldest":
        assert n_next == 0                                  # 置き運用は、交換の後の行き先を数えない（従来と同じ）
    else:
        assert 0 < n_next <= m.n_exchanges                  # 空きを残した交換 1 回に、行き先を 1 つ数える
        assert m.n_next_depot <= m.n_tours                  # 「拠点」と数えた回数は、降ろした回数まで（呼び戻した分は数え直してある）
