"""cea15 F25-1: 拠点の移動（10）を、すれ違いと混雑（15-4）の世界で使う（計画書 F25-1 §6 の手計算）。

世界は tests/_world15 の 60 × 40 m の垣根（畝間 2.5 m。通路 k の中心は x = 2.5 k）。拠点は手前の枕地（y = 0）の上を動く。
人はみな奥の枕地 (40, 40) に置いてから、試す人・台だけを置く（lane_world）。
"""
from __future__ import annotations

import dataclasses

import pytest

import run_cea25_f251 as f25
from src.domain.models.bunch import Bunch
from src.sim_rt import agents, depot
from src.sim_rt.state import P, R
from src.sim_rt.traffic import asks, core, early, use_ask, use_wait_est
from tests import _world15 as W


def world(body: str = "w132", stage: str = "", pusher: int | None = None, home=None, dest: float = 10.0,
          resume: P = P.PICKING, at=(0.0, 0.0)):
    phys = W.phys_real(body, "kg10")
    w = W.lane_world(phys)
    w.field = dataclasses.replace(w.field, depot=at)
    w.depot_run = depot.DepotRun(depot.DepotPlan("row_end", 24, 0, ()), stage=stage, pusher=pusher, dest_x=dest,
                                 home=home, resume=resume if pusher is not None else None)
    if pusher is not None:
        w.pickers[pusher].phase = P.DEPOT_PUSH
    core.begin_tick(w, 0.5)
    w.tick_start, w.tick_end = 100.0, 100.5
    return w, phys


def put(w, rid: int, pos, phase=R.TO_DEPOT) -> None:
    r = w.robots[rid]
    r.pos, r.phase, r.serving, r.goal = pos, phase, None, None
    w.traffic.at[rid] = core.key_of(w.traffic.rules, w.lane_pitch, pos)


# ===== 要件 1〜3: 閉じている間・着いた順 =====
def test_robots_line_up_in_the_order_they_arrive_while_the_depot_is_closed():
    w, _ = world(stage="push", pusher=0, home=(6.05, 10.0), at=(10.0, 0.0))
    for q in (0, 1):
        put(w, q, (10.0, 0.0))
    core.depot_arrive(w, 1, 0.3)                           # 台 1 が先に（tick の 0.2 s）、台 0 が後に（0.4 s）着く
    core.depot_arrive(w, 0, 0.1)
    assert w.traffic.depot_q == [1, 0]
    core.begin_tick(w, 0.5)
    w.depot_run.open_at, w.tick_end = 100.7, 101.0         # 次の tick（100.5〜101.0）の途中で開く
    assert depot.wait_s(w, 0.5) == pytest.approx(0.2)
    assert core.depot_wait(w, 0, 0.3) is None              # 番号の若い台 0 が先に動いても、台 1 が先
    assert core.depot_wait(w, 1, 0.3) == 0.0


def test_robots_left_behind_when_the_depot_moves_leave_the_line():
    w, _ = world(at=(0.0, 0.0))
    put(w, 0, (0.0, 0.0))
    core.depot_arrive(w, 0, 0.0)
    assert w.traffic.depot_q == [0]
    w.field = dataclasses.replace(w.field, depot=(10.0, 0.0))
    core.begin_tick(w, 0.5)
    assert w.traffic.depot_q == [] and w.traffic.depot_arr == {}


def test_a_robot_does_not_start_to_unload_after_the_person_has_come_to_move_the_depot():
    w, _ = world(stage="ready", pusher=0, home=(6.05, 10.0))
    for q in (0, 1):
        put(w, q, (0.0, 0.0))
    tr = w.traffic
    tr.unloading, tr.unload_left = {1}, {1: 0.3}           # 台 1 が、この tick の 0.3 s に降ろし終える
    w.depot_run.ready_at = 100.2                           # 押す人は 0.2 s に着いた
    assert core.depot_wait(w, 0, 0.5) is None              # 0.3 s には、もう閉じている
    assert 0 not in tr.unloading and tr.depot_q == [0]
    w.depot_run.ready_at = 100.4                           # 押す人が 0.4 s に着くなら、0.3 s に始められる
    assert core.depot_wait(w, 0, 0.5) == pytest.approx(0.3)


# ===== 要件 5〜7: 押す人 =====
def test_where_the_person_walks_and_how_long_it_takes_to_come_back():
    w, phys = world(stage="to", pusher=0, home=(6.05, 10.0), dest=10.0, at=(0.0, 0.0))
    p, v = w.pickers[0], w.traffic.rules.walk
    p.pos = (6.05, 4.0)
    assert depot.walk_goal(w, 0) == (0.0, 0.0) and depot.walk_goal(w, 1) is None
    assert core._walk_goal(w, 0, phys) == ((0.0, 0.0), phys.picker.walk_speed_mean)
    back = 3.95 + 10.0                                     # 拠点 (10, 0) から (6.05, 10)
    assert depot.away_s(w, 0, v) == pytest.approx((4.0 + 6.05 + 10.0 + back) / v)
    w.depot_run.stage, p.pos = "ready", (0.0, 0.0)
    assert depot.walk_goal(w, 0) is None and depot.away_s(w, 0, v) == pytest.approx((10.0 + back) / v)
    w.depot_run.stage, p.pos = "push", (7.0, 0.0)
    assert depot.walk_goal(w, 0) is None and depot.away_s(w, 0, v) == pytest.approx((3.0 + back) / v)
    w.depot_run.stage, p.pos = "back", (6.05, 7.0)
    assert depot.walk_goal(w, 0) == (6.05, 10.0) and depot.away_s(w, 0, v) == pytest.approx(3.0 / v)
    assert depot.away_s(w, 1, v) == 0.0
    assert core.home_pos(w, 0) == agents.mate_spot(w, 0) == (6.05, 10.0)


def test_the_time_to_a_full_crate_includes_the_time_away():
    w, _ = world(stage="back", pusher=0, home=(6.05, 10.0))
    p, tr = w.pickers[0], w.traffic
    p.pos, p.seq, p.pick_left, p.crate_kg = (6.05, 7.0), (Bunch(6.05, 10.0, 20.0),), 20.0, 4.0
    rate = p.rate_kg_s if p.rate_kg_s > 0.0 else tr.rules.pick_rate
    assert core.fill_s(w, tr, 0) == pytest.approx(3.0 / tr.rules.walk + (w.box_kg - 4.0) / rate)


def test_a_person_who_makes_way_is_not_called():
    w, _ = world()
    for q, y in ((1, 5.0), (2, 9.0)):
        w.pickers[q].pos = (6.05, y)
    for q in (0, *range(3, len(w.pickers))):
        w.pickers[q].phase = P.DONE
    tr, run = w.traffic, w.depot_run

    def called() -> int | None:
        for q in (1, 2):
            w.pickers[q].phase = P.PICKING
        run.stage, run.pusher = "", None
        depot._call_pusher(w, run, 10.0)
        return run.pusher
    assert called() == 1                                   # いちばん近い人
    tr.ask[1] = (0, tr.tick - 1, 0.0)                      # 前の tick に頼まれた
    assert called() == 2
    tr.ask[1] = (0, tr.tick - 2, 0.0)                      # 頼みは終わったが、まだ元の位置へ戻っていない
    tr.displaced[1] = (6.05, 5.0)
    assert called() == 2
    tr.displaced[2] = (6.05, 9.0)                          # だれも呼べない
    assert called() is None and run.stage == ""


def test_the_person_is_not_asked_to_make_way():
    w, _ = world(stage="back", pusher=1, home=(6.05, 20.0))
    w.pickers[1].pos = (6.05, 5.0)
    put(w, 0, (5.0, 15.0))
    tr = w.traffic
    assert not use_ask._can_ask(w, tr, 0, 1, False) and not asks._askable(w, tr, 0, 1)
    w.pickers[1].phase = P.SELF_RETURN                     # 同じ所にいる、運んで戻る人には頼める
    assert use_ask._can_ask(w, tr, 0, 1, False) and asks._askable(w, tr, 0, 1)


def test_an_old_request_is_not_renewed_for_a_person_who_went_to_move_the_depot():
    for phase, kept in ((P.PICKING, True), (P.DEPOT_PUSH, False)):
        w, _ = world(stage="to", pusher=1, home=(6.05, 20.0))
        tr, p = w.traffic, w.pickers[1]
        p.pos, p.phase = (6.05, 20.0), phase
        put(w, 0, (5.0, 15.0))
        tr.asking[0] = {1: 25.0}                           # 台 0 が前に頼んで、しばらく走らなかった（頼みは切れ、覚えだけが残った）
        asks._reask(w, tr, 0, 40.0)
        assert (1 in tr.asking[0], 1 in tr.ask) == (kept, kept)


def test_the_person_stops_before_a_robot_that_fills_the_lane_and_walks_on_the_headland():
    w, phys = world("w132", stage="back", pusher=1, home=(6.05, 20.0))
    p, tr = w.pickers[1], w.traffic
    put(w, 0, (5.0, 10.0))
    p.pos = (6.05, 10.0 - tr.rules.band(0) - 0.1)          # 台の横の範囲の 0.1 m 手前。1 tick で 0.1 m より長く歩く
    assert core.blocked(w, 1, phys, 0.5) and tr.blocked_by[1] == (tr.tick, (0,))
    assert use_wait_est.is_stuck(tr, 1)
    assert use_wait_est.person_of(w, tr, 1, 0, 2).phase == "SELF_RETURN"
    w.depot_run.stage, p.pos = "push", (5.0, 0.0)          # 押している間は、置く線の上なので、止まらない
    assert not core.blocked(w, 1, phys, 0.5)


def test_yielding_stops_the_person_only_while_walking_to_or_from_the_depot():
    w, _ = world(stage="to", pusher=1, home=(6.05, 20.0))
    tr = w.traffic
    tr.hold_s[1] = 5.0
    assert core.hold(w, 1, 0.5) and tr.hold_s[1] == 4.5
    w.depot_run.stage = "push"
    assert not core.hold(w, 1, 0.5) and tr.hold_s[1] == 4.5


# ===== 相手が拠点を動かしに行った台 =====
def test_a_patrolling_robot_waits_at_the_lane_of_a_person_called_on_the_headland():
    w, _ = world("w132", stage="to", pusher=0, home=(6.05, 0.0))
    put(w, 0, (5.0, 30.0), R.TO_PICKUP)
    w.robots[0].serving = 0
    assert early.job_of(w, w.traffic, 0, (6.05, 0.0), w.pickup_radius).D == (5.0, 40.0)


@pytest.mark.parametrize("goal", [(6.05, 20.0), None])
def test_a_robot_waits_at_the_entrance_while_its_person_moves_the_depot(goal):
    w, phys = world("w132", stage="to", pusher=0, home=(6.05, 20.0))
    w.pickers[0].pos = (6.05, 18.0)                        # まだ通路の中を歩いている
    put(w, 0, (5.0, 12.0), R.TO_PICKUP)
    w.robots[0].serving, w.robots[0].goal = 0, goal
    job = early.job_of(w, w.traffic, 0, goal or (6.05, 20.0), w.pickup_radius)
    assert job.D == (5.0, 0.0)                             # 近い方の枕地（12 m と 28 m）の、その通路の入口


# ===== 要件 10: 担当を固定した世界の、摘み進む向き =====
def test_the_direction_of_picking_is_that_of_the_row_in_hand():
    w, _ = world()
    p = w.pickers[0]
    p.seq = (Bunch(3.95, 5.0, 1.0), Bunch(3.95, 15.0, 1.0), Bunch(3.95, 25.0, 1.0), Bunch(6.05, 25.0, 1.0), Bunch(6.05, 5.0, 1.0))
    p.i, p.pos = 1, (3.95, 15.0)
    w.board = None                                         # 担当を固定した世界: 今の畝は手前から奥へ
    assert early._dp(w, 0, p.pos) == 1.0
    p.i, p.pos = 3, (6.05, 25.0)                           # 次の畝は奥から手前へ
    assert early._dp(w, 0, p.pos) == -1.0


# ===== 通して =====
@pytest.mark.parametrize("job", [
    f25.Job("t", "round_robin", depot="row"),
    f25.Job("t", f25.GATE, depot="row", body="w132", kind="robot"),
    f25.Job("t", f25.F2, depot="sub", body="w132", kind="robot"),
], ids=["round_robin", "gate_robot", "follow_robot"])
def test_other_small_fields_run_to_the_end(job):
    """86 試行に入っていない組: 巡回型の配車、幅 1.32 m の機体と、行き止まりのある通路。"""
    got = f25.try_job(job)
    assert not got["error"], got["error"]
    assert (got["n_bad"], got["n_hard"], got["stalled"], got["timeout"]) == (0, 0, 0, 0), (got["bad_first"], got["mon_first"])
    assert got["depot_moves"] > 0


def test_the_number_of_trials():
    assert sum(len(f25.jobs_of(k)) for k in f25.PARTS) == 86
