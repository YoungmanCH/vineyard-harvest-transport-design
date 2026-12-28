"""cea15 F29: 幅 1.32 m のロボットが、巡回型の配車と、行き止まりで、詰まらずに終わる（計画書 F29 §6 の手計算）。

世界は tests/_world15 の 60 × 40 m の垣根（畝間 2.5 m）。通路 2 の中心は x = 5.0、右の面は 6.05。人もロボットも通れない点は
(通路 2, y = 20)。幅 1.32 m の機体の横の範囲は 1.5115 m。
"""
import pytest

import run_cea25_f251 as f
from run_cea24_f24 import GROUND
from src.domain import geometry
from src.sim_rt import traffic
from src.sim_rt.policy import RoundRobin
from src.sim_rt.state import P, R
from src.sim_rt.traffic import early, use_ask
from tests import _world15 as W

BAND = 1.5115
SIDE = 1e-6


def world(point: bool = True, inside: float | None = None, person: float = 15.0):
    """台 0 が通路 2 の入口（inside が None）か中にいて、人 1 が通路 2 の y = person にいる。"""
    phys = W.phys_real("w132", "kg10")
    w = W.lane_world(phys)
    lp, at = w.lane_pitch, ((2, 20.0),) if point else ()
    w.lane_pitch = geometry.LanePitch(float(lp), lp.kind, lp.wall, blocks=at, last=24)
    traffic.begin_tick(w, 0.5)
    r, p = w.robots[0], w.pickers[1]
    r.pos, r.phase, r.serving, r.goal = (5.0, inside or 0.0), R.TO_DEPOT, None, None
    w.traffic.at[0] = None if inside is None else 2
    p.pos, p.phase = (6.05, person), P.WAITING
    return w, phys


# ===== 要件 3・4: 奥へ下がれない人には、奥へ頼まない =====
def test_a_person_who_can_step_back_far_enough_is_asked_as_before():
    for point in (False, True):                            # 止まる所 17 + 1.5115 + 0.05 = 18.5615 は、点の手前
        w, _ = world(point, inside=5.0)
        got = use_ask.plan(w, w.traffic, 0, 2, 5.0, 17.0)
        assert [(i.pid, round(i.to, 4)) for i in got] == [(1, 18.5615)]


def test_a_person_who_cannot_step_back_far_enough_goes_out_by_the_entrance():
    w, _ = world(True)                                     # 止まる所 19 + 1.5615 = 20.5615 は、点の向こう。下がれるのは 1.0 m だけ
    got = use_ask.plan(w, w.traffic, 0, 2, 0.0, 19.0)
    assert [(i.pid, i.to, i.exit_) for i in got] == [(1, 0.0, True)]
    w, _ = world(True, inside=5.0)                         # 中にいる台は、入口へも頼めない
    assert use_ask.plan(w, w.traffic, 0, 2, 5.0, 19.0) is None
    assert use_ask.plan(w, w.traffic, 0, 2, 5.0, 19.0, strict=False) == []
    w, _ = world(False, inside=5.0)                        # 点が無ければ、今まで通り
    assert [round(i.to, 4) for i in use_ask.plan(w, w.traffic, 0, 2, 5.0, 19.0)] == [20.5615]


def test_a_robot_inside_goes_out_when_nobody_can_make_way():
    w, _ = world(True, inside=10.0)
    tr = w.traffic
    job = early._near(w, tr, 0, (6.05, 19.5), 1.2, frozenset())
    assert (job.D, job.near) == ((5.0, 0.0), None)
    w.pickers[1].pos = (6.05, 5.0)                         # 出ると決めたら、人が後ろへ回っても、出るまで続ける
    assert early._near(w, tr, 0, (6.05, 19.5), 1.2, frozenset()).D == (5.0, 0.0)
    r = w.robots[0]
    r.phase, r.serving, w.pickers[1].pos = R.TO_PICKUP, 3, (6.05, 5.0)     # 用が替わった: 古い覚えでは出ない（道に人はいない）
    assert early._near(w, tr, 0, (6.05, 19.5), 1.2, frozenset()).near is not None
    r.pos, tr.at[0] = (5.0, 0.0), None                     # 出た: いつもの行き先に戻る
    assert early._near(w, tr, 0, (6.05, 19.5), 1.2, frozenset()).near is not None
    w, _ = world(False, inside=10.0)                       # 点が無ければ、今まで通り
    assert early._near(w, w.traffic, 0, (6.05, 19.5), 1.2, frozenset()).near is not None


# ===== 要件 1・2: 巡回型 =====
def _last_one(y_car: float, y_person: float, phase=P.MOVING):
    w, _ = world(False, inside=y_car, person=y_person)
    r = w.robots[0]
    for i, p in enumerate(w.pickers):
        p.phase = phase if i == 1 else P.DONE
    r.phase, r.serving = R.TO_PICKUP, 1
    w.traffic.blocked_by[1] = (w.traffic.tick, (0,))
    return w


@pytest.mark.parametrize("y_person, out", [(12.0, 0.0), (8.0, 40.0)])   # 相手と反対の側へ出る
def test_the_robot_goes_out_when_it_stops_the_last_person(y_person, out):
    w = _last_one(10.0, y_person)
    tr = w.traffic
    assert early._let_walk(w, tr, 0).D == (5.0, out)
    tr.blocked_by.clear()                                  # 相手が歩き始めても、歩き終えるまで続ける
    w.robots[0].pos, tr.at[0] = (5.0, out), None
    assert early._let_walk(w, tr, 0).D == (5.0, out)
    w.pickers[1].phase = P.PICKING                         # 歩き終えた: また訪ねる
    assert early._let_walk(w, tr, 0) is None
    w.pickers[1].phase = P.MOVING                          # 次の歩きは、また止めるまで見ない
    assert early._let_walk(w, tr, 0) is None


def test_the_robot_stays_when_it_stops_nobody_or_has_others_to_visit():
    w = _last_one(10.0, 12.0)
    w.traffic.blocked_by.clear()
    assert early._let_walk(w, w.traffic, 0) is None
    w = _last_one(10.0, 12.0)
    w.pickers[0].phase = P.PICKING
    assert early._let_walk(w, w.traffic, 0) is None


def test_a_person_left_without_a_pickup_is_treated_like_one_who_handed_over():
    for full, served in ((False, {1}), (True, set())):     # 満杯なら、受け渡しの所（agents._pickup）が控える
        w, phys = world(False, inside=10.0, person=10.0)
        rr = RoundRobin()
        rr._order, rr._pos = [1, 0], {0: 0, 1: 1}
        for i, p in enumerate(w.pickers):
            p.phase = P.PICKING if i < 2 else P.DONE
        if full:
            w.pickers[1].phase = P.WAITING
        w.robots[0].phase, w.robots[0].serving = R.TO_PICKUP, 1
        w.robots[1].phase, w.robots[1].serving = R.TO_PICKUP, 0
        rr.dispatch(w, phys, 0.0)
        assert (w.robots[0].serving, w.traffic.served.get(0, set())) == (1 if full else 0, served)


# ===== 要件 6: 渡す場所へ戻る人を迎える =====
@pytest.mark.parametrize("body, phase, away, gap", [
    ("w132", P.WAITING, True, 1.0615),                     # 2.023 ÷ 2 + 0.05
    ("w132", P.STEP_OUT, False, 1.0615),
    ("w132", P.PICKING, False, 0.95),                      # 2.0 − 1.05（いつもの距離）
    ("w060", P.WAITING, True, 0.95)])                      # 0.89 ÷ 2 + 0.05 = 0.495 より、いつもの距離の方が長い
def test_the_robot_leaves_room_for_a_person_coming_back_to_the_handover(body, phase, away, gap):
    w = W.lane_world(W.phys_real(body, "kg10"))
    lp = w.lane_pitch
    w.lane_pitch = geometry.LanePitch(float(lp), lp.kind, lp.wall, vblocks=((2, 10.0), (2, 20.0)), last=24)   # y = 10〜20 は、台が入れない
    traffic.begin_tick(w, 0.5)
    tr, r, p = w.traffic, w.robots[0], w.pickers[1]
    r.pos, r.phase, r.serving, r.goal, tr.at[0] = (5.0, 30.0), R.TO_PICKUP, 1, None, 2
    p.pos, p.phase, p.hand = (6.05, 19.8), phase, (6.05, 20.0 + SIDE)
    if away:
        tr.displaced[1] = p.hand
    job = early.job_of(w, tr, 0, p.pos, 2.0)
    assert job.near[0] == pytest.approx(20.0 + SIDE) and job.near[1] == pytest.approx(gap, abs=1e-5)
    p.pos = p.hand                                         # 着いた: いつもの距離
    tr.displaced.clear()
    assert early.job_of(w, tr, 0, p.pos, 2.0).near[1] == pytest.approx(0.95, abs=1e-5)


# ===== 直す前は詰まっていた場面 =====
@pytest.mark.parametrize("method, kind", [("round_robin", ""), ("round_robin", "robot"), (GROUND, "both")])
def test_runs_to_the_end(method, kind):
    r = f.f27.run_job(f.Job("t", method, body="w132", kind=kind), f.setup, f.Watch)
    assert (r["n_bad"], r["n_hard"], int(r["stalled"]), int(r["timeout"])) == (0, 0, 0, 0), r["bad_first"]
    assert abs(r["delivered_kg"] - r["field_kg"]) < 1e-6
