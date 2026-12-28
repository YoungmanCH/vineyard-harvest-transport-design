"""cea15 F20: 混雑ありの世界の 2 台め（その人の通路の入口で待つ）。手計算の場面。期待値は計画書 §10。"""
from __future__ import annotations

import pytest

import run_cea15_second_traffic as S
from tests import _world15 as W
from src.sim_rt import agents, engine, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.policy import PredictiveAdaptiveReject, get_policy
from src.sim_rt.state import P, R, Request
from src.sim_rt.traffic import route


def _scene(goal=(5.0, 32.0), person=(5.0, 30.0)):
    phys = W.phys_real("w060", "kg10")
    phys = phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True})})
    w = W.lane_world(phys, "vsp_r25", r=2)
    W.place(w, 1, person)
    r0, r1 = w.robots
    r0.serving, r0.phase, r0.goal = 1, R.TO_PICKUP, None          # 1 台め（拠点にいる）
    r1.serving, r1.phase, r1.goal, r1.second = 1, R.TO_PICKUP, goal, True
    return w, phys


def _run(w, phys, rid=1, n=1000):
    """台 rid だけを、_pickup で n tick（0.5 s）動かす。通った位置の並びを返す。"""
    pts = [w.robots[rid].pos]
    for _ in range(n):
        traffic.begin_tick(w, 0.5)
        agents._pickup(w, rid, phys, 0.5)
        pts.append(w.robots[rid].pos)
    return pts


def _in(pts, x):
    """中心 x の通路の中（枕地でない）に入った位置があるか。"""
    return any(abs(q[0] - x) <= 1e-6 and 1e-6 < q[1] < 40.0 - 1e-6 for q in pts)


def test_near_end_and_the_aisles_to_avoid():
    w, _ = _scene()
    assert traffic.second_stand(w, w.traffic, 1) == ((5.0, 40.0), frozenset({2}))


def test_tie_goes_to_the_depot_side():
    w, _ = _scene(goal=(5.0, 20.0))
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 0.0)


def test_same_aisle_keeps_the_end_and_a_new_aisle_chooses_again():
    w, _ = _scene()
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 40.0)
    w.robots[1].goal = (5.0, 5.0)                                  # 同じ通路の中で動いた: 端は変えない
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 40.0)
    w.robots[1].goal = (10.0, 5.0)                                 # 通路 4 へ替わった: 選び直す（近い端 y = 0）
    assert traffic.second_stand(w, w.traffic, 1) == ((10.0, 0.0), frozenset({4, 2}))


def test_crosses_another_aisle_and_never_the_persons():
    w, phys = _scene()
    pts = _run(w, phys)
    assert W.at(pts[-1], 5.0, 40.0)
    assert not _in(pts, 5.0)                                       # (a)・(b) の通路 2 は渡らない
    assert any(1e-6 < q[1] < 40.0 - 1e-6 for q in pts)             # ほかの通路を渡った


def test_no_aisle_to_cross_waits_on_this_side(monkeypatch):
    w, _ = _scene()
    monkeypatch.setattr(route, "_cross_keys", lambda *a, **k: [])
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 0.0)


def test_no_aisle_to_cross_also_when_the_end_is_kept(monkeypatch):
    w, _ = _scene()
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 40.0)    # 覚え: 通路 2・端 y = 40
    monkeypatch.setattr(route, "_cross_keys", lambda *a, **k: [])    # 後から、渡れる通路が 0 本になった
    assert traffic.second_stand(w, w.traffic, 1)[0] == (5.0, 0.0)


def test_inside_the_aisle_to_wait_at_leaves_by_the_end():
    w, phys = _scene(goal=(5.0, 8.0))                              # 近い端は y = 0
    r1 = w.robots[1]
    W.enter(w, 1, (5.0, 20.0))                                     # 役が付いた時、もう通路 2 の中
    pts = _run(w, phys, n=200)
    ys = [q[1] for q in pts]
    assert W.at(pts[-1], 5.0, 0.0)
    assert all(b <= a + 1e-9 for a, b in zip(ys, ys[1:]))          # 止まらずに出る向きへ（戻らない）
    assert r1.n_served == 0


def test_inside_the_persons_aisle_leaves_and_does_not_enter_the_other():
    w, phys = _scene(goal=(5.0, 32.0), person=(10.0, 2.0))         # (a) = 通路 2、(b) = 人の通路 4
    W.enter(w, 1, (10.0, 10.0))                                    # 役が付いた時、もう通路 4 の中
    pts = _run(w, phys)
    assert W.at(pts[-1], 5.0, 40.0)
    assert not _in(pts, 5.0)
    ys = [q[1] for q in pts if abs(q[0] - 10.0) <= 1e-6 and 1e-6 < q[1] < 40.0 - 1e-6]
    assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))          # 通路 4 の中は、奥の端へ向かうだけ


def test_waits_at_the_entrance_and_does_not_take_the_crate():
    w, phys = _scene()
    p = w.pickers[1]
    p.phase, p.crate_kg = P.WAITING, 10.0                          # 人は満杯で待っている
    r1 = w.robots[1]
    r1.pos = (5.0, 40.0)                                           # 待つ入口（枕地の上なので、置いてよい）
    pts = _run(w, phys, n=20)
    assert all(W.at(q, 5.0, 40.0) for q in pts)                    # 入らない
    assert (p.crates, r1.n_served) == (0, 0)
    assert r1.wait_second_s == pytest.approx(20 * 0.5)             # 入口で待った秒は、2 台めの役の待ち（要件 11）
    assert traffic.mate(r1) is None and traffic.mate(w.robots[0]) == 1


# 混雑の世界で、配車から最後まで: 配車が 2 台めを出す → 入口で待つ → 1 台めが受け取る → 1 台めになって入る →
# 端数の箱を受け取る → 拠点。1 台めは遅い（0.1 m/s）ので、2 台めは入口で待つ。計画 §10 の 10。
def test_dispatch_to_the_end_in_traffic():
    phys = W.phys_real("w038", "kg10")                             # 積載 1（w060 は積載 2 で、2 台めを出さない: 要件 (3)）
    phys = phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True})})
    w = W.lane_world(phys, "vsp_r25", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    w.board.taken = [True] * len(w.board.units)                    # ほかの単位は無い（最後の端数の箱が出る）
    W.walker(w, 1, 48.95, [35.0, 35.5, 36.0, 36.5], 0.25, 9.5)    # 通路 20 の面（拠点から遠い）。今の箱 9.5 kg + 房 0.25 kg × 4
    r0, r1 = w.robots
    for r in w.robots:
        r.serving, r.phase, r.goal, r.pos = None, R.IDLE, None, (0.0, 0.0)
    r0.serving, r0.phase, r0.speed = 1, R.TO_PICKUP, 0.1           # 台 0 は、もう人 1 へ向かう 1 台め（遅い）
    bad: list = []
    pol = S.second_watched(type(get_policy(S.GATE)))(bad)
    probe = S.Probe(pol, bad)
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 5000.0:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        probe(w, c.t)
    p = w.pickers[1]
    assert engine.done(w)
    assert sum(r.n_second for r in w.robots) == 1                  # 前提: 2 台めが 1 回出た
    assert bad == []
    assert (p.crates, r0.n_served, r1.n_served) == (2, 1, 1)        # 今の箱は台 0、端数の箱は台 1
    assert r1.wait_second_s > 0.0                                  # 入口で待った
    assert not any(r.was_second or r.second for r in w.robots)
    assert w.robots[1].aisle_wait_after_second_s <= W.stats(w).aisle_wait_s + 1e-9
    assert w.delivered_kg == pytest.approx(9.5 + 1.0)


# §12 の取り替え（hand_over）と 2 台めの役。場面と手計算は計画 §12.3・§12.10。
def _swap_world():
    phys = W.phys_real("w060", "kg10")
    phys = phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True})})
    w = W.lane_world(phys, "vsp_r20", r=3)
    for p in w.pickers:
        p.phase = P.DONE
    w.board.taken = [True] * len(w.board.units)
    for r in w.robots:
        r.serving, r.phase, r.goal, r.pos = None, R.IDLE, None, (0.0, 0.0)
    return w, phys


def _full(w, pid, pos):
    p = w.pickers[pid]
    p.pos, p.phase, p.crate_kg, p.seq, p.i = pos, P.WAITING, 10.0, (), 0
    w.requests.append(Request(pid, pos))


def _to(w, rid, pid, second=False):
    w.robots[rid].serving, w.robots[rid].phase, w.robots[rid].second = pid, R.TO_PICKUP, second


def _scene_first_is_swapped():
    """(あ): 台 0（人 1 の 1 台め）が、通路 5 の中で、満杯の人 2 を取る。人 1 には、台 1（2 台めの役）だけが残る。"""
    w, phys = _swap_world()
    W.enter(w, 0, (10.0, 5.0))
    W.walker(w, 1, 9.2, [30.0, 30.5, 31.0, 31.5], 0.25, 9.5)
    _full(w, 2, (9.2, 15.0))
    w.robots[1].pos = (10.0, 40.0)
    _to(w, 0, 1), _to(w, 1, 1, True), _to(w, 2, 2)
    return w, phys


def _scene_second_is_swapped():
    """(い): 台 1（人 1 の 2 台めの役）が、通路 2 の中で、満杯の人 2 を取る。"""
    w, phys = _swap_world()
    W.enter(w, 1, (4.0, 10.0))
    W.walker(w, 1, 19.2, [30.0, 30.5, 31.0, 31.5], 0.25, 9.5)
    _full(w, 2, (3.2, 20.0))
    w.robots[0].pos = (1.0, 0.0)
    _to(w, 0, 1), _to(w, 1, 1, True), _to(w, 2, 2)
    return w, phys


def _dispatch(w, phys, pol, t):
    traffic.begin_tick(w, 0.5)
    pol.dispatch(w, phys, t)


def _role(r):
    return r.serving, r.second, r.was_second


def test_first_swapped_away_leaves_the_second_for_one_dispatch():
    w, phys = _scene_first_is_swapped()
    bad: list = []
    pol = S.second_watched(PredictiveAdaptiveReject)(bad)
    _dispatch(w, phys, pol, 0.0)
    assert [_role(r) for r in w.robots[:2]] == [(2, False, False), (1, True, False)]
    assert (bad, pol.alone_by_swap) == ([], 1)                     # 要件 4 の 1 tick。外れに数えない
    _dispatch(w, phys, pol, 0.5)
    assert _role(w.robots[1]) == (1, False, True)                  # 次の配車で 1 台め
    assert (bad, pol.alone_by_swap) == ([], 1)


def test_second_that_takes_a_full_person_is_the_first_of_that_person():
    w, phys = _scene_second_is_swapped()
    bad: list = []
    pol = S.second_watched(PredictiveAdaptiveReject)(bad)
    _dispatch(w, phys, pol, 0.0)
    assert _role(w.robots[1]) == (2, False, False)                 # 別の人の 1 台め（11b の秒に入れない）
    assert w.robots[2].serving != 2
    assert (bad, pol.alone_by_swap) == ([], 0)


def test_second_that_becomes_the_first_of_the_same_person_by_a_swap(monkeypatch):
    w, phys = _scene_first_is_swapped()
    monkeypatch.setattr(traffic, "hand_over", lambda *a: [(1, 1), (0, None)])
    _dispatch(w, phys, PredictiveAdaptiveReject(), 0.0)
    assert _role(w.robots[1]) == (1, False, True)                  # 同じ人の 1 台め（11b の秒に入れる）


def test_watch_finds_a_role_left_after_a_swap():
    class Left(PredictiveAdaptiveReject):                          # 直す前の動き: 取り替えの後も、役が残る
        def dispatch(self, w, phys, t):
            super().dispatch(w, phys, t)
            w.robots[1].second = True

    w, phys = _scene_second_is_swapped()
    bad: list = []
    _dispatch(w, phys, S.second_watched(Left)(bad), 0.0)
    assert (0.0, 1, "取り替えで相手を得たのに 2 台めの役") in bad
    assert (0.0, 2, "2 台めだけが向かう") in bad                     # 台 1 が取り替えに入ったので、除かない


def test_watch_finds_two_seconds_without_a_first():
    class Both(PredictiveAdaptiveReject):                          # 前の見張りの抜け: 向かう 2 台が、どちらも 2 台めの役
        def dispatch(self, w, phys, t):
            _to(w, 0, 1, True), _to(w, 1, 1, True)

    w, phys = _scene_first_is_swapped()
    bad: list = []
    _dispatch(w, phys, S.second_watched(Both)(bad), 0.0)
    assert (0.0, 1, "向かう台が全部 2 台めの役") in bad


def test_watch_finds_a_second_that_stays_second():
    class Stuck(PredictiveAdaptiveReject):                         # 2 回めの配車で、何も決めない
        def dispatch(self, w, phys, t):
            if t == 0.0:
                super().dispatch(w, phys, t)

    w, phys = _scene_first_is_swapped()
    bad: list = []
    pol = S.second_watched(Stuck)(bad)
    _dispatch(w, phys, pol, 0.0)
    assert bad == []
    _dispatch(w, phys, pol, 0.5)
    assert (0.5, 1, "次の配車で 1 台めにならない") in bad
    assert (0.5, 1, "2 台めだけが向かう") in bad
