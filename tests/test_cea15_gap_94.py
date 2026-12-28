"""読み手が見つけた物のテスト: (d1)(d2) 拠点の場所と順番・(m2) 1 tick でまたいだ所・(h6) 先の組・(p4) 枕地へ出た人。

期待値は、計画書 §2 の文と寸法からの手計算。1 tick 0.5 s。荷役は 1 箱 10 s、拠点で同時に降ろせるのは 1 台。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import core, use_ask


def _depot(n: int, boxes: int) -> tuple:
    phys = W.phys_fix(2, (0.6, 0.89))
    w = W.build(phys, "vsp_r20", r=n)
    for r in w.robots:
        r.pos, r.phase, r.bin_count, r.carrying_kg = w.field.depot, R.TO_DEPOT, boxes, 20.0 * boxes
    return w, phys


def _go(w: object, phys: object, n: int) -> None:
    traffic.begin_tick(w, 0.5)
    for q in range(n):
        agents.step_robot(w, q, phys, 0.5)


def _call(w: object, rid: int, pid: int) -> None:
    """配車が、台 rid を、遠くで待つ人 pid の迎えにする（配車が書く serving・相・goal だけ）。"""
    W.place(w, pid, (51.2, 20.0), kg=0.0, phase=P.WAITING)
    r = w.robots[rid]
    r.serving, r.phase, r.goal = pid, R.TO_PICKUP, (51.2, 20.0)


@pytest.mark.parametrize("called", [False, True])
def test_d1_place_is_held_until_unloading_ends_even_if_the_next_job_is_given(called: bool) -> None:
    """(d1)「降ろし始めてから降ろし終えるまで、場所をふさぐ」。台 0・1 が 2 箱ずつで、0 s に同時に着く。番号の若い
    台 0 が 0〜20 s（2 箱 × 10 s）に降ろす。途中（1 s）で台 0 に次の用が付いても、台 1 が始めるのは 20 s。
    拠点に着いた時刻は 0 s で、台 1 が待つ秒は 20 s。始める tick は 41（20.0〜20.5 s）か、ちょうど 20.0 s で終わる 40。"""
    w, phys = _depot(2, 2)
    began = 0
    for n in range(1, 60):
        _go(w, phys, 2)
        if n == 2 and called:
            _call(w, 0, 0)
        if not began and w.robots[1].bin_count == 0:
            began = n
    assert began in (40, 41)
    assert w.traffic.depot_wait_s[1] == pytest.approx(20.0, abs=1e-6)


def test_d2_vehicle_called_away_leaves_the_queue() -> None:
    """(d2)「空くまで拠点で待ち、着いた順に降ろす」。台 0・1・2 が 1 箱ずつで、0 s に着く。台 0 は 0〜10 s に降ろす。
    1 s に、待っていた台 1 が呼び戻されて拠点を出る → 次は台 2 で、10 s から（tick 20 か 21）。"""
    w, phys = _depot(3, 1)
    began = 0
    for n in range(1, 60):
        _go(w, phys, 3)
        if n == 2:
            _call(w, 1, 0)
        if not began and w.robots[2].bin_count == 0:
            began = n
    assert began in (20, 21)
    assert w.traffic.depot_wait_s[2] == pytest.approx(10.0, abs=1e-6)


@pytest.mark.parametrize("y1, want", [(10.9, 2), (11.0, 2), (10.8, 0)])
def test_m2_people_passed_within_one_tick_are_counted(y1: float, want: int) -> None:
    """(m2)「0.5 m 取れずに横を通った人の数」。幅 0.60・全長 0.89（横の範囲 b = 0.945）。向かい合う人 y = 10.0 と 11.8 は、
    台の中心が 11.8 − b = 10.855 から 10.0 + b = 10.945 の間だけ、同時に横に入る（0.9 + 0.6 + 0.9 = 2.4 > 2.0）。
    10.75 → 11.0 は、着いた所は外でも、途中で横を通る → 2 人。10.75 → 10.8 は、まだ届かない → 0。"""
    phys = W.phys_fix(1, (0.6, 0.89))
    w = W.lane_world(phys, "vsp_r20")
    W.enter(w, 0, (4.0, 10.75))
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 11.8))
    w.robots[0].serving = None
    traffic.begin_tick(w, 0.5)
    was = w.traffic.n_forced
    core.moved(w, w.traffic, 0, (4.0, 10.75), (4.0, y1))
    assert w.traffic.n_forced - was == want


def _line(body: str, people: dict[int, tuple[float, float]], y: float) -> tuple:
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, y))
    for pid, (x, yy) in people.items():
        W.walker(w, pid, x, [yy], 6000.0 * W.RATE, 0.0)
    return w, phys


def test_h6_group_beyond_a_group_of_three_is_not_missed() -> None:
    """(h6) 通れない組ごとに 1 人に頼む。w038（b = 0.765、2b = 1.53）。人 1 (3.2, 10)・2 (4.8, 10)・3 (3.2, 11)・4 (4.8, 12.2)。
    人 1・2・3 の組は、人 2 が空ければ通れる（左は 1・3 だけになる）。人 3 と 4 は差 1.2 ≤ 1.53 で、別の通れない組
    → 頼む人は 2 人で、初めが人 2、次が人 3 か 4。"""
    w, _ = _line("w038", {1: (3.2, 10.0), 2: (4.8, 10.0), 3: (3.2, 11.0), 4: (4.8, 12.2)}, 5.0)
    traffic.begin_tick(w, 0.5)
    items = use_ask.plan(w, w.traffic, 0, 2, 5.0, 32.8)
    assert items is not None and len(items) == 2
    assert items[0].pid == 2 and items[1].pid in (3, 4)


def test_p4_person_who_went_to_the_headland_waits_until_the_vehicle_comes_out() -> None:
    """(p4) 枕地へ出て空けた人は、乗り物がその枕地へ出て来るまで待つ。w038。台 (4, 30) は奥の枕地 40 へ抜ける
    （0.25 m/tick で 40 tick 目に着く）。人 1 (3.2, 38.5)・2 (4.8, 38.5) の 1 人が、奥へ空ける。空けて着いた人は、
    台が 40.0 に着く tick までは、その人の着いた所から動かない。"""
    w, phys = _line("w038", {1: (3.2, 38.5), 2: (4.8, 38.5)}, 30.0)
    r = w.robots[0]
    W.place(w, 0, (7.2, 39.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (7.2, 39.0)
    out: int | None = None
    for n in range(1, 60):
        traffic.begin_tick(w, 0.5)
        for q in range(3):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        if r.pos[1] < 40.0 - 1e-6 and out is not None:
            assert w.pickers[out].pos[1] == pytest.approx(40.0), (n, r.pos)
        agents.step_robot(w, 0, phys, 0.5)
        for q in (1, 2):
            if w.pickers[q].pos[1] == pytest.approx(40.0):
                out = q
        if r.pos[1] >= 40.0 - 1e-6:
            break
    assert out is not None and r.pos[1] == pytest.approx(40.0)


@pytest.mark.parametrize("y1, blocked", [(39.5, True), (39.0, False), (38.0, False)])
def test_h1_partner_is_seen_as_soon_as_the_road_ends_beyond_them(y1: float, blocked: bool) -> None:
    """(h1) ①「見ないのは、向かう相手の人（道がその人の手前か真横で終わる時）」「道がその人を通り越す時は、ほかの人と
    同じに見る」。w038（横の範囲 0.765 m）。向かう相手 0 が (3.2, 39.0)、向かいの (4.8, 39.0) に人 1。間は通れない
    （0.9 + 0.38 + 0.9 = 2.18 > 2.0）。台の道 30 → 39.5 は、相手を 0.5 m 通り越す（横の範囲より小さくても、通り越す）
    → 通れない組。39.0（真横）・38.0（手前）で終わる道では、相手を見ないので、人 1 だけ → 通れる。"""
    from src.sim_rt.traffic import loss
    w, _ = _line("w038", {0: (3.2, 39.0), 1: (4.8, 39.0)}, 30.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 39.0)
    traffic.begin_tick(w, 0.5)
    assert loss.leg(w, w.traffic, 0, 2, 30.0, y1).blocked is blocked


def test_h5_h8_forecast_road_is_the_road_that_is_taken() -> None:
    """(h8)「行き先が同じ間は、選んだ渡る通路を変えない」。見込みに使う道も、進む時に選ぶ道と同じでなければ、待つ・後退の
    見込みが、走らない道で出る。通路 5 を渡ると決めた台に、通路 3 を渡る、もっと速い候補（90 s < 100 s）を並べる。
    期待: 見込みも、進む時も、通路 5 の候補。見込みを出しても、覚えは変わらない。"""
    import copy

    from src.sim_rt.traffic import decide, route
    from src.sim_rt.traffic.decide import Cand
    w, _ = _line("w038", {}, 0.0)
    tr = w.traffic
    decide.commit(tr, 0, route.CROSS, ("to", 5, 40.0))

    def opt(k: int, cost: float) -> route.Opt:
        x = 2.0 * k
        line = ((0.0, 0.0), (x, 0.0), (x, 40.0), (20.0, 40.0))
        return route.Opt(Cand(("to", ((k, 40.0),), frozenset()), "detour", cost, cost, False), line, line)

    opts = [opt(3, 90.0), opt(5, 100.0)]
    before = copy.deepcopy(tr.plan)
    job = route.Job((20.0, 40.0))
    assert route.way(w, tr, 0, job, dry=True, opts=list(opts)) is opts[1]
    assert tr.plan == before
    assert route.way(w, tr, 0, job, opts=list(opts)) is opts[1]


def test_h10_leaving_is_chosen_again_when_the_partner_changes() -> None:
    """(h10)「出ると決めたら、枕地へ出るまで選び直さない」は、相手が同じ間の決まり（判断と采配の決め 2026-12-23）。
    台 (4, 14) は、前の相手 1 のために、下の枕地へ出ると決めていた。新しい相手 0（(3.2, 15)・見込んだ場所 17・満杯まで長い）
    の後ろにいて、だれも待たせていない。期待: 出ずに、相手の後ろの待つ所（15 − 0.765 − 0.05 = 14.185）へ。相手が同じなら、
    そのまま枕地（0）へ。"""
    from src.sim_rt.traffic import decide, early
    for other, y in ((1, 14.185), (0, 0.0)):
        w, _ = _line("w038", {}, 14.0)
        W.walker(w, 0, 3.2, [15.0, 16.0, 17.0], 5.0, 0.0)
        w.robots[0].serving, w.robots[0].phase, w.robots[0].goal = 0, R.TO_PICKUP, (3.2, 17.0)
        traffic.begin_tick(w, 0.5)
        decide.commit(w.traffic, 0, early.SPOT, (early.HELD, 0.0, None, other))
        assert early.job_of(w, w.traffic, 0, (3.2, 17.0), 2.0).D == pytest.approx((4.0, y))
