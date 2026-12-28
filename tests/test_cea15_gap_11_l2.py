"""15-4 の、守るテストの無かった 3 つの決まり（書き手 11。2026-12-23）。

1. (l2) 入口の 1 歩めで人に止められた先頭の台は、待つ順を失わない（`cars._go`）。
2. (h5) 通路の中で、進みも頼みもしていない tick には、「道を空けてもらう」を続けると決めない（`route.entered`）。
3. (h5) 見込みを出すだけの時も、通り終えた足の落ちた「今の道」を、今の道と見る（`route.way` の `_carry`）。
期待は、計画書 §2 の文と §3 の寸法から、先に手で計算した。
"""
from __future__ import annotations

import copy

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.traffic import decide, route
from src.sim_rt.traffic.decide import Cand
from tests import _world15 as W
from tests import _world15_more as M


def test_l2_first_vehicle_stopped_by_people_at_its_first_step_keeps_its_turn() -> None:
    """幅 0.60 × 0.89 m（横の範囲 0.89 ÷ 2 + 0.5 = 0.945）・畝間 2.0 m（すれ違えない: 1.2 + 1.1 = 2.3 > 2.0）・3 台。
    1 tick に、台 0.25 m・人 0.395 m。台 2 が通路 2 の中 (4, 39.75)。台 1 は入口 (4, 0) で 1 tick 目から待つ。台 0 は
    (3, 0) から、2 tick 目に来る。並ぶ所は 4 − 1.39 = 2.61 で、もうそれより近い → 3.0 のまま（(l3)）。先頭は台 1（(l2)）。
    - 10 tick 目に台 2 が奥の枕地へ出る。その後、向かい合う 2 人を y = 0.6 に置く（両側の人は 0.9 + 0.60 + 0.9 = 2.4 >
      2.0 で通れない。1 人なら 0.9 + 0.60 + 0.3 = 1.8 で通れる）。
    - 11 tick 目: 台 1 は、入口で 2 人とも横にいる（差 0.6 ≤ 0.945）ので、1 歩めで止められ、1 人に頼む。
    - 12 tick 目: 頼まれた人は 0.995。台が 0.25 へ進むと、範囲は 0.25 + 0.945 = 1.195 まで → まだ 2 人とも横。止まる。
    - 13 tick 目: 頼まれた人は 1.39 > 1.195 → 横は 1 人。台 1 が入る: (4, 0.25)。14 tick 目からも 0.25 ずつ（人の方が速い）。
    - 台 0 は、台 1 が入る 13 tick 目まで 3.0 のまま（台 0 が先に動く）。14 tick 目から先頭なので進み、17 tick 目に入口
      (4, 0)。台 1 が中にいる間は入らない（(l1)）。
    台 1 が、止められた 11 tick 目に順を失うと、12 tick 目から台 0 が先頭になって進む。"""
    phys = W.phys_fix(1, (0.60, 0.89))
    w = M.free_world(phys, "vsp_r20", 3)
    W.enter(w, 2, (4.0, 39.75))
    r0, r1, r2 = w.robots
    r0.pos, r1.pos = (3.0, 0.0), (4.0, 0.0)
    goal = (4.0, 10.0)
    for n in range(1, 21):
        if n == 11:
            W.place(w, 0, (3.2, 0.6))
            W.place(w, 1, (4.8, 0.6))
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        if n >= 2:
            r0.pos, _ = traffic.drive(w, 0, goal, 0.25, stop=0.0)
        r1.pos, _ = traffic.drive(w, 1, goal, 0.25, stop=0.0)
        if n == 10:
            r2.pos, _ = traffic.drive(w, 2, (4.0, 40.0), 0.25, stop=0.0)
            assert W.at(r2.pos, 4.0, 40.0)
        assert W.at(r1.pos, 4.0, 0.25 * max(0, n - 12)), (n, r1.pos)
        assert W.at(r0.pos, min(4.0, 3.0 + 0.25 * max(0, n - 13)), 0.0), (n, r0.pos)
    st = W.stats(w)
    assert st.n_step_back == 1 and st.max_in_segment == 1 and st.n_forced == 0


def _opt(name: tuple, asks: frozenset[int], kind: str, cost: float, base: bool = False) -> route.Opt:
    """名前 name・見込み cost の道の候補。折れ線は、どれも通路 2 の中の同じ足（選ぶ所は、折れ線を読まない）。"""
    line = ((4.0, 10.0), (4.0, 30.0))
    return route.Opt(Cand(("to", name, asks), kind, cost, cost, base), line, line, asks=asks)


@pytest.mark.parametrize("was_in, moved, asked, keeps", [
    (True, False, False, False),                # 中にいて、進まず、頼みも出していない: 決めない
    (True, True, False, True),                  # 進み始めた
    (True, False, True, True),                  # もう頼みを出した
    (False, False, False, True)])               # この tick に、枕地から入った
def test_h5_asking_is_kept_only_after_the_vehicle_starts(was_in: bool, moved: bool, asked: bool,
                                                         keeps: bool) -> None:
    """(h5)「頼んだら、選び直さない」は、通路の中では、進み始めた台か、もう頼みを出した台だけ。
    台 0 は通路 2 の中。「頼む」（50 s）を選んだ tick の次に、反対へ出て回る道が 40 s になる。
    期待: 続けると決めていれば「頼む」のまま。決めていなければ、短い 40 s の道。"""
    w = M.free_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", 1)
    W.enter(w, 0, (4.0, 10.0))
    tr = w.traffic
    assert tr is not None and tr.at[0] == 2
    ask = _opt(((2, 40.0),), frozenset({2}), "ask", 50.0, True)
    if asked:
        tr.asking[0] = {1: 12.0}
    route.entered(tr, 0, ask, 2 if was_in else None, moved)
    around = _opt(((2, 0.0), (3, 40.0)), frozenset(), "detour", 40.0)
    got = route.way(w, tr, 0, route.Job((4.0, 40.0)), opts=[ask, around])
    assert got is (ask if keeps else around)


def test_h5_forecast_knows_the_way_being_taken_after_a_leg_is_passed() -> None:
    """(h5)「同じ時間の時は、今やっている事を続ける」。見込みに使う道も、進む時に選ぶ道と同じ。
    今の道 = 通路 3 を奥へ渡り、奥から通路 5 へ入る。渡り終えたので、残りの名前は「奥から通路 5 へ入る」だけになる。
    手前から入る道（土台の道）と、同じ 100 s で並ぶ。
    期待: 見込みも、進む時も、今の道の残り（奥から）。名前を付け替えないと、今の道が分からず、「待つ → 回る」の順で、
    手前から入る道になる。見込みを出しても、覚えは変わらない。"""
    w = M.free_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", 1)
    tr = w.traffic
    assert tr is not None
    none: frozenset[int] = frozenset()
    far, near = (5, ("in", -1.0)), (5, ("in", 1.0))
    job = route.Job((10.0, 20.0))
    before_leg = _opt(((3, 40.0), far), none, "detour", 100.0)
    assert route.way(w, tr, 0, job, opts=[before_leg]) is before_leg      # 渡る前に選んだ道
    decide.forget(tr, 0, route.CROSS)                                     # 渡り終えた
    from_near = _opt((near,), none, "wait", 100.0, True)
    from_far = _opt((far,), none, "detour", 100.0)
    memo = copy.deepcopy(tr.plan)
    assert route.way(w, tr, 0, job, dry=True, opts=[from_near, from_far]) is from_far
    assert tr.plan == memo
    assert route.way(w, tr, 0, job, opts=[from_near, from_far]) is from_far
