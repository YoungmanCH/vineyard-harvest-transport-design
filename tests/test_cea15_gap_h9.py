"""15-4 の組 A（2 台以上）の場面。値は要件の文からの手計算（書き手 66。2026-12-23）。

幅 0.38 m × 全長 0.53 m（横の範囲 0.265 + 0.5 = 0.765 m）・畝間 2.0 m・台 0.5 m/s・人 0.79 m/s・1 tick 0.5 s。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.state import P, R
from src.sim_rt.traffic import loss, use_wait_est
from tests import _world15 as W

W038 = (0.38, 0.53)

@pytest.mark.parametrize("to, wait", [(21.58, 1.33), (18.42, 100.0 / W.RATE - 0.67)])
def test_h9_vehicle_behind_waits_for_a_person_already_making_way(to: float, wait: float) -> None:
    """(h9) ②「組の中の人が、ほかの台のために、もう空けに歩いている間は、後の台は、残る人に頼まずに待つ」（ユーザー
    判断 2026-12-23）:「待つ」の見込みは「その人が歩き終えて、通れるようになるまで」、「道を空けてもらう」は出さない。
    台 0 は (4, 18.9) から奥へ。y = 20 に、左の人 1（台 1 に頼まれて歩いている）と、右の人 2（摘む）。
    - 歩く先 21.58（台 0 から離れる向き。人 2 から 1.58 > 1.53 で通れる）: 1.58 ÷ 0.79 = 2.0 s。組の横の範囲の
      始まり 19.235 まで 0.335 m = 0.67 s → 失う 1.33 s。
    - 歩く先 18.42（台 0 の方へ来る）: すれ違い終えるのは (1.1 + 0.765) ÷ 1.29 = 1.446 s で、台が走り続ければ 19.623 まで
      進み、横の範囲の端 20.388 に人 2（20）が入る → 安全な側に見て、人 1 は ∞（台は組の手前で止まるので、世界では
      2.0 s で歩き終える）。組が解けるのは、人 2 が 100 kg を摘み終えた時（房は 1 つだけ）− 0.67 s。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r20", r=2)
    w.robots[0].serving = None
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 18.9))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [20.0], 100.0, 0.0)
    tr = w.traffic
    tr.ask[1] = (1, tr.tick, to)
    tr.at[1] = 2                                            # 頼んだ台 1 は、同じ通路の先にいる
    w.robots[1].pos = (4.0, 30.0)
    leg = loss.leg(w, tr, 0, 2, 18.9, 40.0)
    assert leg.blocked and math.isinf(leg.delay_s)
    assert leg.wait_s == pytest.approx(wait)


def test_h9_person_who_stops_before_the_waiting_vehicle_finishes_the_walk() -> None:
    """同じ決まり。台の方へ歩く人でも、歩く先が台の横の範囲の手前なら、止められずに歩き終える（読み手 4e の場面）。
    幅 0.6 m（横の範囲 0.445 + 0.5 = 0.945）。台 0 は y0 = 10 から 20 へ。向かい合う 2 人が y = 15。左の人 1 は 15 → 13.06
    （台の横の範囲の端 10.945 の先）、1.94 ÷ 0.79 = 2.456 s。人 2 との差 1.94 > 1.89 で通れる → 待つ見込み 2.456 s。"""
    from src.sim_rt.traffic import use_wait_est
    phys = W.phys_real("w060", "kg20")
    w = W.lane_world(phys, "vsp_r20", r=2)
    w.robots[0].serving = None
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 10.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [15.0], 100.0, 0.0)
    tr = w.traffic
    tr.ask[1] = (1, tr.tick, 13.06)
    tr.at[1] = 2
    w.robots[1].pos = (4.0, 30.0)
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 10.0, 20.0, [1, 2], []) == pytest.approx(1.94 / 0.79)


@pytest.mark.parametrize("walker, other, wait, delay, person", [
    ((25.0, 26.58), 10.0, None, 0.0, 8.06),
    ((8.6, 12.0), 20.0, None, 3.634, 8.06),
    ((8.6, 12.0), None, 3.634, math.inf, 0.0)])
def test_h9_group_with_a_person_walking_for_another_vehicle_is_waited_for_alone(
        walker: tuple[float, float], other: float | None, wait: float | None, delay: float, person: float) -> None:
    """(h9) ② 頼まずに待つのは、ほかの台のために歩いている人の「組」だけ。同じ通路のほかの組には、頼める。
    幅 0.38 × 0.53 m（b = 0.765）・畝間 2.0 m。台 0 は (4, 7.5) から奥へ通り抜ける。人は 6,000 s 摘み続ける。
    歩いている人の組（y → 歩く先。頼んだ台 1 は (4, 32)）と、だれも頼んでいない組（other）。
    - 頼む組: 1.58 ÷ 0.79 = 2.0 s 歩き、1.0 s の余り、台が 2b ÷ 0.5 = 3.06 s で通り、2.0 s で戻る = 人が 8.06 s。
      台は遅れない（y = 10 でも、範囲の始まり 9.235 まで 3.47 s ≥ 2.0 + 1.0）。
    - 奥の 25 の組: 歩き終える 2.0 s は、着くまでの (24.235 − 7.5) ÷ 0.5 = 33.5 s より早い → 0。
    - 手前の 8.6 の組: 3.4 ÷ 0.79 = 4.304 s − (7.835 − 7.5) ÷ 0.5 = 0.67 s → 3.634 s 待つ（足の遅れは、大きい方）。
    - 頼める組が 1 つも無い時は、「道を空けてもらう」は無い（待つ 3.634 s だけ）。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, 32.0))
    W.enter(w, 0, (4.0, 7.5))
    pids = 1
    for y in (walker[0], other):
        for x in (3.2, 4.8):
            if y is not None:
                W.walker(w, pids, x, [y], 6000.0 * W.RATE, 0.0)
                pids += 1
    tr = w.traffic
    tr.ask[1] = (1, tr.tick, walker[1])
    leg = loss.leg(w, tr, 0, 2, 7.5, 40.0)
    assert leg.blocked
    assert (leg.delay_s, leg.person_s) == (pytest.approx(delay, abs=1e-3), pytest.approx(person, abs=1e-3))
    assert wait is None or leg.wait_s == pytest.approx(wait, abs=1e-3)


@pytest.mark.parametrize("y0, y_end, to, wait", [
    (0.0, 40.0, 0.0, 25.316), (0.0, 40.0, 40.0, 25.316), (5.0, 40.0, 40.0, 25.316),
    (0.0, 30.0, 30.0, math.inf), (5.0, 40.0, 0.0, math.inf)])
def test_h9_person_walking_out_to_the_headland_opens_the_way(y0: float, y_end: float, to: float, wait: float) -> None:
    """(h9) ②「その人が歩き終えて、通れるようになるまで」。幅 1.32 × 2.023 m（人 1 人の横も通れない。b = 1.5115）・畝間
    2.5 m。人 1 は y = 20 から、台 1 のために歩いている。
    - 枕地（0・40）は通路の外なので、着けば通れる: 20 ÷ 0.79 = 25.316 s。台 0 が、同じ枕地（入口）にいる時も同じ。
    - 歩く先 30 が、台 0 の道（〜30）の中なら、着いても通れない → ∞。
    - 台 0 が通路の中（5.0）にいて、人が台の後ろの枕地 0 へ歩く時は、横を通れず、台が動かない限り歩き終えない → ∞。"""
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r25", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 1, 3.95, [20.0], 6000.0 * W.RATE, 0.0)
    tr = w.traffic
    w.robots[1].pos, tr.at[1] = (5.0, 10.0 if to > 20.0 else 30.0), 2
    tr.ask[1] = (1, tr.tick, to)
    got = use_wait_est.group_wait_s(w, tr, 0, 2, y0, y_end, [1], [])
    assert got == pytest.approx(wait, abs=1e-3)


@pytest.mark.parametrize("y0, far, py, to, near, extra, wait", [
    (23.64, True, 20.4, 22.88, 21.3, None, 3.139), (22.4, True, 20.4, 22.88, 21.3, None, math.inf),
    (23.64, True, 20.4, 22.88, 21.3, 23.5, math.inf),
    (24.15, True, 20.4, 22.88, 21.3, 23.0, math.inf),
    (5.0, False, 20.0, 0.0, 20.5, 8.0, 25.316), (5.0, False, 20.0, 0.0, 20.5, 5.3, 25.316),
    (5.0, False, 20.0, 0.0, 20.5, 10.5, math.inf)])
def test_h9_oncoming_person_is_waited_for_when_the_vehicle_can_pass_beside(
        y0: float, far: bool, py: float, to: float, near: float, extra: float | None,
        wait: float) -> None:
    """(h9) ②「その人が歩き終えて、通れるようになるまで」。台の方へ歩いて来る人も、台の横を通れる間は、歩き終える。
    幅 0.38 m・畝間 2.0 m（人 1 人の横は通れる: 0.9 + 0.38 = 1.28 ≤ 2.0。人と向かいの箱の間は通れない。b = 0.765）。
    人 1（右）は、台 1 のために py から to へ歩く。箱（左）は near と、組の外の extra。台 0 は y0 から人の方へ走る。
    すれ違うのは、(|y0 − py| − 0.765) ÷ (0.79 + 0.5) s（1 tick = 0.5 s 早く会う分を引く）から
    (|y0 − py| + 0.765) ÷ 1.29 s（歩き終える方が先なら、そこ）まで。その間に台の中心がいる範囲 ± 0.765 に箱があれば ∞。
    - 23.64・箱なし: 1.919 − 0.5 = 1.419 s 〜 3.105 s → 台は 22.931 〜 22.088。範囲 21.323 〜 23.696 に箱 21.3 は
      無い → 2.48 ÷ 0.79 = 3.139 s。箱 23.5 があれば、範囲の中 → ∞。
    - 22.4: 0.957 − 0.5 = 0.457 s → 台は 22.171 〜 21.328。範囲 20.563 〜 22.936 に箱 21.3 → ∞。
    - 24.15・箱 23.0: 今の横の範囲（23.385 〜）に歩く先 22.88 は無いが、台が進んで会う。2.314 − 0.5 = 1.814 s 〜
      3.139 s → 台は 23.243 〜 22.580。範囲 21.815 〜 24.008 に箱 23.0 → ∞。
    - 台 5・人 20 → 0: 11.035 − 0.5 = 10.535 s 〜 12.221 s → 台は 10.267 〜 11.110。範囲 9.502 〜 11.875 に、
      箱 8.0・5.3 は無い → 20 ÷ 0.79 = 25.316 s。箱 10.5 は中 → ∞。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 1, 4.8, [py], 6000.0 * W.RATE, 0.0)
    W.enter(w, 0, (4.0, y0), far=far)
    tr = w.traffic
    w.robots[1].pos, tr.at[1] = (4.0, 19.6 if far else 30.0), 2
    tr.ask[1] = (1, tr.tick, to)
    w.ground.append(W.crate(0, (3.2, near)))
    if extra is not None:
        w.ground.append(W.crate(1, (3.2, extra)))
    run = (y0 - near if far else py - y0) - 0.765              # 組の近い端の、横の範囲まで走る [m]
    want = wait if wait == math.inf else max(0.0, wait - run / 0.5)
    assert loss.leg(w, tr, 0, 2, y0, 0.0 if far else 40.0).wait_s == pytest.approx(want, abs=1e-3)


@pytest.mark.parametrize("ahead, wait", [(None, 25.316), (6.0, math.inf)])
def test_h9_oncoming_person_is_stopped_beside_a_vehicle_held_by_a_group_ahead(
        ahead: float | None, wait: float) -> None:
    """(h9) ② 前に通れない組がいて、台がその手前で止まる時。幅 0.38 m・畝間 2.0 m（b = 0.765）。台 0 は y = 5 から奥へ。人 1 は
    右 y = 20 から枕地 0 へ歩き（20 ÷ 0.79 = 25.316 s）、箱（左 y = 20.5）と組を作る。組の外の箱（左 y = 5.3）は、台が
    走れば会う前に通り過ぎるが、前の組（人 2 右 6.2・箱 左 6.0）の手前 6.2 − 0.765 = 5.435 で台が止まれば、台の横に
    残る（5.3 は 4.670 〜 6.200 の中）。人 1 は、そこで止められる → ∞。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 1, 4.8, [20.0], 6000.0 * W.RATE, 0.0)
    W.enter(w, 0, (4.0, 5.0))
    tr = w.traffic
    w.robots[1].pos, tr.at[1] = (4.0, 30.0), 2
    tr.ask[1] = (1, tr.tick, 0.0)
    around = [(20.5, False, False), (5.3, False, False)]
    if ahead is not None:
        around += [(ahead, False, False), (6.2, True, True)]
    people = use_wait_est.members(w, tr, 0, 2, [1])
    got = use_wait_est.group_wait_of(tr, 0, 5.0, 40.0, people, [(20.5, False)], around)
    assert got == pytest.approx(wait, abs=1e-3)
