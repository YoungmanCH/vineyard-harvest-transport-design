"""15-4 の組 A（2 台以上）の場面。値は要件の文からの手計算（書き手 66。2026-12-23）。

幅 0.38 m × 全長 0.53 m（横の範囲 0.265 + 0.5 = 0.765 m）・畝間 2.0 m・台 0.5 m/s・人 0.79 m/s・1 tick 0.5 s。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt import agents, traffic
from src.domain.ports import PhysicsParams
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import fleet
from src.sim_rt.traffic.core import Ahead
from tests import _world15 as W

W038 = (0.38, 0.53)


@pytest.mark.parametrize("state, leave", [("waits", 33.06), ("blocked", math.inf),
                                          ("asked", math.inf), ("displaced", math.inf), ("leaves", 3.06)])
def test_h15_vehicle_waiting_for_a_fill_leaves_after_the_fill(state: str, leave: float) -> None:
    """(h15)「通路の中で、相手の満杯を待って止まっている台は、満杯までの残り + 交換の残り」+ 横の範囲 × 2 を走る
    時間。台 1 は (4, 15) で、人 1（箱の残り 20 s 分）の満杯を待つ。
    - waits: 20 + 交換 10 + 2 × 0.765 ÷ 0.5 = 33.06 s。
    - blocked: 人 1 が乗り物のために歩けずにいる間は、満杯が来ない → ∞（判断と采配の決め 2026-12-23）。asked（道を
      空けている）・displaced（空けた後で、まだ戻っていない）も、(h9) ② と同じに ∞。
    - leaves: 枕地へ出ると決めた台は 0（歩けずにいる事より先に見る）→ 3.06 s。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, 15.0))
    W.walker(w, 1, 3.2, [13.8 + 0.5 * i for i in range(14)], 10 * W.RATE, w.box_kg - 20.0 * W.RATE)
    r, tr = w.robots[1], w.traffic
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.2, 14.8)
    tr.path.pop(1, None)
    traffic.begin_tick(w, 0.5)                  # engine の順: 待つ所に着いた（行く手が無い）次の tick の頭に、満杯を待つ台と控える
    assert tr.stood.get(1) == (tr.at[1], 1)
    if state in ("blocked", "leaves"):
        tr.blocked_tick[1] = tr.tick
    if state == "asked":
        tr.ask[1] = (0, tr.tick, 12.0)
    if state == "displaced":
        tr.displaced[1] = (3.2, 13.8)
    if state == "leaves":
        tr.back[1] = (2, 40.0)
    assert fleet._leave_s(w, tr, 1, 0, 0.0, [1]) == pytest.approx(leave)


def test_h15_vehicle_beside_a_waiting_one_backs_off_when_the_partner_cannot_walk() -> None:
    """3 者の待ち合い（R/66/two_cars_stuck。直す前は、いつまでも動かない）: 台 1 は人 1 の満杯を待って、進む先に
    立つ。台 0 は (3.2, 36) の満杯の人へ行く途中、台 1 と並ぶため、向かいの人 2 の横を通れずに止まる。人 1 は台 0 の
    横に入れず、次の房へ歩けない → 満杯が来ない → 台 0 は、待たずに反対の枕地へ出る。
    期待: 2 台とも、350 s のうちに受け取る。止まり続けない（人 1 が次の房へ歩けない tick が、続けて 60 を超えない）。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, 13.0))
    W.enter(w, 0, (4.0, 10.0))
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 3.2, [13.8 + 0.5 * i for i in range(14)], 10 * W.RATE, w.box_kg - 20.0 * W.RATE)
    w.pickers[1].pos, w.pickers[1].phase = (3.2, 10.8), P.MOVING
    W.walker(w, 2, 4.8, [14.3], 3000 * W.RATE, 0.0)
    for rid in (0, 1):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
    got: set[int] = set()
    still = worst = 0
    for n in range(1, 701):
        y = w.pickers[1].pos[1]
        walking = w.pickers[1].phase is P.MOVING
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        still = still + 1 if walking and w.pickers[1].pos[1] == y else 0
        worst = max(worst, still)
        got |= {rid for rid in (0, 1) if w.robots[rid].bin_count}
    assert got == {0, 1} and worst <= 60, (got, worst)


def _idle(size: tuple[float, float], n: int = 2) -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=n)
    for q in w.pickers:
        q.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    return w, phys


def test_l2_vehicle_waiting_for_people_at_the_entrance_keeps_its_turn() -> None:
    """(l2) 待つ順は来た順。(l3) 同じ入口で待つ台は、同じ点に重ならず、全長 + 0.5 m 後ろに並ぶ。幅 0.60 × 0.89 m。
    台 1 は、入口 (4, 0) で、y = 0.9 の向かい合う 2 人（1 人はあと 2 s で摘み終えて去る）を待つ。台 0 は (3, 0) から同じ
    入口へ来る。並ぶ所は 4 − 1.39 = 2.61 で、もうそれより近い → その場で止まる（下がらない）。
    期待: 1 tick 目は、台 0 が台 1 より先に動くので、順にだれもいず、3.25 へ。その後、台 1 が入る tick まで 3.25 のまま。
    通路へ先に入るのは台 1。その後、台 0 は先頭なので入口 (4, 0) まで進み、台 1 が中にいる間は入らない（(l1)）。"""
    w, phys = _idle((0.60, 0.89))
    W.walker(w, 2, 3.2, [0.9], 6000 * W.RATE, 0.0)
    W.walker(w, 3, 4.8, [0.9, 5.2], 2 * W.RATE, 0.0)
    for pid, x, y in ((0, 3.2, 20.0), (1, 4.8, 14.0)):
        W.place(w, pid, (x, y), phase=P.WAITING)
        w.pickers[pid].crate_kg = w.box_kg
    for rid, x in ((0, 3.0), (1, 4.0)):
        r = w.robots[rid]
        r.pos, r.serving, r.phase = (x, 0.0), rid, R.TO_PICKUP
    entered = 0
    for n in range(1, 31):
        traffic.begin_tick(w, 0.5)
        for pid in range(4):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        want = 3.25 if not entered else min(3.25 + 0.25 * (n - entered), 4.0)
        assert W.at(w.robots[0].pos, want, 0.0), (n, w.robots[0].pos)
        entered = entered or (n if w.robots[1].pos[1] > 0.0 else 0)
    assert entered > 0


@pytest.mark.parametrize("busy, back", [(True, True), (False, False)])
def test_h13_backing_vehicle_looks_at_the_rest_of_its_own_way(busy: bool, back: bool) -> None:
    """(h13) 後退をやめるのは「元の道のうち、今いる通路の残り全部を、人・箱でも、ほかの台でも、止まらずに進める時」。
    台 0 (4, 5) は、(3.2, 34) の人へ行く途中で、手前の枕地へ後退している。y = 30 に、向かい合って 500 s 交換中の 2 人
    （0.9 + 0.38 + 0.9 = 2.18 > 2.0 で通れない。頼めない）がいる間は、後退を続ける（今選ぶ道が、手前へ出て回る道でも、その
    手前側が空いている事では、やめない）。2 人がいなければ、やめて、元の道へ戻る。"""
    w, _ = _idle((0.38, 0.53))
    W.enter(w, 0, (4.0, 5.0))
    if busy:
        for pid, x in ((1, 3.2), (2, 4.8)):
            W.walker(w, pid, x, [30.0], 6000 * W.RATE, 0.0)
            w.pickers[pid].phase, w.pickers[pid].busy_s = P.EXCHANGING, 500.0
    W.place(w, 0, (3.2, 34.0), phase=P.WAITING)
    r, tr = w.robots[0], w.traffic
    r.serving, r.phase = 0, R.TO_PICKUP
    traffic.begin_tick(w, 0.5)
    tr.back[0] = (2, 0.0)
    r.pos, _ = traffic.drive(w, 0, (3.2, 34.0), 0.25, stop=2.0)
    assert (0 in tr.back) is back
    assert W.at(r.pos, 4.0, 4.75 if back else 5.25)


@pytest.mark.parametrize("extra, out", [(19.21, None), (19.19, 0.0)])
def test_h15_wait_is_measured_from_the_start_of_the_range(extra: float, out: float | None) -> None:
    """(h15) 待つ分 = 通れるようになるまで − 通れない所の横の範囲の始まり（機体の中心が入る所。刻みで止まる所ではない）
    まで走る時間。w060。台 0 は 9.6 で、台 1（荷役の残り 16.22 s）のために止まっている。離れるまで = 16.22 + 2 × 0.945 ÷ 0.5
    = 20.0 s。始まりは 10.0（0.4 m 先 = 0.8 s）→ 19.2 s。回る余分が 19.21 s なら待ち、19.19 s なら手前へ出る。"""
    w, _ = _idle((0.60, 0.89))
    W.enter(w, 1, (4.0, 11.39))
    tr, r = w.traffic, w.robots[0]
    r.pos, tr.at[0] = (4.0, 9.6), 2
    w.robots[1].busy_s = 16.22
    tr.car_hold[0] = fleet.CarHold(tr.tick - 1, tr.tick - 1, (1,), True, 2, 10.0, 20.0, -1)
    assert fleet.retreat(w, tr, 0, True, extra) == out


@pytest.mark.parametrize("order, count", [((0, 1, 0, 1), 2), ((0, 0), 1)])
def test_p4_walking_person_counts_once_for_each_vehicle(order: tuple[int, ...], count: int) -> None:
    """(p4)「歩いて行く先のある人の回数は、行く先へ着くまで、同じ乗り物のためには 1 回」。人 1 は (3.2, 10) から、次の房
    (3.2, 30) へ歩く途中（20 m ÷ 0.79 = 25 s）。同じ通路の先（y = 36・38）の台 0・1 が、間を空けて順に頼む（頼みは、
    頼み直さなければ次の tick まで。3 tick ごとに頼む = 前の頼みは終わっている）。
    期待: 台 0 → 1 → 0 → 1 でも、台ごとに 1 回 = 2 回。台 0 → 0 は 1 回。どちらも 6 s 以内で、行く先に着く前。"""
    w, phys = _idle((0.38, 0.53))
    for rid, y in ((0, 36.0), (1, 38.0)):
        W.enter(w, rid, (4.0, y))
    W.walker(w, 1, 3.2, [30.0], 6000 * W.RATE, 0.0)
    p, tr = w.pickers[1], w.traffic
    p.pos, p.phase = (3.2, 10.0), P.MOVING
    for n in range(3 * len(order)):
        traffic.begin_tick(w, 0.5)
        if n % 3 == 0:
            tr.ask[1] = (order[n // 3], tr.tick, 25.0)
        agents.step_picker(w, 1, phys, n * 0.5, 0.5)
    assert p.pos[1] < 30.0
    assert W.stats(w).n_step_back == count


def test_p4_person_who_made_way_stays_while_another_vehicle_stands_beside() -> None:
    """(p4)「その人は、乗り物が、残った人の横を通り過ぎるまで、着いた所で待つ」。着いた所の横に、ほかの台が立っていても同じ。
    幅 0.38 m・畝間 2.0 m。台 0 (4, 13) は奥 (4, 39) へ走る途中。人 2 は、台 0 に頼まれて (4.8, 14.3) から 15.38（残る人 1
    (3.2, 13.8) から 2 × 0.765 + 0.05 m 先）へ空けた所で、頼みは終わっている。台 1 は (4, 15.12) に止まっている。
    人 2 が 1 歩戻ると 15.38 − 0.395 = 14.985 で、人 1 と 1.185 m ≤ 1.53 m = 通れない組に戻る → 15.38 で待つ。
    台 1 がいない時も、同じ。"""
    for other in (False, True):
        w, phys = _idle(W038)
        W.enter(w, 1, (4.0, 15.12))
        if not other:
            w.robots[1].pos = (0.0, 0.0)
            w.traffic.at[1] = None
        W.enter(w, 0, (4.0, 13.0))
        W.walker(w, 1, 3.2, [13.8], 6000 * W.RATE, 0.0)
        W.walker(w, 2, 4.8, [14.3], 6000 * W.RATE, 0.0)
        p, tr = w.pickers[2], w.traffic
        tr.displaced[2], p.pos = (4.8, 14.3), (4.8, 15.38)
        tr.path[0] = Ahead(2, 39.0, True, 0.0, False, False, 0.0, tr.tick)
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 2, phys, 0.0, 0.5)
        assert W.at(p.pos, 4.8, 15.38), (other, p.pos)


def test_h15_vehicle_does_not_back_off_from_one_that_has_moved_on() -> None:
    """(h15) 止めた台が、もう先へ動いて止めていなければ、下がらない（台 0 は台 1 より先に動くので、前の tick に止めた
    台が、その tick の内に離れる事がある）。台 1 は (4, 16.80) で人 1 の満杯を待ち、人 1 (3.2, 15.98) は乗り物のために
    歩けずにいる（離れる見込みは ∞）。台 0 は 15.0 で、前の tick に 15.22 へ進めず止まった。人 1 と台 1 の差は 0.82 で、
    台 1 の横の範囲 0.765 の外 = 2 台は同じ人を挟まない。台どうしの差は 1.58 で、並ぶ 0.53 + 0.5 = 1.03 より遠い。
    期待: 余分が 60 s でも下がらない。台 1 が 16.66（差 0.68 < 0.765）なら、まだ止めているので、手前（0）へ下がる。"""
    for y1, out in ((16.80, None), (16.66, 0.0)):
        w = _held_pair(15.0, y1, {1: 15.98})
        tr, r = w.traffic, w.robots[1]
        r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.2, 15.98)
        tr.path.pop(1, None)
        traffic.begin_tick(w, 0.5)              # engine の順: 行く手の無い台 1 を、次の tick の頭に、満杯を待つ台と控える
        assert tr.stood.get(1) == (tr.at[1], 1)
        tr.blocked_tick[1] = tr.tick
        t, cy = tr.tick, 15.98 - 0.765 + 1e-6
        tr.car_hold[0] = fleet.CarHold(t - 1, t - 1, (1,), True, 2, cy, math.inf, -1)
        assert fleet.retreat(w, tr, 0, True, 60.0) == out, y1


@pytest.mark.parametrize("case, out", [("ring", 40.0), ("left", None), ("one side", None)])
def test_h13_ring_counts_only_vehicles_that_still_block(case: str, out: float | None) -> None:
    """(h13) 輪は、今もまだ互いに止めている台だけでたどる。2 台は向かい合い、台 0 (4, 10.25) は奥へ、台 1 (4, 11.0) は手前へ
    行く。左の面に人 1 (3.2, 10) と人 2 (3.2, 11.2)。台 0 は人 2 の横に入る 10.435 で、台 1 は人 1 の横に入る 10.765 で、
    止まっている（止まり始めた tick は同じ）。1 人の横に 2 台は並べない（2.46 > 2.0）。
    - ring: どちらもまだ止めている → 後から止まった方（同じ tick なので番号の大きい台 1）が、奥（40）へ出る。
    - left: 台 0 が 8.9 まで離れた。横の範囲 [8.135, 9.665] に人 1 はいない → 台 1 は出ない。
    - one side: 人 2 が (3.2, 20) へ行き、台 1 は、もう台 0 を止めていない → 輪でない。台 1 は、台 0 が離れるまでの
      5 s + 3.06 s と、回る余分 ∞ を比べて待つ。"""
    y2 = 20.0 if case == "one side" else 11.2
    w = _held_pair(8.9 if case == "left" else 10.25, 11.0, {1: 10.0, 2: y2})
    tr = w.traffic
    t = tr.tick
    tr.car_hold[0] = fleet.CarHold(t - 1, t, (1,), True, 2, 10.435 + 1e-6, 5.0, -1)
    tr.car_hold[1] = fleet.CarHold(t - 1, t - 1, (0,), True, 2, 10.765 - 1e-6, 5.0, -1)
    assert fleet.retreat(w, tr, 1, False, math.inf) == out


@pytest.mark.parametrize("case, end", [("clear", 10.25), ("person", 10.0), ("car", 9.75)])
def test_h15_backs_off_only_when_a_vehicle_stops_the_next_step(case: str, end: float) -> None:
    """(h15) 下がるのは、この tick の 1 歩を、今も台が止めている時だけ。台 0 (4, 10.0) は奥の箱へ行く。すぐ後ろの台 1
    (4, 9.8) は、人 2 (3.2, 9.6) の満杯を待ち、人 2 は乗り物のために歩けない（離れる見込み ∞）。前の tick に、台 0 は台 1 の
    ために 10.0 で止まった。1 人の横に 2 台は並べない（2.46 > 2.0）。横の範囲は中心 ± 0.765。
    - clear: 前には誰もいない。横の人 2 と台 1 は後ろ → 10.25 へ進む。
    - person: 前の左右に人 1 (3.2, 10.5) と人 3 (4.8, 10.5)。両側の人の間は、1 台だけでも通れない（2 人の間に要る幅は
      (0.3 + 0.55) × 2 + 0.38 = 2.08 > 2.0）→ 人のために止まる。下がらない。
    - car: 台 1 (4, 10.9) と人 2 (3.2, 10.7) が、どちらも前にいる → 台 1 のために止まり、手前（9.75）へ下がる。"""
    y1, y2 = (10.9, 10.7) if case == "car" else (9.8, 9.6)
    w = _held_pair(10.0, y1, {1: 10.5, 2: y2} if case == "person" else {2: y2})
    if case == "person":
        W.place(w, 3, (4.8, 10.5))
    tr, r0, r1 = w.traffic, w.robots[0], w.robots[1]
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, (3.2, 36.0)
    r1.serving, r1.phase, r1.goal = 2, R.TO_PICKUP, (3.2, y2)
    tr.path.pop(1, None)
    traffic.begin_tick(w, 0.5)
    tr.blocked_tick[2] = tr.tick
    t = tr.tick
    tr.car_hold[0] = fleet.CarHold(t - 1, t - 1, (1,), True, 2, 10.0, math.inf, -1)
    agents.step_robot(w, 0, W.phys_fix(1, W038), 0.5)
    assert W.at(r0.pos, 4.0, end) and (0 in tr.back) == (case == "car"), r0.pos


def _held_pair(y0: float, y1: float, people: dict[int, float]) -> World:
    """畝間 2.0・幅 0.38 の通路 2 に、台 0 と台 1（中心 y0・y1）、左の面に人（番号: y）。"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, y1))
    W.enter(w, 0, (4.0, y0))
    for pid, y in people.items():
        W.place(w, pid, (3.2, y))
    return w
