"""cea15 F30: 人を通した輪（計画書 15-sim-fixes/F30-wait-through-a-person.md §6 の手計算）。

世界は tests/_world15 の 60 × 40 m の垣根（畝間 2.5 m）。通路 2 の中心は x = 5.0、面は 3.95 と 6.05。台は幅 0.58 m・長さ 1.4 m、20 kg の箱。
台 1 は人 1 の箱を取りに下る。その先で、台 2 が人 2 の満杯を待って止まっている。人 2 は、台 1 のために次の房へ歩けない。
"""
import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import cars, decide, fleet
from src.sim_rt.traffic.fleet_state import CarHold
from tests import _world15 as W

K = 2
SIZE = (0.58, 1.4)                                     # 5 箱を積む機体（本番で詰まった物）。横の範囲 1.4 ÷ 2 + 0.5 = 1.2 m


def book(blocker: int = 1, late: int = 0):
    """覚えだけを手で置いた世界: 台 2 は人 2 の満杯を待って止まり、人 2 は台 blocker に歩きを止められている（late tick 前）。"""
    w = W.lane_world(W.phys_fix(5, SIZE), r=4)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    W.walker(w, 2, 3.95, [13.48, 13.18], 2.0, 10.0, P.MOVING)
    w.pickers[2].pos = (3.95, 13.78)
    for q, y in ((1, 13.25), (2, 12.23), (3, 15.0)):
        w.robots[q].pos, w.robots[q].phase, w.robots[q].serving = (5.0, y), R.TO_PICKUP, q
        tr.at[q] = K
    tr.stood[2] = (K, 2)
    tr.blocked_tick[2] = tr.tick
    tr.blocked_by[2] = (tr.tick - late, (blocker,))
    return w, tr


def hold(tr, by: tuple[int, ...], late: int = 0) -> CarHold:
    return CarHold(tr.tick - 5, tr.tick - late, by, True, K, 13.0, 131.5)


def test_the_robot_that_stops_the_person_is_in_the_ring():
    w, tr = book()
    assert fleet._fill_wait_s(w, tr, 2) == fleet.INF
    assert fleet._starves(w, tr, 1, [2])                   # 台 1 → 台 2 → 人 2 → 台 1
    assert not fleet._starves(w, tr, 3, [1])               # 台 3 は待つだけ（人 2 を止めていない）
    tr.car_hold[3] = hold(tr, (2,))
    assert fleet._starves(w, tr, 1, [3])                   # 台 3 を通しても、同じ輪


@pytest.mark.parametrize("why", ["ほかの台が止めている", "もう止めていない", "相手は満杯で待つ", "台 2 は後退の途中", "待つ相手が違う"])
def test_no_ring_when_a_link_is_missing(why):
    w, tr = book(3 if why == "ほかの台が止めている" else 1, 1 if why == "もう止めていない" else 0)
    if why == "相手は満杯で待つ":
        w.pickers[2].phase = P.WAITING
    if why == "台 2 は後退の途中":
        tr.back[2] = (K, 0.0)
    assert not fleet._starves(w, tr, 1, [3] if why == "待つ相手が違う" else [2])


def test_both_robots_leave_when_both_stop_the_person():
    """人 2 を台 1 と台 3 が止めていて、台 3 も台 2 を待つ。どちらか 1 台が残れば人 2 は歩けないので、どちらから見ても輪。"""
    w, tr = book()
    tr.blocked_by[2] = (tr.tick, (1, 3))
    assert fleet._starves(w, tr, 1, [2]) and fleet._starves(w, tr, 3, [2])


@pytest.mark.parametrize("late, small, large", [(0, True, True), (1, False, True), (2, False, False)])
def test_only_the_holds_of_robots_that_have_not_moved_yet_may_be_one_tick_old(late, small, large):
    """台は番号順に動く。小さい番号の台 1 は、この tick にもう動いたので、前の tick の覚えは消えた物。大きい番号の台 3 は、まだ使える。"""
    w, tr = book(3)
    tr.car_hold[1] = hold(tr, (2,), late)
    assert fleet._starves(w, tr, 3, [1]) is small          # 台 3 → 台 1 → 台 2 → 人 2 → 台 3
    w, tr = book(1)
    tr.car_hold[3] = hold(tr, (2,), late)
    assert fleet._starves(w, tr, 1, [3]) is large          # 台 1 → 台 3 → 台 2 → 人 2 → 台 1


def scene(behind: bool):
    """詰まった場面: 台 3 は台 1 の後ろで、手前の人 3 の箱を取りに下る（behind が偽なら、台 3 は拠点にいて来ない）。人 3 は満杯で
    待っているので、台 1 は、手前から入り直す道も通れない（回る時の余分が ∞）。人 1・3 は満杯、人 2 の次の房は 13.48（2 kg を
    摘むのに 2 ÷ (70 ÷ 3600) = 102.9 s）。"""
    phys = W.phys_fix(5, SIZE)
    w = W.lane_world(phys, r=4)
    w.robots[0].serving, w.robots[0].phase = None, R.IDLE
    for p in w.pickers:
        p.phase = P.DONE
    for q, y in ((2, 12.23), (1, 13.25), (3, 15.0))[:3 if behind else 2]:
        W.enter(w, q, (5.0, y), far=True)
    W.walker(w, 1, 3.95, [11.97, 11.67], 2.0, w.box_kg, P.WAITING)
    W.walker(w, 2, 3.95, [13.48, 13.18], 2.0, 10.0, P.MOVING)
    W.walker(w, 3, 6.05, [5.0, 4.7], 2.0, w.box_kg, P.WAITING)
    w.pickers[2].pos = (3.95, 13.78)
    for q in (1, 2, 3)[:3 if behind else 2]:
        r = w.robots[q]
        r.serving, r.phase, r.goal = q, R.TO_PICKUP, w.pickers[q].pos
    return w, phys


def run(w, phys, seconds: float):
    """本物の engine.step と同じ順（tick の頭 → 人 → 台）で進め、tick ごとの (台 1 の y, 人 2 の相) を返す。"""
    out = []
    for t in range(int(seconds / 0.5)):
        traffic.begin_tick(w, 0.5)
        for pid in (1, 2, 3):
            agents.step_picker(w, pid, phys, t * 0.5, 0.5)
        for q in (1, 2, 3):
            if w.robots[q].phase is R.TO_PICKUP:
                w.robots[q].goal = w.pickers[q].pos
            agents.step_robot(w, q, phys, 0.5)
        out.append((w.robots[1].pos[1], w.pickers[2].phase))
    return out


@pytest.mark.parametrize("behind", [True, False])
def test_the_jam_is_solved_at_once(behind):
    """台 1 は、止まった次の tick から毎 tick 0.25 m（0.5 m/s）戻る。人 2 が歩く 13.78 → 13.48 の横の範囲を出れば、人 2 は歩ける。
    14.25 m なら、人 2 の足元 13.48 から機体の端（14.25 − 0.7 = 13.55）まで 0.07 m あく。2.5 s（5 tick）で着く。"""
    w, phys = scene(behind)
    out = run(w, phys, 60.0)
    assert [ph for _, ph in out[:5]] == [P.MOVING] * 4 + [P.PICKING]
    assert [y for y, _ in out[:5]] == pytest.approx([13.25, 13.5, 13.75, 14.0, 14.25])


def test_the_jam_stays_without_the_rule(monkeypatch):
    monkeypatch.setattr(fleet, "_starves", lambda *a: False)
    w, phys = scene(False)
    out = run(w, phys, 300.0)
    assert {ph for _, ph in out} == {P.MOVING}             # 直す前: 300 秒たっても、人 2 は 1 房も進まない
    assert {y for y, _ in out} == {13.25}                  # 台 1 も動かない


def face_to_face():
    """2 つめの形: 人 1 は下へ、人 2 は上へ摘み、台 1・2 が 2 人の間に並ぶ。人 1 は台 2 に、人 2 は台 1 に止められて歩けない。
    箱の残りは 0.9 kg で、満杯まで 0.9 ÷ (70 ÷ 3600) = 46.3 s。枕地まで約 15 m の往復は 60 s なので、見込みのままなら「間に合わない」。"""
    phys = W.phys_fix(5, SIZE)
    w = W.lane_world(phys, r=4)
    w.robots[0].serving, w.robots[0].phase = None, R.IDLE
    for p in w.pickers:
        p.phase = P.DONE
    for q, y in ((1, 14.96), (2, 15.04)):
        W.enter(w, q, (5.0, y), far=True)
    W.walker(w, 1, 6.05, [15.99, 15.69], 2.0, w.box_kg - 0.9, P.MOVING)
    W.walker(w, 2, 6.05, [13.79, 14.09], 2.0, w.box_kg - 0.9, P.MOVING)
    w.pickers[1].pos, w.pickers[2].pos = (6.05, 16.29), (6.05, 13.48)
    for q in (1, 2):
        r = w.robots[q]
        r.serving, r.phase, r.goal = q, R.TO_PICKUP, w.pickers[q].pos
    return w, phys


def moved(w, phys, seconds: float) -> tuple[set[int], set[int]]:
    """(次の房へ着いた人, 初めの所から 1 m より離れた事のある台)。"""
    start = {q: w.robots[q].pos[1] for q in (1, 2)}
    people, cars = set(), set()
    for t in range(int(seconds / 0.5)):
        traffic.begin_tick(w, 0.5)
        for pid in (1, 2):
            agents.step_picker(w, pid, phys, t * 0.5, 0.5)
        for q in (1, 2):
            if w.robots[q].phase is R.TO_PICKUP:
                w.robots[q].goal = w.pickers[q].pos
            agents.step_robot(w, q, phys, 0.5)
        people |= {p for p in (1, 2) if w.pickers[p].phase is not P.MOVING}
        cars |= {q for q in (1, 2) if abs(w.robots[q].pos[1] - start[q]) > 1.0}
    return people, cars


def test_two_robots_between_two_people_let_them_walk():
    people, cars = moved(*face_to_face(), 60.0)
    assert people == {1, 2} and cars


def test_two_robots_between_two_people_stay_without_the_rule(monkeypatch):
    monkeypatch.setattr(fleet, "locked", lambda *a: False)
    assert moved(*face_to_face(), 60.0) == (set(), set())


def test_only_one_of_the_two_leaves_first():
    w, phys = face_to_face()
    for t in range(6):
        traffic.begin_tick(w, 0.5)
        for pid in (1, 2):
            agents.step_picker(w, pid, phys, t * 0.5, 0.5)
        for q in (1, 2):
            w.robots[q].goal = w.pickers[q].pos
            agents.step_robot(w, q, phys, 0.5)
        out = [q for q in (1, 2) if decide.leaving(w.traffic, q) is not None]
        if out:
            break
    assert len(out) == 1


def test_three_robots_linked_only_by_people_are_a_ring():
    """台 1 → 人 1 → 台 2 → 人 2 → 台 3 → 人 3 → 台 1。"""
    w, tr = book()
    for p, q in ((1, 2), (2, 3), (3, 1)):
        tr.blocked_by[p] = (tr.tick, (q,))
    real, fleet._fill_wait_s = fleet._fill_wait_s, lambda *a: fleet.INF
    try:
        for q in (1, 2, 3):
            w.robots[q].serving, w.robots[q].phase = q, R.TO_PICKUP
        assert fleet.locked(w, tr, 1)
        tr.blocked_by[3] = (tr.tick - 1, (1,))
        assert not fleet.locked(w, tr, 1)                   # 前の tick の覚えは使わない
    finally:
        fleet._fill_wait_s = real


def book3(late: int = 0):
    """3 つめの形: 台 2 は相手を持たず、人 2（と人 3）のために通路の中で止まっている。人 2 は台 1 に、歩きを止められている。"""
    w, tr = book()
    w.robots[2].serving = None
    tr.stood.pop(2)
    tr.held_by[2] = (tr.tick - late, (2,))
    return w, tr


def test_a_robot_held_by_a_person_is_a_link():
    w, tr = book3()
    assert fleet._fill_wait_s(w, tr, 2) is None            # 満杯を待つ台ではない
    assert fleet._starves(w, tr, 1, [2])                   # 台 1 → 台 2 → 人 2 → 台 1
    assert not fleet._starves(w, tr, 3, [2])               # 台 3 は、人 2 を止めていない
    tr.blocked_by.pop(2)
    tr.back_by[2] = (tr.tick, (1,))
    assert fleet._starves(w, tr, 1, [2])                   # よけた後に戻る歩きを止めていても、同じ


def test_no_ring_when_one_of_the_people_can_walk():
    w, tr = book3()
    tr.held_by[2] = (tr.tick, (2, 3))                      # 人 3 は、だれにも止められていない → 動けば解ける
    assert not fleet._starves(w, tr, 1, [2])
    tr.blocked_by[3] = (tr.tick, (2,))                     # 人 3 は、台 2 が止めている → 台 2 が出るまで歩けない
    assert fleet._starves(w, tr, 1, [2])


def test_no_ring_when_only_crates_hold_the_robot():
    w, tr = book3()
    tr.held_by[2] = (tr.tick, ())
    assert not fleet._starves(w, tr, 1, [2])


@pytest.mark.parametrize("late, small, large", [(0, True, True), (1, False, True), (2, False, False)])
def test_the_note_of_a_robot_held_by_a_person_may_be_one_tick_old_only_if_it_has_not_moved_yet(late, small, large):
    w, tr = book3(late)
    assert fleet._starves(w, tr, 1, [2]) is large          # 台 2 は、台 1 より後に動く
    tr.blocked_by[2] = (tr.tick, (3,))
    assert fleet._starves(w, tr, 3, [2]) is small          # 台 2 は、台 3 より先に、もう動いた


def test_a_ring_of_robots_through_two_people():
    """台 1 → 台 2 → 人 2 → 台 3 → 人 3 → 台 1。"""
    w, tr = book3()
    w.robots[3].serving = None
    tr.blocked_by[2], tr.held_by[3], tr.blocked_by[3] = (tr.tick, (3,)), (tr.tick, (3,)), (tr.tick, (1,))
    assert fleet._starves(w, tr, 1, [2])
    tr.back[3] = (K, 40.0)                                 # 台 3 が後退の途中なら、いなくなるので、輪でない
    assert not fleet._starves(w, tr, 1, [2])


@pytest.mark.parametrize("why, note", [("person", (2,)), ("crate", ())])
def test_the_people_are_noted_only_when_the_people_hold_the_robot(monkeypatch, why, note):
    """箱だけで幅が足りない時は、横に人がいても控えない（人がどいても、台は通れないので、輪でない）。"""
    w, tr = book3()
    tr.held_by.clear()
    monkeypatch.setattr(cars, "_sweep", lambda w, tr, rid, k, y0, *a, **b: (y0, why, [2], [13.0], [], y0))
    monkeypatch.setattr(cars, "_held_s", lambda *a: 1.0)
    cars.drive(w, 2, (5.0, 5.0), 0.25)
    assert tr.held_by[2] == (tr.tick, note)
    assert fleet._starves(w, tr, 3, [2]) is False
    tr.blocked_by[2] = (tr.tick, (3,))
    tr.held_by[2] = (tr.tick, note)
    assert fleet._starves(w, tr, 1, [2]) is False          # 台 1 は人 2 を止めていない
    tr.blocked_by[2] = (tr.tick, (1,))
    assert fleet._starves(w, tr, 1, [2]) is (why == "person")
