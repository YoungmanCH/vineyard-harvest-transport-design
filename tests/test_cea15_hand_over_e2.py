"""cea15 (h10)「配車の側」: 人 1 人の横も通れない乗り物は、行く先までの間で、先に横を通る、満杯で待つ人から取る。

畝間 2.5 m（通路 2 の中心 x = 5.0・人は x = 3.95 と 6.05、通路 1 の中心 x = 2.5）・圃場の長さ 40 m・全幅 1.32 m
（0.9 + 1.32 + 0.3 = 2.52 > 2.5 なので、寄った人 1 人の横も通れない）・積載 3 箱。受け渡しの距離は 2.0 m なので、
台の中心は、相手の y の 2.0 − 1.05 = 0.95 m 手前で止まる。道のりは、相手の y まで測って比べる（止まる所までの
0.95 m と横の 1.05 m は、どの台にも同じだけ付く）。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import traffic, transport_choice
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, Request, World
from src.sim_rt.traffic import early
from tests import _world15 as W

LEFT, RIGHT, XC = 3.95, 6.05, 5.0
W060 = (0.60, 0.89)                             # 実験の機体 w060


def _world(r: int = 2) -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(3, W.W132)
    w = W.lane_world(phys, "vsp_r25", r=r)
    for q in w.pickers:
        q.phase = P.DONE
    for q in w.robots:
        q.serving, q.phase, q.pos = None, R.IDLE, w.field.depot
    return w, phys


def _full(w: World, pid: int, x: float, y: float) -> None:
    """人 pid が (x, y) で、満杯の箱を持って待つ。要求は、呼んだ順（満杯になった順）に並ぶ。"""
    W.place(w, pid, (x, y), phase=P.WAITING)
    w.pickers[pid].crate_kg = w.box_kg
    w.requests.append(Request(pid, (x, y)))


def _heads(w: World, rid: int, pid: int, goal: tuple[float, float] | None = None) -> None:
    r = w.robots[rid]
    r.serving, r.phase, r.goal = pid, R.TO_PICKUP, goal


def _swaps(w: World, phys: PhysicsParams, idle: frozenset[int] = frozenset()
           ) -> dict[int, int | None]:
    traffic.begin_tick(w, 0.5)
    return dict(traffic.hand_over(w, 3, phys.robot.pickup_radius, idle))


# ----- ②: 通路の中にいて、相手のいない台 -----
@pytest.mark.parametrize("picker_y,taken", [
    (None, 0), (25.0, None), (28.0, None), (29.5, 0), (10.0, 0)])
def test_vehicle_inside_without_a_partner_takes_the_nearest_it_reaches_without_passing(
        picker_y: float | None, taken: int | None) -> None:
    """台 0 は (5, 20)・相手なし。満杯で待つ人 0 は y = 30。中心は 20 → 29.05 と進む。摘んでいる人 1 が y = 25 か 28 に
    いれば、その横を通り越すので取らない。29.5（止まる所 29.05 より先）と 10（後ろ）なら、通り越さないので取る。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 20.0))
    w.robots[0].phase = R.RETURNING
    _full(w, 0, LEFT, 30.0)
    if picker_y is not None:
        W.place(w, 1, (RIGHT, picker_y))
    assert _swaps(w, phys) == ({} if taken is None else {0: taken})


@pytest.mark.parametrize("pos,taken", [
    ((7.5, 40.0), True), ((XC, 40.0), False), ((XC, 24.0), False), ((2.5, 40.0), True)])
def test_vehicle_inside_without_a_partner_leaves_the_person_to_a_nearer_vehicle(
        pos: tuple[float, float], taken: bool) -> None:
    """台 0 は (5, 20)・相手なし。人 0 は y = 30 で、道のり 10 m。人 0 へ向かう台 1 が、入口 (5, 40) なら 10 m で同じ、
    通路の中の (5, 24) なら 6 m で近いので、取らない。隣の入口 (7.5, 40)・(2.5, 40) なら 2.5 + 10 = 12.5 m で遠いので、
    取る（台 1 は、相手を外す）。"""
    w, phys = _world()
    W.enter(w, 0, (XC, 20.0))
    w.robots[0].phase = R.RETURNING
    w.robots[1].pos = pos
    if 0.0 < pos[1] < 40.0:
        w.traffic.at[1] = w.traffic.at[0]
    _full(w, 0, LEFT, 30.0)
    _heads(w, 1, 0)
    assert _swaps(w, phys) == ({0: 0, 1: None} if taken else {})


def test_vehicle_that_dispatch_left_free_counts_as_without_a_partner() -> None:
    """配車が、この tick に相手を外した台（前の相手の控えが残っている）は、相手のいない台として ② で見る。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 20.0))
    W.walker(w, 1, LEFT, [10.0, 12.0], 100.0, 0.0)
    _heads(w, 0, 1, (LEFT, 12.0))
    _full(w, 0, LEFT, 30.0)
    assert _swaps(w, phys, frozenset({0})) == {0: 0}


# ----- 見る順 -----
def test_vehicles_inside_are_looked_at_before_vehicles_outside() -> None:
    """台 1 は通路の中 (5, 38) から人 2（y = 5）へ下り、人 0（y = 30）と人 1（y = 10）の横を通り越す。台 0 は入口 (5, 0)
    から人 0 へ。中の台が先: 台 1 がいちばん近い人 0 を取り、台 0 は人 2 へ替わる。人 2（y = 5）までに、台 0 が
    通り越す人はいない。"""
    w, phys = _world()
    W.enter(w, 1, (XC, 38.0), far=True)
    w.robots[0].pos = (XC, 0.0)
    for pid, y in ((0, 30.0), (1, 10.0), (2, 5.0)):
        _full(w, pid, LEFT, y)
    _heads(w, 0, 0)
    _heads(w, 1, 2)
    assert _swaps(w, phys) == {1: 0, 0: 2}


def test_vehicles_outside_are_looked_at_from_the_nearest() -> None:
    """台 1 は入口 (5, 0) から人 1（y = 20）へ、台 0 は拠点 (0, 0) から人 2（y = 30）へ。人 0（y = 10）へ向かう台は無い。
    近い台 1 が先に人 0 を取る。次に台 0 がいちばん近く通り越すのも人 0 だが、台 1 の 10 m は台 0 の 5 + 10 = 15 m より
    近いので、取らない。"""
    w, phys = _world()
    w.robots[1].pos = (XC, 0.0)
    for pid, y in ((0, 10.0), (1, 20.0), (2, 30.0)):
        _full(w, pid, LEFT, y)
    _heads(w, 0, 2)
    _heads(w, 1, 1)
    assert _swaps(w, phys) == {1: 0}


# ----- ①: 行く先までの間に、中心が通り越す人 -----
@pytest.mark.parametrize("y,taken", [(10.0, True), (18.0, True), (19.0, True)])
def test_vehicle_heading_for_a_partner_not_full_yet_goes_as_far_as_its_waiting_place(
        y: float, taken: bool) -> None:
    """台 0 は (5, 2)。満杯前の相手の人 0 は y = 20 で摘み、y = 26 へ進む。台は、相手の後ろの 20 − 1.5115 − 0.05 =
    18.4385 で待つ。満杯で待つ人 1 が y = 10・18 なら通り越すので、① で取る。19 は通り越さないが、④ で取る: 着くまで (19 − 2) ÷ 0.5 =
    34 s は、相手の満杯（箱は空なので数千 s 先）より、ずっと早い。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 2.0))
    W.walker(w, 0, LEFT, [20.0, 26.0], 100.0, 0.0)
    _heads(w, 0, 0, (LEFT, 26.0))
    _full(w, 1, RIGHT, y)
    assert _swaps(w, phys) == ({0: 1} if taken else {})


# ----- ④: 満杯前の相手を待つより先に、通り越さない所で満杯で待つ人へ行くか -----
def _behind_a_partner(fill: float, body: tuple[float, float], r: int = 1) -> tuple[World, PhysicsParams]:
    """台 0 は (5, 18.4) で、人 0（y = 20。次は 26）の満杯を待つ。人 0 は、満杯まで fill 秒。後ろの y = 5 で、人 1 が満杯。"""
    phys = W.phys_fix(3, body)
    training = "vsp_r25" if body == W.W132 else "vsp_r20"
    w = W.lane_world(phys, training, r=r)
    xc = XC if body == W.W132 else 4.0
    for q in w.pickers:
        q.phase = P.DONE
    for q in w.robots:
        q.serving, q.phase, q.pos = None, R.IDLE, w.field.depot
    W.enter(w, 0, (xc, 18.4))
    side = xc - (1.05 if body == W.W132 else 0.8)
    W.walker(w, 0, side, [20.0, 26.0], 6000 * W.RATE, w.box_kg - fill * W.RATE)
    _heads(w, 0, 0, (side, 26.0))
    _full(w, 1, side, 5.0)
    return w, phys


@pytest.mark.parametrize("fill,taken", [(20.0, False), (26.0, False), (28.0, True), (600.0, True)])
def test_vehicle_waiting_for_a_partner_goes_first_to_a_full_person_when_the_total_wait_is_shorter(
        fill: float, taken: bool) -> None:
    """④。人 1 まで (18.4 − 5) ÷ 0.5 = 26.8 s。人 1 と人 0 の行き先（26）の間は 21 ÷ 0.5 = 42 s。交換を e 秒とする。
    先に行く = 26.8 + (26.8 + e + 42 − 満杯まで)。行かない = 満杯まで + e + 42（台は 7.6 ÷ 0.5 = 15.2 s で着くので、満杯が後）。
    等しいのは、満杯まで 26.8 s。26 s なら待ち、28 s なら先に人 1 へ行く。"""
    w, phys = _behind_a_partner(fill, W.W132)
    assert _swaps(w, phys) == ({0: 1} if taken else {})


def test_vehicles_that_cannot_pass_each_other_also_go_first_to_a_full_person() -> None:
    """④ の対象は、台どうしがすれ違えない通路の台も: 幅 0.60 m・畝間 2.0 m。満杯まで 600 s、人 1 まで 26.8 s。"""
    w, phys = _behind_a_partner(600.0, W060)
    assert w.traffic is not None and w.traffic.rules.one_lane and w.traffic.rules.regime != 3
    assert _swaps(w, phys) == {0: 1}


@pytest.mark.parametrize("cost,other,first", [
    (50.0, None, True), (50.0, 1, False), (46.0, 1, True)])
def test_going_first_is_compared_with_letting_the_vehicle_outside_in(
        cost: float, other: int | None, first: bool) -> None:
    """④ の「行かない」の 2 つ目: 台 0 が下の枕地へ出る 18.4 ÷ 0.5 = 36.8 s の後、入口 (5, 0) にいる台 1 が、人 1（y = 5）へ
    5 ÷ 0.5 = 10 s で着く = 46.8 s。満杯まで 600 s なので、相手の満杯には間に合う。人 1 へ着くまでの見込みが 50 s なら
    台 1 に任せ、46 s なら自分で行く。外の台がいなければ、50 s でも行く（600 s 待つより早い）。"""
    w, _ = _behind_a_partner(600.0, W.W132, r=2)
    w.robots[1].pos = (XC, 0.0)
    traffic.begin_tick(w, 0.5)
    assert w.traffic is not None
    assert early._full_first(w, w.traffic, 0, 0, 1, cost, cost, other, False) is first


@pytest.mark.parametrize("fill,taken", [(34.0, False), (40.0, True)])
def test_the_rest_of_the_exchange_is_counted_before_going_first(fill: float, taken: bool) -> None:
    """④ で、台が荷役の途中（残り 10 s）なら、着くまでは 36.8 s。等しいのは、満杯まで 36.8 s。"""
    w, phys = _behind_a_partner(fill, W.W132)
    w.robots[0].busy_s = 10.0
    assert _swaps(w, phys) == ({0: 1} if taken else {})


@pytest.mark.parametrize("fill,taken", [(44.0, False), (52.0, True)])
def test_time_a_person_loses_on_the_way_does_not_delay_the_vehicle(fill: float, taken: bool) -> None:
    """④ で、間の y = 12 で摘む人 2 に道を空けてもらう。人 2 の失う 41.2 s（重みを掛けた物）は、待つ秒には 1 回だけ足し、台の
    着く時刻（26.8 s）は遅らせない: 26.8 + 41.2 + (26.8 + e + 42 − 満杯まで) = 満杯まで + e + 42 → 47.4 s が境。"""
    w, phys = _behind_a_partner(fill, W.W132)
    W.place(w, 2, (LEFT, 12.0))
    assert _swaps(w, phys) == ({0: 1} if taken else {})


def test_the_way_to_a_partner_in_another_aisle_goes_around_the_headland() -> None:
    """④ で、満杯前（10 s）の相手の行き先が、隣の通路の (6.45, 30.5)。台は (5, 30)、満杯の人 1 は (3.95, 22)。
    相手まで 10 + 2.5 + 9.5 = 22 m = 44 s、人 1 まで 16 s、2 人の間 18 + 2.5 + 9.5 = 30 m = 60 s。
    先に行く = 16 + (16 + e + 60 − 10) = 82 + e。行かない = 44 + e + 60 + (44 − 10) = 138 + e → 先に行く。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 30.0))
    W.walker(w, 0, 6.45, [30.0, 30.5], 6000 * W.RATE, w.box_kg - 10.0 * W.RATE)
    _heads(w, 0, 0, (6.45, 30.5))
    _full(w, 1, LEFT, 22.0)
    assert _swaps(w, phys) == {0: 1}


def test_vehicle_outside_heading_for_a_partner_not_full_yet_is_left_alone() -> None:
    """外の台は、満杯で待つ人へ向かう物だけが対象。満杯前の人 0（y = 20）へ向かう台 0 は、入口 (5, 0) にいるので、
    途中の満杯の人 1（y = 10）がいても、ここでは替えない（人 1 へは、配車が別に出す）。"""
    w, phys = _world(1)
    w.robots[0].pos = (XC, 0.0)
    W.walker(w, 0, LEFT, [20.0, 26.0], 100.0, 0.0)
    w.pickers[0].crate_kg = w.box_kg - 0.01
    _heads(w, 0, 0, (LEFT, 20.0))
    _full(w, 1, RIGHT, 10.0)
    assert _swaps(w, phys) == {}


@pytest.mark.parametrize("y,taken", [(28.5, True), (29.5, False), (30.0, False)])
def test_person_the_vehicle_centre_does_not_pass_is_not_taken(y: float, taken: bool) -> None:
    """台 0 は (5, 5) から、満杯の人 0（y = 30）へ。中心は 29.05 で止まるので、y = 28.5 の人は通り越し、29.5・30 の人は
    通り越さない。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 5.0))
    _full(w, 0, LEFT, 30.0)
    _full(w, 1, RIGHT, y)
    _heads(w, 0, 0)
    assert _swaps(w, phys) == ({0: 1} if taken else {})


@pytest.mark.parametrize("y,taken", [(5.0, True), (30.0, False)])
def test_vehicle_leaving_its_aisle_takes_the_person_on_its_way_out(y: float, taken: bool) -> None:
    """台 0 は (5, 20) にいて、隣の通路 3（中心 7.5）の y = 10 の満杯の人 0 へ。道は、下の枕地を回る 20 + 2.5 + 9.05 m
    （上は 20 + 2.5 + 29.05 m）。今いる通路の y = 5 の満杯の人 1 は通り越すので取る。y = 30 の人は、道に無い。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 20.0))
    _full(w, 0, 6.45, 10.0)
    _full(w, 1, LEFT, y)
    _heads(w, 0, 0)
    assert _swaps(w, phys) == ({0: 1} if taken else {})


def test_vehicle_outside_leaves_the_person_to_a_nearer_vehicle() -> None:
    """台 0 は拠点 (0, 0) から人 0（y = 30）へ。途中の人 1（y = 10）まで 5 + 10 = 15 m。人 1 へ向かう台 1 は入口 (5, 0)
    で 10 m。近いので、取らない。"""
    w, phys = _world()
    w.robots[1].pos = (XC, 0.0)
    _full(w, 0, LEFT, 30.0)
    _full(w, 1, RIGHT, 10.0)
    _heads(w, 0, 0)
    _heads(w, 1, 1)
    assert _swaps(w, phys) == {}


@pytest.mark.parametrize("first,second", [(1, 2), (2, 1)])
def test_of_two_people_equally_far_the_one_full_first_is_taken(first: int, second: int) -> None:
    """向かい合う 2 人（y = 10）が、どちらも満杯で待つ。先に満杯になった人を取る（番号の順ではない）。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 5.0))
    _full(w, 0, LEFT, 30.0)
    _full(w, first, LEFT, 10.0)
    _full(w, second, RIGHT, 10.0)
    _heads(w, 0, 0)
    assert _swaps(w, phys) == {0: first}


def test_looking_for_swaps_changes_nothing() -> None:
    """取り替えを見るだけでは、台の用も、道・待つ所の覚えも変わらない。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 2.0))
    W.walker(w, 0, LEFT, [20.0, 26.0], 100.0, 0.0)
    _heads(w, 0, 0, (LEFT, 26.0))
    _full(w, 1, RIGHT, 10.0)
    traffic.begin_tick(w, 0.5)
    r = w.robots[0]

    def seen() -> tuple[object, ...]:
        tr = w.traffic
        return r.serving, r.phase, r.goal, r.pos, repr(tr.plan), repr(tr.asking), repr(tr.path)

    before = seen()
    assert traffic.hand_over(w, 3, phys.robot.pickup_radius) == [(0, 1)]
    assert before == seen()


# ----- 自分で運ぶかの見積り -----
@pytest.mark.parametrize("busy,secs", [(0.0, 22.1), (4.0, 26.1)])
def test_self_carry_estimate_counts_the_rest_of_the_exchange(busy: float, secs: float) -> None:
    """台 0 は (5, 5)・人 0（y = 30）へ。途中の人 1（y = 10）を取る。人 1 の交換が終わるまで = 荷役の残り + (5 + 1.05) ÷
    0.5 + 10 = 22.1 + 残り。残り 4 s なら 26.1 s（今の場所から来るのは、荷役を終えてからなので）。"""
    w, phys = _world(1)
    W.enter(w, 0, (XC, 5.0))
    _full(w, 0, LEFT, 30.0)
    _full(w, 1, RIGHT, 10.0)
    _heads(w, 0, 0)
    w.robots[0].busy_s = busy
    traffic.begin_tick(w, 0.5)
    assert transport_choice.robot_service_time(w, phys, 1) == pytest.approx(secs)


@pytest.mark.parametrize("free_x,secs", [(5.0, 32.1), (12.5, 42.1)])
def test_self_carry_estimate_looks_at_the_swap_after_the_nearest_free_vehicle_is_sent(
        free_x: float, secs: float) -> None:
    """人 1（y = 10）が満杯になった。台 0 は拠点 (0, 0) から奥の人 0（y = 30）へ向かい、人 1 の横を通り越す（道のり
    5 + 10 = 15 m）。空いている台 1 が入口 (5, 0) にいれば、配車が先に台 1 を当て、10 m で近いので、台 0 は取らない:
    (1.05 + 10) ÷ 0.5 + 10 = 32.1 s。台 1 が (12.5, 0) なら 7.5 + 10 = 17.5 m で遠いので、台 0 が取る:
    (5 + 10 + 1.05) ÷ 0.5 + 10 = 42.1 s（台は通路の中心 x = 5 を走る）。"""
    w, phys = _world()
    w.robots[1].pos = (free_x, 0.0)
    _full(w, 0, LEFT, 30.0)
    _full(w, 1, LEFT, 10.0)
    _heads(w, 0, 0)
    traffic.begin_tick(w, 0.5)
    assert transport_choice.robot_service_time(w, phys, 1) == pytest.approx(secs)
    assert (w.robots[1].serving, w.robots[1].phase) == (None, R.IDLE)


def test_self_carry_estimate_and_dispatch_agree_on_a_vehicle_whose_partner_left() -> None:
    """台 0 は通路の中 (5, 20)。相手だった人 1（y = 5）は自分で運び始めたが、台 0 には前の相手の控えが残る。人 2（y = 8）が
    満杯になった。入口 (5, 0) の空いた台 1 は 8 m、台 0 は 12 m なので、配車は台 1 を当て、台 0 は相手のいない台として、
    台 1 が近いので取らない。見積りも同じ: (8 + 1.05) ÷ 0.5 + 10 = 28.1 s。（控えのまま、人 1 へ向かう台と見ると、
    人 2 の横を通り越すので台 0 が取り、(12 + 1.05) ÷ 0.5 + 10 = 36.1 s とずれる。）"""
    w, phys = _world()
    pol = get_policy("predictive_adaptive_reject")
    W.enter(w, 0, (XC, 20.0))
    w.robots[1].pos = (XC, 0.0)
    W.place(w, 1, (LEFT, 5.0), phase=P.SELF_TO_DEPOT)
    _heads(w, 0, 1)
    _full(w, 2, RIGHT, 8.0)
    traffic.begin_tick(w, 0.5)
    view = pol.gate_view(w, phys, 0.0)
    assert view[0] == [0, 1]
    assert transport_choice.robot_service_time(w, phys, 2, view) == pytest.approx(28.1)
    assert (w.robots[0].serving, w.robots[1].serving) == (1, None)
    pol.dispatch(w, phys, 0.0)
    assert w.robots[1].serving == 2 and w.robots[0].serving is None
