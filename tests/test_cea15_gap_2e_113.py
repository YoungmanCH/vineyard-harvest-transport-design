"""一覧 113（(h10)「中で満杯を待つ間に、ほかを待たせる時は、枕地へ出て、入口で待つ」）: 「待たせる」に、道を空けた後で元の所へ
戻る途中の人のうち、その台のために戻れずにいる人も数える。書き手 2e（2026-12-23。決めの文から。直しは見ていない）。

場面: 畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・畝 40 m・拠点は手前。台 0 は幅 1.32・全長 2.023（人 1 人の横も通れない。
横の範囲 1.5115 m）・0.5 m/s（1 tick 0.25 m）。相手 0 は (3.2, 22) で摘み、見込んだ場所は (3.2, 22.5)。台は、相手の後ろの
待つ所 22 − 1.5115 − 0.05 = 20.4385 で、満杯を待つ。人 1 は、前にこの台に頼まれて、(4.8, 15) から (4.8, 22) へ空けた人で、
もう頼まれていない。戻る 1 歩（0.395 m）で 21.605 − 20.4385 = 1.1665 < 1.5115 と横の範囲に入るので、戻れない。

出てよいかの秒: 手前へ出て戻る = (20.4385 + 22.5) ÷ 0.5 = 85.877 s（道に人はいない: 失う秒 0）。奥へ出て戻る = (19.5615 + 17.5)
÷ 0.5 = 74.123 s と、相手と人 1 に空けてもらう分。拠点が手前なので、奥の入口からの戻る時間（(h7)）は手前より長く、間に合うなら手前。
順は本物の engine.step と同じ: tick の頭 → 人 → 台。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import core, decide, early
from tests import _world15 as W

DT, SPOT = 0.5, 20.4385
PHYS = W.phys_fix(1, W.W132)


def _waiting_car(fill: float) -> World:
    """台 0 が待つ所にいて、相手 0 は満杯まで fill 秒。人 1 は、まだ置いていない。"""
    w = W.lane_world(PHYS, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (4.0, SPOT))
    W.walker(w, 0, 3.2, [22.0, 22.5], 6000 * W.RATE, w.box_kg - fill * W.RATE)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.5)
    return w


def _made_way(w: World, home: float = 15.0, phase: P = P.PICKING) -> None:
    """人 1 は、元の所 (4.8, home) から (4.8, 22) へ空けていて、もう頼まれていない。"""
    W.place(w, 1, (4.8, 22.0), kg=6000 * W.RATE, phase=phase)
    assert w.traffic is not None
    w.traffic.displaced[1] = (4.8, home)


def _tick(w: World, n: int) -> None:
    traffic.begin_tick(w, DT)
    for pid in (0, 1):
        agents.step_picker(w, pid, PHYS, (n - 1) * DT, DT)
    agents.step_robot(w, 0, PHYS, DT)


@pytest.mark.parametrize("fill", [600.0, 87.0])
def test_113_vehicle_leaves_when_a_person_cannot_walk_back(fill: float) -> None:
    """① 満杯まで 600 s・87 s（1 tick 目の後で 86.5 > 85.877）。遅くとも 2 tick 目には手前へ走り出し、枕地まで止まらない:
    20.4385 ÷ 0.25 = 81.75 → 走り出して 82 tick 目に y = 0。人 1 は、台の後ろを歩いて、台が枕地に着くまでに元の所に戻る。"""
    w = _waiting_car(fill)
    _made_way(w)
    ys = []
    for n in range(1, 84):
        _tick(w, n)
        ys.append(w.robots[0].pos[1])
    start = next((n for n, y in enumerate(ys, 1) if y < SPOT - 1e-6), None)
    assert start in (1, 2)
    for n in range(start, start + 81):
        assert ys[n - 1] == pytest.approx(SPOT - 0.25 * (n - start + 1), abs=1e-6), n
    assert ys[start + 80] == pytest.approx(0.0, abs=1e-9)
    assert W.at(w.pickers[1].pos, 4.8, 15.0) and 1 not in w.traffic.displaced


def test_113_vehicle_stays_when_the_partner_fills_up_first() -> None:
    """② 満杯まで 30 s: 枕地へ出て戻る 85.877 s・74.123 s にも、下がって戻る 46.99 s（下の ②b）にも足りない → 動かない。
    満杯になるまで（60 tick）、台は待つ所にいる。受け渡しの後は見ない。"""
    w = _waiting_car(30.0)
    _made_way(w)
    for n in range(1, 60):
        _tick(w, n)
        assert w.robots[0].pos[1] >= SPOT - 1e-6, n
    assert w.pickers[0].phase is P.PICKING


def test_113_vehicle_backs_off_when_there_is_no_time_to_leave() -> None:
    """②b 満杯まで 74 s: 枕地へ出て戻るのは間に合わないが、下がって待つのは間に合う。待つ所 = 人 1 の元の所の手前
    15 − 1.5115 − 0.05 = 13.4385。下がって戻る 2 × 7 ÷ 0.5 = 28 s と、人 1 が後でまた道を空ける往復
    2 × (22.5 − 15) ÷ 0.79 = 18.99 s の合計 46.99 s < 74 s。遅くとも 2 tick 目に下がり始め、28 tick で着く。
    人 1 は、7 m を 0.395 m ずつ、30 tick 目までに元の所へ戻る。台は、枕地へは出ない。"""
    w = _waiting_car(74.0)
    _made_way(w)
    ys = []
    for n in range(1, 31):
        _tick(w, n)
        ys.append(w.robots[0].pos[1])
    assert min(ys) == pytest.approx(13.4385, abs=1e-6)
    assert ys[28] == pytest.approx(13.4385, abs=1e-6)
    assert W.at(w.pickers[1].pos, 4.8, 15.0) and 1 not in w.traffic.displaced


@pytest.mark.parametrize("home,behind,starts", [(15.0, None, True), (15.0, 16.0, False), (15.0, 11.0, True), (1.0, None, False)])
def test_113_vehicle_backs_off_only_when_the_way_is_clear(home: float, behind: float | None, starts: bool) -> None:
    """②c 待つ所 13.4385 の横の範囲の端は 11.927。後ろの人 2 が 16 にいれば始めない。11 なら始める。人 1 の元の所が 1.0 なら、
    待つ所は 1 − 1.5615 < 0 で通路の外なので、始めない（満杯まで 74 s は、どれも同じ）。"""
    w = _waiting_car(74.0)
    _made_way(w, home=home)
    if behind is not None:
        W.place(w, 2, (4.8, behind), kg=6000 * W.RATE)
    for n in range(1, 5):
        _tick(w, n)
    assert (w.robots[0].pos[1] < SPOT - 1e-6) is starts


@pytest.mark.parametrize("fill,lowest", [(50.0, 8.2385), (34.0, 9.0)])
def test_113_vehicle_held_by_a_person_on_its_way_also_backs_off(fill: float, lowest: float) -> None:
    """②e 待つ所（20.4385）へ行く途中の 9.0 で、人にふさがれて止まり、満杯が近くなるまで頼まずにいる台にも当てる。人 1 は
    (4.8, 10.2) から、台の側の次の房 9.8 へ歩きたいが、台の体（端 9 + 1.0115）があって歩けない。下がる所 = 9.8 − 1.5615 =
    8.2385。下がって戻る 2 × 0.7615 ÷ 0.5 = 3.05 s + 後でまた空ける往復 2 × (22.5 − 9.8) ÷ 0.79 = 32.15 s = 35.2 s。
    枕地へ出て戻るのは、(9 + 22.5) ÷ 0.5 = 63 s と (31 + 17.5) ÷ 0.5 = 97 s で、間に合わない。満杯まで 50 s なら下がり、
    人 1 は 9.8 に着く。34 s なら動かない。"""
    w = _waiting_car(fill)
    w.robots[0].pos = (4.0, 9.0)
    W.walker(w, 1, 4.8, [9.8, 9.4], 6000 * W.RATE, 0.0, P.MOVING)
    w.pickers[1].pos = (4.8, 10.2)
    ys = []
    for n in range(1, 13):
        _tick(w, n)
        ys.append(w.robots[0].pos[1])
    assert min(ys) == pytest.approx(lowest, abs=1e-6)
    assert W.at(w.pickers[1].pos, 4.8, 9.8 if fill == 50.0 else 10.2)


def test_113_vehicle_stops_backing_off_in_time_to_reach_the_partner() -> None:
    """②f 下がる途中（8 tick の後。18.4 か 18.7）で、人 2 が y = 16 に来て、道をふさぐ。台は 20.4385 から 0.25 m ずつ
    下がり、16 + 1.5115 = 17.5115 へ入る手前の 17.6885 で止まる。残り 17.6885 − 13.4385 = 4.25 m と、そこから見込んだ場所まで 22.5 − 13.4385 = 9.0615 m を走る 26.62 s より、満杯まで
    （74 − 0.5 × tick）が長い間（94 tick 目の 27 s まで）は続け、短くなったら（97 tick 目の 25.5 s）、やめる。"""
    w = _waiting_car(74.0)
    _made_way(w)
    tr = w.traffic
    assert tr is not None
    for n in range(1, 98):
        if n == 9:
            W.place(w, 2, (4.8, 16.0), kg=6000 * W.RATE)
        _tick(w, n)
        if n == 94:
            assert w.robots[0].pos[1] == pytest.approx(17.6885, abs=1e-6)
            assert decide.committed(tr, 0, early.BACK) is not None
    assert decide.committed(tr, 0, early.BACK) is None


def test_113_an_old_choice_to_back_off_is_not_used_again() -> None:
    """②d 相手が替わって、間が空いた覚えは使わない: 戻る人がもういなければ、下がらない。"""
    w = _waiting_car(74.0)
    traffic.begin_tick(w, DT)
    tr = w.traffic
    assert tr is not None
    decide.commit(tr, 0, early.BACK, (0, 13.4385, (1,), tr.tick - 5))
    assert early._back_off(w, tr, 0, tr.at[0], 0, SPOT, 1.0, 74.0) is None


def test_113_person_waiting_for_a_robot_is_not_kept_waiting() -> None:
    """③ 戻れずにいる人 1 が、ロボットを待って立つ人なら、数えない（満杯まで 600 s でも出ない）。"""
    w = _waiting_car(600.0)
    _made_way(w, phase=P.WAITING)
    for n in range(1, 41):
        _tick(w, n)
        assert W.at(w.robots[0].pos, 4.0, SPOT), n
    assert W.at(w.pickers[1].pos, 4.8, 22.0) and 1 in w.traffic.displaced       # 戻れずにいる


@pytest.mark.parametrize("asked", [True, False])
def test_113_person_this_vehicle_is_asking_now_is_not_kept_waiting(asked: bool) -> None:
    """④ 同じ人 1（戻れずに止まった tick の後）を、この台が今頼んでいれば数えない → 出ない（None）。頼んでいなければ、
    手前へ、だれにも頼まずに出る。"""
    w = _waiting_car(600.0)
    _made_way(w)
    tr = w.traffic
    assert tr is not None
    traffic.begin_tick(w, DT)
    for pid in (0, 1):
        agents.step_picker(w, pid, PHYS, 0.0, DT)
    assert tr.blocked_tick[1] == tr.tick and W.at(w.pickers[1].pos, 4.8, 22.0)
    if asked:
        tr.asking[0] = {1: 24.0}
    got = early._keeps_waiting(w, tr, 0, tr.at[0], 0, SPOT, core.fill_s(w, tr, 0), 2.0)
    assert got == (None if asked else (0.0, "none"))


def test_113_vehicle_goes_out_once_and_the_person_works_until_the_box_is_nearly_full() -> None:
    """⑤ 満杯まで 600 s（1200 tick 目）。出て、入り直すのは 1 回だけ。入り直すのは、満杯までが、入口から見込んだ場所の
    手前までの (22.5 + 0.8 − 2) ÷ 0.5 = 42.6 s 以下になった時: 600 − 42.6 = 557.4 s の後（1114 tick より後）。それまで人 1 は
    元の所 (4.8, 15) で摘み続ける。入り直した後は、もう出ない（満杯まで 42.6 s < 74.123 s）。受け渡しは満杯の後 10 s 以内
    （待つ所から 0.36 m 寄るだけ。空けてもらう歩きを入れても数 tick）。"""
    w = _waiting_car(600.0)
    _made_way(w)
    tr = w.traffic
    assert tr is not None
    inside, moves, back, done = True, [], None, None
    for n in range(1, 1300):
        _tick(w, n)
        now = tr.at.get(0) is not None
        if now is not inside:
            moves.append(("in" if now else "out", n))
            inside = now
        if len(moves) == 1:                                # 台が枕地にいる間
            assert W.at(w.pickers[1].pos, 4.8, 15.0) and tr.blocked_tick.get(1, -9) < tr.tick, n
        if w.pickers[0].phase is P.EXCHANGING:
            done = n
            break
    assert [k for k, _ in moves] == ["out", "in"], moves
    assert moves[1][1] > 1114
    assert done is not None and 1200 <= done <= 1220


def test_113_person_who_can_walk_back_is_not_kept_waiting() -> None:
    """直しすぎの対照: 人 1 の元の所が、台から離れる側 (4.8, 23) なら、3 tick（1 m ÷ 0.395）で戻る。戻る歩きの間は、台の横の
    範囲 + 1 歩以内にいて、歩きの秒も失っているが、台のために戻れないのではない → 台は動かない。"""
    w = _waiting_car(600.0)
    _made_way(w, home=23.0)
    for n in range(1, 41):
        _tick(w, n)
        assert W.at(w.robots[0].pos, 4.0, SPOT), n
        assert W.at(w.pickers[1].pos, 4.8, min(23.0, 22.0 + 0.395 * n)), n


def test_113_walking_person_is_counted_as_before() -> None:
    """⑥ 歩く相の形: 空けた人 1 が、次の房 (4.8, 15) へ歩く途中なら、元の所へは戻らずに房へ向かい、台に止められる。前からの
    決まりのとおり数える → 遅くとも 2 tick 目には手前へ走り出す（摘む相の形は ①）。"""
    w = _waiting_car(600.0)
    W.walker(w, 1, 4.8, [15.0], 6000 * W.RATE, 0.0, phase=P.MOVING)
    w.pickers[1].pos = (4.8, 22.0)
    w.traffic.displaced[1] = (4.8, 22.5)
    _tick(w, 1)
    _tick(w, 2)
    assert w.robots[0].pos[1] < SPOT - 0.2
