"""一覧 116（(h9)「台より先を、台と同じ向きへ歩いている人は、歩いて行く先の房の所にいる人として数える」）: 道を空けた後で元の所へ
戻る人も同じ。書き手 daily-command-list-11（2026-12-23）。

場面: 畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・畝 40 m・拠点は手前。台 0 は幅 1.32・全長 2.023（人 1 人の横も通れない。横の範囲
1.5115 m）・0.5 m/s。相手 0 は (3.2, 22) で摘み、満杯まで 600 s。人は 0.79 m/s（1 tick 0.395 m）。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import core
from src.sim_rt.traffic.use_wait_est import seen_at
from tests import _world15 as W

DT, LONG, HOME = 0.5, 60000 * W.RATE, 20.2385
PHYS = W.phys_fix(1, W.W132)


def _world(car: tuple[float, float]) -> World:
    w = W.lane_world(PHYS, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.serving = None
    if car[1] > 0.0:
        W.enter(w, 0, car)
    else:
        r.pos = car
    W.walker(w, 0, 3.2, [22.0, 22.5], LONG, w.box_kg - 600.0 * W.RATE)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.5)
    return w


@pytest.mark.parametrize("home1", [5.0, 16.0])
@pytest.mark.parametrize("d1", [0.1, 0.6])
def test_116_vehicle_waits_at_the_gate_it_left_by(d1: float, home1: float) -> None:
    """台は待つ所 20.4385 で満杯を待つ。人 1 は (4.8, home1) から相手の横へ空けていて戻れず、人 2 は台の横 (3.2, 20.2385)。
    台は人 2 に手前の枕地まで空けてもらって手前へ出る。人 2 は台の後ろを歩いて戻る（20.2385 ÷ 0.79 = 25.6 s）。戻る間も、戻った後も、
    手前から入る時に人 2 が失う秒は同じなので、台は手前の枕地で待ち、ほかの通路へ入らず、手前から入り直す。入るのは、手前から
    見込んだ場所の手前までの 42.6 s より前にはならない（残り 42.6 s = 1114 tick 目より後）。"""
    w = _world((4.0, 20.4385))
    tr = w.traffic
    assert tr is not None
    W.place(w, 1, (4.8, 22.0 + d1), kg=LONG)
    tr.displaced[1] = (4.8, home1)
    W.place(w, 2, (3.2, HOME), kg=LONG)
    moves, lane = [], tr.at.get(0)
    for n in range(1, 1300):
        traffic.begin_tick(w, DT)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, PHYS, (n - 1) * DT, DT)
        agents.step_robot(w, 0, PHYS, DT)
        if tr.at.get(0) != lane:
            lane = tr.at.get(0)
            moves.append((lane, n, w.robots[0].pos[1]))
        if w.pickers[0].phase is P.EXCHANGING:
            break
    assert [m[0] for m in moves] == [None, 2], moves
    assert moves[0][2] == pytest.approx(0.0) and moves[1][2] < 1.0 and moves[1][1] > 1114
    assert w.pickers[0].phase is P.EXCHANGING


def _seen(y: float, home: float, stop: str = "", phase: P = P.PICKING) -> float | None:
    """台は手前の入口 (4, 0)。元の所 home へ戻る途中の人 2 が y にいる時に、組のどこにいると見るか（道は 0 → 20.4385）。"""
    w = _world((4.0, 0.0))
    tr = w.traffic
    assert tr is not None
    W.place(w, 2, (3.2, y), kg=LONG, phase=phase)
    tr.displaced[2] = (3.2, home)
    traffic.begin_tick(w, DT)
    if stop == "stopped":
        tr.back_by[2] = (tr.tick, (0,))
    if stop == "asked":
        tr.ask[2] = (0, tr.tick, 0.0)
    if stop == "passing":                                  # 前に頼んだ台 0 が、これから横を通る（道は 20.4385 まで）
        tr.ask[2] = (0, tr.tick - 9, 8.0)
        tr.path[0] = core.Ahead(2, 20.4385, True, 10.0, tick=tr.tick)
    return seen_at(w, tr, 0, 2, 2, 0.0, 20.4385, 0.0)


def test_116_person_walking_back_is_seen_at_the_place_they_go_to() -> None:
    """人は台より速いので、横の範囲（1.5115）の先にいる人には追いつかない → 元の所。もう横の範囲の中（1.0）・台の方へ戻る人・
    戻れずに止められた人・まだ頼まれている人は、今の位置。元の所が範囲の外（> 20.4385 + 1.5115 = 21.95）なら、数えない。"""
    assert _seen(8.0, HOME) == HOME
    assert _seen(1.0, HOME) == 1.0
    assert _seen(8.0, 5.0) == 8.0
    assert _seen(8.0, HOME, "stopped") == 8.0
    assert _seen(8.0, HOME, "asked") == 8.0
    assert _seen(8.0, 30.0) is None
    assert _seen(8.0, HOME, "", P.EXCHANGING) == 8.0       # 交換の途中の人は、終わるまで戻らない


def test_116_person_waiting_for_a_robot_is_seen_where_they_stand_until_the_vehicle_passes() -> None:
    """ロボットを待って立つ人は、頼んだ台が横を通り過ぎるまで戻らずに立つ（(p4)）→ 今の位置。頼んだ台が無ければ戻る → 元の所。"""
    assert _seen(8.0, HOME, "passing", P.WAITING) == 8.0
    assert _seen(8.0, HOME, "", P.WAITING) == HOME
