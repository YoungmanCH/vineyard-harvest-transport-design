"""一覧 113 の絞り: 戻れずにいる人を「待たせる」に数えるのは、その台が満杯を待って止まっている間だけ（走る途中・道をふさがれて
止まる台は、待っていない）。書き手 2e（2026-12-23。決めの文から。直しは見ていない）。

場面: 1 台（幅 0.38・全長 0.53。横の範囲 0.765）・畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・0.5 m/s（1 tick 0.25 m）。相手 0 は
(3.2, 35) で摘み、満杯まで 600 s。待つ所 = 35 − 0.765 − 0.05 = 34.185 へ走る途中の台は、出て戻る秒（(20.4 + 35.5) ÷ 0.5 = 111.8 s）
が満杯までより短いので、数えれば引き返してしまう。人 1 は、(4.8, 25) から、台の後ろへ空けた人で、もう頼まれていない。人 2 は
(3.2, 20.9) で長く摘む。台が人 2 の横にいる間、人 1 が台の横の範囲へ入ると、向かい合う 2 人（0.9 + 0.38 + 0.9 = 2.18 > 2.0）になるので、
人 1 は台の後ろで止まる。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from tests import _world15 as W

DT, LONG = 0.5, 6000 * W.RATE
PHYS = W.phys_fix(1, (0.38, 0.53))


def _on_the_way(y_car: float, warm: int, wall: bool) -> World:
    """台を y_car から warm tick 走らせた後の世界（走る途中・止まっている途中の状態を、本物の動きで作る）。wall なら、行く手の
    y = 21.9 に、長く摘む向かい合う 2 人がいる。人 1 は、まだいない。"""
    w = W.lane_world(PHYS, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (4.0, y_car))
    W.walker(w, 0, 3.2, [35.0, 35.5], LONG, w.box_kg - 600.0 * W.RATE)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 35.5)
    W.place(w, 2, (3.2, 20.9), kg=LONG)
    if wall:
        W.place(w, 3, (3.2, 21.9), kg=LONG)
        W.place(w, 4, (4.8, 21.9), kg=LONG)
    for n in range(1, warm + 1):
        _tick(w, n)
    return w


def _made_way(w: World, y: float) -> None:
    W.place(w, 1, (4.8, y), kg=LONG)
    assert w.traffic is not None
    w.traffic.displaced[1] = (4.8, 25.0)


def _tick(w: World, n: int) -> None:
    traffic.begin_tick(w, DT)
    for pid in range(5):
        agents.step_picker(w, pid, PHYS, (n - 1) * DT, DT)
    agents.step_robot(w, 0, PHYS, DT)


def test_113c_vehicle_passing_by_does_not_turn_back() -> None:
    """走る途中: 台は 18.4 から 8 tick 走って y = 20.4。人 1 は (4.8, 19.4)。1 歩先 19.795 は台から 0.605 m → その次の tick に戻れない。
    台は通り過ぎる所で、待っていない → 毎 tick 0.25 m 進み、(34.185 − 20.4) ÷ 0.25 = 55.14 → 56 tick 目に待つ所へ着いて止まる。
    人 1 は、元の所に戻る。"""
    w = _on_the_way(18.4, 8, False)
    assert W.at(w.robots[0].pos, 4.0, 20.4)
    _made_way(w, 19.4)
    tr = w.traffic
    assert tr is not None
    for n in range(1, 61):
        _tick(w, 8 + n)
        if n == 1:
            assert W.at(w.pickers[1].pos, 4.8, 19.4) and tr.blocked_tick[1] == tr.tick      # この場面で、止められている
        assert W.at(w.robots[0].pos, 4.0, min(34.185, 20.4 + 0.25 * n)), (n, w.robots[0].pos)
    assert W.at(w.pickers[1].pos, 4.8, 25.0)


def test_113c_vehicle_stopped_by_a_closed_way_does_not_turn_back() -> None:
    """道をふさがれて止まる: 台は 20.0 から 4 tick で 21.0 に着き、次の 1 歩 21.25 が、2 人の手前 21.9 − 0.765 = 21.135 を越えるので、
    21.0 で止まる（満杯は先なので、まだ頼まない）。8 tick 止まった後、人 1 が (4.8, 20.1) にいる: 1 歩先 20.495 は台から 0.505 m →
    戻れない。台は、満杯を待って止まっているのではない → 40 tick の間、動かない。"""
    w = _on_the_way(20.0, 12, True)
    assert W.at(w.robots[0].pos, 4.0, 21.0)
    _made_way(w, 20.1)
    tr = w.traffic
    assert tr is not None
    for n in range(1, 41):
        _tick(w, 12 + n)
        assert W.at(w.robots[0].pos, 4.0, 21.0), (n, w.robots[0].pos)
        assert W.at(w.pickers[1].pos, 4.8, 20.1) and tr.blocked_tick[1] == tr.tick, n
