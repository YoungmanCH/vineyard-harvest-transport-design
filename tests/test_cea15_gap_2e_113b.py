"""一覧 113 の続き: 人 1 人の横は通れる幅の機体（0.38・0.60）と、台が 2 台の時。書き手 2e（2026-12-23。決めの文から。直しは見ていない）。

決め: 「待たせる」に、道を空けた後で元の所へ戻る途中の人のうち、**その台のために**戻れずにいる人も数える。止めているのが
別の台なら、数えない。

場面: 畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s。向かい合う 2 人の間は通れない（0.9 + 0.38 + 0.9 = 2.18、
0.9 + 0.60 + 0.9 = 2.4 > 2.0）。人 1 は、(4.8, 15) から空けた人で、もう頼まれていない。人 2 は 3.2 の面で長く摘む。止まっている台の
横に人 2 がいる時、人 1 がその台の横の範囲（全長 ÷ 2 + 0.5）へ入ると、向かい合う 2 人になるので、人 1 は手前で待つ。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from tests import _world15 as W

DT, LONG = 0.5, 6000 * W.RATE


def _world(size: tuple[float, float], r: int):
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=r)
    for q in w.pickers:
        q.phase = P.DONE
    for c in w.robots:
        c.serving, c.phase, c.goal = None, R.IDLE, None
    return w, phys


def _waits(w: World, rid: int, pid: int, y: float) -> None:
    """台 rid は、(3.2, y) で摘む相手 pid（満杯まで 600 s。見込んだ場所は 0.5 m 先）を待つ。"""
    W.walker(w, pid, 3.2, [y, y + 0.5], LONG, w.box_kg - 600.0 * W.RATE)
    c = w.robots[rid]
    c.serving, c.phase, c.goal = pid, R.TO_PICKUP, (3.2, y + 0.5)


def _people(w: World, y1: float, y2: float) -> None:
    W.place(w, 1, (4.8, y1), kg=LONG)
    W.place(w, 2, (3.2, y2), kg=LONG)
    assert w.traffic is not None
    w.traffic.displaced[1] = (4.8, 15.0)


def _tick(w: World, phys, n: int) -> None:
    traffic.begin_tick(w, DT)
    for pid in (0, 1, 2, 3):
        agents.step_picker(w, pid, phys, (n - 1) * DT, DT)
    for rid in range(len(w.robots)):
        agents.step_robot(w, rid, phys, DT)


@pytest.mark.parametrize("size, spot", [((0.38, 0.53), 21.185), ((0.60, 0.80), 21.05)])
def test_113b_narrow_vehicle_leaves_for_the_person_it_holds(size: tuple[float, float], spot: float) -> None:
    """1 台。相手 0 は (3.2, 22)。待つ所 = 22 − 横の範囲（0.765・0.9）− 0.05。人 1 は (4.8, 22.1)、人 2 は (3.2, 20.9)。
    人 1 の 1 歩先 21.705 は、台から 0.52・0.655 m で横の範囲の中 → 戻れない。
    手前へ出て戻る = (21.185 + 22.5) ÷ 0.5 = 87.37 s・87.1 s < 600 → 遅くとも 2 tick 目に手前へ走り出し、枕地まで止まらない
    （道には人 2 が 1 人だけで、寄れば通れる）: 84.74・84.2 → 85 tick 目に y = 0。人 1 は元の所に戻る。"""
    w, phys = _world(size, 1)
    W.enter(w, 0, (4.0, spot))
    _waits(w, 0, 0, 22.0)
    _people(w, 22.1, 20.9)
    for n in range(1, 88):
        _tick(w, phys, n)
        if n == 2:
            assert w.robots[0].pos[1] < spot - 0.2
    assert w.robots[0].pos[1] == pytest.approx(0.0, abs=1e-9)
    assert W.at(w.pickers[1].pos, 4.8, 15.0)


def _two(waiting: int) -> tuple[World, object]:
    """2 台（幅 0.38。0.38 × 2 + 0.5 + 0.6 = 1.86 ≤ 2.0 で、すれ違える）が同じ通路にいる。台 0 は y = 23.185、台 1 は y = 21.4。
    人 1 は (4.8, 22.3): 台 0 から 0.885 m、台 1 から 0.9 m で、どちらも横の範囲 + 1 歩（1.16 m）以内。近いのは台 0。
    人 1 の 1 歩先 21.905 は、台 1 から 0.505 m（人 2 (3.2, 21.2) と向かい合う）→ 止めているのは台 1。台 0 からは離れる向き。
    waiting の台が相手の満杯を待ち、もう 1 台は、あと 1000 s の荷役。"""
    w, phys = _world((0.38, 0.53), 2)
    W.enter(w, 0, (4.0, 23.185))
    W.enter(w, 1, (4.0, 21.4))
    if waiting == 0:
        _waits(w, 0, 0, 24.0)
    else:
        _waits(w, 1, 3, 22.215)
    w.robots[1 - waiting].busy_s = 1000.0
    _people(w, 22.3, 21.2)
    return w, phys


def test_113b_vehicle_stays_when_another_vehicle_holds_the_person() -> None:
    """満杯を待つのは台 0、人 1 を止めているのは荷役中の台 1。台 0 が出ても、人 1 は戻れない → 台 0 は動かない
    （いちばん近い台で決めると、台 0 が出てしまう）。"""
    w, phys = _two(0)
    for n in range(1, 41):
        _tick(w, phys, n)
        assert W.at(w.robots[0].pos, 4.0, 23.185), (n, w.robots[0].pos)
    assert W.at(w.pickers[1].pos, 4.8, 22.3) and 1 in w.traffic.displaced       # 40 tick の間、戻れずにいる


def test_113b_the_vehicle_that_holds_the_person_leaves() -> None:
    """役を入れ替える: 満杯を待つ台 1 が、人 1 を止めている（近いのは、荷役中の台 0）。手前へ出て戻る = (21.4 + 22.715) ÷ 0.5
    = 88.23 s < 600 → 台 1 が、遅くとも 2 tick 目に手前へ走り出す。21.4 ÷ 0.25 = 85.6 → 86 tick で枕地。人 1 は元の所に戻る。"""
    w, phys = _two(1)
    for n in range(1, 89):
        _tick(w, phys, n)
        if n == 2:
            assert w.robots[1].pos[1] < 21.4 - 0.2
    assert w.robots[1].pos[1] == pytest.approx(0.0, abs=1e-9)
    assert W.at(w.robots[0].pos, 4.0, 23.185) and W.at(w.pickers[1].pos, 4.8, 15.0)
