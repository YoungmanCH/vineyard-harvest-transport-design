"""一覧 115（(h9)）: 人 1 人の横も通れない機体（幅 1.32 m）が、組の手前で待つ時の「待てば解けるか」は、台が組の手前で待つ所から
見る。台の今の位置では替わらない。書き手 2e（2026-12-23。決めの文から。直しは見ていない）。

場面: 畝間 2.0 m・通路 2・畝 40 m。台の横の範囲 2.023 ÷ 2 + 0.5 = 1.5115 m。人 1 は (3.2, 17.45) で、残り 0.35 kg を摘み
（70 kg/h で 18 s）、次の房（0.35 kg）で終わる。台は y0 から枕地 0 へ下る。待つ所は、人の手前 17.45 + 1.5115 = 18.9615。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.state import P
from src.sim_rt.traffic import use_wait_est
from tests import _world15 as W


def _wait(y_car: float, y_end: float, y: float, nxt: float) -> float:
    """台が y_car から y_end へ行く時の、人 1（y で摘み、次の房は nxt）だけの組の、待つ見込み [s]。"""
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].serving = None
    W.enter(w, 0, (4.0, y_car))
    W.walker(w, 1, 3.2, [y, nxt], 0.35, 0.0)
    assert w.traffic is not None
    return use_wait_est.group_wait_s(w, w.traffic, 0, 2, y_car, y_end, [1], [])


@pytest.mark.parametrize("y_car", [20.0, 27.84, 28.09, 35.0])
@pytest.mark.parametrize("up", [False, True])
def test_115_person_whose_next_bunch_is_behind_the_vehicle_never_clears(y_car: float, up: bool) -> None:
    """次の房は 26.55 で、待つ所 18.9615 の向こう側: 人は台に止められて行けない → 台がどこにいても ∞。今の位置から見ると、
    27.84 では 26.55 が横の範囲の中（1.29 m）で ∞、28.09 では外（1.54 m）で「行けて、摘み終える」と替わってしまう。
    up は、上下を裏返した形（台は 40 へ上る）。"""
    if up:
        got = _wait(40.0 - y_car, 40.0, 40.0 - 17.45, 40.0 - 26.55)
    else:
        got = _wait(y_car, 0.0, 17.45, 26.55)
    assert got == math.inf


@pytest.mark.parametrize("y_car", [20.0, 27.84, 28.09, 35.0])
def test_115_person_walking_away_clears_at_the_same_time_from_anywhere(y_car: float) -> None:
    """直しすぎの対照: 次の房が、台から離れる側 13.0 なら、止められない。摘み終える 18 + 歩く 4.45 ÷ 0.79 = 5.633 + 摘む 18 =
    41.633 s で、台の今の位置に寄らず同じ。"""
    assert _wait(y_car, 0.0, 17.45, 13.0) == pytest.approx(41.63291, abs=1e-4)
