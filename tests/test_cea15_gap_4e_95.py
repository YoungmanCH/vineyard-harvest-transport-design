"""一覧 95（(h10)。判断と采配の決め 2026-12-23）: ほかを待たせるので出ると決めた台（覚え OTHERS）が、出る途中で
相手が満杯になり、「引き返して渡す」「そのまま出て、入り直して渡す」を比べて決めた後は、どれを選んでも OTHERS を
解く（その後の通り方は、(h10) の見込みで比べる）。期待は文から（4e。71 の差は見ない）。

見込みで比べるのと失う時間で比べるのとで通り方が違う形は、作れない: 決めた後は相手が満杯なので、満杯まで = 0 か
（相手を止めていれば）台が失う + どくまで（unblock_s ≤ 枕地までの道のり ÷ 速さ）で、どの通り方も
max(満杯まで, 道のり ÷ 速さ + 台が失う) = 道のり ÷ 速さ + 台が失う。同じ枕地への通り方どうしは道のり・(h7) が同じ
なので、見込みの差 = 失う時間の差になり、選ぶ物が同じ。だから、OTHERS が残らない事だけを見る。

幅 0.60 m・畝間 2.0 m（すれ違えない）・畝 40 m・通路 2 の中心 x = 4.0・面 3.2 と 4.8・台 0.5 m/s。
台 0 は (4, 20.0)。ほかを待たせるので、奥の枕地 40 へ「待つ」で出ると決めてある。相手は人 1 (3.2, 12.0)。
相手は満杯で待ち始めた（この tick に比べる）。
  箱あり: 地面の箱 2 つ（3.2 と 4.8、y = 17.5）が通路をふさぐ（箱は動かない）。引き返す道（20 → 13.2）も、
    奥から入り直す道（40 → 13.2）も箱を越えるので選べない（∞）。選べるのは「渡って、手前の入口 0 から入り直す」
    だけ → 覚えは ('go_round', 40.0, 0.0, 人 1)。
  箱なし: 引き返して渡す（6.8 m）が、出て入り直す（20 + 27 m か、20 + 44 + 12 m）より短い → 引き返して渡す。
どちらも、決めた後に OTHERS は無い。
"""
from __future__ import annotations

import pytest

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, early
from tests import _world15 as W


def _world(crates: bool) -> World:
    w = W.lane_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, 20.0))
    w.robots[1].pos = (0.0, 0.0)
    W.place(w, 1, (3.2, 12.0), kg=50.0)
    w.pickers[1].crate_kg, w.pickers[1].phase = w.box_kg, P.WAITING   # 満杯で待ち始めた
    if crates:
        w.ground += [W.crate(1, (3.2, 17.5)), W.crate(2, (4.8, 17.5))]
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.0, 13.5)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None and tr.rules.one_lane
    decide.commit(tr, 0, early.SPOT, (early.HELD, 40.0, "wait", 1))   # ほかを待たせるので、40 へ待つで出る
    decide.commit(tr, 0, early.OTHERS, 1)
    decide.commit(tr, 0, early.WAY, (40.0, 1, "wait", False))
    return w


@pytest.mark.parametrize("crates, chosen", [
    pytest.param(True, ("go_round", 40.0, 0.0, 1), id="cross_and_reenter"),
    pytest.param(False, ("hand_back", None, None, 1), id="hand_back"),
])
def test_95_others_is_released_after_the_full_comparison(crates: bool, chosen: tuple) -> None:
    w = _world(crates)
    tr = w.traffic
    assert tr is not None
    early.job_of(w, tr, 0, w.pickers[1].pos, 2.0)
    assert decide.committed(tr, 0, early.FULL) == 1                     # 満杯の後の比べをした
    assert decide.committed(tr, 0, early.SPOT) == chosen
    assert decide.committed(tr, 0, early.OTHERS) is None
    traffic.begin_tick(w, 0.5)                                         # 次の tick も、覚え直さない
    early.job_of(w, tr, 0, w.pickers[1].pos, 2.0)
    assert decide.committed(tr, 0, early.OTHERS) is None
