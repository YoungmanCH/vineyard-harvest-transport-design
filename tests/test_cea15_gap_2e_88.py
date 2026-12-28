"""一覧 88 の ②（(h15)。判断と采配の決め 2026-12-23）: 満杯を待って止まっていた台が、この通路を出始めた tick に、
後から動く台からは、もう「待っている台」に見えない。先に動く台からは、次の tick から。期待は、文からの手計算（2e）。

畝 40 m・通路 2（中心 4.0）・拠点は手前（y = 0）・台 0.5 m/s（1 tick 0.25 m）。幅 1.32 m（すれ違えない）。
台 q は、人 1 (3.2, 10)（箱は空、RATE で摘み続ける）の後ろの待つ所で待つ: 横の範囲 =
全長 2.023 ÷ 2 + 0.5 = 1.5115 と、余り 0.05 → 10 − 1.5615 = 8.4385。6 tick 目に、見込んだ場所が隣の通路 (7.2, 20) へ
替わり、近い枕地 0 へ走り出す。台 rid は、奥の枕地の入口 (4, 40)。
  - 待っている間: 満杯まで（20 kg ÷ RATE − もう摘んだ秒）+ 交換 10 + 8.4385 ÷ 0.5。満杯までは 1000 s より長い。
  - 6 tick 目に q が動いた後: 8.1885 ÷ 0.5 = 16.377 s だけ。7 tick 目に q が動く前も、同じ 16.377 s。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import fleet
from tests import _world15 as W


@pytest.mark.parametrize("q, rid", [pytest.param(0, 1, id="seen_by_the_later_car"),
                                    pytest.param(1, 0, id="seen_by_the_earlier_car")])
def test_88_vehicle_that_starts_to_leave_is_not_waiting_any_more(q: int, rid: int) -> None:
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    w.robots[rid].pos = (4.0, 40.0)
    W.enter(w, q, (4.0, 8.4385))
    W.walker(w, 1, 3.2, [10.0], 6000 * W.RATE, 0.0)
    r, tr = w.robots[q], w.traffic
    assert tr is not None and tr.rules.one_lane
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.2, 10.0)
    seen: dict[int, float] = {}                              # 台 rid の番に見る、待つ見込み
    for n in range(1, 8):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        if n == 6:
            r.goal = (7.2, 20.0)
        if q < rid:
            agents.step_robot(w, q, phys, 0.5)
        seen[n] = fleet.car_wait_s(w, tr, rid, 2, 40.0, 30.0, 0.0)
        if q > rid:
            agents.step_robot(w, q, phys, 0.5)
        assert W.at(r.pos, 4.0, 8.4385 - 0.25 * max(0, n - 5)), (n, r.pos)
    assert seen[5] > 1000.0
    if q < rid:
        assert seen[6] == pytest.approx(8.1885 / 0.5, abs=1e-6)
        assert seen[7] == pytest.approx(7.9385 / 0.5, abs=1e-6)
    else:
        assert seen[6] > 1000.0                              # q は、まだ動いていない: 出る事は、だれにも分からない
        assert seen[7] == pytest.approx(8.1885 / 0.5, abs=1e-6)
