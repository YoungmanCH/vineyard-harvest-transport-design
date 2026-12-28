"""(p4)「頼んだ乗り物の行く手を通れなくする間は、着いた所で待つ」を、頼まれた時に、もう空けた所にいて、歩かずに済んだ台で見る。
書き手 2e（2026-12-23）。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic.base import Job
from src.sim_rt.traffic.core import Ahead
from tests import _world15 as W


@pytest.mark.parametrize("y1, second, stays, way, block", [
    (6.0, 1, True, 6.0, 0.0),
    (13.0, 1, True, 6.0, 0.0),
    (6.0, 0, False, 3.0, 0.0),
    (13.0, 0, True, 3.0, 3.0),
])
def test_p4_person_waits_for_a_vehicle_that_asked_without_a_step(y1: float, second: int, stays: bool, way: float,
                                                                 block: float) -> None:
    """幅 0.38 m・畝間 2.0 m（横の範囲 0.765 m）。3 台。通路 2 の左の面 (3.2, 13.8) で人 1 が摘む。人 2 は右の面を、14.59
    から次の房 (4.8, 13.8) へ歩く途中（1 tick 0.395 m）。台 1 だけが、(4, y1) から奥の枕地へ向かう行く手を持つ。台 0・2 は
    (4, 23)・(4, 26)（行く手なし）。頼みは、頼み直さなければ次の tick まで生きる:
    - 0 tick 目: 台 0 が頼む → 14.59 + 0.395 = 14.985。1 tick 目: 着いた所で待つ。
    - 2 tick 目: 台 second が、同じ 14.985 へ頼む → もう着いているので、動かない。3 tick 目: 待つ。
    - 4 tick 目: 台 2 が頼む → 14.985 + 0.395 = 15.38（人 1 から 2 × 0.765 + 0.05 = 1.58 m 先）。5 tick 目: 待つ。
      ここまでの 6 tick = 3.0 s は、道を空けた秒。
    - 6 tick 目から: 頼みは終わっている。1 歩戻ると 14.985 で、人 1 と 1.185 ≤ 1.53 = 向かい合う組
      （0.9 + 0.38 + 0.9 = 2.18 > 2.0）になり、台 1 の行く手を通れなくする。
    second = 1（台 1 も頼んだ。人は、その時は動いていない）: (p4) のとおり、比べずに 15.38 で待つ。6〜11 tick 目の 6 tick =
      3.0 s も、道を空けた秒（計 6.0 s。手前で待った秒 0）。y1 によらない。
    second = 0（台 1 は頼んでいない）: 台 1 とは (p5) で比べる（秒の内訳は test_cea15_gap_2e_p4.py と同じ）。
      - y1 = 6.0: 人が待つ (16.145 − 6.0) ÷ 0.5 = 20.29 s > 台が失う 8.06 s → 6 tick 目に 14.985 へ歩く。
      - y1 = 13.0: 人が待つ 6.29 s < 台が失う 8.99 s → 15.38 で待つ。3.0 s は、手前で待った秒。
    回数: 0 tick 目に歩き始めた 1 回だけ。台 1 の頼みでは動かない。台 2 の時は、元の位置へ戻り終えていないので、増えない。"""
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=3)
    for q in w.pickers:
        q.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for rid, y in ((1, y1), (0, 23.0), (2, 26.0)):
        W.enter(w, rid, (4.0, y))
    W.walker(w, 1, 3.2, [13.8], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [13.8], 6000 * W.RATE, 0.0)
    p, tr = w.pickers[2], w.traffic
    p.pos, p.phase = (4.8, 14.59), P.MOVING
    tr.plan.setdefault(1, {})["job"] = Job((4.0, 40.0))
    asks = {0: (0, 14.985), 2: (second, 14.985), 4: (2, 15.38)}
    ys = []
    for n in range(12):
        traffic.begin_tick(w, 0.5)
        tr.path[1] = Ahead(2, 40.0, False, 0.0, False, False, 0.0, tr.tick)
        if n in asks:
            rid, to = asks[n]
            tr.ask[2] = (rid, tr.tick, to)
        agents.step_picker(w, 2, phys, n * 0.5, 0.5)
        ys.append(p.pos[1])
    assert ys[:6] == pytest.approx([14.985] * 4 + [15.38] * 2)
    if stays:
        assert ys[6:] == pytest.approx([15.38] * 6)
        assert float(tr.make_way_s[2]) == pytest.approx(way)
        assert float(tr.person_block_s[2]) == pytest.approx(block)
    else:
        assert ys[6] == pytest.approx(14.985)
    assert W.stats(w).n_step_back == 1
