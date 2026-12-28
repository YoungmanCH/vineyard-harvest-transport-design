"""(p4)「着いた人は、次に歩く所へ歩くと、頼んだ乗り物の行く手を通れなくする間は、着いた所で待つ」を、2 台に続けて頼まれた
人で見る。書き手 2e（2026-12-23）。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic.base import Job
from src.sim_rt.traffic.core import Ahead
from tests import _world15 as W

A, B = 0, 1


def _run(y_a: float, first: int) -> tuple[World, list[float]]:
    """台 first、続けて台 B に頼まれた人 2 を、10 tick 動かす。返り値は、世界と、tick ごとの人 2 の y。"""
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, A, (4.0, y_a))
    W.enter(w, B, (4.0, 23.0))
    W.walker(w, 1, 3.2, [13.8], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [13.8], 6000 * W.RATE, 0.0)
    p, tr = w.pickers[2], w.traffic
    p.pos, p.phase = (4.8, 14.59), P.MOVING
    tr.plan.setdefault(A, {})["job"] = Job((4.0, 40.0))
    ys = []
    for n in range(10):
        traffic.begin_tick(w, 0.5)
        tr.path[A] = Ahead(2, 40.0, False, 0.0, False, False, 0.0, tr.tick)
        if n == 0:
            tr.ask[2] = (first, tr.tick, 14.985)
        elif n == 2:
            tr.ask[2] = (B, tr.tick, 15.38)
        agents.step_picker(w, 2, phys, n * 0.5, 0.5)
        ys.append(p.pos[1])
    # A が、残った人 1 の横を通り過ぎた（中心 14.6 > 13.8 + 0.765 = 14.565）
    w.robots[A].pos = (4.0, 14.6)
    traffic.begin_tick(w, 0.5)
    tr.path[A] = Ahead(2, 40.0, False, 0.0, False, False, 0.0, tr.tick)
    agents.step_picker(w, 2, phys, 5.0, 0.5)
    ys.append(p.pos[1])
    return w, ys


@pytest.mark.parametrize("y_a, first, stays, way, block", [
    (6.0, A, True, 5.0, 0.0),
    (13.0, A, True, 5.0, 0.0),
    (6.0, B, False, 2.0, 0.0),
    (13.0, B, True, 2.0, 3.0),
])
def test_p4_person_waits_for_every_vehicle_they_made_way_for(y_a: float, first: int, stays: bool, way: float,
                                                              block: float) -> None:
    """幅 0.38 m・畝間 2.0 m（横の範囲 0.765 m）。通路 2 の左の面 (3.2, 13.8) で人 1 が摘む。人 2 は右の面を、14.59 から
    次の房 (4.8, 13.8) へ歩く途中（1 tick 0.395 m）。台 A は (4, y_a) から奥の枕地へ向かう。台 B は (4, 23)（行く手なし）。
    頼みは、頼み直さなければ次の tick まで生きる:
    - 0 tick 目: 台 first が頼む → 14.59 + 0.395 = 14.985。1 tick 目: まだ頼まれている → 着いた所で待つ。
    - 2 tick 目: 台 B が頼む → 14.985 + 0.395 = 15.38（人 1 から 2 × 0.765 + 0.05 = 1.58 m 先）。3 tick 目: 待つ。
      ここまでの 4 tick = 2.0 s は、道を空けた秒。
    - 4 tick 目から: 頼みは終わっている。1 歩戻ると 14.985 で、人 1 と 1.185 ≤ 1.53 = 向かい合う組
      （0.9 + 0.38 + 0.9 = 2.18 > 2.0）になり、A の行く手を通れなくする。
    first = A（A にも空けた）: (p4) のとおり、比べずに 15.38 で待つ。4〜9 tick 目の 6 tick = 3.0 s も、道を空けた秒
      （2.0 + 3.0 = 5.0 s。手前で待った秒 0）。y_a によらない。
    first = B（A には空けていない）: A とは (p5) で比べる。人が待つ = A が 15.38 + 0.765 へ出るまで。台が失う = 行く先
      13.8 に立つ人 2 か、人 1 に、頼む時の秒（歩く 1.58 ÷ 0.79 = 2.0・残った人の横を通る 1.53 ÷ 0.5 = 3.06・戻る 2.0）。
      - y_a = 6.0: 待つ (16.145 − 6.0) ÷ 0.5 = 20.29 s > 失う 2.0 + 1.0 + 3.06 + 2.0 = 8.06 s → 4 tick 目に 14.985 へ歩く。
      - y_a = 13.0: 待つ (16.145 − 13.0) ÷ 0.5 = 6.29 s < 失う 7.06 + 台の遅れ (2.0 − (13.035 − 13.0) ÷ 0.5) = 8.99 s
        → 15.38 で待つ。3.0 s は、空けた秒でなく、手前で待った秒。
    A が 14.6 まで進むと（人 1 の横の範囲 14.565 の先）、もう組にならない → 待っていた人 2 は、14.985 へ歩く。"""
    w, ys = _run(y_a, first)
    assert ys[:4] == pytest.approx([14.985, 14.985, 15.38, 15.38])
    if stays:
        assert ys[4:10] == pytest.approx([15.38] * 6)
        assert ys[10] == pytest.approx(14.985)
        assert float(w.traffic.make_way_s[2]) == pytest.approx(way)
        assert float(w.traffic.person_block_s[2]) == pytest.approx(block)
    else:
        assert ys[4] == pytest.approx(14.985)
