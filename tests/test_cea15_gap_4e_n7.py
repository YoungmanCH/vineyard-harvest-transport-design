"""(p4)「頼んだ後に向きを変えて、その人の所を通らなくなった時も、すぐ戻る」（書き手 4e。場面の作り直し 71。
一覧 99 の後の置き直し 4e 2026-12-23）。

w038（横の範囲 0.765）・畝間 2.0（通路 2 の中心 4.0・面 3.2 と 4.8）。通路 2 にいる台は台 0 だけ（台 1 は拠点で用が無い）。
台 0 は 12.25 から、奥の満杯の人 0 (3.2, 36) へ走る（0.25 m/tick）。人 1 は面 3.2 を 13.05 から房 14.55 へ歩く
（0.395 m/tick）。人 2 は (4.8, 15.05) で長く摘む。人 3 は (3.2, 8.0) で満杯で待つ。
一覧 99: (h9) で、歩いて行く先の房にいると見た人 1 は、着いた後の人なので、元へ戻る人として数える。人 1 は 14.55 に
いると見る。組（14.55 の人 1 と 15.05 の人 2）は、この機体は通れない。頼む相手は、失う秒の小さい人 2（2e の値:
人 1 は 9.33 s、人 2 は 6.79 s。この 2 つは手で出していない）。
人 2 の行く先: 人 1（14.55）から横の範囲 × 2 + CLEAR = 14.55 + 1.53 + 0.05 = 16.13。歩く 1.08 m は 1.367 s。
いつ頼むか（(h5) 向かい合う 2 人の 1 人）: 台が組の横の範囲（14.55 − 0.765 = 13.785）に着くまで ≤ 歩く 1.367 + 1.0 s。
  2 tick 目の頭は台 12.50: 1.285 ÷ 0.5 = 2.57 s > 2.367 → まだ。3 tick 目の頭は 12.75: 1.035 ÷ 0.5 = 2.07 s → 頼む。
1 tick 目: 台 12.50、人 1 は 13.445。2 tick 目: 台 12.75、人 1 は 13.84。3 tick 目: 台 13.00、人 1 は 14.235。台 0 が人 2 に
頼む（行く先 16.13）。人は台より先に動くので、人 2 は、まだ 15.05。
4 tick 目の頭に、台 0 の相手を人 3（台の後ろ 8.0）へ替える（相手が替わる）。人 2 は、この tick は頼みの行く先へ歩く:
15.05 + 0.395 = 15.445。人 1 は 14.235 + 0.395 > 14.55 で房に着き、摘み始める。台 0 は向きを変えて 12.75。台の道
（12.75 から後ろへ）の横の範囲 + CLEAR は 13.565 まで。人 2 の元の所 15.05 も今の所 15.445 もその外 → 頼みは、この tick で終わる。
5 tick 目: 人 2 は元の所 15.05 へ戻る（15.445 − 0.395 = 15.05 で着く）。台は 12.50。
相手を替えない時（比べ）: 4 tick 目は台 13.25 で頼みは残り、人 2 は 15.445。5 tick 目は台 13.50、人 2 は頼みの行く先へ 15.84。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R


def _run(switch: bool) -> dict[int, tuple[float, dict[int, float], float, P, float]]:
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 12.25))
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    W.place(w, 3, (3.2, 8.0))
    w.pickers[3].phase, w.pickers[3].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 3.2, [14.55 + 0.5 * i for i in range(14)], 10 * W.RATE, w.box_kg - 20 * W.RATE)
    w.pickers[1].pos, w.pickers[1].phase = (3.2, 13.05), P.MOVING
    W.walker(w, 2, 4.8, [15.05], 3000 * W.RATE, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, w.pickers[0].pos
    assert w.robots[1].phase is R.IDLE and w.robots[1].pos == (0.0, 0.0)
    seen = {}
    for n in range(1, 6):
        if switch and n == 4:
            r.serving, r.goal = 3, w.pickers[3].pos               # 相手が替わる（台の後ろの人 3 へ）
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        seen[n] = (r.pos[1], dict(w.traffic.asking.get(0, {})), w.pickers[1].pos[1], w.pickers[1].phase,
                   w.pickers[2].pos[1])
    return seen


def test_ask_ends_when_the_vehicle_turns_away_from_the_person() -> None:
    seen = _run(True)
    assert seen[1][0] == pytest.approx(12.5) and seen[1][1] == {} and seen[1][2] == pytest.approx(13.445)
    assert seen[2][0] == pytest.approx(12.75) and seen[2][1] == {} and seen[2][2] == pytest.approx(13.84)
    assert seen[3][0] == pytest.approx(13.0) and seen[3][1] == pytest.approx({2: 16.13})   # 人 2 に頼む
    assert seen[3][2] == pytest.approx(14.235) and seen[3][4] == pytest.approx(15.05)
    assert seen[4][0] == pytest.approx(12.75) and 2 not in seen[4][1]                      # 向きを変えた tick に終わる
    assert seen[4][4] == pytest.approx(15.445)                                             # この tick は、まだ頼みの行く先へ
    assert seen[4][2] == pytest.approx(14.55) and seen[4][3] is P.PICKING
    assert seen[5][4] == pytest.approx(15.05)                                              # 次の tick に元の所へ戻る
    assert seen[5][0] == pytest.approx(12.5) and 2 not in seen[5][1]


def test_ask_stays_while_the_vehicle_keeps_its_way() -> None:
    seen = _run(False)
    assert seen[3][1] == pytest.approx({2: 16.13})
    assert seen[4][0] == pytest.approx(13.25) and seen[4][1] == pytest.approx({2: 16.13})
    assert seen[5][0] == pytest.approx(13.5) and seen[5][1] == pytest.approx({2: 16.13})
    assert seen[4][4] == pytest.approx(15.445) and seen[5][4] == pytest.approx(15.84)
