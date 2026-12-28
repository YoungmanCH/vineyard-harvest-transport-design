"""一覧 64（書き手 4e。期待は下書き R/plan/head.md の (h6)(p4) と寸法からの手計算。直しのコードは見ていない）。

幅 1.32 m（W132。横の範囲 1.5115 m。人 1 人の横も通れない機体）・畝間 2.5 m（通路 2 の中心 x = 5.0・面 3.95 と 6.05）。
台 0 は通路 2 の入口 (5.0, 0.0)（枕地の上）にいて、奥の行き先へ向かう。行き先は 2 通り: 置き運用の箱 (6.05, 30)
（r.target）と、満杯で待つ相手 人 0 (3.95, 30)。人 1 は面 6.05 の y0 で、長く（600 s）摘む途中。人 0.79 m/s（1 tick 0.395 m）、
台 0.5 m/s（1 tick 0.25 m）。1 tick の中は、人が先、台が後。
- (h6)「入口の枕地へ出てもらう時は、乗り物が入口に着いた時」: 台はもう入口にいるので、1 tick 目に頼む。
  (p4)「乗り物がまだ入口の枕地にいる時だけ、『その入口から枕地へ出る』方が…小さければ、そちら」: 先へ歩く先は 30 m ほど先で、
  枕地 0 へ出る（y0 ≤ 2.61 m）方が小さい。
- 人は 2 tick 目から歩き、y0 ÷ 0.395 を切り上げた tick 数で枕地 0 に着く: T = 1 + ⌈y0 ÷ 0.395⌉（0.17 → 2、1.5 → 5、2.61 → 8）。
- ② (p4)「その人が出るまで、乗り物は入口で待つ」: 人が出た tick T に、台は入る（人が先に動くので、同じ tick）。T より前は動かない。
- ① (p4)「入口の枕地へ出た人は、乗り物が入口を通り過ぎた時＝機体の中心が、入口から横の範囲だけ先へ出た時」: 台の中心が 1.5115 に
  届くのは、動き始めて 7 tick 目（0.25 × 7 = 1.75）= T + 6 tick 目。それまで、人は枕地 0 にいる（通路へ 1 歩も戻らない）。
- 着く時刻の上限: 台は T から止まらずに 0.25 m/tick で進む。行き先の 30 m まで 30 ÷ 0.25 = 120 tick なので、T + 120 tick 目までに
  積む（箱）・交換を始める（相手）。
- ③ その後は台の後ろを戻り（(p4)「乗り物の後ろを歩いて戻る」。戻る間は台の横の範囲の手前〈(p1)〉）、元の所 y0 で摘みを続ける。
  空けた回数（台 0 からの頼みの始まり）は 1 回。
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R

BAND = 1.5115


@pytest.mark.parametrize("dest", ["crate", "partner"])
@pytest.mark.parametrize("y0", [0.17, 1.5, 2.61])
def test_64_person_out_at_the_gate_waits_there_until_the_vehicle_has_passed_the_gate(dest: str, y0: float) -> None:
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r25", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r, tr = w.robots[0], w.traffic
    r.serving, r.pos, r.phase = None, (5.0, 0.0), R.TO_PICKUP
    W.walker(w, 1, 6.05, [y0, y0 + 0.5], 600 * W.RATE, 0.0)
    if dest == "crate":
        r.target = W.crate(0, (6.05, 30.0))
        w.ground.append(r.target)
    else:
        W.place(w, 0, (3.95, 30.0), kg=0.0, phase=P.WAITING)
        w.pickers[0].crate_kg = w.box_kg
        r.serving, r.goal = 0, w.pickers[0].pos
    t_out = 1 + math.ceil(y0 / 0.395 - 1e-9)
    p = w.pickers[1]
    asked_n, was, done = 0, False, None
    for n in range(1, t_out + 121):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        now = 1 in tr.asking.get(0, {})
        asked_n += now and not was
        was = now
        if n == 1:
            assert now, "1 tick 目に、入口の枕地へ出てもらう"
        if n < t_out:
            assert W.at(r.pos, 5.0, 0.0), (n, r.pos)                     # ② 人が出るまで、入口で待つ
        if n == t_out:
            assert p.pos[1] == pytest.approx(0.0, abs=1e-9), (n, p.pos)  # 枕地 0 に着いた
            assert r.pos[1] == pytest.approx(0.25), (n, r.pos)           # ② 同じ tick に入る
        if t_out <= n <= t_out + 6:
            assert p.pos[1] == pytest.approx(0.0, abs=1e-9), (n, p.pos)  # ① 台が入口を通り過ぎるまで、枕地で待つ
        if n == t_out + 6:
            assert r.pos[1] == pytest.approx(1.75) and r.pos[1] >= BAND
        if n > t_out and r.pos[1] > BAND and p.phase is not P.PICKING:
            assert p.pos[1] <= r.pos[1] - BAND + 1e-6, (n, p.pos, r.pos)  # ③ 戻る間は、台の横の範囲の手前
        if r.bin_count == 1 or w.pickers[0].phase is P.EXCHANGING:
            done = n
            break
    assert done is not None and done <= t_out + 120, done                # 着く時刻の上限
    assert W.at(p.pos, 6.05, y0) and p.phase is P.PICKING                # ③ 元の所で摘みを続ける
    assert asked_n == 1                                                  # 空けたのは 1 回
