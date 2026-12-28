"""一覧 113 の絞りの続き: 満杯を待って止まっていた台も、相手が替わって走り出す tick には、もう待っていない。書き手 2e（2026-12-23。
決めの文「その台が満杯を待って止まっている間だけ数える」から）。

場面: 1 台（幅 0.38・全長 0.53。横の範囲 0.765）・畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・0.5 m/s（1 tick 0.25 m）。台は
22 − 0.815 = 21.185 で、相手 0 (3.2, 22) の満杯（30 s 後）を待つ。人 2 は (3.2, 20.9) で長く摘む。人 1 は (4.8, 25) から (4.8, 20.2) へ
空けた人で、1 歩先 20.595 は台から 0.59 m → 人 2 と向かい合うので戻れない。相手 0 の満杯は、出て戻る秒（手前 87.37 s・奥 72.6 s）
より早いので、台は出ない。10 tick 目の配車で、相手が人 3 (3.2, 35)（満杯まで 600 s）に替わる。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from tests import _world15 as W

DT, LONG = 0.5, 6000 * W.RATE


@pytest.mark.parametrize("held", [True, False])
def test_113d_vehicle_given_a_new_partner_goes_on_instead_of_leaving(held: bool) -> None:
    """替わった tick から毎 tick 0.25 m 進み、(34.185 − 21.185) ÷ 0.25 = 52 tick で、新しい待つ所 35 − 0.815 = 34.185 に着いて止まる。
    出ると決めれば、そこで止まらずに枕地 40 へ出てしまう。戻れずにいる人 1 がいる時（held）も、いない時も、同じ動き。"""
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r, tr = w.robots[0], w.traffic
    assert tr is not None
    r.serving = None
    W.enter(w, 0, (4.0, 21.185))
    W.walker(w, 0, 3.2, [22.0, 22.5], LONG, w.box_kg - 30.0 * W.RATE)
    W.walker(w, 3, 3.2, [35.0, 35.5], LONG, w.box_kg - 600.0 * W.RATE)
    W.place(w, 2, (3.2, 20.9), kg=LONG)
    if held:
        W.place(w, 1, (4.8, 20.2), kg=LONG)
        tr.displaced[1] = (4.8, 25.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.5)
    for n in range(1, 67):
        traffic.begin_tick(w, DT)
        for pid in range(4):
            agents.step_picker(w, pid, phys, (n - 1) * DT, DT)
        if n == 10:
            r.serving, r.goal = 3, (3.2, 35.5)
        agents.step_robot(w, 0, phys, DT)
        if held and n <= 10:
            assert W.at(w.pickers[1].pos, 4.8, 20.2) and tr.blocked_tick[1] == tr.tick, n   # 替わる tick にも、戻れずにいる
        assert W.at(r.pos, 4.0, min(34.185, 21.185 + 0.25 * max(0, n - 9))), (n, r.pos)
    if held:
        assert W.at(w.pickers[1].pos, 4.8, 25.0)
