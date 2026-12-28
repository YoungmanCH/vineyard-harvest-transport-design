"""(h5)「入口でも、通路の中でも、引き返す途中でも、同じ計算である」: 後退と決めた台も、人に道を空けてもらえる（書き手 4e。
置き方は 11）。w038（横の範囲 0.765）・畝間 2.0・通路 2（中心 4.0・面 3.2 と 4.8）・2 台。
台 0 = (4, 20)。相手は隣の通路 3 の奥の満杯の人 0 (7.2, 36)。台 1 = (4, 26)。相手は人 1。
人 1 = 左の面 23.971 から 0.5 m おきに 10 房（1 房 10 s、満杯まで 60 s）。人 2 = 右 24.397（600 s）。人 3 = 右 26.0（400 s）。
台 0 は通路 2 を奥へ上るが、台 1 と人 2・3 に塞がれ、(h13) で来た道を手前の枕地 0 へ下がると決める。下がる道の後ろには
人 1 がいる。頼めないと、台 0 は人 1 の所で止まり、台 1 の後ろの組は「待つ = ∞」で、どちらも動かない。
手で: 台 0 は 0 へ下がって（20 m 余り / 0.5 m/s ≈ 50 s 余り）通路 3 へ回り、0 → 36 を上る（4 m + 36 m / 0.5 = 80 s）。
台 1 は人 1 の満杯（60 s、人 1 が少し歩く分を足しても 100 s 前後）で積む。だから 2 台とも 300 s（600 tick）までに積む。
後退の間、台 0 は y が増えない（(h13)(h15): 進む向きと反対の枕地へ出る。前の枕地 40 へは回らない）。
"""
from __future__ import annotations

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R


def test_a_vehicle_backing_out_can_ask_people_and_both_vehicles_load() -> None:
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 20.0))
    W.enter(w, 1, (4.0, 26.0))
    W.place(w, 0, (7.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 3.2, [23.971 + 0.5 * i for i in range(10)], 10 * W.RATE, w.box_kg - 60 * W.RATE)
    W.place(w, 2, (4.8, 24.397), kg=600 * W.RATE)
    W.place(w, 3, (4.8, 26.0), kg=400 * W.RATE)
    for rid in (0, 1):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
    loaded, backed, y_prev, rose = {}, False, w.robots[0].pos[1], False
    for n in range(1, 601):
        traffic.begin_tick(w, 0.5)
        for pid in range(4):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
            if w.robots[rid].bin_count and rid not in loaded:
                loaded[rid] = n
        y = w.robots[0].pos[1]
        if 0 in w.traffic.back:
            backed = True
            assert w.traffic.back[0][1] == 0.0               # 下がる先は手前の枕地（来た向きと反対）
            rose = rose or y > y_prev + 1e-9
        y_prev = y
        if len(loaded) == 2:
            break
    assert backed and not rose
    assert set(loaded) == {0, 1}
