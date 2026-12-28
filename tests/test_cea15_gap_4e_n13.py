"""(h15)「止めている台が離れるまでの見込み」: 台がみな離れても人のために通れない所でも、見込みは台の分だけ
（人の分は (h5)(h6)(h9) が別に数える。判断と采配の決め 2026-12-23）。書き手 4e。置き方は 2e の inf3.py。

w038（全長 0.53 → 横の範囲 0.765）・畝間 2.0・通路 2（中心 4.0・面 3.2 と 4.8）・2 台。台 0 は手前の入口 (4, 0) から、
奥の満杯の人 0 (3.2, 36) へ。台 1 は (4, 32) で、向かいの面の人 3 (4.8, 32) と交換中（残り 10 s）。交換中の台は、本物
（agents.py の交換の始め）と同じに、相手なし・拠点へ（serving = None・TO_DEPOT・荷 1）と置き、step_robot で進める。人 2 は左の面で
30.8 から 31.8 まで摘む（長い）。台 0 が 32 を通るには、台 1 が離れ、人 2 に道を空けてもらう。
手で: まっすぐ入る道は 36 m 余り ÷ 0.5 = 72 s 余り + 台 1 を待つ（10 s + 横の範囲 × 2 ÷ 0.5 = 3.06 s、着くまでの時間を
引けば 0）+ 人 2 が空ける分（数 m の歩き）。隣の通路から奥へ回る道は 2 + 40 + 2 + 4 = 48 m 以上 ÷ 0.5 = 96 s 以上。
だから、まっすぐ通路 2 へ入る。前は、台が離れても人のために通れない所を ∞ と見て、道を空けてもらう道まで消え、
隣の通路へ回っていた。
"""
from __future__ import annotations

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R


def test_h15_vehicle_enters_straight_when_only_a_person_is_left_in_the_way() -> None:
    size = (0.38, 0.53)
    phys = W.phys_fix(3, size)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r0, r1 = w.robots
    r1.serving = None
    W.enter(w, 1, (4.0, 32.0), far=True)
    r0.serving, r0.pos = None, (4.0, 0.0)
    W.place(w, 3, (4.8, 32.0), phase=P.EXCHANGING)
    r1.serving, r1.phase, r1.busy_s, r1.bin_count = None, R.TO_DEPOT, 10.0, 1
    w.pickers[3].busy_s = 10.0
    W.walker(w, 2, 3.2, [30.8, 31.3, 31.8], 100.0, 0.0)
    traffic.begin_tick(w, 0.5)
    W.place(w, 0, (3.2, 36.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, None
    tr = w.traffic
    lanes = []
    for n in range(1, 600):
        traffic.begin_tick(w, 0.5)
        for q in (0, 2, 3):
            if w.pickers[q].phase in (P.PICKING, P.MOVING, P.WAITING):
                agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        p3 = w.pickers[3]
        if p3.phase is P.EXCHANGING:                       # 人 3 の交換（台 1 と同じ 10 s）。終われば次の房を摘む
            p3.busy_s = max(0.0, p3.busy_s - 0.5)
            if p3.busy_s <= 0.0:
                p3.phase, p3.crate_kg, p3.i, p3.pick_left = P.PICKING, 0.0, 0, 60 * W.RATE
                p3.seq = tuple(W.Bunch(4.8, 32.0 + 0.5 * i, 60 * W.RATE) for i in range(12))
        agents.step_robot(w, 0, phys, 0.5)
        agents.step_robot(w, 1, phys, 0.5)                 # 交換の残りは step_robot が使う
        k = tr.at.get(0)
        if k is not None and (not lanes or lanes[-1] != k):
            lanes.append(k)
        if w.pickers[0].phase is P.EXCHANGING:
            break
    assert w.pickers[0].phase is P.EXCHANGING
    assert lanes == [2]                                    # まっすぐ通路 2 へ（隣の通路へ行かない）
