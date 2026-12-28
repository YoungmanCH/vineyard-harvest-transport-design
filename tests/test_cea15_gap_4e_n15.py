"""(h6)「道を空けようとして、ほかの台の横の手前で進めなかった人には頼まない（その台が動けば、頼める）」の場面（書き手 4e。
置き方は 11 の 160 場面の 135 番。座標は 11 の台本の値のまま）。

w038・畝間 2.0・2 台。台 0 = (4, 22)（相手は隣の通路 3 の奥で満杯の人 0 (7.2, 36)）、台 1 = (4, 26)（相手は人 1）。
人 1 = 左 25.33 から 10 房（1 房 10 s、満杯まで 90 s）、人 2 = 右 24.71（600 s）、人 3 = 右 26.60（400 s）、人 4 = 左 18.01 から 6 房。
台 0 が人 2 に頼むと、人 2 は 1 歩よけ（24.71 → 25.10）、止まったままの台 1（26.00）の横の手前で止められる。止めた台 1 が
動かない間は、人 2 にまた頼んではいけない。前の作りでは、頼みが切れて人 2 が 24.71 へ戻ると、また頼み、4 tick で 1 回りの
輪になって、台 0 が 22.25〜22.75 を行き来した（10 tick 以内の向きの替わり 401 回）。
期待: 輪が無い。台 0 が通路の中で、10 tick 以内に向きを替えた回数は一桁。2 台とも積む。
台 1 も、200 s（400 tick）までに積む（人 1 の満杯 90 s と、数 m の寄りで足りる。2 台が互いに待った前の作りでは 950 tick）。
（この場面で台 1 が止めるのは、向かう相手の人 1 で、(h6) の「頼まない相手」。n17 の直しの後、台 1 は向かいの人 3 に
頼んで進む。「自分の止めた人には頼める」の守りは、単体の test_jam_by_the_asking_vehicle_itself_does_not_count。）
台 1 が動かない間も、長く続かない: 互いに待つ形が無ければ、台 1 が止まって待つのは、相手の人 1 の満杯（90 s）と、
ほかの台の交換（10 s）までで足りる。だから、走る用（相手へ・拠点へ。荷役の途中でない）がある台 1 が動かない tick の
続きは 200 tick（100 s）以下（前の作りは、台 0 が拠点で仕事を終えた後も、台 1 が 326 tick 以上動かなかった）。
"""
from __future__ import annotations

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R

PEOPLE = [(3.2, 25.32660578508339, 10, 10, 90), (4.8, 24.706631004425677, 1, 600, 0),
          (4.8, 26.597698053025276, 1, 400, 0), (3.2, 18.012801330560784, 6, 10, 0)]   # (x, y, 房の数, 1 房の秒, 満杯まで)


def test_h6_no_ask_loop_with_a_person_held_by_a_vehicle_that_does_not_move() -> None:
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, 26.0), far=False)
    W.enter(w, 0, (4.0, 22.0))
    W.place(w, 0, (7.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    for i, (x, y, nb, sec, fill) in enumerate(PEOPLE, 1):
        W.walker(w, i, x, [y + 0.5 * j for j in range(nb)], sec * W.RATE,
                 0.0 if fill == 0 else w.box_kg - fill * W.RATE)
    for rid in (0, 1):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
    last, lt, quick, got, t1 = 0, -99, 0, set(), None
    still = longest = 0                                    # 台 1 の、走る用があって動かない tick の続き
    for n in range(1, 1201):
        traffic.begin_tick(w, 0.5)
        for p in range(5):
            agents.step_picker(w, p, phys, (n - 1) * 0.5, 0.5)
        y0 = w.robots[0].pos[1]
        before = [r.pos for r in w.robots]
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        r1 = w.robots[1]
        going = r1.phase in (R.TO_PICKUP, R.TO_DEPOT) and r1.busy_s <= 0.0
        still = still + 1 if going and r1.pos == before[1] else 0
        longest = max(longest, still)
        dy = w.robots[0].pos[1] - y0
        sg = (dy > 1e-9) - (dy < -1e-9)
        if sg and last and sg != last and w.traffic.at.get(0) is not None:
            quick += n - lt <= 10
            lt = n
        if sg:
            last = sg
        if t1 is None and w.robots[1].bin_count:
            t1 = n
        got |= {rid for rid in (0, 1) if w.robots[rid].bin_count}
        if got == {0, 1}:
            break
    assert got == {0, 1}
    assert quick < 10
    assert t1 is not None and t1 <= 400
    assert longest <= 200
