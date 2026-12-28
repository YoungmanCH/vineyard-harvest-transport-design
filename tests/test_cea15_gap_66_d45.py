"""15-4 の新しい決め 2 つ（(h15) 向かって来る台・(h10) 出ると決めた後の満杯）。値は決めの文からの手計算（66。2026-12-23）。

畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s・1 tick 0.5 s（0.25 m）。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, fleet
from tests import _world15 as W

W038 = (0.38, 0.53)                              # 横の範囲 0.53 ÷ 2 + 0.5 = 0.765 m


def _world(size: tuple[float, float], r: int) -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=r)
    for q in w.pickers:
        q.phase = P.DONE
    for rb in w.robots:
        rb.serving, rb.goal, rb.phase = None, None, R.IDLE
    return w, phys


@pytest.mark.parametrize("toward, y0, y1, people, clear", [
    (True, 11.0, 12.7, (9.6, 10.8, 12.0), 7.26),
    (True, 2.0, 3.7, (0.6, 1.8, 3.0), 6.93),
    (False, 11.0, 12.7, (9.6, 10.8, 12.0), 2.59)], ids=["toward", "toward_headland", "away"])
def test_d4_vehicle_coming_this_way_leaves_where_two_can_pass(
        toward: bool, y0: float, y1: float, people: tuple[float, ...], clear: float) -> None:
    """(h15) こちらへ向かって来る台が離れるまで = 2 台がすれ違える所（枕地を含む）に出るまで。離れて行く台は、今のまま
    （横の範囲 × 2）。幅 0.38 m。人 1 人の横に 2 台は並べない（1.7 + 2 × 0.38 = 2.46 > 2.0）。人がいなければ並べる（1.86）。
    左の面の人は 1.2 m おき（≤ 0.765 × 2）なので、人の並びの間に、すれ違える所は無い。台 0 は奥へ行く途中、y0 で、いちばん
    奥の人の横の範囲の始まりの手前 0.235 m（0.47 s）に止まっている。台 1 は y1 で、その人を横に入れて走っている。
    - toward: 台 1 は手前へ走る。並びの手前の端 9.6 − 0.765 = 8.835 まで
      (12.7 − 8.835) ÷ 0.5 = 7.73 s。− 0.47 = 7.26 s。
    - toward_headland: 0.6 − 0.765 < 0 なので、すれ違える所は枕地（y = 0）。3.7 ÷ 0.5 = 7.40 s。− 0.47 = 6.93 s。
    - away: 台 1 は奥へ走る。0.765 × 2 ÷ 0.5 = 3.06 s。− 0.47 = 2.59 s。
    期待: 回る余分が、この秒より 0.02 s 長ければ待ち、0.02 s 短ければ手前の枕地（0）へ出る。"""
    for extra, out in ((clear + 0.02, None), (clear - 0.02, 0.0)):
        w, _ = _world(W038, 2)
        W.enter(w, 1, (4.0, y1 + (0.25 if toward else -0.25)), far=toward)
        W.enter(w, 0, (4.0, y0))
        for pid, y in enumerate(people, start=1):
            W.place(w, pid, (3.2, y))
        r1, tr = w.robots[1], w.traffic
        r1.phase = R.TO_DEPOT
        traffic.begin_tick(w, 0.5)
        r1.pos, _ = traffic.drive(w, 1, (4.0, 0.0 if toward else 40.0), 0.25)
        assert W.at(r1.pos, 4.0, y1)                       # 台 1 は、その向きへ 1 tick 走った
        t = tr.tick
        tr.car_hold[0] = fleet.CarHold(t, t, (1,), True, 2, y0 + 0.235 + 1e-6, clear + 0.47, -1)
        traffic.begin_tick(w, 0.5)
        assert fleet.retreat(w, tr, 0, True, extra) == out, extra


def test_d4_place_to_pass_counts_the_other_vehicle_in_the_way() -> None:
    """(h15) 向かって来る台の「すれ違える所」は、待つ台を止めている、ほかの台の分も足して見る。幅 0.38 m・人も箱も無い所。
    2 台は並べるが（1.86）、3 台は並べない（2.74 > 2.0）。台は、中心 ± (0.53 ÷ 2 + 0.25) = ± 0.515 m が重なる時、並ぶ。
    台 2 は (4, 12) で荷役中（あと 100 s）。台 1 は 12.9 で、手前へ走る。台 0 は 11.75 で奥へ行く途中、11.87（12.9 − 1.03）
    に入れずに止まっている（そこから先は、台 1・2 と同じ点で重なる）。
    - 台 1 が台 2 と重ならなくなる所 = 12 − 1.03 = 10.97。(12.9 − 10.97) ÷ 0.5 = 3.86 s（台 2 を足さないと、今いる所で
      もうすれ違えるので 0 s になり、いつまでも待つ）。台 2 が離れるのは 100 s より後。早い方の 3.86 s で 2 台になる。
    - 止められた所まで 0.12 m = 0.24 s を引いて 3.62 s。
    期待: 回る余分が 3.64 s なら待ち、3.60 s なら手前の枕地（0）へ出る。"""
    for extra, out in ((3.64, None), (3.60, 0.0)):
        w, _ = _world(W038, 3)
        W.enter(w, 2, (4.0, 12.0))
        W.enter(w, 1, (4.0, 13.15), far=True)
        W.enter(w, 0, (4.0, 11.75))
        r1, tr = w.robots[1], w.traffic
        w.robots[2].phase, w.robots[2].busy_s = R.AT_PICKUP, 100.0
        r1.phase = R.TO_DEPOT
        traffic.begin_tick(w, 0.5)
        r1.pos, _ = traffic.drive(w, 1, (4.0, 0.0), 0.25)
        assert W.at(r1.pos, 4.0, 12.9)
        t = tr.tick
        tr.car_hold[0] = fleet.CarHold(t, t, (1, 2), True, 2, 11.87 + 1e-6, 3.86, -1)
        traffic.begin_tick(w, 0.5)
        assert fleet.retreat(w, tr, 0, True, extra) == out, extra


def _leaving(y: float) -> tuple[World, PhysicsParams]:
    """幅 1.32 m・1 台。台 0 は (4, y) で、まだ摘んでいる相手 0 (3.2, 20) のために、手前の枕地へ出ると決めて 1 tick 走った
    （y − 0.25）。その後、同じ相手が満杯で待ち始めた。"""
    w, phys = _world(W.W132, 1)
    W.enter(w, 0, (4.0, y))
    W.walker(w, 0, 3.2, [20.0 + 0.5 * i for i in range(10)], 50 * W.RATE, w.box_kg - 200.0 * W.RATE)
    r, tr = w.robots[0], w.traffic
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.0)
    decide.commit(tr, 0, "spot", ("held", 0.0, "none", 0))
    _tick(w, phys)
    assert W.at(r.pos, 4.0, y - 0.25)
    p = w.pickers[0]
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    return w, phys


def _tick(w: World, phys: PhysicsParams) -> None:
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


def test_d5_vehicle_turns_back_when_that_is_sooner() -> None:
    """(h10) 出る途中 (4, 10) で、相手 (3.2, 20) が満杯になった。間にだれもいない。受け渡す所は、通路に沿って 2 − 0.8 =
    1.2 m 手前の 18.8。
    - 引き返す: 8.8 m = 17.6 s。
    - 出て、同じ入口から: 10 + 18.8 = 28.8 m = 57.6 s。奥から: 10 + 4 + 40 + (40 − 21.2) = 72.8 m = 145.6 s。
    (h7) の戻る時間は、引き返しと同じ入口が同じ（18.8 ÷ 0.5 = 37.6 s）、奥はそれより長い。
    期待: 引き返す。次の tick に 10.25、その次に 10.5。"""
    w, phys = _leaving(10.25)
    for y in (10.25, 10.5):
        _tick(w, phys)
        assert W.at(w.robots[0].pos, 4.0, y), w.robots[0].pos


def test_d5_vehicle_keeps_leaving_and_compares_only_once() -> None:
    """(h10) 出る途中 (4, 2) で、相手 (3.2, 20) が満杯になった。間の人 1 (4.8, 10) は交換の途中（あと 500 s。頼めない）で、
    幅 1.32 m は、人 1 人の横も通れない（2.52 > 2.0）。
    - 引き返す: 人 1 の横の範囲の始まり 8.4885 まで 12.98 s。待つのは 500 − 12.98 = 487.02 s 以上。走る 16.8 m = 33.6 s
      と合わせて 520 s 以上（戻る 37.6 s を足して 558 s 以上）。
    - 出て、奥から: 2 + 4 + 40 + 18.8 = 64.8 m = 129.6 s。(h7) の戻る 18.8 ÷ 0.5 + 40 ÷ 0.5 = 117.6 s を足して
      247.2 s。
    期待: 出続ける。比べるのは 1 回だけなので、次の tick に人 1 がいなくなっても（引き返す方が早くなる）、枕地まで出る:
    1.75、1.50、…、0（8 tick）。"""
    w, phys = _leaving(2.25)
    W.place(w, 1, (4.8, 10.0), phase=P.EXCHANGING)
    w.pickers[1].busy_s = 500.0
    for n in range(1, 9):
        _tick(w, phys)
        assert W.at(w.robots[0].pos, 4.0, 2.0 - 0.25 * n), (n, w.robots[0].pos)
        w.pickers[1].phase = P.DONE
