"""どのテストも見ていなかった分かれ道（書き手 11）: (h9) ② の「すれ違う間に、向かいに人・箱がいるか」・(h5)「止めた台がどれも離れて
行く間だけ、頼み続ける」・(h12)「先にいる台の幅が取れなくなる所へは入らない」。期待は、文からの手計算。

幅 0.38・全長 0.53（横の範囲 0.265 + 0.5 = 0.765）。台 0.5 m/s・人 0.79 m/s。
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P
from src.sim_rt.traffic import core, fleet, loss

W038 = (0.38, 0.53)


def _walk_wait(y0: float, up: bool, py: float, to: float, near: float, extra: tuple[float, float]) -> float:
    """畝間 2.0 m。台 0 は (4, y0) から、up なら奥へ・でなければ手前へ。人 1（右）は、台 1 のために py から to へ歩く。箱は、左の near と、
    extra =（面の x, y）。台 0 が「待つ」で失う秒を返す。"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 1, 4.8, [py], 6000.0 * W.RATE, 0.0)
    W.enter(w, 0, (4.0, y0), far=not up)
    tr = w.traffic
    assert tr is not None
    w.robots[1].pos, tr.at[1] = (4.0, 30.0 if up else 19.6), 2
    tr.ask[1] = (1, tr.tick, to)
    w.ground += [W.crate(0, (3.2, near)), W.crate(1, extra)]
    return loss.leg(w, tr, 0, 2, y0, 40.0 if up else 0.0).wait_s


@pytest.mark.parametrize("y0, up, py, to, near, extra, wait", [
    (30.0, False, 20.4, 22.88, 21.3, (3.2, 27.5), 0.0),
    (5.0, True, 20.0, 0.0, 20.5, (3.2, 16.0), 0.0),
    (23.64, False, 20.4, 22.88, 21.3, (4.8, 23.5), 0.0),
    (23.64, False, 20.4, 22.88, 21.3, (3.2, 23.5), math.inf)], ids=["short walk", "after passing", "same side", "opposite"])
def test_h9_only_the_opposite_side_while_passing_stops_the_walking_person(
        y0: float, up: bool, py: float, to: float, near: float, extra: tuple[float, float], wait: float) -> None:
    """(h9) ② 空けに歩く人が台の横で止められるのは、すれ違う間に、台の横の範囲の「向かい」に人・箱がいる時だけ。
    - short walk: 2.48 ÷ 0.79 = 3.14 s で歩き終える。台の横に届くのは、早くても (9.6 − 0.765) ÷ 1.29 − 0.5 = 6.35 s 後なので、すれ違わない。
      台が 3.14〜6.35 s に通る所（28.43〜26.83）の横に箱 27.5 があっても、止められない。台が組の手前へ着くのは
      (30 − 21.3 − 0.765) ÷ 0.5 = 15.87 s 後 → 待たない（0 s）。
    - after passing: 20 → 0 を 25.32 s で歩く。すれ違い終わるのは (15 + 0.765) ÷ 1.29 = 12.22 s で、台は 11.11、横の範囲の先は 11.875。
      箱 16.0 の横へ台が来る時（(16 − 0.765 − 5) ÷ 0.5 = 20.47 s）には、もう後ろを歩いている → 止められない。台が組の手前へ着くのは
      (20 − 0.765 − 5) ÷ 0.5 = 28.47 s 後 → 0 s。
    - same side: 箱 23.5 は、台の横の範囲（21.323〜23.696）の中だが、歩く人と同じ右の側 → 止めない。歩き終わり 3.14 s < 台が組の手前へ着く
      (23.64 − 21.3 − 0.765) ÷ 0.5 = 3.15 s → 0 s。
    - opposite: 同じ所の、左の箱なら止める → ∞。"""
    got = _walk_wait(y0, up, py, to, near, extra)
    assert got == (math.inf if wait == math.inf else pytest.approx(wait, abs=1e-3))


@pytest.mark.parametrize("before2, held", [(13.75, False), (13.5, True), (13.25, True)], ids=["leaves", "stands", "comes"])
def test_h5_request_goes_on_only_while_every_stopping_vehicle_leaves(before2: float, held: bool) -> None:
    """(h5)「止めた台が 2 台以上なら、みな離れる向きの時だけ」頼み続ける。人 1（15.0）を、台 1（前の頭 15.75 → 今 16.0。離れた）と
    台 2（今 13.5）が止めた。台 2 も離れた（13.75 → 13.5。差 1.25 → 1.5）なら頼める。止まっている・近づいた（13.25 → 13.5）なら頼めない。"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r20", r=3)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 5.0))
    W.enter(w, 1, (4.0, 16.0))
    W.enter(w, 2, (4.0, 13.5))
    W.place(w, 1, (3.2, 15.0))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    tr.jam[1], tr.jam_by[1], tr.jam_at[1] = tr.tick, (1, 2), 15.0
    tr.jam_pos[1] = ((3.2, 15.0), ((4.0, 16.0), (4.0, 13.5)))
    tr.asking[0] = {1: 18.0}
    tr.went_from[1], tr.went_from[2] = (4.0, 15.75), (4.0, before2)
    assert core.jammed_for(tr, 0, 1) is held


@pytest.mark.parametrize("right_y, still", [(11.5, (1,)), (12.0, ())])
def test_h12_vehicle_that_would_lose_its_own_room_still_stops_the_next_one(right_y: float, still: tuple[int, ...]) -> None:
    """(h11)(h12)(h13) 台 0 を 10.2 の手前で止めた台 1（11.0）が、今もまだ止めているか。畝間 2.5 m（中心 5.0）。人 1 = 左 10.7、
    人 2 = 右 right_y。台 0 の横の範囲は 9.435〜10.965（人 1 だけ）、台 1 は 10.235〜11.765。
    - 台 0 の横: 人 1 と 2 台で 0.9 + 0.38 + 0.5 + 0.38 + 0.3 = 2.46 ≤ 2.5。台 0 は通れる。
    - 台 1 の横: 人 2 が 11.5 なら、両側の人と 2 台で 0.9 + 0.38 + 0.5 + 0.38 + 0.9 = 3.06 > 2.5。先にいる台 1 の幅が取れなくなる → まだ
      止めている。12.0 なら横の外なので、止めていない。"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r25", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (5.0, 11.0))
    W.enter(w, 0, (5.0, 9.0))
    W.place(w, 1, (3.95, 10.7))
    W.place(w, 2, (6.05, right_y))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    assert fleet._still_by(w, tr, 0, 2, 10.2, (1,)) == still
