"""(m1) 人が道を空けた回数: 頼まれても、1 歩も動けない間は 0。初めの 1 歩で 1。同じ 1 回の間は増えない。

手計算: 幅 0.38 × 0.53 m・畝間 2.0 m の横の範囲 = 0.53 ÷ 2 + 0.5 = 0.765 m。人の 1 歩 = 0.79 × 0.5 = 0.395 m。
台 1 は y = 10.0 に止まり、その横に、向かいの人 2（4.8, 10.3）がいる（向かい合う 2 人の間は、この機体は通れない）。
人 1（3.2, 9.0）は、台 0（y = 3.0）に頼まれて 12.0 へ歩く。1 歩先の 9.395 は、台 1 から 0.605 m < 0.765 m なので、入れない。
台 1 が 30.0 へ去れば、9.395・9.79・10.185 と歩ける。
"""
import pytest

from src.sim_rt.state import P
from src.sim_rt.traffic import begin_tick, core
from tests import _world15 as W


def _ticks(w, phys, n: int) -> None:
    for _ in range(n):
        begin_tick(w, 0.5)
        w.traffic.ask[1] = (0, w.traffic.tick, 12.0)       # 台 0 が、頼み続ける
        core.blocked(w, 1, phys, 0.5)


def test_m1_person_asked_but_never_moved_is_not_counted():
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 3.0))                              # 頼む台は、同じ通路の中にいる
    W.enter(w, 1, (4.0, 10.0))
    W.walker(w, 1, 3.2, [9.0], 600 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [10.3], 600 * W.RATE, 0.0)
    _ticks(w, phys, 6)
    assert w.pickers[1].pos == (3.2, 9.0) and 1 in w.traffic.jam      # 頼まれたが、台 1 の手前で 1 歩も動けない
    assert w.traffic.n_step_back == 0
    w.robots[1].pos = (4.0, 30.0)                          # 台 1 が去る
    _ticks(w, phys, 1)
    assert w.pickers[1].pos[1] == pytest.approx(9.395) and w.traffic.n_step_back == 1
    _ticks(w, phys, 2)
    assert w.pickers[1].pos[1] == pytest.approx(10.185) and w.traffic.n_step_back == 1
