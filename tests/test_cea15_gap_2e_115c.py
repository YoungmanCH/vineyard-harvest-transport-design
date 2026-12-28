"""一覧 115 の続き（(h9) ③）: まだ入口に着いていない台（着くまで lead_m 走る）は、着くまでの間、だれも止めない。書き手 2e
（2026-12-23。決めの文から。直しは見ていない）。

場面: 幅 1.32 m（横の範囲 1.5115 m）・畝間 2.0 m・畝 40 m・0.5 m/s。台は入口 y0 = 0 から奥 30 へ入る道で、入口まで lead_m 走る。
人は y = 10 で残り 0.1 kg を摘み（70 kg/h で 5.1429 s）、台の来る側へ歩く。
- 同じ通路の次の房 1.0（0.1 kg で終わり）: 歩き 9 ÷ 0.79 = 11.3924 s → 歩き終わり 16.5353 s、摘み終わり 21.6781 s。
- ほかの通路の房 (y = 10): 出口 0 を通って 10 + 4 + 10 = 24 m → 5.1429 + 30.3797 = 35.5226 s。
台が入口に着くのは lead_m ÷ 0.5 秒後。1.0 は、台が入口に着いた時に、もう横の範囲の中（1.0 ≤ 1.5115）。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic import use_wait_est
from src.sim_rt.traffic.est import wait_est
from tests import _world15 as W

KG = 0.1


def _wait(elsewhere: bool, lead_m: float, far: bool) -> float:
    """far は、上下を裏返した形（奥の入口 40 から手前へ入る）。"""
    def m(y: float) -> float:
        return 40.0 - y if far else y
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20", r=1)
    assert w.traffic is not None
    stop = (wait_est.Stop(m(10.0), KG, True, m(0.0), 24.0) if elsewhere else wait_est.Stop(m(1.0), KG))
    who = wait_est.Person(m(10.0), "PICKING", W.RATE, KG, (stop,))
    return use_wait_est.group_wait_of(w.traffic, 0, m(0.0), m(30.0), [(who, False)], [], lead_m=lead_m)


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("elsewhere, lead_m, want", [
    (False, 60.0, 21.67811),
    (False, 8.4, 21.67811),
    (True, 60.0, 35.52260),
])
def test_115c_person_who_finishes_walking_before_the_vehicle_enters_clears(elsewhere: bool, lead_m: float, want: float,
                                                                           far: bool) -> None:
    """60 m 先（120 s 後に着く）: どちらの人も、着く前に歩き終える → 有限。8.4 m 先（ぎりぎり）: 台が着くのは 16.8 s、
    人の歩き終わりは 16.535 s → 有限。"""
    assert _wait(elsewhere, lead_m, far) == pytest.approx(want, abs=1e-4)


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("elsewhere, lead_m", [(False, 8.1), (False, 2.0), (False, 0.0), (True, 2.0), (True, 0.0)])
def test_115c_person_who_meets_the_vehicle_never_clears(elsewhere: bool, lead_m: float, far: bool) -> None:
    """8.1 m 先（ぎりぎり）: 台は 16.2 s に入口に着き、人の歩き終わり 16.535 s には 0.168 m 入っている → 1.0 は横の範囲の中 → ∞。
    2 m 先（4 s 後）・もう入口にいる（0 m）: 歩き終わりに、台は 1.0 を過ぎて奥にいる・出口 0 は台の向こう側 → ∞。"""
    assert _wait(elsewhere, lead_m, far) == math.inf
