"""一覧 115 の続き（(h9) ③）: 人 1 人の横も通れない機体へ向かって摘み進む人が止められるかは、その人が歩き終える時に台がいる所
（組の手前で待つ所を越えない）から見る。台が着く前に歩き終える歩きは、止められない。書き手 2e（2026-12-23。決めの文から。直しは見ていない）。

場面: 幅 1.32 m（横の範囲 1.5115 m）・畝間 2.0 m・畝 40 m。台は 30.0 から枕地 0 へ 0.5 m/s で下る。人 1 は (3.2, 10) で摘み、mid・13.0 と
台の側へ摘み進んで終わる。mid は、台が待つ所のすぐ手前 11.5 か、すぐ先 11.6。1 房は p 秒、歩きは 2 つの和で 3 ÷ 0.79 = 3.7975 s。台が待つ所は 10 + 1.5115 = 11.5115（着くのは 36.98 s）。
歩き終わり: 1 つめ p + 1.8987（11.6 なら 2.0253）、2 つめ 2p + 3.7975。その時の台 = max(11.5115, 30 − 0.5 t)。13.0 が台の横の範囲に入るのは、台が
14.5115 以下 = 30.977 s 以後。止められなければ、摘み終える 3p + 3.7975 s。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.state import P
from src.sim_rt.traffic import use_wait_est
from tests import _world15 as W


def _wait(p: float, up: bool, mid: float) -> float:
    """1 房 p 秒の時の、人 1 だけの組の、待つ見込み [s]。up は、上下を裏返した形（台は 10 から 40 へ上る）。"""
    def m(y: float) -> float:
        return 40.0 - y if up else y
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].serving = None
    W.enter(w, 0, (4.0, m(30.0)))
    W.walker(w, 1, 3.2, [m(10.0), m(mid), m(13.0)], p * W.RATE, 0.0)
    assert w.traffic is not None
    return use_wait_est.group_wait_s(w, w.traffic, 0, 2, m(30.0), m(0.0), [1], [])


@pytest.mark.parametrize("mid", [11.5, 11.6])
@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("p, want", [(5.0, 18.79747), (13.4, 43.99747)])
def test_115b_person_who_finishes_walking_before_the_vehicle_comes_clears(p: float, want: float, up: bool,
                                                                               mid: float) -> None:
    """① p = 5: 2 つめの歩き終わり 13.80 s に、台は 23.10（10 m 先）→ 有限 15 + 3.7975 = 18.7975 s。
    p = 13.4（ぎりぎり間に合う）: 30.5975 s に、台は 14.7013、13.0 まで 1.7013 > 1.5115 → 有限 40.2 + 3.7975 = 43.9975 s。"""
    assert _wait(p, up, mid) == pytest.approx(want, abs=1e-4)


@pytest.mark.parametrize("mid", [11.5, 11.6])
@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("p", [13.8, 18.0])
def test_115b_person_whose_second_walk_ends_beside_the_vehicle_never_clears(p: float, up: bool, mid: float) -> None:
    """② 1 つめの歩きは間に合う（mid 11.5 で、15.70 s に台は 22.15、19.90 s に 20.05。11.6 は 0.13 s 後）。2 つめの歩き終わりは、
    p = 13.8（ぎりぎり間に合わない）: 31.3975 s に、台は 14.3013、13.0 まで 1.3013 ≤ 1.5115 → ∞。
    p = 18: 39.7975 s に、台は待つ所 11.5115、13.0 まで 1.4885 ≤ 1.5115 → ∞。
    mid = 11.6 は、もう横にいるかを、初めの待つ所 11.5115 から見ると「離れて行く」と読み違える形。"""
    assert _wait(p, up, mid) == math.inf
