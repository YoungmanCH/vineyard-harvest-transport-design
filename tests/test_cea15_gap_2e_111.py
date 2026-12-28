"""一覧 111: 拠点へ戻る台が、残りの道のりを、1 tick の持ち時間より長い秒で走らない。書き手 2e（2026-12-23。直しは見ていない）。

台は 0.5 m/s、1 tick 0.5 s で、1 tick に 0.25 m。拠点は (0, 0)、台は手前の枕地の上 (残り, 0) にいて、ほかの台も人もいない。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from tests import _world15 as W

V, DT = 0.5, 0.5
TOL = 1e-9                                       # 足し算の丸め [s]


def _alone(rest: float, loaded: bool) -> World:
    """台 0 だけが、拠点まで rest [m] の枕地にいる。loaded なら 1 箱を積んで拠点へ、でなければ空で戻る。"""
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=1)
    for p in w.pickers:
        p.phase = P.DONE
    r = w.robots[0]
    r.pos, r.serving, r.goal = (rest, 0.0), None, None
    r.phase, r.bin_count, r.carrying_kg = (R.TO_DEPOT, 1, w.box_kg) if loaded else (R.RETURNING, 0, 0.0)
    return w


@pytest.mark.parametrize("rest, ticks", [
    (0.25, 1),
    (0.2500008, 2),
    (0.250002, 2),
    (0.5000008, 3),
    (0.1, 1),
])
@pytest.mark.parametrize("loaded", [True, False])
def test_111_vehicle_never_runs_farther_than_the_seconds_it_has(rest: float, ticks: int, loaded: bool) -> None:
    """着く tick = 残り ÷ 0.25 の切り上げ: 0.25 → 1、0.2500008（0.8 µm 残る）→ 2、0.250002 → 2、0.5000008 → 3、0.1 → 1。
    どの tick でも、動いた距離 ÷ 0.5 ≤ 0.5 s。走った距離の和は、残りの道のりと同じ。着いた tick に、相が替わる。"""
    phys = W.phys_fix(1, (0.38, 0.53))
    w = _alone(rest, loaded)
    r = w.robots[0]
    going = r.phase
    for n in range(1, ticks + 1):
        x = r.pos[0]
        traffic.begin_tick(w, DT)
        agents.step_robot(w, 0, phys, DT)
        assert abs(x - r.pos[0]) / V <= DT + TOL, (n, x, r.pos)
        assert r.pos[0] == pytest.approx(max(0.0, rest - 0.25 * n), abs=TOL), n
        assert (r.phase is not going) == (n == ticks), (n, r.pos)
    assert r.pos == (0.0, 0.0)
    assert (r.travel_loaded_m if loaded else r.travel_empty_m) == pytest.approx(rest, abs=TOL)


@pytest.mark.parametrize("budget", [0.5, 0.3])
def test_111_seconds_used_are_the_distance_over_the_speed(budget: float) -> None:
    """走る口（traffic.drive_for）を直に見る。持ち時間 budget で走れる 0.5 × budget より 0.8 µm 遠い所から: 1 回目は着かず、
    持ち時間を全部使う。2 回目に、残り 0.8 µm を 1.6 µs で走って着く。2 回の秒の和 = 道のり ÷ 0.5。"""
    rest = V * budget + 8e-7
    w = _alone(rest, True)
    r = w.robots[0]
    traffic.begin_tick(w, DT)
    r.pos, arrived, used = traffic.drive_for(w, 0, (0.0, 0.0), V, budget)
    assert not arrived and used == pytest.approx(budget, abs=TOL)
    assert r.pos[0] == pytest.approx(8e-7, abs=TOL)
    traffic.begin_tick(w, DT)
    r.pos, arrived, last = traffic.drive_for(w, 0, (0.0, 0.0), V, budget)
    assert arrived and r.pos == (0.0, 0.0)
    assert last == pytest.approx(1.6e-6, abs=TOL)
    assert used + last == pytest.approx(rest / V, abs=TOL)
