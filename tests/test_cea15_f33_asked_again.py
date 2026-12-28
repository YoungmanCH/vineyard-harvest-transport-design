"""cea15 F33: よけられなかった人に、同じ事を頼み続けない（計画書 15-sim-fixes/F33-asked-again-and-again.md）。

世界は tests/_world15 の 60 × 40 m の垣根（畝間 2.0 m）。通路 2 の中心は x = 4.0、面は 3.2。人 1 は y 20.0 から上へ歩く途中で、台 0（y 22.0）に
頼まれて下へよけ、2 歩（0.79 m）の所で、台 1（y 18.0）に止められた。
"""
import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import core
from tests import _world15 as W

HOME, AWAY = (3.2, 20.0), (3.2, 19.21)


def jammed(phase: P = P.MOVING):
    phys = W.phys_fix(5, (0.58, 1.4))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for r in w.robots:
        r.serving, r.phase = None, R.IDLE
    for p in w.pickers:
        p.phase = P.DONE
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    W.walker(w, 1, 3.2, [30.0], 2.0, 5.0, phase)
    w.robots[0].pos, w.robots[1].pos = (4.0, 32.0), (4.0, 18.0)
    w.pickers[1].pos, tr.displaced[1] = AWAY, HOME
    tr.jam[1], tr.jam_by[1], tr.jam_at[1], tr.jam_pos[1] = tr.tick, (1,), AWAY[1], (AWAY, ((4.0, 18.0),))
    return w, phys


def step(w, phys) -> float:
    core._forget_jams(w, w.traffic)
    agents.step_picker(w, 1, phys, 0.0, 0.5)
    return w.pickers[1].pos[1]


def test_walking_back_to_where_the_yield_began_keeps_the_memory():
    """歩きは 1 tick 0.395 m。19.21 → 19.605 → 20.0 までは覚えが残り、20.395 で、自分の仕事で動いたと見て消える。"""
    w, phys = jammed()
    tr = w.traffic
    seen = []
    for _ in range(4):
        y = step(w, phys)
        core._forget_jams(w, tr)
        seen.append((round(y, 3), 1 in tr.jam))
    assert seen == [(19.605, True), (20.0, True), (20.395, False), (20.79, False)]
    assert tr.jam_home == {}


def test_the_memory_goes_when_the_robot_moves():
    w, phys = jammed()
    step(w, phys)
    w.robots[1].pos = (4.0, 17.5)
    core._forget_jams(w, w.traffic)
    assert 1 not in w.traffic.jam and w.traffic.jam_home == {}


@pytest.mark.parametrize("pos", [(3.2, 18.9), (4.8, 19.605), (3.2, 20.1)])
def test_any_other_move_drops_the_memory(pos):
    """逆の向き・向かいの面・よけ始めた所の先。"""
    w, phys = jammed()
    step(w, phys)
    w.pickers[1].pos = pos
    core._forget_jams(w, w.traffic)
    assert 1 not in w.traffic.jam


def test_a_standing_person_is_as_before():
    """立って待つ人は、元の位置へ戻る歩き（_track）で、覚えが残る（今まで通り。jam_home は使わない）。"""
    w, phys = jammed(P.WAITING)
    y = step(w, phys)
    core._forget_jams(w, w.traffic)
    assert y == pytest.approx(19.605) and 1 in w.traffic.jam and w.traffic.jam_home == {}
