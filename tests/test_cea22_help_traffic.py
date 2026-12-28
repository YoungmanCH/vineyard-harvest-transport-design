"""cea15 F22: 終盤の手伝いを、混雑の世界で使う。期待値は、計画書 F22 §8.1 の手計算。"""
from __future__ import annotations

import dataclasses

import pytest

from run_cea22_f22 import GATE_PAIRS, GROUND_PAIRS, HARD, BunchProbe
from src.domain.condition import CropSpec
from src.domain.models.bunch import Bunch
from src.sim_rt import agents, helping, runner, traffic
from src.sim_rt.state import P, World
from src.sim_rt.traffic import core, early, use_wait_est
from tests import _world15 as W
from tests.monitor15 import Monitor, rules_from

BODY = (0.38, 1.0)
L, RT, FAR = 3.95, 6.05, 11.05                  # 通路 2 の左の面・右の面、通路 4 の右の面（畝間 2.5 m）


def _phys(phys, on: bool = True):
    pk = phys.picker
    return phys.model_copy(update={
        "picker": pk.model_copy(update={"help": pk.help.model_copy(update={"enabled": on})}),
        "dispatch": phys.dispatch.model_copy(update={"second_robot": True})})


def _scene(p0: tuple, p1: tuple, on: bool = True):
    """人 0 と人 1 だけの世界。p = (x, ((y, kg), …))。2 人とも先頭の房を摘み始めた所。空いた単位は無い。"""
    phys = _phys(W.phys_fix(1, BODY), on)
    w = W.lane_world(phys, "vsp_r25", r=1)
    w.board.taken[:] = [True] * len(w.board.taken)
    w.walk_s_per_kg, w.vine_kg = 0.0, 0.5
    for p in w.pickers:
        p.phase = P.DONE
    for pid, (x, ys) in enumerate((p0, p1)):
        p = w.pickers[pid]
        p.seq = tuple(Bunch(x, y, kg) for y, kg in ys)
        p.i, p.pos, p.phase, p.crate_kg, p.rate_kg_s = 0, (x, ys[0][0]), P.PICKING, 0.0, W.RATE
        p.pick_left = ys[0][1]
    return w, phys


def _up(y0: int, n: int) -> tuple:
    return tuple((float(y0 + j), 1.0) for j in range(n))


@pytest.mark.parametrize("room, on, want", [(5.0, True, 282.586), (15.0, True, 488.300), (0.5, True, 25.714),
                                            (5.0, False, 51.429)])
def test_fill_time_looks_past_the_end_of_the_row(room: float, on: bool, want: float) -> None:
    """§8.1 の 1。"""
    w, _ = _scene((L, ((20.0, 1.0),)), (RT, _up(21, 18)), on)
    w.pickers[0].crate_kg = w.box_kg - room
    assert core.fill_s(w, w.traffic, 0) == pytest.approx(want, abs=1e-3)


@pytest.mark.parametrize("ys, y0, way", [(((38.0, 3.0), (39.0, 1.0)), 39.0, 1.0), (((3.0, 3.0), (2.0, 1.0)), 2.0, -1.0)])
def test_direction_of_a_one_bunch_row(ys: tuple, y0: float, way: float) -> None:
    """§8.1 の 2。"""
    w, phys = _scene((L, ((y0, 1.0),)), (RT, ys))
    assert helping.try_help(w, 0, phys)
    assert [len(p.seq) for p in w.pickers[:2]] == [1, 1]
    for pid, want in ((1, way), (0, -way)):
        b = w.pickers[pid].seq[0]
        assert early._dp(w, pid, (b.x, b.y)) == want


def test_direction_while_walking_in_from_the_partners_side() -> None:
    """§8.1 の 3。"""
    w, phys = _scene((L, ((5.0, 1.0),)), (RT, _up(21, 18)))
    assert helping.try_help(w, 0, phys)
    assert [b.y for b in w.pickers[0].seq] == [38.0 - j for j in range(8)]
    assert (early._dp(w, 0, w.pickers[0].pos), early._dp(w, 1, w.pickers[1].pos)) == (-1.0, 1.0)


def test_partner_stops_are_read_again_after_the_split() -> None:
    """§8.1 の 4。"""
    w, phys = _scene((L, ((20.0, 1.0),)), (RT, _up(21, 18)))
    assert len(use_wait_est.person_of(w, w.traffic, 1, 0, 2).stops) == 17
    assert helping.try_help(w, 0, phys)
    assert len(use_wait_est.person_of(w, w.traffic, 1, 0, 2).stops) == 9


def _tick(w: World, phys, n: int, pids: tuple[int, ...], ask: tuple[int, float] | None) -> None:
    """n 番めの tick に、人 pids だけを進める。ask = (頼まれる人, 行く先 y)。頼むのは台 0。"""
    traffic.begin_tick(w, 0.5)
    if ask is not None:
        w.traffic.ask[ask[0]] = (0, w.traffic.tick, ask[1])
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)


def test_one_who_makes_way_does_not_choose_until_back() -> None:
    """§8.1 の 5。"""
    w, phys = _scene((L, ((20.0, W.RATE * 0.5),)), (FAR, _up(5, 18)))
    W.enter(w, 0, (5.0, 10.0))
    want = {1: 20.395, 2: 20.79, 3: 20.79, 4: 20.79, 5: 20.79, 6: 20.395, 7: 20.0}
    for n in range(1, 10):
        _tick(w, phys, n, (0,), (0, 20.79) if n <= 4 else None)
        if n <= 7:
            assert W.at(w.pickers[0].pos, L, want[n]) and w.help_log == [], n
    assert len(w.help_log) == 1 and w.help_log[0].target == 1


def test_partner_who_makes_way_keeps_the_place_to_return_to() -> None:
    """§8.1 の 6。"""
    w, phys = _scene((L, ((20.0, 1.0),)), (FAR, _up(5, 18)))
    w.pickers[0].pick_left = 0.0
    W.enter(w, 0, (10.0, 2.0))
    want = {1: 5.395, 2: 5.79, 3: 5.79, 4: 5.395, 5: 5.0}
    for n in range(1, 6):
        _tick(w, phys, n, (1,) if n == 1 else (0, 1), (1, 5.79) if n <= 2 else None)
        assert W.at(w.pickers[1].pos, FAR, want[n]), n
        assert len(w.help_log) == (0 if n == 1 else 1), n
    assert [b.y for b in w.pickers[1].seq] == [5.0 + j for j in range(10)]
    assert [b.y for b in w.pickers[0].seq] == [22.0 - j for j in range(8)]


@pytest.mark.parametrize("crop, want", [(None, 2.4375), (CropSpec(passes=2), 1.21875), (CropSpec(loss=0.5), 1.21875)])
def test_least_share_is_one_vine_of_the_fruit_left(crop: CropSpec | None, want: float) -> None:
    """§8.1 の 9。"""
    phys = _phys(W.phys_fix(1, BODY))
    w = runner.build_world(dataclasses.replace(W.cond("vsp_r25"), crop=crop), phys, u=0.0, seed=0, harvest_mode="adjacent")
    assert w.vine_kg == pytest.approx(want, abs=1e-12) and helping._min_share(w, phys) == w.vine_kg


@pytest.mark.parametrize("method, body, training, robots",
                         [(W.GATE, *p, 2) for p in GATE_PAIRS] + [(W.GROUND, *p, 2) for p in GROUND_PAIRS]
                         + [(W.GATE, "w038", tr, 4) for tr in ("vsp_r20", "vsp_r25")])
def test_small_field_with_help_has_no_impossible_moves(method: str, body: str, training: str, robots: int) -> None:
    """§8.1 の 7・8。"""
    phys = _phys(W.phys_real(body, "kg10"))
    seen: dict[str, object] = {}
    bad: list = []

    def probe(w: World, t: float) -> None:
        if not seen:
            seen["mon"], seen["bunch"] = Monitor(rules_from(w, phys)), BunchProbe(bad)
        seen["mon"](w, t)
        seen["bunch"](w, t)

    w, m, _ = W.run_small(training, method, phys, r=robots, probe=probe)
    got = seen["mon"].summary()
    assert bad == [] and {k: got[k] for k in HARD} == dict.fromkeys(HARD, 0), got["first"]
    assert m.n_help >= 1 and not w.traffic.stalled
    assert robots == 2 or m.n_second >= 1
    assert w.delivered_kg == pytest.approx(seen["bunch"].total, abs=1e-6)
