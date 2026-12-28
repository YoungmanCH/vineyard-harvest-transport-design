"""(h6)「道を空けようとして、ほかの台の横の手前で進めなかった人には頼まない（その台が動けば、頼める）」（書き手 4e）。
判断と采配の決め 2026-12-23: 止めた台（jam_by）がどれも、止めた時の位置から動いていない間は、その人に頼めない
（新しくも、続けても）。止めた台が 1 台でも動いたら、頼める。その人が自分の仕事で動いた時も、覚えを消す。
置き方: w038・畝間 2.0・2 台。人 1 は (3.2, 15.0) で、台 1 (4.0, 16.0) の横の手前で止められた（台 1 のために歩けない）。
台 0 は、その人に頼もうとする台。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P
from src.sim_rt.traffic import core


def _jammed():
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 5.0))
    W.enter(w, 1, (4.0, 16.0))
    W.place(w, 1, (3.2, 15.0))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.jam[1], tr.jam_by[1], tr.jam_at[1] = tr.tick, (1,), 15.0
    tr.jam_pos[1] = ((3.2, 15.0), ((4.0, 16.0),))
    return w, tr


def test_jam_stays_while_the_blocking_vehicle_and_the_person_do_not_move() -> None:
    """① 止めた台も人も動かない間は、3 tick より先でも頼めない。頼み続ける台（もう頼んである）も同じ。
    （前の作りは 2 tick で忘れ、止めた台が動いていないのに、また頼んでいた。）"""
    w, tr = _jammed()
    for _ in range(4):
        traffic.begin_tick(w, 0.5)
        assert core.jammed_for(tr, 0, 1)
    tr.asking[0] = {1: 18.0}
    traffic.begin_tick(w, 0.5)
    assert core.jammed_for(tr, 0, 1)


def test_jam_ends_when_the_blocking_vehicle_moves() -> None:
    """② 止めた台が動いた（0.25 m）次の tick の頭で、頼める。"""
    w, tr = _jammed()
    traffic.begin_tick(w, 0.5)
    w.robots[1].pos = (4.0, 16.25)
    traffic.begin_tick(w, 0.5)
    assert not core.jammed_for(tr, 0, 1) and 1 not in tr.jam


def test_jam_ends_when_the_person_moves_for_own_work() -> None:
    """③ その人が自分の仕事で、止められた所から動いた（次の房へ 0.5 m）次の tick の頭で、頼める。"""
    w, tr = _jammed()
    traffic.begin_tick(w, 0.5)
    w.pickers[1].pos = (3.2, 15.5)
    traffic.begin_tick(w, 0.5)
    assert not core.jammed_for(tr, 0, 1) and 1 not in tr.jam


def test_jam_stays_through_walking_back_home_and_ends_with_own_work() -> None:
    """文「その人が自分の仕事で動けば、頼める」。道を空ける歩き・元の位置へ戻る歩きは、自分の仕事に入れない。
    人 1 (3.2, 14.0) は台 0 に頼まれて 16.0 へ歩く（0.395 m/tick）。台 1 は (4.0, 16.5)、向かいに人 2 (4.8, 16.5) が摘む
    ので、人 1 が台 1 の横の範囲（16.5 − 0.765 = 15.735）へ入ると通れない組になる: 14.0 → 14.395 → 14.79 → 15.185 →
    15.58 の次の 15.975 で止められる（5 tick 目。③ 覚えを、歩けなかった所が書く）。7 tick 目に頼みが切れ、4 歩で
    14.0 へ戻る（10 tick 目に着く）。① 台 1 は動かないので、戻り終えても頼めない（前の作りは、戻る歩きで覚えを消した）。
    ② 次の房へ 0.5 m 動いた次の tick に、頼める。"""
    from src.sim_rt import agents
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 10.0))
    W.enter(w, 1, (4.0, 16.5))
    W.place(w, 1, (3.2, 14.0), kg=3000 * W.RATE)
    W.place(w, 2, (4.8, 16.5), kg=3000 * W.RATE)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.asking[0] = {1: 16.0}
    seen = {}
    for n in range(1, 16):
        if n > 1:
            traffic.begin_tick(w, 0.5)
        if n <= 6:
            tr.ask[1] = (0, tr.tick, 16.0)
        if n == 7:
            tr.asking[0] = {}
            tr.ask.pop(1, None)
        agents.step_picker(w, 1, phys, n * 0.5, 0.5)
        seen[n] = (w.pickers[1].pos[1], tr.jam_pos.get(1))
    assert seen[4][0] == pytest.approx(15.58) and seen[4][1] is None
    assert seen[5][0] == pytest.approx(15.58)
    assert seen[5][1][0][1] == pytest.approx(15.58) and seen[5][1][1] == ((4.0, 16.5),)   # ③
    assert seen[10][0] == pytest.approx(14.0) and 1 not in tr.displaced
    traffic.begin_tick(w, 0.5)
    assert core.jammed_for(tr, 0, 1)                                                     # ①
    w.pickers[1].pos = (3.2, 14.5)
    traffic.begin_tick(w, 0.5)
    assert not core.jammed_for(tr, 0, 1)                                                 # ②


def test_jam_by_the_asking_vehicle_itself_does_not_count() -> None:
    """文「ほかの台の横の手前で進めなかった人」: 台 1 が止めた人 1 に、台 1 は頼める。台 0 は頼めない。"""
    w, tr = _jammed()
    traffic.begin_tick(w, 0.5)
    assert not core.jammed_for(tr, 1, 1)
    assert core.jammed_for(tr, 0, 1)


def test_jam_by_two_vehicles_holds_until_the_other_one_moves() -> None:
    """止めた台が 2 台（台 1 と台 2）なら、台 1 も、台 2 が動くまで頼めない。台 2 が 0.25 m 動いた次の tick に頼める。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=3)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 5.0))
    W.enter(w, 1, (4.0, 16.0))
    W.enter(w, 2, (4.0, 13.5))
    W.place(w, 1, (3.2, 15.0))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.jam[1], tr.jam_by[1], tr.jam_at[1] = tr.tick, (1, 2), 15.0
    tr.jam_pos[1] = ((3.2, 15.0), ((4.0, 16.0), (4.0, 13.5)))
    for _ in range(3):
        traffic.begin_tick(w, 0.5)
        assert core.jammed_for(tr, 1, 1)
    w.robots[2].pos = (4.0, 13.25)
    traffic.begin_tick(w, 0.5)
    assert not core.jammed_for(tr, 1, 1)
