"""照らし 1・2 周目の決め（一覧 24〜27・51・52・55〜57。(h5)(h6)(h9) だれに頼むか・人が待つ秒）。値は文からの手計算（66。2026-12-23）。

幅 0.38 m（横の範囲 band = 0.53 ÷ 2 + 0.5 = 0.765 m）・畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・台 0.5 m/s・
人 0.79 m/s。向かい合う 2 人（通路に沿って 2 × band = 1.53 m 以内）の間は通れない。歩く先 = 残る人・箱から
1.53 + 0.05 = 1.58 m 先（そこで、ほかの向かいの人と組になるなら、その人から 1.58 m 先）。台 0 は y = 5 から奥へ行く。
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import asks, loss, route, use_ask
from tests import _world15 as W

LEFT, RIGHT = 3.2, 4.8


def _world(spots: list[tuple[float, float]], size: tuple[float, float] = (0.38, 0.53),
           y0: float = 5.0) -> World:
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    for rb in w.robots:
        rb.serving, rb.goal, rb.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, y0))
    traffic.begin_tick(w, 0.5)
    for pid, pos in enumerate(spots, start=1):
        W.place(w, pid, pos)
    return w


def _jam(w: World, pid: int, by: int = 1) -> None:
    """人 pid は、止まっている台 by の横の手前で止められて、歩けない。"""
    tr = w.traffic
    assert tr is not None
    y = w.pickers[pid].pos[1]
    tr.jam[pid], tr.jam_by[pid], tr.jam_at[pid] = tr.tick, (by,), y
    tr.jam_pos[pid] = (w.pickers[pid].pos, (w.robots[by].pos,))


def _booked_then_jammed(w: World, book: dict[int, float], leaving: bool) -> None:
    """台 0 は、前の tick まで book の人に頼んでいた。人 1 は、台 1（12.0。leaving なら 12.25 へ離れた）に止められた。"""
    tr = w.traffic
    assert tr is not None
    tr.asking[0] = dict(book)
    for q, to in book.items():
        tr.ask[q] = (0, tr.tick - 1, to)
    _jam(w, 1)
    now = 12.25 if leaving else 12.0
    w.robots[1].pos = (4.0, now)
    tr.went_from[1] = (4.0, 12.0)
    tr.seen[1] = ((4.0, now), *tr.seen[1][1:])


def _walks_for_other(w: World, pid: int, y_to: float) -> None:
    """人 pid は、台 1 のために y_to へ歩いている途中。"""
    tr = w.traffic
    assert tr is not None
    tr.ask[pid] = (1, tr.tick, y_to)
    tr.asking[1] = {pid: y_to}
    tr.path[1] = traffic.core.Ahead(k=2, y_end=40.0, ends_inside=False, task_s=0.0, tick=tr.tick)


def _asked(w: World, y_end: float = 40.0, y0: float = 5.0) -> dict[int, float] | None:
    tr = w.traffic
    assert tr is not None
    items = use_ask.plan(w, tr, 0, 2, y0, y_end)
    return None if items is None else {i.pid: i.to for i in items}


@pytest.mark.parametrize("ys, all_ok, one_not", [
    ((10.0, 10.0, 11.2), {2: 12.78}, {1: 11.58, 3: 11.58}),
    ((10.0, 11.0, 12.0), {2: 13.58}, {1: 12.58, 3: 12.58})], ids=["side_by_side", "staggered"])
@pytest.mark.parametrize("why", ["none", "asked", "jammed"])
def test_24_person_who_stays_still_blocks_with_the_next_person(
        ys: tuple[float, float, float], all_ok: dict[int, float], one_not: dict[int, float],
        why: str) -> None:
    """一覧 24: 左・右・左の 3 人。右の人は、左の 2 人のどちらとも通れない組。
    - みな頼める: 右の 1 人が空ければ足りる。歩く先は、左の奥の人から 1.58 m 先（11.2 → 12.78・12 → 13.58）。
    - 右の人が、ほかの台に頼まれて着いて待っている・ほかの台に止められていて頼めない: 右の人は残るので、左の 2 人の
      どちらにも頼む。歩く先は、どちらも右の人から 1.58 m 先（10 → 11.58・11 → 12.58）。"""
    w = _world([(LEFT, ys[0]), (RIGHT, ys[1]), (LEFT, ys[2])])
    tr = w.traffic
    assert tr is not None
    if why == "asked":
        _walks_for_other(w, 2, ys[1])                       # 台 1 は、奥 (4, 25) から手前へ走っていて、頼みは続いている
        w.robots[1].pos, tr.at[1] = (4.0, 25.0), 2
        tr.path[1] = replace(tr.path[1], y_end=0.0)
    elif why == "jammed":
        _jam(w, 2)
    assert _asked(w) == pytest.approx(all_ok if why == "none" else one_not)


@pytest.mark.parametrize("jammed, leaving, asked", [
    (False, False, {1: 11.58}), (True, True, {1: 11.58}), (True, False, {2: 11.58})],
    ids=["free", "vehicle_leaves", "vehicle_stands"])
def test_25_asks_the_other_person_when_the_asked_one_cannot_walk(
        jammed: bool, leaving: bool, asked: dict[int, float]) -> None:
    """一覧 25・(h5): 向かい合う 2 人が y = 10。人 1 にもう頼んである。人 1 が歩ける間と、止めた台が人 1 から離れている間
    （12.0 → 12.25）は、人 1 のまま。止めた台が動かない時は、頼めないと見て比べ直すので、人 2 に頼む。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0)])
    tr = w.traffic
    assert tr is not None
    if jammed:
        _booked_then_jammed(w, {1: 11.58}, leaving)
    else:
        tr.asking[0] = {1: 11.58}
    assert _asked(w) == pytest.approx(asked)


@pytest.mark.parametrize("crate, asked", [
    (False, None), (True, {2: 11.78})], ids=["opens", "stays_blocked"])
def test_26_asks_the_one_left_when_walking_away_does_not_open_the_way(
        crate: bool, asked: dict[int, float] | None) -> None:
    """一覧 26・(h9) ②: 左の人 1 が、台 1 のために 14.0 へ歩いている途中。右の人 2 が残る。どちらも今は y = 10。
    - 箱が無い: 人 1 が歩き終えれば通れるので、人 2 には頼まずに待つ（頼む道は無い = None）。
    - 左の y = 10.2 に箱: 人 1 が歩き終えても、人 2 と箱の間は通れないので、人 2 に頼む（箱から 1.58 m 先 = 11.78）。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0)])
    if crate:
        w.ground.append(W.crate(1, (LEFT, 10.2)))
    _walks_for_other(w, 1, 14.0)
    got = _asked(w)
    assert got is None if asked is None else got == pytest.approx(asked)


@pytest.mark.parametrize("left_s", [0.0, 20.0])
def test_27_wait_leaves_out_a_stop_after_the_vehicle_has_passed(left_s: float) -> None:
    """一覧 27・(h6): 道の終わり 11.0。組 1 = y 10 の 2 人、組 2 = y 11.7 の 2 人（交換の残り left_s）。組 1 の人の歩く先は
    11.58 だと組 2 の人と並ぶので、11.7 + 1.58 = 13.28（道の終わりより先）。
    台が組 1 を通り過ぎるのは中心 10.765、組 2 のために止まるのは 11.7 − 0.765 = 10.935 で、後。だから、組 1 の人の
    「待つ」は、組 2 の遅れによらない: 着くまで 4.235 ÷ 0.5 = 8.47 s、その 1.0 s 前 = 7.47 s に歩き終え、
    5.765 ÷ 0.5 = 11.53 s に通り過ぎる → 4.06 s。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0), (LEFT, 11.7), (RIGHT, 11.7)])
    tr = w.traffic
    assert tr is not None
    if left_s:
        for q in (3, 4):
            w.pickers[q].phase, w.pickers[q].busy_s = P.EXCHANGING, left_s
    items = use_ask.plan(w, tr, 0, 2, 5.0, 11.0)
    assert items is not None
    first = next(i for i in items if i.pid in (1, 2))
    assert first.to == pytest.approx(13.28)
    assert first.est.wait_s == pytest.approx(4.06)


@pytest.mark.parametrize("crate, delay_s", [
    (False, math.inf), (True, 0.0)], ids=["opens", "stays_blocked"])
def test_51_delay_leaves_out_the_group_that_opens_when_the_asked_person_moves(
        crate: bool, delay_s: float) -> None:
    """一覧 51・(h9) ②: 26 と同じ場面で、道を比べる所（loss）の「頼む」の、台が遅れる秒。
    - 箱が有る: 人 2 がどけば、残るのは左の人 1 と左の箱だけ（同じ側）なので通れる。人 1 を待つ秒は入らない。人 2 は、台が
      着く（4.235 ÷ 0.5 = 8.47 s）より前に歩き終える（1.78 ÷ 0.79 = 2.25 s）ので、台の遅れは 0。人 1 と 2 と箱の組は、
      待つと 0 s より長くかかるので、台の失う秒が少ないのは「頼む」。
    - 箱が無い: 頼む道は無い（∞）。人 1 が歩き終える 4.0 ÷ 0.79 = 5.06 s は、台が着くより前なので、待つ秒は 0。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0)])
    if crate:
        w.ground.append(W.crate(1, (LEFT, 10.2)))
    _walks_for_other(w, 1, 14.0)
    tr = w.traffic
    assert tr is not None
    leg = loss.leg(w, tr, 0, 2, 5.0, 40.0)
    assert leg.blocked and leg.delay_s == pytest.approx(delay_s)
    assert leg.wait_s > 100.0 if crate else leg.wait_s == 0.0


@pytest.mark.parametrize("leaving, asked", [(True, {1: 8.58}), (False, {2: 8.58})],
                         ids=["vehicle_leaves", "vehicle_stands"])
def test_52_request_to_the_person_who_cannot_walk_ends_when_the_other_is_asked(
        leaving: bool, asked: dict[int, float]) -> None:
    """一覧 52・(h5): 向かい合う 2 人が y = 7。人 1 に頼んである（7 + 1.58 = 8.58 へ）。人 2 に頼む時も来ている（着くまで
    (7 − 0.765 − 5) ÷ 0.5 = 2.47 s ≤ 歩く 1.58 ÷ 0.79 = 2.0 s + 1.0 s）。
    - 人 1 を止めた台が動かない: 人 1 への頼みは消え、人 2 だけに頼む。同じ tick に 2 人が頼まれている形にならない。
    - 止めた台が人 1 から離れて行く: 人 1 に頼み続け、人 2 には頼まない。"""
    w = _world([(LEFT, 7.0), (RIGHT, 7.0)])
    _booked_then_jammed(w, {1: 8.58}, leaving)
    tr = w.traffic
    assert tr is not None
    asks._reask(w, tr, 0, 40.0)
    asks.ask_ahead(w, tr, 0, 2, 5.0, 40.0, chosen=True)
    assert tr.asking[0] == pytest.approx(asked)
    assert {q for q, a in tr.ask.items() if a[1] == tr.tick} == set(asked)


def test_52_wide_vehicle_drops_only_the_person_who_cannot_walk() -> None:
    """一覧 52・幅 1.32 m（道にいる人みなに頼む）: 人 1 と 2 に頼んであり、人 1 だけが、動かない台 1 に止められた。
    消えるのは人 1 の頼みだけで、人 2 の頼みは残る（30 + 1.5115 + 0.05 = 31.5615 へ）。人 1 には頼み直さない。"""
    w = _world([(LEFT, 6.9), (RIGHT, 7.2)], W.W132)
    _booked_then_jammed(w, {1: 31.5615, 2: 31.5615}, False)
    tr = w.traffic
    assert tr is not None
    asks._reask(w, tr, 0, 30.0)
    asks.ask_ahead(w, tr, 0, 2, 5.0, 30.0, chosen=True)
    assert tr.asking[0] == pytest.approx({2: 31.5615})
    assert {q for q, a in tr.ask.items() if a[1] == tr.tick} == {2}


@pytest.mark.parametrize("y0, by, to", [(5.0, 1, 14.0), (9.235, 0, 8.42)], ids=["other", "self"])
def test_55_asks_the_one_left_when_the_walker_is_held(y0: float, by: int, to: float) -> None:
    """一覧 55・(h9) ②「頼まずに待つ」は、歩いている間だけ。左の人 1 は、台 1 に頼まれたが、止まっている台のために進めない。
    人 1 は頼めない人として今の位置（y = 10）に残るので、右の人 2 に頼む（10 + 1.58 = 11.58）。
    - other: ほかの台に止められている。
    - self: 台 0 自身が止めている。奥から来る台 1 のために 10 − 1.58 = 8.42 へ歩く人 1 を、y = 9.235 の台 0（横の範囲の
      端 10.0 に人 2 がいる）が止める形。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0)], y0=y0)
    _walks_for_other(w, 1, to)
    _jam(w, 1, by)
    assert _asked(w, y0=y0) == pytest.approx({2: 11.58})


@pytest.mark.parametrize("booked, asked", [
    ({}, {3: 11.98}), ({4: 11.98}, {4: 11.98})], ids=["new", "booked"])
def test_56_keeps_the_asked_person_while_others_walk_away(
        booked: dict[int, float], asked: dict[int, float]) -> None:
    """一覧 56・(h5) 頼んだら、選び直さない: 左の人 1・右の人 2（y = 10）が、台 1 のために 23・26 へ歩いている途中。左の人 3・
    右の人 4（y = 10.4）が残り、1 と 2 が去っても通れない。歩く先は 10.4 + 1.58 = 11.98。
    - まだだれにも頼んでいない: 見込みも場所も同じなので、番号の若い人 3。
    - 人 4 に頼んである: 人 4 のまま。"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0), (LEFT, 10.4), (RIGHT, 10.4)])
    _walks_for_other(w, 1, 23.0)
    _walks_for_other(w, 2, 26.0)
    tr = w.traffic
    assert tr is not None
    tr.asking[0] = dict(booked)
    assert _asked(w) == pytest.approx(asked)


@pytest.mark.parametrize("chosen, asked", [(False, {1}), (True, {1, 2})], ids=["wait", "ask"])
def test_57_vehicle_stopped_by_people_asks_a_new_one_only_when_asking_is_chosen(
        monkeypatch: pytest.MonkeyPatch, chosen: bool, asked: set[int]) -> None:
    """一覧 57・(h5): 台 0 が、y = 10 の 2 人（もう頼んだ人 1 と、頼んでいない人 2）の手前 9.235 で止められた。頼む時が来た人として
    人 2 が出ても、選んだ道が「待つ」なら、頼まない。「頼む」なら、頼む。（だれが出るか・どの道を選ぶかは、ここでは与える。）"""
    w = _world([(LEFT, 10.0), (RIGHT, 10.0)], y0=9.235)
    tr = w.traffic
    assert tr is not None
    tr.asking[0] = {1: 11.58}
    new = use_ask.Item(2, 11.58, use_ask.Est(0.0, 0.0, 0.0, 0.0), 0.0, 0.0, group=(1, 2))
    way = route.way
    monkeypatch.setattr(use_ask, "due_items", lambda *a, **k: [new])
    monkeypatch.setattr(route, "way", lambda *a, **k: replace(
        way(*a, **k), asks=frozenset({2}) if chosen else frozenset()))
    r = w.robots[0]
    r.pos, _ = traffic.drive(w, 0, (4.0, 40.0), 0.25)
    assert W.at(r.pos, 4.0, 9.235)
    assert set(tr.asking[0]) == asked
