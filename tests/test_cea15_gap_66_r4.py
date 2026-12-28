"""照らし 2 周目の決め（一覧 66。(w5)(h5)(h6)(h9)）: 人は台の中心より後ろ、向かいの箱は先。値は文からの手計算（66。
2026-12-23）。

畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s・人 0.79 m/s。横の範囲 b は、幅 0.38 m が 0.765 m、
幅 0.60 m が 0.945 m。台 (4, 10) は、左 (3.2, 34) で待つ相手へ行く（34 − 1.2 = 32.8 で受け渡す）。
人 1（左）と箱（右）は、幅 0.38 m が 9.6 と 10.9（差 1.3 ≤ 1.53）、幅 0.60 m が 9.5 と 11.1（差 1.6 ≤ 1.89）。台が奥へ進むと、人が
横を離れる前に箱が横に入り、通れない（0.90 + 0.38 + 0.864 = 2.144 > 2.0）。人は中心より後ろなので、頼めない（(h6)）。
"""
from __future__ import annotations

import math

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import loss, use_ask
from tests import _world15 as W

Size = tuple[float, float]
W038, W060 = (0.38, 0.53), (0.60, 0.89)
BODIES = [pytest.param(W038, 9.6, 10.9, id="w038"),
    pytest.param(W060, 9.5, 11.1, id="w060")]
PARTNER = frozenset({0})


def _world(size: Size, y: float, picks_s: list[tuple[float, float]]) -> tuple[World, PhysicsParams]:
    """人 1 は左の y で摘んでいる。picks_s は、房ごとの (y, 摘む秒)。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 10.0))
    W.place(w, 0, (3.2, 34.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    p = w.pickers[1]
    W.walker(w, 1, 3.2, [y], picks_s[0][1] * W.RATE, 0.0)
    p.seq = tuple(type(p.seq[0])(3.2, yy, s * W.RATE) for yy, s in picks_s)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    return w, phys


def _run_one(w: World, phys: PhysicsParams, n: int) -> list[float]:
    traffic.begin_tick(w, 0.5)
    for pid in (0, 1):
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    return [w.robots[0].pos[1]]


def _run(w: World, phys: PhysicsParams, most_s: float, asks: bool = False) -> list[float]:
    """相手の箱を積むまで回し、tick ごとの台の y を返す。most_s 秒までに着かなければ外れ。asks が偽なら、だれにも
    頼まない事も見る。"""
    r, ys = w.robots[0], []
    for n in range(1, math.ceil(most_s / 0.5) + 1):
        ys += _run_one(w, phys, n)
        assert w.traffic is not None and (asks or not w.traffic.asking.get(0)), n
        if r.bin_count:
            return ys
    raise AssertionError(f"{most_s} s までに着かない: {r.pos}")


@pytest.mark.parametrize("size, y, crate", BODIES)
def test_66_asking_is_no_option_when_only_a_person_behind_blocks_with_a_crate_ahead(
        size: Size, y: float, crate: float) -> None:
    """①: 頼める人がいないので、「道を空けてもらう」は候補に出ない（頼む道は無い = None・∞）。待つ見込みは有限。"""
    w, _ = _world(size, y, [(y, 6000.0)])
    w.ground.append(W.crate(1, (4.8, crate)))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    assert use_ask.plan(w, tr, 0, 2, 10.0, 32.8, PARTNER) is None
    leg = loss.leg(w, tr, 0, 2, 10.0, 32.8, PARTNER)
    assert leg.blocked and leg.delay_s == math.inf and 0.0 < leg.wait_s < math.inf


@pytest.mark.parametrize("size, y, crate, to", [
    pytest.param(W038, 9.6, 10.9, 12.48, id="w038"),
    pytest.param(W060, 9.5, 11.1, 13.04, id="w060")])
def test_66_vehicle_steps_back_then_asks_when_the_person_picks_for_long(
        size: Size, y: float, crate: float, to: float) -> None:
    """②の 1: 人が 6000 s 摘む。待てば 6000 s。回る道は、手前の枕地へ 10 m、隣の通路へ 2 m、渡る 40 m、戻る 2 m、奥から
    34 + 1.2 = 35.2 まで 4.8 m = 58.8 m = 117.6 s で、まっすぐの 45.6 s より 72 s 長いだけ。→ 1 tick 目は手前へ向かう（9.75）。
    毎 tick 比べ直す（(h5)）ので、2 tick 目の終わりに 9.5 まで下がると、人が中心より先（か、ちょうど中心）になり、頼める。
    箱から 1.58 m・1.94 m 先 = 12.48・13.04 へ歩いてもらう。頼む時の、台の遅れ + 人が失う秒は、
    台の遅れ（歩く秒 T = 2.88 ÷ 0.79 = 3.65 s・3.54 ÷ 0.79 = 4.48 s）+ 歩く T +
    待つ (箱 + b − 9.5) ÷ 0.5 = 4.33 s・5.09 s 以下 + 戻る T
    = 15.3 s・18.6 s 以下で、回る余分の約 70 s より短い → 3 tick 目に頼む。
    着くのは、下がる 1 s + (32.8 − 9.5) ÷ 0.5 = 46.6 s + 台の遅れ T + 刻み 2 つ（1 s）まで。"""
    w, phys = _world(size, y, [(y, 6000.0)])
    w.ground.append(W.crate(1, (4.8, crate)))
    tr = w.traffic
    assert tr is not None
    start = []
    for n in range(1, 4):
        start += _run_one(w, phys, n)
        assert tr.asking.get(0, {}) == pytest.approx({} if n < 3 else {1: to}), n
    assert start[:2] == pytest.approx([9.75, 9.5])
    ys = _run(w, phys, 46.6 + (to - y) / 0.79 + 1.0 - 0.5, asks=True)   # 3 tick 目の 0.5 s は済み
    assert min(ys) >= 9.5 - 1e-6 and ys[-1] == pytest.approx(32.8, abs=1e-5)


@pytest.mark.parametrize("size, y, crate", BODIES)
def test_66_vehicle_goes_round_when_nobody_can_be_asked_soon(
        size: Size, y: float, crate: float) -> None:
    """②の 1 の、下がっても頼めない形: 人は交換の途中で、残りが 6000 s（作り物の長さ。頼むのは交換が終わってから。(h6)）。
    待つのも頼むのも 6000 s 前後なので、回る: 117.6 s + 刻み 2 つ（1 s）までに、奥から 35.2 に着く。
    手前へ向かう時、後ろの人 1 人の横は通れる（0.90 + 0.38・0.60 + 0.3 ≤ 2.0）。"""
    w, phys = _world(size, y, [(y, 6000.0)])
    w.pickers[1].phase, w.pickers[1].busy_s = P.EXCHANGING, 6000.0
    w.ground.append(W.crate(1, (4.8, crate)))
    ys = _run(w, phys, 118.6)
    assert ys[0] == pytest.approx(9.75)
    assert max(ys) == pytest.approx(40.0) and ys[-1] == pytest.approx(35.2, abs=1e-5)


@pytest.mark.parametrize("size, y, crate", BODIES)
def test_66_vehicle_waits_when_the_person_soon_leaves(
        size: Size, y: float, crate: float) -> None:
    """②の 2: 人は 10 s 摘み、手前の 8.0 へ歩く（箱から 2b より離れる: 2.9 > 1.53・3.1 > 1.89）。解けるまで
    10 + (y − 8.0) ÷ 0.79 = 12.03 s・11.90 s で、回る余分の 72 s より短い → 待つ。1 度も手前へ戻らず、
    その秒 + 走る 22.8 ÷ 0.5 = 45.6 s + 刻み 2 つ（1 s）までに着く。"""
    w, phys = _world(size, y, [(y, 10.0), (8.0, 6000.0)])
    w.ground.append(W.crate(1, (4.8, crate)))
    ys = _run(w, phys, 10.0 + (y - 8.0) / 0.79 + 45.6 + 1.0)
    assert min(ys) >= 10.0 - 1e-6 and all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))
    assert ys[-1] == pytest.approx(32.8, abs=1e-5)


@pytest.mark.parametrize("size, y, crate", [
    pytest.param(W038, 9.6, 9.5, id="w038"),
    pytest.param(W060, 9.5, 9.3, id="w060")])
def test_66_vehicle_keeps_going_when_both_are_behind(
        size: Size, y: float, crate: float) -> None:
    """③: 人も箱も中心より後ろなら、離れる向きなので、止まらずに進む: 毎 tick 0.25 m。22.8 ÷ 0.5 = 45.6 s なので、
    92 tick 目（46 s）までに着く。頼む人もいない（[]）。"""
    w, phys = _world(size, y, [(y, 6000.0)])
    w.ground.append(W.crate(1, (4.8, crate)))
    tr = w.traffic
    assert tr is not None
    assert use_ask.plan(w, tr, 0, 2, 10.0, 32.8, PARTNER) == []
    ys = _run(w, phys, 46.0)
    want = [min(10.0 + 0.25 * n, 32.8) for n in range(1, len(ys) + 1)]
    assert ys == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize("size, y, other, to", [
    pytest.param(W038, 9.6, 10.9, 11.18, id="w038"),
    pytest.param(W060, 9.5, 11.1, 11.44, id="w060")])
def test_66_the_person_ahead_is_still_asked(size: Size, y: float, other: float, to: float) -> None:
    """見張り: 先にいるのが箱でなく人なら、その人には頼める（(h6)）。後ろの人から 2b + 0.05 先 =
    9.6 + 1.58 = 11.18・9.5 + 1.94 = 11.44 へ。"""
    w, _ = _world(size, y, [(y, 6000.0)])
    W.place(w, 2, (4.8, other))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    items = use_ask.plan(w, tr, 0, 2, 10.0, 32.8, PARTNER)
    assert items is not None and {i.pid: i.to for i in items} == pytest.approx({2: to})
