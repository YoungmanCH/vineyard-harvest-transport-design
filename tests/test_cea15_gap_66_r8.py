"""照らし 3 周目の決め（一覧 74 の道の終わりが通路の中の形・一覧 78）。期待は、文からの手計算（66。2026-12-23）。

畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s（1 tick 0.25 m）・人 0.79 m/s（1 tick 0.395 m）。
横の範囲 b: 幅 0.38 m が 0.765、0.60 m が 0.945、1.32 m が 1.5115。拠点は手前（y = 0）。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import early, fleet
from tests import _world15 as W

LONG = 60000.0


def _world(size: tuple[float, float], n: int, y: float) -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=n)
    for q in w.pickers:
        q.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, y))
    return w, phys


def test_74_vehicle_whose_way_ends_inside_goes_there_and_then_home() -> None:
    """(h15)「道の終わりが通路の中なら、そこまで走ってから、拠点の側の枕地へ」。幅 0.60（すれ違えない）。台 0 は
    27.71 から、(3.2, 34) で待つ相手へ。1 tick 目の終わりは 27.96、止まる所は 34 − 1.2 = 32.8。出るまで =
    (32.8 − 27.96) ÷ 0.5 + 32.8 ÷ 0.5 = 9.68 + 65.6 = 75.28 s（途中の交換 10 s は、文のとおり数えない）。
    奥の入口からでも、手前の入口からでも同じ。"""
    w, phys = _world((0.60, 0.89), 2, 27.71)
    W.place(w, 0, (3.2, 34.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r, tr = w.robots[0], w.traffic
    assert tr is not None
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 27.96)
    assert fleet.car_wait_s(w, tr, 1, 2, 40.0, 28.66) == pytest.approx(75.28, abs=1e-5)
    assert fleet.car_wait_s(w, tr, 1, 2, 0.0, 20.0) == pytest.approx(75.28, abs=1e-5)


def _decide(w: World, phys: PhysicsParams, monkeypatch: pytest.MonkeyPatch, n: int,
            partner: float, out: float, how: str) -> None:
    """n 番めの tick（人はもう動いた）に、台 0 が、相手（人 0。左 partner。満杯まで 600 s）のために、枕地 out へ how で
    出ると決めて動く。比べの中身は、ここでは見ない（_keeps_waiting の答えを置く。test_n3 と同じ）。"""
    W.walker(w, 0, 3.2, [partner, partner + 1.0], LONG * W.RATE, w.box_kg - 600.0 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, partner + 1.0)
    monkeypatch.setattr(early, "_keeps_waiting", lambda *a, **k: (out, how))
    agents.step_robot(w, 0, phys, 0.5)


def _pair(left_s: float) -> tuple[World, PhysicsParams]:
    """幅 0.38。台 15 から奥へ。人 1 (3.2, 20)・人 2 (4.8, 20)（left_s 秒で終え、8 m 手前へ）。1 人に頼む時は、範囲の始まり
    19.235 − 0.5 × (1.58 ÷ 0.79 + 1) = 17.735 以上 → 12 tick 目（17.75）。同じ条件なので人 1。14 tick 目に 20.79。"""
    w, phys = _world((0.38, 0.53), 1, 15.0)
    W.walker(w, 1, 3.2, [20.0], LONG * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [20.0, 12.0], left_s * W.RATE, 0.0)
    tr, r = w.traffic, w.robots[0]
    assert tr is not None
    for n in range(1, 15):
        traffic.begin_tick(w, 0.5)
        for q in (1, 2):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        if n < 14:
            r.pos, _ = traffic.drive(w, 0, (4.0, 40.0), 0.25, stop=0.0)
            assert set(tr.asking.get(0, {})) == (set() if n < 12 else {1}), n
    assert W.at(w.pickers[1].pos, 3.2, 20.79) and W.at(r.pos, 4.0, 18.25)
    return w, phys


def test_78_choosing_to_wait_ends_the_request_and_does_not_ask_again(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10) 出ると決めた時は「まだ頼んでいない」から始める。「待つ」に決めた tick に、人 1 への頼みは終わり、人 1 は次の
    tick に戻り始める（20.79 − 0.395 = 20.395）。人 2 は 10 s で離れる。満杯まで 600 s なので、待つ秒は見込みに
    入らず（max）、頼めば人が秒を失う → 頼み直さない。道を空けたのは 1 回だけ。
    枕地まで 21.75 m = 43.5 s + 人 2 が離れるまで（終える 10 s・歩く 1.53 ÷ 0.79 = 2 s。もう 7 s 過ぎた）≤ 50 s。"""
    w, phys = _pair(10.0)
    tr = w.traffic
    assert tr is not None
    _decide(w, phys, monkeypatch, 14, 8.0, 40.0, "wait")
    assert not tr.asking.get(0)
    for n in range(15, 115):
        traffic.begin_tick(w, 0.5)
        for q in (1, 2):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert not tr.asking.get(0), n
        if n == 15:
            assert W.at(w.pickers[1].pos, 3.2, 20.395), w.pickers[1].pos
        if tr.at.get(0) is None:
            assert W.stats(w).n_step_back == 1
            return
    raise AssertionError(f"50 s までに枕地へ出ない: {w.robots[0].pos}")


def test_78_leaving_the_other_way_lets_the_asked_person_go_back(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """反対の枕地 0 へ出ると決めた: 人 1 は新しい道にいない → その tick に頼みが終わり、次の tick から 0.395 m ずつ戻る:
    20.395 → 20.0。台は毎 tick 0.25 m 手前へ。"""
    w, phys = _pair(LONG)
    tr = w.traffic
    assert tr is not None
    _decide(w, phys, monkeypatch, 14, 30.0, 0.0, "none")
    assert not tr.asking.get(0) and W.at(w.robots[0].pos, 4.0, 18.0)
    for n, y in ((15, 20.395), (16, 20.0), (17, 20.0)):
        traffic.begin_tick(w, 0.5)
        for q in (1, 2):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(w.pickers[1].pos, 3.2, y), (n, w.pickers[1].pos)
        assert not tr.asking.get(0) and W.at(w.robots[0].pos, 4.0, 18.0 - 0.25 * (n - 14)), n


def test_78_person_already_on_the_headland_is_kept_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """幅 1.32。人 1 (3.2, 39.3) は、奥の枕地 40 へ出て空けた（0.7 m = 2 tick）。範囲の始まり 37.7885 の 1.0 s 前 =
    37.2885 以上で頼む。その後、台が 40 へ「頼む」で出ると決めた時、人 1 は通路にいないので、頼む人の並びには出ないが、
    元の所 39.3 は道の先 → 頼みを続け、台が枕地へ出るまで 40 で待つ。"""
    w, phys = _world(W.W132, 1, 35.0)
    W.walker(w, 1, 3.2, [39.3], LONG * W.RATE, 0.0)
    tr, r = w.traffic, w.robots[0]
    assert tr is not None
    chosen = False
    for n in range(1, 60):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        out = w.pickers[1].pos[1] >= 40.0 - 1e-9
        if not chosen and out:
            assert r.pos[1] < 39.3 and set(tr.asking[0]) == {1}
            _decide(w, phys, monkeypatch, n, 25.0, 40.0, "ask")
            chosen = True
        elif chosen:
            agents.step_robot(w, 0, phys, 0.5)
        else:
            r.pos, _ = traffic.drive(w, 0, (4.0, 40.0), 0.25, stop=0.0)
        if chosen:
            assert W.at(w.pickers[1].pos, 3.2, 40.0), (n, w.pickers[1].pos)
            if tr.at.get(0) is None:
                assert W.stats(w).n_step_back == 1
                return
            assert set(tr.asking.get(0, {})) == {1}, n
    raise AssertionError("枕地へ出ない")
