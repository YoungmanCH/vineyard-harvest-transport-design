"""照らし 2 周目の決め（一覧 74。(l1)(h15)(h8)）: すれ違えない世界の、中に台がいる通路へ入るまでの待つ見込み。
期待は、文からの手計算（66。2026-12-23）。

幅 0.60 m・畝間 2.0 m（すれ違えない）・畝 40 m・通路 2 の中心 x = 4.0・台 0.5 m/s・拠点は手前（y = 0）。
「途中まで入る通路」の待つ見込み = 中の台が通路を出るまで（荷役の残り + 止まっている見込み + 出る枕地まで走る秒。
出る枕地は、分かっている進む向きの側、分からなければ拠点の側）− 入口へ着くまでの走る秒（0 より小さくしない）。
台 0 は (4, 27.71)。手前の枕地まで 27.71 ÷ 0.5 = 55.42 s、奥の枕地まで 12.29 ÷ 0.5 = 24.58 s。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, early, fleet, route
from src.sim_rt.traffic.base import Job
from tests import _world15 as W

W060, W038 = (0.60, 0.89), (0.38, 0.53)
OUT_S = 55.42                                    # 27.71 ÷ 0.5


def _two(size: tuple[float, float] = W060, y: float | None = 27.71) -> tuple[World, PhysicsParams]:
    """台 0 は通路 2 の y（None なら、いない）で、荷台の 1 箱を手前の拠点へ運ぶ。台 1 は、奥の枕地の入口 (4, 40)。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    if y is not None:
        W.enter(w, 0, (4.0, y))
        w.robots[0].phase, w.robots[0].bin_count, w.robots[0].carrying_kg = R.TO_DEPOT, 1, w.box_kg
    w.robots[1].pos = (4.0, 40.0)
    traffic.begin_tick(w, 0.5)
    assert w.traffic is not None and w.field.depot[1] == pytest.approx(0.0)
    return w, phys


def _wait(w: World, y0: float, y1: float, lead: float = 0.0) -> float:
    assert w.traffic is not None
    return fleet.car_wait_s(w, w.traffic, 1, 2, y0, y1, lead)


@pytest.mark.parametrize("y0, y1", [
    pytest.param(40.0, 28.66, id="outside_the_way"),            # ① 台 0 は、台 1 の走る区間の外
    pytest.param(40.0, 10.0, id="inside_the_way"),              # ② 区間の中
    pytest.param(0.0, 20.0, id="coming_to_the_same_gate"),      # ⑤ 台 0 の出る側から入る（向かって来る）
])
def test_74_waits_until_the_vehicle_inside_has_left_the_aisle(y0: float, y1: float) -> None:
    """①②⑤ どれも 55.42 s。入口まで 10 m 走る間（20 s）は引く → 35.42 s。40 m（80 s）なら、もう出ている → 0。"""
    w, _ = _two()
    assert _wait(w, y0, y1) == pytest.approx(OUT_S, abs=1e-6)
    assert _wait(w, y0, y1, 10.0) == pytest.approx(OUT_S - 20.0, abs=1e-6)
    assert _wait(w, y0, y1, 40.0) == 0.0


def test_74_wait_shortens_as_the_vehicle_inside_runs_out() -> None:
    """台 0 を、本物の tick で走らせる: n tick 後は (27.71 − 0.25 n) ÷ 0.5 = 55.42 − 0.5 n 秒。"""
    w, phys = _two()
    for n in range(1, 101):
        if n > 1:
            traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(w.robots[0].pos, 4.0, 27.71 - 0.25 * n), n
        assert _wait(w, 40.0, 28.66) == pytest.approx(OUT_S - 0.5 * n, abs=1e-5), n


@pytest.mark.parametrize("y0, y1", [(40.0, 28.66), (40.0, 10.0), (0.0, 20.0)])
def test_74_handling_left_and_time_held_are_added(y0: float, y1: float) -> None:
    """③ 荷役の残り 8 s → 63.42 s。人のために止まっている見込み 30 s（止まった時の値）→ 85.42 s。"""
    w, _ = _two()
    w.robots[0].busy_s = 8.0
    assert _wait(w, y0, y1) == pytest.approx(OUT_S + 8.0, abs=1e-6)
    w, _ = _two()
    assert w.traffic is not None
    w.traffic.wait_est[0] = (30.0, w.traffic.tick)
    assert _wait(w, y0, y1) == pytest.approx(OUT_S + 30.0, abs=1e-6)


def test_74_vehicle_that_decided_to_leave_by_the_far_end() -> None:
    """奥の枕地へ出ると決めた台は、奥へ出るまで: 12.29 ÷ 0.5 = 24.58 s。"""
    w, _ = _two()
    tr, r = w.traffic, w.robots[0]
    assert tr is not None
    W.walker(w, 0, 3.2, [10.0, 12.0], 20.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal, r.bin_count, r.carrying_kg = 0, R.TO_PICKUP, (3.2, 12.0), 0, 0.0
    decide.commit(tr, 0, early.SPOT, (early.HELD, 40.0, "none", 0))
    assert _wait(w, 40.0, 28.66) == pytest.approx(24.58, abs=1e-6)


def test_74_no_wait_when_nobody_is_inside_or_vehicles_can_pass() -> None:
    """④ 中に台がいなければ 0。対: すれ違える世界（幅 0.38・畝間 2.0）で、走る区間の外にいる台は、今までどおり 0。"""
    w, _ = _two(y=None)
    assert _wait(w, 40.0, 28.66) == 0.0 == _wait(w, 40.0, 10.0)
    w, _ = _two(W038)
    assert _wait(w, 40.0, 28.66) == 0.0


def test_74_goes_round_to_the_other_gate_when_the_wait_is_longer() -> None:
    """⑥ 相手は (3.2, 5) で満杯を待つ。台 1 は (4, 40)。受け渡しは 1.2 m 手前。
    - 奥から入る: 台 0 が出るまで 55.42 + (40 − 6.2) ÷ 0.5 = 67.6 → 123.02 s。
    - 手前から入る: 隣の通路へ 2 m、渡る 40 m、戻る 2 m = 88 s（この間に台 0 は出ている）+ 3.8 ÷ 0.5 = 7.6 → 95.6 s。
    → 手前へ回る。1 tick 目に、枕地を隣の通路の方へ動き、95.6 s + 刻み 4 つ（2 s。曲がり角 3 つと着く tick）までに
    渡し始める。（待つ見込みが 0 の作りでは、67.6 < 95.6 で、奥の入口で待つ。）"""
    w, phys = _two()
    W.place(w, 0, (3.2, 5.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r = w.robots[1]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 5.0)
    for n in range(1, 196):                                                 # 97.5 s
        if n > 1:
            traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        if n == 1:
            assert abs(r.pos[0] - 4.0) == pytest.approx(0.25) and r.pos[1] == pytest.approx(40.0)
        if r.bin_count:
            assert r.pos == pytest.approx((4.0, 3.8), abs=1e-5)
            return
    raise AssertionError(f"97.5 s までに渡さない: {r.pos}")


@pytest.mark.parametrize("y, want", [(27.71, 160.0), (None, 80.0)])
def test_74_aisle_crossed_end_to_end_is_not_counted_twice(y: float | None, want: float) -> None:
    """⑦ 台 1 が (4, 40) から手前の枕地 (4, 0) へ渡る。通路 2 を通る道 = 40 ÷ 0.5 = 80 s。台 0 が中にいれば、(h8) の
    「1 回通り抜ける時間」80 s だけを足す = 160 s（出るまでの 55.42 s は、足さない）。
    空いている隣の通路 1・3 を渡る道は、枕地 2 + 2 m も入れて 44 ÷ 0.5 = 88 s なので、台 0 がいれば、そちらが早い。"""
    w, _ = _two(y=y)
    tr, r = w.traffic, w.robots[1]
    assert tr is not None
    r.phase, r.bin_count, r.carrying_kg = R.TO_DEPOT, 1, w.box_kg
    cost = {o.line: o.cand.cost_s for o in route.ways(w, tr, 1, Job((4.0, 0.0)))}
    assert cost[(4.0, 40.0), (4.0, 0.0)] == pytest.approx(want, abs=1e-6)
    if y is not None:
        by_1 = (4.0, 40.0), (2.0, 40.0), (2.0, 0.0), (4.0, 0.0)
        assert cost[by_1] == pytest.approx(88.0, abs=1e-6)
