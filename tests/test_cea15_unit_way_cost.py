"""道の見込みのテスト: 通路 1 本の「待つ」「道を空けてもらう」から、選ぶまで（route.ways → est/pick）と、way_cost.py の式。
期待値は手計算。台 0.5 m/s。重みは、書いていなければ 1.0。"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import fleet, loss, route
from src.sim_rt.traffic.base import Job
from src.sim_rt.traffic.est.pick import ASK, WAIT, pick
from src.sim_rt.traffic.est.way_cost import early_way_cost, way_cost
from tests import _world15 as W

INF = math.inf


def _choose(mp: pytest.MonkeyPatch, wait: float, delay: float, person: float, weight: float = 1.0,
            other: float = 0.0, blocked: bool = True,
            current: str | None = None) -> tuple[str, float]:
    """枕地 (4, 0) の台 0 が、通路 2 の (4, 20) へ手前から入る道 1 本。通路の足の秒（loss.leg）と、ほかの台を待つ
    見込み（fleet.car_wait_s）を、渡した値に置き、本物の route.ways が並べた候補から、本物の pick で選ぶ。
    current は、前の tick の選び。返すのは (選び方, 失う時間 = 台の秒 + 重み × 人の秒)。"""
    w = _one("w038")
    tr = w.traffic
    tr.rules = replace(tr.rules, weight=weight)
    mp.setattr(loss, "leg", lambda *a, **k: loss.Leg(blocked, wait, delay, person))
    mp.setattr(fleet, "car_wait_s", lambda *a, **k: other)
    opts = route.ways(w, tr, 0, Job((4.0, 20.0), e_in=0.0))
    assert {o.line for o in opts} == {((4.0, 0.0), (4.0, 20.0))}
    before = next((o.cand.key for o in opts if o.cand.kind == current), None)
    c = pick([o.cand for o in opts], before)
    assert c.cost_s == pytest.approx(40.0 + c.loss_s)      # 道のり 20 m ÷ 0.5 = 40 s
    return c.kind, c.loss_s


def _one(body: str) -> World:
    """畝間 2.0 m・機体 body。台 0 が枕地 (4, 0) にいて、通路 2 に人 0 が 1 人いる世界。ほかの人は、もう終わっている。"""
    w = W.lane_world(W.phys_real(body, "kg20"), "vsp_r20", r=2)
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].pos = (4.0, 0.0)
    W.walker(w, 0, 3.2, [10.0], 100.0, 0.0)
    return w


def _is(got: tuple[str, float], how: str, lost: float) -> bool:
    return got[0] == how and got[1] == pytest.approx(lost)


def test_aisle_takes_the_smaller_of_waiting_and_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    """待つ 5.1 s と、頼む（台が遅れる 2.0 + 重み 1.0 × 人が失う 13.1 = 15.1 s）→ 待つ。失う時間 5.1 s。
    待つ 60 s なら、頼む 15.1 s の方が小さい → 失う時間 15.1 s。同じ（15.1 と 15.1）なら待つ。
    重み 1000 なら、頼む = 2.0 + 13,100 = 13,102 s > 待つ 60 s → 待つ。"""
    mp = monkeypatch
    assert _is(_choose(mp, 5.1, 2.0, 13.1), WAIT, 5.1)
    assert _is(_choose(mp, 60.0, 2.0, 13.1), ASK, 15.1)
    assert _is(_choose(mp, 15.1, 2.0, 13.1), WAIT, 15.1)
    assert _is(_choose(mp, 60.0, 2.0, 13.1, weight=1000.0), WAIT, 60.0)
    # 同じ見込み（15.1 と 15.1）で、前の tick に頼んでいたら、続ける。前が待つ・無しなら、待つ
    assert _is(_choose(mp, 15.1, 2.0, 13.1, current=ASK), ASK, 15.1)
    assert _is(_choose(mp, 15.1, 2.0, 13.1, current=WAIT), WAIT, 15.1)
    assert _is(_choose(mp, 5.1, 2.0, 13.1, current=ASK), WAIT, 5.1)


def test_aisle_that_cannot_be_waited_for_or_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """待っても解けない（∞）・頼める → 頼む。頼めない（∞）・待てる → 待つ。どちらも ∞ → 見込みは ∞（選べない）。
    人のために通れない所が無い通路は、失う時間 0。"""
    mp = monkeypatch
    assert _is(_choose(mp, INF, 2.0, 13.1), ASK, 15.1)
    assert _is(_choose(mp, 40.0, INF, 0.0), WAIT, 40.0)
    assert _choose(mp, INF, INF, 0.0) == (WAIT, INF)
    assert _is(_choose(mp, 0.0, 0.0, 0.0, blocked=False), WAIT, 0.0)


def test_aisle_with_other_vehicles(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h15) ほかの台のために待つ見込み 30 s が、人を待つ 5.1 s より大きい → 台の時間は 30 s。頼む道（台が遅れる
    2.0 s）でも、台の時間は max(2.0, 30) = 30 s、人が失う 13.1 s はそのまま → 43.1 s。人のいない通路は 30 s。"""
    mp = monkeypatch
    assert _is(_choose(mp, 5.1, 2.0, 13.1, other=30.0), WAIT, 30.0)
    assert _is(_choose(mp, 60.0, 2.0, 13.1, other=30.0), ASK, 43.1)
    # 読み直し（bb）: 人を待つ 20 s・頼む 2.0 + 13.1・ほかの台 30 s → 待つ max(20, 30) = 30 s < 頼む 30 + 13.1
    assert _is(_choose(mp, 20.0, 2.0, 13.1, other=30.0), WAIT, 30.0)
    assert _is(_choose(mp, 0.0, 0.0, 0.0, other=30.0, blocked=False), WAIT, 30.0)


@pytest.mark.parametrize("wait, delay, person, blocked, want", [
    (5.1, 2.0, 13.1, True, {WAIT: 110.0, ASK: 123.1}), (0.0, 0.0, 0.0, False, {WAIT: 110.0})])
def test_crossed_aisle_adds_one_pass_when_a_vehicle_is_inside(
        monkeypatch: pytest.MonkeyPatch, wait: float, delay: float, person: float, blocked: bool,
        want: dict[str, float]) -> None:
    """(h8) 端から端まで渡る通路に、すれ違えない台が今いれば、1 回通り抜ける 40 m ÷ 0.5 = 80 s を、待つ・頼むの
    どちらにも足す。幅 1.32 m・畝間 2.0 m。台 1 が通路 2 の中。台 0 は枕地 (4, 0) から、反対の枕地 (4, 40) へ。
    通路 2 を渡る道: 待つ max(5.1, 30) + 80 = 110 s、頼む max(2.0, 30) + 80 + 13.1 = 123.1 s。人のために通れない所が
    無ければ、30 + 80 = 110 s だけ。"""
    w = _one("w132")
    W.enter(w, 1, (4.0, 5.0))
    monkeypatch.setattr(loss, "leg", lambda *a, **k: loss.Leg(blocked, wait, delay, person))
    monkeypatch.setattr(fleet, "car_wait_s", lambda *a, **k: 30.0)
    opts = [o for o in route.ways(w, w.traffic, 0, Job((4.0, 40.0)))
            if o.line == ((4.0, 0.0), (4.0, 40.0))]
    assert {ASK if o.asks else WAIT: o.cand.loss_s for o in opts} == pytest.approx(want)


def test_way_cost_and_early_way_cost():
    """道のり 25 m ÷ 0.5 = 50 s + 台が失う 2.0 + 人が失う 13.1 × 1.0 = 65.1 s。戻る時間 20 s を足すと 85.1 s。
    満杯前に出た台: 満杯まで 120 s > 走る 52 s → max = 120、+ 人が失う 13.1 = 133.1 s。満杯まで 30 s なら
    max(30, 52) + 13.1 = 65.1 s。"""
    assert way_cost(25.0, 0.5, 2.0, 13.1, 1.0) == pytest.approx(65.1)
    assert way_cost(25.0, 0.5, 2.0, 13.1, 1.0, back_s=20.0) == pytest.approx(85.1)
    assert early_way_cost(120.0, 25.0, 0.5, 2.0, 13.1, 1.0) == pytest.approx(133.1)
    assert early_way_cost(30.0, 25.0, 0.5, 2.0, 13.1, 1.0) == pytest.approx(65.1)
