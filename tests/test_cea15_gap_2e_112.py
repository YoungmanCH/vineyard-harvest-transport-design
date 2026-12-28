"""一覧 112: 入口で止められた tick に受け渡しを始めた台の秒を、二重に数えない（走り + 混雑の待ち + 満杯の待ち + 受け渡し
= 1 tick）。書き手 2e（2026-12-23。直しは見ていない）。

作れる形: 「途中まで進んで止まる」のは、入口の点だけである。
- 通路の中では、この tick に進む範囲に通れない組（人・ほかの台・箱）が在れば、1 歩も進まずに、その場で止まる
  （cars._sweep が、止まる時は、いつも足の始まりの y を返す）。走った秒は 0 で、受け渡しの距離の外から中へは入らない。
- 枕地を走って入口に着き、そこで止められる時だけ、走った秒と止まった秒が、同じ tick に並ぶ。止める物は、人・ほかの台・
  すれ違えない通路の中の台（入口の待ち）の 3 つとも在る。
- 入口の点が受け渡しの距離に入り、なお通路へ入ろうとするのは、相手が、入口からちょうど 2.0 m（面まで 0.8 + 奥へ 1.2）に
  いる時だけ。近ければ、行き先が入口の点になり（通路へ入らない）、遠ければ、入口からは届かない。

場面: 畝間 2.0 m・通路 2（中心 4.0・面 3.2 と 4.8）・台 0.5 m/s・1 tick 0.5 s。台 0 は枕地の (4.1, 0) から、満杯で待つ相手 0
(3.2, 1.2) へ向かう: 0.1 m = 0.2 s で入口 (4, 0) に着き、そこで止められる。相手までは 2.0 m なので、着いた時刻から渡す。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from tests import _world15 as W

DT, EXCHANGE = 0.5, 10.0


def _at_the_entrance(kind: str, y: float, waited: float) -> World:
    """台 0 を 1 tick 動かした後の世界。相手 0 は (3.2, y) で、この tick のうち waited 秒を待った。kind は止める物。"""
    phys = W.phys_fix(1, (0.60, 0.80) if kind == "aisle" else (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r, other = w.robots
    r.serving, other.serving, other.phase = None, None, R.IDLE
    if kind != "person":                                   # ほかの台（あと 100 s の荷役）
        W.enter(w, 1, (4.0, 20.0 if kind == "aisle" else 0.9))
        other.busy_s = 100.0
    if kind != "aisle":                                    # 入口の先の面で、長く摘む人
        W.place(w, 1, (3.2, 0.5))
    if kind == "person":
        W.place(w, 2, (4.8, 0.5))
    W.place(w, 0, (3.2, y), kg=0.0, phase=P.WAITING)
    p = w.pickers[0]
    p.crate_kg, p.wait_tick_s = w.box_kg, waited
    p.cur_wait_s = 100.0 if waited == DT else waited
    r.serving, r.phase, r.goal, r.pos, r.ready = 0, R.TO_PICKUP, None, (4.1, 0.0), False
    traffic.begin_tick(w, DT)
    agents.step_robot(w, 0, phys, DT)
    assert W.at(r.pos, 4.0, 0.0)                           # 0.1 m だけ走った
    assert r.busy_total_s == pytest.approx(DT)
    return w


def _held(w: World) -> dict[str, float]:
    tr = w.traffic
    assert tr is not None
    return {"person": float(tr.person_wait_s[0]), "car": float(tr.vehicle_wait_s[0]), "aisle": float(tr.aisle_wait_s[0])}


@pytest.mark.parametrize("waited, full, exchange", [(0.5, 0.0, 0.3), (0.1, 0.2, 0.1)])
@pytest.mark.parametrize("kind", ["person", "car", "aisle"])
def test_112_seconds_of_the_handover_are_not_also_a_congestion_wait(kind: str, waited: float, full: float,
                                                                    exchange: float) -> None:
    """止める物: person = y 0.5 の向かい合う 2 人（0.9 + 0.38 + 0.9 = 2.18 > 2.0）／car = y 0.9 の台 1 と、その横の y 0.5 の人
    （並ぶと 0.9 + 0.38 + 0.88 + 0.3 = 2.46 > 2.0）／aisle = 幅 0.60 の台 1 が通路の中（0.6 × 2 + 0.5 + 0.6 = 2.3 > 2.0）。
    走り 0.1 ÷ 0.5 = 0.2 s。受け渡しは、着いた時刻と、相手が待ち始めた時刻の、遅い方から:
    - 相手が前の tick から待つ（waited 0.5）: 0.2 s から渡す。受け渡し 0.3 s、満杯の待ち 0。
    - 相手がこの tick の 0.4 s から待つ（waited 0.1）: 満杯の待ち 0.2 s、受け渡し 0.1 s。
    どちらも、混雑の待ちは 0 s: 0.2 + 0 + 0 + 0.3 = 0.2 + 0 + 0.2 + 0.1 = 0.5 s。"""
    w = _at_the_entrance(kind, 1.2, waited)
    r = w.robots[0]
    assert w.pickers[0].phase is P.EXCHANGING and r.n_served == 1
    handed, waiting = EXCHANGE - r.busy_s, r.wait_empty_s + r.wait_loaded_s
    assert handed == pytest.approx(exchange) and waiting == pytest.approx(full)
    assert 0.2 + sum(_held(w).values()) + waiting + handed == pytest.approx(DT)
    assert _held(w) == pytest.approx({"person": 0.0, "car": 0.0, "aisle": 0.0})


@pytest.mark.parametrize("kind", ["person", "car", "aisle"])
def test_112_vehicle_stopped_out_of_reach_still_counts_the_congestion_wait(kind: str) -> None:
    """相手が 0.1 m 遠い (3.2, 1.3): 入口からは 2.1 m > 2.0 で、渡せない。止められた 0.3 s は、混雑の待ちのまま
    （走り 0.2 + 待ち 0.3 = 0.5 s）。止める物ごとの列に入る。"""
    w = _at_the_entrance(kind, 1.3, DT)
    r = w.robots[0]
    assert w.pickers[0].phase is P.WAITING and r.n_served == 0 and r.busy_s == 0.0
    assert r.wait_empty_s + r.wait_loaded_s == 0.0
    assert _held(w) == pytest.approx({"person": 0.0, "car": 0.0, "aisle": 0.0, kind: 0.3})
