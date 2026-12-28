"""F31（運搬車が畝の入口で往復し続けない）。計画 CEA/experiments/projects/15-sim-fixes/F31-cart-back-and-forth.md。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import test_cea14_cart_transport as T
from src.domain import geometry
from src.sim_rt import haul
from src.sim_rt.state import R as RS

setup, trials = T.setup, T.trials                             # 14 の設定と試行（fixture）


def _moved_line(trials, monkeypatch, stand_line: int):
    """組の線は x 5.0（線 2）。乗り物はその入口の枕地にいて、止める位置は stand_line の線の y 8。"""
    t, w, pol, cx = T.scene(trials, "B_k17")
    hs, r, pitch = w.haul, w.robots[0], float(w.lane_pitch)
    hs.cur[0] = hs.cur[1] = 2
    T.W.place(w, 0, (hs.lines[2] * pitch + 0.8, 25.0), kg=100.0)
    T.W.place(w, 1, (hs.lines[2] * pitch - 0.8, 27.0), kg=100.0)
    T._fixed_stand(monkeypatch, w, hs.lines[stand_line] * pitch, 8.0)
    door = haul.entrance(w)
    out = -1.0 if door[1] == 0.0 else 1.0
    r.pos, r.phase, r.target = (door[0] - 0.2, door[1] + out), RS.TO_PICKUP, None
    assert haul._veh_aisle(w) is None                         # 枕地
    return t, w, pol, door


def _path(w, t, pol, n: int):
    ps = [w.robots[0].pos]
    T._run(w, t, pol, n, lambda w: ps.append(w.robots[0].pos) or haul.stopped(w) and w.robots[0].pos == w.haul.stand)
    return ps


def test_f31_the_vehicle_reaches_a_stand_left_on_the_former_line(trials, monkeypatch):
    """要件 (1): 止める位置が前の線（x 2.5）に残っている時、入口（x 5.0）へ戻らず、そこへ着いて止まる。
    直す前は、入口と、入口から 1 刻みの所を往復して、着かない。"""
    t, w, pol, door = _moved_line(trials, monkeypatch, 1)
    ps = _path(w, t, pol, 200)
    assert ps[-1] == w.haul.stand and haul.stopped(w)
    assert all(geometry.distance(p, door) > 1e-9 for p in ps)
    d = [abs(p[0] - w.haul.stand[0]) for p in ps]
    assert all(b <= a + 1e-9 for a, b in zip(d, d[1:]))       # 横へは、近づくだけ


def test_f31_a_stand_on_the_present_line_is_entered_by_the_door(trials, monkeypatch):
    """要件 (2): 止める位置が今の線（x 5.0）にある時は、今までどおり、入口を通って着く。"""
    t, w, pol, door = _moved_line(trials, monkeypatch, 2)
    r = w.robots[0]
    goals = []
    real = haul._leave_check
    monkeypatch.setattr(haul, "_leave_check", lambda w, g: (goals.append(g), real(w, g))[1])
    ps = _path(w, t, pol, 200)
    assert goals[0] == door                                   # 初めの行き先は入口
    assert ps[-1] == w.haul.stand and haul.stopped(w)
