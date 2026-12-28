"""F34（垣根越しに渡すつもりの人が、運搬車が自分の通路へ来たら決め直す）。計画 CEA/experiments/projects/15-sim-fixes/F34-cart-moved-to-my-aisle.md。"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import test_cea14_cart_transport as T
from src.sim_rt import haul
from src.sim_rt.state import P
import run_final_a as A

setup, trials = T.setup, T.trials                             # 14 の設定と試行（fixture）


def _cross_loader(trials, monkeypatch, lanes: int, y: float, hand: float):
    """運搬車は組の線（畝間 2.0 m）の y 22.3 に止まっている。人 1 は、そこから lanes 本離れた通路の y に、満杯で立ち、
    垣根越しに hand の高さで渡すつもりで歩き出す。"""
    one = T.one
    monkeypatch.setattr(T, "one", lambda trials, level: one(trials, level, "vsp_r20"))   # 畝間 2.0 m: 人は運搬車の横を通れない
    t, w, pol, cx = T.scene(trials, "B_base")
    at = T._fixed_stand(monkeypatch, w, cx, 22.3)
    assert T._run(w, t, pol, 100, lambda w: haul.stopped(w) and w.robots[0].pos == at[0]) < 100
    x = cx + float(w.lane_pitch) * lanes - 0.8
    T._loader(w, 1, (x, y))
    w.pickers[1].phase = P.SELF_TO_DEPOT                      # もう運び始めている（配車に決め直させない）
    w.haul.trips[1] = haul.Trip(haul.TO_VEH, cross=True, way=[(x, hand)], start=(x, y), spot=w.haul.spot, spot_end=w.haul.spot_end)
    assert haul._my_aisle(w, 1) - haul._veh_aisle(w) == lanes
    return t, w, pol


def test_f34_a_cart_in_my_own_aisle_is_loaded_from_its_end(trials, monkeypatch):
    """要件 (1): 同じ通路に止まっていれば、回り道に出ず、運搬車の手前の端で載せる。
    人は y 17 から、運搬車の端（22.3 − 1.95 ÷ 2 ＝ 21.3 m）まで 4.3 m。0.79 m/s で 5.5 秒、荷役 10 秒なので、20 秒（40 刻み）で足りる。"""
    t, w, pol = _cross_loader(trials, monkeypatch, 0, 17.0, 23.2)
    n = T._run(w, t, pol, 40, lambda w: w.robots[0].bin_count == 1)
    assert n < 40 and w.haul.n_detour == 0 and w.haul.n_cross == 0


def test_f34_the_points_of_a_detour_are_dropped(trials, monkeypatch):
    """要件 (1): 回り道の途中でも、今の通路で決め直し、残りの回る点は捨てる。"""
    t, w, pol = _cross_loader(trials, monkeypatch, 0, 17.0, 23.2)
    w.haul.via[1] = [(2.0 * w.lane_pitch, 0.0), (2.0 * w.lane_pitch, 30.0)]
    assert T._run(w, t, pol, 40, lambda w: w.robots[0].bin_count == 1) < 40 and 1 not in w.haul.via


def test_f34_a_cart_in_the_next_aisle_is_loaded_over_the_trellis(trials, monkeypatch):
    """要件 (3): 隣の通路に止まっていれば、今までどおり垣根越しに渡す。"""
    t, w, pol = _cross_loader(trials, monkeypatch, 1, 20.0, 22.3)
    assert not haul._lost_side(w, 1, t.phys)
    assert T._run(w, t, pol, 60, lambda w: w.robots[0].bin_count == 1) < 60 and w.haul.n_cross == 1


@pytest.mark.parametrize("change", ["moving", "headland"])
def test_f34_nothing_is_decided_while_the_cart_is_not_stopped_in_an_aisle(trials, monkeypatch, change):
    """要件 (2): 運搬車が動いている間（止める位置の手前にいる）と、枕地にいる間は、決め直さない。"""
    t, w, pol = _cross_loader(trials, monkeypatch, 0, 17.0, 23.2)
    r, old = w.robots[0], w.haul.trips[1]
    r.pos = (r.pos[0], 21.0) if change == "moving" else (r.pos[0], -1.0)
    if change == "headland":
        w.haul.stand = r.pos
        monkeypatch.setattr(haul, "near", lambda w: True)
        assert haul.r0_stopped(w) and haul._veh_aisle(w) is None
    assert not haul._lost_side(w, 1, t.phys) and w.haul.trips[1] is old


# (4) 載せに来る人の前で、行き来し続けない
@pytest.mark.parametrize("i, w, h, y, rate, n, speed", [
    (7245, 100.0, 50.0, 0.6, 3.5, 4, 1.4),      # 直す前: 最後の 61 kg を残して詰まる
    (7567, 100.0, 50.0, 1.0, 8.5, 2, 1.4),      # 直す前: 途中で行き来し続ける
])
def test_near_cart_finishes(i, w, h, y, rate, n, speed):
    f = A.Farm("fit", w, h, "vsp", 2.0, y, rate)
    d = A.Design("cart_near", "kg20", n, 1, "corner")
    x = A.run_one(i, f, d, A.Var("cart0", speed=speed))
    assert x["ok"] == 1, x["error"]
    assert abs(x["delivered_kg"] - x["total_kg"]) < 1e-6
