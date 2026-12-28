"""照らし 1 周目の決め 2 つ（(p4) 戻る時・(h6) だれに新しく頼むか）。値は文からの手計算（66。2026-12-23）。

幅 1.32 m（横の範囲 2.023 ÷ 2 + 0.5 = 1.5115 m。人 1 人の横も通れない）・畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と
4.8）・畝 40 m・台 0.5 m/s（1 tick 0.25 m）・人 0.79 m/s（1 tick 0.395 m）。
"""
from __future__ import annotations

import math

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import asks
from tests import _world15 as W

BAND = 1.5115


def _world() -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.pos, r.serving, r.phase, r.goal = (4.0, 0.0), None, R.IDLE, None
    return w, phys


@pytest.mark.parametrize("waiting", [False, True], ids=["picking", "waiting"])
def test_p4_person_walks_back_behind_the_vehicle_when_it_leaves(waiting: bool) -> None:
    """(p4) 人 1 人の横も通れない機体では、乗り物が用を済ませて出て行く時に、頼みが終わる。人は、台の後ろを、横の
    範囲の手前で待ちながら歩いて戻る。摘む人も、ロボットを待つ人も同じ。
    - 相手 (3.2, 20)。台は 20 − 1.2 = 18.8 で止まる。横の人 (4.8, 8) の範囲の始まり 6.4885 まで 0.5 m 以内になるのは
      y = 6.0 = 25 tick 目の頭。頼まれて、26 tick 目から 18.8 + 1.5115 + 0.05 = 20.3615 へ歩く
      （12.3615 ÷ 0.395 = 31.3 → 32 歩。57 tick 目に着く）。
    - 台は 37.6 s に着き、10 s で受け渡し、47.6 s に出る。96 tick 目（47.5〜48.0 s）に 0.4 s 走って 18.6。頼みは、
      この tick に終わる。97 tick 目から人が歩ける。j = n − 97 と置くと、n tick 目の頭の台は 18.6 − 0.25 j。
    - 1 歩先が、台の横の範囲の端 20.1115 − 0.25 j より奥なら歩く。m + 1 歩目を歩けるのは
      20.3615 − 0.395 (m + 1) > 20.1115 − 0.25 j、つまり m + 1 < (j + 1) ÷ 1.58。1 tick に 1 歩なので、
      j の tick の終わりの歩数は、(j + 1) ÷ 1.58 より小さい、いちばん大きい整数。
    - 31 歩目は j = 48（49 ÷ 1.58 = 31.01）。32 歩目は元の位置 8.0 で止まる: 8.0 > 20.1115 − 0.25 j は j ≥ 49。
      → 146 tick 目に、元の位置へ戻る（台は、その tick の終わりに 6.1）。台は 1 度も止まらない。"""
    w, phys = _world()
    W.place(w, 0, (3.2, 20.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    W.place(w, 1, (4.8, 8.0), phase=P.WAITING if waiting else P.PICKING)
    w.pickers[1].pick_left = 100.0
    r, v = w.robots[0], w.pickers[1]
    r.serving, r.phase = 0, R.TO_PICKUP
    for n in range(1, 147):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if n < 96:
            car, y = min(0.25 * n, 18.8), min(8.0 + 0.395 * max(0, n - 25), 20.3615)
        else:
            j = n - 97
            car = 18.6 - 0.25 * (n - 96)
            y = 8.0 if j >= 49 else 20.3615 - 0.395 * max(0, math.ceil((j + 1) / 1.58) - 1)
        assert r.pos == pytest.approx((4.0, car), abs=1e-6), n
        assert v.pos == pytest.approx((4.8, y), abs=1e-6), n
        assert abs(v.pos[1] - r.pos[1]) > BAND or n < 25 or n == 146, n      # 横の範囲に入らない
    st = W.stats(w)
    assert (st.n_person_waits, st.n_forced, st.n_step_back) == (0, 0, 1)


def test_p4_person_ahead_of_the_leaving_vehicle_stays_asked() -> None:
    """決め 4 のただし書き: よけた人が、台の出て行く道の先にいる時は、頼みのまま（元の位置へ戻らない）。
    相手 (3.2, 30)、横の人 (4.8, 30)。台は 28.8 で止まり、人は 28.8 + 1.5615 = 30.3615 にいる。用を済ませた台が、奥の枕地
    (4, 40) へ出る（相手はもういない）。人は、台の先にいるので、奥の枕地 40 まで歩く（(p4) 通り抜ける道の歩く先）。
    台が出る 1 tick 目に頼まれ、その次の tick から 0.395 m ずつ: i tick 後に min(40, 30.3615 + 0.395 i)。
    1 tick 目は、台が 0.25 m 進む範囲（29.05 まで）に、人の横の範囲の始まり 30.3615 − 1.5115 = 28.85 が入るので、台は
    その場で止まる（(h5)）。次の tick からは、人の方が速いので、0.25 m ずつ: 28.8 + 0.25 i。"""
    w, phys = _world()
    W.place(w, 0, (3.2, 30.0), phase=P.WAITING)
    W.place(w, 1, (4.8, 30.0))
    r, v = w.robots[0], w.pickers[1]
    w.pickers[0].crate_kg, r.serving, r.phase = w.box_kg, 0, R.TO_PICKUP
    n = 0
    while r.pos[1] < 28.8 - 1e-6 and n < 200:
        n += 1
        W.tick_with(w, phys, [1], n)
    assert v.pos == pytest.approx((4.8, 30.3615), abs=1e-6)
    w.pickers[0].phase, r.serving, r.phase = P.DONE, None, R.TO_DEPOT
    for i in range(31):
        W.tick_with(w, phys, [1], n + 1 + i, target=(4.0, 40.0), stop=0.0)
        assert v.pos == pytest.approx((4.8, min(40.0, 30.3615 + 0.395 * i)), abs=1e-6), i
        assert r.pos == pytest.approx((4.0, 28.8 + 0.25 * i), abs=1e-6), i


@pytest.mark.parametrize("booked, chosen, asked", [
    ({}, False, {}),
    ({}, True, {1: 31.5615, 2: 31.5615}),
    ({1: 20.0}, False, {1: 31.5615}),
    ({1: 20.0}, True, {1: 31.5615, 2: 31.5615}),
], ids=["none", "choose", "booked_wait", "booked_choose"])
def test_h6_new_person_is_asked_only_when_asking_is_chosen(
        booked: dict[int, float], chosen: bool, asked: dict[int, float]) -> None:
    """決め 5: 選ぶ所が「待つ」の時（chosen が偽）は、もう頼んだ人がいても、新しい人には頼まない。もう頼んだ人の歩く先を
    先へ延ばすのは、そのまま（(h5) 頼んだら、選び直さない）。台 (4, 5) は 30 まで行く。人 1 (4.8, 6.90)・人 2 (4.8, 6.95) の
    横の範囲の始まりまで 0.3885・0.4385 m（どちらも 1.0 秒前の 0.5 m 以内 = 頼む時が来ている）。
    歩く先 = 30 + 1.5115 + 0.05 = 31.5615。"""
    w, _ = _world()
    W.enter(w, 0, (4.0, 5.0))
    W.place(w, 1, (4.8, 6.90))
    W.place(w, 2, (4.8, 6.95))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    if booked:
        tr.asking[0] = dict(booked)
    asks.ask_ahead(w, tr, 0, 2, 5.0, 30.0, chosen=chosen)
    assert tr.asking.get(0, {}) == pytest.approx(asked)
    assert set(tr.ask) == set(asked)
