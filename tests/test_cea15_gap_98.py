"""読み手が見つけた場面のテスト: (p4) の頼みの終わり
（台が枕地にいる間・頼んだ人の相手が、ほかの人とも組の時）。
(h10) ① の待つ所（もう先にいる台）の 1 件は、決め D1 で「戻る」に替わり、test_cea15_gap_4e_d1.py へ移した。

期待値は、計画書 §2 の文と寸法からの手計算。畝間 2.0 m の通路 2（中心 x = 4.0）・台 1 台（0.5 m/s）・1 tick 0.5 s。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import asks


def _asked_world(ys: list[tuple[int, float, float]], y_car: float) -> tuple:
    """w038（横の範囲 b = 0.765 m）。台 (4, y_car)、向かう相手 0 は (3.2, 34) で待つ。ys = (人, x, y)。みな長く摘む。
    b の 2 倍 = 1.53 m 以内で向かい合う 2 人の間は通れない（0.9 + 0.38 + 0.9 = 2.18 > 2.0）。"""
    phys = W.phys_real("w038", "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    for q in w.pickers:
        q.phase = P.DONE
    if y_car > 0.0:
        W.enter(w, 0, (4.0, y_car))
    else:
        r.pos = (4.0, 0.0)
    W.place(w, 0, (3.2, 34.0), kg=0.0, phase=P.WAITING)
    for pid, x, y in ys:
        W.walker(w, pid, x, [y], 6000.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    traffic.begin_tick(w, 0.5)
    return w, r


@pytest.mark.parametrize("y_car", [0.0, 0.25])
def test_p4_asked_pair_still_facing_is_kept_asked_from_the_headland_too(y_car: float) -> None:
    """(p4)「みな歩き終えて、頼んだ人の入る通れない組が無くなった時に、みな終わる」は、台が枕地にいる間も同じ。
    頼んだ 2 人 (3.2, 4.0)・(4.8, 4.5) は着いたが、差 0.5 ≤ 1.53 で、まだ通れない組 → 2 人とも、頼みは残る。"""
    w, r = _asked_world([(1, 3.2, 4.0), (2, 4.8, 4.5)], y_car)
    w.traffic.displaced.update({1: (3.2, 1.5), 2: (4.8, 1.5)})
    w.traffic.asking[0] = {1: 4.0, 2: 4.5}
    asks._reask(w, w.traffic, 0, 32.8, 2 if y_car == 0.0 else None)
    assert w.traffic.asking[0].keys() == {1, 2}


@pytest.mark.parametrize("ys, kept", [
    ([(2, 4.8, 6.0), (3, 3.2, 7.0)], True),
    ([(1, 3.2, 5.5), (2, 4.8, 6.0), (3, 3.2, 7.0)], True),
    ([(1, 3.2, 4.5), (2, 4.8, 5.0), (3, 3.2, 7.0)], False),
])
def test_p4_asked_person_in_a_pair_with_one_who_is_also_in_another_pair_is_kept(ys: list, kept: bool) -> None:
    """(p4) 同じ句。頼んだのは人 3（着いた。7.0）だけ。人 2 が 6.0 なら、差 1.0 ≤ 1.53 で組が残る → 頼みは残る
    （人 2 が、手前の人 1 とも組であっても、同じ）。人 2 が 5.0 なら、差 2.0 > 1.53 で、人 3 の組は無い → 終わる。"""
    w, r = _asked_world(ys, 2.0)
    w.traffic.displaced[3] = (3.2, 4.0)
    w.traffic.asking[0] = {3: 7.0}
    asks._reask(w, w.traffic, 0, 32.8)
    assert (3 in w.traffic.asking[0]) is kept


@pytest.mark.parametrize("body, dy", [("w060", 1.1), ("w038", 0.9)])
def test_h5_same_road_is_kept_when_only_the_way_of_passing_changes(body: str, dy: float) -> None:
    """(h5)「同じ時間の時: 今やっている事を続ける。同じ道なら、通り方が替わっても、今の道」。1 台・畝間 2.0 m。
    台 (4, 20) から、隣の通路の (5.2, 20) で待つ相手へ。道は、上（枕地 40）と下（枕地 0）の 2 つで、長さは同じ。
    上下の鏡の位置 20 ± dy に、向かい合う 2 人（通れない組）。下の 1 人は初めから満杯で待つ → 下は「頼む」だけ。
    上の 1 人は、あと 0.03 kg で満杯（待てば解ける見込み）→ 初めは上の「待つ」が小さい。満杯で待ち始めると、上も
    「頼む」だけになり、上下は鏡なので同じ見込み → 上を続ける: 頼むのは上の組の人だけで、台は下へ動かない。"""
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 20.0))
    W.place(w, 0, (5.2, 20.0), kg=0.0, phase=P.WAITING)
    W.walker(w, 1, 3.2, [20.0 - dy], 6000.0 * W.RATE, 0.0)
    W.place(w, 2, (4.8, 20.0 - dy), kg=0.0, phase=P.WAITING)
    W.walker(w, 3, 3.2, [20.0 + dy], 6000.0 * W.RATE, 0.0)
    W.walker(w, 4, 4.8, [20.0 + dy], 0.046, w.box_kg - 0.03)
    w.pickers[0].crate_kg = w.pickers[2].crate_kg = w.box_kg
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, None
    asked: set[int] = set()
    for n in range(1, 13):
        traffic.begin_tick(w, 0.5)
        for q in range(5):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        asked |= set(tr.asking.get(0, {}))
        assert r.pos[1] >= 20.0 - 1e-9, (n, r.pos)
    assert w.pickers[4].phase is P.WAITING or 4 in asked
    assert asked and asked <= {3, 4}, asked
