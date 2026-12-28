"""asks._reask の枝（(p4)「1 人に 2 台で頼まない」。2e の直し・一覧 99 の版）: 自分の頼みの控えにいる人に、
ほかの台の生きている頼みがある時は、その人を自分の控えから外す（ほかの台の頼みは、そのまま）。期待は文から（4e）。

w038（横の範囲 0.765・CLEAR 0.05）・畝間 2.0・通路 2 の中心 4.0・面 3.2 と 4.8。2 台とも通路 2 の中:
台 0 は (4, 10)、台 1 は (4, 20)。人 2 は (3.2, 11.0) で摘む。台 0 の控えに人 2（行く先 12.6）。台 0 の道は 10 → 15。
  ほかの台の頼み: tr.ask[人 2] = (台 1, この tick, 18.0)。台 1 は通路の中にいるので、頼みは生きている。
    → 台 0 の控えから人 2 が外れる。tr.ask[人 2] は台 1 の物のまま。
  比べ（自分の頼み）: tr.ask[人 2] = (台 0, この tick, 12.6)。人 2 は台 0 の道の範囲（10 − 0.815 〜 15 + 0.815）の
    横にいるので、頼み続ける → 控えに残り、tr.ask は台 0 の物。
"""
from __future__ import annotations

import pytest

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import asks
from tests import _world15 as W


def _world(owner: int) -> World:
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, 10.0))
    W.enter(w, 1, (4.0, 20.0), far=True)
    W.place(w, 2, (3.2, 11.0), kg=50.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None and tr.at.get(0) is not None and tr.at.get(1) is not None
    tr.asking[0] = {2: 12.6}
    tr.ask[2] = (owner, tr.tick, 18.0 if owner == 1 else 12.6)
    return w


def test_reask_drops_a_person_another_vehicle_has_asked() -> None:
    w = _world(1)
    tr = w.traffic
    assert tr is not None
    asks._reask(w, tr, 0, 15.0)
    assert 2 not in tr.asking.get(0, {})
    assert tr.ask[2] == (1, tr.tick, 18.0)


def test_reask_keeps_its_own_ask_beside_the_way() -> None:
    w = _world(0)
    tr = w.traffic
    assert tr is not None
    asks._reask(w, tr, 0, 15.0)
    assert tr.asking[0] == pytest.approx({2: 12.6})
    assert tr.ask[2][0] == 0
