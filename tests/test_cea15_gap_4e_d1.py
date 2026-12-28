"""決め D1（判断と采配の最適化・7d の下書き R/plan/head.md (h10) ①。2026-12-23）: 「① の台は、いつも、今の待つ所（見込んだ場所
から、相手の摘み進む側へ、横の範囲より離れた所。0.05 m の余裕つき）へ行って待つ。台が先に残っていても同じ（奥に残った台は
手前へ戻る）。ただし、そこへの道に、待つ・頼むが要る（失う時間が 0 でない）間は、動かずに今いる所で待つ」（書き手 4e。
期待は文と寸法だけからの手計算。置き方は test_cea15_gap_98 の 1 件目と同じ。あの「戻らない」の期待は、この決めで替わる）。

畝間 2.0 m の通路 2（中心 x = 4.0）・台 1 台（0.5 m/s = 1 tick 0.25 m）。相手 (3.2, 20) は奥へ摘み進み、見込んだ場所 22.25。
満杯まで 60 s（②③ は短くても (24 + 19) ÷ 0.5 = 86 s で、① の 60 s より大きい）。台は 24.0（待つ所より奥）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R

SPOT = {"w038": 22.25 + 0.765 + 0.05, "w060": 22.25 + 0.945 + 0.05}   # 23.065・23.245


def _world(body: str, people: list[tuple[int, float, float]] = ()):
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 24.0))
    W.walker(w, 0, 3.2, [20.0, 20.25], 6000.0 * W.RATE, w.box_kg - 60.0 * W.RATE)
    for pid, x, y in people:
        W.place(w, pid, (x, y), kg=6000.0 * W.RATE)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.25)
    return phys, w, r


@pytest.mark.parametrize("body", ["w038", "w060"])
def test_d1_vehicle_left_beyond_the_spot_moves_back_to_it(body: str) -> None:
    """待つ所は w038 23.065・w060 23.245。台は 24.0 から手前へ 1 tick 0.25 m 戻る: 1〜3 tick 目に 23.75・23.5・23.25、
    4 tick 目に待つ所（w038 は残り 0.185 m、w060 は 0.005 m）。その後 40 tick まで動かない。道にだれもいないので、
    だれにも頼まない。"""
    phys, w, r = _world(body)
    tr = w.traffic
    want = [23.75, 23.5, 23.25] + [SPOT[body]] * 37
    for n in range(1, 41):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert w.pickers[0].phase is P.PICKING, n
        assert W.at(r.pos, 4.0, want[n - 1]), (n, r.pos)
        assert not tr.asking.get(0), n


def test_d1_vehicle_stays_where_it_is_while_the_way_back_needs_waiting_or_asking() -> None:
    """w038（横の範囲 0.765）。戻る道に、向かい合う 2 人 (3.2, 22.6)・(4.8, 22.9)（差 0.3 ≤ 1.53 で、0.9 + 0.38 + 0.9 = 2.18
    > 2.0 なので通れない）。待つ所 23.065 の台の横の範囲は 22.3〜23.83 で、2 人に掛かる → 移るには、待つか頼むかが要る。
    今の 24.0 の横の範囲（23.235 から）には掛からない → 台は 24.0 から動かず、だれにも頼まない（40 tick）。
    （この形は前の作りでも動かないので、守りのテスト。）"""
    phys, w, r = _world("w038", [(1, 3.2, 22.6), (2, 4.8, 22.9)])
    tr = w.traffic
    for n in range(1, 41):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 4.0, 24.0), (n, r.pos)
        assert not tr.asking.get(0), n
