"""一覧 R/final/trace/r1_list.md の 33・34（書き手 4e。期待は下書き R/plan/head.md の文と寸法からの手計算）。
幅 0.38 m（横の範囲 0.765 m）・畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8、隣の通路 3 の面は 5.2）・通路 0〜40。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import decide, early
from tests import _world15 as W

SIZE = (0.38, 0.53)


def _world(kappa: int = 1):
    ph = W.phys_fix(kappa, SIZE)
    w = W.lane_world(ph, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].serving = None
    return ph, w


@pytest.mark.parametrize("goal_x", [5.2, 3.2])
def test_33_decided_headland_is_kept_after_the_partner_moves_to_another_aisle(goal_x: float) -> None:
    """33: (h10)「出ると決めたら、枕地へ出るまで選び直さない」。台 0 は通路 2 の (4, 10) で、奥の枕地 40 へ出ると決めた
    （(HELD, 40, "wait", 人 0)）。その後、同じ相手（人 0）が隣の通路 3 の (5.2, 20) へ移った。見込んだ場所は、
    隣の通路（goal_x = 5.2）か、まだこの通路（3.2）。
    期待: 台が通路 2 の中にいる間は、行き先は決めた枕地 (4, 40) のまま（近い入口 0 や、隣の通路の入口へ替えない）。"""
    ph, w = _world()
    r, tr = w.robots[0], w.traffic
    W.enter(w, 0, (4.0, 10.0))
    W.walker(w, 0, 5.2, [20.0, 20.5], 5.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (goal_x, 22.0)
    traffic.begin_tick(w, 0.5)
    decide.commit(tr, 0, early.SPOT, (early.HELD, 40.0, "wait", 0))
    job = early._early(w, tr, 0, 2.0)                      # 受け渡しの距離 2 m
    assert job.D == pytest.approx((4.0, 40.0))


def test_34_hand_back_memory_is_gone_after_the_handover() -> None:
    """34: D5「決めたら選び直さない（slot FULL に相手を覚える。…）」の覚えは、渡したら消す。台 0 (4, 13) は、満杯で
    待つ人 0 (3.2, 15) へ「引き返して渡す」と決めた所（(HAND_BACK, None, None, 人 0)、FULL = 人 0）。本物の tick で
    寄って渡す。渡した後、同じ人 0（空の箱で、次の房 15.5 へ歩く）を、また受け持つ（見込んだ場所 (3.2, 20)）。
    期待: 前の覚えで、すぐ寄る（_near）行き先にならない。(h10) の摘み終えた側の待つ所 = 範囲の後ろの端（人の今の y）
    − 0.765 − 0.05 で待つ。"""
    ph, w = _world(2)
    r, tr = w.robots[0], w.traffic
    W.enter(w, 0, (4.0, 13.0))
    W.walker(w, 0, 3.2, [15.0 + 0.5 * j for j in range(11)], 5.0, 0.0)
    W.place(w, 0, (3.2, 15.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, None
    decide.commit(tr, 0, early.SPOT, (early.HAND_BACK, None, None, 0))
    decide.commit(tr, 0, early.FULL, 0)
    for n in range(1, 80):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, ph, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, ph, 0.5)
        if r.bin_count == 1 and w.pickers[0].phase is not P.EXCHANGING:
            break
    assert r.bin_count == 1 and w.pickers[0].crate_kg == 0.0
    assert not (isinstance(decide.committed(tr, 0, early.SPOT), tuple)
                and decide.committed(tr, 0, early.SPOT)[0] == early.HAND_BACK)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 20.0)
    traffic.begin_tick(w, 0.5)
    job = early._early(w, tr, 0, 2.0)
    assert job.near is None
    assert job.D == pytest.approx((4.0, w.pickers[0].pos[1] - 0.765 - 0.05), abs=1e-6)


def test_58_decided_headland_is_kept_when_only_the_predicted_spot_moves_to_another_aisle() -> None:
    """58: (h10)「出ると決めたら、枕地へ出るまで選び直さない」。幅 1.32 m（W132）・畝 40 m。台 0 は通路 2 の (4, 18) で、
    奥の枕地 40 へ出ると決めた（(HELD, 40, "wait", 人 0)）。相手（人 0）は、この通路の (3.2, 15) で摘んだまま。見込んだ場所
    （r.goal）だけが、隣の通路の (6, 20) に替わった。
    期待: 台が通路 2 の中にいる間は、行き先は決めた枕地 (4, 40) のまま（隣の通路の入口 (6, 0) へ替えない）。"""
    ph = W.phys_fix(1, W.W132)
    w = W.lane_world(ph, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r, tr = w.robots[0], w.traffic
    r.serving = None
    W.enter(w, 0, (4.0, 18.0))
    W.walker(w, 0, 3.2, [15.0, 15.5], 5.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (6.0, 20.0)
    traffic.begin_tick(w, 0.5)
    decide.commit(tr, 0, early.SPOT, (early.HELD, 40.0, "wait", 0))
    job = early._early(w, tr, 0, 2.0)                      # 受け渡しの距離 2 m
    assert job.D == pytest.approx((4.0, 40.0))
