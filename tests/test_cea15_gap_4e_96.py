"""一覧 96（(h10)。采配の決め 2026-12-23）: 引き返して渡すと決めた台（slot spot が HAND_BACK）の、満杯で待つ相手が、
今の通路にいない間は、「まっすぐ戻る」決まりも、「戻る道が ∞ の時に出る道から選び直す」決まりも当てず、(h5) の
とおり道を選ぶ。相手がこの通路へ戻れば、また当てる。期待は文から（4e。71 の差は見ない）。

満杯で待つ人は畝に沿ってしか動かないので、通路を離れるのは、ほかの台に頼まれて枕地へ出される形（11 の読み）。
幅 0.60 m・畝間 2.0 m（すれ違えない）・畝 40 m。通路 2 は中心 x = 4.0・面 3.2 と 4.8。
台 0 は通路 2 の (4, 20)。人 1 を相手に、引き返して渡すと決めてある（満杯の後の比べは済み: FULL = 人 1）。
人 1 は満杯で待っていて、ほかの台に頼まれて、手前の枕地 (3.2, 0.0) へ出ている（どの通路にもいない）。
通路 2 の y = 10.0 の両方の面に地面の箱（動かない）が在る。通路 2 の中を、相手の y = 0 へまっすぐ戻る道は ∞。
  相手が枕地にいる間: 引き返す決まりを当てないので、出る道から選び直さない（覚えは HAND_BACK のまま。
    出る道の覚え WAY も付かない）。道はまっすぐ戻る道だけに絞らない（Job.straight でない）。
  人 1 が通路 2 の (3.2, 15.0) へ戻ると: また当てる。通路 2 の中で y = 15 へ戻る道は箱を越えないので選べる →
    まっすぐ戻る（Job.straight）・覚えは HAND_BACK のまま。
"""
from __future__ import annotations

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, early
from tests import _world15 as W

BACK = (early.HAND_BACK, None, None, 1)


def _world() -> World:
    w = W.lane_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, 20.0))
    w.robots[1].pos = (0.0, 0.0)
    W.place(w, 1, (3.2, 0.0), kg=50.0)
    w.pickers[1].crate_kg, w.pickers[1].phase = w.box_kg, P.WAITING
    w.ground += [W.crate(1, (3.2, 10.0)), W.crate(2, (4.8, 10.0))]
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.0, 0.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None and tr.rules.one_lane and tr.at.get(0) is not None
    decide.commit(tr, 0, early.SPOT, BACK)
    decide.commit(tr, 0, early.FULL, 1)
    return w


def test_96_partner_on_the_headland_is_not_handed_back_straight() -> None:
    w = _world()
    tr = w.traffic
    assert tr is not None
    for _ in range(2):                                   # 2 tick とも同じ（相手が戻るまで）
        job = early.job_of(w, tr, 0, w.pickers[1].pos, 2.0)
        assert not job.straight
        assert decide.committed(tr, 0, early.SPOT) == BACK   # 出る道から選び直さない
        assert decide.committed(tr, 0, early.WAY) is None
        traffic.begin_tick(w, 0.5)
    w.pickers[1].pos = (3.2, 15.0)                       # 相手が通路 2 へ戻った
    w.robots[0].goal = (4.0, 15.0)
    traffic.begin_tick(w, 0.5)
    job = early.job_of(w, tr, 0, w.pickers[1].pos, 2.0)
    assert job.straight
    assert decide.committed(tr, 0, early.SPOT) == BACK
