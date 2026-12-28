"""照らし 2 周目の決め（一覧 68・70・71。(h10)(h15)）。期待は、文からの手計算（66。2026-12-23）。

68・71・70 の w132: 幅 1.32 m（全長 2.023。横の範囲 b = 1.5115）・畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m。
70 の w038: 幅 0.38 m（b = 0.765）。台 0.5 m/s（1 tick 0.25 m）・交換 10 s・重み 1.0。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, early, fleet
from tests import _world15 as W


def _leaving(r: int) -> tuple[World, PhysicsParams]:
    """台 0 が (4, 18) で、相手（人 0。左 10 → 12 を摘む）のために、奥の枕地 40 へ出ると決めている。"""
    phys = W.phys_fix(3, W.W132)
    w = W.lane_world(phys, "vsp_r20", r=r)
    for q in w.pickers:
        q.phase = P.DONE
    for rb in w.robots:
        rb.serving, rb.goal, rb.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, 18.0))
    W.walker(w, 0, 3.2, [10.0, 12.0], 20.0 * W.RATE, 0.0)
    r0 = w.robots[0]
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, (3.2, 12.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    decide.commit(tr, 0, early.SPOT, (early.HELD, 40.0, "none", 0))
    assert decide.leaving(tr, 0) == (0, 40.0)
    return w, phys


def test_68_decision_to_leave_ends_when_the_partner_is_gone() -> None:
    """(h10)「相手が替わったら、または、いなくなったら（拠点へ運ぶ時など、相手へ向かわなくなった時）、出ると決めた事を解き」。
    ① 相手が外れて、積んだ 1 箱を手前の拠点へ運び始めた tick から、覚えが無い。
    ② ほかの台（手前の入口 0 から 30 へ入りたい台 1）から見た「離れるまで」は、向かって来る台として出る: すれ違えない
       世界なので、すれ違える所 = 手前の枕地。tick n の終わりの y = 18 − 0.25 n から y ÷ 0.5 秒（n = 1 は 17.75 → 35.5 s）。
       （奥へ離れて行く台と見る作りでは、0 s になる: 2b ÷ 0.5 = 6.05 s は、そこまで走る秒より短い。）
    ③ 道は、手前へまっすぐ: 毎 tick 0.25 m。"""
    w, phys = _leaving(2)
    tr, r0 = w.traffic, w.robots[0]
    assert tr is not None and w.field.depot[1] == pytest.approx(0.0)
    w.pickers[0].phase = P.DONE
    r0.serving, r0.goal, r0.phase = None, None, R.TO_DEPOT
    r0.bin_count, r0.carrying_kg = 1, w.box_kg
    for n in range(1, 61):
        if n > 1:
            traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert decide.leaving(tr, 0) is None, n
        assert W.at(r0.pos, 4.0, 18.0 - 0.25 * n), (n, r0.pos)
        want = (18.0 - 0.25 * n) / 0.5
        assert fleet.car_wait_s(w, tr, 1, 2, 0.0, 30.0) == pytest.approx(want, abs=1e-5), n


def test_68_decision_to_leave_ends_when_the_partner_changes() -> None:
    """相手が、手前の (3.2, 5) で満杯で待つ人 1 に替わる: その tick から、前の相手のために出ると決めた事は無い。
    人 1 へまっすぐ手前へ走る。奥へは 1 度も行かない。"""
    w, phys = _leaving(1)
    tr, r0 = w.traffic, w.robots[0]
    assert tr is not None
    w.pickers[0].phase = P.DONE
    W.place(w, 1, (3.2, 5.0), phase=P.WAITING)
    w.pickers[1].crate_kg = w.box_kg
    r0.serving, r0.goal, r0.phase = 1, (3.2, 5.0), R.TO_PICKUP
    for n in range(1, 41):
        if n > 1:
            traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert decide.leaving(tr, 0) is None, n
        assert W.at(r0.pos, 4.0, 18.0 - 0.25 * n), (n, r0.pos)      # 40 tick で 8.0。人 1 の 3.0 m 手前


def _costs(size: tuple[float, float], car: float, partner: tuple[float, float],
           people: list[tuple[float, float]], fill: float) -> dict[tuple[object, object], float]:
    """台 (4, car)、相手は左を partner[0] → partner[1]（見込んだ場所）へ摘む。(出る枕地, 入り直す入口) ごとの見込み。"""
    w = W.lane_world(W.phys_fix(3, size), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, car))
    W.walker(w, 0, 3.2, list(partner), 6000.0 * W.RATE, w.box_kg - fill * W.RATE)
    for j, pos in enumerate(people):
        W.walker(w, 1 + j, pos[0], [pos[1]], 60000.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, partner[1])
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    out: dict[tuple[object, object], float] = {}
    for c, _job in early._ahead(w, tr, 0, 2, 0, car, partner[0], partner[1], 1.0, fill):
        back = c.key[2][0] if isinstance(c.key[2], tuple) else c.key[2]
        at = (c.key[1], back)
        out[at] = min(out.get(at, float("inf")), c.cost_s)
    return out


@pytest.mark.parametrize("fill", [300.0, 640.0])
def test_70_re_entering_candidates_count_only_the_exchange_for_people_beside(fill: float) -> None:
    """(h10)「入り直す候補（②③）では、ちょうど着くように入り直すので、満杯まで待つ秒は 0 と見て、交換の時間だけを
    数える」。幅 0.38 m。台 30、相手 20 → 21、待つ所 21 + 0.815 = 21.815。その横 21.8 の両側に、長く摘む人 1・2（通れない組）。
    どちらの満杯までの秒も、走る秒（奥から奥へ 28.185 m = 56.4 s・手前へ出て渡って奥から 92.185 m = 184.4 s）と頼む
    遅れより長いので、台の時間は、満杯までの秒そのもの。人が失う秒:
    - 待つ所の横の 2 人: 交換 10 s ずつ = 20 s（満杯までの長さによらない）。
    - 入り直す道で 1 人に頼む: 歩く 1.58 ÷ 0.79 = 2.0 + 余り 1.0 + 横の範囲の始まり 22.565 から 21.815 まで 1.5 + 交換 10 +
      戻る 2.0 = 16.5 s。
    - 手前へ出る道（30 → 0）でも 1 人に頼む: 2.0 + 1.0 + 横を通り過ぎる 2b ÷ 0.5 = 3.06 + 2.0 = 8.06 s。
    → 奥へ出て奥から = 満杯まで + 36.5、手前へ出て奥から = 満杯まで + 44.56。"""
    got = _costs((0.38, 0.53), 30.0, (20.0, 21.0), [(3.2, 21.8), (4.8, 21.8)], fill)
    assert got[40.0, 40.0] == pytest.approx(fill + 36.5, abs=1e-3)
    assert got[0.0, 40.0] == pytest.approx(fill + 44.56, abs=1e-3)


@pytest.mark.parametrize("fill", [300.0, 640.0])
def test_71_waiting_on_the_headland_holds_nobody_in_the_aisle(fill: float) -> None:
    """(h10)「待つ所が枕地の上なら、通路の人を止めないので、どの候補でも数えない（0）」。幅 1.32 m。台 34、相手 30 → 39、
    待つ所 39 + 1.5615 > 40 → 奥の枕地 40。人 1 は (4.8, 39)（枕地から 1.0 m ≤ b）。人 1 のために増える見込みは、
    - ①・奥へ出て奥から: 台が通る時に、枕地へ出てもらう分だけ: 横の範囲に着く 1.0 s 前から、37.4885 → 40 の 5.023 s、
      戻る 1 ÷ 0.79 = 1.266 s = 7.289 s。
    - 手前へ出て、渡って、奥の枕地で待つ: 人 1 の横は通らない → 0 s。
    どれも、満杯までの長さによらない。"""
    with_1 = _costs(W.W132, 34.0, (30.0, 39.0), [(4.8, 39.0)], fill)
    alone = _costs(W.W132, 34.0, (30.0, 39.0), [], fill)
    for at, want in (((None, None), 7.289), ((40.0, 40.0), 7.289), ((0.0, 40.0), 0.0)):
        assert with_1[at] - alone[at] == pytest.approx(want, abs=1e-3), at


def test_71_waiting_inside_the_aisle_still_counts_the_person_beside() -> None:
    """対: 待つ所が通路の中（28 + 1.5615 = 29.5615）で、人 1 が、その横 (4.8, 29) なら、① では、台が着いてから、
    満杯になり、交換が終わるまでを数える: 満杯まで − (29.5615 − 26) ÷ 0.5 = 7.123 s + 10 s。満杯までが 340 s 延びれば、
    人 1 の失う秒も 340 s 増える。"""
    def lost(fill: float) -> float:
        with_1 = _costs(W.W132, 26.0, (20.0, 28.0), [(4.8, 29.0)], fill)
        return with_1[None, None] - _costs(W.W132, 26.0, (20.0, 28.0), [], fill)[None, None]
    assert lost(300.0) >= 300.0 - 7.123 + 10.0
    assert lost(640.0) - lost(300.0) == pytest.approx(340.0, abs=1e-3)
