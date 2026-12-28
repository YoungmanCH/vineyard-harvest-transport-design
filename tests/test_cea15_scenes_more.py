"""15-4（すれ違いと混雑）の場面のテスト: 台どうし（(l1)〜(l4)・(h12)〜(h15)）・拠点（(d1)(d2)）・箱の置き場所（(p3)）。

見える量（台と人の位置・相・荷役の残り・届いた量・記録の 27 列）だけで言う。`w.traffic` の中は読まない。
期待値は、計画書 §2 の要件の文と §3 の寸法から、手で計算した（docstring の式）。前の版のテスト・場面の表は見ていない。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064 m。畝間 2.5 m ですれ違えない: 2 × 1.192 + 1.1 = 3.484）、
w038 = 0.38 × 0.53 m（横の範囲 0.765 m。2 台は並べる: 1.86、3 台は並べない: 2.74）。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。拠点は (0, 0)。
台 0.5 m/s（1 tick に 0.25 m。入口の列の場面だけ、1 tick に 0.5 m）。台は番号順に動く。
決まりの文から 1 tick の前後が決まらない所は、幅を持たせた（docstring に「どちらでも」と書いた所）。
"""
from __future__ import annotations


import pytest

from tests import _world15 as W  # noqa: E402
from tests import _world15_more as M  # noqa: E402
from src.domain.models.field import Coordinate  # noqa: E402
from src.sim_rt import agents, traffic  # noqa: E402
from src.sim_rt.state import R, World  # noqa: E402

REQ = {
    "l1-l4": ["test_l1_l3_vehicles_queue_behind_one_another_at_the_entrance",
              "test_l2_vehicle_that_stops_waiting_leaves_the_queue"],
    "h12": ["test_h12_later_vehicle_waits_short_of_a_person_beside_another_vehicle"],
    "h13": ["test_h13_ring_is_opened_by_the_vehicle_that_stopped_later"],
    "h14": ["test_h14_third_vehicle_waits_where_two_already_stand_abreast"],
    "h15": ["test_h15_waits_for_a_vehicle_that_leaves_soon",
            "test_h15_goes_round_when_the_vehicle_ahead_stays_long"],
    "d1-d2": ["test_d1_d2_one_vehicle_unloads_at_a_time_in_order_of_arrival"],
    "p3": ["test_p3_crate_is_not_put_where_it_would_close_the_aisle",
           "test_p3_crate_is_not_put_beside_a_vehicle_in_the_aisle"],
}


# ===== (l1)〜(l4) すれ違えない世界: 入口で待つ順と、並ぶ所 =====
def test_l1_l3_vehicles_queue_behind_one_another_at_the_entrance() -> None:
    """標準 κ3・畝間 2.5 m（すれ違えない）・3 台。台 1 が通路 2 の中 (5, 39.5) にいる。台 0 と台 2 が、拠点から、
    同じ通路の (5, 10) へ向かう（1 tick に 0.5 m）。通路は 1 台ずつ（(l1)）なので、入口で待つ。
    - 2 台は同じ tick に列へ入り、番号の若い台 0 が先（(l2)）。台 0 は入口 (5, 0) で待つ: 10 tick 目に着く。
    - 台 2 は、台 0 の後ろ = 全長 1.128 + 0.5 = 1.628 m 手前の (3.372, 0) で止まる（(l3)）。7 tick 目に、3.0 から
      0.372 m だけ進んで止まる（台 0 は、まだ 3.5 にいて走っている。その後ろで止まる）。
    - 20 tick 目までに入口で待った秒: 台 0 は 11〜20 tick 目の 10 × 0.5 = 5.0 s。台 2 は 7 tick 目の残り
      0.5 × (0.5 − 0.372) ÷ 0.5 = 0.128 s と 8〜20 tick 目の 13 × 0.5 = 6.5 s。合計 11.628 s・2 回。
    - 21 tick 目に、台 1 が奥の枕地 (5, 40) へ出る。台 0 は、その tick には入らない（(l4)。台 0 が先に動く）。
      22 tick 目に、台 0 が入る: (5, 0.5)。
    - 台 2 は、台 0 が列を出た後で、入口へ進む（1.628 m = 4 tick）。列から外れるのが 22 tick 目でも 23 tick 目
      でも（(l2) の「1 tick で」。どちらでも）、26 tick 目には入口 (5, 0) にいて、台 0 が中にいる間は入らない。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 3)
    W.enter(w, 1, (5.0, 39.5))
    r0, r1, r2 = w.robots
    goal: Coordinate = (5.0, 10.0)
    for n in range(1, 21):
        M.tick_all(w, [(0, goal), (2, goal)], 0.5)
        assert W.at(r0.pos, min(0.5 * n, 5.0), 0.0), n
        assert W.at(r2.pos, min(0.5 * n, 3.372), 0.0), n
    st = W.stats(w)
    assert st.one_lane and st.n_aisle_waits == 2
    assert st.aisle_wait_s == pytest.approx(5.0 + 0.128 + 6.5)
    assert (st.person_wait_s, st.vehicle_wait_s, st.n_detour, st.n_retreat) == (0.0, 0.0, 0, 0)
    M.tick_all(w, [(0, goal), (1, (5.0, 40.0)), (2, goal)], 0.5)             # 21 tick 目
    assert W.at(r1.pos, 5.0, 40.0) and W.at(r0.pos, 5.0, 0.0) and W.at(r2.pos, 3.372, 0.0)
    M.tick_all(w, [(0, goal), (2, goal)], 0.5)                                # 22 tick 目
    assert W.at(r0.pos, 5.0, 0.5)
    assert r2.pos[1] == 0.0 and r2.pos[0] in (pytest.approx(3.372), pytest.approx(3.872))
    for n in range(23, 31):
        M.tick_all(w, [(0, goal), (2, goal)], 0.5)
        assert W.at(r0.pos, 5.0, 0.5 * (n - 21)), n
        assert r2.pos[1] == 0.0 and r2.pos[0] <= 5.0 + 1e-9, n
        if n >= 26:
            assert W.at(r2.pos, 5.0, 0.0), n
    assert W.stats(w).max_in_segment == 1 and W.stats(w).n_forced == 0


def test_l2_vehicle_that_stops_waiting_leaves_the_queue() -> None:
    """上と同じ列（台 1 が通路 2 の中。台 0 が入口 (5, 0)、台 2 が (3.372, 0)）。21 tick 目から、台 0 は、
    待つのをやめて拠点 (0, 0) へ向かう（枕地を戻る。枕地の上では、台どうしの位置を見ない）。台 0 は 1 tick で
    列から外れる（(l2)）ので、台 2 が先頭になり、入口へ進む: 列から外れるのが 21 tick 目でも 22 tick 目でも
    （どちらでも）、22 tick 目には動き出していて（x > 3.372）、25 tick 目には入口 (5, 0) にいる
    （1.628 m = 0.5 m × 4 tick）。台 1 が中にいるので、入らない。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 3)
    W.enter(w, 1, (5.0, 39.5))
    r0, _, r2 = w.robots
    goal: Coordinate = (5.0, 10.0)
    for _ in range(20):
        M.tick_all(w, [(0, goal), (2, goal)], 0.5)
    assert W.at(r0.pos, 5.0, 0.0) and W.at(r2.pos, 3.372, 0.0)
    for n in range(21, 31):
        M.tick_all(w, [(0, (0.0, 0.0)), (2, goal)], 0.5)
        assert W.at(r0.pos, max(5.0 - 0.5 * (n - 20), 0.0), 0.0), n
        assert r2.pos[1] == 0.0 and r2.pos[0] <= 5.0 + 1e-9, n
        if n >= 22:
            assert r2.pos[0] > 3.372 + 1e-6, n
        if n >= 25:
            assert W.at(r2.pos, 5.0, 0.0), n


# ===== (h14) 人・箱の無い所でも、幅に収まらない数の台は並ばない =====
def test_h14_third_vehicle_waits_where_two_already_stand_abreast() -> None:
    """w038・畝間 2.5 m（すれ違える）・3 台。台 1 と台 2 が、通路 2 の (5, 10) に並んでいる（2 台: 1.86 ≤ 2.5）。
    台 0 が、入口 (5, 0) から (5, 30) へ走る（1 tick に 0.25 m）。並ぶのは、中心の差が (0.53 + 0.53) ÷ 2 + 0.5 =
    1.03 m 以内。3 台は 0.3 + 0.38 + 2 × (0.38 + 0.5) + 0.3 = 2.74 > 2.5 で並べない。
    - n tick 目に y = 0.25 n。35 tick 目に 8.75。次の 9.0 は、差 1.0 ≤ 1.03 で 3 台が並ぶので、進まずに待つ。
      36〜40 tick 目の 5 × 0.5 = 2.5 s・1 回を「ほかの台と並べずに待った」に数える（人・箱の待ち、入口の待ちは 0）。
    - 待つか回るか（(h15)）: 並んでいる 2 台は荷役の途中（残り 2 s に保つ）。離れる見込みは、荷役の残り 2 + 横の
      範囲 × 2 を走る 2 × 0.765 ÷ 0.5 = 3.06 → 5.06 s。入口から止まる所まで走る 17.5 s より短いので、入口では
      待たずに入る。中で止まった後も、手前へ出て回ると、出るだけで 8.75 ÷ 0.5 = 17.5 s 余分 → 待つ（引き返し 0）。
    - 41 tick 目から、台 2 が奥へ走る。41 tick 目: 台 0 が動く時、台 2 はまだ 10.0 → 待つ（計 3.0 s）。台 2 は 10.25。
      42 tick 目: 9.0 と 10.25 の差 1.25 > 1.03 → 並ぶのは台 1 だけ（2 台）→ 台 0 は 9.0 へ進む。43 tick 目 9.25。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r25", 3)
    W.enter(w, 1, (5.0, 10.0))
    W.enter(w, 2, (5.0, 10.0))
    r0, _, r2 = w.robots
    r0.pos = (5.0, 0.0)
    goal: Coordinate = (5.0, 30.0)
    for n in range(1, 41):
        w.robots[1].busy_s = w.robots[2].busy_s = 2.0
        M.tick_all(w, [(0, goal)], 0.25)
        assert W.at(r0.pos, 5.0, min(0.25 * n, 8.75)), n
    st = W.stats(w)
    assert not st.one_lane
    assert st.vehicle_wait_s == pytest.approx(2.5) and st.n_vehicle_waits == 1
    assert (st.person_wait_s, st.aisle_wait_s, st.n_retreat, st.n_detour) == (0.0, 0.0, 0, 0)
    r2.busy_s = 0.0
    for n, y0 in ((41, 8.75), (42, 9.0), (43, 9.25)):
        M.tick_all(w, [(0, goal), (2, (5.0, 40.0))], 0.25)
        assert W.at(r0.pos, 5.0, y0), n
        assert W.at(r2.pos, 5.0, 10.0 + 0.25 * (n - 40)), n
    st = W.stats(w)
    assert st.vehicle_wait_s == pytest.approx(3.0) and st.n_vehicle_waits == 1
    assert st.n_retreat == 0


@pytest.mark.parametrize(("y1", "y2", "stop_at"), [(10.0, 12.0, None), (10.0, 10.8, 9.75)])
def test_h14_only_vehicles_that_overlap_at_the_same_point_are_added(
        y1: float, y2: float, stop_at: float | None) -> None:
    """w038・畝間 2.0 m（すれ違える。2 台: 0.3 + 0.38 + 0.88 + 0.3 = 1.86 ≤ 2.0、3 台: 2.74 > 2.0）・3 台。
    台 1 が (4, y1)、台 2 が (4, y2) に止まっている。台 0 が、入口 (4, 0) から (4, 30) へ走る（1 tick に 0.25 m）。
    台の範囲は、中心 ± (0.53 ÷ 2 + 0.25) = ± 0.515。足すのは、同じ点で自分と重なる台だけ。
    - y1 = 10.0・y2 = 12.0: 範囲 [9.485, 10.515]・[11.485, 12.515]。2 台が共に持つ点は無いので、台 0 が
      どこにいても、同じ点で重なるのは 1 台まで（y = 11.0 でも、前と後ろで別々に重なるだけ）→ 止まらない。
      n tick 目に y = 0.25 n（60 tick 目に 15.0）。待った秒は 0。
    - y1 = 10.0・y2 = 10.8: 範囲 [9.485, 10.515]・[10.285, 11.315]。[10.285, 10.515] で 2 台が重なる。台 0 の
      前の端 y + 0.515 が 10.285 に届く（y ≥ 9.77）と、3 台が同じ点で重なる。39 tick 目に 9.75（前の端
      10.265 < 10.285）。次の 10.0 は届くので、進まずに待つ。40〜44 tick 目の 5 × 0.5 = 2.5 s・1 回。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 3)
    W.enter(w, 1, (4.0, y1))
    W.enter(w, 2, (4.0, y2))
    r0 = w.robots[0]
    r0.pos = (4.0, 0.0)
    n_end = 60 if stop_at is None else 44
    for n in range(1, n_end + 1):
        w.robots[1].busy_s = w.robots[2].busy_s = 2.0
        M.tick_all(w, [(0, (4.0, 30.0))], 0.25)
        assert W.at(r0.pos, 4.0, 0.25 * n if stop_at is None else min(0.25 * n, stop_at)), n
    st = W.stats(w)
    assert not st.one_lane
    waited = (0.0, 0) if stop_at is None else (2.5, 1)
    assert (st.vehicle_wait_s, st.n_vehicle_waits) == (pytest.approx(waited[0]), waited[1])
    assert (st.person_wait_s, st.aisle_wait_s, st.n_retreat, st.n_detour) == (0.0, 0.0, 0, 0)


# ===== (h12) 後から来た台が、手前で待つ =====
def test_h12_later_vehicle_waits_short_of_a_person_beside_another_vehicle() -> None:
    """w038・畝間 2.0 m（すれ違える: 1.86 ≤ 2.0）・2 台。人 1 が左の面 (3.2, 10) で摘み続ける。台 1 が、その横
    (4, 10) で荷役の途中（40 tick 目まで、残り 2 s に保つ。離れる見込み 2 + 3.06 = 5.06 s は、入口から走る
    18 s より短いので、台 0 は入口で待たずに入る）。1 台なら 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0 で、人は動かなくてよい。台 0 が、入口 (4, 0) から
    (4, 30) へ走る。人の横に 2 台は並べない（人が寄っても 1.7 + 2 × 0.38 = 2.46 > 2.0）。
    - 人が台 0 の横の範囲に入るのは、中心が 10 − 0.765 = 9.235 以上の時。36 tick 目に 9.0（台 1 と並ぶが、
      人は範囲の外。2 台だけなら 1.86 ≤ 2.0）。次の 9.25 で人が入るので、進まずに待つ。
    - 37〜40 tick 目を待つ。41 tick 目から台 1 が奥へ走る: 41〜44 tick 目に 10.25・10.5・10.75・11.0。人が
      台 1 の横の範囲から出るのは、中心が 10.765 を超えた時（11.0）。台 0 は先に動くので、41〜44 tick 目は
      台 1 が 10.0〜10.75 にいるのを見て待ち、45 tick 目に 9.25 へ進む。
    - ほかの台と並べずに待った 37〜44 tick 目の 8 × 0.5 = 4.0 s・1 回。人・箱で待った秒は 0（別に数える）。
      人はよけない（1 台ずつなら動かずに取れる）。0.5 m 取れずに通った数は 0。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 1, (4.0, 10.0))
    W.place(w, 1, (3.2, 10.0))
    r0, r1 = w.robots
    r0.pos = (4.0, 0.0)
    goal: Coordinate = (4.0, 30.0)
    for n in range(1, 46):
        moves = [(0, goal)] + ([(1, (4.0, 39.0))] if n >= 41 else [])
        r1.busy_s = 2.0 if n <= 40 else 0.0
        M.tick_all(w, moves, 0.25)
        assert W.at(r0.pos, 4.0, min(0.25 * n, 9.0) if n <= 44 else 9.25), n
        assert W.at(r1.pos, 4.0, 10.0 + 0.25 * min(max(n - 40, 0), 5)), n
    st = W.stats(w)
    assert st.vehicle_wait_s == pytest.approx(4.0) and st.n_vehicle_waits == 1
    assert (st.person_wait_s, st.n_person_waits, st.aisle_wait_s) == (0.0, 0, 0.0)
    assert (st.n_yield, st.n_forced, st.n_retreat, st.n_step_back) == (0, 0, 0, 0)
    assert W.at(w.pickers[1].pos, 3.2, 10.0)


# ===== (h13) 互いに待ち合う時（輪）は、後から止まった台が通路を空ける =====
def test_h13_ring_is_opened_by_the_vehicle_that_stopped_later() -> None:
    """w038・畝間 2.0 m・2 台。左の面に、摘み続ける人 A (3.2, 10) と B (3.2, 11.2)。台 0 は (4, 9.0) から奥
    (4, 30) へ、台 1 は (4, 12.25) から手前 (4, 0) へ走る。人 1 人の横に 1 台は通れ（1.93）、2 台は並べない
    （2.46 > 2.0）。横の範囲は中心 ± 0.765。
    - 1〜5 tick 目: 台 0 は 9.25〜10.25、台 1 は 12.0〜11.0。5 tick 目の終わり: 台 0 の範囲 [9.485, 11.015] に
      A だけ、台 1 の範囲 [10.235, 11.765] に B だけ。2 台の中心の差は 0.75 で並ぶが、人のいない所の 2 台は可。
    - 6 tick 目: 台 0 の次の 10.5 は範囲 [9.735, 11.265] に B が入る。B は台 1 の横にいる → 待つ。台 1 の次の
      10.75 は範囲 [9.985, 11.515] に A が入る。A は台 0 の横にいる → 待つ。互いに待ち合う輪。
    - 同じ tick に止まったので、番号の大きい台 1 が、進む向きと反対（奥）へ下がって空ける。台 0 は下がらない。
      B が台 1 の範囲から出るのは、中心が 11.2 + 0.765 = 11.965 を超えた時（12.0。4 tick 分）。下がり始めるのが
      6 tick 目でも 7 tick 目でも（どちらでも）、12 tick 目までに台 1 は 12.0 以上へ下がり、その後で台 0 が進む。
    - 終わり: 2 台とも着く。0.5 m 取れずに通った数 0。引き返しは「途中でふさがれて」の 1 回（用を済ませた後の
      列は 0）。同じ行き先のままなので、遠回りは 0。ほかの台と並べずに待った回数は、2 台で 2 回以上。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 0, (4.0, 9.0))
    W.enter(w, 1, (4.0, 12.25), far=True)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    r0, r1 = w.robots
    goals: dict[int, Coordinate] = {0: (4.0, 30.0), 1: (4.0, 0.0)}
    for n in range(1, 6):
        M.tick_all(w, sorted(goals.items()), 0.25)
        assert W.at(r0.pos, 4.0, 9.0 + 0.25 * n) and W.at(r1.pos, 4.0, 12.25 - 0.25 * n), n
    backed = 0
    done: dict[int, int] = {}
    for n in range(6, 401):
        y0, y1 = r0.pos[1], r1.pos[1]
        got = M.tick_all(w, [(rid, g) for rid, g in sorted(goals.items()) if rid not in done], 0.25)
        for rid, arrived in got.items():
            if arrived:
                done[rid] = n
        if n == 6:
            assert W.at(r0.pos, 4.0, 10.25) and r1.pos[1] >= 11.0 - 1e-6
        if 0 not in done and r0.pos[0] == pytest.approx(4.0):
            assert r0.pos[1] >= y0 - 1e-9, n                          # 台 0 は下がらない
        if not backed and r1.pos[1] >= 12.0 - 1e-6:
            backed = n
        if not backed:
            assert W.at(r0.pos, 4.0, 10.25), n                         # 台 1 が空けるまで、台 0 は進めない
            assert r1.pos[1] >= y1 - 1e-9, n                           # 台 1 は奥へ下がるだけ
        if len(done) == 2:
            break
    assert 0 < backed <= 12
    assert set(done) == {0, 1} and W.at(r0.pos, 4.0, 30.0) and W.at(r1.pos, 4.0, 0.0)
    assert done[0] >= 6 + round((30.0 - 10.25) / 0.25)                 # 待たずに走っても 79 tick かかる
    st = W.stats(w)
    assert (st.n_forced, st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 1, 0, 0)
    assert st.n_vehicle_waits >= 2 and st.vehicle_wait_s >= 1.0
    assert W.at(w.pickers[1].pos, 3.2, 10.0) and W.at(w.pickers[2].pos, 3.2, 11.2)


# ===== (h15) ほかの台を待つか、回るか =====
def _behind_a_busy_vehicle(busy: float) -> tuple[World, Coordinate]:
    """w038・畝間 2.0 m・2 台。台 1 が、摘み続ける人 1 (3.2, 10) の横 (4, 10) で荷役の途中（残り busy 秒）。
    台 0 は通路の中 (4, 5) にいて、(4, 30) へ走る。16 tick 目に 9.0 で止まる（次の 9.25 で、人が横の範囲に入り、
    人の横に 2 台は並べない: 2.46 > 2.0）。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 1, (4.0, 10.0))
    W.enter(w, 0, (4.0, 5.0))
    W.place(w, 1, (3.2, 10.0))
    w.robots[1].busy_s = busy
    goal: Coordinate = (4.0, 30.0)
    for n in range(1, 17):
        M.tick_all(w, [(0, goal)], 0.25)
        w.robots[1].busy_s = max(w.robots[1].busy_s - 0.5, 0.0)
        assert W.at(w.robots[0].pos, 4.0, 5.0 + 0.25 * n), n
    return w, goal


def test_h15_waits_for_a_vehicle_that_leaves_soon() -> None:
    """台 1 の荷役の残りは、台 0 が止まった時（16 tick 目の終わり）に 10 s（初め 18 s − 16 × 0.5）。
    - 台 1 が離れるまでの見込み = 荷役の残り 10 + 横の範囲 × 2 を走る 2 × 0.765 ÷ 0.5 = 3.06 → 13.06 s
      （時がたてば減り、荷役が済んだ後は 3.06 s）。
    - 手前の枕地へ出て回る道の、余分な時間: 同じ入口から入り直す道は、出て戻る 2 × 9.0 ÷ 0.5 = 36 s 以上。
      奥から入る道は、9 + 2 + 40 + 2 + 10 = 63 m で、今の道 21 m より 42 m = 84 s 長い。どちらも 13.06 s より長い。
    → 待つ。17〜56 tick 目の 40 tick、(4, 9.0) にいる。待った 40 × 0.5 = 20.0 s・1 回。引き返し 0・遠回り 0。"""
    w, goal = _behind_a_busy_vehicle(18.0)
    for n in range(17, 57):
        M.tick_all(w, [(0, goal)], 0.25)
        w.robots[1].busy_s = max(w.robots[1].busy_s - 0.5, 0.0)
        assert W.at(w.robots[0].pos, 4.0, 9.0), n
    st = W.stats(w)
    assert st.vehicle_wait_s == pytest.approx(20.0) and st.n_vehicle_waits == 1
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.person_wait_s) == (0, 0, 0, 0.0)


def test_h15_goes_round_when_the_vehicle_ahead_stays_long() -> None:
    """台 1 の荷役の残りを 600 s に保つ（毎 tick 書き直す。離れるまでの見込み 603.06 s）。
    - 余分な時間のいちばん小さい道は、手前へ出て、隣の通路（x = 2 か 6）を渡り、奥から入る道: 9 + 2 + 40 + 2 +
      10 = 63 m = 126 s。今の道は 21 m = 42 s。余分 84 s < 603.06 s → 手前の枕地へ出て回る（後退）。
      同じ入口から入り直す道は、着いても台 1 がいる（待つ見込みが乗る）ので、選ばない。
    - 下がり始めるのが 17 tick 目でも 18 tick 目でも（どちらでも）、19 tick 目には 9.0 より手前にいる。
      63 m ÷ 0.25 = 252 tick で、268〜270 tick 目に (4, 30) に着く。その間、通路 2 の 9.0 より先・30 より手前
      （人と台 1 のいる側）へは入らない。奥の枕地を通る。
    - 引き返し「途中でふさがれて」1 回（ほかの台のための後退）。用を済ませた後の列は 0。遠回りは 0（後退で
      枕地へ出た後に、同じ行き先のまま選ぶ道は、遠回りに数えない）。0.5 m 取れずに通った数 0。"""
    w, goal = _behind_a_busy_vehicle(600.0)
    r0 = w.robots[0]
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(17, 281):
        w.robots[1].busy_s = 600.0
        if M.tick_all(w, [(0, goal)], 0.25)[0]:
            arrived = n
            break
        pts.append(r0.pos)
        if n == 19:
            assert r0.pos[0] == pytest.approx(4.0) and r0.pos[1] < 9.0 - 1e-6
    assert 268 <= arrived <= 270 and W.at(r0.pos, 4.0, 30.0)
    assert not any(abs(q[0] - 4.0) <= 1e-6 and 9.0 + 1e-6 < q[1] < 30.0 - 1e-6 for q in pts)
    assert any(q[1] == pytest.approx(40.0) for q in pts)
    st = W.stats(w)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.n_forced) == (1, 0, 0, 0)


# ===== (d1)(d2) 拠点: 1 台ずつ、着いた順に降ろす =====
@pytest.mark.parametrize("first", [0, 1])
def test_d1_d2_one_vehicle_unloads_at_a_time_in_order_of_arrival(first: int) -> None:
    """標準 κ3・2 台。どちらも 20 kg の箱 1 つを積んで、手前の枕地を拠点 (0, 0) へ走る（0.5 m/s）。先に着く台
    first は (1.1, 0)、もう 1 台 second は (2.0, 0) から。降ろす場所は 1 台分。降ろす時間は 1 箱 10 s。
    - first は 1.1 ÷ 0.5 = 2.2 s（5 tick 目の途中）に着いて降ろし始め、12.2 s（25 tick 目の途中）に終える。
      5 tick 目の終わりに、届いた量 20 kg・荷役の残り 10 − 0.3 = 9.7 s。
    - second は 4.0 s（8 tick 目の終わり）に着き、空くまで拠点で待つ: 12.2 − 4.0 = 8.2 s・1 回（9〜24 tick 目の
      16 × 0.5 = 8.0 s と、25 tick 目の頭の 0.2 s）。tick の途中で空いた時刻 12.2 s から降ろす: 25 tick 目の
      終わりに、届いた量 40 kg・荷役の残り 10 − 0.3 = 9.7 s。45 tick 目の途中（22.2 s）に終える。
    - 台を動かす順によらない（(d2)）: first が台 0 でも台 1 でも、同じ値になる（first が台 1 の時、25 tick 目に
      台 0 が動く時点では、台 1 の荷役がまだ 0.2 s 残っている）。
    - 降ろしている台（相 IDLE・荷役の残り > 0）は、どの tick の終わりにも 1 台以下。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = M.free_world(phys, "vsp_r25", 2)
    second = 1 - first
    a, b = w.robots[first], w.robots[second]
    a.pos, b.pos = (1.1, 0.0), (2.0, 0.0)
    for r in w.robots:
        r.phase, r.bin_count, r.carrying_kg, r.ready = R.TO_DEPOT, 1, 20.0, False
    w.full_out = 2
    for n in range(1, 46):
        traffic.begin_tick(w, 0.5)
        w.tick_end = 0.5 * n
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        assert sum(1 for r in w.robots if r.phase is R.IDLE and r.busy_s > 1e-9) <= 1, n
        assert w.delivered_kg == pytest.approx(0.0 if n < 5 else 20.0 if n < 25 else 40.0), n
        assert (a.phase is R.IDLE) == (n >= 5) and (b.phase is R.IDLE) == (n >= 25), n
        if n == 5:
            assert a.busy_s == pytest.approx(9.7)
        if 8 <= n < 25:
            assert W.at(b.pos, 0.0, 0.0) and b.bin_count == 1, n
        if n == 25:
            assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(9.7)
    st = W.stats(w)
    assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(0.0)
    assert st.depot_wait_s == pytest.approx(8.2) and st.n_depot_waits == 1
    assert (a.n_tours, b.n_tours) == (1, 1)


# ===== (p3) 人は、乗り物が通れなくなる所には箱を置かない =====
SHIFT = 2 * 1.064                               # 横の範囲 × 2 = 2.128 m（標準 κ3）


@pytest.mark.parametrize("y, low, high, n_shift", [
    (20.0, 20.0 + SHIFT, 20.0 + SHIFT + 0.05, 1),       # 真向かい: 同じ近さなら奥
    (20.5, 20.0 + SHIFT, 20.0 + SHIFT + 0.05, 1),       # 奥が近い（1.628 m。手前は 2.628 m）
    (19.5, 20.0 - SHIFT - 0.05, 20.0 - SHIFT, 1),       # 手前が近い
    (23.0, 23.0, 23.0, 0),                              # 2.128 m より離れている: その場に置く
])
def test_p3_crate_is_not_put_where_it_would_close_the_aisle(y: float, low: float, high: float,
                                                            n_shift: int) -> None:
    """標準 κ3・畝間 2.5 m。箱 1 つの横は通れる（0.864 + 1.192 + 0.3 = 2.356 ≤ 2.5）が、両側の箱の間は通れない
    （1.728 + 1.192 = 2.92 > 2.5）。右の面 (6.05, 20) に箱がある。左の面 (3.95, y) の人 1 が箱を置く所は、
    その箱から畝に沿って 横の範囲 × 2 = 2.128 m 以内を外した、いちばん近い所（同じ近さなら奥）: 22.128 か
    17.872（要件は 1 点。0.05 m は数値の余裕で、刻みで置く所を許す幅ではない）。面（x）は変えない。
    ずらした回数 1・距離 = ずらした分。2.128 m より離れた y = 23 では、その場に置く（回数 0・距離 0）。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 2)
    W.place(w, 1, (3.95, y))
    w.ground.append(W.crate(0, (6.05, 20.0)))
    traffic.begin_tick(w, 0.5)
    x, got = traffic.drop_pos(w, 1)
    st = W.stats(w)
    assert x == pytest.approx(3.95) and low - 1e-6 <= got <= high + 1e-6
    assert st.n_drop_shift == n_shift and st.n_drop_nowhere == 0
    assert st.drop_shift_m == pytest.approx(abs(got - y), abs=1e-6)


@pytest.mark.parametrize("y, low, high, n_shift", [
    (20.0, 21.064, 21.114, 1),                          # 機体の真横: 同じ近さなら奥
    (20.5, 21.064, 21.114, 1),                          # 奥が近い（0.564 m。手前は 1.564 m）
    (19.6, 18.886, 18.936, 1),                          # 手前が近い（0.664 m）
    (22.0, 22.0, 22.0, 0),                              # 横の範囲の外: その場に置く
])
def test_p3_crate_is_not_put_beside_a_vehicle_in_the_aisle(y: float, low: float, high: float,
                                                           n_shift: int) -> None:
    """標準 κ3・畝間 2.5 m。台 0 が通路 2 の中 (5, 20) にいる。左の面 (3.95, y) の人 1 は、その台の横の範囲
    （中心 ± 1.064 m = 18.936〜21.064）には箱を置かず、いちばん近い外（同じ近さなら奥）へずらす: 21.064 か
    18.936（要件は 1 点。0.05 m は数値の余裕）。範囲の外の y = 22 では、その場に置く。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 2)
    W.enter(w, 0, (5.0, 20.0))
    W.place(w, 1, (3.95, y))
    traffic.begin_tick(w, 0.5)
    x, got = traffic.drop_pos(w, 1)
    st = W.stats(w)
    assert x == pytest.approx(3.95) and low - 1e-6 <= got <= high + 1e-6
    assert st.n_drop_shift == n_shift and st.n_drop_nowhere == 0
    assert st.drop_shift_m == pytest.approx(abs(got - y), abs=1e-6)
