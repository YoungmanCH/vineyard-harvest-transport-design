"""15-4（すれ違いと混雑）の場面のテスト: 読みで見つかった食い違い（芯 2。台どうし。(h13)(h15)）。

見える量（台と人の位置・荷役の残り・記録の 27 列）だけで言う。`w.traffic` の中は読まない。
期待値は、要件の文（R/plan/head.md §2.3 の (h13)(h15)(h5)(h6)(p4)）と §3 の寸法から手で計算した。
機体 w038 = 全幅 0.38・全長 0.53 m（横の範囲 0.53 ÷ 2 + 0.5 = 0.765 m）。畝間 2.0 m（vsp_r20）。
通路 2 は中心 x = 4.0（面 3.2 と 4.8）、通路 3 は中心 x = 6.0（面 5.2 と 6.8）。畝の長さ 40 m。
台 0.5 m/s（1 tick 0.5 s に 0.25 m）。台は番号順に動く。人の歩く速さ 0.79 m/s。
幅（P = 2.0）: 片側に摘む人 1.25 + 0.38 + 0.3 = 1.93（通れる）。向かい合う 2 人が寄っても
0.9 + 0.38 + 0.9 = 2.18（通れない）。2 台だけ 1.86（並べる）。人の横に 2 台 1.7 + 2 × 0.38 = 2.46（並べない）。
台が離れるまでの見込み（(h15)）= 荷役の残り + 2 × 0.765 ÷ 0.5 = 荷役の残り + 3.06 s。
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.models.bunch import Bunch
from src.domain.models.field import Coordinate
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.domain.vehicle import passes
from src.sim_rt.traffic import asks, cars, fleet, loss, route, use_ask, use_gates, use_wait_est
from src.sim_rt.traffic.est import ask, wait_est, wait_place

REQ = {
    "h13": ["test_h13_retreat_goes_on_while_people_still_close_the_way_back"],
    "h15": ["test_h15_inside_counts_the_time_people_lose_on_the_way_round",
            "test_h15_inside_does_not_go_out_and_back_through_the_same_entrance",
            "test_h15_before_entering_counts_the_wait_left_on_arrival",
            "test_h15_early_vehicle_compares_without_the_time_until_full"],
    "l2": ["test_l2_first_in_line_keeps_its_turn_when_crates_stop_it_at_the_entrance"],
    "l3": ["test_l3_vehicle_nearer_than_its_place_in_line_stops_where_it_is"],
    "trunk1": ["test_trunk_1_partner_is_not_counted_unless_the_way_goes_past"],
    "trunk3": ["test_trunk_3_car_wait_is_zero_with_one_vehicle",
               "test_trunk_3_aisle_loss_is_the_same_with_or_without_the_branch_inputs",
               "test_trunk_3_busy_aisle_time_is_zero_with_one_vehicle",
               "test_trunk_3_leg_of_a_facing_pair_gives_the_wait_and_the_asking_seconds",
               "test_trunk_3_return_time_is_zero_for_a_vehicle_that_can_pass_one_person"],
    "trunk4": ["test_trunk_4_askable_does_not_change_with_one_vehicle",
               "test_trunk_4_person_can_be_asked_the_same_with_one_vehicle",
               "test_trunk_4_asking_seconds_are_the_same_with_or_without_the_branch_inputs",
               "test_trunk_4_start_of_the_wait_estimate_is_the_same_with_one_vehicle",
               "test_trunk_4_person_walking_back_from_the_depot_loses_only_the_extra_seconds",
               "test_trunk_4_vehicle_stopped_by_a_pair_asks_at_once",
               "test_trunk_4_asking_one_of_a_facing_pair_costs_walk_wait_and_return",
               "test_trunk_4_wait_estimate_of_a_facing_pair_is_when_the_first_one_leaves",
               "test_trunk_4_asked_late_the_person_waits_the_seconds_that_really_pass",
               "test_trunk_4_standard_vehicle_asked_in_time_loses_walk_wait_and_return"],
    "trunk6": ["test_trunk_6_enters_when_the_time_until_full_is_within_the_run_time"],
}


# ===== (h13) 後退をやめるのは、元の道が、人・箱でも、ほかの台でも通れる時だけ =====
def test_h13_retreat_goes_on_while_people_still_close_the_way_back() -> None:
    """輪で後退を始めた台は、元の道（今いる通路の残り全部）に、人のために通れない所がある間は、次の 1 歩が
    通れても、後退をやめない（決め a: 元の道のうち、今いる通路の残り全部を見る。11・2026-12-22）。

    置き方（1〜8 tick 目は、今ある輪の場面と同じ）: 左の面に、摘み続ける人 A (3.2, 10)・B (3.2, 11.2)。
    台 0 は (4, 9.0) から奥 (4, 30) へ、台 1 は (4, 12.25) から手前 (4, 0) へ。6 tick 目に、台 0 は 10.25、
    台 1 は 11.0 で互いに待ち合い（人の横に 2 台は並べない: 2.46 > 2.0）、同じ tick に止まったので、
    番号の大きい台 1 が奥へ下がる。下がり始めが 6 tick 目なら 8 tick 目の終わりに 11.75、7 tick 目なら
    11.5（どちらでも）。
    8 tick 目の後に置き替える: A・B を通路の外 (40, 40) へ。手前の y = 5.0 に、向かい合って摘み続ける 2 人
    C (3.2, 5.0)・D (4.8, 5.0)（どの台の横の範囲にも入らない: 台 0 は 10.25）。
    - 台では通れる: 通路 2 に人は C・D だけで、どの台の横の範囲にもいない。台 0 と台 1 がすれ違うのは、
      人のいない所（2 台だけなら 1.86 ≤ 2.0）。
    - 次の 1 歩は通れる: 台 1 の手前 0.25 m に、人・箱は無い。
    - 通路の残りは、人のために通れない: 台 1 の元の道（手前の枕地まで）は y = 5.0 を通り、向かい合う
      2 人の間は、寄っても 2.18 > 2.0。
    → 後退を続ける。9 tick 目から、台 1 の y は、毎 tick 0.25 ずつ増え、(40 − 8 tick 目の y) ÷ 0.25 tick 後
      （113 か 114 tick 後 = 121 か 122 tick 目）に奥の枕地 (4, 40) に着く。その間、1 度も手前へ動かない。
    前の版の置き方（B の向かいに、台 1 の横の範囲の中へ人を置いた）は、人を台の横に置く形で、場面の誤り
    だった（古いコードの写しで落ちた・回す人で通る外れるが分かれた）ので、置き替えた。
    古いコードの写しでは、この置き方では、まだ回していない（fc が回す）。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 0, (4.0, 9.0))
    W.enter(w, 1, (4.0, 12.25), far=True)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    r0, r1 = w.robots
    moves: list[M.Move] = [(0, (4.0, 30.0)), (1, (4.0, 0.0))]
    for n in range(1, 9):
        M.tick_all(w, moves, 0.25)
    assert W.at(r0.pos, 4.0, 10.25)
    y8 = r1.pos[1]
    assert y8 == pytest.approx(11.75, abs=1e-6) or y8 == pytest.approx(11.5, abs=1e-6)
    W.place(w, 1, (40.0, 40.0))                            # A・B は通路の外へ
    W.place(w, 2, (40.0, 40.0))
    W.place(w, 3, (3.2, 5.0))                              # C・D: 元の道の先で向かい合う
    W.place(w, 4, (4.8, 5.0))
    last = 8 + round((40.0 - y8) / 0.25)
    for n in range(9, last + 1):
        M.tick_all(w, moves, 0.25)
        assert W.at(r1.pos, 4.0, y8 + 0.25 * (n - 8)), (n, r1.pos)      # 後退を続ける
    assert W.at(r1.pos, 4.0, 40.0)
    assert W.at(w.pickers[3].pos, 3.2, 5.0) and W.at(w.pickers[4].pos, 4.8, 5.0)
    assert W.stats(w).n_forced == 0


# ===== (h15) 通路の中: 回る時の余分は、(h5) の見込み（人が失う時間も入る）で出す =====
BUSY_IN = 39.0                                             # 台 1 の荷役の残り [s]（毎 tick 書き直して保つ）


def _stopped_behind_a_busy_vehicle(pair: bool) -> tuple[World, Coordinate]:
    """台 1 が、摘み続ける人 1 (3.2, 31) の横 (4, 31) で荷役の途中（残り 39 s に保つ）。台 0 は通路 2 の
    (4, 25) から、通路 3 の中の (6, 20) へ向かう。土台の道は奥の枕地を回る: 15 + 2 + 20 = 37 m（手前を
    回ると 25 + 2 + 20 = 47 m）。20 tick 目に 30.0 で止まる（次の 30.25 で、人 1 が横の範囲に入る:
    31 − 0.765 = 30.235。人の横に 2 台は並べない）。pair なら、通路 3 の (5.2, 10)・(6.8, 10) に、
    向かい合って摘み続ける 2 人（土台の道は、奥から 20 までなので、この 2 人の横を通らない）。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 1, (4.0, 31.0))
    W.enter(w, 0, (4.0, 25.0))
    W.place(w, 1, (3.2, 31.0))
    if pair:
        W.place(w, 2, (5.2, 10.0))
        W.place(w, 3, (6.8, 10.0))
    goal: Coordinate = (6.0, 20.0)
    for n in range(1, 21):
        w.robots[1].busy_s = BUSY_IN
        M.tick_all(w, [(0, goal)], 0.25)
        assert W.at(w.robots[0].pos, 4.0, 25.0 + 0.25 * n), n
    return w, goal


@pytest.mark.parametrize("pair", [True, False])
def test_h15_inside_counts_the_time_people_lose_on_the_way_round(pair: bool) -> None:
    """回る道に人がいて、人が失う時間を入れると「待つ」になる場面（人がいなければ「回る」）。

    - 台 1 が離れるまでの見込み = 39 + 3.06 = 42.06 s（荷役の残りを保つので、変わらない）。
    - 今の道の見込み（今いる通路の残りで失う時間は入れない）: (4, 30) → 奥の枕地 10 m → 2 m → 通路 3 を
      20 m = 32 m ÷ 0.5 = 64 s。
    - 反対の向き（手前）へ出る道の候補:
      ア. 手前の枕地 → 通路 3 を手前から: 30 + 2 + 20 = 52 m = 104 s。人がいなければ、余分 104 − 64 = 40 s。
      イ. 手前へ出て、同じ通路 2 を入り直す: 30 + 40 + 2 + 20 = 92 m = 184 s。余分 120 s 以上
          （着く時にまだ待つ分が乗っても、減らない）。ほかの通路を奥まで渡る道は、イ より長い。
    - pair = False: 余分のいちばん小さい物は 40 s < 42.06 s → 手前の枕地へ出て回る（後退）。下がり始めが
      21 tick 目でも 22 tick 目でも（どちらでも）、23 tick 目には 30.0 より手前。52 m ÷ 0.25 = 208 tick で、
      229〜231 tick 目に (6, 20) に着く。引き返し「途中でふさがれて」1 回。
    - pair = True: ア の道は、向かい合う 2 人の間（2.18 > 2.0）を通るので、(h5) の失う時間が乗る。
      「道を空けてもらう」は、1 人が、残る人から 横の範囲 × 2 + 0.05 = 1.58 m 先へ歩いて戻る:
      人が失う時間は、歩く 1.58 ÷ 0.79 = 2.0 s + 待つ + 戻る 2.0 s ≥ 4.0 s（重み 1.0。(h6) の決め
      2026-12-23 で数えると、待つ = (1.5 + 1.53) ÷ 0.5 − 2.0 = 4.06 s で、8.06 s）。「待つ」は、2 人が
      摘み終えるまで（100 kg ÷ 70 kg/h = 5,143 s）。小さい方でも 4.0 s 以上 → 余分 ≥ 44 s > 42.06 s。
      イ は 120 s 以上。→ 待つ。21〜60 tick 目の 40 tick、(4, 30.0) にいる。待った 20.0 s・1 回。
      引き返し 0・遠回り 0。通路 3 の 2 人は、頼まれないので動かない。
    古いコードの写しでは、回していない（fc が回す）。"""
    w, goal = _stopped_behind_a_busy_vehicle(pair)
    r0 = w.robots[0]
    if pair:
        for n in range(21, 61):
            w.robots[1].busy_s = BUSY_IN
            M.tick_all(w, [(0, goal)], 0.25)
            assert W.at(r0.pos, 4.0, 30.0), n
        st = W.stats(w)
        assert st.vehicle_wait_s == pytest.approx(20.0) and st.n_vehicle_waits == 1
        assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 0, 0)
        assert W.at(w.pickers[2].pos, 5.2, 10.0) and W.at(w.pickers[3].pos, 6.8, 10.0)
        return
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(21, 241):
        w.robots[1].busy_s = BUSY_IN
        if M.tick_all(w, [(0, goal)], 0.25)[0]:
            arrived = n
            break
        pts.append(r0.pos)
        if n == 23:
            assert r0.pos[0] == pytest.approx(4.0) and r0.pos[1] < 30.0 - 1e-6
    assert 229 <= arrived <= 231 and W.at(r0.pos, 6.0, 20.0)
    assert not any(abs(q[0] - 4.0) <= 1e-6 and q[1] > 30.0 + 1e-6 for q in pts)
    assert any(q[1] == pytest.approx(0.0, abs=1e-6) for q in pts)       # 手前の枕地を通る
    st = W.stats(w)
    assert (st.n_retreat, st.n_retreat_served, st.n_forced) == (1, 0, 0)


# ===== (h15) 通路に入る前: 着く時にもまだ通れない見込みを、入口を選ぶ見込みに入れる =====
@pytest.mark.parametrize("busy", [100.0, 2.0])
def test_h15_before_entering_counts_the_wait_left_on_arrival(busy: float) -> None:
    """入口を選ぶ時に、ほかの台のために、着く時にもまだ通れない見込みが入る場面。

    台 1 が、摘み続ける人 1 (3.2, 10) の横 (4, 10) で荷役の途中（残り busy 秒に保つ）。台 0 は、手前の
    枕地の入口 (4, 0) から、通路 2 の中の (4, 30) へ向かう。土台の道は、手前から入る 30 m = 60 s。
    その道では、9.0 の先（次の 9.25 で、人 1 が横の範囲に入る。人の横に 2 台は並べない）へ進めない。
    - 着く時にもまだ通れない見込み = 台 1 が離れるまでの見込み − いちばん近い台まで走る時間。
      走る時間は、台 1 の所まで 10 m なら 20 s、止まる所 9.0 まで 9 m なら 18 s（どちらで数えても、下の
      答えは同じ）。
    - 奥の枕地から入る道: 2 + 40 + 2 + 10 = 54 m = 108 s（となりの通路を渡る。人・箱・台は無い）。
    - busy = 100: 見込み 103.06 s。まだ待つ分 83.06（か 85.06）s > 0。手前から入る道の見込み
      60 + 83.06 = 143.06（か 145.06）s > 108 s → 奥から入る道を選ぶ。通路 2 の手前の側（0 < y < 30）へは
      入らない。54 m ÷ 0.25 = 216 tick で、216〜218 tick 目に着く。遠回り 1 回（土台の道と違う入口を
      選んだ）。引き返し 0。台・入口で待った秒は 0。
    - busy = 2: 見込み 5.06 s は、走る 18 s より短い → まだ待つ分 0。土台の道に失う時間が無いので、
      比べずに手前から入る。4 tick 目に (4, 1.0)。遠回り 0。
    古いコードの写しでは、回していない（fc が回す）。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 1, (4.0, 10.0))
    W.place(w, 1, (3.2, 10.0))
    r0, r1 = w.robots
    r0.pos = (4.0, 0.0)
    goal: Coordinate = (4.0, 30.0)
    if busy < 50.0:
        for n in range(1, 5):
            r1.busy_s = busy
            M.tick_all(w, [(0, goal)], 0.25)
            assert W.at(r0.pos, 4.0, 0.25 * n), n
        assert W.stats(w).n_detour == 0
        return
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(1, 231):
        r1.busy_s = busy
        if M.tick_all(w, [(0, goal)], 0.25)[0]:
            arrived = n
            break
        pts.append(r0.pos)
    assert 216 <= arrived <= 218 and W.at(r0.pos, 4.0, 30.0)
    assert not any(abs(q[0] - 4.0) <= 1e-6 and 1e-6 < q[1] < 30.0 - 1e-6 for q in pts)
    assert any(q[1] == pytest.approx(40.0, abs=1e-6) for q in pts)       # 奥の枕地を通る
    st = W.stats(w)
    assert (st.n_detour, st.n_retreat, st.n_retreat_served, st.n_forced) == (1, 0, 0, 0)
    assert (st.vehicle_wait_s, st.aisle_wait_s) == (0.0, 0.0)


# ===== (h15) 同じ入口から入り直す道は、余分が見込みと同じ値になるので、選ばれない（決め b） =====
def test_h15_inside_does_not_go_out_and_back_through_the_same_entrance() -> None:
    """通路の中で止まった台は、出て、同じ入口から入り直すだけの道へは、後退しない（待つ）。

    決め b（11・2026-12-22）: 着く時にまだ待つ分は、「通れるようになるまでの見込み − 止まる所まで走る時間」。
    台 1 が、摘み続ける人 1 (3.2, 10) の横 (4, 10) で荷役の途中（残り 50 s に保つ）。台 0 は通路 2 の
    (4, 5) から (4, 30) へ走り、16 tick 目に 9.0 で止まる（次の 9.25 で、人 1 が横の範囲に入る）。
    - 台 1 が離れるまでの見込み = 50 + 3.06 = 53.06 s。今の道の見込み = 21 m ÷ 0.5 = 42 s。
    - 手前へ出て、同じ入口から入り直す道: 9 + 30 = 39 m = 78 s。止まる所 9.0 まで走るのは
      (9 + 9) ÷ 0.5 = 36 s なので、着く時にまだ待つ分は 53.06 − 36 = 17.06 s。見込み 78 + 17.06 = 95.06 s。
      余分 = 95.06 − 42 = 53.06 s（見込みと同じ値）。「見込みの方が長ければ」に当たらない。
      （台 1 の所まで走る 38 s で引くと、余分は 51.06 s になり、後退してしまう。）
    - 手前へ出て、となりの通路を渡り、奥から入る道: 9 + 2 + 40 + 2 + 10 = 63 m = 126 s。余分 84 s > 53.06 s。
    → 待つ。17〜56 tick 目の 40 tick、(4, 9.0) にいる。待った 20.0 s・1 回。引き返し 0・遠回り 0。
    古いコードの写しでは、回していない（fc が回す）。"""
    w = M.free_world(W.phys_fix(1, M.W038), "vsp_r20", 2)
    W.enter(w, 1, (4.0, 10.0))
    W.enter(w, 0, (4.0, 5.0))
    W.place(w, 1, (3.2, 10.0))
    r0, r1 = w.robots
    goal: Coordinate = (4.0, 30.0)
    for n in range(1, 57):
        r1.busy_s = 50.0
        M.tick_all(w, [(0, goal)], 0.25)
        assert W.at(r0.pos, 4.0, min(5.0 + 0.25 * n, 9.0)), (n, r0.pos)
    st = W.stats(w)
    assert st.vehicle_wait_s == pytest.approx(20.0) and st.n_vehicle_waits == 1
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.person_wait_s) == (0, 0, 0, 0.0)


# ===== (h15) 満杯前に出た台も、待つか回るかは (h5) の見込みで比べる（「満杯までは数えない」は使わない） =====
def test_h15_early_vehicle_compares_without_the_time_until_full() -> None:
    """満杯前の相手へ向かう台が、通路の中で、ほかの台に止められた時。

    w038・畝間 2.0 m。台 1 が、摘み続ける人 1 (3.2, 10) の横 (4, 10) で荷役の途中（残り 10 s に保つ）。
    台 0 は (4, 9.0) にいて、満杯前の相手（人 0。面 3.2 の y = 25.0 の房を摘んでいる。満杯まで 600 s）へ
    向かう（見込んだ場所 (3.2, 25.0)）。相手の摘み終えた側で待つ所（相手の後ろ）は、9.0 より奥。
    進めば、次の 9.25 で人 1 が横の範囲に入り（10 − 0.765 = 9.235）、人の横に 2 台は並べない（2.46 > 2.0）。
    - 台 1 が離れるまでの見込み = 10 + 3.06 = 13.06 s。
    - 手前の枕地へ出て回る時の余分（(h5) の見込みで出す）: いちばん短い道は、出て同じ入口から入り直す道で、
      2 × 9.0 ÷ 0.5 = 36 s（着く時にまだ待つ分は 0: 13.06 s < 走る 36 s）。奥から入る道は、もっと長い。
      13.06 s ≤ 36 s → 待つ。
    - 「満杯までは数えない」（(h10) の max(満杯までの見込み 600 s, …)）で比べると、今の道も回る道も 600 s に
      なって余分が 0 になり、13.06 > 0 で後退してしまう。(h15) は、これを使わない。
    → 1〜40 tick 目、台 0 は (4, 9.0) にいる（手前へ下がらない）。引き返し 0・遠回り 0。
    （台 0 が、止められたのでなく、自分でその場にいる作りでも通る。その時は、この行を突いていない。）
    古いコードの写しでは、回していない（fc が回す）。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r20", 2)
    W.enter(w, 1, (4.0, 10.0))
    W.enter(w, 0, (4.0, 9.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 1, (3.2, 10.0))
    p, r = w.pickers[0], w.robots[0]
    p.seq = tuple(Bunch(3.2, y, 100.0) for y in (24.2, 24.6, 25.0, 25.4, 25.8))
    p.i, p.pos, p.phase, p.pick_left, p.rate_kg_s = 2, (3.2, 25.0), P.PICKING, 100.0, W.RATE
    p.crate_kg = w.box_kg - W.RATE * 600.0
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 25.0)
    for n in range(1, 41):
        w.robots[1].busy_s = 10.0
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 4.0, 9.0), (n, r.pos)
    st = W.stats(w)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.n_forced) == (0, 0, 0, 0)


# ===== (l2) 待つのをやめていない台の順は、変わらない =====
def _inside(pos: Coordinate, x: float, height: float = 40.0) -> bool:
    return abs(pos[0] - x) <= 1e-6 and 1e-6 < pos[1] < height - 1e-6


def test_l2_first_in_line_keeps_its_turn_when_crates_stop_it_at_the_entrance() -> None:
    """先頭で待つ台が、通路が空いた tick に、入口のすぐ先の箱のために入れなくても、順番は変わらない。

    標準 κ3（全幅 1.192・全長 1.128。横の範囲 1.064）・畝間 2.5 m（すれ違えない）・3 台。今ある入口の列の
    場面と同じ動かし方（1 tick に 0.5 m。入口の列の場面だけの置き方で、今ある場面と同じ）: 台 1 が通路 2 の
    中 (5, 39.5)。台 0 は拠点から通路 2 の (5, 2.5) へ、台 2 は (5, 10) へ。20 tick 目の終わりに、台 0 は入口
    (5, 0)（先頭。10 tick 目に着いた）、台 2 は (3.372, 0)（2 番め）。21 tick 目に、台 1 が奥の枕地へ出る
    （台 0 は、その tick には入らない。(l4)）。
    - 21 tick 目の後に、地面の箱を 4 つ置く: (3.95, 1.0)・(6.05, 1.0) と (3.95, 4.0)・(6.05, 4.0)。両側に箱が
      ある所は、箱だけで通れない（0.864 + 1.192 + 0.864 = 2.92 > 2.5）。台 0 の行き先 2.5 へは、手前からは
      y = 1.0 の箱（入口から 1 歩 0.5 進むと、横の範囲の中: 差 0.5 ≤ 1.064）、奥からは y = 4.0 の箱
      （2.5 から 1.5 > 1.064 だが、道が 4.0 を通る）で、どの道も通れない。頼める人もいない。
      → 22 tick 目、台 0 は、土台の道の入口 (5, 0) で待ち続ける（(h5) の「どれも選べない時」）。待つのを
      やめていないので、順番は先頭のまま。
    - 22 tick 目の後に、箱を 4 つとも取り除く。
    - 23 tick 目: 通路は空で、箱も無い。待つ順の先頭は、待ち続けている台 0（(l2)）なので、台 0 が入る:
      (5, 0.5)。24〜26 tick 目に 1.0・1.5・2.0。台 2 は、その間、通路 2 に入らない。
      （22 tick 目に台 0 が順から外れる作りだと、23 tick 目は、7 tick 目から待つ台 2 が先頭になり、台 0 は
      入れない。）
    前の版は、箱でなく、向かい合う 2 人を置いて取り除いた。古いコードの写しで、23 tick 目に台 0 が入口の
    ままで落ちた（fc の回し）。訳は、古いコードの中を読まないので、分けられていない: 順番を持ち続けない
    動き（要件と違う）か、頼んだ人を tick の間に消した置き方の誤り（台が、頼んだ人を待ち続ける）か。
    1 tick に進む距離 0.5 m は、今ある入口の列の場面と同じで、訳ではない。置き方の誤りの方を消すために、
    頼めない箱に替えた。この置き方では、古いコードの写しでは、まだ回していない（fc が回す）。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 3)
    W.enter(w, 1, (5.0, 39.5))
    r0, r1, r2 = w.robots
    moves: list[M.Move] = [(0, (5.0, 2.5)), (2, (5.0, 10.0))]
    for _ in range(20):
        M.tick_all(w, moves, 0.5)
    assert W.at(r0.pos, 5.0, 0.0) and W.at(r2.pos, 3.372, 0.0)
    M.tick_all(w, moves + [(1, (5.0, 40.0))], 0.5)                           # 21 tick 目
    assert W.at(r1.pos, 5.0, 40.0) and W.at(r0.pos, 5.0, 0.0)
    w.ground += [W.crate(0, (3.95, 1.0)), W.crate(1, (6.05, 1.0)),
                 W.crate(2, (3.95, 4.0)), W.crate(3, (6.05, 4.0))]
    M.tick_all(w, moves, 0.5)                                                # 22 tick 目
    assert W.at(r0.pos, 5.0, 0.0) and not _inside(r2.pos, 5.0)
    w.ground.clear()
    for n in range(23, 27):
        M.tick_all(w, moves, 0.5)
        assert W.at(r0.pos, 5.0, 0.5 * (n - 22)), (n, r0.pos)
        assert not _inside(r2.pos, 5.0), (n, r2.pos)
    assert W.stats(w).max_in_segment == 1


# ===== (l3) 自分の並ぶ所より入口に近い台は、下がらずに、その場で止まる =====
def test_l3_vehicle_nearer_than_its_place_in_line_stops_where_it_is() -> None:
    """標準 κ3・畝間 2.5 m（すれ違えない）・3 台。台 0 が通路 2 の中 (5, 20) にいる（動かない）。
    台 1 は手前の枕地 (4.5, 0)、台 2 は (4.1, 0) にいて、どちらも通路 2 の (5, 10) へ向かう（1 tick に 0.5 m）。
    通路は 1 台ずつなので、2 台とも入れない。入口の手前 3 × (1.128 + 0.5) = 4.884 m 以内にいるので、
    1 tick 目に、待つ順に入る（同じ tick なので、番号の若い台 1 が先）。
    - 台 1（先頭）の並ぶ所は、入口 (5, 0)。1 tick 目に 0.5 m 進んで着き、そこで待つ。
    - 台 2（2 番め）の並ぶ所は、入口から 1.628 m 手前の (3.372, 0)。台 2 は、もうそれより入口に近い
      (4.1, 0) にいる。下がらずに、その場で止まる: 1〜10 tick 目、(4.1, 0) のまま。
    - 2 台とも、入口で待った回数に 1 回ずつ（2 回）。通路の中は、いつも台 0 だけ。
    古いコードの写しでは、回していない（fc が回す）。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 3)
    W.enter(w, 0, (5.0, 20.0))
    _r0, r1, r2 = w.robots
    r1.pos, r2.pos = (4.5, 0.0), (4.1, 0.0)
    goal: Coordinate = (5.0, 10.0)
    for n in range(1, 11):
        M.tick_all(w, [(1, goal), (2, goal)], 0.5)
        assert W.at(r1.pos, 5.0, 0.0), (n, r1.pos)
        assert W.at(r2.pos, 4.1, 0.0), (n, r2.pos)
    st = W.stats(w)
    assert st.one_lane and st.n_aisle_waits == 2 and st.max_in_segment == 1


# ===== 土台（仕組み 4・6）の単位の手計算: 世界を置かず、値だけを渡す =====
# 場面の数（R/d5/trunk_hand.md と同じ置き方）: 機体 w038（全幅 0.38・横の範囲 0.765）・畝間 2.0 m・台 0.5 m/s・
# 人の歩く速さ 0.79 m/s・側 0.3・人から 0.5・寄った人の端 0.40。台は通路 2 の y = 2 にいて、奥へ進み、y = 28.8 で
# 止まる。y = 10 に、向かい合って摘む 2 人（人 1 = 左、人 2 = 右）。2 人の間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0 で
# 通れず、1 人なら 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0 で通れる。
BAND = 0.765                                     # 横の範囲 = 0.53 ÷ 2 + 0.5
SPEED = 0.5


def test_trunk_4_asking_one_of_a_facing_pair_costs_walk_wait_and_return() -> None:
    """(h6) の土台: 向かい合う 2 人の間だけ通れない機体が、組の 1 人に道を空けてもらう時の、人が失う時間を、
    人の種類で 3 つに分ける（だれに・歩く先・いつ、は、もう在る単位のテストが見るので、ここでは数だけ使う）。

    進む向きに測った長さ s（台の中心 y = 2 から）: 2 人は s = 8.0、道の終わり（止まる所）は s = 26.8。
    - 歩く先（(p4)）: 残る人 y = 10 から、進む向きへ 2 × 0.765 + 0.05 = 1.58 m 先 = y 11.58（s = 9.58）。
      歩く = 1.58 ÷ 0.79 = 2.0 s。
    - いつ: 台が組の横の範囲（y = 10 − 0.765 = 9.235。今の位置から 7.235 m）に着くまでの時間 ≤ 歩く 2.0 + 1.0
      = 3.0 s になった時 = 残り 1.5 m で頼む。
    - 元へ戻る人 = 歩く + 待つ + 戻る。待つのは、乗り物が、残った人の横を通り過ぎるまで（(h6)(p4) の決め
      2026-12-23。この機体は、摘む人 1 人の横を、人が動かずに通れる: 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0）。台は、
      頼んだ所から、残った人の横を出る所（y = 10 + 0.765 = 10.765）まで 1.5 + (10.765 − 9.235) = 3.03 m =
      6.06 s 走る。人は 2.0 s で歩き終えるので、待つ = 6.06 − 2.0 = 4.06 s。戻る = 2.0 s。
      合わせて 2.0 + 4.06 + 2.0 = 8.06 s。頼んだのが間に合うので、台の遅れ 0 s。
    - 歩いて行く先のある人（戻らない）= 歩く + 待つ − もともと歩くはずだった分。もともと 1.0 s 歩くはずなら
      2.0 + 4.06 − 1.0 = 5.06 s。もともと 20 s 歩くはずなら 0 s（0 より小さくしない）。
    - ロボットを待って立つ人 = 0 s。
    - 台の遅れは、人の種類で変わらない（どれも 0 s）。"""
    est = ask.est_pair(9.235 - 2.0, 1.58, 8.0, 9.58, 26.8, BAND, SPEED, W.WALK, 1.0, 0.0)
    assert est.delay_s == pytest.approx(0.0)
    assert (est.walk_s, est.wait_s, est.back_s) == pytest.approx((2.0, 4.06, 2.0))
    assert ask.for_kind(est, "back", 0.0).lost_s == pytest.approx(8.06)
    assert ask.for_kind(est, "onward", 1.0).lost_s == pytest.approx(5.06)
    assert ask.for_kind(est, "onward", 20.0).lost_s == pytest.approx(0.0)
    assert ask.for_kind(est, "waiting", 0.0).lost_s == 0.0
    for kind, planned in (("back", 0.0), ("onward", 1.0), ("onward", 20.0), ("waiting", 0.0)):
        assert ask.for_kind(est, kind, planned).delay_s == pytest.approx(0.0)


@pytest.mark.parametrize(("reach_s", "delay", "wait"),
                         [(1.97, 0.03, 3.06), (0.47, 1.53, 3.06), (2.47, 0.0, 3.53)])
def test_trunk_4_asked_late_the_person_waits_the_seconds_that_really_pass(
        reach_s: float, delay: float, wait: float) -> None:
    """(h6) の土台: 頼む時（横の範囲に着くまで ≤ 歩く 2.0 + 1.0 = 3.0 s）を過ぎてから頼んだ時の見込み。

    機体 w038（横の範囲 0.765）。歩く 1.58 ÷ 0.79 = 2.0 s。今すぐ頼み、人は 2.0 s に歩き終える。台が、組の
    横の範囲の始まりに着くまで reach_s。そこから、残った人の横を出るまで 2 × 0.765 = 1.53 m = 3.06 s。
    - reach_s = 1.97 s（0.985 m 手前）: 台は 1.97 s に着き、人が歩き終える 2.0 s まで待つ → 遅れ 0.03 s。
      2.0 s に進み始め、5.06 s に残った人の横を出る。待つ = 5.06 − 2.0 = 3.06 s。人 = 2.0 + 3.06 + 2.0 = 7.06 s。
    - reach_s = 0.47 s（0.235 m 手前）: 遅れ 2.0 − 0.47 = 1.53 s。出るのは同じ 5.06 s。人 7.06 s。
    - reach_s = 2.47 s（1.235 m 手前）: 人が先に歩き終える → 遅れ 0。台は 2.47 + 3.06 = 5.53 s に出る。
      待つ = 5.53 − 2.0 = 3.53 s。人 = 2.0 + 3.53 + 2.0 = 7.53 s。
    （間に合う時〈3.0 s 前に頼む〉は、待つ = 1.0 + 3.06 = 4.06 s。上の test_trunk_4_asking_…。）
    長さ s（台の中心から）: 横の範囲の始まり = reach_s × 0.5、残った人 = その + 0.765、歩く先 = その + 1.58。"""
    dist = reach_s * SPEED
    s_other = dist + BAND
    est = ask.est_pair(dist, 1.58, s_other, s_other + 1.58, s_other + 20.0, BAND, SPEED, W.WALK,
                       1.0, 0.0)
    assert (est.delay_s, est.walk_s, est.wait_s, est.back_s) == pytest.approx(
        (delay, 2.0, wait, 2.0), abs=1e-9)
    assert est.lost_s == pytest.approx(4.0 + wait)


def test_trunk_4_standard_vehicle_asked_in_time_loses_walk_wait_and_return() -> None:
    """(h6) の土台: 標準の機体（全幅 1.192・全長 1.128。横の範囲 1.128 ÷ 2 + 0.5 = 1.064）・畝間 2.5 m で、
    向かい合う 2 人の 1 人に、間に合うように頼む時の見込み。

    幅: 2 人の間は 0.9 + 1.192 + 0.9 = 2.992 > 2.5（通れない）。1 人なら 0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5。
    - 歩く先: 残る人から 2 × 1.064 + 0.05 = 2.178 m 先。歩く = 2.178 ÷ 0.79 = 2.756962 s。
    - 頼む時: 横の範囲に着くまで = 歩く + 1.0 = 3.756962 s（= 1.878481 m 手前）。人は、台が横の範囲に着く
      1.0 s 前に歩き終える → 台の遅れ 0。
    - 待つのは、乗り物が、残った人の横を通り過ぎるまで（この機体は、通る時に人がよけるが、その間は
      「よけた時間」で、ここに入れない）: 頼んでから (1.878481 + 2 × 1.064) ÷ 0.5 = 8.012962 s。
      待つ = 8.012962 − 2.756962 = 5.256 s（= 1.0 + 2.128 ÷ 0.5）。戻る = 2.756962 s。
    - 人が失う時間 = 2.756962 + 5.256 + 2.756962 = 10.769924 s。
    長さ s（台の中心から）: 横の範囲の始まりを 6.0 m 先に置く（12 s。頼むのは 12 − 3.756962 = 8.243038 s 後）。
    残った人 s = 7.064、歩く先 s = 9.242、道の終わり s = 30。"""
    band = 1.128 / 2.0 + 0.5
    est = ask.est_pair(6.0, 2.178, 6.0 + band, 6.0 + band + 2.178, 30.0, band, SPEED, W.WALK, 1.0,
                       0.0)
    assert band == pytest.approx(1.064)
    assert (est.delay_s, est.walk_s, est.wait_s, est.back_s) == pytest.approx(
        (0.0, 2.756962, 5.256, 2.756962), abs=1e-6)
    assert est.lost_s == pytest.approx(10.769924, abs=1e-6)


def test_trunk_4_wait_estimate_of_a_facing_pair_is_when_the_first_one_leaves() -> None:
    """(h9) の土台: 人だけで通れない組（向かい合う 2 人）が、待って解けるまでの見込み。

    道の範囲 = 機体の中心が通る範囲 ± 横の範囲。人が「離れる・出る」のは、その外の房へ歩き終えた時。担当の房を
    摘み終える人は、摘み終えた時。組が解けるのは、離れる見込みの早い順に人を除いて、残りが通れる組になった時
    = 向かい合う 2 人なら、早い方の 1 人が出た時。
    - 中心が通る範囲 [8, 11]（道の範囲 [7.235, 11.765]）。人 1（y = 10）は、今の房に 20 s 分を残し、次の房は
      無い → 摘み終えた 20 s。人 2（y = 10）は、今の房に 0.35 kg（18 s）、次の房は 10.5（0.7 kg = 36 s。範囲の中）、
      その次は 12.0（11.765 の外）→ 18 + 0.5 ÷ 0.79 + 36 + 1.5 ÷ 0.79 = 54 + 2.0 ÷ 0.79 = 56.531646 s。
      早い順に、人 1 を除くと、残りは人 2 だけ（1.58 ≤ 2.0 で通れる）→ 組が解けるのは 20 s。
      人 2 だけが先に除かれる並び（人 1 が 60 s 分）なら、56.531646 s。
    - 2 人とも 20 s 分で、次の房が無い → 20 s（同じ秒。1 人を除いた時）。
    - 「待つ」で台が失う時間 = max(0, 通れるようになるまで − そこへ着くまで)。台が y = 2 から、組の横の範囲の
      始まり 9.235 に着くまで (9.235 − 2) ÷ 0.5 = 14.47 s → 20 − 14.47 = 5.53 s。解けるのが 10 s なら 0 s。
      （この引き算を出す、値だけの関数は見つからないので、ここでは式を書くだけ。呼ぶ側の確かめは、場面のテスト。）
    - 待っても解けない相手（見込みは ∞）: ①ロボットを待って立っている人（向かう台が、同じ通路にいない）。
      ②乗り物のために歩けずにいる人・道を空けている人・戻る途中の人。組の 2 人のうち、片方が ∞ でも、もう片方が
      20 s で出れば、残り 1 人の横は通れるので、組が解けるのは 20 s。2 人とも ∞ なら ∞（「待つ」を選ばない）。"""
    def ok(left: frozenset[int]) -> bool:
        return passes(0.38, 0.40 if 0 in left else None, 0.40 if 1 in left else None, 2.0, 0.3, 0.5)

    rate = W.RATE
    one = wait_est.Person(10.0, "PICKING", rate, 20.0 * rate)
    two = wait_est.Person(10.0, "PICKING", rate, 0.35,
                          (wait_est.Stop(10.5, 0.7), wait_est.Stop(12.0, 0.7)))
    t1 = wait_est.leave_range_s(one, 8.0, 11.0, BAND, W.WALK, 10.0)
    t2 = wait_est.leave_range_s(two, 8.0, 11.0, BAND, W.WALK, 10.0)
    assert t1 == pytest.approx(20.0)
    assert t2 == pytest.approx(56.531646, abs=1e-5)
    assert not ok(frozenset({0, 1})) and ok(frozenset({1})) and ok(frozenset({0}))
    assert wait_est.dissolve_s([t1, t2], ok) == pytest.approx(20.0)
    assert wait_est.dissolve_s([60.0, t2], ok) == pytest.approx(56.531646, abs=1e-5)
    assert wait_est.dissolve_s([t1, t1], ok) == pytest.approx(20.0)
    inf = float("inf")
    stands = wait_est.Person(10.0, "WAITING", rate)
    held = wait_est.Person(10.0, "PICKING", rate, 20.0 * rate, stuck=True)
    assert wait_est.leave_range_s(stands, 8.0, 11.0, BAND, W.WALK, 10.0) == inf
    assert wait_est.leave_range_s(held, 8.0, 11.0, BAND, W.WALK, 10.0) == inf
    assert wait_est.dissolve_s([inf, t1], ok) == pytest.approx(20.0)
    assert wait_est.dissolve_s([inf, inf], ok) == inf
    reach = (9.235 - 2.0) / SPEED
    assert reach == pytest.approx(14.47)
    assert max(0.0, 20.0 - reach) == pytest.approx(5.53)
    assert max(0.0, 10.0 - reach) == 0.0


def test_trunk_6_enters_when_the_time_until_full_is_within_the_run_time() -> None:
    """(h10) の土台: 相手がその通路にいる時、相手が満杯になるまでの見込み ≤ 入口から見込んだ場所の手前まで
    走る時間、になった時に入る（候補・ほかを待たせる時・配車の側は、ここでは使わない）。

    満杯までの見込み = 今の箱の残り ÷ 摘む速さ（70 kg/h = 70 ÷ 3600 kg/s。房の間の歩きは数えない）。
    入口から、見込んだ場所の手前まで 28.8 m → 28.8 ÷ 0.5 = 57.6 s。
    - 箱の残り 1.4 kg → 1.4 × 3600 ÷ 70 = 72 s > 57.6 s → まだ入らない。
    - 箱の残り 1.12 kg → 57.6 s（ちょうど同じ秒）→ 入る（「以下」）。
    - 1 tick（0.5 s）前は 58.1 s > 57.6 s → まだ入らない。
    - 箱の残り 0.7 kg → 36 s ≤ 57.6 s → 入る。"""
    run_s = 28.8 / SPEED
    assert run_s == pytest.approx(57.6)
    def until_full(left_kg: float) -> float:
        """満杯までの見込み = 箱の残り ÷ 摘む速さ（テストの中で、式から持つ。本体の関数は読まない）。"""
        return left_kg / W.RATE

    assert until_full(1.4) == pytest.approx(72.0)
    assert not wait_place.may_enter(until_full(1.4), run_s, True, False)
    assert until_full(1.12) == pytest.approx(57.6)
    assert wait_place.may_enter(57.6, run_s, True, False)
    assert not wait_place.may_enter(58.1, run_s, True, False)
    assert wait_place.may_enter(until_full(0.7), run_s, True, False)


# ===== 土台（仕組み 3）: 道の見込みに足す、台どうし・機体の型の項は、1 台の土台の形では 0 =====
# route.ways は、道の見込みに、ほかの台を待つ見込み（fleet.car_wait_s）・すれ違えない台が今いる通路の 1 回
# 通り抜ける時間（route._busy_s）・人 1 人の横も通れない機体の戻る時間（use_gates.entry_return_s）を足す。
# 台が 1 台で、摘む人 1 人の横を通れる機体なら、どれも、足す物が無い（0）。式から: ほかの台がいない／戻る時間は
# 人 1 人の横も通れない機体だけの項。世界は、台 1 台・通路 2（番号 2）の中。関数に渡すだけで、状態の中は読まない。
def _one_vehicle(body: tuple[float, float], training: str, x: float) -> World:
    w = M.free_world(W.phys_fix(1, body), training, 1)
    W.enter(w, 0, (x, 5.0))
    return w


@pytest.mark.parametrize(("body", "training", "x"),
                         [(M.W038, "vsp_r20", 4.0), (W.STANDARD3, "vsp_r25", 5.0)])
def test_trunk_3_car_wait_is_zero_with_one_vehicle(body: tuple[float, float], training: str,
                                                   x: float) -> None:
    """(h15) 通路に入る前の「着く時にも、ほかの台のために、まだ通れない見込み」は、ほかの台がいなければ 0 s。

    台 0 だけが通路 2 の y = 5 にいる。通路 2 を、手前から奥へ（0 → 40）、奥から手前へ（40 → 0）、今の位置から
    奥へ（5 → 30）進む道のどれも、止めている台が無いので 0 s。通路の中に、向かい合って摘む 2 人
    (面, 20) がいても、人は、ほかの台を待つ見込みには入らない（人のために失う時間は、別の項）ので 0 s。
    入口までの道のり（lead_m = 10 m）を渡しても、0 s。"""
    w = _one_vehicle(body, training, x)
    tr = w.traffic
    assert tr is not None
    half = 0.8 if training == "vsp_r20" else 1.05
    for people in (False, True):
        if people:
            W.place(w, 1, (x - half, 20.0))
            W.place(w, 2, (x + half, 20.0))
        assert fleet.car_wait_s(w, tr, 0, 2, 0.0, 40.0) == 0.0
        assert fleet.car_wait_s(w, tr, 0, 2, 40.0, 0.0) == 0.0
        assert fleet.car_wait_s(w, tr, 0, 2, 5.0, 30.0) == 0.0
        assert fleet.car_wait_s(w, tr, 0, 2, 0.0, 40.0, 10.0) == 0.0


@pytest.mark.parametrize(("body", "training", "x"),
                         [(M.W038, "vsp_r20", 4.0), (W.STANDARD3, "vsp_r25", 5.0)])
def test_trunk_3_busy_aisle_time_is_zero_with_one_vehicle(body: tuple[float, float],
                                                          training: str, x: float) -> None:
    """(h8) 「すれ違えない台が今いる通路は、1 回通り抜ける時間を足す」は、自分のほかに台がいなければ 0 s。

    台 0 だけが通路 2 の中にいる。自分のいる通路 2 も、となりの通路 1・3 も 0 s（すれ違える世界 = 幅 0.38 m・
    畝間 2.0 m でも、すれ違えない世界 = 標準の機体・畝間 2.5 m でも。自分は、数えない）。"""
    w = _one_vehicle(body, training, x)
    tr = w.traffic
    assert tr is not None
    for k in (1, 2, 3):
        assert route._busy_s(tr, 0, k) == 0.0


@pytest.mark.parametrize(("body", "training", "x"),
                         [(M.W038, "vsp_r20", 4.0), (W.STANDARD3, "vsp_r25", 5.0)])
def test_trunk_3_return_time_is_zero_for_a_vehicle_that_can_pass_one_person(
        body: tuple[float, float], training: str, x: float) -> None:
    """(h7) 入口選びに足す「用を済ませて、入った側の枕地へ戻る時間」は、人 1 人の横も通れない機体だけの項。

    摘む人 1 人の横を通れる機体（幅 0.38 m・畝間 2.0 m: 寄った人で 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0。標準の機体・
    畝間 2.5 m: 0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5）は、用を済ませた後、奥へ抜けられるので 0 s。
    用を済ませる所 y = 10 で、手前（y = 0）から入る道も、奥（y = 40）から入る道も 0 s。"""
    w = _one_vehicle(body, training, x)
    tr = w.traffic
    assert tr is not None
    assert use_gates.entry_return_s(w, tr, 0, 10.0, 0.0) == 0.0
    assert use_gates.entry_return_s(w, tr, 0, 10.0, 40.0) == 0.0


# ===== 土台と枝が同じ行に入っている 3 つ: 1 台の入力では、枝の側の項が有っても無くても、返す値が同じ =====
def test_trunk_4_askable_does_not_change_with_one_vehicle() -> None:
    """(h6) 頼める人か（asks._askable）。土台の項 = 交換の途中・終えた人には頼まない。枝の項 = ほかの台に道を
    空けている人・道を空けに歩けなかった人には頼まない（2 台以上の時だけ働く）。

    台 0 だけの世界（幅 0.38 m・畝間 2.0 m）。摘む人 1 (3.2, 10)。
    - 摘む人 → 頼める。交換の途中 → 頼めない。終えた人 → 頼めない。
    - 「ほかの台に道を空けている」の覚えは、台が 1 台なら、自分（台 0）が頼んだ物しか有りえない。その覚え
      （台 0 が、この tick に、11.58 へ頼んだ）が有っても、無い時と同じに、頼める（自分の頼みは、頼み続けて
      よい）。交換の途中の人は、その覚えが有っても、頼めない。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    W.place(w, 1, (3.2, 10.0))
    p = w.pickers[1]
    for mine in (False, True):
        if mine:
            tr.ask[1] = (0, tr.tick, 11.58)
        p.phase = P.PICKING
        assert asks._askable(w, tr, 0, 1)
        p.phase = P.EXCHANGING
        assert not asks._askable(w, tr, 0, 1)
        p.phase = P.DONE
        assert not asks._askable(w, tr, 0, 1)


def test_trunk_4_person_can_be_asked_the_same_with_one_vehicle() -> None:
    """(h6) 頼まない相手（use_ask._can_ask）。土台の項 = 向かっている相手には頼まない（交換の途中の人は、終わってから
    頼むので、ここでは頼める）。枝の項 = ほかの台に道を空けている人・ほかの台の横の手前で止められて歩けない人には
    頼まない・向かう相手にも頼む（ask_target。(h10) の「満杯を待つ場所」の ②）。

    台 0 だけの世界（幅 0.38 m・畝間 2.0 m）で、台は (4, 5)。人 1 は (3.2, 10)。
    - 摘む人・交換の途中の人 → 頼める。台 0 が向かっている相手 → 頼めない。
    - 台が 1 台なら、頼みの覚えも、止められた覚えも、自分（台 0）の物しか有りえない。文は「ほかの台」なので、
      どちらの覚えが有っても、無い時と同じ。相手がいない時は、ask_target を真にしても同じ。"""
    for memory in ("none", "asked", "stopped"):
        w = _one_vehicle(M.W038, "vsp_r20", 4.0)
        tr = w.traffic
        assert tr is not None
        W.place(w, 1, (3.2, 10.0))
        p, r = w.pickers[1], w.robots[0]
        if memory != "none":
            tr.ask[1], tr.asking[0] = (0, tr.tick, 11.58), {1: 11.58}
        if memory == "stopped":
            tr.jam[1], tr.jam_by[1], tr.jam_at[1] = tr.tick, (0,), 10.0
            tr.jam_pos[1] = (p.pos, (r.pos,))
        for phase in (P.PICKING, P.EXCHANGING):
            p.phase = phase
            assert use_ask._can_ask(w, tr, 0, 1, False), (memory, phase)
            assert use_ask._can_ask(w, tr, 0, 1, True), (memory, phase)
        p.phase, r.serving, r.phase = P.PICKING, 1, R.TO_PICKUP
        assert not use_ask._can_ask(w, tr, 0, 1, False), memory


def test_trunk_4_asking_seconds_are_the_same_with_or_without_the_branch_inputs() -> None:
    """(h5)(h6) 道を空けてもらう時の、台が遅れる秒と、人が失う秒（use_ask.plan）。枝の入力 = 向かう相手にも頼む
    （ask_target）・見ない人（skip）・ほかの台のために空けている人は待つ（(h9) ②。頼みの覚え）。

    台 0 だけ（幅 0.38 m・横の範囲 0.765・畝間 2.0 m）が、通路 2 の y = 2 から枕地 40 へ通り抜ける。
    - 人がいない → (0, 0)。
    - y = 10 に向かい合って摘む 2 人（通れない組）→ 1 人が 11.58 へ 1.58 ÷ 0.79 = 2.0 s 歩き、1.0 + 1.53 ÷ 0.5 =
      4.06 s 待ち、2.0 s で戻る。着くまで 14.47 s ≥ 3.0 s で、頼むのは間に合う → (0, 8.06)。
    - 枝の入力を足しても同じ: ask_target を真（向かう相手がいない）／skip に、この通路にいない人 0／台 0 自身が
      人 1 に頼んだ覚え（「ほかの台のために」ではないので、待たずに、頼み続けられる。まだ歩いていない）。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    w.robots[0].pos = (4.0, 2.0)                           # 同じ通路の中で、置く所だけ手前にする
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == (0.0, 0.0)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 10.0))
    want = pytest.approx((0.0, 8.06))
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == want
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0, ask_target=True) == want
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0, skip=frozenset({0})) == want
    tr.ask[1], tr.asking[0] = (0, tr.tick, 11.58), {1: 11.58}
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == want


def test_trunk_4_start_of_the_wait_estimate_is_the_same_with_one_vehicle() -> None:
    """(h9) 人が離れる見込みの始まり（est/wait_est._start。(秒, 房をたどるか)）。枝の項 = ①「ロボットを待って立つ人は、
    向かう台が同じ通路にいて止められていない時だけ、その台が来て交換するまで」の、有限の方。見ている台自身が
    向かう相手は、数えない（自分が離れるのを、自分では待てない）。

    台 0 だけの世界（幅 0.38 m・畝間 2.0 m）で、台は (4, 5)。人 1 は (3.2, 10)。範囲の長さ 7.9 m、交換 10 s。
    - 摘む人 → 今から房をたどる（0 s）。交換の途中で残り 4 s → 4 s 後から。
    - 自分で拠点へ運ぶ人 → 7.9 ÷ 0.79 = 10 s が、上限の見込み（房はたどらない）。
    - ロボットを待って立つ人 → ∞。ほかの台がいないので、有限になる事が無い。向かう台がいない時も、台 0 自身が
      その人へ向かっている時も同じ（枝の項が台 0 を数えると、走る 5 m 余り ÷ 0.5 + 10 s で、有限になる）。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    W.place(w, 1, (3.2, 10.0))
    p, r = w.pickers[1], w.robots[0]

    def start() -> tuple[float, bool]:
        return wait_est._start(use_wait_est.person_of(w, tr, 1, 0, 2), 7.9, 0.79, 10.0)

    for heads in (False, True):
        if heads:
            r.serving, r.phase = 1, R.TO_PICKUP
        p.phase, p.busy_s = P.PICKING, 0.0
        assert start() == (0.0, True)
        p.phase, p.busy_s = P.EXCHANGING, 4.0
        assert start() == (4.0, True)
        p.phase, p.busy_s = P.SELF_TO_DEPOT, 0.0
        assert start() == (pytest.approx(10.0), False)
        p.phase = P.WAITING
        assert start() == (math.inf, False)


def test_trunk_1_partner_is_not_counted_unless_the_way_goes_past() -> None:
    """(h1) ① 見ない相手（cars._exempt）。土台 = 向かう相手は、幅の組に数えない。枝 = 道が、その相手を通り越す
    時だけは、ほかの人と同じに見る（満杯前に出す時の形）。

    台 0 だけ（幅 0.38 m・畝間 2.0 m）が、通路 2 の y = 5 から奥へ（向き +1）進む。向かう相手は人 0。
    道が相手を通り越さない置き方では、どれも、見ない人 = {人 0}・見ない箱 = 無し:
    - 相手が同じ通路の先 (3.2, 25) で、道が、その手前 23.8 で終わる。
    - 同じ置き方で、道が、相手の真横 25.0 で終わる（通り越していない）。
    - 相手が、台より手前 (3.2, 3) にいる（進む先にいないので、通り越す事が無い）。
    - 相手が、ほかの通路 (5.2, 25) にいる（この通路の道は、相手を通らない）。
    向かう相手がいない台（用事なし）は、見ない人 = 無し。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    r = w.robots[0]
    assert cars._exempt(w, tr, 0, 2, 5.0, 1.0, 30.0) == (set(), set())
    r.serving, r.phase = 0, R.TO_PICKUP
    W.place(w, 0, (3.2, 25.0))
    assert cars._exempt(w, tr, 0, 2, 5.0, 1.0, 23.8) == ({0}, set())
    assert cars._exempt(w, tr, 0, 2, 5.0, 1.0, 25.0) == ({0}, set())
    W.place(w, 0, (3.2, 3.0))
    assert cars._exempt(w, tr, 0, 2, 5.0, 1.0, 30.0) == ({0}, set())
    W.place(w, 0, (5.2, 25.0))
    assert cars._exempt(w, tr, 0, 2, 5.0, 1.0, 30.0) == ({0}, set())


def test_trunk_3_aisle_loss_is_the_same_with_or_without_the_branch_inputs() -> None:
    """(h5) 通路 1 本で失う時間（loss.leg）。枝の入力 = 向かう相手も見て頼む（ask_target。(h10) の
    「満杯を待つ場所」の ②）・見ない人（skip）・仮定の人（ghost。(p5)）。道が通り越す向かう相手（over）は、
    向かう相手がこの通路にいなければ、空。

    台 0 だけ（幅 0.38 m・横の範囲 0.765・畝間 2.0 m・用事なし）が、通路 2 の y = 2 から 28.8 へ進む。y = 10 に、
    向かい合って摘む 2 人（人 1 = 左・人 2 = 右。今の房に 100 kg = 100 ÷ (70 ÷ 3600) = 5,142.857 s 分。次の房は
    無い）。2 人の間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0（通れない）。
    - 待つ: 組が解けるのは 5,142.857 s 後。着くまで (9.235 − 2) ÷ 0.5 = 14.47 s を引いても、5,128 s 余り。
    - 道を空けてもらう: 台の遅れ 0 s・人が失う 2.0 + 4.06 + 2.0 = 8.06 s（上の test_trunk_4_asking_… と同じ式）。
      重み 1.0 で 8.06 < 5,128 → 「道を空けてもらう」。台の秒 0・人の秒 8.06。
    - 枝の入力を足しても、同じ値: ask_target を真にする（向かう相手がいない）／skip に、この通路にいない
      人 0 を入れる／ghost に、人 1 を、今いる所（y = 10・左の面）に立たせる。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    r = w.robots[0]
    assert W.at(r.pos, 4.0, 5.0)
    r.pos = (4.0, 2.0)                                     # 同じ通路の中で、置く所だけ手前にする
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 10.0))
    base = loss.leg(w, tr, 0, 2, 2.0, 28.8)
    assert base.blocked and base.delay_s + base.person_s < base.wait_s     # 重み 1.0: 頼む方が小さい
    assert (base.delay_s, base.person_s) == pytest.approx((0.0, 8.06))
    for other in (loss.leg(w, tr, 0, 2, 2.0, 28.8, ask_target=True),
                  loss.leg(w, tr, 0, 2, 2.0, 28.8, skip=frozenset({0})),
                  loss.leg(w, tr, 0, 2, 2.0, 28.8, ghost=(1, 10.0, True, 2))):
        assert (other.blocked, other.crate) == (base.blocked, base.crate)
        assert (other.wait_s, other.delay_s, other.person_s) == pytest.approx(
            (base.wait_s, base.delay_s, base.person_s))


def test_trunk_3_leg_of_a_facing_pair_gives_the_wait_and_the_asking_seconds() -> None:
    """(h5) 通路の足 1 本の、選ぶ前の秒（loss.leg）: 「待つ」で台が失う秒と、「道を空けてもらう」の台の遅れ・
    人が失う秒。枝の入力（skip・ask_target・ghost）は渡さない。

    台 0 だけ（幅 0.38 m・横の範囲 0.765・畝間 2.0 m・用事なし）が、通路 2 の y = 2 から 28.8 へ進む。y = 10 に、
    向かい合って摘む 2 人（人 1 = 左・人 2 = 右。今の房に 100 kg。次の房は無い）。
    - 通れない組が有る: 2 人の間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0。箱は無い（crate = 偽）。
    - 待つ: 組が解けるのは 100 ÷ (70 ÷ 3600) = 5,142.857 s 後。そこへ着くまで (10 − 0.765 − 2) ÷ 0.5 = 14.47 s
      を引いて 5,128.387 s。
    - 道を空けてもらう: 台の遅れ 0 s（着く前に空く: 歩く 2.0 s < 14.47 s）。人が失う 2.0 + 4.06 + 2.0 = 8.06 s
      （歩く 1.58 ÷ 0.79・待つ 1.0 + 2 × 0.765 ÷ 0.5・戻る 2.0）。
    人のいない通路 3 の足は、通れない組が無く、どの秒も 0。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    w.robots[0].pos = (4.0, 2.0)                           # 同じ通路の中で、置く所だけ手前にする
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 10.0))
    got = loss.leg(w, tr, 0, 2, 2.0, 28.8)
    assert got.blocked and not got.crate
    assert got.wait_s == pytest.approx(100.0 / W.RATE - 14.47)
    assert got.wait_s == pytest.approx(5128.387, abs=1e-3)
    assert (got.delay_s, got.person_s) == pytest.approx((0.0, 8.06))
    free = loss.leg(w, tr, 0, 3, 2.0, 28.8)
    assert not free.blocked
    assert (free.wait_s, free.delay_s, free.person_s) == (0.0, 0.0, 0.0)


# ===== 全部のテストと 24 試行でも通らない土台の行（R/fc/never_run_2e.md の use_ask.py 54・282 行） =====
@pytest.mark.parametrize(("car_y", "home_y", "delay", "lost"), [
    (2.0, 20.0, 0.0, None), (9.3, 20.0, 2.0, 2.93), (2.0, 5.0, 0.0, 6.06)])
def test_trunk_4_person_walking_back_from_the_depot_loses_only_the_extra_seconds(
        car_y: float, home_y: float, delay: float, lost: float | None) -> None:
    """(h6) 歩いて行く先のある人（自分で運んで、持ち場へ歩いて戻る人）に頼む時の、人が失う時間 =
    歩く + 待つ − もともと歩くはずだった分（0 より小さくしない。戻る歩きは無い）。

    台 0 だけ（幅 0.38 m・横の範囲 0.765・畝間 2.0 m・用事なし）が、通路 2 の car_y から 28.8 へ進む。y = 10 の右の
    面に摘む人 2（100 kg）。左の面 (3.2, 10) を、自分で運び終えた人 1 が、持ち場 (3.2, home_y) へ歩いている
    （拠点での用は済み）。2 人の間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0（通れない）。
    人 1 に頼む時: 歩く先 = 残る人の先 10 + 0.765 × 2 + 0.05 = 11.58。歩く 1.58 ÷ 0.79 = 2.0 s。
    - 台 2・持ち場が先（y = 20）: 人 1 は、台と同じ向きへ先を歩く。歩き終える 10 ÷ 0.79 = 12.66 s に、台の
      横の範囲の先の端は 2 + 6.33 + 0.765 = 9.09 で、追いつかない。(h9) から、人 1 は y = 20 にいる人と見て、
      y = 10 の人 2 と組にならない（10 > 0.765 × 2）。頼む人はいない・失う時間 0。
    - 台 9.3・持ち場が先: 人 1 まで 0.7 ≤ 0.765 で、もう横の範囲の中 → 今の位置で数える。着くまで 0 s、台の
      遅れ 2.0 s。待つ = 2.0 + (0.7 + 0.765) ÷ 0.5 − 2.0 = 2.93 s。もともと同じ向きに歩くはずだった分は
      min(10, 1.58) ÷ 0.79 = 2.0 s → 失う 2.93 s（人 2 なら 2.0 + 2.93 + 2.0 = 6.93 s）。
    - 台 2・持ち場が手前（y = 5）: 向かって来る人なので、今の位置で数える。着くまで 14.47 s で、遅れ 0。待つ =
      1.0 + 2 × 0.765 ÷ 0.5 = 4.06 s。向きが逆なので、引く分は 0 → 2.0 + 4.06 = 6.06 s（人 2 なら 8.06 s）。
    どちらに頼むかは、失う時間の小さい人 1。頼む見込み = (台 delay, 人 lost)。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    w.robots[0].pos = (4.0, car_y)                         # 同じ通路の中で、置く所だけ手前にする
    W.place(w, 2, (4.8, 10.0))
    W.place(w, 1, (3.2, 10.0), phase=P.SELF_RETURN)
    p = w.pickers[1]
    p.home, p.busy_s = (3.2, home_y), 0.0
    items = use_ask.plan(w, tr, 0, 2, car_y, 28.8)
    if lost is None:
        assert items == [] and M.ask_cost(w, tr, 0, 2, car_y, 28.8) == (0.0, 0.0)
        return
    assert items is not None and [i.pid for i in items] == [1]
    assert items[0].to == pytest.approx(11.58)
    assert (items[0].est.delay_s, items[0].est.lost_s) == pytest.approx((delay, lost))
    assert M.ask_cost(w, tr, 0, 2, car_y, 28.8) == pytest.approx((delay, lost))


def test_trunk_4_vehicle_stopped_by_a_pair_asks_at_once() -> None:
    """(h6) いつ頼むか = その人が歩き終えて 1.0 秒後に、乗り物が着くように。台が、もう組の手前で止められて
    いる時は、その時は過ぎているので、すぐ頼む（cars が、止められて「頼む」を選んだ時に呼ぶ口 = force）。

    台 0 だけ（幅 0.38 m・横の範囲 0.765・畝間 2.0 m）。y = 10 に、向かい合って摘む 2 人（人 1 = 左・人 2 = 右）。
    - 台が y = 2 にいる時: 組の横の範囲 9.235 に着くまで (9.235 − 2) ÷ 0.5 = 14.47 s。歩く 2.0 s + 1.0 s =
      3.0 s より先なので、まだ頼まない（この tick に頼む人 = 無し）。
    - 台が、組の手前 y = 9.0（次の 0.25 m で横の範囲に入る所）で止められている時: 着くまで 0.235 ÷ 0.5 =
      0.47 s ≤ 3.0 s。時を見る口でも、時を見ない口でも、同じ 1 人に頼む。2 人は同じ y・同じ仕事で、失う秒が
      同じなので、番号の若い人 1。歩く先は、残る人の先 10 + 0.765 × 2 + 0.05 = 11.58。組は 2 人。"""
    w = _one_vehicle(M.W038, "vsp_r20", 4.0)
    tr = w.traffic
    assert tr is not None
    r = w.robots[0]
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 10.0))
    r.pos = (4.0, 2.0)                                     # 同じ通路の中で、置く所だけ変える
    assert use_ask.due_items(w, tr, 0, 2, 2.0, 28.8) == []
    r.pos = (4.0, 9.0)
    timed = use_ask.due_items(w, tr, 0, 2, 9.0, 28.8)
    forced = use_ask.due_items(w, tr, 0, 2, 9.0, 28.8, force=frozenset({1, 2}))
    assert len(forced) == 1 and forced == timed
    assert forced[0].pid == 1 and sorted(forced[0].group) == [1, 2]
    assert forced[0].to == pytest.approx(11.58)


def test_h9_second_vehicle_does_not_ask_the_one_left_while_the_other_walks() -> None:
    """(h9)「組の中の人が、ほかの台のために、もう空けに歩いている間は、後の台は、残る人に頼まずに待つ」。
    幅 0.38 m・畝間 2.0 m。y = 10 の両面に、摘む 2 人（間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0 で通れない）。先の台 1 は
    (4, 8.6)、後の台 0 は (4, 7.5) で、どちらも奥の 35 へ。
    - 台 1 が 1 人に頼む: もう 1 人から 2 × 0.765 + 0.05 = 1.58 m 先 = 11.58 へ。その人が歩いている間（1.58 m のうち
      1.0 m）、台 0 は、残る人に頼まない（止められていて、時を見ない時も）。「道を空けてもらう」は候補に無い。
    - 11.58 に着いたら、2 人は 1.58 > 1.53 離れて、組でない: 頼む人はいない（[]）。"""
    w = W.lane_world(W.phys_fix(2, M.W038), "vsp_r20")
    for rid, y in ((0, 7.5), (1, 8.6)):
        w.robots[rid].serving = None
        W.enter(w, rid, (4.0, y))
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (4.8, 10.0))
    tr = w.traffic
    asks.ask_ahead(w, tr, 1, 2, 8.6, 35.0, False, True)
    (goer, to), = tr.asking[1].items()
    left = 3 - goer
    assert to == pytest.approx(11.58)
    x = w.pickers[goer].pos[0]
    for y in (10.0, 11.0):
        w.pickers[goer].pos = (x, y)
        assert use_ask.due_items(w, tr, 0, 2, 7.5, 35.0, force=frozenset({left})) == []
        assert use_ask.plan(w, tr, 0, 2, 7.5, 35.0) is None
    w.pickers[goer].pos = (x, to)
    assert use_ask.plan(w, tr, 0, 2, 7.5, 35.0) == []


@pytest.mark.parametrize("x0,ticks", [(3.0, 3), (3.1, 2)])
def test_p4_exit_is_asked_on_the_tick_of_arrival(x0: float, ticks: int) -> None:
    """(p4)(h6): 入口の枕地へ出てもらう人には、台が入口に着いた時に頼む。幅 1.32 m・畝間 2.0 m。枕地を 0.5 m ずつ、
    入口 (4, 0) へ。人 1 は (4.8, 1.9)、行き先は奥の 30。1.0 m は、2 tick 目の終わりにちょうど着く =
    3 tick 目の初めに頼む。0.9 m は、2 tick 目の途中で着く = その tick のうちに頼む（次の tick まで遅れない）。"""
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20")
    w.robots[0].serving = None
    w.robots[0].pos = (x0, 0.0)
    W.place(w, 1, (4.8, 1.9))
    for _ in range(ticks):
        assert not w.traffic.asking.get(0)
        W.tick(w, target=(4.0, 30.0), stop=0.0)
    assert W.at(w.robots[0].pos, 4.0, 0.0)
    assert w.traffic.asking.get(0) == {1: 0.0}


def test_h6_wide_vehicle_on_the_headland_counts_the_run_to_the_entrance() -> None:
    """(h5)(h6): 幅 1.32 m の台が枕地にいる時は、頼む時刻にも着く時刻にも、入口まで走る分が入る。横の範囲 1.5115 m・
    0.5 m/s・人 0.79 m/s・1.0 秒前に頼む・用 10 s。人は入口から 2.0 m、止まる所 10.0 m、人の歩く先 11.5615 m。
    - 入口まで 3.0 m: 頼む = (3.0 + 2.0 − 1.5115) ÷ 0.5 − 1.0 = 5.977 s。歩く = 9.5615 ÷ 0.79 = 12.103 s。
      着く = 18.080 s。台は 13.0 ÷ 0.5 = 26.0 s → 遅れ 0、待つ = 26.0 + 10 − 18.080 = 17.920 s。
    - 入口にいる（0 m）: 頼む = 0（0.977 − 1.0 < 0）。着く 12.103 s、台 20.0 s → 待つ 17.897 s。
    - 通り抜ける道（枕地まで 14.0 m。入口まで 3.0 m）: 歩く 12.0 ÷ 0.79 = 15.190 s、着く 21.167 s。台は
      max(17.0 ÷ 0.5 = 34.0, 21.167 + 3.023) = 34.0 → 遅れ 0、待つ 12.833 s。"""
    def got(e) -> list[float]:
        return [round(x, 3) for x in e]
    stop = (2.0, 11.5615, 10.0, 1.5115, 0.5, 0.79, 1.0, 10.0)
    assert got(ask.est_solo_stop(*stop, 3.0))[:3] == pytest.approx([0.0, 12.103, 17.920], abs=2e-3)
    assert got(ask.est_solo_stop(*stop))[:3] == pytest.approx([0.0, 12.103, 17.897], abs=2e-3)
    through = ask.est_solo_through(2.0, 14.0, 1.5115, 0.5, 0.79, 1.0, 3.0)
    assert got(through)[:3] == pytest.approx([0.0, 15.190, 12.833], abs=2e-3)


def test_m1_person_wait_is_counted_once_when_the_partner_fills_while_stopped() -> None:
    """(m1): 止まって待つ 1 続きを、1 回と数える。幅 0.60 m・畝間 2.0 m。満杯前に出た台が (4, 10) で、y = 10.6 の
    向かい合う 2 人に止められている。相手 (3.2, 30) は 0.9 s 後に満杯。満杯までの秒は、満杯を待つ秒で、人で待った
    秒に入らない。満杯の後も止まったままなら、人で待った秒が増え、回数は 1（秒があって 0 回、はない）。"""
    phys = W.phys_fix(1, (0.6, 0.89))
    w = W.lane_world(phys, "vsp_r20")
    tr = w.traffic
    W.enter(w, 0, (4.0, 10.0))
    W.place(w, 1, (3.2, 10.6))
    W.place(w, 2, (4.8, 10.6))
    W.place(w, 0, (3.2, 30.0))
    w.pickers[0].crate_kg = 20.0 - W.RATE * 0.9
    w.robots[0].goal = (3.2, 30.0)
    s0, n0 = tr.person_wait_s[0], tr.n_person_waits
    for n in range(1, 10):
        traffic.begin_tick(w, 0.5)
        for q in (0, 1, 2):
            agents.step_picker(w, q, phys, n * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
    assert tr.person_wait_s[0] - s0 > 0.0 and tr.n_person_waits - n0 == 1


def test_m1_seconds_left_after_a_short_way_are_waited_seconds() -> None:
    """(m1): 残りの道が 1 tick より短い台が、入口で止められた秒。台は (3.95, 0)、箱は (3.2, 1.3) で、通路 2 には、
    すれ違えない台 1 がいる。入口まで 0.05 m ÷ 0.5 = 0.1 s 走って、残りの 0.4 s を待つ。"""
    phys = W.phys_fix(2, (0.6, 0.89))
    w = W.lane_world(phys, "vsp_r20")
    tr = w.traffic
    W.enter(w, 1, (4.0, 20.0))
    w.robots[1].phase = R.IDLE
    r = w.robots[0]
    r.serving, r.pos, r.phase = None, (3.95, 0.0), R.TO_PICKUP
    r.target = W.crate(0, (3.2, 1.3))
    w.ground.append(r.target)
    before = tr.aisle_wait_s[0]
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.0)
    assert tr.aisle_wait_s[0] - before == pytest.approx(0.4)


def _asked_at_the_gate() -> World:
    """幅 1.32 m・畝間 2.0 m。台 0 は、2 tick で通路 2 の入口 (4, 0) に着き、3 tick 目に、(4.8, 1.9) で摘む人 1 に、入口の
    枕地へ出てもらう頼みを出した所（人 1 は、まだ歩いていない）。台の行き先は奥の (4, 30)。"""
    w = W.lane_world(W.phys_fix(8, W.W132), "vsp_r20")
    w.robots[0].serving = None
    w.robots[0].pos = (3.0, 0.0)
    W.place(w, 1, (4.8, 1.9))
    for _ in range(3):
        W.tick(w, target=(4.0, 30.0), stop=0.0)
    assert W.at(w.robots[0].pos, 4.0, 0.0) and w.traffic.asking.get(0) == {1: 0.0}
    return w


def test_p5_wait_of_a_person_counts_the_seconds_until_the_vehicle_at_the_gate_starts(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """(p5)「入口で道を空けてもらっている台は、行く手を持つ。人が待つ時間には、台が動き出すまでの秒も入れる」。
    _asked_at_the_gate の後、人 2 が、左の面 (3.2, 32.0) から y = 25 の房へ歩く（どちらも、入ると道をふさぐ所。
    範囲の横は 30 + 1.5115 = 31.5115 まで。1 歩で 32 − 0.395 = 31.605 はまだ外、2 歩目の 31.21 で中）。
    - 動き出すまで: 人 1 が枕地へ出るまで 1.9 ÷ 0.79 = 2.405 s。人 1 が 1 tick 歩けば（0.395 m）1.905 s。
    - 台は、0 から 30 まで走って通路の中で終わる（人と房の間にいる）: 30 ÷ 0.5 = 60 s。用は 0 s。
    - 人 2 が 2 歩目で比べる待つ時間 = 1.905 + 60 = 61.905 s（動き出すまでを入れなければ 60 s）。"""
    w = _asked_at_the_gate()
    phys = W.phys_fix(8, W.W132)
    assert w.traffic.path[0].start_s == pytest.approx(1.9 / 0.79)
    W.walker(w, 2, 3.2, [25.0], 0.1, 0.0, phase=P.MOVING)
    w.pickers[2].pos = (3.2, 32.0)
    seen: list[float] = []
    real = traffic.core.cut_in.cut_in

    def spy(where, person_wait, weight, loss):
        seen.append(person_wait)
        return real(where, person_wait, weight, loss)

    monkeypatch.setattr(traffic.core.cut_in, "cut_in", spy)
    for n in (4, 5):
        W.tick_with(w, phys, [1, 2], n, target=(4.0, 30.0), step=0.25, stop=0.0)
    assert seen and seen[0] == pytest.approx(1.9 / 0.79 - 0.5 + 60.0)


def test_p4_exit_ask_ends_on_the_tick_the_vehicle_takes_another_aisle() -> None:
    """(p4)(h6): 入口の枕地へ出てもらう頼みは、台がその通路へ入る道のままの間だけ。_asked_at_the_gate の後、
    台の行き先が通路 3 の (6, 30) に替わる。
    - 替わった tick（4 tick 目）: 人 1 は、前の tick の頼みで 0.395 m 歩く（1.505）。台は、通路 3 へ (4.25, 0)。
      頼みは、この tick に終わる。
    - 5 tick 目: 人 1 は、もう枕地へ歩かない（1.505 より手前へ行かない）。"""
    w = _asked_at_the_gate()
    phys = W.phys_fix(8, W.W132)
    W.tick_with(w, phys, [1], 4, target=(6.0, 30.0), step=0.25, stop=0.0)
    assert W.at(w.pickers[1].pos, 4.8, 1.505) and W.at(w.robots[0].pos, 4.25, 0.0)
    assert not w.traffic.asking.get(0)
    W.tick_with(w, phys, [1], 5, target=(6.0, 30.0), step=0.25, stop=0.0)
    assert w.pickers[1].pos[1] >= 1.505 - 1e-6


@pytest.mark.parametrize("y2,rest,start", [(4.0, 10.0, 15.063), (26.0, 60.0, 11.023)])
def test_p5_start_of_a_vehicle_at_the_gate_counts_a_person_still_resting(y2: float, rest: float, start: float) -> None:
    """(p5)「人が待つ時間には、台が動き出すまでの秒も入れる」の、まだ頼めない人（休憩・交換の途中）の分。(h5)「着く頃に
    通れない間は、入口で待つ」で、台はその人のためにも入口に止まる。幅 1.32 m（横の範囲 1.5115 m）・畝間 2.0 m。
    台は入口 (4, 0)、行き先は奥の (4, 30)。人 1 (4.8, 1.9) には、入口の枕地へ出てもらっている（1.9 ÷ 0.79 = 2.405 s）。
    人 2 (3.2, y2) は休憩中（残り rest）。長い方の人の秒になる。
    - y2 = 4: 人 2 にも、入口の枕地へ出てもらう。頼めるのは休憩が終わってから: 10 + 4.0 ÷ 0.79 = 15.063 s。
      （休憩の残りは 10 s。(h6) D6' で、人 2 のために台が止まる秒は人 1 の「待つ」にも入る。30 s では、頼む見込みが
      回る道より大きくなり、台は入口に残らない。）
    - y2 = 26: 人 2 には、先（30 + 1.5615）へ歩いてもらう。台がその横に着く頃に頼めればよい:
      60 − (26 − 1.5115) ÷ 0.5 = 11.023 s。"""
    w = W.lane_world(W.phys_fix(8, W.W132), "vsp_r20")
    w.robots[0].serving = None
    w.robots[0].pos = (4.0, 0.0)
    W.place(w, 1, (4.8, 1.9))
    W.place(w, 2, (3.2, y2))
    w.pickers[2].rest_remaining_s = rest
    W.tick(w, target=(4.0, 30.0), stop=0.0)
    assert W.at(w.robots[0].pos, 4.0, 0.0) and w.traffic.asking.get(0) == {1: 0.0}
    assert w.traffic.path[0].start_s == pytest.approx(start, abs=1e-3)


def test_h10_leaving_for_others_past_the_partner_asks_the_partner() -> None:
    """(h10)「相手のいる側へ出る道は、② と同じに、相手が道を空けて失う時間を見込みに入れて」比べ、その道に決めたら、
    その道で出る（相手に頼む）。幅 1.32 m・畝間 2.0 m。台 (4, 17)、相手 (3.2, 12)（満杯まで 600 s）、人 1 (4.8, 18.6)
    は手前の 13.0 へ歩こうとして、台の横の範囲（17 + 1.5115 = 18.51）で止められる。出て戻る道は、手前が
    (17 + 12.5) ÷ 0.5 = 59 s、奥が (23 + 27.5) ÷ 0.5 = 101 s（どちらも頼む）→ 手前へ、毎 tick 0.25 m 進む。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    for q in w.pickers:
        q.phase = type(q.phase).DONE
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (4.0, 17.0))
    W.walker(w, 0, 3.2, [12.0, 12.5], 6000 * W.RATE, w.box_kg - 600 * W.RATE)
    W.walker(w, 1, 4.8, [20.0, 13.0], 100.0, 0.0)
    p = w.pickers[1]
    p.i, p.phase, p.pos, p.pick_left = 1, type(p.phase).MOVING, (4.8, 18.6), 0.0
    r.serving, r.phase, r.goal = 0, type(r.phase).TO_PICKUP, (3.2, 12.5)
    for n in range(1, 5):
        traffic.begin_tick(w, 0.5)
        for q in (0, 1):
            agents.step_picker(w, q, phys, n * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 4.0, 17.0 - 0.25 * n), n
