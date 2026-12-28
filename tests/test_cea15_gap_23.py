"""15-4（すれ違いと混雑）: 機械の確かめが無かった要件の、場面のテスト（読み手 23。R/fc/coverage.md の「無い」）。

(l2) 来た順・(l4)(l6) 枕地を通る台・(h2) 動かずに取れれば通る・(h8) 同じ早さの時と選び直さない所・
(h10) 最後の端数の箱・早く着ける入口・歩く前の位置の見込み・(h11) 人の横に並ぶ台。期待値は、要件の文（計画書 §2）と §3 の寸法からの
手計算。見るのは、台と人の位置・相の秒・記録の列だけ。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064）、w038 = 0.38 × 0.53（0.765）、w060 = 0.60 × 0.89（0.945）。
畝間 2.5 m の通路は中心 x = 2.5・5.0・7.5…（面は中心 ± 1.05）、2.0 m は中心 4.0・面 3.2 と 4.8。台 0.5 m/s。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.models.field import Coordinate
from src.sim_rt import agents, predict, traffic
from src.sim_rt.state import P, R, World

W060 = (0.60, 0.89)


# ===== (l2) 待つ順は来た順（番号の順ではない）。(l4) 出る台が先に動く順 =====
def test_l2_l4_earlier_arrival_enters_first_even_with_a_larger_number() -> None:
    """標準 κ3・畝間 2.5 m（すれ違えない: 2 × 1.192 + 1.1 = 3.484 > 2.5）・3 台。台 1 が通路 2 の中 (5, 39.5)。
    台 2 は枕地の (4, 0) から、台 0 は拠点 (0, 0) から、同じ通路の (5, 10) へ向かう（1 tick に 0.5 m）。
    台 0 は、5 tick 目から動く（1〜4 tick 目は動かさない）ので、先に来るのは、番号の大きい台 2。
    - 台 2: 2 tick 目に入口 (5, 0)。通路は 1 台ずつ（(l1)）なので、待つ。3〜20 tick 目の 18 × 0.5 = 9.0 s。
    - 台 0: 後から来たので、台 2 の後ろ = 全長 1.128 + 0.5 = 1.628 m 手前の (3.372, 0) で止まる（(l2)(l3)。番号は
      若いが、先頭にならない）。5〜10 tick 目に 3.0、11 tick 目に 0.372 m 進んで止まる。待った秒は、11 tick 目の
      残り 0.5 × (0.5 − 0.372) ÷ 0.5 = 0.128 s と、12〜20 tick 目の 9 × 0.5 = 4.5 s。
    - 入口で待った秒の合計 9.0 + 0.128 + 4.5 = 13.628 s・2 回。
    - 21 tick 目に、台 1 が奥の枕地 (5, 40) へ出る。台 2 は、台 1 より後に動くが、その tick には入らない
      （(l4): 前の台が出た次の tick から。台を動かす順によらない）。22 tick 目に、台 2 が入る: (5, 0.5)。
    - 台 0 は、台 2 が入るまで枕地の上（22 tick 目は 3.372 か 3.872）。26 tick 目には入口 (5, 0) にいて、台 2 が
      中にいる間は入らない。同じ通路にいた台数の最大は 1。
    古いコードの写し（fc が回した）: 通る。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 3)
    W.enter(w, 1, (5.0, 39.5))
    r0, r1, r2 = w.robots
    r2.pos = (4.0, 0.0)
    goal: Coordinate = (5.0, 10.0)
    for n in range(1, 21):
        M.tick_all(w, [(2, goal)] + ([(0, goal)] if n >= 5 else []), 0.5)
        assert W.at(r2.pos, min(4.0 + 0.5 * n, 5.0), 0.0), n
        assert W.at(r0.pos, min(0.5 * max(n - 4, 0), 3.372), 0.0), n
    st = W.stats(w)
    assert st.one_lane and st.n_aisle_waits == 2
    assert st.aisle_wait_s == pytest.approx(9.0 + 0.128 + 4.5)
    M.tick_all(w, [(0, goal), (1, (5.0, 40.0)), (2, goal)], 0.5)             # 21 tick 目
    assert W.at(r1.pos, 5.0, 40.0) and W.at(r2.pos, 5.0, 0.0) and W.at(r0.pos, 3.372, 0.0)
    M.tick_all(w, [(0, goal), (2, goal)], 0.5)                                # 22 tick 目
    assert W.at(r2.pos, 5.0, 0.5)
    assert r0.pos[1] == 0.0 and r0.pos[0] in (pytest.approx(3.372), pytest.approx(3.872))
    for n in range(23, 31):
        M.tick_all(w, [(0, goal), (2, goal)], 0.5)
        assert W.at(r2.pos, 5.0, 0.5 * (n - 21)), n
        assert r0.pos[1] == 0.0 and r0.pos[0] <= 5.0 + 1e-9, n
        if n >= 26:
            assert W.at(r0.pos, 5.0, 0.0), n
    assert W.stats(w).max_in_segment == 1 and W.stats(w).n_forced == 0


# ===== (l4) は別の台どうしの文: 自分が tick の頭にいた通路へ、同じ tick に入り直す台は、止まらない =====
@pytest.mark.parametrize("other_leaves", [False, True])
def test_l4_vehicle_is_not_kept_out_by_itself(other_leaves: bool) -> None:
    """幅 0.60 m・畝間 2.0 m（すれ違えない: 2 × 0.60 + 0.6 + 0.5 = 2.30 > 2.0）。1 回に 0.25 m 進む。
    (l4)「出る台と入る台が、同じ tick に、同じ通路の中にいない（前の台が出た次の tick から入れる）」は、別の台
    どうしの文。1 つの tick に traffic.drive を 2 回呼ぶ（1 台が 2 つの用で続けて動く形。本体の step_robot で起きる
    形が有るかは別の事で、ここでは入口の決まりだけを見る）。
    - [False] 1 台: 台 0 は通路 2 の (4, 0.25)。1 回めで枕地 (4, 0) へ出て、2 回めで同じ通路の (4, 30) へ向かう。
      中にほかの台はいないので、その場で入る: (4, 0.25)。入口で待った秒 0・0 回。
    - [True] 2 台: 台 0 が (4, 0) へ出た同じ tick に、入口 (4, 0) の台 1 は入らない（入口で待つ 0.5 s・1 回）。次の
      tick に入る: (4, 0.25)。どちらの形でも、同じ通路にいた台数の最大は 1。"""
    w = M.free_world(W.phys_fix(1, W060), "vsp_r20", 2 if other_leaves else 1)
    W.enter(w, 0, (4.0, 0.25))
    r0 = w.robots[0]
    goal: Coordinate = (4.0, 30.0)
    traffic.begin_tick(w, 0.5)
    r0.pos, arrived = traffic.drive(w, 0, (4.0, 0.0), 0.25, stop=0.0)
    assert arrived and W.at(r0.pos, 4.0, 0.0)
    again = w.robots[1] if other_leaves else r0
    rid = 1 if other_leaves else 0
    again.pos = (4.0, 0.0)
    again.pos, _ = traffic.drive(w, rid, goal, 0.25, stop=0.0)
    st = W.stats(w)
    assert st.one_lane
    if other_leaves:
        assert W.at(again.pos, 4.0, 0.0) and (st.aisle_wait_s, st.n_aisle_waits) == (0.5, 1)
        M.tick_all(w, [(1, goal)], 0.25)
        st = W.stats(w)
        assert (st.aisle_wait_s, st.n_aisle_waits) == (0.5, 1)
    else:
        assert (st.aisle_wait_s, st.n_aisle_waits) == (0.0, 0)
    assert W.at(again.pos, 4.0, 0.25) and st.max_in_segment == 1


# ===== (l4)(l6) 枕地の上を通る台は、通路の中の台に数えない =====
def test_l4_l6_vehicle_passing_on_the_headland_is_not_in_the_aisle() -> None:
    """標準 κ3・畝間 2.5 m（すれ違えない）・2 台。台 0 は入口 (5, 0) から通路 2 の (5, 10) へ、台 1 は拠点 (0, 0)
    から枕地の上を (10, 0) へ走る（どちらも 1 tick に 0.5 m）。台 1 は、10 tick 目に入口の点 (5, 0) を通るが、通路へは
    入らない。いる通路は、通った道で持つ（(l6)）ので、枕地の上の台は、通路 2 の中の台ではない。枕地の上では、
    台どうしの位置を見ない（(l4)）。
    - 台 0: n tick 目に (5, 0.5 n)。台 1: n tick 目に (0.5 n, 0)。どちらも止まらない（20 tick）。
    - 入口で待った秒 0・回数 0。ほかの台のために待った秒 0。同じ通路にいた台数の最大は 1。
    古いコードの写し（fc が回した）: 通る。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 2)
    r0, r1 = w.robots
    r0.pos = (5.0, 0.0)
    for n in range(1, 21):
        M.tick_all(w, [(0, (5.0, 10.0)), (1, (10.0, 0.0))], 0.5)
        assert W.at(r0.pos, 5.0, 0.5 * n), n
        assert W.at(r1.pos, 0.5 * n, 0.0), n
    st = W.stats(w)
    assert st.one_lane and (st.aisle_wait_s, st.n_aisle_waits) == (0.0, 0)
    assert (st.vehicle_wait_s, st.n_vehicle_waits, st.max_in_segment) == (0.0, 0, 1)


# ===== (h2) 人が動かずに 0.5 m 取れるなら、そのまま通る =====
@pytest.mark.parametrize(("size", "training", "cx", "face", "need"), [
    (M.W038, "vsp_r20", 4.0, 3.2, 1.93),       # 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0
    (M.W038, "vsp_r25", 5.0, 3.95, 1.93),      # 1.93 ≤ 2.5
    (W060, "vsp_r25", 5.0, 3.95, 2.15),        # 1.25 + 0.60 + 0.3 = 2.15 ≤ 2.5
])
def test_h2_vehicle_passes_a_picker_who_does_not_move(
        size: tuple[float, float], training: str, cx: float, face: float, need: float) -> None:
    """片側に摘む人 1 人（外側の端 0.75 → 要る幅 1.25）。1.25 + w + 0.3 が畝間以下なら、人は動かず、台は止まらない。
    人 1 が面 (face, 10) で摘み続ける（100 kg）。台 0 が、入口 (cx, 0) から (cx, 30) へ走る（1 tick に 0.25 m）。
    - 台: n tick 目に y = 0.25 n（80 tick 目に 20.0。人の横 y = 10 を、止まらずに通り過ぎる）。
    - 人: 位置は変わらない。よけた回数 0・「よける」の秒 0。80 tick = 40 s 摘み続けるので、房の残りは
      100 − 40 × 70 ÷ 3600 = 100 − 0.777778 = 99.222222 kg（手が止まれば、これより多く残る）。
    - 人・箱で待った秒 0、ほかの台で待った秒 0、0.5 m 取れずに通った数 0。
    古いコードの写し（fc が回した）: 通る。"""
    assert need == pytest.approx(1.25 + size[0] + 0.3)
    phys = W.phys_fix(1, size)
    w = M.free_world(phys, training, 1)
    r, p = w.robots[0], w.pickers[1]
    W.place(w, 1, (face, 10.0))
    r.pos = (cx, 0.0)
    for n in range(1, 81):
        W.tick_with(w, phys, [1], n, target=(cx, 30.0), step=0.25, stop=0.0)
        assert W.at(r.pos, cx, 0.25 * n), n
        assert W.at(p.pos, face, 10.0), n
    st = W.stats(w)
    assert (st.n_yield, st.yield_per_picker_s) == (0, 0.0)
    assert p.phase_s[P.YIELD] == 0.0 and p.phase is P.PICKING
    assert p.pick_left == pytest.approx(100.0 - 40.0 * 70.0 / 3600.0, abs=1e-6)
    assert (st.person_wait_s, st.vehicle_wait_s, st.n_forced, st.n_step_back) == (0.0, 0.0, 0, 0)


# ===== (h8) 渡る通路: 同じ早さの時と、選び直さない所 =====
def _cross_world() -> tuple[World, object]:
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 1)
    return w, w.robots[0]


def test_h8_same_time_and_same_distance_takes_the_lower_numbered_aisle() -> None:
    """標準 κ3・畝間 2.5 m・1 台。枕地の (3.75, 0) から、反対の枕地の (3.75, 40) へ。人も箱もいない。
    通路 1（x = 2.5）: 枕地 1.25 + 1.25 = 2.5 m。通路 2（x = 5.0）: 1.25 + 1.25 = 2.5 m。同じ早さで、今いる所からの
    近さも同じ（1.25 m）→ 番号の若い通路 1（x = 2.5）。1 tick に 0.25 m。
    - 5 tick 目に (2.5, 0)、6 tick 目に (2.5, 0.25)、10 tick 目に (2.5, 1.25)。
    古いコードの写し（fc が回した）: 通る。"""
    w, r = _cross_world()
    r.pos = (3.75, 0.0)
    for n in range(1, 11):
        M.tick_all(w, [(0, (3.75, 40.0))], 0.25)
        assert W.at(r.pos, *((3.75 - 0.25 * n, 0.0) if n <= 5 else (2.5, 0.25 * (n - 5)))), n


def test_h8_same_time_takes_the_aisle_nearer_to_where_it_is() -> None:
    """同じ世界。枕地の (4.0, 0) から、反対の枕地の (3.5, 40) へ。
    通路 1（x = 2.5）: 1.5 + 1.0 = 2.5 m。通路 2（x = 5.0）: 1.0 + 1.5 = 2.5 m。同じ早さ → 今いる所に近い通路 2
    （1.0 m < 1.5 m）。1 tick に 0.25 m。
    - 4 tick 目に (5.0, 0)、5 tick 目に (5.0, 0.25)、10 tick 目に (5.0, 1.5)。
    古いコードの写し（fc が回した）: 通る。"""
    w, r = _cross_world()
    r.pos = (4.0, 0.0)
    for n in range(1, 11):
        M.tick_all(w, [(0, (3.5, 40.0))], 0.25)
        assert W.at(r.pos, *((4.0 + 0.25 * n, 0.0) if n <= 4 else (5.0, 0.25 * (n - 4)))), n


def test_h8_keeps_the_chosen_aisle_while_it_is_passable_and_empty() -> None:
    """同じ世界。枕地の (3.75, 0) から (3.75, 40) へ。初めは通路 1（x = 2.5。上のテストと同じ）を選んで、枕地を
    走る。2 tick 目の後（台は (3.25, 0)）に、通路 1 の y = 20 の両面 (1.45, 20)・(3.55, 20) に、摘み続ける 2 人を置く
    （2 人の間は 0.9 + 1.192 + 0.9 = 2.992 > 2.5 で通れないが、1 人に道を空けてもらえば通れる = 失う見込みは有限）。
    見込みだけなら、通路 2 の方が早くなる: 通路 2 は枕地 (1.75 + 1.25) ÷ 0.5 = 6.0 s・失う時間 0。通路 1 は枕地
    (0.75 + 1.25) ÷ 0.5 = 4.0 s + 失う時間（人が歩いて戻るだけで 2 × 2.178 ÷ 0.79 = 5.5 s > 2.0 s）。
    それでも、行き先が同じで、選んだ通路が通れて空いている（失う見込みが有限・すれ違えない台が中にいない）間は、
    変えない（(h8)）。
    - 3〜5 tick 目も通路 1 へ走る: n tick 目に (3.75 − 0.25 n, 0)。6〜10 tick 目は x = 2.5 のまま（入口で待つか、
      入るかは、ここでは決めない）。x が 3.25 より大きくなる事は無い。
    古いコードの写し（fc が回した）: 落ちる。3 tick 目に (3.5, 0) へ戻る（通路 2 の側へ向きを変えた）。「通れて
    空いている = 失う見込みが有限で、すれ違えない台が中にいない」は 2026-12-22 の起点の決めで、古いコードの後に
    決まった要件。場面の置き方の誤りではない（2 人の間は、1 人に頼めば通れるので、失う見込みは有限）。"""
    w, r = _cross_world()
    r.pos = (3.75, 0.0)
    for n in range(1, 11):
        if n == 3:
            W.place(w, 1, (1.45, 20.0))
            W.place(w, 2, (3.55, 20.0))
        M.tick_all(w, [(0, (3.75, 40.0))], 0.25)
        if n <= 5:
            assert W.at(r.pos, 3.75 - 0.25 * n, 0.0), n
        else:
            assert r.pos[0] == pytest.approx(2.5, abs=1e-6) and r.pos[1] >= 0.0, n


def test_h8_chooses_again_when_the_chosen_aisle_cannot_be_passed() -> None:
    """同じ世界。2 tick 目の後（台は (3.25, 0)）に、通路 1 の y = 20 の両面に、箱を置く。箱だけで通れない
    （0.864 + 1.192 + 0.864 = 2.92 > 2.5。頼む相手がいないので、失う見込みは ∞）→ 選んだ通路は「通れて空いて
    いる」でなくなり、選び直す。通路 2（x = 5.0）: 枕地 1.75 + 1.25 = 3.0 m・失う時間 0 が、いちばん早い。
    - 3〜9 tick 目に枕地を戻る: n tick 目に (3.25 + 0.25 (n − 2), 0)。9 tick 目に (5.0, 0)、10 tick 目に (5.0, 0.25)、
      14 tick 目に (5.0, 1.25)。
    古いコードの写し（fc が回した）: 通る。"""
    w, r = _cross_world()
    r.pos = (3.75, 0.0)
    for n in range(1, 15):
        if n == 3:
            w.ground.append(W.crate(0, (1.45, 20.0)))
            w.ground.append(W.crate(1, (3.55, 20.0)))
        M.tick_all(w, [(0, (3.75, 40.0))], 0.25)
        if n <= 2:
            assert W.at(r.pos, 3.75 - 0.25 * n, 0.0), n
        elif n <= 9:
            assert W.at(r.pos, 3.25 + 0.25 * (n - 2), 0.0), n
        else:
            assert W.at(r.pos, 5.0, 0.25 * (n - 9)), n


# ===== (h10) ちょうど着くように入る: 最後の端数の箱・早く着ける入口 =====
def _early(w: World, pos: Coordinate, goal: Coordinate) -> None:
    """台 0 を、枕地の pos に置き、人 0 の見込んだ場所 goal へ、満杯前に出た台にする。"""
    r = w.robots[0]
    r.pos, r.phase, r.serving, r.goal = pos, R.TO_PICKUP, 0, goal


@pytest.mark.parametrize(("left_s", "enters"), [(30.0, False), (25.0, True)])
def test_h10_last_partial_crate_is_timed_by_the_bunches_left(left_s: float, enters: bool) -> None:
    """標準 κ3・畝間 2.0 m。相手は通路の中 (3.2, 14) で摘んでいて、見込んだ場所も (3.2, 14)。台は入口 (4, 0)。
    入口から見込んだ場所の手前まで: 14 + 0.8 − 2.0 = 12.8 m ÷ 0.5 = 25.6 s（場面は test_req19 と同じ）。
    違うのは、空いている畝がもう無く（どの単位も取得済み）、相手の残りの房が、今摘んでいる 1 房だけで、箱の残り
    （箱は空 = 20 kg = 1,028.6 s 分）より少ない事。相手は、満杯にならずに待ち始める（最後の端数の箱）ので、
    満杯になるまでの見込みは「残りの房を摘み終えるまで」= 房の残り ÷ 摘む速さ（(h10)）。
    - 房の残り 70 ÷ 3600 × 30 kg（30 s > 25.6 s）: まだ入らない。(4, 0) のまま。
    - 房の残り 70 ÷ 3600 × 25 kg（25 s ≤ 25.6 s）: 入る。1 tick に 0.25 m → (4, 0.25)。
      （箱の残り ÷ 摘む速さ = 1,028.6 s で見込むと、入らない。）
    古いコードの写し（fc が回した）: 通る。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, p = w.robots[0], w.pickers[0]
    W.place(w, 0, (3.2, 14.0), kg=W.RATE * left_s)
    p.crate_kg = 0.0
    w.board.taken[:] = [True] * len(w.board.taken)
    _early(w, (4.0, 0.0), (3.2, 14.0))
    traffic.begin_tick(w, 0.5)
    agents._pickup(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.25 if enters else 0.0)
    assert W.stats(w).person_wait_s == 0.0


@pytest.mark.parametrize(("pair_left_s", "x_after"), [(None, 5.0), (60.0, 5.0), (5142.0, 4.75)])
def test_h10_waits_at_the_entrance_that_costs_less(pair_left_s: float | None, x_after: float) -> None:
    """標準 κ3・畝間 2.5 m。相手は通路 2 の (3.95, 30) で摘んでいて、見込んだ場所も (3.95, 30)。満杯になるまで
    200 s（箱の残り 70 ÷ 3600 × 200 kg）。台は、手前の入口 (5, 0)。待つ入口は、(h5) と同じ見込みで比べる:
    見込み = max(満杯までの見込み, 道のり ÷ 速さ + 台が失う時間) + 人が失う時間 × 重み（(h10)）。
    - 手前から入る道: 30 + 1.05 − 2.0 = 29.05 m ÷ 0.5 = 58.1 s。
    - 奥から入る道: 枕地 2.5 + ほかの通路 40 + 枕地 2.5 + (40 − 30) + 1.05 − 2.0 = 54.05 m ÷ 0.5 = 108.1 s。
      失う時間は無いので、見込みは max(200, 108.1) = 200。
    手前の側の y = 10 の両面に、摘んでいる 2 人を置く（2 人の間は 0.9 + 1.192 + 0.9 = 2.992 > 2.5 で通れない）。
    2 人とも、今の房（残り pair_left_s 秒分）を摘み終えたら、担当の房は無い。(h5) は、通れない所ごとに「待つ」
    （(h9): 人だけで通れない組は、人が道の範囲から出るまで。担当の房を摘み終えた人は、摘み終えた時 =
    pair_left_s。台が失うのは max(0, pair_left_s − そこへ着くまでの走る時間)。着くまでは、2 人の手前で
    止まる所の取り方で (10 − 1.064) ÷ 0.5 = 17.9 s から 10 ÷ 0.5 = 20 s の間。人が失う時間は 0）と
    「道を空けてもらう」（人が歩く 2.178 ÷ 0.79 = 2.757 s と、戻る 2.757 s だけで
    人が 5.5 s を失う）の小さい方を取る。
    - pair_left_s = None（2 人はいない）: 手前 max(200, 58.1) = 200、奥 200。同じ → 土台の道の手前の入口で待つ
      （58.1 s < 200 s なので、まだ入らない）。(5, 0) のまま。
    - pair_left_s = 60: 台が失うのは 60 − 17.9 = 42.1 s 以下。待つ = max(200, 58.1 + 42.1) = 200（失う時間が
      141.9 s 以下 = pair_left_s が 141.9 + 17.9 = 159.8 s 以下なら、200 のまま）。奥と同じ → 手前の入口で
      待つ。(5, 0) のまま。
    - pair_left_s = 5,142: 台が失うのは 5,142 − 20 = 5,122 s 以上。待つ = max(200, 58.1 + 5,122) > 5,000。道を空けてもらう = max(200, …) +
      5.5 以上 > 200。どちらも奥の 200 より大きい → 奥の入口で待つために、枕地を走り出す。渡る通路は、x = 2.5 と
      7.5 が同じ早さ・同じ近さなので、番号の若い x = 2.5（(h8)）。1 tick に 0.25 m → (4.75, 0)。
    古いコードの写し（fc が回した）: None と 5,142 の組は通る。60 の組は落ちる（期待 (5.0, 0)・出た値 (4.75, 0) =
    60 s の組でも奥へ走り出す）。場面の置き方・見る tick のずれではない（台は初めから入口にいて、見るのは 1 tick 目
    だけ）。手前 200・奥 200 の同じ見込みで、土台の道で待つのは、(h10) の「台の時間は、満杯までは数えない」（max の
    形）と「同じなら (h5) の順」（2026-12-22 のユーザー判断）から出る動きで、古いコードの後に決まった要件。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    r, p = w.robots[0], w.pickers[0]
    W.place(w, 0, (3.95, 30.0))
    p.crate_kg = w.box_kg - W.RATE * 200.0
    if pair_left_s is not None:
        W.place(w, 1, (3.95, 10.0), kg=W.RATE * pair_left_s)
        W.place(w, 2, (6.05, 10.0), kg=W.RATE * pair_left_s)
    _early(w, (5.0, 0.0), (3.95, 30.0))
    traffic.begin_tick(w, 0.5)
    agents._pickup(w, 0, phys, 0.5)
    assert W.at(r.pos, x_after, 0.0)


def test_h10_forecast_reads_a_person_who_made_way_at_the_place_before_the_walk() -> None:
    """幅 1.32 m・畝間 2.0 m（人 1 人の横も通れない。場面は test_req06_07 と同じ）。相手 0 は (3.2, 10) でロボットを
    待つ。向かいの人 1 は、面 4.8 の房（y = 10.0・10.5・11.0。1 房 100 kg）の先頭 (4.8, 10) で摘んでいる。箱の空きは
    1.0 kg（今の房の残り約 99.5 kg より少ない → 今の房の中で満杯になる）。台 0 が、拠点から相手 0 へ走り、人 1 に
    道を空けてもらう（人 1 は、台の止まる所の先へ歩く）。
    満杯の見込みは、道を空けて歩いた人を、歩く前の位置で見込む（(h10) の配車の側）。今の房の中で満杯になるなら、
    満杯の場所は、今いる場所 = 歩く前の位置 (4.8, 10.0)。人 1 が歩いて y が 10.0 でなくなった tick に、見込みの場所は
    (4.8, 10.0) のまま（歩いた先の位置ではない）。秒は、ここでは見ない（文から 1 通りに決まらない。4e の決め）。
    人 1 が歩き出す tick は決めない（60 tick 目までに歩く事だけを見る。25 s で摘むのは 0.486 kg で、箱は満杯前）。
    古いコードの写し（fc が回した）: 通る。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.place(w, 0, (3.2, 10.0), phase=P.WAITING)
    w.pickers[0].crate_kg = 20.0
    W.walker(w, 1, 4.8, [10.0, 10.5, 11.0], 100.0, w.box_kg - 1.0)
    v = w.pickers[1]
    walked = 0
    for n in range(1, 61):
        W.tick_with(w, phys, [1], n)
        if abs(v.pos[1] - 10.0) > 1e-6:
            walked = n
            break
    assert walked > 0 and v.crate_kg < w.box_kg
    f = predict.forecast(w, phys, 1, W.RATE)
    assert f.place == pytest.approx((4.8, 10.0), abs=1e-6)


# ===== (h11) 人・箱の横に並ぶ台 =====
@pytest.mark.parametrize("parked", [False, True])
def test_h11_picker_yields_only_when_two_vehicles_are_beside_them(parked: bool) -> None:
    """w038・畝間 2.5 m（すれ違える: 1.86 ≤ 2.5）。人 1 が面 (3.95, 10) で摘み続ける。台 0 が、入口 (5, 0) から
    (5, 30) へ走る（1 tick に 0.25 m）。
    parked = False（台は 1 台）: 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.5。人は動かず、台は止まらない。よけた回数 0。
    parked = True（台 1 が、人の真横 (5, 10) に止まっている）: 人は、台 1 の横の範囲（10 ± 0.765）にも入っている
      ので、台 0 が人の横を通る時は、台 1 の分（0.38 + 0.5）を足す（(h11)(w7)）。人が動かないと 1.25 + 0.38 + 0.88
      + 0.3 = 2.81 > 2.5、人が寄れば 0.9 + 0.38 + 0.88 + 0.3 = 2.46 ≤ 2.5 → 通る。その組の人がよける（(h3)）。
      - 人が台 0 の横の範囲に入るのは、中心が 10 − 0.765 = 9.235 以上の時: 37 tick 目（9.25）。よけた回数 1。
      - 人の「よける」の秒は 5.0 s（1 台が横を通る間に 1 回）。
    どちらも: 台 0 は n tick 目に y = 0.25 n（80 tick 目に 20.0）。ほかの台で待った秒 0・0.5 m 取れずに通った数 0。
    古いコードの写し（fc が回した）: 通る。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r25", 2)
    if parked:
        W.enter(w, 1, (5.0, 10.0))
    r, p = w.robots[0], w.pickers[1]
    W.place(w, 1, (3.95, 10.0))
    r.pos = (5.0, 0.0)
    for n in range(1, 81):
        W.tick_with(w, phys, [1], n, target=(5.0, 30.0), step=0.25, stop=0.0)
        assert W.at(r.pos, 5.0, 0.25 * n), n
        assert W.stats(w).n_yield == (1 if parked and n >= 37 else 0), n
    st = W.stats(w)
    assert p.phase_s[P.YIELD] == pytest.approx(5.0 if parked else 0.0)
    assert (st.vehicle_wait_s, st.n_vehicle_waits, st.person_wait_s, st.n_forced) == (0.0, 0, 0.0, 0)
    assert W.at(p.pos, 3.95, 10.0)


def test_h11_vehicle_on_the_headland_is_not_counted_beside_a_picker() -> None:
    """w038・畝間 2.0 m（すれ違える: 1.86 ≤ 2.0）・2 台。人 1 が、入口のすぐ中の面 (3.2, 0.5) で摘み続ける。
    台 1 は、入口の枕地の上 (4, 0) にいる（動かない）。人は、台 1 の中心から 0.5 m で、横の範囲 0.765 m の中だが、
    枕地の上の台（入口で待つ台も）は、並ぶ台に数えない（(h11)）。
    台 0 が、同じ入口 (4, 0) から (4, 30) へ走る（1 tick に 0.25 m。枕地の上では、台どうしの位置を見ない）。
    - 台 1 を数えなければ 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0: 人は動かず、台 0 は止まらない。n tick 目に y = 0.25 n。
      （数えると、人が寄っても 0.9 + 0.38 + 0.88 + 0.3 = 2.46 > 2.0 で、台 0 は入口で待つ事になる。）
    - よけた回数 0、ほかの台で待った秒 0、入口で待った秒 0、0.5 m 取れずに通った数 0。
    古いコードの写し（fc が回した）: 通る。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r20", 2)
    r0, r1 = w.robots
    W.place(w, 1, (3.2, 0.5))
    r0.pos, r1.pos = (4.0, 0.0), (4.0, 0.0)
    for n in range(1, 41):
        W.tick_with(w, phys, [1], n, target=(4.0, 30.0), step=0.25, stop=0.0)
        assert W.at(r0.pos, 4.0, 0.25 * n), n
    st = W.stats(w)
    assert (st.n_yield, st.vehicle_wait_s, st.aisle_wait_s, st.n_forced) == (0, 0.0, 0.0, 0)
    assert w.pickers[1].phase_s[P.YIELD] == 0.0 and W.at(r1.pos, 4.0, 0.0)
