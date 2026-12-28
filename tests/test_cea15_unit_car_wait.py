"""car_wait（(h15)(h13)）のテスト。期待値は手計算（docstring に式と数字）。

機体（§3 の表）: w038 = 全幅 0.38・全長 0.53・横の範囲 0.765、w060 = 0.60・0.89・0.945。
side 0.3、人・箱から 0.5、2 台の間 0.5、走る速さ 0.5 m/s。人の外側の端: 摘む 0.75・寄る 0.40。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est.car_wait import (INF, Hold, blocked_action, clear_time, detour_better,
                      detour_extra, find_ring, late_on_arrival, leave_time, live_holds,
                      ring_yielder, yields_now)

SIDE, GAP, PASS = 0.3, 0.5, 0.5
SPEED = 0.5
B038, B060 = 0.765, 0.945


# ===== leave_time =====
def test_leave_running() -> None:
    """走っている台は最後の項だけ: 2 × 0.765 ÷ 0.5 = 3.06。w060 は 2 × 0.945 ÷ 0.5 = 3.78。"""
    assert leave_time(0.0, 0.0, False, B038, SPEED) == pytest.approx(3.06)
    assert leave_time(0.0, 0.0, False, B060, SPEED) == pytest.approx(3.78)


def test_leave_handling() -> None:
    """荷役の残り 6 s: 6 + 3.06 = 9.06。"""
    assert leave_time(6.0, 0.0, False, B038, SPEED) == pytest.approx(9.06)


def test_leave_held() -> None:
    """荷役の残り 6 s、止まった時の見込み 12.5 s: 6 + 12.5 + 3.06 = 21.56。"""
    assert leave_time(6.0, 12.5, False, B038, SPEED) == pytest.approx(21.56)


def test_leave_decided_to_go() -> None:
    """出ると決めた台は、止まった時の見込みを 0 にする: 6 + 0 + 3.06 = 9.06。荷役なしなら 3.06。"""
    assert leave_time(6.0, 12.5, True, B038, SPEED) == pytest.approx(9.06)
    assert leave_time(0.0, INF, True, B038, SPEED) == pytest.approx(3.06)


def test_leave_held_forever() -> None:
    """止まった時の見込みが ∞（待っても解けない相手）なら ∞。"""
    assert math.isinf(leave_time(0.0, INF, False, B038, SPEED))


# ===== clear_time =====
def test_clear_three_cars_no_people() -> None:
    """w038・畝間 2.0・人も箱も無い。止めている台 2 台（離れる見込み 9.06・3.06）。

    2 台残る: 0.3 + 0.38 + 2 × (0.38 + 0.5) + 0.3 = 2.74 > 2.0。1 台残る: 0.3 + 0.38 + 0.88 + 0.3
    = 1.86 ≤ 2.0。早い方（3.06）がいなくなった時に通れる → 3.06。
    """
    assert clear_time(0.38, [(9.06, 0.38), (3.06, 0.38)], None, None, 2.0, SIDE, GAP,
                      PASS) == pytest.approx(3.06)


def test_clear_already_fits() -> None:
    """w038・畝間 2.0・相手なし・止めている台 1 台: 1.86 ≤ 2.0 でもう通れる → 0。"""
    assert clear_time(0.38, [(9.06, 0.38)], None, None, 2.0, SIDE, GAP, PASS) == 0.0


def test_clear_beside_picker() -> None:
    """w038・畝間 2.0・片側に摘む人（端 0.75 → 要る幅 1.25）。台 1 台が横に並ぶ。

    並ぶ: 1.25 + 0.38 + 0.88 + 0.3 = 2.81 > 2.0。いなくなる: 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0 → 9.06。
    """
    assert clear_time(0.38, [(9.06, 0.38)], 0.75, None, 2.0, SIDE, GAP,
                      PASS) == pytest.approx(9.06)


def test_clear_two_must_go() -> None:
    """w060・畝間 2.5・両側に寄った人（端 0.40 → 要る幅 0.9 ずつ）。台 2 台（5.0・8.0）。

    2 台: 0.9 + 0.6 + 2 × 1.1 + 0.9 = 4.6。1 台: 3.5 > 2.5。0 台: 2.4 ≤ 2.5 → 2 台めの 8.0。
    """
    assert clear_time(0.60, [(8.0, 0.60), (5.0, 0.60)], 0.40, 0.40, 2.5, SIDE, GAP,
                      PASS) == pytest.approx(8.0)


def test_clear_never_because_of_person() -> None:
    """w132・畝間 2.5・片側に寄った人: 台がいなくなっても 0.9 + 1.32 + 0.3 = 2.52 > 2.5 で、人のために通れない。
    (h15) は「止めている台が離れるまでの見込み」で、人の分は (h5)(h6)(h9) が別に数える（判断と采配の決め
    2026-12-23）→ いちばん遅い台の離れる見込み 3.0（前は ∞ で、道を空けてもらう道まで消していた）。
    止めている台が無い時（並びが空）は、今までどおり ∞。"""
    assert clear_time(1.32, [(3.0, 1.32)], 0.40, None, 2.5, SIDE, GAP, PASS) == pytest.approx(3.0)
    assert math.isinf(clear_time(1.32, [], 0.40, None, 2.5, SIDE, GAP, PASS))


def test_clear_infinite_blocker() -> None:
    """離れる見込みが ∞ の台 1 台と 3.06 の台 1 台（w038・2.0・相手なし）: 早い 1 台で通れる → 3.06。
    w038・2.0・片側に摘む人なら、2 台ともいなくならないと通れない → ∞。"""
    bl = [(INF, 0.38), (3.06, 0.38)]
    assert clear_time(0.38, bl, None, None, 2.0, SIDE, GAP, PASS) == pytest.approx(3.06)
    assert math.isinf(clear_time(0.38, bl, 0.75, None, 2.0, SIDE, GAP, PASS))


# ===== detour_extra・detour_better =====
def test_detour_extra() -> None:
    """反対へ出る道の候補 130.0・141.5、今の道 100.0: min = 130.0、130.0 − 100.0 = 30.0。"""
    assert detour_extra([141.5, 130.0], 100.0) == pytest.approx(30.0)


def test_detour_extra_none() -> None:
    """候補が無ければ ∞。"""
    assert math.isinf(detour_extra([], 100.0))


def test_detour_better() -> None:
    """見込み 31 > 余分 30 → 回る。30 = 30 → 待つ。29 < 30 → 待つ。"""
    assert detour_better(31.0, 30.0)
    assert not detour_better(30.0, 30.0)
    assert not detour_better(29.0, 30.0)


def test_detour_better_rounding() -> None:
    """1e-6 s に丸めて比べる: 30.0000004 と 30.0 は同じ → 待つ。30.000002 は長い → 回る。"""
    assert not detour_better(30.0000004, 30.0)
    assert detour_better(30.000002, 30.0)


def test_detour_better_inf() -> None:
    """見込み ∞・余分 30 → 回る。見込み 30・余分 ∞ → 待つ。どちらも ∞ → 待つ。"""
    assert detour_better(INF, 30.0)
    assert not detour_better(30.0, INF)
    assert not detour_better(INF, INF)


# ===== 通路に入る前 =====
def test_late_on_arrival() -> None:
    """通れるまで 21.56 s、いちばん近い台まで 6.0 m: 6.0 ÷ 0.5 = 12.0、21.56 − 12.0 = 9.56。"""
    assert late_on_arrival(21.56, 6.0, SPEED) == pytest.approx(9.56)


def test_late_on_arrival_zero() -> None:
    """通れるまで 3.06 s、台まで 6.0 m（12.0 s）: 着く前に通れる → 0。ちょうど（6.0 s・3.0 m）も 0。"""
    assert late_on_arrival(3.06, 6.0, SPEED) == 0.0
    assert late_on_arrival(6.0, 3.0, SPEED) == 0.0


# ===== 輪 =====
def test_live_holds() -> None:
    """tick 20・自分は台 2。台 1（小さい番号）は seen = 20 だけ、台 3（大きい番号）は 19 も使う。

    台 1: seen 19 → 消す。台 2（自分）: seen 20 → 残す。台 3: seen 19 → 残す。台 4: seen 18 → 消す。
    台 5: seen 20 でも入口で待つ台 → 消す。
    """
    holds = {
        1: Hold(10, 19, (2,), True),
        2: Hold(12, 20, (3,), True),
        3: Hold(11, 19, (2,), True),
        4: Hold(9, 18, (2,), True),
        5: Hold(15, 20, (2,), False),
    }
    assert sorted(live_holds(2, 20, holds)) == [2, 3]
    holds[1] = Hold(10, 20, (2,), True)
    assert sorted(live_holds(2, 20, holds)) == [1, 2, 3]


def test_live_holds_self_stale() -> None:
    """自分の覚えも、この tick の物だけ（seen 19 → 消す）。"""
    assert live_holds(2, 20, {2: Hold(12, 19, (3,), True)}) == {}


def test_ring_two() -> None:
    """台 1 は台 2 を待ち、台 2 は台 1 を待つ → 輪 (1, 2)。どちらから見ても同じ。"""
    by = {1: (2,), 2: (1,)}
    assert find_ring(1, by) == (1, 2)
    assert find_ring(2, by) == (1, 2)


def test_ring_three() -> None:
    """1 → 2 → 3 → 1 → 輪 (1, 2, 3)。"""
    assert find_ring(3, {1: (2,), 2: (3,), 3: (1,)}) == (1, 2, 3)


def test_chain_is_not_ring() -> None:
    """台 1 は台 2 を待ち、台 2 は荷役の途中の台 3 を待つ（台 3 は止められていない＝ by に無い）→ ()。"""
    assert find_ring(1, {1: (2,), 2: (3,)}) == ()
    assert find_ring(2, {1: (2,), 2: (3,)}) == ()


def test_ring_not_through_me() -> None:
    """1 → 2 → 3 → 2。台 1 は輪の外（自分に戻らない）→ ()。台 2・3 は輪 (2, 3)。"""
    by = {1: (2,), 2: (3,), 3: (2,)}
    assert find_ring(1, by) == ()
    assert find_ring(2, by) == (2, 3)


def test_ring_me_not_held() -> None:
    """自分が、ほかの台のために止まっていない（by に無い）→ ()。"""
    assert find_ring(4, {1: (2,), 2: (1,)}) == ()


def test_ring_two_blockers() -> None:
    """台 1 は台 2・3 に止められ、台 2 は台 1 を待ち、台 3 は台 4 を待つ（台 4 は by に無い）。

    台 1 からたどれるのは 2・3。自分へ戻れるのは 2 だけ → (1, 2)。台 3 は輪でない → ()。
    """
    by = {1: (2, 3), 2: (1,), 3: (4,)}
    assert find_ring(1, by) == (1, 2)
    assert find_ring(3, by) == ()


def test_yielder_latest() -> None:
    """止まり始め: 台 1 = tick 10、台 2 = tick 12 → 後から止まった台 2 が空ける。"""
    assert ring_yielder((1, 2), {1: 10, 2: 12}, ()) == 2
    assert ring_yielder((1, 2), {1: 12, 2: 10}, ()) == 1


def test_yielder_tie_bigger_number() -> None:
    """同じ tick 12 → 番号の大きい台 3。"""
    assert ring_yielder((1, 2, 3), {1: 12, 2: 10, 3: 12}, ()) == 3


def test_yielder_skips_retreating() -> None:
    """台 2（tick 12）が後退の途中 → 残りの台 1（tick 10）。みな後退の途中 → None。"""
    assert ring_yielder((1, 2), {1: 10, 2: 12}, {2}) == 1
    assert ring_yielder((1, 2), {1: 10, 2: 12}, {1, 2}) is None


def test_yields_now() -> None:
    """輪 (1, 2)、止まり始め 10・12。台 2 が空ける番 → 台 2 は True、台 1 は False。"""
    since = {1: 10, 2: 12}
    assert yields_now(2, (1, 2), since, (), ())
    assert not yields_now(1, (1, 2), since, (), ())


def test_yields_now_other_decided_first() -> None:
    """同じ tick に台 1 が先に空けると決めた（後退を始めた）。台 2 は、残りの中では番でも、待つ。

    台 1 が後退中になると、候補は台 2 だけ（ring_yielder = 2）だが、decided_this_tick に台 1 → False。
    """
    since = {1: 12, 2: 10}
    assert yields_now(1, (1, 2), since, (), ())
    assert ring_yielder((1, 2), since, {1}) == 2
    assert not yields_now(2, (1, 2), since, {1}, {1})


# ===== まとめ =====
def test_blocked_action_plain() -> None:
    """輪でない: 見込み 31 > 余分 30 → retreat。30 = 30 → wait。回る道なし（余分 ∞）→ wait。"""
    assert blocked_action(False, False, False, 31.0, 30.0) == "retreat"
    assert blocked_action(False, False, False, 30.0, 30.0) == "wait"
    assert blocked_action(False, False, False, INF, INF) == "wait"


def test_blocked_action_ring() -> None:
    """輪: 空ける番なら、見込みによらず retreat（見込み 0・余分 30 でも）。番でなければ wait（∞ でも）。"""
    assert blocked_action(False, True, True, 0.0, 30.0) == "retreat"
    assert blocked_action(False, True, False, INF, 30.0) == "wait"


def test_blocked_action_retreating() -> None:
    """後退の途中の台は、新しく後退を始めない: 輪の番でも、見込みが長くても wait。"""
    assert blocked_action(True, True, True, INF, 0.0) == "wait"
    assert blocked_action(True, False, False, INF, 0.0) == "wait"


# ===== 起点の決め 4 つ（2026-12-22）に 1 件ずつ =====
def test_decision1_band_and_speed_of_blocker() -> None:
    """① 横の範囲と速さは、止めている台（離れていく側）の値。台ごとに違ってよい。

    待つ台が w038 でも、止めている台が w060（横の範囲 0.945）・速さ 0.5 なら 2 × 0.945 ÷ 0.5 = 3.78。
    止めている台が w038（0.765）・速さ 1.0 なら 2 × 0.765 ÷ 1.0 = 1.53。
    この 2 台に止められた w038（畝間 2.0・相手なし）: 2 台残る 0.3 + 0.38 + 1.1 + 0.88 + 0.3 = 2.96、
    早い w038 がいなくなっても w060 が残り 0.3 + 0.38 + 1.1 + 0.3 = 2.08 > 2.0 → 2 台めの 3.78。
    """
    a = leave_time(0.0, 0.0, False, B060, 0.5)
    b = leave_time(0.0, 0.0, False, B038, 1.0)
    assert a == pytest.approx(3.78)
    assert b == pytest.approx(1.53)
    assert clear_time(0.38, [(a, 0.60), (b, 0.38)], None, None, 2.0, SIDE, GAP,
                      PASS) == pytest.approx(3.78)


def test_decision2_ring_is_all_cars_reachable_both_ways() -> None:
    """② 輪 = 自分からたどれて、自分へ戻れる台の全部。空けるのは、その中の、後から止まった台。

    台 1 は台 2・3 に止められ、台 2 → 台 1、台 3 → 台 1、台 4 → 台 1（台 4 は、だれも止めていない）。
    台 1 からたどれるのは 2・3。どちらも台 1 へ戻る → 輪 (1, 2, 3)。台 4 は、台 1 からたどれない →
    台 4 から見ると、1 → 2・3 → 1 で、自分に戻らない → ()。
    止まり始め 1: 10、2: 14、3: 14 → 同じ tick 14 の、番号の大きい台 3。台 3 が後退の途中なら台 2。
    """
    by = {1: (2, 3), 2: (1,), 3: (1,), 4: (1,)}
    assert find_ring(1, by) == (1, 2, 3)
    assert find_ring(3, by) == (1, 2, 3)
    assert find_ring(4, by) == ()
    since = {1: 10, 2: 14, 3: 14, 4: 20}
    assert ring_yielder((1, 2, 3), since, ()) == 3
    assert ring_yielder((1, 2, 3), since, {3}) == 2


def test_decision3_round_to_1e6() -> None:
    """③ 待つか回るかは、1e-6 s に丸めて比べる。

    見込み 21.5600004 → 21.56、余分 21.5599996 → 21.56。同じ → 待つ（丸めなければ「長い」になる）。
    見込み 21.560001・余分 21.56 → 長い → 回る。
    """
    assert not detour_better(21.5600004, 21.5599996)
    assert blocked_action(False, False, False, 21.5600004, 21.5599996) == "wait"
    assert blocked_action(False, False, False, 21.560001, 21.56) == "retreat"


def test_decision4_only_wait_left_after_arrival() -> None:
    """④ 台が失う時間に入れるのは、着いた後にまだ待つ分。0 以下なら入れない。

    通れるまで 21.56 s。いちばん近い台まで 4.0 m（8.0 s）→ 21.56 − 8.0 = 13.56
    （21.56 ではない）。台まで 12.0 m（24.0 s）→ −2.44 → 0。
    """
    late = late_on_arrival(21.56, 4.0, SPEED)
    assert late == pytest.approx(13.56)
    assert late_on_arrival(21.56, 12.0, SPEED) == 0.0
