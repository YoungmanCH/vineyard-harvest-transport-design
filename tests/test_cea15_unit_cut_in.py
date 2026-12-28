"""est/cut_in.py（要件 (p5)）の部品のテスト。期待値は、どれも手計算（docstring に式と数字）。

値: side 0.3、gap 0.5、寄った人の端 0.40、20 kg の箱の端 0.364、走る速さ 0.5 m/s、重み 1.0。
機体: w038（w 0.38・L 0.53・band 0.765）、w060（0.60・0.89・0.945）、w132（1.32・2.023・1.5115）。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est.cut_in import (Act, Thing, Where, ahead, blocks, cut_in, has_path,
                                            is_solo, person_wait_s, waits,
                                            where_to_compare)

SIDE, GAP, YIELD, CRATE20 = 0.3, 0.5, 0.40, 0.364
B038, B060, B132 = 0.765, 0.945, 1.5115


# ----- 見ない物 -----
def test_has_path() -> None:
    """走ろうとしている乗り物だけ見る。自分へ向かう台・用の途中・入口で離れるのを待つ台は見ない。
    入口で道を空けてもらっている台は見る（入口で待っていても）。"""
    assert has_path(False, False, False, False) is True
    assert has_path(True, False, False, False) is False      # 自分へ向かう乗り物
    assert has_path(False, True, False, False) is False      # 止まって用を済ませている
    assert has_path(False, False, True, False) is False      # 入口で人・台が離れるのを待つ
    assert has_path(False, False, True, True) is True        # 入口で道を空けてもらっている
    assert has_path(True, False, True, True) is False        # それでも、自分へ向かう台は見ない
    assert has_path(False, False, False, False, True) is False   # 通路の中で、満杯を待って止まっている


def test_ahead() -> None:
    """行く手は、今の位置から道の終わりまで。向きによらず (小さい方, 大きい方)。"""
    assert ahead(10.0, 40.0) == (10.0, 40.0)
    assert ahead(30.0, 0.0) == (0.0, 30.0)


# ----- 人 1 人の横も通れない機体か -----
def test_is_solo() -> None:
    """寄った人 1 人の横: 0.9 + w + 0.3。
    w132: 2.52 > 2.5 → 通れない（2.0 でも）。w060: 1.80 ≤ 2.0 → 通れる。w038: 1.58 ≤ 2.0 → 通れる。
    w038 に並ぶ 1 台（extra = 0.38 + 0.5 = 0.88）: 2.46 > 2.0 → 通れない、2.46 ≤ 2.5 → 通れる。"""
    assert is_solo(1.32, YIELD, 2.5, SIDE, GAP) is True
    assert is_solo(1.32, YIELD, 2.0, SIDE, GAP) is True
    assert is_solo(0.60, YIELD, 2.0, SIDE, GAP) is False
    assert is_solo(0.38, YIELD, 2.0, SIDE, GAP) is False
    assert is_solo(0.38, YIELD, 2.0, SIDE, GAP, 0.88) is True
    assert is_solo(0.38, YIELD, 2.5, SIDE, GAP, 0.88) is False


# ----- 通れなくする所か -----
def test_blocks_solo_range() -> None:
    """w132・畝間 2.5 m・行く手 10〜40・band 1.5115。人 1 人で通れないので、範囲の横なら通れなくする。
    範囲の中 y = 25 → 真。先の端: 41.5 − 1.5115 = 39.9885 ≤ 40 → 真、41.52 − 1.5115 = 40.0085 > 40 → 偽。
    手前の端: 8.49 + 1.5115 = 10.0015 ≥ 10 → 真、8.48 + 1.5115 = 9.9915 < 10 → 偽。"""
    def f(y: float) -> bool:
        return blocks(y, True, YIELD, [], (10.0, 40.0), B132, 1.32, 2.5, SIDE, GAP)
    assert f(25.0) is True
    assert f(41.5) is True
    assert f(41.52) is False
    assert f(8.49) is True
    assert f(8.48) is False


def test_blocks_pair() -> None:
    """w060・畝間 2.0 m・行く手 10〜40・band 0.945。右に寄った人が y = 20。左に人が入る。
    幅: 0.9 + 0.60 + 0.9 = 2.40 > 2.0 → 同時に横に入れば通れない。
    同時に入る = y の差 ≤ 2 × 0.945 = 1.89: y = 21.89 → 真、21.90 → 偽、18.11 → 真、18.10 → 偽。
    だれもいなければ偽（1 人の横は 1.80 ≤ 2.0）。同じ側（左）の人とは組にならない → 偽。"""
    other = [Thing(20.0, False, YIELD)]

    def f(y: float, others: list[Thing]) -> bool:
        return blocks(y, True, YIELD, others, (10.0, 40.0), B060, 0.60, 2.0, SIDE, GAP)
    assert f(20.0, other) is True
    assert f(21.89, other) is True
    assert f(21.90, other) is False
    assert f(18.11, other) is True
    assert f(18.10, other) is False
    assert f(20.0, []) is False
    assert f(20.0, [Thing(20.0, True, YIELD)]) is False


def test_blocks_pair_crate_and_width() -> None:
    """人と向かいの 20 kg の箱: 0.9 + w + 0.864。
    w060・2.0 m: 2.364 > 2.0 → 真。w060・2.5 m: 2.364 ≤ 2.5 → 偽。w038・2.0 m: 2.144 > 2.0 → 真。
    人が右・箱が左でも同じ（左右を入れ替えても幅は同じ）。"""
    crate_r = [Thing(20.0, False, CRATE20)]
    span = (10.0, 40.0)
    assert blocks(20.5, True, YIELD, crate_r, span, B060, 0.60, 2.0, SIDE, GAP) is True
    assert blocks(20.5, True, YIELD, crate_r, span, B060, 0.60, 2.5, SIDE, GAP) is False
    assert blocks(20.5, True, YIELD, crate_r, span, B038, 0.38, 2.0, SIDE, GAP) is True
    crate_l = [Thing(20.0, True, CRATE20)]
    assert blocks(20.5, False, YIELD, crate_l, span, B060, 0.60, 2.0, SIDE, GAP) is True


def test_blocks_pair_two_abreast() -> None:
    """(w7) w038・畝間 2.5 m。両側の寄った人: 1 台なら 0.9 + 0.38 + 0.9 = 2.18 ≤ 2.5 → 偽。
    並ぶ 1 台（extra 0.88）を足すと 3.06 > 2.5 → 真。"""
    other = [Thing(20.0, False, YIELD)]
    span = (10.0, 40.0)
    assert blocks(20.0, True, YIELD, other, span, B038, 0.38, 2.5, SIDE, GAP) is False
    assert blocks(20.0, True, YIELD, other, span, B038, 0.38, 2.5, SIDE, GAP, 0.88) is True


def test_blocks_pair_outside_span() -> None:
    """w060・2.0 m・行く手 10〜40・band 0.945。組の 2 人が、行く手の中の同じ中心の横に入る時だけ。
    向かいの人 y = 40.5、入る人 y = 40.9: 中心は 40.9 − 0.945 = 39.955 〜 40.5 + 0.945 = 41.445。
      39.955 ≤ 40 → 真。
    向かいの人 y = 41.5、入る人 y = 40.5: 中心は 41.5 − 0.945 = 40.555 から。40.555 > 40 → 偽
      （道の終わりに止まった機体の横には、向かいの人が入らない）。"""
    span = (10.0, 40.0)
    assert blocks(40.9, True, YIELD, [Thing(40.5, False, YIELD)], span, B060, 0.60, 2.0,
                  SIDE, GAP) is True
    assert blocks(40.5, True, YIELD, [Thing(41.5, False, YIELD)], span, B060, 0.60, 2.0,
                  SIDE, GAP) is False


# ----- 比べる場所 -----
def test_where_to_compare() -> None:
    """行く先が通れなくする所 → 行く先に立って摘む人（機体によらない）。
    そうでない時: 人 1 人の横も通れない機体 → 入っても進めないので待つ。ほかの機体 → 入る所に立つ人。"""
    assert where_to_compare(True, True) is Where.DEST
    assert where_to_compare(True, False) is Where.DEST
    assert where_to_compare(False, True) is Where.STUCK
    assert where_to_compare(False, False) is Where.ENTRY


# ----- 人が待つ時間 -----
def test_person_wait_passes_by() -> None:
    """通り過ぎる: (入る所までの長さ + band) ÷ 速さ。
    w132: 乗り物 y = 10、+ の向き、出口 40、入る所 20: (10 + 1.5115) ÷ 0.5 = 23.023 s。
    w060: 乗り物 y = 30、− の向き、出口 0、入る所 12: (18 + 0.945) ÷ 0.5 = 37.89 s。"""
    assert person_wait_s(10.0, 20.0, 40.0, 1.0, B132, 0.5, False, 30.0) == pytest.approx(23.023)
    assert person_wait_s(30.0, 12.0, 0.0, -1.0, B060, 0.5, False, 30.0) == pytest.approx(37.89)


def test_person_wait_exits_first() -> None:
    """通り過ぎる前に枕地へ出る: 道の残り ÷ 速さ。
    w132: 乗り物 y = 10、出口 40、入る所 39.5: 通り過ぎるには 29.5 + 1.5115 = 31.0115 > 道の残り 30
    → 30 ÷ 0.5 = 60 s（用の時間は足さない）。"""
    assert person_wait_s(10.0, 39.5, 40.0, 1.0, B132, 0.5, False, 30.0) == pytest.approx(60.0)


def test_person_wait_ends_inside() -> None:
    """通り過ぎる前に通路の中で終わる: 着くまで + 用の時間。
    w132: 乗り物 y = 10、止まる所 18、入る所 19、用 30 s: 通り過ぎるには 9 + 1.5115 = 10.5115 > 8
    → 8 ÷ 0.5 + 30 = 46 s。
    止まる所 25 なら、道の途中で通り過ぎる: 10.5115 ≤ 15 → 10.5115 ÷ 0.5 = 21.023 s（用は足さない）。
    境目: 止まる所 20.5115（道の残り = 通り過ぎる長さ 10.5115）→ 通り過ぎる方 = 21.023 s。"""
    assert person_wait_s(10.0, 19.0, 18.0, 1.0, B132, 0.5, True, 30.0) == pytest.approx(46.0)
    assert person_wait_s(10.0, 19.0, 25.0, 1.0, B132, 0.5, True, 30.0) == pytest.approx(21.023)
    assert person_wait_s(10.0, 19.0, 20.5115, 1.0, B132, 0.5, True, 30.0) == pytest.approx(21.023)


def test_person_wait_still_beside() -> None:
    """まだ横にいる: 乗り物 y = 21、+ の向き、入る所 20、band 1.5115: −1 + 1.5115 = 0.5115 →
    0.5115 ÷ 0.5 = 1.023 s。"""
    assert person_wait_s(21.0, 20.0, 40.0, 1.0, B132, 0.5, False, 30.0) == pytest.approx(1.023)


# ----- 乗り物が失う時間・比べ -----
def test_waits() -> None:
    """人が待つ時間 × 重み ≤ 乗り物が失う時間 → 待つ。
    23.023 × 1.0 ≤ 30 → 待つ。23.023 × 1.0 > 20 → 入る。同じ（20 × 1.0 = 20）→ 待つ。
    重み 2.0: 23.023 × 2 = 46.046 > 30 → 入る。失う時間 ∞ → 待つ。
    失う時間 0: 待つ 0 なら 0 ≤ 0 → 待つ。待つ 5 s なら 5 > 0 → 入る。"""
    assert waits(23.023, 1.0, 30.0) is True
    assert waits(23.023, 1.0, 20.0) is False
    assert waits(20.0, 1.0, 20.0) is True
    assert waits(23.023, 2.0, 30.0) is False
    assert waits(60.0, 1.0, math.inf) is True
    assert waits(0.0, 1.0, 0.0) is True
    assert waits(5.0, 1.0, 0.0) is False


def test_cut_in() -> None:
    """STUCK → 比べずに HOLD（待つ 999 s・失う 0 s でも）。
    DEST・ENTRY → 比べ: 23.023 ≤ 30 → HOLD、23.023 > 20 → ENTER。"""
    assert cut_in(Where.STUCK, 999.0, 1.0, 0.0) is Act.HOLD
    assert cut_in(Where.DEST, 23.023, 1.0, 30.0) is Act.HOLD
    assert cut_in(Where.DEST, 23.023, 1.0, 20.0) is Act.ENTER
    assert cut_in(Where.ENTRY, 23.023, 1.0, 30.0) is Act.HOLD
    assert cut_in(Where.ENTRY, 23.023, 1.0, 20.0) is Act.ENTER


def test_scene_long_aisle_enter_short_aisle_wait() -> None:
    """場面（(p5) の「人が待つのは、乗り物がすぐ出る時だけ」）: w132・畝間 2.5 m・出口へ走る台（+ の向き・出口 40）。
    人の次の房が y = 30（行く手の横 → DEST）。乗り物が失う時間は、入る前 0・入った後 40 s と渡す。
    乗り物が y = 20 にいる: 待つ = (10 + 1.5115) ÷ 0.5 = 23.023 s ≤ 40 → 手前で待つ。
    乗り物が y = 2 にいる: 待つ = (28 + 1.5115) ÷ 0.5 = 59.023 s > 40 → 入って摘む。"""
    span_near, span_far = ahead(20.0, 40.0), ahead(2.0, 40.0)
    for y_v, span, want in ((20.0, span_near, Act.HOLD), (2.0, span_far, Act.ENTER)):
        newly = (not blocks(42.0, True, YIELD, [], span, B132, 1.32, 2.5, SIDE, GAP)
                 and blocks(30.0, True, YIELD, [], span, B132, 1.32, 2.5, SIDE, GAP))
        dest = blocks(30.0, True, YIELD, [], span, B132, 1.32, 2.5, SIDE, GAP)
        where = where_to_compare(dest, is_solo(1.32, YIELD, 2.5, SIDE, GAP))
        wait = person_wait_s(y_v, 30.0, 40.0, 1.0, B132, 0.5, False, 30.0)
        assert newly is True and where is Where.DEST
        assert cut_in(where, wait, 1.0, 40.0) is want


# ----- 起点の決め 3 つ（2026-12-22）-----
def test_decision_1_span_is_centre_path() -> None:
    """決め ①: 範囲は機体の中心が通る y。人は、その中心のどれかから横の範囲以内なら「横」。
    w132・畝間 2.5 m・band 1.5115。止まる所が y = 18 の道（行く手 10〜18）。
    人 y = 19: 中心 18 から 1.0 ≤ 1.5115 → 横（道の終わりより先でも、通れなくする）。
    人 y = 19.52: 中心 18 から 1.52 > 1.5115 → 横でない。"""
    span = ahead(10.0, 18.0)
    assert blocks(19.0, True, YIELD, [], span, B132, 1.32, 2.5, SIDE, GAP) is True
    assert blocks(19.52, True, YIELD, [], span, B132, 1.32, 2.5, SIDE, GAP) is False


def test_decision_2_caller_drops_unseen() -> None:
    """決め ②: (h1) の見ない相手は、呼ぶ側が除いて渡す。関数の中では除かない（渡された物はみな数える）。
    w060・畝間 2.0 m。向かいの y = 20 に、乗り物の向かう相手（道がその人の真横で終わる = 見ない相手）と、
    y = 30 に、ほかの寄った人。幅は 0.9 + 0.60 + 0.9 = 2.40 > 2.0。
    見ない相手を除いて渡す（y = 30 の人だけ）: y = 20 に入る人は、差 10 > 1.89 → 通れなくしない。
    除かずに渡す: 差 0 ≤ 1.89 → 通れなくする（関数は除かない）。
    y = 30 に入る人は、除いて渡しても、ほかの人と組になる → 通れなくする。"""
    target, other = Thing(20.0, False, YIELD), Thing(30.0, False, YIELD)
    span = (10.0, 40.0)
    assert blocks(20.0, True, YIELD, [other], span, B060, 0.60, 2.0, SIDE, GAP) is False
    assert blocks(20.0, True, YIELD, [target, other], span, B060, 0.60, 2.0, SIDE, GAP) is True
    assert blocks(30.0, True, YIELD, [other], span, B060, 0.60, 2.0, SIDE, GAP) is True


def test_decision_3_inf_before_means_enter() -> None:
    """決め ③: 人が入る前から見込みが ∞ なら、増える分を 0 と数え、入って摘む（待つ時間が 0 でも）。
    待つ時間 23.023 s → ENTER。待つ時間 0 → ENTER。
    見込みが有限で増えない時（前 60・後 60 → 0）は、(p5) の文のとおり: 待つ 0 なら 0 ≤ 0 → HOLD、
    待つ 23.023 s なら 23.023 > 0 → ENTER。
    前が有限（60 s）で後が ∞ なら、増える分は ∞ → HOLD。"""
    loss = -math.inf                                # 前から ∞ の時の印
    assert cut_in(Where.DEST, 23.023, 1.0, loss) is Act.ENTER
    assert cut_in(Where.DEST, 0.0, 1.0, loss) is Act.ENTER
    assert cut_in(Where.DEST, 0.0, 1.0, 0.0) is Act.HOLD
    assert cut_in(Where.DEST, 23.023, 1.0, 0.0) is Act.ENTER
    assert cut_in(Where.DEST, 23.023, 1.0, math.inf) is Act.HOLD


def test_decision_b_start_delay() -> None:
    """決め B: 入口で道を空けてもらっている台は、動き出すまでの秒 start_s も、人が待つ時間に入る。
    w132（band 1.5115）・入口 y = 0 から + の向き・止まる所 18・用 30 s・動き出すまで 12 s・速さ 0.5。
    入る所 10（通り過ぎる）: 12 + (10 + 1.5115) ÷ 0.5 = 12 + 23.023 = 35.023 s。
    入る所 19（通り過ぎる前に中で終わる: 19 + 1.5115 = 20.5115 > 18）: 12 + 18 ÷ 0.5 + 30 = 78 s。
    出口 40 へ抜ける道で、入る所 39.5（39.5 + 1.5115 = 41.0115 > 40）: 12 + 40 ÷ 0.5 = 92 s。"""
    assert person_wait_s(0.0, 10.0, 18.0, 1.0, B132, 0.5, True, 30.0, 12.0) == pytest.approx(35.023)
    assert person_wait_s(0.0, 19.0, 18.0, 1.0, B132, 0.5, True, 30.0, 12.0) == pytest.approx(78.0)
    assert person_wait_s(0.0, 39.5, 40.0, 1.0, B132, 0.5, False, 30.0, 12.0) == pytest.approx(92.0)


def test_decision_headland_car_has_path() -> None:
    """決め: 枕地を走って入口へ向かっている台も、行く手を持つ（入口までの秒は start_s）。
    w132（band 1.5115）・入口 y = 0 から + の向き・出口 40・速さ 0.5。人の次の房 y = 10。失う時間 40 s。
    has_path は、どの引数も偽 → 見る。
    入口まで 2 m の台: start_s = 2 ÷ 0.5 = 4 s。待つ = 4 + (10 + 1.5115) ÷ 0.5 = 27.023 s ≤ 40 → 手前で待つ。
    入口まで 30 m の台: start_s = 60 s。待つ = 60 + 23.023 = 83.023 s > 40 → 入って摘む。"""
    assert has_path(False, False, False, False) is True
    near = person_wait_s(0.0, 10.0, 40.0, 1.0, B132, 0.5, False, 30.0, 2.0 / 0.5)
    far = person_wait_s(0.0, 10.0, 40.0, 1.0, B132, 0.5, False, 30.0, 30.0 / 0.5)
    assert near == pytest.approx(27.023)
    assert far == pytest.approx(83.023)
    assert cut_in(Where.DEST, near, 1.0, 40.0) is Act.HOLD
    assert cut_in(Where.DEST, far, 1.0, 40.0) is Act.ENTER


def test_decision_wait_until_person_can_reach_goal() -> None:
    """決め: 人が待つ時間 = 行く先へ歩いて着けるようになるまで（台が、入る所を通り過ぎ、かつ、人と行く先の間
    ± 横の範囲 からいなくなる時）。w132（band 1.5115）・速さ 0.5。
    場面 1（4e）: 台 y = 5 → 止まる所 35（用 30 s）。人は 36.6 から、房 20 へ。入る所 20 を通り過ぎるだけなら
      (15 + 1.5115) ÷ 0.5 = 33.023 s。人の今の位置 36.6 まで見ると (31.6 + 1.5115) = 33.1115 m > 道の残り 30 m
      → 台は人と房の間に止まる → 着くまで 30 ÷ 0.5 = 60 s + 用 30 s = 90 s。
    場面 2: 台 y = 30 → 出口 0（− の向き）。人は 26 から、房 20 へ（台から離れる向きに歩く）。
      入る所 20: (10 + 1.5115) ÷ 0.5 = 23.023 s。人の今の位置 26 は、台から 4 m 先で、20 より手前 → 変わらず 23.023 s。
    場面 3: 台 y = 10 → 出口 40。人は 12 から、房 25 へ、入る所は 13（歩いて通る。ENTRY）。
      入る所 13 だけなら (3 + 1.5115) ÷ 0.5 = 9.023 s。行く先 25 まで見ると (15 + 1.5115) ÷ 0.5 = 33.023 s。"""
    assert person_wait_s(5.0, 20.0, 35.0, 1.0, B132, 0.5, True, 30.0) == pytest.approx(33.023)
    assert person_wait_s(5.0, 20.0, 35.0, 1.0, B132, 0.5, True, 30.0, 0.0, 36.6, 20.0) == \
        pytest.approx(90.0)
    assert person_wait_s(30.0, 20.0, 0.0, -1.0, B132, 0.5, False, 30.0, 0.0, 26.0, 20.0) == \
        pytest.approx(23.023)
    assert person_wait_s(10.0, 13.0, 40.0, 1.0, B132, 0.5, False, 30.0) == pytest.approx(9.023)
    assert person_wait_s(10.0, 13.0, 40.0, 1.0, B132, 0.5, False, 30.0, 0.0, 12.0, 25.0) == \
        pytest.approx(33.023)
