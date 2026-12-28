"""ask.py（(h6)(p4) 道を空けてもらう）のテスト。期待値は、どれも手計算（docstring に式と数字）。

設定の値: 畝の中心線から 0.3 m、人・箱から 0.5 m、寄った人の端 0.40 m、20 kg の箱の端 0.364 m、
走る速さ 0.5 m/s、歩く速さ 0.79 m/s、頼む時の 1.0 秒、余分に歩く 0.05 m、重み 1.0。
横の範囲（全長 ÷ 2 + 0.5）: 幅 1.32 m の機体 2.023 ÷ 2 + 0.5 = 1.5115、幅 0.60 m の機体 0.89 ÷ 2 + 0.5 = 0.945。
"""
from __future__ import annotations

import pytest

from src.sim_rt.traffic.est import ask
from src.sim_rt.traffic.est.ask import Est

V, VW, LEAD, CLEAR = 0.5, 0.79, 1.0, 0.05
B132, B060 = 1.5115, 0.945


def near(e: Est, delay: float, walk: float, wait: float, back: float) -> None:
    assert e == pytest.approx((delay, walk, wait, back), abs=1e-9)


# ===== だれに頼むか =====
def test_can_ask() -> None:
    """頼まない相手: 向かう相手（(h10) の ② の時だけ頼む）、ほかの台に空けている人、
    ほかの台の横の手前で進めなかった人。"""
    assert ask.can_ask(False, False, False, False)
    assert not ask.can_ask(True, False, False, False)
    assert ask.can_ask(True, True, False, False)
    assert not ask.can_ask(False, False, True, False)
    assert not ask.can_ask(False, False, False, True)
    assert not ask.can_ask(True, True, True, False)


def test_on_path() -> None:
    """道の終わり s_end = 10、band 1.5115 → 0 から 11.5115 までの人。"""
    assert ask.on_path(0.0, 10.0, B132)
    assert ask.on_path(11.5115, 10.0, B132)
    assert not ask.on_path(11.6, 10.0, B132)
    assert not ask.on_path(-0.1, 10.0, B132)


def test_pick_one() -> None:
    """重み 1.0。(遅れ + 失う秒): 0 + 20 = 20 と 0 + 22 = 22 → 1。
    2 + 18 = 20 と 0 + 20 = 20 → 同じ → 先にいる人（s = 10.5）の 2。
    同じ所（s = 10）で 20 と 20 → 番号の若い 2。20.0000001 と 20 は、1e-6 に丸めて同じ → 先の 5。"""
    assert ask.pick_one([(1, 10.0, 0.0, 20.0), (2, 10.5, 0.0, 22.0)], 1.0) == 1
    assert ask.pick_one([(1, 10.0, 2.0, 18.0), (2, 10.5, 0.0, 20.0)], 1.0) == 2
    assert ask.pick_one([(3, 10.0, 0.0, 20.0), (2, 10.0, 0.0, 20.0)], 1.0) == 2
    assert ask.pick_one([(4, 10.0, 0.0, 20.0), (5, 10.5, 0.0, 20.0000001)], 1.0) == 5


def test_pick_one_weight() -> None:
    """重み 2.0: 6 + 2 × 10 = 26 と 0 + 2 × 14 = 28 → 1。重み 1.0 なら 16 と 14 → 2。"""
    cands = [(1, 10.0, 6.0, 10.0), (2, 10.5, 0.0, 14.0)]
    assert ask.pick_one(cands, 2.0) == 1
    assert ask.pick_one(cands, 1.0) == 2


def test_exchange_delay() -> None:
    """交換の残り 10 s、通路の中 3 m ÷ 0.5 = 6 s → 10 − 6 = 4 s。残り 4 s → 0。"""
    assert ask.exchange_delay(10.0, 3.0, V) == pytest.approx(4.0)
    assert ask.exchange_delay(4.0, 3.0, V) == 0.0


# ===== いつ頼むか =====
def test_to_band() -> None:
    """s = 5、band 1.5115 → 3.4885。s = 1（もう横の範囲の中）→ 0。"""
    assert ask.to_band(5.0, B132) == pytest.approx(3.4885)
    assert ask.to_band(1.0, B132) == 0.0


def test_ask_solo() -> None:
    """0.5 m ÷ 0.5 = 1.0 s ≤ 1.0 → 頼む。0.75 m ÷ 0.5 = 1.5 s → まだ。"""
    assert ask.ask_solo(0.5, V, LEAD)
    assert not ask.ask_solo(0.75, V, LEAD)


def test_ask_pair() -> None:
    """歩く 3.95 ÷ 0.79 = 5 s。3.0 ÷ 0.5 = 6 s ≤ 5 + 1 → 頼む。3.25 ÷ 0.5 = 6.5 s → まだ。"""
    assert ask.ask_pair(3.0, V, 3.95, VW, LEAD)
    assert not ask.ask_pair(3.25, V, 3.95, VW, LEAD)


def test_ask_exit() -> None:
    """入口に着いた時（残り 0）だけ。"""
    assert ask.ask_exit(0.0)
    assert not ask.ask_exit(0.5)


# ===== 歩く先 =====
def test_dest_solo() -> None:
    """通路 40 m。止まる所 20 → 20 + 1.5115 + 0.05 = 21.5615。止まる所 39 → 40.5615 → 枕地 40。
    通り抜ける → 40（向きが − なら 0）。向きが − で止まる所 20 → 20 − 1.5615 = 18.4385。"""
    assert ask.dest_solo(20.0, 1.0, B132, CLEAR, 40.0, False) == pytest.approx(21.5615)
    assert ask.dest_solo(39.0, 1.0, B132, CLEAR, 40.0, False) == 40.0
    assert ask.dest_solo(20.0, 1.0, B132, CLEAR, 40.0, True) == 40.0
    assert ask.dest_solo(20.0, -1.0, B132, CLEAR, 40.0, True) == 0.0
    assert ask.dest_solo(20.0, -1.0, B132, CLEAR, 40.0, False) == pytest.approx(18.4385)


def test_dest_exit() -> None:
    """入口は、進む向きの手前の端。"""
    assert ask.dest_exit(1.0, 40.0) == 0.0
    assert ask.dest_exit(-1.0, 40.0) == 40.0


def test_dest_pair() -> None:
    """band 0.945 → 2 × 0.945 + 0.05 = 1.94（= 0.89 + 1.05）。残る人 10 → 11.94。
    向きが − → 8.06。残る人 39（通路 40）→ 40.94 → 枕地 40。残る人 1・向き − → −0.94 → 枕地 0。"""
    assert ask.dest_pair(10.0, 1.0, B060, CLEAR, 40.0, []) == pytest.approx(11.94)
    assert ask.dest_pair(10.0, -1.0, B060, CLEAR, 40.0, []) == pytest.approx(8.06)
    assert ask.dest_pair(39.0, 1.0, B060, CLEAR, 40.0, []) == 40.0
    assert ask.dest_pair(1.0, -1.0, B060, CLEAR, 40.0, []) == 0.0


def test_dest_pair_goes_past_next_group() -> None:
    """11.94 に着くと、13.0 の人と |1.06| ≤ 1.89 で組になる → 13.0 + 1.94 = 14.94。
    さらに 16.5 の人と |1.56| ≤ 1.89 → 16.5 + 1.94 = 18.44。14.0 の人だけなら |2.06| > 1.89 → 11.94。"""
    assert ask.dest_pair(10.0, 1.0, B060, CLEAR, 40.0, [13.0]) == pytest.approx(14.94)
    assert ask.dest_pair(10.0, 1.0, B060, CLEAR, 40.0, [16.5, 13.0]) == pytest.approx(18.44)
    assert ask.dest_pair(10.0, 1.0, B060, CLEAR, 40.0, [14.0]) == pytest.approx(11.94)


def test_exit_better() -> None:
    """進む先: 0 + (10 + 9.823 + 10) = 29.823。入口: 10 + (10 + 3.023 + 15.8) = 38.823 → 進む先。
    入れ替えると、入口の方が小さい → 入口（台が入口にいる時だけ）。同じなら進む先。"""
    fwd, ext = Est(0.0, 10.0, 9.823, 10.0), Est(10.0, 10.0, 3.023, 15.8)
    assert not ask.exit_better(True, fwd, ext, 1.0)
    assert ask.exit_better(True, ext, fwd, 1.0)
    assert not ask.exit_better(False, ext, fwd, 1.0)
    assert not ask.exit_better(True, fwd, fwd, 1.0)


# ===== 人が失う時間 =====
def test_est_solo_through() -> None:
    """人 s = 6.5115、先の枕地 s = 14.4115、band 1.5115。
    頼む時刻 = (6.5115 − 1.5115) ÷ 0.5 − 1.0 = 9.0。歩く = 7.9 ÷ 0.79 = 10.0。人が着く = 19.0。
    乗り物が何も無く着く = 14.4115 ÷ 0.5 = 28.823。人の後ろで着ける = 19.0 + 1.5115 ÷ 0.5 = 22.023。
    着く = 28.823。遅れ 0、待つ = 28.823 − 19.0 = 9.823、戻る 10.0。失う = 29.823。"""
    e = ask.est_solo_through(6.5115, 14.4115, B132, V, VW, LEAD)
    near(e, 0.0, 10.0, 9.823, 10.0)
    assert e.lost_s == pytest.approx(29.823)


def test_est_solo_through_slow_walker() -> None:
    """同じ場面で、歩く速さ 0.25: 歩く = 7.9 ÷ 0.25 = 31.6。人が着く = 9.0 + 31.6 = 40.6。
    乗り物が着く = max(28.823, 40.6 + 3.023) = 43.623。遅れ = 14.8、待つ = 3.023、戻る 31.6。"""
    e = ask.est_solo_through(6.5115, 14.4115, B132, V, 0.25, LEAD)
    near(e, 14.8, 31.6, 3.023, 31.6)


def test_est_solo_through_already_beside() -> None:
    """人がもう横の範囲の中（s = 1.0）: すぐ頼む。先の枕地 s = 8.9 → 歩く = 7.9 ÷ 0.79 = 10.0。
    乗り物が着く = max(8.9 ÷ 0.5, 10.0 + 3.023) = 17.8。遅れ 0、待つ = 7.8、戻る 10.0。"""
    near(ask.est_solo_through(1.0, 8.9, B132, V, VW, LEAD), 0.0, 10.0, 7.8, 10.0)


def test_est_solo_stop() -> None:
    """止まる所 s = 10、歩く先 s = 10 + 1.5115 + 0.05 = 11.5615、人 s = 3.6615、用の時間 10 s。
    頼む時刻 = (3.6615 − 1.5115) ÷ 0.5 − 1.0 = 3.3。歩く = 7.9 ÷ 0.79 = 10.0。人が着く = 13.3。
    乗り物が着く = max(10 ÷ 0.5, 13.3) = 20.0。遅れ 0、待つ = 20 + 10 − 13.3 = 16.7。
    戻る = max(10.0, (10 − 3.6615 + 1.5115) ÷ 0.5 = 15.7) = 15.7。失う = 10 + 16.7 + 15.7 = 42.4。"""
    e = ask.est_solo_stop(3.6615, 11.5615, 10.0, B132, V, VW, LEAD, 10.0)
    near(e, 0.0, 10.0, 16.7, 15.7)
    assert e.lost_s == pytest.approx(42.4)


def test_est_solo_stop_person_near_stop() -> None:
    """人 s = 9.9815（歩く 1.58 ÷ 0.79 = 2.0）: 頼む時刻 = 8.47 ÷ 0.5 − 1.0 = 15.94。人が着く = 17.94。
    乗り物が着く = 20.0。待つ = 30 − 17.94 = 12.06。戻る = max(2.0, (10 − 9.9815 + 1.5115) ÷ 0.5
    = 3.06) = 3.06。失う = 2 + 12.06 + 3.06 = 17.12。
    歩く速さ 0.1 なら、歩く 15.8、人が着く = 31.74、遅れ = 11.74、待つ = 用の 10.0、戻る 15.8。"""
    e = ask.est_solo_stop(9.9815, 11.5615, 10.0, B132, V, VW, LEAD, 10.0)
    near(e, 0.0, 2.0, 12.06, 3.06)
    slow = ask.est_solo_stop(9.9815, 11.5615, 10.0, B132, V, 0.1, LEAD, 10.0)
    near(slow, 11.74, 15.8, 10.0, 15.8)


def test_est_exit() -> None:
    """入口から人まで 7.9 m。歩く = 10.0（台の遅れも 10.0）。待つ = 1.5115 ÷ 0.5 = 3.023（時刻 13.023 まで）。
    戻り終える = max(13.023 + 10.0, 10.0 + (7.9 + 1.5115) ÷ 0.5) = max(23.023, 28.823) = 28.823。
    戻る = 28.823 − 13.023 = 15.8。失う = 28.823。通路の中 20 m 先で止まる道は、乗り物が入った側へ
    戻るので、人の秒は 2 度分（歩く 20.0・待つ 6.046・戻る 31.6）。台の遅れは 1 度分の 10.0。"""
    e = ask.est_exit(7.9, 40.0, True, B132, V, VW, 0.0)
    near(e, 10.0, 10.0, 3.023, 15.8)
    assert e.lost_s == pytest.approx(28.823)
    near(ask.est_exit(7.9, 20.0, False, B132, V, VW, 10.0), 10.0, 20.0, 6.046, 31.6)


def test_est_exit_fast_vehicle() -> None:
    """走る速さ 2.0: 待つ = 1.5115 ÷ 2 = 0.75575。戻り終える = max(10.75575 + 10, 10 + 9.4115 ÷ 2)
    = max(20.75575, 14.70575) = 20.75575。戻る = 10.0。"""
    near(ask.est_exit(7.9, 40.0, True, B132, 2.0, VW, 0.0), 10.0, 10.0, 0.75575, 10.0)


def test_est_exit_ends() -> None:
    """通り抜ける道で、通路が 8.5 m（人は奥の端から band 以内）: 乗り物が枕地へ出る 8.5 ÷ 0.5 = 17 で
    戻れる。戻り終える = max(23.023, 10 + 17) = 27.0。戻る = 13.977。"""
    near(ask.est_exit(7.9, 8.5, True, B132, V, VW, 0.0), 10.0, 10.0, 3.023, 13.977)


def test_est_exit_vehicle_stops_beside_my_place() -> None:
    """通り抜けず、9.0 m で止まる道（9.0 < 7.9 + 1.5115 = 9.4115）: 1 度の分は、歩く 10.0、待つ 3.023、
    戻り終える = max(23.023, 10 + 9.0 ÷ 0.5) = 28.0 → 戻る 14.977。入った側へ戻るので 2 度分:
    歩く 20.0、待つ 6.046、戻る 29.954。失う = 56.0。台の遅れ 10.0。"""
    e = ask.est_exit(7.9, 9.0, False, B132, V, VW, 10.0)
    near(e, 10.0, 20.0, 6.046, 29.954)
    assert e.lost_s == pytest.approx(56.0)


def test_for_kind() -> None:
    """見込み（遅れ 3、歩く 10、待つ 9、戻る 10）。元へ戻る人: 10 + 9 + 10 = 29。
    歩いて行く先のある人で、もともと 6 s 歩くはずだった: 10 + 9 − 6 = 13。25 s 歩くはずだった:
    19 − 25 < 0 → 0。ロボットを待って立っている人: 0。台の遅れは、どれも 3 のまま。"""
    e = Est(3.0, 10.0, 9.0, 10.0)
    assert ask.for_kind(e, "back", 0.0).lost_s == pytest.approx(29.0)
    assert ask.for_kind(e, "onward", 6.0).lost_s == pytest.approx(13.0)
    assert ask.for_kind(e, "onward", 25.0).lost_s == pytest.approx(0.0)
    assert ask.for_kind(e, "waiting", 0.0).lost_s == 0.0
    assert [ask.for_kind(e, k, 6.0).delay_s for k in ("back", "onward", "waiting")] == [3.0] * 3


def test_est_pair_passes_me() -> None:
    """band 0.945。頼まれた人 s = 10.945、残る人 s = 12.165（差 1.22 ≤ 1.89 で、同時に横に並ぶ組）。
    組の横の範囲まで = 先に着く方 10.945 − 0.945 = 10 m（20 s）。歩く先 s = 12.165 + 1.94 = 14.105。
    歩く = (14.105 − 10.945 = 3.16) ÷ 0.79 = 4.0。頼む時刻 = 20 − 4 − 1 = 15.0。歩き終える = 19.0。遅れ 0。
    道は 30 まで。待つのは、乗り物が、残った人の横を通り過ぎるまで（(h6) の決め 2026-12-23。自分の横を通る
    間は「よけた時間」で、ここに入れない）= (12.165 + 0.945) ÷ 0.5 = 26.22。
    待つ = 26.22 − 19.0 = 7.22。戻る 4.0。失う = 4.0 + 7.22 + 4.0 = 15.22。"""
    e = ask.est_pair(10.0, 3.16, 12.165, 14.105, 30.0, B060, V, VW, LEAD, 0.0)
    near(e, 0.0, 4.0, 7.22, 4.0)
    assert e.lost_s == pytest.approx(15.22)


def test_est_pair_asked_late() -> None:
    """組の横の範囲まで 1.0 m（2 s）。人 s = 1.945、残る人 s = 2.5、歩く先 = 2.5 + 1.94 = 4.44。
    歩く = 2.495 ÷ 0.5（歩く速さ 0.5）= 4.99。すぐ頼む。歩き終える = 4.99。遅れ = 4.99 − 2 = 2.99。
    乗り物は、組の横の範囲の手前（s = 1.0）で、人が歩き終える 4.99 まで待ち、そこから、残った人の横を出る
    s = 2.5 + 0.945 = 3.445 まで 2.445 m = 4.89 s 走る（(h6) の決め 2026-12-23: 待つのは、残った人の横を
    通り過ぎるまで）。待つ = 4.89。戻る 4.99。"""
    e = ask.est_pair(1.0, 2.495, 2.5, 4.44, 30.0, B060, V, 0.5, LEAD, 0.0)
    near(e, 2.99, 4.99, 4.89, 4.99)


def test_est_pair_path_ends_before_me() -> None:
    """同じ場面で、道が s = 13.13 で終わる（残る人 12.165 + 0.945 = 13.11 ≤ 13.13 ≤ 14.105 − 0.945
    = 13.16）: 残る人を通り過ぎたら、すぐ戻る = 13.11 ÷ 0.5 = 26.22。待つ = 26.22 − 19 = 7.22。
    （(h6) の決め 2026-12-23 の後は、道が自分の横を通り過ぎる時と、同じ値。手計算し直して、変わらない。）"""
    e = ask.est_pair(10.0, 3.16, 12.165, 14.105, 13.13, B060, V, VW, LEAD, 10.0)
    near(e, 0.0, 4.0, 7.22, 4.0)


def test_est_pair_path_ends_beside_other() -> None:
    """同じ場面で、道が s = 12.5 で終わり（残る人の横）、用の時間 10 s: 用を済ませるまで
    = 12.5 ÷ 0.5 + 10 = 35。待つ = 35 − 19 = 16.0。失う = 24.0。"""
    e = ask.est_pair(10.0, 3.16, 12.165, 14.105, 12.5, B060, V, VW, LEAD, 10.0)
    near(e, 0.0, 4.0, 16.0, 4.0)
    assert e.lost_s == pytest.approx(24.0)


def test_est_pair_to_headland() -> None:
    """同じ場面で、歩く先が先の枕地（s = 14.105 = 道の終わり、通り抜ける、用 0）:
    乗り物が枕地へ出る = 14.105 ÷ 0.5 = 28.21。待つ = 28.21 − 19 = 9.21。
    （(p4)「枕地へ出て空けた人は、乗り物がその枕地へ出て来るまで、枕地で待つ」。(h6) の決め 2026-12-23 の
    「残った人の横を通り過ぎるまで」は、通路の中で待つ人の文なので、ここは変わらない、と読んだ。）"""
    e = ask.est_pair(10.0, 3.16, 12.165, 14.105, 14.105, B060, V, VW, LEAD, 0.0)
    near(e, 0.0, 4.0, 9.21, 4.0)
