"""wait_place.py のテスト。期待値は手計算。機体: 幅 1.32 m・全長 2.023 m（横の範囲 1.5115 m）。畝間 2.5 m。
台 0.5 m/s、人 0.79 m/s、重み 1.0、畝の長さ 40 m。摘む速さ 70 kg/h = 70 ÷ 3600 kg/s。"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est import wait_place as W

BAND = 2.023 / 2 + 0.5                                            # 1.5115
RATE = 70.0 / 3600.0


def test_fill_eta_and_entering():
    """箱の残り 3.5 kg ÷ RATE = 180 s。入口から見込んだ場所の手前まで 100 m ÷ 0.5 =
    200 s ≥ 180 s → 入る。80 m（160 s）は、まだ。相手がその通路にいない・歩けずにいる間は、入らない。"""
    assert 3.5 / RATE == pytest.approx(180.0)                       # 満杯までの見込みは、式から持つ
    assert W.may_enter(3.5 / RATE, 200.0, True, False)
    assert not W.may_enter(180.0, 160.0, True, False)
    assert not W.may_enter(180.0, 200.0, False, False)
    assert not W.may_enter(180.0, 200.0, True, True)


def test_spots():
    """相手 y = 20 が上へ摘み進む。相手の後ろ = 20 − (1.5115 + 0.05) = 18.4385。相手が 21 へ進めば 19.4385
    （同じだけ付いて行く）。見込んだ場所 25 の先 = 26.5615。相手が入口から横の範囲以内（y = 1.2）なら、後ろは
    −0.3615 → 手前の枕地（入口）。見込んだ場所 39 の先は 40.5615 → 奥の枕地。"""
    assert W.behind_spot(20.0, 1.0, BAND, 40.0) == W.Spot(pytest.approx(18.4385), False)
    assert W.behind_spot(21.0, 1.0, BAND, 40.0).y == pytest.approx(19.4385)
    assert W.beyond_spot(25.0, 1.0, BAND, 40.0) == W.Spot(pytest.approx(26.5615), False)
    assert W.behind_spot(1.2, 1.0, BAND, 40.0) == W.Spot(0.0, True)
    assert W.beyond_spot(39.0, 1.0, BAND, 40.0) == W.Spot(40.0, True)
    assert W.behind_spot(20.0, -1.0, BAND, 40.0).y == pytest.approx(21.5615)


def test_trial_105_scene():
    """試行 105 の場面（幅 1.32・全長 2.023・畝間 2.5）: 台 y = 1.06、相手 y = 0.47 が上へ摘み進み、見込んだ場所
    1.9。先に、相手でない人 y = 2.31。台は相手の先の側（1.06 > 0.47）で、今いる所は摘む範囲の中（止まれない）。
    相手が満杯になるまで 60 s とする。

    ① 見込んだ場所の先 = 1.9 + 1.5615 = 3.4615。道のり 3.4615 − 1.06 = 2.4015 m（4.803 s）。着く所の横
       （3.4615 ± 1.5115）に、相手でない人 2.31 がいる → その人に頼む。その人が失う時間を 10 s とすると、
       見込み = max(60, 4.803) + 10 = 70 s。頼めない人なら ∞（選ばない）。だれもいなければ 60 s。
    ② 相手に、手前の枕地へ出てもらう: 相手が歩く 0.47 ÷ 0.79 = 0.594937 s、台が出る 1.06 ÷ 0.5 = 2.12 s。
       相手は、台が出て来るまで 2.12 − 0.594937 = 1.525063 s 待ち、0.594937 s で戻る → 失う 2.714937 s。
       相手の後ろは 0.47 − 1.5615 < 0 → 枕地（入口）なので、道のりは 1.06 m。見込み = max(60, 2.12) + 2.714937 =
       62.714937 s。
       入り直す入口を奥にすると、1.06 + 渡る 42.5 + 奥の入口から先の待つ所 36.5385 = 80.0985 m（160.197 s）で、
       大きい → 手前の入口。
    ③ 奥の枕地へ出る 38.94 m。同じ入口から先の待つ所へ 36.5385 m: 75.4785 m（150.957 s）+ 待つ所の横の人
       10 s = 160.957 s。渡って手前の入口から: 38.94 + 42.5 + 0 = 81.44 m（162.88 s）。小さい方は 160.957 s
       （その人に頼めなければ、渡る 162.88 s）。
    → 相手でない人に頼む時は ②（62.71 < 70 < 160.96）。だれもいなければ ①（60 < 62.71）。"""
    assert not W.car_is_behind(1.06, 0.47, 1.0)

    def options(others: float) -> list[W.Option]:
        return W.ahead_options(1.06, 0.47, 1.9, 1.0, BAND, 40.0, 0.5, 0.79, 60.0, 1.0,
                               beyond_others_s=others, round_m=42.5)

    a, b, b2, c, c2 = options(10.0)                 # ①・②（同じ入口・渡る）・③（同じ入口・渡る）。比べない
    assert (a.name, b.name, b2.name, c.name, c2.name) == (
        W.BEYOND, W.ASK_PARTNER, W.ASK_PARTNER, W.GO_ROUND, W.GO_ROUND)
    assert (b2.enter_end, c2.enter_end) == (40.0, 0.0)
    assert a.length_m == pytest.approx(2.4015) and a.cost_s == pytest.approx(70.0)
    assert b.length_m == pytest.approx(1.06)
    assert b.person_loss_s == pytest.approx(2.714937, abs=1e-5)
    assert b.cost_s == pytest.approx(62.714937, abs=1e-5)
    assert b.enter_end == 0.0
    assert c.length_m == pytest.approx(75.4785) and c.cost_s == pytest.approx(160.957)
    assert c.enter_end == 40.0
    assert c2.cost_s == pytest.approx(162.88)
    assert options(math.inf)[3].cost_s == math.inf      # 先の待つ所へ入り直す ③ は、その人に頼めなければ選べない
    assert options(math.inf)[0].cost_s == math.inf
    # ② で人が失う時間を、呼び手が渡す形: 30 s なら max(60, 2.12) + 30 = 90 s（上の 2.714937 s の式は使わない）
    given = W.ahead_options(1.06, 0.47, 1.9, 1.0, BAND, 40.0, 0.5, 0.79, 60.0, 1.0,
                            beyond_others_s=10.0, round_m=42.5, partner_loss_s=30.0)[1]
    assert given.person_loss_s == 30.0 and given.cost_s == pytest.approx(90.0)
    # 台が失う時間を渡す形: ① の道で 100 s 待つなら max(60, 4.803 + 100) + 10 = 114.803 s。② の出る道で 80 s
    # 待つなら max(60, 2.12 + 80) + 2.714937 = 84.834937 s
    waits = W.ahead_options(1.06, 0.47, 1.9, 1.0, BAND, 40.0, 0.5, 0.79, 60.0, 1.0,
                            beyond_others_s=10.0, round_m=42.5, beyond_car_s=100.0, out_car_s=80.0)
    assert waits[0].cost_s == pytest.approx(114.803)
    assert waits[1].cost_s == pytest.approx(84.834937, abs=1e-5)


def test_ahead_options_far_from_the_entrance():
    """相手 y = 30（上へ）、見込んだ場所 33、台 y = 31、満杯まで 20 s。
    ① 先 = 34.5615。道のり 3.5615 m（7.123 s）→ max(20, 7.123) = 20 s。
    ② 相手が手前の枕地へ 30 m（37.974684 s）、台が出る 31 m（62 s）。相手は 62 − 37.974684 = 24.025316 s 待ち、
       戻る 37.974684 s → 失う 99.974684 s。道のり 31 + 相手の後ろ 28.4385 = 59.4385 m（118.877 s）。
       見込み = max(20, 118.877) + 99.974684 = 218.851684 s。
       奥の入口から入り直すと 31 + 42.5 + 5.4385 = 78.9385 m（157.877 s）+ 99.974684 = 257.851684 s で、大きい。
    ③ 奥へ 9 m + 同じ入口から先の待つ所へ 5.4385 m = 14.4385 m（28.877 s）→ max(20, 28.877) = 28.877 s。
       渡るなら 9 + 42.5 + 28.4385 = 79.9385 m（159.877 s）。 → ①（20 < 28.877）。
    ① に頼めない人がいれば、先の待つ所は使えないので、③ の渡る方（159.877 < 218.85）。"""
    def options(others: float) -> list[W.Option]:
        return W.ahead_options(31.0, 30.0, 33.0, 1.0, BAND, 40.0, 0.5, 0.79, 20.0, 1.0,
                               beyond_others_s=others, round_m=42.5)

    a, b, b2, c, c2 = options(0.0)
    assert a.cost_s == pytest.approx(20.0)
    assert b.cost_s == pytest.approx(218.851684, abs=1e-5)
    assert b2.cost_s == pytest.approx(257.851684, abs=1e-5)
    assert c.cost_s == pytest.approx(28.877) and c.enter_end == 40.0
    assert c2.cost_s == pytest.approx(159.877) and c2.enter_end == 0.0
    assert options(math.inf)[3].cost_s == math.inf


def test_person_beside_the_wait_spot_is_held_while_the_car_waits():
    """4e の場面: 待つ所の横にいる相手でない人は、台が待つ間ずっと頼まれ続けて摘めない。試行 105 の数字で、
    待つ所 3.4615、相手でない人 2.31（差 1.1515 ≤ 横の範囲 1.5115）。台が着くまで 2.4015 ÷ 0.5 = 4.803 s、
    相手が満杯になるまで 60 s、交換 10 s → その人が失う (60 − 4.803) + 10 = 65.197 s。
    ① の見込み = max(60, 4.803) + 65.197 = 125.197 s > ② の 62.714937 s → ① は選ばれず、②。
    待つ所の横にいない人（y = 6.0。差 2.5385 > 1.5115）は 0 s。"""
    held = W.held_beside_spot_s(60.0, 2.4015 / 0.5, 10.0, 3.4615, 2.31, BAND)
    assert held == pytest.approx(65.197)
    assert W.held_beside_spot_s(60.0, 4.803, 10.0, 3.4615, 6.0, BAND) == 0.0
    opts = W.ahead_options(1.06, 0.47, 1.9, 1.0, BAND, 40.0, 0.5, 0.79, 60.0, 1.0,
                           beyond_others_s=held, round_m=42.5)
    assert opts[0].cost_s == pytest.approx(125.197)


def test_leaving_for_others():
    """場面のテスト（要件 20）の数字: 出て戻る (3.0 + 5.0) ÷ 0.5 = 16.0 s、出る道に人はいない（0 s）。満杯まで
    60 s > 16 s → 出る。満杯まで 10 s なら、出ない。入口で待つ台が 1 台（入口から行き先の手前まで 12 m の往復
    48 s + 交換 10 s = 58 s）いれば、16 + 58 = 74 s ≥ 60 s → 出ない。通り抜ける台は 40 ÷ 0.5 = 80 s。
    待たせているのは、歩けずにいる相手でない人がいるか、入口で待つ台がいる時。"""
    assert W.queued_job_s(12.0, 0.5, 10.0) == pytest.approx(58.0)
    assert W.queued_job_s(0.0, 0.5, 10.0, passes_through=True, row_length_m=40.0) == 80.0
    assert W.keeps_others_waiting(1, 0) and W.keeps_others_waiting(0, 1)
    assert not W.keeps_others_waiting(0, 0)
