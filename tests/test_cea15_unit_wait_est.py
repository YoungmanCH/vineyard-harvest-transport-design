"""wait_est.py のテスト。期待値は手計算。摘む速さ RATE = 70 kg/h = 70 ÷ 3600 kg/s（0.35 kg = 18 s、0.7 kg = 36 s、
0.1 kg = 5.142857 s）。人の歩く速さ 0.79 m/s。交換 10 s。"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est.wait_est import Person, Stop, dissolve_s, leave_crate_s, leave_range_s

RATE = 70.0 / 3600.0
V = 0.79


def test_walks_out_of_the_range():
    """y = 10 で残り 0.35 kg（18 s）→ 10.5 へ 0.5 m（0.632911 s）→ 0.7 kg（36 s）→ 11.0 へ（0.632911 s）→ 36 s
    → 13.0 へ 2 m（2.531646 s）。範囲 [8, 12] の外に着いた時に終わり: 18 + 0.632911 + 36 + 0.632911 + 36 +
    2.531646 = 93.797468 s。"""
    p = Person(10.0, "PICKING", RATE, 0.35, (Stop(10.5, 0.7), Stop(11.0, 0.7), Stop(13.0, 0.7)))
    assert leave_range_s(p, 8.0, 12.0, 0.0, V, 10.0) == pytest.approx(93.797468, abs=1e-5)


def test_finishes_inside():
    """房が尽きる人は、摘み終えた時: 0.1 kg ÷ RATE = 5.142857 s。交換の途中（残り 4 s）なら 9.142857 s。
    歩いている途中（MOVING）の人は、今の房の残りを数えず、次の房 10.79 へ 0.79 m（1.0 s）+ 0.7 kg（36 s）= 37 s。"""
    assert leave_range_s(Person(10.0, "PICKING", RATE, 0.1), 8.0, 12.0, 0.0, V, 10.0) \
        == pytest.approx(5.142857, abs=1e-5)
    assert leave_range_s(Person(10.0, "EXCHANGING", RATE, 0.1, busy_s=4.0), 8.0, 12.0, 0.0, V,
                         10.0) \
        == pytest.approx(9.142857, abs=1e-5)
    p = Person(10.0, "MOVING", RATE, 0.0, (Stop(10.79, 0.7),))
    assert leave_range_s(p, 8.0, 12.0, 0.0, V, 10.0) == pytest.approx(37.0)


def test_next_bunch_in_another_aisle():
    """次の房がほかの通路: そこへ歩き終えた時。0.35 kg（18 s）+ 道のり 7.9 m ÷ 0.79 = 10 s → 28 s。"""
    p = Person(10.0, "PICKING", RATE, 0.35, (Stop(3.0, 0.7, elsewhere=True, walk_m=7.9),))
    assert leave_range_s(p, 8.0, 12.0, 0.0, V, 10.0) == pytest.approx(28.0)


def test_crate_group():
    """箱 y = 10、横の範囲 0.765（× 2 = 1.53）。人 y = 10.2 で 0.35 kg（18 s）→ 11.0 へ 0.8 m（1.012658 s。箱から
    1.0 m ≤ 1.53 で、まだ中）→ 0.7 kg（36 s）→ 12.0 へ 1 m（1.265823 s。箱から 2.0 m > 1.53）: 56.278481 s。"""
    p = Person(10.2, "PICKING", RATE, 0.35, (Stop(11.0, 0.7), Stop(12.0, 0.7)))
    assert leave_crate_s(p, 10.0, 0.765, V, 10.0) == pytest.approx(56.278481, abs=1e-5)


def test_carrying_people():
    """自分で運ぶ人・運んで戻る人: 範囲の長さ 4 m ÷ 0.79 = 5.063291 s。箱の組では 横の範囲 × 4 = 3.06 m ÷ 0.79 =
    3.873418 s。"""
    for ph in ("SELF_TO_DEPOT", "SELF_RETURN"):
        assert leave_range_s(Person(10.0, ph, RATE), 8.0, 12.0, 0.0, V, 10.0) \
            == pytest.approx(5.063291, abs=1e-5)
    assert leave_crate_s(Person(10.0, "SELF_RETURN", RATE), 10.0, 0.765, V, 10.0) \
        == pytest.approx(3.873418, abs=1e-5)


def test_cannot_be_waited_for():
    """① ロボットを待って立っている人は ∞。向かう台が同じ通路にいて止められていない時だけ、走る 12 s + 交換 10 s =
    22 s。② 乗り物のために歩けない・道を空けている・戻る途中の人は ∞。④ 人のいない組（箱だけ）は ∞。"""
    assert leave_range_s(Person(10.0, "WAITING", RATE), 8.0, 12.0, 0.0, V, 10.0) == math.inf
    assert leave_range_s(Person(10.0, "WAITING", RATE, robot_run_s=12.0), 8.0, 12.0, 0.0, V, 10.0) \
        == pytest.approx(22.0)
    assert leave_range_s(Person(10.0, "PICKING", RATE, 0.1, stuck=True), 8.0, 12.0, 0.0, V, 10.0) \
        == math.inf
    assert dissolve_s([], lambda left: False) == math.inf


def test_person_coming_toward_a_vehicle_that_cannot_pass():
    """③ 機体 y = 14、横の範囲 1.5115。人 y = 10 が 11 → 12 → 13 と摘み進む: 13 は機体から 1.0 m ≤ 1.5115 で、
    手前で止められる → ∞。機体から離れる向き（9 → 7.9。7.9 は、道の範囲 [6.4885, 21.5115] の中）: 摘み終えた時
    18 + 1 ÷ 0.79 + 36 + 1.1 ÷ 0.79 + 36 = 92.658228 s。もう横の範囲にいる人（y = 13。残り 0.1 kg）は
    当たらない: 5.142857 s。y_car を渡さなければ見ない。"""
    band = 1.5115
    near = Person(10.0, "PICKING", RATE, 0.35, (Stop(11.0, 0.7), Stop(12.0, 0.7), Stop(13.0, 0.7)))
    assert leave_range_s(near, 8.0, 20.0, band, V, 10.0, y_car=14.0) == math.inf
    assert leave_range_s(near, 8.0, 20.0, 0.0, V, 10.0) == pytest.approx(
        18 + 3 * 36 + 3 / 0.79, abs=1e-5)                    # 房が尽きて、摘み終えた時（129.797468 s）
    away = Person(10.0, "PICKING", RATE, 0.35, (Stop(9.0, 0.7), Stop(7.9, 0.7)))
    assert leave_range_s(away, 8.0, 20.0, band, V, 10.0, y_car=14.0) \
        == pytest.approx(92.658228, abs=1e-5)
    beside = Person(13.0, "PICKING", RATE, 0.1)
    assert leave_range_s(beside, 8.0, 20.0, band, V, 10.0, y_car=14.0) \
        == pytest.approx(5.142857, abs=1e-5)


def test_review_points_of_bb():
    """読み直し（bb）の 3 件。機体 y = 14、横の範囲 1.5115、中心が通る範囲 [8, 20]（道の範囲 [6.4885, 21.5115]）。
    1. 自分で運ぶ人（y = 10）が機体へ向かって歩く（heading = +1）→ ∞。離れる向き（−1）は、道の範囲の長さ
       12 + 2 × 1.5115 = 15.023 m ÷ 0.79 = 19.016456 s。向きを渡さない（0）と、例外。
    2. 次の房がほかの通路で、この通路を機体の側の枕地（y = 40）から出る → ∞。反対の枕地（y = 0）から出るなら
       0.35 kg（18 s）+ 道のり 7.9 m（10 s）= 28 s。出る枕地を渡さないと、例外。
    3. 境目ちょうど: 次の房が機体からちょうど 1.5115（y = 12.4885）→ 横の範囲の中（以内）→ ∞。人がちょうど
       1.5115（y = 12.4885）にいて、次の房が 13.0 → もう横の範囲にいて、次に機体の側へ歩くので ∞（下の 4）。"""
    band = 1.5115

    def carry(h: float) -> float:
        return leave_range_s(Person(10.0, "SELF_TO_DEPOT", RATE, heading=h), 8.0, 20.0, band, V,
                             10.0, y_car=14.0)

    assert carry(1.0) == math.inf
    assert carry(-1.0) == pytest.approx(19.016456, abs=1e-5)
    with pytest.raises(ValueError):
        carry(0.0)
    with pytest.raises(ValueError):
        leave_range_s(Person(10.0, "PICKING", RATE, 0.35, (Stop(3.0, 0.7, elsewhere=True),)),
                      8.0, 20.0, band, V, 10.0, y_car=14.0)

    def other(exit_y: float) -> float:
        p = Person(10.0, "PICKING", RATE, 0.35,
                   (Stop(3.0, 0.7, elsewhere=True, walk_m=7.9, exit_y=exit_y),))
        return leave_range_s(p, 8.0, 20.0, band, V, 10.0, y_car=14.0)

    assert other(40.0) == math.inf
    assert other(0.0) == pytest.approx(28.0)
    edge = Person(10.0, "PICKING", RATE, 0.35, (Stop(12.4885, 0.7),))
    assert leave_range_s(edge, 8.0, 20.0, band, V, 10.0, y_car=14.0) == math.inf
    at = Person(12.4885, "PICKING", RATE, 0.1, (Stop(13.0, 0.7),))
    assert leave_range_s(at, 8.0, 12.0, band, V, 10.0, y_car=14.0) == math.inf
    # 4.（2e の決め 2026-12-23）もう横にいる人が、次に機体の側へ歩く（上の at: 12.4885 → 13.0）→ ∞。離れる向き
    #    （13.0 → 12.0 → 6.0。道の範囲 [6.4885, 13.5115]）なら、外の房へ歩き終えるまで: 0.1 kg（5.142857 s）+ 1 ÷ 0.79 +
    #    36 s + 外の房 6.0 へ歩き終える 6 ÷ 0.79 = 5.142857 + 1.265823 + 36 + 7.594937 = 50.003617 s。
    #    運ぶ人が、機体の横から機体の側へ歩く（heading = +1）→ ∞。
    off = Person(13.0, "PICKING", RATE, 0.1, (Stop(12.0, 0.7), Stop(6.0, 0.7)))
    assert leave_range_s(off, 8.0, 12.0, band, V, 10.0, y_car=14.0) \
        == pytest.approx(50.003617, abs=1e-5)
    assert leave_range_s(Person(13.0, "SELF_TO_DEPOT", RATE, heading=1.0), 8.0, 12.0, band, V,
                         10.0, y_car=14.0) == math.inf


def test_range_is_the_centre_range_plus_the_band():
    """起点の決め a: 道の範囲 = 機体の中心が通る範囲 ± 横の範囲。中心が通る範囲 [4, 12]、横の範囲 1.5115 →
    [2.4885, 13.5115]。人 y = 10・残り 0.35 kg、次の房 11・12.5・14（各 0.7 kg）。12.5 は中、14 が外:
    18 + 1 ÷ 0.79 + 36 + 1.5 ÷ 0.79 + 36 + 1.5 ÷ 0.79 = 95.063291 s。
    横の範囲 0 なら 12.5 に着いた 57.164557 s。"""
    p = Person(10.0, "PICKING", RATE, 0.35, (Stop(11.0, 0.7), Stop(12.5, 0.7), Stop(14.0, 0.7)))
    assert leave_range_s(p, 4.0, 12.0, 1.5115, V, 10.0) == pytest.approx(95.063291, abs=1e-5)
    assert leave_range_s(p, 4.0, 12.0, 0.0, V, 10.0) == pytest.approx(57.164557, abs=1e-5)


def test_waiting_person_goes_on_picking_after_the_exchange():
    """起点の決め c: ロボットを待つ人（向かう台が同じ通路にいて止められていない）= 走る 2 s + 交換 10 s + 交換の後に
    房をたどって範囲を出るまで。y = 10、範囲 [8, 12]（横の範囲 0）、残り 0.35 kg と房 10.5・11.0・13.0（各 0.7 kg）:
    12 + 93.797468 = 105.797468 s。箱の組（箱 y = 10、横の範囲 0.765）でも同じにたどる: 10.2 にいて残り 0.35 kg、
    房 11.0・12.0 → 12 + 56.278481 = 68.278481 s。"""
    stops = (Stop(10.5, 0.7), Stop(11.0, 0.7), Stop(13.0, 0.7))
    p = Person(10.0, "WAITING", RATE, 0.35, stops, robot_run_s=2.0)
    assert leave_range_s(p, 8.0, 12.0, 0.0, V, 10.0) == pytest.approx(105.797468, abs=1e-5)
    q = Person(10.2, "WAITING", RATE, 0.35, (Stop(11.0, 0.7), Stop(12.0, 0.7)), robot_run_s=2.0)
    assert leave_crate_s(q, 10.0, 0.765, V, 10.0) == pytest.approx(68.278481, abs=1e-5)


def test_group_dissolves_when_the_rest_can_be_passed():
    """人を、離れる見込みの早い順に除き、残りが通れる組になった時。離れる見込み 5.0 s と 93.8 s の 2 人。
    向かい合う 2 人の間だけ通れない機体（残り 1 人以下なら通れる）: 早い方の 5.0 s。
    人 1 人の横も通れない機体（残り 0 人で通れる）: みな出た 93.8 s。初めから通れる組は 0 s。
    遅い方が ∞ の時: 2 人の間だけ通れない機体は 5.0 s、1 人の横も通れない機体は ∞。早い方も ∞ なら ∞。"""
    def pair(left: frozenset[int]) -> bool:
        return len(left) <= 1

    def solo(left: frozenset[int]) -> bool:
        return len(left) == 0

    assert dissolve_s([93.8, 5.0], pair) == 5.0
    assert dissolve_s([93.8, 5.0], solo) == 93.8
    assert dissolve_s([93.8, 5.0], lambda left: True) == 0.0
    assert dissolve_s([math.inf, 5.0], pair) == 5.0
    assert dissolve_s([math.inf, 5.0], solo) == math.inf
    assert dissolve_s([math.inf, math.inf], pair) == math.inf


def test_group_of_three_with_a_named_person():
    """3 人（番号 0・1 が左、2 が右）。左と右が同時にいると通れない機体: 離れる見込み 30・10・20 s。
    10 s に 1 が出ても、0（左）と 2（右）が残る → 20 s に 2 が出て、左だけになり、通れる: 20 s。"""
    def ok(left: frozenset[int]) -> bool:
        return not (left & {0, 1} and left & {2})

    assert dissolve_s([30.0, 10.0, 20.0], ok) == 20.0


def test_person_of_answers_the_same_after_the_memo_is_emptied():
    """房の並びの覚え（速さのための物。use_wait_est.person_of）は、答えに関わらない: 覚えが 4,096 件を越えて
    空にされた tick も、空の覚えから作った時と、同じ人を返す（起点の決め 2026-12-23）。
    畝間 2.0 m の通路 2。人 1 は (3.2, 10.0) で 100 kg の房を摘み、同じ面の次の房は 10.5 と 11.0。人 2 は
    (4.8, 20.0) で同じ形（次の房 20.5 と 21.0）。手で言える値: 人 1 は y = 10.0・摘む相・今の房の残り 100 kg・
    この通路の次の房の y は (10.5, 11.0)。"""
    from tests import _world15 as W
    from src.sim_rt import traffic
    from src.sim_rt.traffic import use_wait_est

    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=1)
    W.walker(w, 1, 3.2, [10.0, 10.5, 11.0], 100.0, 0.0)
    W.walker(w, 2, 4.8, [20.0, 20.5, 21.0], 100.0, 0.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    one = use_wait_est.person_of(w, tr, 1, 0, 2)
    assert (one.y, one.phase, one.pick_left) == (10.0, "PICKING", 100.0)
    assert tuple(s.y for s in one.stops) == (10.5, 11.0)
    for n in range(4097):                        # 覚えを、上限を越える数にする
        tr.stops_memo[(-1, n, 2, 0.0, 0.0)] = ((), ())
    assert len(tr.stops_memo) > 4096
    two = use_wait_est.person_of(w, tr, 2, 0, 2)                 # 覚えに無い人 → 空にしてから入れる
    assert len(tr.stops_memo) == 1
    assert use_wait_est.person_of(w, tr, 1, 0, 2) == one         # 空にされた後も、人 1 は同じ
    tr.stops_memo.clear()
    assert use_wait_est.person_of(w, tr, 2, 0, 2) == two         # 空の覚えから作っても、人 2 は同じ
    assert tuple(s.y for s in two.stops) == (20.5, 21.0)
