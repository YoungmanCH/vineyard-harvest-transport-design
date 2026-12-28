"""gates.py のテスト（要件 (l3)(h7)）。期待値は手計算（式と数字を docstring に書く）。

機体（§3 の表）: w038 = 0.38 × 0.53、w060 = 0.60 × 0.89、w132 = 1.32 × 2.023。
設定の値: 乗り物どうしの間 0.5、速さ 0.5 m/s。
"""
from __future__ import annotations

import pytest

from src.sim_rt.traffic.est import gates as g

CAR_GAP = 0.5
SPEED = 0.5


# ===== (l3) =====
@pytest.mark.parametrize("length, pitch", [(0.53, 1.03), (0.89, 1.39), (2.023, 2.523)])
def test_queue_pitch(length: float, pitch: float) -> None:
    """全長 + 0.5: 0.53 + 0.5 = 1.03、0.89 + 0.5 = 1.39、2.023 + 0.5 = 2.523。"""
    assert g.queue_pitch(length, CAR_GAP) == pytest.approx(pitch, abs=1e-12)


def test_queue_reach() -> None:
    """台数 ×（全長 + 0.5）: 4 × 2.523 = 10.092、2 × 1.39 = 2.78、1 × 1.03 = 1.03。"""
    assert g.queue_reach(4, 2.023, CAR_GAP) == pytest.approx(10.092, abs=1e-12)
    assert g.queue_reach(2, 0.89, CAR_GAP) == pytest.approx(2.78, abs=1e-12)
    assert g.queue_reach(1, 0.53, CAR_GAP) == pytest.approx(1.03, abs=1e-12)


def test_queue_joins_boundary() -> None:
    """w060・2 台: 手前 2.78 m 以内で入る。2.78 ちょうどは入る、2.79 は入らない、0 は入る。"""
    assert g.queue_joins(2.78, 2, 0.89, CAR_GAP)
    assert not g.queue_joins(2.79, 2, 0.89, CAR_GAP)
    assert g.queue_joins(0.0, 2, 0.89, CAR_GAP)


def test_queue_spot_behind_previous() -> None:
    """入口 x = 10.0、w060（1 台分 1.39）。

    x の大きい側から: 順番 0 → 10.0、1 → 10.0 + 1.39 = 11.39、2 → 10.0 + 2.78 = 12.78。
    x の小さい側から: 順番 1 → 10.0 − 1.39 = 8.61。
    w132（1 台分 2.523）・小さい側・順番 3 → 10.0 − 7.569 = 2.431。
    """
    assert g.queue_spot(10.0, 15.0, 0, 0.89, CAR_GAP) == pytest.approx(10.0, abs=1e-12)
    assert g.queue_spot(10.0, 15.0, 1, 0.89, CAR_GAP) == pytest.approx(11.39, abs=1e-12)
    assert g.queue_spot(10.0, 15.0, 2, 0.89, CAR_GAP) == pytest.approx(12.78, abs=1e-12)
    assert g.queue_spot(10.0, 2.0, 1, 0.89, CAR_GAP) == pytest.approx(8.61, abs=1e-12)
    assert g.queue_spot(10.0, 2.0, 3, 2.023, CAR_GAP) == pytest.approx(2.431, abs=1e-12)


def test_queue_spots_do_not_overlap() -> None:
    """同じ側の隣り合う順番の差は 1 台分（1.39）= 全長 0.89 + 間 0.5。機体の端どうしは 0.5 m 空く。

    反対の側から来た順番 1 の台（8.61）と、先頭（10.0）の差も 1.39。
    """
    spots = [g.queue_spot(10.0, 15.0, i, 0.89, CAR_GAP) for i in range(4)]
    for a, b in zip(spots, spots[1:]):
        assert b - a == pytest.approx(1.39, abs=1e-12)
        assert (b - a) - 0.89 == pytest.approx(0.5, abs=1e-12)
    assert 10.0 - g.queue_spot(10.0, 2.0, 1, 0.89, CAR_GAP) == pytest.approx(1.39, abs=1e-12)


def test_queue_spot_rejects_bad_arguments() -> None:
    """順番 −1 は受けない。"""
    with pytest.raises(ValueError):
        g.queue_spot(10.0, 15.0, -1, 0.89, CAR_GAP)


def test_queue_two_sides_share_one_order() -> None:
    """決め 1: 順番は入口ごとに 1 本。止まる所は、自分の来た側へ、自分の順番 × 1 台分。

    入口 x = 10.0、w060（1 台分 1.39）。順番 0 は小さい側（x = 2）から → 10.0。
    順番 1 は大きい側（x = 15）から → 10.0 + 1.39 = 11.39（10.0 ではない）。
    順番 2 は小さい側から → 10.0 − 2.78 = 7.22（8.61 ではない）。
    """
    assert g.queue_spot(10.0, 2.0, 0, 0.89, CAR_GAP) == pytest.approx(10.0, abs=1e-12)
    assert g.queue_spot(10.0, 15.0, 1, 0.89, CAR_GAP) == pytest.approx(11.39, abs=1e-12)
    assert g.queue_spot(10.0, 2.0, 2, 0.89, CAR_GAP) == pytest.approx(7.22, abs=1e-12)


def test_queue_side_is_current_side() -> None:
    """並ぶ側は、台の今の x の側: 入口 x = 10.0 で、x = 15 → +1、x = 2 → −1。"""
    assert g.queue_side(10.0, 15.0) == 1
    assert g.queue_side(10.0, 2.0) == -1


def test_queue_spot_never_behind_current_position() -> None:
    """決め（下がらない）: 今の位置が、並ぶ所より入口に近ければ、今の位置で止まる。

    入口 x = 10.0、w060（1 台分 1.39）、順番 1 の並ぶ所は 11.39（大きい側）・8.61（小さい側）。
    今 x = 10.5（入口まで 0.5 < 1.39）→ 10.5。今 x = 9.2（0.8 < 1.39）→ 9.2。
    今 x = 10.0（入口の点。0 < 1.39）→ 10.0。
    今 x = 11.39（ちょうど並ぶ所）→ 11.39。今 x = 12.0（0.61 手前）→ 11.39 へ進む。
    順番 2（並ぶ所 12.78）で今 x = 11.39（順番 1 の所にいた台が、順番を下げた時）→ 11.39。
    順番 0 は、どこからでも入口の点 10.0。
    """
    assert g.queue_spot(10.0, 10.5, 1, 0.89, CAR_GAP) == pytest.approx(10.5, abs=1e-12)
    assert g.queue_spot(10.0, 9.2, 1, 0.89, CAR_GAP) == pytest.approx(9.2, abs=1e-12)
    assert g.queue_spot(10.0, 10.0, 1, 0.89, CAR_GAP) == pytest.approx(10.0, abs=1e-12)
    assert g.queue_spot(10.0, 11.39, 1, 0.89, CAR_GAP) == pytest.approx(11.39, abs=1e-12)
    assert g.queue_spot(10.0, 12.0, 1, 0.89, CAR_GAP) == pytest.approx(11.39, abs=1e-12)
    assert g.queue_spot(10.0, 11.39, 2, 0.89, CAR_GAP) == pytest.approx(11.39, abs=1e-12)
    assert g.queue_spot(10.0, 10.5, 0, 0.89, CAR_GAP) == pytest.approx(10.0, abs=1e-12)


def test_queue_joins_uses_cars_in_trial() -> None:
    """決め 3: 台数は、その試行の台の数。w132（1 台分 2.523）で、手前 5.0 m にいる台。

    1 台の試行: 2.523 < 5.0 → 入らない。2 台: 5.046 ≥ 5.0 → 入る。4 台: 10.092 ≥ 5.0 → 入る。
    """
    assert not g.queue_joins(5.0, 1, 2.023, CAR_GAP)
    assert g.queue_joins(5.0, 2, 2.023, CAR_GAP)
    assert g.queue_joins(5.0, 4, 2.023, CAR_GAP)


# ===== (h7) =====
def test_return_s_depot_side() -> None:
    """入った側が拠点の側: 用を済ませた所 y = 30、入口 y = 0 → 30 ÷ 0.5 = 60 s。"""
    assert g.return_s(30.0, 0.0, SPEED, True, 100.0) == pytest.approx(60.0, abs=1e-12)


def test_return_s_far_side() -> None:
    """入った側が拠点の側でない: y = 30 から入口 y = 100 へ 70 ÷ 0.5 = 140 s、
    + ほかの通路を 1 本渡る 100 ÷ 0.5 = 200 s → 340 s。"""
    assert g.return_s(30.0, 100.0, SPEED, False, 100.0) == pytest.approx(340.0, abs=1e-12)
