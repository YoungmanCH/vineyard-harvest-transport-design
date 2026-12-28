"""cea15-4（手収穫の葡萄畑の、乗り物のすれ違い・混雑）: 幅の決まりの純関数（src/domain/vehicle.py）。

計画は CEA/experiments/projects/15-sim-fixes/F9-passing-congestion.md。要件は §2.1 の (w1)〜(w7)。
期待値は、§3 の 3 つの表（機体の表・人と箱の横に要る幅・2 台が並ぶ時）の数字の全部と、表の下の
読み方（畝間 2.0 m・2.5 m で通れる・通れない）。数字は、表から写し、下の手計算で確かめた
（関数を呼んで作っていない）。

使う値（§2.1）: 畝の中心線から空ける side = 0.3、人・箱から空ける gap = 0.5、2 台の間 pass_gap = 0.5、
樹冠の半幅 0.15、人の幅（摘む 0.6・寄る 0.25）、箱の短い辺（20 kg 0.364・10 kg 0.345）、枕地 4.0。

片側に要る幅（(w3)）の手計算:
  何も無い    0.3
  摘む人      外側の端 0.15 + 0.6 = 0.75   → max(0.3, 0.75 + 0.5) = 1.25
  寄った人    外側の端 0.15 + 0.25 = 0.40  → max(0.3, 0.40 + 0.5) = 0.9
  箱 20 kg    外側の端 0.364               → max(0.3, 0.364 + 0.5) = 0.864
  箱 10 kg    外側の端 0.345               → max(0.3, 0.345 + 0.5) = 0.845
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import NamedTuple

import pytest

from src.domain import vehicle
from src.domain.vehicle import Size

SIDE = 0.3          # 畝の中心線から左右に空ける幅
GAP = 0.5           # 人・箱から空ける幅
PASS_GAP = 0.5      # 2 台の間
HEADLAND = 4.0      # 枕地の幅
PICK = 0.75         # 摘む人の外側の端（0.15 + 0.6）
YIELD = 0.40        # 樹冠に寄った人の外側の端（0.15 + 0.25）
C20 = 0.364         # 20 kg の箱の外側の端（箱の短い辺）
C10 = 0.345         # 10 kg の箱の外側の端
STEP = 0.001        # 表の数字の刻み（これだけ狭い畝間では、通れない）
T, F = True, False


class Body(NamedTuple):
    """機体の表（§3）の 1 行。"""
    name: str
    width: float        # 全幅 w
    length: float       # 全長 L
    band: float         # 横の範囲（L ÷ 2 + 0.5）
    pass_pitch: float   # すれ違いに要る畝間（2w + 1.1）
    pass_20: bool       # 畝間 2.0 m で、すれ違える
    pass_25: bool       # 畝間 2.5 m で、すれ違える
    turn: float         # 対角線 + 0.6（表の下の読み方。小数 3 桁に丸めた値）


# 手計算:
#   w038  横 0.53 ÷ 2 + 0.5 = 0.765    すれ違い 2 × 0.38 + 1.1 = 1.86（≤ 2.0、≤ 2.5）
#         対角線 √(0.1444 + 0.2809) = √0.4253 = 0.65215（0.65215² = 0.4252996） → + 0.6 = 1.252
#   w060  横 0.89 ÷ 2 + 0.5 = 0.945    すれ違い 2 × 0.60 + 1.1 = 2.30（> 2.0、≤ 2.5）
#         対角線 √(0.36 + 0.7921) = √1.1521 = 1.07336（1.0733² = 1.15197、1.0734² = 1.15219）
#         → + 0.6 = 1.673
#   w132  横 2.023 ÷ 2 + 0.5 = 1.5115  すれ違い 2 × 1.32 + 1.1 = 3.74（> 2.0、> 2.5）
#         対角線 √(1.7424 + 4.092529) = √5.834929 = 2.41556（2.4155² = 5.83464、2.4156² = 5.83512）
#         → + 0.6 = 3.016
BODIES = (
    Body("w038", 0.38, 0.53, 0.765, 1.86, T, T, 1.252),
    Body("w060", 0.60, 0.89, 0.945, 2.30, F, T, 1.673),
    Body("w132", 1.32, 2.023, 1.5115, 3.74, F, F, 3.016),
)


class Beside(NamedTuple):
    """「横に要る幅」の表（§3）の 1 行。要る幅 = const + (others + 1) × w。"""
    name: str
    left: float | None           # 左にいる相手の外側の端（いなければ None）
    right: float | None          # 右にいる相手の外側の端
    others: int                  # 同じ所に並ぶ、ほかの台の数
    const: float                 # 表の式の定数（左に要る幅 + 右に要る幅 + others × 0.5）
    widths: tuple[float, ...]    # 表の数字（機体の幅の順）
    at_20: tuple[bool, ...]      # 畝間 2.0 m で通れる（表の数字 ≤ 2.0）
    at_25: tuple[bool, ...]      # 畝間 2.5 m で通れる（表の数字 ≤ 2.5）


# 人・箱の横に要る幅（1 台。w = 0.38・0.60・1.32）。手計算:
#   片側に摘む人          1.25 + w + 0.3 = 1.55 + w   → 1.93・2.15・2.87
#   片側の人が寄る        0.9 + w + 0.3 = 1.2 + w     → 1.58・1.80・2.52
#   両側の人が寄る        0.9 + w + 0.9 = 1.8 + w     → 2.18・2.40・3.12
#   片側に箱 20 kg        0.864 + w + 0.3 = 1.164 + w → 1.544・1.764・2.484
#   片側に箱 10 kg        0.845 + w + 0.3 = 1.145 + w → 1.525・1.745・2.465
#   両側に箱 20 kg        0.864 × 2 = 1.728 + w       → 2.108・2.328・3.048
#   両側に箱 10 kg        0.845 × 2 = 1.690 + w       → 2.070・2.290・3.010
#   寄る人と向かいに 20 kg  0.9 + 0.864 = 1.764 + w   → 2.144・2.364・3.084
#   寄る人と向かいに 10 kg  0.9 + 0.845 = 1.745 + w   → 2.125・2.345・3.065
ONE = (
    Beside("片側に摘む人", PICK, None, 0, 1.55, (1.93, 2.15, 2.87), (T, F, F), (T, T, F)),
    Beside("片側の人が寄る", YIELD, None, 0, 1.2, (1.58, 1.80, 2.52), (T, T, F), (T, T, F)),
    Beside("両側の人が寄る", YIELD, YIELD, 0, 1.8, (2.18, 2.40, 3.12), (F, F, F), (T, T, F)),
    Beside("片側に箱20", C20, None, 0, 1.164, (1.544, 1.764, 2.484), (T, T, F), (T, T, T)),
    Beside("片側に箱10", C10, None, 0, 1.145, (1.525, 1.745, 2.465), (T, T, F), (T, T, T)),
    Beside("両側に箱20", C20, C20, 0, 1.728, (2.108, 2.328, 3.048), (F, F, F), (T, T, F)),
    Beside("両側に箱10", C10, C10, 0, 1.690, (2.070, 2.290, 3.010), (F, F, F), (T, T, F)),
    Beside("寄る人と箱20", YIELD, C20, 0, 1.764, (2.144, 2.364, 3.084), (F, F, F), (T, T, F)),
    Beside("寄る人と箱10", YIELD, C10, 0, 1.745, (2.125, 2.345, 3.065), (F, F, F), (T, T, F)),
)

# 人・箱の横に、2 台が並ぶ時に要る幅（(w7)。w = 0.38・0.60。2w = 0.76・1.20、3w = 1.14・1.80）。手計算:
#   相手なし（2 台）      0.3 + 0.3 + 0.5 = 1.1 + 2w      → 1.86・2.30
#   片側に摘む人          1.25 + 0.3 + 0.5 = 2.05 + 2w    → 2.81・3.25
#   片側の人が寄る        0.9 + 0.3 + 0.5 = 1.7 + 2w      → 2.46・2.90
#   片側に箱 20 kg        0.864 + 0.3 + 0.5 = 1.664 + 2w  → 2.424・2.864
#   片側に箱 10 kg        0.845 + 0.3 + 0.5 = 1.645 + 2w  → 2.405・2.845
#   両側の人が寄る        0.9 + 0.9 + 0.5 = 2.3 + 2w      → 3.06・3.50
#   寄る人と向かいに 20 kg  0.9 + 0.864 + 0.5 = 2.264 + 2w → 3.024・3.464
#   寄る人と向かいに 10 kg  0.9 + 0.845 + 0.5 = 2.245 + 2w → 3.005・3.445
#   両側に箱 20 kg        1.728 + 0.5 = 2.228 + 2w        → 2.988・3.428
#   両側に箱 10 kg        1.690 + 0.5 = 2.190 + 2w        → 2.950・3.390
#   相手なし（3 台）      0.3 + 0.3 + 2 × 0.5 = 1.6 + 3w  → 2.74・3.40
# 幅 0.60 m・畝間 2.0 m は、すれ違えない組（表の 3 組の外）。式の値は、どの行も 2.0 を超える。
TWO = (
    Beside("相手なし2台", None, None, 1, 1.1, (1.86, 2.30), (T, F), (T, T)),
    Beside("片側に摘む人", PICK, None, 1, 2.05, (2.81, 3.25), (F, F), (F, F)),
    Beside("片側の人が寄る", YIELD, None, 1, 1.7, (2.46, 2.90), (F, F), (T, F)),
    Beside("片側に箱20", C20, None, 1, 1.664, (2.424, 2.864), (F, F), (T, F)),
    Beside("片側に箱10", C10, None, 1, 1.645, (2.405, 2.845), (F, F), (T, F)),
    Beside("両側の人が寄る", YIELD, YIELD, 1, 2.3, (3.06, 3.50), (F, F), (F, F)),
    Beside("寄る人と箱20", YIELD, C20, 1, 2.264, (3.024, 3.464), (F, F), (F, F)),
    Beside("寄る人と箱10", YIELD, C10, 1, 2.245, (3.005, 3.445), (F, F), (F, F)),
    Beside("両側に箱20", C20, C20, 1, 2.228, (2.988, 3.428), (F, F), (F, F)),
    Beside("両側に箱10", C10, C10, 1, 2.190, (2.950, 3.390), (F, F), (F, F)),
    Beside("相手なし3台", None, None, 2, 1.6, (2.74, 3.40), (F, F), (F, F)),
)

W_ALL = (0.38, 0.60, 1.32)
W_PASS = (0.38, 0.60)


def _check(row: Beside, machine_widths: tuple[float, ...]) -> None:
    """表の 1 行を照らす: 表の式と数字、need() の足し算、passes() の境目、畝間 2.0・2.5 m の合否。"""
    cells = zip(machine_widths, row.widths, row.at_20, row.at_25, strict=True)
    for w, value, at_20, at_25 in cells:
        extra = row.others * (w + PASS_GAP)                      # (w7) Σ（並ぶ台の全幅 + 0.5）
        assert value == pytest.approx(row.const + (row.others + 1) * w, abs=1e-9)   # 表の式 = 表の数字
        for left, right in ((row.left, row.right), (row.right, row.left)):   # 左右を入れ替えても同じ
            total = vehicle.need(left, SIDE, GAP) + w + extra + vehicle.need(right, SIDE, GAP)
            assert total == pytest.approx(value, abs=1e-9)
            assert vehicle.passes(w, left, right, value, SIDE, GAP, extra)            # ちょうどは通れる
            assert not vehicle.passes(w, left, right, value - STEP, SIDE, GAP, extra)
            assert vehicle.passes(w, left, right, 2.0, SIDE, GAP, extra) is at_20
            assert vehicle.passes(w, left, right, 2.5, SIDE, GAP, extra) is at_25
            if row.others == 0:                                  # extra を書かなければ 0（1 台）
                assert vehicle.passes(w, left, right, value, SIDE, GAP)
                assert not vehicle.passes(w, left, right, value - STEP, SIDE, GAP)


def test_size_is_frozen() -> None:
    """Size は、作った後で変えられない（frozen）。"""
    size = Size(0.38, 0.53)
    assert (size.width, size.length) == (0.38, 0.53)
    with pytest.raises(FrozenInstanceError):
        size.width = 0.60   # type: ignore[misc]


def test_person_edges() -> None:
    """(w3) 人の外側の端。垣根: 0.15 + 0.6 = 0.75、0.15 + 0.25 = 0.40。棚: 0.6 ÷ 2 = 0.3、0.25 ÷ 2 = 0.125。"""
    assert vehicle.person_edges(True, 0.15, 0.6, 0.25) == pytest.approx((PICK, YIELD), abs=1e-12)
    assert vehicle.person_edges(False, 0.15, 0.6, 0.25) == pytest.approx((0.3, 0.125), abs=1e-12)


def test_need() -> None:
    """(w3) 片側に要る幅。何も無い 0.3、摘む人 1.25、寄った人 0.9、箱 0.864・0.845（冒頭の手計算）。

    棚の人: 摘む 0.3 + 0.5 = 0.8、寄る 0.125 + 0.5 = 0.625。
    max の、side が勝つ側: 端 0.1・空ける幅 0.1 なら 0.1 + 0.1 = 0.2 < 0.3 なので 0.3。
    """
    assert vehicle.need(None, SIDE, GAP) == 0.3
    assert vehicle.need(PICK, SIDE, GAP) == pytest.approx(1.25, abs=1e-12)
    assert vehicle.need(YIELD, SIDE, GAP) == pytest.approx(0.9, abs=1e-12)
    assert vehicle.need(C20, SIDE, GAP) == pytest.approx(0.864, abs=1e-12)
    assert vehicle.need(C10, SIDE, GAP) == pytest.approx(0.845, abs=1e-12)
    assert vehicle.need(0.3, SIDE, GAP) == pytest.approx(0.8, abs=1e-12)
    assert vehicle.need(0.125, SIDE, GAP) == pytest.approx(0.625, abs=1e-12)
    assert vehicle.need(0.1, SIDE, 0.1) == 0.3


@pytest.mark.parametrize("body", BODIES, ids=[b.name for b in BODIES])
def test_body_table(body: Body) -> None:
    """機体の表: 横の範囲 (w5)、通路に入れる (w1)、すれ違いに要る畝間 (w2)、枕地 4.0 m (w1)(w2)。

    通路に入れる: w + 0.6 = 0.98・1.20・1.92。どれも 2.0 以下（畝間 2.0・2.5 m のどちらにも入れる）。
    すれ違い: 表の値ちょうどの畝間ですれ違え、0.001 m 狭いとすれ違えない。枕地 4.0 m では全部すれ違える。
    その場で回る: 対角線 + 0.6 は、表の値（小数 3 桁）± 0.0005 の中にあり、4.0 以下。
    """
    size = Size(body.width, body.length)
    w = body.width
    assert vehicle.band(size, GAP) == pytest.approx(body.band, abs=1e-12)
    assert vehicle.fits(w, w + 0.6, SIDE) and not vehicle.fits(w, w + 0.6 - STEP, SIDE)
    assert vehicle.fits(w, 2.0, SIDE) and vehicle.fits(w, 2.5, SIDE)
    assert body.pass_pitch == pytest.approx(2.0 * w + 1.1, abs=1e-9)          # 表の式 = 表の数字
    assert vehicle.can_pass(w, w, body.pass_pitch, SIDE, PASS_GAP)
    assert not vehicle.can_pass(w, w, body.pass_pitch - STEP, SIDE, PASS_GAP)
    assert vehicle.can_pass(w, w, 2.0, SIDE, PASS_GAP) is body.pass_20
    assert vehicle.can_pass(w, w, 2.5, SIDE, PASS_GAP) is body.pass_25
    assert vehicle.can_pass(w, w, HEADLAND, SIDE, PASS_GAP)
    assert vehicle.can_turn(size, body.turn + 0.0005, SIDE)
    assert not vehicle.can_turn(size, body.turn - 0.0005, SIDE)
    assert vehicle.can_turn(size, HEADLAND, SIDE)


def test_fits_limit() -> None:
    """(w1) 畝間 2 m なら全幅 1.4 m まで: 1.4 + 0.6 = 2.0 は入れる。1.401 + 0.6 = 2.001 は入れない。"""
    assert vehicle.fits(1.4, 2.0, SIDE)
    assert not vehicle.fits(1.401, 2.0, SIDE)


def test_tolerance() -> None:
    """比べは「≤ P + 1e-9」: 要る幅より 5e-10 狭い所は通れる。2e-9 狭い所は通れない（4 つの比べの全部）。

    要る幅の手計算: 通路に入る 1.4 + 0.6 = 2.0。すれ違い 0.45 + 0.45 + 0.6 + 0.5 = 2.0。
    横を通る 0.3 + 1.4 + 0.3 = 2.0。その場で回る √(0.3² + 0.4²) + 0.6 = 0.5 + 0.6 = 1.1。
    """
    for short, ok in ((5e-10, True), (2e-9, False)):
        assert vehicle.fits(1.4, 2.0 - short, SIDE) is ok
        assert vehicle.can_pass(0.45, 0.45, 2.0 - short, SIDE, PASS_GAP) is ok
        assert vehicle.passes(1.4, None, None, 2.0 - short, SIDE, GAP) is ok
        assert vehicle.can_turn(Size(0.3, 0.4), 1.1 - short, SIDE) is ok


def test_can_pass_uses_both_widths() -> None:
    """(w2)(w7) 幅の違う 2 台（表に無い組。2 台目の幅を使う事の確かめ）。

    0.38 + 0.60 + 2 × 0.3 + 0.5 = 2.08。畝間 2.08 ですれ違え、2.079 ですれ違えない。順を替えても同じ。
    (w7) の式でも同じ: 0.3 + 0.38 + (0.60 + 0.5) + 0.3 = 2.08。
    """
    for a, b in ((0.38, 0.60), (0.60, 0.38)):
        assert vehicle.can_pass(a, b, 2.08, SIDE, PASS_GAP)
        assert not vehicle.can_pass(a, b, 2.079, SIDE, PASS_GAP)
        assert vehicle.passes(a, None, None, 2.08, SIDE, GAP, b + PASS_GAP)
        assert not vehicle.passes(a, None, None, 2.079, SIDE, GAP, b + PASS_GAP)


@pytest.mark.parametrize("row", ONE, ids=[r.name for r in ONE])
def test_beside_one_vehicle(row: Beside) -> None:
    """人・箱の横に要る幅（1 台。(w3)）。期待値と手計算は、上の ONE の表。

    読み方（§3）: 畝間 2.0 m で、幅 1.32 m は人 1 人・箱 1 つの横も通れない。0.38・0.60 m は、
    片側の人（0.60 m は人が寄れば）・片側の箱の横は通れ、両側の相手の間は通れない。
    畝間 2.5 m で、幅 1.32 m は片側の人が寄っても通れず（2.52）、箱 1 つの横は通れる（2.484・2.465）。
    0.38・0.60 m は、この表のどの行も通れる。
    """
    _check(row, W_ALL)


@pytest.mark.parametrize("row", TWO, ids=[r.name for r in TWO])
def test_beside_two_vehicles(row: Beside) -> None:
    """人・箱の横に 2 台（最後の行は 3 台）が並ぶ時に要る幅（(w7)）。期待値と手計算は、上の TWO の表。

    読み方（§3）: 幅 0.38 m・畝間 2.0 m と、幅 0.60 m・畝間 2.5 m は、人 1 人・箱 1 つの横でも並べない。
    幅 0.38 m・畝間 2.5 m は、片側の寄った人（2.46）・箱 1 つ（2.424・2.405）の横なら並べ、両側に
    相手がいる所（3.06・3.024・3.005・2.988・2.950）では並べない。3 台は、どの組でも並べない（2.74・3.40）。
    """
    _check(row, W_PASS)


@pytest.mark.parametrize("body", BODIES[:2], ids=[b.name for b in BODIES[:2]])
def test_no_one_beside_is_same_as_can_pass(body: Body) -> None:
    """(w7) 人・箱が横にいない所の 2 台は、(w2) と同じ式（0.3 + w + (w + 0.5) + 0.3 = 2w + 1.1）。"""
    w = body.width
    for pitch in (2.0, 2.5, HEADLAND, body.pass_pitch, body.pass_pitch - STEP):
        lined = vehicle.passes(w, None, None, pitch, SIDE, GAP, w + PASS_GAP)
        assert lined is vehicle.can_pass(w, w, pitch, SIDE, PASS_GAP)
