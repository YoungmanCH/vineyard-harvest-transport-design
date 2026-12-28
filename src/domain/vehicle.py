"""乗り物の幅の決まり（cea15 混雑。純関数）。計画書 F9 §2.1 の (w1)〜(w7)。長さは m。"""
from __future__ import annotations

import math
from dataclasses import dataclass

EPS = 1e-9


@dataclass(frozen=True)
class Size:
    """機体の外形: 全幅 width・全長 length。"""
    width: float
    length: float


def fits(width: float, pitch: float, side: float) -> bool:
    """(w1) 通路に入れる: w + 2 × side ≤ P。"""
    return width + 2.0 * side <= pitch + EPS


def can_turn(size: Size, headland: float, side: float) -> bool:
    """(w1) 枕地で、その場で回れる: √(w² + L²) + 2 × side ≤ 枕地の幅。"""
    return math.hypot(size.width, size.length) + 2.0 * side <= headland + EPS


def can_turn_radius(radius: float, headland: float, side: float) -> bool:
    """(w1) 枕地で、半径で回れる（cea14。計画 14 §2.9 の 2）: 最小回転半径 + 2 × side ≤ 枕地の幅。"""
    return radius + 2.0 * side <= headland + EPS


def can_pass(w1: float, w2: float, pitch: float, side: float, pass_gap: float) -> bool:
    """(w2) 2 台がすれ違える: w1 + w2 + 2 × side + pass_gap ≤ P。"""
    return w1 + w2 + 2.0 * side + pass_gap <= pitch + EPS


def need(edge: float | None, side: float, gap: float) -> float:
    """(w3) 片側に要る幅: 何も無ければ side、人・箱があれば max(side, 外側の端 + gap)。"""
    return side if edge is None else max(side, edge + gap)


def passes(width: float, left: float | None, right: float | None, pitch: float, side: float,
           gap: float, extra: float = 0.0) -> bool:
    """(w3)(w7) 左に要る幅 + w + Σ(並ぶ台の全幅 + 台の間) + 右に要る幅 ≤ P。extra が Σ の項。"""
    return need(left, side, gap) + width + extra + need(right, side, gap) <= pitch + EPS


def band(size: Size, gap: float) -> float:
    """(w5) 横にいるとみなす範囲（機体の中心から、通路に沿って片側）: L ÷ 2 + gap。"""
    return size.length / 2.0 + gap


def person_edges(aisle: bool, canopy_half: float, work: float, yielded: float
                 ) -> tuple[float, float]:
    """(w3) 人の外側の端（畝の中心線から）: (摘む人, 寄った人)。垣根は 樹冠の半幅 + 人の幅、棚は 人の幅 ÷ 2。"""
    if aisle:
        return canopy_half + work, canopy_half + yielded
    return work / 2.0, yielded / 2.0
