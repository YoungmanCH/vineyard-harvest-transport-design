"""圃場モデル: 幾何データのみ（不変）。

Field は寸法・座標を持つだけ。距離・分割・平均距離などの計算は空間計算層 (geometry.py)・
作業範囲の分割は layout、入力検証は config 層が担う。設計: docs/field_model.md。
"""
from __future__ import annotations
from dataclasses import dataclass

Coordinate = tuple[float, float]   # (x, y) の点 [m]


@dataclass(frozen=True)
class Field:
    """v1 圃場モデルの幾何データ（矩形の 2D 平面。寸法・座標のみ）。

    フィールド（括弧内は単位）:
        W      (m)  圃場の幅（列が並ぶ短辺方向）
        H      (m)  圃場の長さ（列が走る長辺方向）
        depot  (m)  集荷拠点座標 (x, y)（デフォルト (0.0, 0.0) ＝ 圃場端の角）
        aisles (m)  畝を途中で区切る横断用の通路の y（昇順。両端の枕地 0・H は含めない。空＝横断用の通路なし・cea03b）
        aisle_width (m)  横断用の通路の幅。その中心から幅の半分より内側には果房を実らせない（0＝果房は減らない・cea03b）
    """

    W: float
    H: float
    depot: Coordinate = (0.0, 0.0)
    aisles: tuple[float, ...] = ()
    aisle_width: float = 0.0
