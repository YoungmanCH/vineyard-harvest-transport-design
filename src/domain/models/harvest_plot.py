"""作業範囲の値オブジェクト（純データ）: 畝セグメント RowSeg と作業者1人ぶんの割り当て HarvestPlot。

Field / Picker / Robot と同じく **データだけ** を持つ。"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RowSeg:
    """作業者が1畝で担当する区間。x=畝の座標、[y0, y1]=畝内の縦区間 [m]。

    y 区間を任意にとれるため、1畝まるごと（y0=0, y1=H）も 1/2畝（y1=H/2）も同じ型で表せる。
    """

    x: float
    y0: float
    y1: float

    @property
    def length(self) -> float:
        """この区間の長さ [m]（= 歩く距離・収量計算の元）。"""
        return self.y1 - self.y0


@dataclass(frozen=True)
class HarvestPlot:
    """作業者1人ぶんの収穫割り当て（順序付き畝セグメント＋総収量）の純データ。

    segs を蛇行で歩いた実位置・進捗は layout.position / layout.progress が計算する。
    """

    segs: tuple[RowSeg, ...]
    yield_kg: float
