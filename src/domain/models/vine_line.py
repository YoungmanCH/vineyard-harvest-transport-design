"""仕立てが宣言する「樹を植える線」（純データ）。

仕立てで本当に違うのはこの線の集合だけ（grid/株間/支柱/通路は共通）。世界づくりは layout.build_planting が
この線から組む。overhead=畝中心1線・全量／vsp=畝中心±δ の2線・各半量。
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class VineLine:
    """樹を植える1本の線。dx=畝中心からのオフセット[m]、yield_factor=この線が持つ1株収量の割合。"""

    dx: float
    yield_factor: float
