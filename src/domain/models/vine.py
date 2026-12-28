"""樹（株）の集約: 幹位置＋自分が実らせた果房群（純データ）。

「1 本の樹が複数の果房を持つ」を素直に表す。位置がそのまま幹なので独立 Trunk 型は作らない。
収量は果房質量の和（単一ソース）。
"""
from __future__ import annotations
from dataclasses import dataclass

from .bunch import Bunch


@dataclass(frozen=True)
class Vine:
    """植えた樹 1 本。位置 (x, y)＝幹 [m]、bunches＝収穫順の果房群。"""

    x: float
    y: float
    bunches: tuple[Bunch, ...]

    @property
    def yield_kg(self) -> float:
        """この樹の収量 [kg]＝果房質量の和。"""
        return sum(b.mass for b in self.bunches)
