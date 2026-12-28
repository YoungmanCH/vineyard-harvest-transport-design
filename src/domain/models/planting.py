"""植栽（圃場の物理オブジェクト集合: 樹・通路）の純データ。

viz / ナビの単一ソース。樹は各々が果房を持ち、走行は通路 (lane_xs) に拘束される。
"""
from __future__ import annotations
from dataclasses import dataclass

from .bunch import Bunch
from .vine import Vine


@dataclass(frozen=True)
class Planting:
    """1 圃場の物理世界。vines（各々が果房を持つ）・走行可能な通路の x。"""

    vines: tuple[Vine, ...]
    lane_xs: tuple[float, ...]

    @property
    def bunches(self) -> tuple[Bunch, ...]:
        """全樹の果房を収穫順で平坦化した列。"""
        return tuple(b for v in self.vines for b in v.bunches)
