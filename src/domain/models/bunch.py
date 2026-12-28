"""果房（収穫の最小単位）の値オブジェクト（純データ）。

Field / Picker / Robot と同じく **データだけ** を持つ。位置はロボ集荷点・viz に使う。
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Bunch:
    """1 果房。位置 (x, y) [m] と質量 mass [kg]。"""

    x: float
    y: float
    mass: float
