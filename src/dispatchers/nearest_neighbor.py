"""最近傍割当: 集荷拠点から最も近い待ち要求を処理する反応型。共通の貪欲割当は ReactiveBase。"""
from __future__ import annotations

from .base import ReactiveBase
from ..sim import Engine
from ..sim.state import PickerRuntime


class NearestNeighbor(ReactiveBase):
    name = "nearest_neighbor"

    def _select(self, sim: Engine, pending: list[PickerRuntime]) -> PickerRuntime:
        """集荷拠点から最も近い待ち要求を選ぶ（同距離は pid 昇順で決定的）。"""
        return min(pending, key=lambda p: (sim.state.depot_distance(p), p.pid))
