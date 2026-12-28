"""FIFO 割当: 要求を受信順（古い順）に処理する反応型。共通の貪欲割当は ReactiveBase。"""
from __future__ import annotations

from .base import ReactiveBase
from ..sim import Engine
from ..sim.state import PickerRuntime


class Fifo(ReactiveBase):
    name = "fifo"

    def _select(self, sim: Engine, pending: list[PickerRuntime]) -> PickerRuntime:
        """要求発生が最も古い待ち要求を選ぶ（同時刻は pid 昇順で決定的）。"""
        return min(pending, key=lambda p: (sim.state.request_time_of(p), p.pid))
