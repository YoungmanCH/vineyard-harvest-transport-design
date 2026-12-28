"""self_transport（自己運搬）: 全箱を作業者が自分で集荷拠点へ運ぶ方式。

ロボットを使わず、満杯になるたびに作業者が自分で往復運搬する（reject を常に選ぶ状態）。
各配車方式が「作業者が全部自分で運ぶ場合」に対して正味どれだけ得かを比較するための下限基準。
設計ノート §3.2・§6。
"""
from __future__ import annotations

from .base import Dispatcher
from ..sim import Engine, commands
from ..sim.state import PickerRuntime


class SelfTransport(Dispatcher):
    name = "self_transport"

    def on_transport_request(self, sim: Engine, picker: PickerRuntime) -> None:
        commands.self_transport(sim, picker)   # 常に作業者が自分で運ぶ（ロボを使わない）
