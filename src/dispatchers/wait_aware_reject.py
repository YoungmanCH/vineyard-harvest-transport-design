"""滞留考慮型 + reject（自己運搬切替）: 自分で運ぶ方が速い箱は作業者が自分で運ぶ。

滞留考慮型（wait_aware）に、Peng 0001 の reject（自分で運ぶ方が速い要求は断る）を足した提案方式。
満杯になった時点で、作業者が自己運搬（往復歩行＋荷下ろし）の方がロボ利用（到着＋交換）より
非生産時間が短いと分かれば、ロボを呼ばず自分で運ぶ（収穫を止めて往復するだけ・ロボ非関与）。

判定: 満杯時に `self_carry < robot_service_time`（自己運搬の方が、ロボに任せて収穫再開できるまでの
非生産時間より短い）なら自分で運ぶ。robot_service_time は混雑（空きロボなし）ほど大きくなるので、
**長く待つ箱だけが選択的に自己運搬**になる（空きロボがあれば待ち 0＝ほぼ発火しない）。
これにより「小規模・混雑・遠ゾーンで自己運搬の方が速い」状況で作業者が損をしない下限保証を与える。
"""
from __future__ import annotations

from .wait_aware import WaitAware
from ..sim import Engine, commands
from ..sim.state import PickerRuntime


class WaitAwareReject(WaitAware):
    name = "wait_aware_reject"

    def on_transport_request(self, sim: Engine, picker: PickerRuntime) -> None:
        # 自分で運ぶ方が（混雑も織り込んだロボ利用より）速いなら自己運搬（その箱はロボを使わない）。
        if sim.self_carry_beats_robot(picker):
            commands.self_transport(sim, picker)
        # 残りの待ち要求は通常どおり滞留考慮コストで空きロボへ割当（自己運搬した picker は対象外）。
        self._assign_idle_robots(sim)
