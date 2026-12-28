"""仕立て（training system）の経路トポロジ interface。

仕立てごとに「作業者をどう圃場へ割り当て、何を収穫するか（HarvestPlot 群）」が変わる。各 topology は
**`build_plots(cond) -> list[HarvestPlot]` だけ**を実装する＝空間モデルの唯一の seam。走査（蛇行
position/progress）・収量付与（make_plot）・距離（geometry）は層共有で topology 非依存。
"""
from __future__ import annotations
from typing import Protocol

from ..condition import Condition
from ..models.assignment import AssignmentSeg
from ..models.harvest_plot import HarvestPlot
from ..geometry import LanePitch
from ..models.vine_line import VineLine

# pid→担当区間列（topology 非依存・(畝, 面, y区間)）。Condition.assignments と同型。
Assignments = tuple[tuple[AssignmentSeg, ...], ...]


class TrainingSystem(Protocol):
    """1 仕立て（cond.training で具体化）。作業者→HarvestPlot の分割と収量付与を担う。"""

    def vine_lines(self, cond: Condition) -> tuple[VineLine, ...]:
        """この仕立てが樹を植える線（畝中心オフセット＋収量係数）。＝空間モデルの seam（圃場構築）。

        世界づくり（layout.build_planting）はこの線から樹・果房・支柱・通路を組む。
        """
        ...

    def lane_pitch(self, cond: Condition) -> LanePitch:
        """畝幅 rw と lane の並び方（改訂 2）。sim の距離と道はすべてこの値を使う。棚は row、垣根は aisle。"""
        ...

    def build_plots(self, cond: Condition) -> list[HarvestPlot]:
        """[legacy/DES] 条件から各作業者の HarvestPlot（収穫範囲 segs ＋総収量）を返す（pid 順・自動分割）。"""
        ...

    def build_plots_from_assignments(self, cond: Condition, assignments: Assignments) -> list[HarvestPlot]:
        """明示担当範囲 assignments（pid→区間列）から HarvestPlot を作る（C3・自動分割の代わり）。

        assignments は topology 非依存の (畝, 面, y区間)。各仕立てが自身の幾何（面の x 座標・収量）で解釈する。
        """
        ...
