"""棚(overhead)仕立て: 棚下を列ストリップで走行する近似モデル（現行挙動の移設先）。

当面は列ベース：圃場を畝(=列ストリップ)へ均等分割し、各作業者が割当ストリップを蛇行で収穫する。
真の棚下2D走行は将来（proposals_v1/09_training_systems §5）。仕立ての差は param(canopy/crop_yield) で表す。
"""
from __future__ import annotations

from .. import blocks                                        # cea21: 通れない所
from .. import geometry
from ..condition import Condition
from ..layout import make_plot
from ..models.harvest_plot import HarvestPlot, RowSeg
from ..models.field import Field
from ..models.vine_line import VineLine
from .assignment_routes import routes_from_assignments
from .base import Assignments


class Overhead:
    """棚仕立て。世界は畝中心の1コルドン線・全量（仕立て＝一文字 等の差は canopy/crop_yield＝config）。"""

    def vine_lines(self, cond: Condition) -> tuple[VineLine, ...]:
        return (VineLine(dx=0.0, yield_factor=1.0),)

    def lane_pitch(self, cond: Condition) -> geometry.LanePitch:
        """改訂 2・cea02: 棚の下を横切れる圃場（robot_cross_rows: true）は、人もロボットも横切る（open）。
        横切れない圃場（既定）は、人もロボットも畝の帯（row）を動く＝01 と同じ。
        cea03b: 横断用の通路（cond.field.aisles）があれば、その線でも別の帯へ渡れる。
        cea21: 条件の通れない所（cond.blocks）を、畝の帯の上の点として持たせる。
        cea15 F24: 横切れない棚と、横断用の通路のある圃場でも同じ。"""
        m_rows, rw = geometry.row_grid(cond.field.W, cond.training.row_spacing)
        # cea21: 通れない所（条件に無ければ足す引数は空）。棚の畝の帯は 0〜畝の数 − 1（k は x = (k + 0.5) × 畝幅 が中心）
        more = blocks.lane_args(cond.blocks, m_rows - 1, cond.field.W, cond.field.H,
                                aisle=not cond.training.robot_cross_rows,       # cea15 F24
                                aisles=cond.field.aisles, aisle_width=cond.field.aisle_width)
        return geometry.LanePitch(rw, "open" if cond.training.robot_cross_rows else "row",
                                  aisles=cond.field.aisles, **more)

    # legacy(DES)
    def build_plots(self, cond: Condition) -> list[HarvestPlot]:
        spec = cond.training
        routes = _partition(cond.field, cond.N, spec.row_spacing)
        return [make_plot(segs, spec.vine_spacing, spec.yield_per_vine) for segs in routes]

    def build_plots_from_assignments(self, cond: Condition, assignments: Assignments) -> list[HarvestPlot]:
        """明示 assignments から（C3）。単面なので x=畝中心・収量は全量（face は 0 のみ）。"""
        spec = cond.training
        m_rows, rw = geometry.row_grid(cond.field.W, spec.row_spacing)
        routes = routes_from_assignments(
            assignments,
            m_rows,
            cond.field.H,
            n_faces=1,
            x_of=lambda row,
            face: (row + 0.5) * rw
        )
        return [make_plot(segs, spec.vine_spacing, spec.yield_per_vine) for segs in routes]


def _partition(field: Field, n: int, row_spacing: float) -> list[tuple[RowSeg, ...]]:
    """圃場を畝ベースに N 人へ均等分割する（純・幾何／収量は付けない）。

    畝数 M = ⌊W/列間⌋、畝幅 rw = W/M。
    - N≤M: M 畝を連続ブロックで均等配分（余りは先頭から1畝ずつ）。各畝は全長 H。
    - N>M: 各畝を担当人数で y 等分し分担（単一畝・部分 y 区間）。
    """
    m_rows, rw = geometry.row_grid(field.W, row_spacing)
    h = field.H
    if n <= m_rows:
        routes, start = [], 0
        for i in range(n):
            # この作業者の担当畝数
            cnt = m_rows // n + (1 if i < m_rows % n else 0)
            routes.append(
                tuple(
                    RowSeg((start + k + 0.5) * rw, 0.0, h)
                    for k in range(cnt)
                )
            )
            start += cnt
        return routes

    # N>畝数: 各畝を y 等分して分担
    routes = []
    for j in range(m_rows):
        k = n // m_rows + (1 if j < n % m_rows else 0)             # この畝の担当人数
        seg_h = h / k
        for s in range(k):
            routes.append(
                (RowSeg((j + 0.5) * rw, s * seg_h, (s + 1) * seg_h),)
            )
    return routes
