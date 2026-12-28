"""垣根(VSP)仕立て・two-sided: 1畝＝1トランク列・果実は両面。複数人が両面を分担する。

設計: proposals_v1/09_training_systems §4。
- 面は畝中心から x ± δ（δ=face_offset＝樹冠の半厚みの物理値・要 spec >0）。RowSeg.x で面を表す（RowSeg 無改修）。
  δ は sim の計算にそのまま使う物理量（viz 用の水増しはしない）＝計算した幾何をそのまま可視化する。
- 走査: 1人が両面なら「片面を下→上・もう片面を上→下」（2 seg の蛇行＝既存 layout.position）。
- 収量: 1株の果実は両面で分け持つので **1面あたり 1/2**（yield_factor=0.5）。これにより 1畝の総収量は
  割当人数に依らず保存（run 内保存・収量自体は仕立て/品種の crop_yield で決まり仕立て間では変わる）。
- 割当（capacity = 2面/畝）: N≤M 各人が連続全畝（両面）／M<N≤2M 1畝を2人で面分担／N>2M 面×y区画。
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

_FACES = 2              # 垣根は両面


class VSP:
    """垣根 two-sided。世界は畝中心±δ の2線・各半量（1株の果実を両面で分け持つ＝総量保存）。"""

    def vine_lines(self, cond: Condition) -> tuple[VineLine, ...]:
        d: float = self._delta(cond)
        return (VineLine(-d, 1.0 / _FACES), VineLine(d, 1.0 / _FACES))

    def lane_pitch(self, cond: Condition) -> geometry.LanePitch:
        """改訂 2: 垣根の lane は通路（畝間）。樹冠（線 ± δ）は横切れず、その中はどの通路でもない。
        cea02: 垣根は樹冠（針金）を横切れないので、robot_cross_rows: true は受けない。
        cea03b: 横断用の通路（cond.field.aisles）の線の上では、枕地と同じく樹冠の線を越えられる。
        cea21: 条件の通れない所（cond.blocks）を、通路の上の点として持たせる。"""
        if cond.training.robot_cross_rows:
            raise ValueError("垣根は樹冠（針金）を横切れない: robot_cross_rows は false にする")
        m_rows, rw = geometry.row_grid(cond.field.W, cond.training.row_spacing)
        # cea21: 通れない所（条件に無ければ足す引数は空）。垣根の通路は 0〜畝の数（k は x = k × 畝幅 が中心）
        more = blocks.lane_args(cond.blocks, m_rows, cond.field.W, cond.field.H, aisle=True,
                                aisles=cond.field.aisles,                # cea15 F24
                                aisle_width=cond.field.aisle_width)
        return geometry.LanePitch(rw, "aisle", wall=self._delta(cond),   # 樹冠の半分の厚み δ
                                  aisles=cond.field.aisles, **more)

    def _delta(self, cond: Condition) -> float:
        """面オフセット δ（>0 かつ < rw/2 を検証）。"""
        return self._geom(cond)[2]

    def build_plots(self, cond: Condition) -> list[HarvestPlot]:   # legacy(DES)
        spec = cond.training
        m_rows, rw, delta = self._geom(cond)
        routes = _vsp_partition(cond.field, cond.N, m_rows, rw, delta)

        # 両面で1株の果実を分け持つので **1面あたり 1/面数**。両面 route は seg が2倍なので畝合計は全量に戻る。
        return [make_plot(segs, spec.vine_spacing, spec.yield_per_vine / _FACES) for segs in routes]

    def build_plots_from_assignments(self, cond: Condition, assignments: Assignments) -> list[HarvestPlot]:
        """明示 assignments から。両面なので x=畝中心±δ・収量は半分（face∈{0,1}）。"""
        spec = cond.training
        m_rows, rw, delta = self._geom(cond)
        routes = routes_from_assignments(
            assignments, m_rows,
            cond.field.H,
            n_faces=_FACES,
            x_of=lambda row,
            face: (row + 0.5) * rw + (delta if face else -delta)
        )
        return [
            make_plot(segs, spec.vine_spacing, spec.yield_per_vine / _FACES) for segs in routes
        ]

    def _geom(self, cond: Condition) -> tuple[int, float, float]:
        """VSP の幾何（畝数 m_rows・畝幅 rw・面オフセット δ）＋ δ の検証（>0 かつ < rw/2）。"""
        spec = cond.training
        if spec.face_offset is None or spec.face_offset <= 0:
            raise ValueError(
                "VSP は face_offset > 0（樹冠半厚み[m]）が必須＝両面を x で区別するため")
        m_rows, rw = geometry.row_grid(cond.field.W, spec.row_spacing)
        delta = spec.face_offset                       # 物理値をそのまま使う（viz 用の水増し無し）

        # 面(xc±δ)が隣畝の領域に食い込むと progress の最近傍判定が破綻
        if delta >= rw / 2:
            raise ValueError(
                f"VSP は face_offset δ < rw/2（畝幅の半分）が必須: δ={delta}, rw={rw}"
                "（layout.progress が面と隣畝を x で取り違えないため）"
            )
        return m_rows, rw, delta


def _both_faces(xc: float, delta: float, y0: float, y1: float) -> tuple[RowSeg, RowSeg]:
    """畝中心 xc の両面 [y0,y1] の2 seg（蛇行で片面下→上・もう片面上→下になる順）。"""
    return RowSeg(xc - delta, y0, y1), RowSeg(xc + delta, y0, y1)


def _vsp_partition(field: Field, n: int, m_rows: int, rw: float, delta: float) -> list[tuple[RowSeg, ...]]:
    """作業者を (畝 × 面 × y区画) の assignment へ割り当てる。route 数 = n（pid 順）。"""
    h = field.H
    if n <= m_rows:                                   # 各人が連続全畝を独占（両面）
        routes, start = [], 0
        for i in range(n):
            cnt = m_rows // n + (1 if i < m_rows % n else 0)
            segs: list[RowSeg] = []
            for k in range(cnt):
                segs.extend(_both_faces((start + k + 0.5) * rw, delta, 0.0, h))

            routes.append(tuple(segs))
            start += cnt
        return routes

    routes = []                                       # n>畝数: 畝を担当人数 k で分担（面→y区画）
    for j in range(m_rows):
        k = n // m_rows + (1 if j < n % m_rows else 0)
        xc = (j + 0.5) * rw
        if k == 1:                                    # 1人で両面
            routes.append(_both_faces(xc, delta, 0.0, h))
        elif k == _FACES:                             # 2人で面分担（各全長）
            routes.append((RowSeg(xc - delta, 0.0, h),))
            routes.append((RowSeg(xc + delta, 0.0, h),))
        else:                                         # k>2: 2面 × y区画
            per_face = [
                k // _FACES + (1 if f < k % _FACES else 0)
                for f in range(_FACES)
            ]
            for f, x in enumerate((xc - delta, xc + delta)):
                seg_h = h / per_face[f]
                for s in range(per_face[f]):
                    routes.append((RowSeg(x, s * seg_h, (s + 1) * seg_h),))
    return routes
