"""明示担当範囲 assignments → route（RowSeg 列）への共有変換（C3）。

仕立て非依存の assignment（畝 row・面 face・縦区間 y_frac）を、各 topology が与える幾何
（畝数 m_rows・畝幅 rw・圃場高さ h・面数 n_faces・面の x 座標 x_of）で RowSeg に落とす。
x 座標と収量（make_plot 引数）は各 topology が決める＝ここは検証と RowSeg 組み立てだけを担う。
"""
from __future__ import annotations

from collections.abc import Callable

from ..models.harvest_plot import RowSeg
from ..models.assignment import AssignmentSeg


def routes_from_assignments(
    assignments: tuple[tuple[AssignmentSeg, ...], ...],
    m_rows: int,
    h: float,
    n_faces: int,
    x_of: Callable[[int, int], float],
) -> list[tuple[RowSeg, ...]]:
    """assignments（pid→区間列）を route（RowSeg 列）へ。row<m_rows・face<n_faces・0<=y_lo<y_hi<=1 を fail-fast 検証。"""
    routes: list[tuple[RowSeg, ...]] = []
    for assignment in assignments:
        segs: list[RowSeg] = []
        for s in assignment:
            if not (0 <= s.row < m_rows):
                raise ValueError(f"assignment row {s.row} は範囲外（[0,{m_rows})）")
            if not (0 <= s.face < n_faces):
                raise ValueError(f"assignment face {s.face} はこの仕立てで範囲外（[0,{n_faces})）")
            if not (0.0 <= s.y_lo < s.y_hi <= 1.0):
                raise ValueError(f"assignment y 区間 [{s.y_lo},{s.y_hi}] は 0<=lo<hi<=1 を満たすこと")
            segs.append(RowSeg(x_of(s.row, s.face), s.y_lo * h, s.y_hi * h))
        routes.append(tuple(segs))
    return routes
