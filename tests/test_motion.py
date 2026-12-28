"""動き（motion）の単一ソース部品のテスト: geometry.field_path と layout.subpath。

viz はこれらを「再生するだけ」になるので、経路長が距離と一致し（速度が sim と一致）、
端点・境界頂点が蛇行定義に一致することを担保する。
"""
from __future__ import annotations

import pytest

from src.domain.geometry import field_path, field_distance
from src.domain.layout import subpath, position
from src.domain.models.harvest_plot import RowSeg


def _polyline_len(pts) -> float:
    return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:]))


# ---------- field_path（robot 経路＝field_distance と同一） ----------
@pytest.mark.parametrize("p1,p2", [
    ((0.0, 0.0), (3.0, 20.0)),     # depot(角) → picker
    ((5.0, 10.0), (5.0, 40.0)),    # 同列（直進）
    ((2.0, 5.0), (8.0, 7.0)),      # 別列・下端 y=0 経由
    ((2.0, 55.0), (8.0, 58.0)),    # 別列・上端 y=H 経由
])
def test_field_path_length_equals_distance(p1, p2):
    """len(field_path) == field_distance（経路と距離が同一ソース＝viz 速度が sim と一致）。"""
    H = 60.0
    path = field_path(p1, p2, H)
    assert path[0] == p1 and path[-1] == p2                 # 端点一致
    assert _polyline_len(path) == pytest.approx(field_distance(p1, p2, H))


# ---------- subpath（picker 収穫区間の経路＝position と同一定義） ----------
SEGS = (RowSeg(1.0, 0.0, 20.0), RowSeg(3.0, 0.0, 20.0))     # 2畝・各20m（蛇行: 畝0 上り→畝1 下り）


def test_subpath_within_one_row_is_straight():
    """同一畝内は直線（端点＝position(f0), position(f1)）。"""
    sp = subpath(SEGS, 0.1, 0.4)                            # 畝0（前半 0.0–0.5）内
    assert sp == (position(SEGS, 0.1), position(SEGS, 0.4))


def test_subpath_crossing_boundary_includes_headland_vertices():
    """畝境界をまたぐと、出口頂点(畝0 上端)・入口頂点(畝1 上端)を挟む。"""
    sp = subpath(SEGS, 0.4, 0.6)                            # 0.5 の境界（蛇行の折返し＝上端 y=20）をまたぐ
    assert sp[0] == position(SEGS, 0.4)
    assert sp[-1] == position(SEGS, 0.6)
    assert (1.0, 20.0) in sp and (3.0, 20.0) in sp          # 畝0 出口・畝1 入口（上端で横断）


def test_subpath_endpoints_and_order():
    """端点は position に一致、f0>f1 でも昇順に正規化。"""
    assert subpath(SEGS, 0.7, 0.2) == subpath(SEGS, 0.2, 0.7)
    assert subpath(SEGS, 0.0, 1.0)[0] == position(SEGS, 0.0)
    assert subpath(SEGS, 0.0, 1.0)[-1] == position(SEGS, 1.0)
