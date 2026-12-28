"""作業範囲の共有部品（layout）の単体テスト＝走査(position/progress)と収量付与(make_plot)。

割り当て（分割）は仕立てごとで domain/training/ が担うため、ここでは topology 非依存の共有2部品だけを検証する。
"""
from __future__ import annotations

import math
import pytest

from src.domain.models.harvest_plot import RowSeg
from src.domain.layout import make_plot, position, progress

VS, YPV = 3.0, 19.2   # 株間 / 1株収量（exp001_vine C1 と同じ）


def test_position_serpentine_two_rows():
    """2畝 boustrophedon: 畝0 を下→上、上端で隣へ、畝1 を上→下。"""
    p = make_plot([RowSeg(1.0, 0.0, 20.0), RowSeg(3.0, 0.0, 20.0)], VS, YPV)
    assert position(p.segs, 0.0) == (1.0, 0.0)     # 畝0 下端=開始
    assert position(p.segs, 0.25) == (1.0, 10.0)   # 畝0 中
    assert position(p.segs, 0.5) == (3.0, 20.0)    # 折返し後＝畝1 上端
    assert position(p.segs, 0.75) == (3.0, 10.0)   # 畝1 下りの中
    assert position(p.segs, 1.0) == (3.0, 0.0)     # 畝1 下端=終点


def test_position_single_row_vertical_sweep():
    """単一畝は中心x固定・y=近端+f·H の直上掃引に縮退。"""
    p = make_plot([RowSeg(5.0, 0.0, 20.0)], VS, YPV)
    assert position(p.segs, 0.0) == (5.0, 0.0)
    assert position(p.segs, 0.5) == (5.0, 10.0)
    assert position(p.segs, 1.0) == (5.0, 20.0)


def test_progress_is_inverse_of_position():
    """progress は position の逆（往復で f に戻る）＝viz の苗木消滅判定の真値。"""
    p = make_plot([RowSeg(1.0, 0.0, 20.0), RowSeg(3.0, 0.0, 20.0)], VS, YPV)
    for f in [0.0, 0.1, 0.25, 0.4, 0.6, 0.9, 1.0]:
        assert progress(p.segs, *position(p.segs, f)) == pytest.approx(f, abs=1e-9)


def test_half_row_is_just_a_segment():
    """1/2畝 = 区間を半分にした RowSeg 1 本。新しい機構は不要。"""
    half = make_plot([RowSeg(x=2.0, y0=0.0, y1=30.0)], VS, YPV)
    assert position(half.segs, 0.0) == pytest.approx((2.0, 0.0))
    assert position(half.segs, 1.0) == pytest.approx((2.0, 30.0))
    assert half.yield_kg == pytest.approx(math.floor(30.0 / VS) * YPV)   # 10 株 × 19.2


def test_make_plot_yield_is_vines_times_per_vine():
    """make_plot の総収量 = 株数 × 1株収量（分配は呼ぶ側が yield_per_vine に織り込む＝D3）。"""
    p = make_plot([RowSeg(1.0, 0.0, 30.0)], VS, YPV)
    assert p.yield_kg == pytest.approx(math.floor(30.0 / VS) * YPV)
    half = make_plot([RowSeg(1.0, 0.0, 30.0)], VS, YPV / 2)   # 呼ぶ側が半分を渡す（VSP の1面）
    assert half.yield_kg == pytest.approx(p.yield_kg / 2)
