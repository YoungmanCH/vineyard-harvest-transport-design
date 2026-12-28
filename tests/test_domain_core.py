"""ドメイン核（樹→果房）の純テスト: Bunch/Vine と grow_bunches/crate_closings。

エンジン非依存・純データ／純関数のみ（時刻・sim を使わない）。
"""
from __future__ import annotations

import pytest

from src.domain.models.bunch import Bunch
from src.domain.models.vine import Vine
from src.domain.models.canopy import Canopy
from src.domain.models.planting import Planting
from src.domain.layout import grow_bunches, crate_closings


def test_vine_yield_is_sum_of_bunches():
    """樹の収量＝果房質量の和（単一ソース）。"""
    v = Vine(1.0, 30.0, (Bunch(1.0, 10.0, 0.5), Bunch(1.0, 20.0, 0.5)))
    assert v.yield_kg == pytest.approx(1.0)


def test_planting_flattens_bunches():
    """Planting.bunches は全樹の果房を平坦化する。"""
    v1 = Vine(1.0, 10.0, (Bunch(1.0, 5.0, 0.5),))
    v2 = Vine(3.0, 10.0, (Bunch(3.0, 5.0, 0.5), Bunch(3.0, 8.0, 0.5)))
    p = Planting((v1, v2), (1.0, 3.0))
    assert len(p.bunches) == 3


def test_grow_bunches_conserves_mass():
    """Σ果房質量＝総収量・果房数＝round(total/mass)。"""
    bs = grow_bunches(1.0, 30.0, Canopy(0.3, 3.0), total_kg=19.2, bunch_mass=0.5)
    assert sum(b.mass for b in bs) == pytest.approx(19.2)
    assert len(bs) == round(19.2 / 0.5)


def test_thin_canopy_x_within_width():
    """細い樹冠（width 小）＝果房 x が樹冠幅に収まる（畝線近く）。"""
    cx, w = 1.0, 0.3
    bs = grow_bunches(cx, 30.0, Canopy(w, 3.0), 19.2, 0.5)
    assert all(abs(b.x - cx) <= w / 2 + 1e-9 for b in bs)


def test_wide_canopy_spreads_more_than_thin():
    """広い樹冠（width 大）＝細い樹冠より x に散る（同一関数で線/面が出る）。"""
    thin = grow_bunches(2.0, 30.0, Canopy(0.3, 3.0), 19.2, 0.5)
    wide = grow_bunches(2.0, 30.0, Canopy(2.5, 3.0), 19.2, 0.5)
    def spread(bs): return max(b.x for b in bs) - min(b.x for b in bs)
    assert len({round(b.x, 6) for b in wide}) > len({round(b.x, 6) for b in thin})
    assert spread(wide) > spread(thin)


def test_grow_bunches_within_canopy_region():
    """果房は樹冠領域 [cx±w/2]×[cy±l/2] に収まる。"""
    cx, cy, w, ch = 2.0, 30.0, 2.5, 3.0
    bs = grow_bunches(cx, cy, Canopy(w, ch), 19.2, 0.5)
    assert all(abs(b.x - cx) <= w / 2 + 1e-9 and abs(b.y - cy) <= ch / 2 + 1e-9 for b in bs)


def test_crate_closings_full_boxes():
    """総量がちょうど箱の倍数＝端数なし（5箱・抜けなし）。集荷点は Bunch。"""
    seq = grow_bunches(1.0, 30.0, Canopy(0.3, 60.0), total_kg=100.0, bunch_mass=0.5)
    cl = crate_closings(seq, box_kg=20.0)
    assert [k for k, _ in cl] == [0, 1, 2, 3, 4]
    assert all(isinstance(b, Bunch) for _, b in cl)


def test_crate_closings_partial_last_box():
    """端数（20+20+10＝3箱）＝最終果房が部分箱を締める＝集荷点。"""
    seq = grow_bunches(1.0, 30.0, Canopy(0.3, 60.0), total_kg=50.0, bunch_mass=0.5)
    cl = crate_closings(seq, box_kg=20.0)
    assert [k for k, _ in cl] == [0, 1, 2]
    assert cl[-1][1] is seq[-1]
