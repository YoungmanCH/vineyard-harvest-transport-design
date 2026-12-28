"""仕立て（training system）モデルの単体テスト: overhead（棚・現行）と vsp（垣根 two-sided）。

検証の柱:
- overhead の分割が均等配分・余り・N>畝数 を正しく作る（現行挙動の移設先）。
- VSP の収量が **割当人数に依らず1畝で保存**（面分配 1/2・total=M×⌊H/株間⌋×1株収量）。
- VSP の幾何（面=畝中心±δ）・route 数=N・走査の整合。
- build_plots が cond.training.topology へ委譲する（差し替え点）。
"""
from __future__ import annotations

import pytest

from src.domain import theory
from src.domain.geometry import vines_per_row
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.domain.training.overhead import Overhead, _partition
from src.domain.training.vsp import VSP, _vsp_partition

# overhead（棚・C1 と同じ確定値）/ vsp（テスト用の素直な値）
OH = TrainingSpec("overhead", "overhead", crop_yield=1.6, row_spacing=4.0, vine_spacing=3.0)
VSPS = TrainingSpec("vsp", "vsp", crop_yield=1.0, row_spacing=2.0, vine_spacing=2.0, face_offset=0.3)


# ---------- overhead（現行挙動の移設） ----------
def test_overhead_partition_equal_split():
    """N≤M・割り切れ: M畝を均等ブロックで配分（全長 H）。"""
    routes = _partition(Field(W=12, H=20), 3, 2.0)              # M=6畝(畝間2), 3人→各2畝
    assert [[s.x for s in segs] for segs in routes] == [[1, 3], [5, 7], [9, 11]]
    assert all(s.y0 == 0 and s.y1 == 20 for segs in routes for s in segs)


def test_overhead_partition_remainder():
    """N≤M・余り: 割り切れない分は先頭から1畝ずつ（合計畝数は保存）。"""
    routes = _partition(Field(W=12, H=20), 4, 2.0)
    assert [len(segs) for segs in routes] == [2, 2, 1, 1]
    assert sum(len(segs) for segs in routes) == 6


def test_overhead_partition_more_workers_than_rows():
    """N>M: 各畝を担当人数で y 等分（各人=単一畝）。"""
    routes = _partition(Field(W=12, H=20), 8, 2.0)
    assert len(routes) == 8 and all(len(segs) == 1 for segs in routes)


def test_overhead_build_plots_yield():
    """overhead.build_plots の収量 = 担当畝数 × ⌊H/株間⌋株 × 1株収量。"""
    cond = Condition("X", "s", Field(50.0, 60.0), N=3, R=1, training=OH)
    ypk = [p.yield_kg for p in Overhead().build_plots(cond)]
    assert ypk == pytest.approx([4 * 20 * 19.2] * 3)            # C1: 各4畝×20株×19.2


# ---------- VSP（垣根 two-sided） ----------
def _vsp_cond(n: int) -> Condition:
    return Condition("V", "s", Field(W=12.0, H=20.0), N=n, R=1, training=VSPS)


def _field_total() -> float:
    """圃場総収量 = M × ⌊H/株間⌋株 × 1株収量（VSPS・Field(12,20)）。"""
    m = 12 // 2                                                 # M=6
    return m * vines_per_row(20.0, 2.0) * VSPS.yield_per_vine   # 6 × 10 × 4.0 = 240


@pytest.mark.parametrize("n", [1, 3, 6, 8, 12, 13])
def test_vsp_yield_conserved_regardless_of_workers(n):
    """★収量保存: 割当人数 N に依らず Σplot収量 = 圃場総収量（面分配でも欠落/二重なし）。"""
    plots = VSP().build_plots(_vsp_cond(n))
    assert len(plots) == n                                      # route 数 = N
    assert sum(p.yield_kg for p in plots) == pytest.approx(_field_total())


def test_vsp_n_le_m_covers_both_faces():
    """N≤M: 各人が担当畝の両面（畝あたり2 seg・畝中心±δ）。"""
    routes = _vsp_partition(Field(12.0, 20.0), 3, 6, 2.0, 0.3)  # 3人→各2畝×2面=4 seg
    assert all(len(segs) == 4 for segs in routes)
    xs0 = sorted(s.x for s in routes[0])
    assert xs0 == pytest.approx([0.7, 1.3, 2.7, 3.3])           # 畝0,1 の中心1.0/3.0 ± 0.3


def test_vsp_2m_workers_split_faces_one_each():
    """N=2M: 各畝を2人で面分担（各人1 seg・全長・収量は1畝の半分）。"""
    plots = VSP().build_plots(_vsp_cond(12))                    # 2M=12
    assert all(len(p.segs) == 1 for p in plots)
    half_row = vines_per_row(20.0, 2.0) * VSPS.yield_per_vine * 0.5
    assert all(p.yield_kg == pytest.approx(half_row) for p in plots)


def test_vsp_rejects_face_offset_ge_half_row():
    """δ ≥ rw/2 は fail-fast（面 xc±δ が隣畝に食い込み progress の最近傍判定が壊れるため）。"""
    # Field W=12・row_spacing=2.0 → rw=2.0, rw/2=1.0。δ=1.0(=境界) と 1.5 は不正。
    for bad in (1.0, 1.5):
        spec = TrainingSpec("vsp", "vsp", crop_yield=1.0, row_spacing=2.0, vine_spacing=2.0, face_offset=bad)
        cond = Condition("V", "s", Field(W=12.0, H=20.0), N=2, R=1, training=spec)
        with pytest.raises(ValueError):
            VSP().build_plots(cond)
    # δ=0.99 < rw/2=1.0 は OK（境界直下）
    ok = TrainingSpec("vsp", "vsp", crop_yield=1.0, row_spacing=2.0, vine_spacing=2.0, face_offset=0.99)
    VSP().build_plots(Condition("V", "s", Field(W=12.0, H=20.0), N=2, R=1, training=ok))


# ---------- 差し替え点 ----------
def test_build_plots_delegates_to_topology():
    """theory.build_plots は cond.training.topology の実装へ委譲する。"""
    oh = theory.build_plots(Condition("X", "s", Field(50.0, 60.0), N=3, R=1, training=OH))
    vsp = theory.build_plots(_vsp_cond(3))
    assert [len(p.segs) for p in oh] == [4, 4, 4]               # overhead: 4畝×1
    assert [len(p.segs) for p in vsp] == [4, 4, 4]              # vsp: 2畝×2面
