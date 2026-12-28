"""config から圃場ビルド（build_planting・N 非依存）＋作業者割当（トポロジ別の純関数）の L2 テスト。

世界（Planting）は仕立て config だけで決まり N に依存しない。割当は **VSP/overhead で別関数**（混ぜない）：
overhead=片面ストリップ／VSP=両面（1通路を向かい合う2人で片側ずつも可）。任意配置は from_explicit（per-worker yaml）。
"""
from __future__ import annotations

from collections import defaultdict

import pytest

from src.domain import layout
from src.domain.assignment import assign, from_explicit, partition_overhead, partition_vsp
from src.domain.condition import Condition
from src.domain.models.assignment import AssignmentSeg
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.domain.training import get_topology


def _cond(topology="overhead", canopy=Canopy(0.3, 3.0), crop_yield=1.6,
          row_spacing=4.0, vine_spacing=3.0, bunch_mass=0.5, n=3, w=50.0, h=60.0,
          face_offset=None, assignments=None):
    spec = TrainingSpec(name=topology, topology=topology, crop_yield=crop_yield,
                        row_spacing=row_spacing, vine_spacing=vine_spacing,
                        face_offset=face_offset, canopy=canopy, bunch_mass=bunch_mass)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=1,
                     training=spec, assignments=assignments)


def _vsp_cond(n, w=12.5, h=6.0, assignments=None):
    """VSP 条件: row_spacing 2.5→畝数 M=w/2.5、株間 1.5→1面の株数 k=h/1.5。"""
    return _cond(topology="vsp", row_spacing=2.5, vine_spacing=1.5, face_offset=0.2,
                 canopy=Canopy(0.3, 1.5), n=n, w=w, h=h, assignments=assignments)


def _planting(cond):
    return layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))


def _lane_idx(lanes, x):
    return min(range(len(lanes)), key=lambda i: abs(lanes[i] - x))


# ---- 世界（N 非依存）----
def test_planting_independent_of_n():
    a, b = _planting(_cond(n=2)), _planting(_cond(n=9))
    assert a.vines == b.vines and a.lane_xs == b.lane_xs


def test_planting_conserves_yield():
    cond = _cond()
    m = int(cond.field.W // cond.training.row_spacing)
    k = int(cond.field.H // cond.training.vine_spacing)
    pl = _planting(cond)
    assert sum(v.yield_kg for v in pl.vines) == pytest.approx(m * k * cond.training.yield_per_vine)


def test_each_vine_has_bunches():
    pl = _planting(_cond())
    assert pl.vines and all(v.bunches for v in pl.vines)


# ---- canopy/反収の機構（同じ Overhead クラス・config だけで線↔面・収量差を出す。仕立て非依存）----
def test_overhead_bunches_near_lane():
    cond = _cond(canopy=Canopy(0.3, 3.0))
    pl = _planting(cond)
    w = cond.training.canopy.width
    assert all(min(abs(b.x - x) for x in pl.lane_xs) <= w / 2 + 1e-9 for b in pl.bunches)


def test_wide_canopy_spreads_more_than_line():
    """幅広 canopy（面）は細線（線）より果房が x 方向に広く散る（grow_bunches の機構・仕立て非依存）。"""
    line = _planting(_cond(canopy=Canopy(0.3, 3.0)))
    wide = _planting(_cond(canopy=Canopy(2.5, 3.0), row_spacing=2.5))
    def spread(pl): return max(min(abs(b.x - x) for x in pl.lane_xs) for b in pl.bunches)
    assert spread(wide) > spread(line)


def test_higher_crop_yield_more_total():
    """反収を上げると総収量が増える（収量機構・仕立て非依存）。"""
    base = sum(v.yield_kg for v in _planting(_cond(crop_yield=1.6)).vines)
    high = sum(v.yield_kg for v in _planting(_cond(crop_yield=3.5, canopy=Canopy(4.0, 3.0))).vines)
    assert high > base


def test_bunch_mass_override_changes_count():
    few = _planting(_cond(bunch_mass=1.0))
    many = _planting(_cond(bunch_mass=0.25))
    assert len(many.bunches) > len(few.bunches)


def test_vsp_two_faces_conserve_yield():
    cond = _vsp_cond(n=3)
    pl = _planting(cond)
    assert len({round(v.x, 3) for v in pl.vines}) == 2 * len(pl.lane_xs)
    m = int(cond.field.W // cond.training.row_spacing)
    k = int(cond.field.H // cond.training.vine_spacing)
    assert sum(v.yield_kg for v in pl.vines) == pytest.approx(m * k * cond.training.yield_per_vine)


def test_config_pipeline_distinct_plantings():
    """yaml→schema→loader→TrainingSpec→get_topology→build_planting が仕立てを別物に出す（棚・線 vs 垣根）。"""
    from src.config.loader import load_training_specs
    specs = load_training_specs("exp004")

    def planting_of(name: str):
        spec = specs[name]
        cond = Condition(name=name, scale="s", field=Field(50.0, 60.0), N=3, R=1, training=spec)
        return layout.build_planting(cond, get_topology(spec.topology).vine_lines(cond))

    flat, vsp = planting_of("overhead"), planting_of("vsp")
    # 棚・線=1畝1面（x は畝中心のみ）／垣根=両面（x=中心±δ＝畝あたり2列）
    assert len({round(v.x, 3) for v in flat.vines}) == len(flat.lane_xs)        # 片面
    assert len({round(v.x, 3) for v in vsp.vines}) == 2 * len(vsp.lane_xs)      # 両面


# ---- 割当: overhead（片面ストリップ）----
def test_overhead_covers_all_disjoint():
    cond = _cond(n=3)
    pl = _planting(cond)
    plans = partition_overhead(pl, cond)
    assigned = [v for p in plans for v in p.vines]
    assert len(plans) == 3
    # 被覆は「位置」で判定（harvest_order は下降列で果房を逆順にするため Vine 同値では一致しない）
    assert {(v.x, v.y) for v in assigned} == {(v.x, v.y) for v in pl.vines} and len(assigned) == len(pl.vines)


def test_overhead_contiguous_blocks():
    cond = _cond(n=3)
    pl = _planting(cond)
    lanes = sorted(pl.lane_xs)
    for p in partition_overhead(pl, cond):
        idxs = sorted({_lane_idx(lanes, v.x) for v in p.vines})
        assert idxs == list(range(idxs[0], idxs[-1] + 1))


def test_overhead_n_greater_than_rows():
    cond = _cond(n=30)                       # M=12 < 30 → 畝内 y で分担
    pl = _planting(cond)
    plans = partition_overhead(pl, cond)
    assigned = [v for p in plans for v in p.vines]
    assert len(plans) == 30
    assert set(assigned) == set(pl.vines) and len(assigned) == len(pl.vines)


# ---- 割当: VSP（両面・トポロジ別）----
def test_vsp_whole_rows_both_faces():
    """N≤畝数: 1通路1人で両面まとめ（通路が左右で割れない）。"""
    cond = _vsp_cond(n=3)                     # M=5
    pl = _planting(cond)
    lanes = sorted(pl.lane_xs)
    owner: dict[int, int] = {}
    for pi, p in enumerate(partition_vsp(pl, cond)):
        touched = {_lane_idx(lanes, v.x) for v in p.vines}
        for r in touched:
            assert owner.setdefault(r, pi) == pi
            xs = {round(v.x, 6) for v in p.vines if _lane_idx(lanes, v.x) == r}
            assert len(xs) == 2                                       # 両面


def test_vsp_face_split_facing():
    """畝数<N≤面数（N=2M）: 1通路を向かい合う2人で片側ずつ。"""
    cond = _vsp_cond(n=10)                    # M=5, 面数=10
    pl = _planting(cond)
    lanes = sorted(pl.lane_xs)
    plans = partition_vsp(pl, cond)
    assert len(plans) == 10
    assert all(len({round(v.x, 6) for v in p.vines}) == 1 for p in plans)   # 各人=片面のみ
    by_lane: dict[int, list[float]] = defaultdict(list)
    for p in plans:
        by_lane[_lane_idx(lanes, p.vines[0].x)].append(p.vines[0].x)
    for r, xs in by_lane.items():
        assert len(xs) == 2 and min(xs) < lanes[r] < max(xs)         # 2人・反対側（向かい合い）
    assert {(v.x, v.y) for p in plans for v in p.vines} == {(v.x, v.y) for v in pl.vines}


def test_vsp_face_by_y():
    """N>面数: 片側をさらに y で分割。"""
    cond = _vsp_cond(n=20)                    # >2M=10
    pl = _planting(cond)
    plans = partition_vsp(pl, cond)
    assert len(plans) == 20
    assert {(v.x, v.y) for p in plans for v in p.vines} == {(v.x, v.y) for v in pl.vines}


# ---- assign のディスパッチ ----
def test_assign_dispatches_by_topology():
    oc = _cond(n=3)                                   # overhead・割当なし
    opl = _planting(oc)
    assert assign(opl, oc) == partition_overhead(opl, oc)
    vc = _vsp_cond(n=10)                              # vsp・割当なし
    vpl = _planting(vc)
    assert assign(vpl, vc) == partition_vsp(vpl, vc)
    ec = _cond(n=2, assignments=((AssignmentSeg(row=0),), (AssignmentSeg(row=1),)))
    epl = _planting(ec)
    assert assign(epl, ec) == from_explicit(epl, ec)   # 割当あり→Explicit


def test_assign_unknown_topology_raises():
    pl = _planting(_cond())
    bad_spec = TrainingSpec(name="x", topology="weird", crop_yield=1.6, row_spacing=4.0,
                            vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    bad = Condition(name="t", scale="s", field=Field(50.0, 60.0), N=3, R=1, training=bad_spec)
    with pytest.raises(KeyError):
        assign(pl, bad)


# ---- 割当: from_explicit（per-worker yaml・共通）----
def test_explicit_per_worker_yaml_adjacent():
    asg = ((AssignmentSeg(row=0),), (AssignmentSeg(row=1),), (AssignmentSeg(row=2),))
    cond = _cond(n=3, assignments=asg)
    pl = _planting(cond)
    plans = from_explicit(pl, cond)
    assert len(plans) == 3
    assert len({round(p.start[0], 6) for p in plans}) == 3      # 隣接3畝＝真横


def test_explicit_selects_exact_row_vines():
    cond = _cond(n=1, assignments=((AssignmentSeg(row=0),),))
    pl = _planting(cond)
    [plan] = from_explicit(pl, cond)
    k = int(cond.field.H // cond.training.vine_spacing)
    lanes = sorted(pl.lane_xs)
    assert len(plan.vines) == k
    assert all(abs(v.x - lanes[0]) < 1e-9 for v in plan.vines)


def test_explicit_y_interval_lower_half():
    cond = _cond(n=1, assignments=((AssignmentSeg(row=0, y_lo=0.0, y_hi=0.5),),))
    pl = _planting(cond)
    [plan] = from_explicit(pl, cond)
    h = cond.field.H
    k = int(h // cond.training.vine_spacing)
    assert plan.vines and all(v.y <= 0.5 * h + 1e-9 for v in plan.vines)
    assert len(plan.vines) < k


def test_explicit_vsp_face_selection():
    cond = _vsp_cond(n=1, assignments=((AssignmentSeg(row=0, face=0),),))
    pl = _planting(cond)
    [plan] = from_explicit(pl, cond)
    center = sorted(pl.lane_xs)[0]
    assert plan.vines and all(v.x < center for v in plan.vines)   # face0＝中心-δ 側のみ


def test_assign_keeps_world_unchanged():
    cond = _cond(n=3, assignments=((AssignmentSeg(row=0),), (AssignmentSeg(row=1),), (AssignmentSeg(row=2),)))
    pl = _planting(cond)
    before = pl.vines
    assign(pl, cond)
    partition_overhead(pl, _cond(n=3))
    assert pl.vines == before
