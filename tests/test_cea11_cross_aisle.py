"""cea11（中間通路の上に拠点を置く）: 設定、置く線と置き方の値、通路の線の上の拠点への道、手組みの世界、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）、本番と同じ道の通し。

計画は CEA/experiments/projects/11-cross-aisle/plan.md。期待値は計画書 §6.12 の手計算。
世界を組む助け・試行を回す助け・毎 tick の見張りは、cea10 のテスト（tests/test_cea10_depot_relocation.py）のものを使う。
道の 1 区間ずつの確かめ（_check_path）と、人が立ちうる点（_random_points）は、cea03b のテストのものを使う。
"""
from __future__ import annotations

import csv
import random

import pytest

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.conditions import build_conditions
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, ConditionSpec, KappaReportSpec
from src.domain import geometry
from src.domain.condition import DepotSpec
from src.domain.geometry import LanePitch, vehicle_lanes
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import KappaRun, grid_setup, run_sweep
from src.experiment.records import check_columns, write_records
from src.sim_rt import depot, runner
from src.sim_rt.clock import Clock
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, PickerRT, RobotRT, UnitBoard, World
from tests.test_cea02_milkrun import _real
from tests.test_cea03b_cross_aisles import _check_path, _random_points
from tests.test_cea10_depot_relocation import (GATE, GROUND, ROW, X0, X1, _build, _cond, _loaded, _phys, _run,
                                               _set, _steps, _watch)

EXP = "cea11_cross_aisle"
EXP10, EXP03B = "cea10_depot_relocation", "cea03b_cross_aisles"
MID, MIDROW = DepotSpec("fixed", line="aisle"), DepotSpec("row_end", line="aisle")
AISLE = {"aisles": (20.0,), "aisle_width": 2.0}             # 小さな圃場（畝 40 m）の通路: y = 20 m・幅 2 m
M3_AISLE = {"aisles": (50.0,), "aisle_width": 2.0}          # M3（畝 100 m）の通路: y = 50 m・幅 2 m
# 通路の帯で減った後の総量 [kg]（計画 §6.12.1）。棚の 1 房は 19.2 ÷ 38 kg、垣根の 1 房は 0.4875 kg
KG_SMALL = {"overhead": 7 * 468 * 19.2 / 38, "vsp": 24 * 124 * 0.4875}          # 1,655.242105・1,450.8
KG_M3 = {"overhead": 25 * 1228 * 19.2 / 38, "vsp": 80 * 324 * 0.4875}           # 15,511.578947・12,636.0


# ===== 設定 =====
def test_setup_is_cea10_m3_with_one_aisle_and_four_placements():
    s, ref = load_setup(EXP), load_setup(EXP10)
    assert isinstance(s, Cea02Setup)
    for part in ("kappa", "robot", "picker", "crate", "dispatch", "breaks", "rt", "output_formats"):
        assert getattr(s, part) == getattr(ref, part)                    # 物理・積載・台数・反復は 10 と同じ
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed)
    assert (s.methods, s.trainings) == ([GATE, GROUND], ["overhead", "vsp"])
    assert load_training_specs(EXP) == load_training_specs(EXP10)        # 仕立ての値は 10（= 03）と同じ
    by = {c.name: c for c in s.conditions}
    assert list(by) == ["M3a", "M3a_row", "M3a_mid", "M3a_midrow"]
    m3 = {c.name: c for c in ref.conditions}["M3"]
    assert by["M3a"] == m3.model_copy(update={"name": "M3a", "aisle_spacing": 50.0, "aisle_width": 2.0})
    assert by["M3a"].model_copy(update={"name": "M3"}) == load_setup(EXP03B).conditions[0]   # 03b の区画そのもの
    place = {n: (c.depot_placement, c.depot_block_area, c.depot_line) for n, c in by.items()}
    assert place == {"M3a": (None, None, None), "M3a_row": ("row_end", None, None),
                     "M3a_mid": ("fixed", None, "aisle"), "M3a_midrow": ("row_end", None, "aisle")}
    for c in by.values():                                                # 置き方のほかは、同じ区画と同じ値
        assert c.model_copy(update={"name": "M3a", "depot_placement": None, "depot_line": None}) == by["M3a"]
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 192                                                      # 4 × 3 × 2 × 2 × 2 × 2


def test_report_columns_are_those_of_cea10():
    report, ref = load_report(EXP, KappaReportSpec), load_report(EXP10, KappaReportSpec)
    check_columns({"runs": (report.columns.runs, KappaRun), "cells": (report.columns.cells, KappaCellAgg)})
    assert (report.columns.runs, report.columns.cells) == (ref.columns.runs, ref.columns.cells)
    assert report.viz_cells == [] and not load_setup(EXP).output_formats.figures_png


@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_conditions_carry_the_aisle_and_the_line_through_the_robot_grid(training):
    s = load_setup(EXP)
    conds = build_conditions(grid_setup(s), load_training_specs(EXP), training)
    assert len(conds) == 12                                              # 4 区画 × 台数 3
    assert {n: c.depot for n, c in conds.items() if n.endswith("R2")} == {
        "M3aR2": None, "M3a_rowR2": ROW, "M3a_midR2": MID, "M3a_midrowR2": MIDROW}
    assert all(c.field == Field(100.0, 100.0, aisles=(50.0,), aisle_width=2.0) for c in conds.values())
    assert all(c.field.depot == (0.0, 0.0) for c in conds.values())      # 条件の拠点は、どれも隅のまま


def test_placement_and_line_values_are_checked():
    assert (ROW.line, MID.line, MIDROW.line) == ("headland", "aisle", "aisle")
    with pytest.raises(ValueError, match="line: aisle"):
        DepotSpec("fixed")                                               # 隅に固定は、置き方を書かない
    with pytest.raises(ValueError, match="headland・aisle"):
        DepotSpec("row_end", line="road")
    with pytest.raises(ValueError):
        DepotSpec("fixed", 5000.0, "aisle")                              # 面積は subblock だけ
    bad = ConditionSpec(name="x", scale="x", width=8.0, length=40.0, pickers=1, robots=1,
                        aisle_spacing=20.0, depot_line="aisle")          # 置き方を書かずに、線だけ
    spec = load_setup(EXP).model_copy(update={"conditions": [bad]})
    with pytest.raises(ValueError, match="depot_line"):
        build_conditions(spec, load_training_specs(EXP), "overhead")


# ===== 置く線と、初めの位置（世界を組むだけで、回さない。期待値は計画 §6.12.2） =====
@pytest.mark.parametrize("h,aisles,y", [
    (100.0, (50.0,), 50.0),                      # M3: 畝の真ん中の 1 本
    (40.0, (20.0,), 20.0),                       # 小さな圃場
    (200.0, (50.0, 100.0, 150.0), 100.0),        # 3 本: 真ん中の 1 本
    (250.0, (50.0, 100.0, 150.0, 200.0), 100.0),  # 4 本: 100 と 150 が同じ近さ → 手前
    (100.0, (30.0, 60.0), 60.0),                 # 真ん中に無い: 近い方
])
def test_line_y_is_the_aisle_nearest_the_middle(h, aisles, y):
    f = Field(100.0, h, aisles=aisles)
    assert depot.line_y(f, "aisle") == y
    assert depot.line_y(f, "headland") == 0.0    # 通路があっても、枕地は y = 0


@pytest.mark.parametrize("training,width,length,n,aisle,x0", [
    ("overhead", 100.0, 100.0, 5, M3_AISLE, 10.0),       # M3 棚: 畝 0〜4 の中央 = 畝 2（10 の通路なしと同じ）
    ("vsp", 100.0, 100.0, 5, M3_AISLE, 2.5),             # M3 垣根: 道 0,1,1,2,2 の中央 = 通路 1
    ("overhead", 30.0, 40.0, 4, AISLE, 45.0 / 7.0),      # 小さな圃場 棚: 畝 0〜3 の中央（小さい方）= 畝 1
    ("vsp", 30.0, 40.0, 4, AISLE, 2.5),                  # 小さな圃場 垣根: 道 0,1,1,2 の中央（小さい方）= 通路 1
])
def test_initial_depot_by_placement(training, width, length, n, aisle, x0):
    y = aisle["aisles"][0]
    rows = int(width // load_training_specs(EXP)[training].row_spacing)
    for spec, pos, placement, ly in ((ROW, (x0, 0.0), "row_end", 0.0), (MIDROW, (x0, y), "row_end", y),
                                     (MID, (0.0, y), "fixed", y)):
        w = _build(training, width, length, n, spec, r=2, **aisle)
        assert w.depot_run.plan == depot.DepotPlan(placement, rows, 0, (), ly)
        assert w.field.depot == (pytest.approx(pos[0], abs=1e-9), pos[1])
        assert [r.pos for r in w.robots] == [w.field.depot] * 2          # ロボットは拠点から出る
        assert all(p.pos == (0.0, 0.0) and p.phase is P.MOVING for p in w.pickers)   # 作業者は隅から入る
        assert (w.depot_run.stage, w.depot_run.n_moves) == ("", 0)       # 初めに置くのは移動に数えない
        assert depot.target_x(w) == (None if spec is MID else w.field.depot[0])
    w = _build(training, width, length, n, None, r=2, **aisle)           # 置き方なし: 03b と同じ、隅に固定の世界
    assert w.depot_run is None and w.field.depot == (0.0, 0.0) and all(r.pos == (0.0, 0.0) for r in w.robots)


def test_guards():
    phys = _real(0.1, 1, EXP)
    with pytest.raises(ValueError, match="横断用の通路が無い"):           # 通路の無い圃場で、通路の上に置く
        runner.build_world(_cond("overhead", 30.0, 40.0, 4, MID), phys, u=0.1, seed=0, harvest_mode="adjacent")
    with pytest.raises(ValueError, match="横断用の通路が無い"):
        runner.build_world(_cond("vsp", 30.0, 40.0, 4, MIDROW), phys, u=0.1, seed=0, harvest_mode="adjacent")
    w = runner.build_world(_cond("overhead", 30.0, 40.0, 4, DepotSpec("subblock", 400.0, "aisle"), **AISLE), phys,
                           u=0.1, seed=0, harvest_mode="adjacent")       # cea15 F27: 畝の帯ごと × 通路も使える
    assert w.field.depot == (pytest.approx(45.0 / 7.0, abs=1e-9), 20.0)
    w = runner.build_world(_cond("overhead", 30.0, 40.0, 4, MID, **AISLE), phys, u=0.1, seed=0, harvest_mode="zone")
    assert w.board is None and w.field.depot == (0.0, 20.0)              # cea15 F27: 担当の固定も使える
    for spec in (MID, MIDROW, ROW):                                      # cea15 F27: ほかの配車も使える（haul だけ止める）
        w = _build("overhead", 30.0, 40.0, 4, spec, **AISLE)
        for ok in (GATE, GROUND, "predictive_adaptive", "fifo", "self_transport", "zone_predictive_adaptive", "follow_f2"):
            depot.check_policy(w, get_policy(ok))
        with pytest.raises(ValueError, match="配車"):
            depot.check_policy(w, get_policy("haul"))


# ===== 通路の線の上の拠点への道（距離の関数だけ。期待値は計画 §6.12.3） =====
H = 100.0
VSP = LanePitch(2.5, "aisle", wall=0.2, aisles=(50.0,))     # 垣根。畝幅 2.5 m・面は樹冠の線 ± 0.2 m・通路 y = 50
OPEN = LanePitch(4.0, "open", aisles=(50.0,))               # 棚（横切る）。畝幅 4 m
D, D0 = (5.0, 50.0), (0.0, 50.0)                            # 通路 2 の中心の線と通路の交わる点・通路の端


@pytest.mark.parametrize("a,b,dist,via", [
    ((3.95, 30.0), D, 21.05, (3.95, 50.0)),      # 同じ通路の面から: 畝に沿って → 通路の上を横に
    ((3.55, 30.0), D, 21.45, (3.55, 50.0)),      # 隣の通路の面から: 通路の線の上で樹冠の線（x = 3.75）を越える
    ((8.95, 70.0), D, 23.95, (8.95, 50.0)),      # 奥の側の面から: 通路の線へ下りる
    ((3.55, 0.0), D, 51.45, (5.0, 0.0)),         # 手前の枕地から: 枕地を横に → 拠点の通路の中心を上る（同じ長さ）
    ((3.75, 0.0), D, 51.25, (3.95, 0.0)),        # 手前の枕地の、樹冠の線の上から: 面へ出てから畝に沿う
    ((1.05, 30.0), D0, 21.05, (1.05, 50.0)),     # 通路の端の拠点へ。通路 0 の面から
    ((1.45, 30.0), D0, 21.45, (1.45, 50.0)),     # 通路 1 の面から
    (D, (3.55, 30.0), 21.45, (3.55, 50.0)),      # 拠点から面へ戻る（押す人の戻り・自分で運んだ後の戻り）
])
def test_people_reach_the_aisle_depot_along_the_aisle(a, b, dist, via):
    path = geometry.field_path(a, b, H, VSP)
    assert geometry.field_distance(a, b, H, VSP) == pytest.approx(dist, abs=1e-9)
    assert any(q == pytest.approx(via, abs=1e-9) for q in path)          # この点を通る
    assert _check_path(path, VSP, H, 40.0, vehicle=False) == []


@pytest.mark.parametrize("a,b,dist,path", [
    ((7.5, 30.0), D, 22.5, ((7.5, 30.0), (7.5, 50.0), D)),                  # 通路の中心から: 中心の線を通路まで → 横に
    (D, (8.95, 70.0), 26.05, (D, (10.0, 50.0), (10.0, 70.0), (8.95, 70.0))),  # 拠点から面の人へ: 最後に横に寄る
    (D, (10.0, 50.0), 5.0, (D, (10.0, 50.0))),                               # 動いた拠点へ付いて行く: 通路の上を横に
    (D0, (1.05, 30.0), 21.05, (D0, (0.0, 30.0), (1.05, 30.0))),              # 通路の端の拠点から
    ((6.0, 0.0), D, 51.0, ((6.0, 0.0), (5.0, 0.0), (5.0, 50.0))),            # 手前の枕地の上から: 近い通路の中心を上る
    ((6.4, 0.0), D, 53.6, ((6.4, 0.0), (7.5, 0.0), (7.5, 50.0), D)),         # 同じく。遠回り 2.2 m（限界。§6.11.9）
])
def test_robots_reach_the_aisle_depot_on_the_centre_lines(a, b, dist, path):
    v = vehicle_lanes(VSP)
    assert geometry.field_path(a, b, H, v) == path
    assert geometry.field_distance(a, b, H, v) == pytest.approx(dist, abs=1e-9)
    assert _check_path(path, v, H, 40.0, vehicle=True) == []


def test_open_lanes_go_straight_to_the_aisle_depot():
    for lp in (OPEN, vehicle_lanes(OPEN)):                               # 棚（横切る）は、人もロボットも同じ道
        assert geometry.field_path((14.0, 30.0), (10.0, 50.0), H, lp) == ((14.0, 30.0), (14.0, 50.0), (10.0, 50.0))
        assert geometry.field_distance((14.0, 30.0), D0, H, lp) == 34.0
        assert geometry.field_distance((10.0, 50.0), (14.0, 70.0), H, lp) == 24.0


def test_random_paths_to_and_from_the_aisle_depot_are_legal():
    """垣根（畝幅 2.5 m・幅 40 m・通路 y = 50）。拠点は、通路の端と、通路の中心の線の上の 16 か所。人は、どこからでも
    縦と横の和。ロボットは、通路の中心からは縦と横の和、ほかの横断線の上からは、遠回りが畝幅（2.5 m）以下。"""
    rng, width, v = random.Random(11), 40.0, vehicle_lanes(VSP)
    depots = [(k * 2.5, 50.0) for k in range(17)]
    direct = lambda p, q: abs(p[0] - q[0]) + abs(p[1] - q[1])                     # noqa: E731
    for p in _random_points(rng, VSP, H, width, 300):                    # 人: 面か、横断線の上
        d = rng.choice(depots)
        for a, b in ((p, d), (d, p)):
            path = geometry.field_path(a, b, H, VSP)
            assert _check_path(path, VSP, H, width, vehicle=False) == []
            assert geometry.field_distance(a, b, H, VSP) == pytest.approx(direct(a, b), abs=1e-9)
    for _ in range(300):                                                 # ロボット: 通路の中心か、横断線の上
        on_line = rng.random() < 0.3
        p = ((rng.uniform(0.0, width), rng.choice((0.0, 50.0, H))) if on_line
             else (rng.randrange(17) * 2.5, rng.uniform(0.0, H)))
        d = rng.choice(depots)
        for a, b in ((p, d), (d, p)):
            path = geometry.field_path(a, b, H, v)
            assert _check_path(path, v, H, width, vehicle=True) == []
            extra = geometry.field_distance(a, b, H, v) - direct(a, b)
            assert -1e-9 <= extra <= (2.5 + 1e-9 if on_line and p[1] != 50.0 else 1e-9)


# ===== 手組みの世界（10 の手組みの世界に、通路 y = 20 を入れ、房を y = 30.25 に置く。期待値は計画 §6.12.4） =====
YA = 20.0
C0, C1 = Bunch(X0, 30.25, 0.5), Bunch(X1, 30.25, 8.0)


def _aisle_world(spec: DepotSpec, extra_pickers: tuple[PickerRT, ...] = (), n_robots: int = 1) -> World:
    """作業者 0 が畝 0 の房（0.5 kg）を (2.125, 30.25) で摘んでいる。4.0 s に摘み終えて、畝 1 の房へ移る。
    棚の下を横切れる・畝幅 4.25 m・畝 2 本（道の線は x = 2.125 と 6.375）。通路は y = 20。"""
    a = PickerRT(pos=(C0.x, C0.y), seq=(C0,), pick_left=0.5, phase=P.PICKING, rate_kg_s=0.125)
    units = (HarvestUnit((0, 0), (C0,), (C0.x, C0.y), (C0.x, C0.y)),
             HarvestUnit((1, 0), (C1,), (C1.x, C1.y), (C1.x, C1.y)))
    w = World(field=Field(8.5, 40.0, aisles=(YA,)), box_kg=10.0, pickers=(a, *extra_pickers),
              robots=tuple(RobotRT(pos=(0.0, 0.0)) for _ in range(n_robots)),
              lane_pitch=LanePitch(4.25, "open", aisles=(YA,)),
              board=UnitBoard(units=units, taken=[True, False]))
    depot.install(w, spec)
    return w


def test_one_move_along_the_aisle():
    """計画 §6.12.4 の 1。時刻は 10 の手組みの 1 件目と同じで、拠点・押す人・ロボットの y が、通路の線（20 m）の側に移る。
    押す人: 呼ぶ 4.5 → 拠点に着く 15.25 → 押し始め 15.5 → 開く 19.75 → 戻る 33.75 → 次の房 37.5。待機していた
    ロボット 0 は通路の上を付いて行き 24.0 に着く。積んだロボット 1 は 18.75 に着いて 19.75 まで待つ。"""
    w, phys, c = _aisle_world(MIDROW, n_robots=2), _phys(), Clock(dt=0.5)
    a, (r0, r1), run = w.pickers[0], w.robots, w.depot_run
    assert (w.field.depot, run.plan.line_y, r0.pos, r1.pos) == ((X0, YA), YA, (X0, YA), (X0, YA))
    _set(r1, **_loaded((X1, 29.375), 1))
    _steps(w, phys, c, 10)                                   # 5.0 s: 4.5 の tick の頭に呼ばれ、通路へ下り始めた
    assert (run.stage, run.pusher, run.dest_x, run.resume) == ("to", 0, X1, P.MOVING)
    assert run.home == pytest.approx((2.625, 30.25), abs=1e-9)
    assert a.phase is P.DEPOT_PUSH and a.pos == pytest.approx((2.625, 29.75), abs=1e-9)
    _steps(w, phys, c, 21)                                   # 15.5 s: 15.25 に拠点に着いて待っている
    assert (run.stage, a.pos, w.field.depot, run.n_moves) == ("ready", (X0, YA), (X0, YA), 0)
    assert run.ready_at == pytest.approx(15.25, abs=1e-9)
    _steps(w, phys, c, 1)                                    # 16.0 s: 15.5 に押し始めた。拠点は通路の上を動く
    assert (run.stage, w.field.depot, run.open_at, run.n_moves, run.moved_m) == ("push", (X1, YA), 19.75, 1, 4.25)
    assert a.pos == pytest.approx((2.625, YA), abs=1e-9)
    assert r0.phase is R.RETURNING and r0.pos == pytest.approx((2.375, YA), abs=1e-9)
    assert r1.pos == pytest.approx((X1, 21.375), abs=1e-9) and w.delivered_kg == 0.0
    _steps(w, phys, c, 7)                                    # 19.5 s: ロボット 1 は 18.75 に着いて、待っている
    assert (r1.pos, r1.phase, r1.bin_count, w.delivered_kg) == ((X1, YA), R.TO_DEPOT, 1, 0.0)
    assert run.robot_block_s == pytest.approx(0.75, abs=1e-9)
    _steps(w, phys, c, 1)                                    # 20.0 s: 19.75 に開き、ロボット 1 が降ろし始めた
    assert (run.stage, w.delivered_kg, r1.phase, r1.bin_count, r1.n_tours) == ("back", 10.0, R.IDLE, 0, 1)
    assert run.robot_block_s == pytest.approx(1.0, abs=1e-9)
    assert a.pos == pytest.approx((X1, 20.25), abs=1e-9)
    _steps(w, phys, c, 8)                                    # 24.0 s: ロボット 0 が新しい位置に着いた
    assert (r0.phase, r0.pos) == (R.IDLE, (X1, YA)) and r0.travel_empty_m == pytest.approx(4.25, abs=1e-9)
    _steps(w, phys, c, 20)                                   # 34.0 s: 33.75 に元の場所へ戻り、房の間の歩きを続けている
    assert (run.stage, run.pusher, run.home, run.resume, a.phase) == ("", None, None, None, P.MOVING)
    assert a.pos == pytest.approx((2.875, 30.25), abs=1e-9)
    assert a.phase_s[P.DEPOT_PUSH] == pytest.approx(29.25, abs=1e-9)     # 10.75 + 0.25 + 4.25 + 14.0
    _steps(w, phys, c, 8)                                    # 38.0 s: 37.5 に畝 1 の房に着いて摘んでいる
    assert (a.phase, a.pos) == (P.PICKING, (X1, 30.25)) and a.travel_m == pytest.approx(33.25, abs=1e-9)
    assert (run.n_moves, run.moved_m, w.field.depot) == (1, 4.25, (X1, YA))


def test_fixed_aisle_depot_takes_deliveries_and_never_moves():
    """計画 §6.12.4 の 2。通路の端 (0, 20) に固定。自分で運ぶ作業者 B は 22.375 s に着いて 32.375 s まで降ろす。積んだ
    ロボット 1 は 31.75 s に着いて 41.75 s まで降ろす。作業者 A が畝 1 へ移っても、誰も呼ばれず、拠点は動かない。"""
    b = PickerRT(pos=(X1, 36.0), seq=(), crate_kg=10.0, phase=P.SELF_TO_DEPOT, home=(X1, 36.0), rate_kg_s=0.125)
    w, phys, c = _aisle_world(MID, extra_pickers=(b,), n_robots=2), _phys(), Clock(dt=0.5)
    a, (r0, r1), run = w.pickers[0], w.robots, w.depot_run
    assert (w.field.depot, run.plan) == ((0.0, YA), depot.DepotPlan("fixed", 2, 0, (), YA))
    assert (r0.pos, r1.pos, depot.target_x(w)) == ((0.0, YA), (0.0, YA), None)
    _set(r1, **_loaded((X1, 29.5), 1))
    _steps(w, phys, c, 45)                                   # 22.5 s: B は 22.375 に着いて、降ろしている
    assert (b.phase, b.pos, b.crates, w.delivered_kg) == (P.SELF_RETURN, (0.0, YA), 1, 10.0)
    assert b.busy_s == pytest.approx(9.875, abs=1e-9)
    assert b.phase_s[P.SELF_TO_DEPOT] == pytest.approx(22.375, abs=1e-9)
    _steps(w, phys, c, 19)                                   # 32.0 s: ロボット 1 は 31.75 に着いて、降ろしている
    assert (r1.phase, r1.pos, r1.bin_count, r1.n_tours, w.delivered_kg) == (R.IDLE, (0.0, YA), 0, 1, 20.0)
    assert r1.busy_s == pytest.approx(9.75, abs=1e-9) and r1.travel_loaded_m == pytest.approx(15.875, abs=1e-9)
    _steps(w, phys, c, 20)                                   # 42.0 s: B は 32.375 に終え、ロボット 1 は 41.75 に降ろし終えた
    assert b.phase is P.DONE and r1.busy_s == 0.0
    assert (a.phase, a.pos) == (P.PICKING, (X1, 30.25))      # A は 8.25 s に畝 1 の房に着いて摘んでいる
    assert (run.stage, run.pusher, run.n_moves, run.moved_m, w.field.depot) == ("", None, 0, 0.0, (0.0, YA))
    assert (run.robot_block_s, run.picker_block_s, a.phase_s[P.DEPOT_PUSH]) == (0.0, 0.0, 0.0)
    assert (r0.phase, r0.pos) == (R.IDLE, (0.0, YA))


# ===== 動かして確かめる 2: 足し算との一致（1 人・1 台・置き運用・ばらつきなし・畝 40 m・通路 y = 20。計画 §6.12.5） =====
@pytest.mark.parametrize("training,width,crates,kg,t_end,push_row,push_midrow,dist", [
    # 棚 2 畝: 1 畝 468 房。畝 0 を 12,273.592704 に終え、拠点を畝 1 の前へ 4 m 動かす
    ("overhead", 8.0, 24, 936 * 19.2 / 38, 24569.618401, 111.253545, 60.937090, 4.0),
    # 垣根 1 畝 2 面: 1 面 124 房。左の面を 3,140.400473 に終え、拠点を右の通路の前へ 2.5 m 動かす
    ("vsp", 2.5, 7, 120.9, 6290.192377, 107.518222, 57.201767, 2.5),
])
def test_one_picker_matches_the_sum(training, width, crates, kg, t_end, push_row, push_midrow, dist):
    x1 = dist + (2.0 if training == "overhead" else 0.0)                 # 動かした後の拠点の x
    for spec, push, end_pos in ((None, 0.0, (0.0, 0.0)), (MID, 0.0, (0.0, YA)),
                                (ROW, push_row, (x1, 0.0)), (MIDROW, push_midrow, (x1, YA))):
        w, m = _run(training, GROUND, 1, 0.5, spec, u=0.0, width=width, n=1, **AISLE)
        assert (m.total_crates, m.n_ground) == (crates, crates)
        assert m.wait_s == pytest.approx(0.0, abs=1e-9) and m.delivered_kg == pytest.approx(kg, abs=1e-6)
        assert m.harvest_end_s == pytest.approx(t_end + push, abs=1e-3)  # 遅れは、拠点を動かしていた時間と同じ
        assert m.depot_push_s == pytest.approx(push, abs=1e-3)
        assert (m.depot_moves, m.depot_move_m) == ((1, pytest.approx(dist, abs=1e-9)) if push else (0, 0.0))
        assert (m.depot_robot_block_s, m.depot_picker_block_s) == (0.0, 0.0)
        assert w.field.depot == (pytest.approx(end_pos[0], abs=1e-9), end_pos[1])


# ===== 動かして確かめる 1: 刻みの一致（通路の上の 2 つの置き方。4 人・1 台・積載 5 箱） =====
@pytest.mark.parametrize("spec", [MID, MIDROW], ids=["mid", "midrow"])
@pytest.mark.parametrize("training,wait_tol", [("overhead", 0.5), ("vsp", 2.0)])   # 垣根の基準は 03b と同じ（通路あり）
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_dt05_matches_dt005_with_the_depot_on_the_aisle(spec, training, wait_tol, method):
    _, a = _run(training, method, 5, 0.5, spec, **AISLE)
    _, b = _run(training, method, 5, 0.05, spec, **AISLE)
    assert a.total_crates == b.total_crates
    assert a.depot_moves == b.depot_moves and (a.depot_moves >= 1) == (spec is MIDROW)
    assert a.depot_move_m == pytest.approx(b.depot_move_m, abs=1e-6)
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.depot_push_s - b.depot_push_s) <= max(1.5 * b.depot_moves, 0.02 * b.depot_push_s)
    if method == GROUND:                                                 # 07・08・10 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                # 02・03・03b・08・10 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(wait_tol, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 3: 毎 tick の見張り（通路のある圃場の、3 つの置き方） =====
_SPECS = {"row": (ROW, 0.0), "mid": (MID, 1.0), "midrow": (MIDROW, 1.0)}   # 名前: (置き方, 置く線 = 通路の y × この値)


@pytest.mark.parametrize("fleet,kappa", [(1, 5), (3, 1)])               # 1 台・積載 5 箱と、3 台・積載 1 箱（10 と同じ 2 組）
@pytest.mark.parametrize("place", list(_SPECS))
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_with_the_depot_on_the_aisle(fleet, kappa, place, training, method):
    """小さな圃場（30 × 40 m・通路 y = 20・4 人・種 0）。見張りは 10 のもの（通路の線の上だけ、樹冠の線を越えてよい）。"""
    spec, on = _SPECS[place]
    _watch(training, method, spec, width=30.0, h=40.0, n=4, fleet=fleet, kappa=kappa, seed=0, stops=(),
           total_kg=KG_SMALL[training], line_y=20.0 * on, **AISLE)


@pytest.mark.parametrize("place", list(_SPECS))
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_on_the_real_field(place, training, method):
    """本番の区画（M3・通路 y = 50・5 人）と置き方で、同じ見張りを通す（2 台・積載 1 箱・種 1）。"""
    spec, on = _SPECS[place]
    by = {c.name: c for c in load_setup(EXP).conditions}["M3a_" + place]  # 設定の区画と同じ値であること
    assert (by.width, by.length, by.pickers, by.aisle_spacing, by.aisle_width, by.depot_placement,
            by.depot_line or "headland") == (100.0, 100.0, 5, 50.0, 2.0, spec.placement, spec.line)
    _watch(training, method, spec, width=100.0, h=100.0, n=5, fleet=2, kappa=1, seed=1, stops=(),
           total_kg=KG_M3[training], line_y=50.0 * on, **M3_AISLE)


# ===== 本番と同じ道（掃引 → 集計 → CSV）を、小さな圃場で頭から終わりまで通す =====
def test_sweep_pipeline_with_the_aisle_placements(tmp_path):
    """run_cea02_milkrun.main が呼ぶ run_sweep・aggregate・write_records を、30 × 40 m・通路 y = 20・4 人の 3 区画
    （隅に固定・通路の端に固定・通路の上で動かす）× 台数 1・2 × 積載 1 × 仕立て 2 × 運び方 2 × 反復 1 の 24 試行で通す。"""
    s = load_setup(EXP)
    base = {"scale": "t", "width": 30.0, "length": 40.0, "pickers": 4, "robots": 1,
            "aisle_spacing": 20.0, "aisle_width": 2.0}
    small = [ConditionSpec(name="T", **base),
             ConditionSpec(name="T_mid", depot_placement="fixed", depot_line="aisle", **base),
             ConditionSpec(name="T_midrow", depot_placement="row_end", depot_line="aisle", **base)]
    s = s.model_copy(update={"conditions": small,
                             "kappa": s.kappa.model_copy(update={"levels": [1], "robots": [1, 2]}),
                             "rt": s.rt.model_copy(update={"n_reps": 1})})
    report = load_report(EXP, KappaReportSpec)
    runs = run_sweep(s, load_training_specs(EXP))
    write_records(tmp_path / "runs.csv", runs, report.columns.runs)
    write_records(tmp_path / "cells.csv", aggregate(runs), report.columns.cells)
    with open(tmp_path / "runs.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with open(tmp_path / "cells.csv", encoding="utf-8") as fh:
        cells = list(csv.DictReader(fh))
    assert len(rows) == len(cells) == 24 and list(rows[0]) == report.columns.runs      # 反復 1 なので、行 = セル
    assert list(cells[0]) == report.columns.cells
    key = lambda r: (r["training"], r["method"], r["R"])                                # noqa: E731
    by = {name: {key(r): r for r in rows if r["cond"] == name} for name in ("T", "T_mid", "T_midrow")}
    assert all(len(v) == 8 and set(v) == set(by["T"]) for v in by.values())
    cols = ("depot_moves", "depot_move_m", "depot_push_s", "depot_robot_block_s", "depot_picker_block_s")
    for k, corner in by["T"].items():
        mid, midrow = by["T_mid"][k], by["T_midrow"][k]
        assert all(float(r[c]) == 0.0 for r in (corner, mid) for c in cols)             # 動かさない 2 つ: 5 列とも 0
        assert int(midrow["depot_moves"]) >= 1 and float(midrow["depot_move_m"]) > 0.0
        assert float(midrow["depot_push_s"]) > 0.0
        for r in (corner, mid, midrow):                                                 # 届く量は置き方に依らない
            assert float(r["delivered_kg"]) == pytest.approx(KG_SMALL[k[0]], abs=1e-6)
