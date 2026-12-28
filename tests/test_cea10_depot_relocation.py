"""cea10（拠点を動かす）: 設定、置き方の値、押す人と拠点の開閉の動き、配車の 2 つの変更、セルの集計、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/10-depot-relocation/plan.md。期待値は計画書 §6.14 の手計算。
"""
from __future__ import annotations

import csv
import math
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.conditions import build_conditions
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, ConditionSpec, KappaReportSpec
from src.domain import geometry
from src.domain.condition import Condition, DepotSpec
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, grid_setup, run_sweep
from src.experiment.records import check_columns, write_records
from src.sim_rt import depot, engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.kinematics import EPS
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import GroundOldest, PredictiveAdaptiveReject, get_policy
from src.sim_rt.state import GroundCrate, P, R, PickerRT, RobotRT, UnitBoard, World
from tests.test_cea02_milkrun import _real
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea10_depot_relocation"
EXP08 = "cea08_field_inputs"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"
ROW, SUB = DepotSpec("row_end"), DepotSpec("subblock", 400.0)


# ===== 設定 =====
def test_setup_is_cea08_base_level_with_depot_placements():
    s, ref = load_setup(EXP), load_setup(EXP08)
    assert isinstance(s, Cea02Setup)
    for part in ("kappa", "robot", "picker", "crate", "dispatch", "breaks", "rt", "output_formats"):
        assert getattr(s, part) == getattr(ref, part)                    # 物理・積載・台数・反復は 08 と同じ
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed, s.methods) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed, [GATE, GROUND])
    assert s.trainings == ["overhead", "vsp"]
    tr, tr08 = load_training_specs(EXP), load_training_specs(EXP08)
    assert tr == {k: tr08[k] for k in ("overhead", "vsp")}               # 仕立ての値は 08 の基準（= 03）と同じ
    by = {c.name: c for c in s.conditions}
    assert list(by) == ["S1", "S1row", "M3", "M3sub05", "M3sub03", "M3row"]
    assert [by["S1"], by["M3"]] == ref.conditions                        # 隅に固定の 2 つは 08 の区画そのもの
    place = {n: (c.depot_placement, c.depot_block_area) for n, c in by.items()}
    assert place == {"S1": (None, None), "S1row": ("row_end", None), "M3": (None, None),
                     "M3sub05": ("subblock", 5000.0), "M3sub03": ("subblock", 3000.0), "M3row": ("row_end", None)}
    for name, c in by.items():                                           # 置き方のほかは、同じ区画と同じ値
        base = by[name[:2]]
        assert c.model_copy(update={"name": base.name, "depot_placement": None, "depot_block_area": None}) == base
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 288                                                      # 6 × 3 × 2 × 2 × 2 × 2


def test_report_columns_cover_cea08_and_add_the_depot_columns():
    report, ref = load_report(EXP, KappaReportSpec), load_report(EXP08, KappaReportSpec)
    runs, cells = report.columns.runs, report.columns.cells
    check_columns({"runs": (runs, KappaRun), "cells": (cells, KappaCellAgg)})
    assert runs == ref.columns.runs + ["depot_moves", "depot_move_m", "depot_push_s",
                                       "depot_robot_block_s", "depot_picker_block_s"]
    assert cells == ref.columns.cells + ["depot_moves", "depot_move_m", "depot_push_min",
                                         "depot_robot_block_min", "depot_picker_block_min"]
    assert report.viz_cells == [] and not load_setup(EXP).output_formats.figures_png


def test_conditions_carry_the_placement_through_the_robot_grid():
    s = load_setup(EXP)
    conds = build_conditions(grid_setup(s), load_training_specs(EXP), "vsp")
    assert len(conds) == 18                                              # 6 区画 × 台数 3
    assert {n: c.depot for n, c in conds.items() if n.endswith("R2")} == {
        "S1R2": None, "S1rowR2": ROW, "M3R2": None, "M3sub05R2": DepotSpec("subblock", 5000.0),
        "M3sub03R2": DepotSpec("subblock", 3000.0), "M3rowR2": ROW}
    assert all(c.field == Field(c.field.W, c.field.H) for c in conds.values())   # 条件の拠点は、どれも隅のまま


def test_placement_values_are_checked():
    with pytest.raises(ValueError):
        DepotSpec("corner")
    with pytest.raises(ValueError):
        DepotSpec("subblock")                                            # 区画の面積が無い
    with pytest.raises(ValueError):
        DepotSpec("row_end", 5000.0)                                     # row_end に面積は書かない
    bad = ConditionSpec(name="x", scale="x", width=8.0, length=40.0, pickers=1, robots=1,
                        depot_block_area=5000.0)                         # 置き方を書かずに面積だけ
    spec = load_setup(EXP).model_copy(update={"conditions": [bad]})
    with pytest.raises(ValueError):
        build_conditions(spec, load_training_specs(EXP), "overhead")


# ===== 置き方の値（世界を組むだけで、回さない。期待値は計画 §6.14.1・§6.14.2） =====
def _cond(training: str, width: float, length: float, n: int, spec: DepotSpec | None, r: int = 1,
          aisles: tuple[float, ...] = (), aisle_width: float = 0.0) -> Condition:
    """aisles・aisle_width は、横断用の通路の y と幅（cea11 のテストが使う。既定は通路なし）。"""
    return Condition(name="t", scale="t", field=Field(width, length, aisles=aisles, aisle_width=aisle_width),
                     N=n, R=r, training=load_training_specs(EXP)[training], depot=spec)


def _build(training: str, width: float, length: float, n: int, spec: DepotSpec | None, r: int = 1,
           aisles: tuple[float, ...] = (), aisle_width: float = 0.0) -> World:
    return runner.build_world(_cond(training, width, length, n, spec, r, aisles, aisle_width), _real(0.1, 1, EXP),
                              u=0.1, seed=0, harvest_mode="adjacent")


@pytest.mark.parametrize("training,width,length,n,area,band_x", [
    ("overhead", 100.0, 100.0, 5, 5000.0, (26.0, 74.0)),                 # M3 棚: 畝 0〜12・13〜24
    ("overhead", 100.0, 100.0, 5, 3000.0, (18.0, 50.0, 82.0)),           # 畝 0〜8・9〜16・17〜24
    ("vsp", 100.0, 100.0, 5, 5000.0, (25.0, 75.0)),                      # M3 垣根: 畝 0〜19・20〜39
    ("vsp", 100.0, 100.0, 5, 3000.0, (17.5, 50.0, 82.5)),                # 畝 0〜13・14〜26・27〜39
    ("overhead", 60.0, 40.0, 8, 5000.0, (30.0,)),                        # S1 は 1 区画（実験では使わない）
    ("overhead", 30.0, 40.0, 4, 400.0, (45.0 / 7.0, 15.0, 165.0 / 7.0)),  # 小さな圃場（見張り用）: 畝 0〜2・3〜4・5〜6
    ("vsp", 30.0, 40.0, 4, 400.0, (5.0, 15.0, 25.0)),                    # 畝 0〜3・4〜7・8〜11
])
def test_subblock_bands_and_stops(training, width, length, n, area, band_x):
    w = _build(training, width, length, n, DepotSpec("subblock", area))
    plan = w.depot_run.plan
    assert (plan.placement, plan.n_bands) == ("subblock", len(band_x))
    assert plan.n_rows == math.floor(width / load_training_specs(EXP)[training].row_spacing)
    assert plan.band_x == pytest.approx(band_x, abs=1e-9)
    assert w.field.depot == (pytest.approx(band_x[0], abs=1e-9), 0.0)    # 初めは、畝 0 の帯の止まる位置
    assert all(r.pos == w.field.depot for r in w.robots)
    assert all(p.pos == (0.0, 0.0) for p in w.pickers)                   # 作業者は隅から入る
    assert (w.depot_run.stage, w.depot_run.n_moves) == ("", 0)           # 初めに置くのは移動に数えない


@pytest.mark.parametrize("training,width,length,n,x0", [
    ("overhead", 60.0, 40.0, 8, 14.0),       # S1 棚: 畝 0〜7 の中央（小さい方）= 畝 3
    ("vsp", 60.0, 40.0, 8, 5.0),             # S1 垣根: 道 0,1,1,2,2,3,3,4 の中央 = 通路 2
    ("overhead", 100.0, 100.0, 5, 10.0),     # M3 棚: 畝 0〜4 の中央 = 畝 2
    ("vsp", 100.0, 100.0, 5, 2.5),           # M3 垣根: 道 0,1,1,2,2 の中央 = 通路 1
    ("overhead", 30.0, 40.0, 4, 45.0 / 7.0),  # 小さな圃場 棚: 畝 0〜3 の中央（小さい方）= 畝 1
    ("vsp", 30.0, 40.0, 4, 2.5),             # 小さな圃場 垣根: 道 0,1,1,2 の中央（小さい方）= 通路 1
])
def test_row_end_starts_in_front_of_the_first_rows(training, width, length, n, x0):
    w = _build(training, width, length, n, ROW, r=2)
    assert w.depot_run.plan == depot.DepotPlan("row_end", math.floor(
        width / load_training_specs(EXP)[training].row_spacing), 0, ())
    assert w.field.depot == (pytest.approx(x0, abs=1e-9), 0.0)
    assert [r.pos for r in w.robots] == [w.field.depot] * 2
    assert all(p.pos == (0.0, 0.0) and p.phase is P.MOVING for p in w.pickers)
    assert depot.target_x(w) == w.field.depot[0]                         # 初めの tick には動かさない


@pytest.mark.parametrize("training,width,length,n", [("overhead", 100.0, 100.0, 5), ("vsp", 100.0, 100.0, 5),
                                                    ("overhead", 30.0, 40.0, 4), ("vsp", 60.0, 40.0, 8)])
def test_row_and_lane_of_every_unit(training, width, length, n):
    """単位の房の x から出す畝の番号と道の番号: 棚は 畝 = 道 = r。垣根は 畝 = r、道 = r + 面（0 = 左、1 = 右）。"""
    w = _build(training, width, length, n, ROW)
    vsp = training == "vsp"
    for u in w.board.units:
        r, face = u.key
        for b in (u.bunches[0], u.bunches[-1]):
            assert depot._row(w, b.x) == r
            assert depot._lane(w, b.x) == (r + face if vsp else r)


def test_fixed_corner_world_has_no_depot_state():
    w = _build("vsp", 60.0, 40.0, 8, None)
    assert w.depot_run is None and w.field.depot == (0.0, 0.0)
    assert all(r.pos == (0.0, 0.0) for r in w.robots)
    depot.step(w, _real(0.1, 1, EXP), 0.0)                               # 何もしない
    assert depot.wait_s(w, 0.5) == 0.0 and w.field.depot == (0.0, 0.0)
    depot.check_policy(w, get_policy("fifo"))                            # 隅に固定の世界では、配車を選ばない


def test_guards():
    phys = _real(0.1, 1, EXP)
    w = runner.build_world(_cond("overhead", 30.0, 40.0, 4, ROW), phys, u=0.1, seed=0, harvest_mode="zone")
    assert w.board is None and w.depot_run is not None                   # cea15 F27: 担当の固定・畝の帯ごと × 横断用の通路も使える
    w = runner.build_world(_cond("overhead", 30.0, 40.0, 4, SUB, aisles=(20.0,)), phys, u=0.1, seed=0,
                           harvest_mode="adjacent")
    assert w.field.depot == (pytest.approx(45.0 / 7.0, abs=1e-9), 0.0)
    w = _build("overhead", 30.0, 40.0, 4, ROW)
    for ok in (GATE, GROUND, "predictive_adaptive", "fifo", "self_transport",
               "zone_predictive_adaptive", "follow_f1", "follow_f2"):    # cea15 F27: ほかの配車も使える
        depot.check_policy(w, get_policy(ok))
    with pytest.raises(ValueError, match="配車"):                        # 人が運転する乗り物は、止めたまま
        depot.check_policy(w, get_policy("haul"))


# ===== 手組みの世界（棚の下を横切れる・畝幅 4.25 m・畝 2 本。道の線は x = 2.125 と 6.375） =====
LP = geometry.LanePitch(4.25, "open")
X0, X1 = 2.125, 6.375
B0, B1 = Bunch(X0, 10.25, 0.5), Bunch(X1, 10.25, 8.0)


def _phys(kappa: int = 1):
    """歩く 1 m/s・ロボット 0.5 m/s・降ろす 1 箱 10 s・自分で降ろす 10 s・箱 10 kg。値は 2 進数でちょうど表せる。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=10.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _units() -> tuple[HarvestUnit, HarvestUnit]:
    return (HarvestUnit((0, 0), (B0,), (B0.x, B0.y), (B0.x, B0.y)),
            HarvestUnit((1, 0), (B1,), (B1.x, B1.y), (B1.x, B1.y)))


def _hand_world(extra_pickers: tuple[PickerRT, ...] = (), n_robots: int = 1) -> World:
    """作業者 0 が畝 0 の房（0.5 kg）を (2.125, 10.25) で摘んでいる。4.0 s に摘み終えて、畝 1 の房へ移る。
    拠点は、初めに畝 0 の前 (2.125, 0) に置かれる（row_end）。ロボットは全部そこにいる。"""
    a = PickerRT(pos=(B0.x, B0.y), seq=(B0,), pick_left=0.5, phase=P.PICKING, rate_kg_s=0.125)
    w = World(field=Field(8.5, 40.0), box_kg=10.0, pickers=(a, *extra_pickers),
              robots=tuple(RobotRT(pos=(0.0, 0.0)) for _ in range(n_robots)), lane_pitch=LP,
              board=UnitBoard(units=_units(), taken=[True, False]))
    depot.install(w, ROW)
    assert w.field.depot == (X0, 0.0) and all(r.pos == (X0, 0.0) for r in w.robots)
    return w


def _loaded(pos: tuple[float, float], n: int) -> dict:
    return {"pos": pos, "phase": R.TO_DEPOT, "carrying_kg": 10.0 * n, "bin_count": n}


def _set(obj, **kw) -> None:
    for k, v in kw.items():
        setattr(obj, k, v)


def _steps(w: World, phys, c: Clock, n: int, pol=None) -> None:
    pol = pol or GroundOldest()
    for _ in range(n):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()


def test_one_move_pusher_walks_pushes_and_returns():
    """計画 §6.14.3 の 1。押す人: 呼ぶ 4.5 → 拠点に着く 15.25 → 押し始め 15.5 → 開く 19.75 → 戻る 33.75 → 次の房 37.5。
    待機していたロボット 0 は付いて行き 24.0 に着く。積んだロボット 1 は 18.75 に着いて 19.75 まで待ち、29.75 に降ろし終える。"""
    w, phys, c = _hand_world(n_robots=2), _phys(), Clock(dt=0.5)
    a, (r0, r1), run = w.pickers[0], w.robots, w.depot_run
    _set(r1, **_loaded((X1, 9.375), 1))
    _steps(w, phys, c, 9)                                    # 4.5 s: 畝 0 を 4.0 に摘み終え、畝 1 へ 0.5 m 歩いた
    assert (a.phase, run.stage, w.board.taken) == (P.MOVING, "", [True, True])
    assert a.pos == pytest.approx((2.625, 10.25), abs=1e-9) and a.phase_s[P.PICKING] == 4.0
    _steps(w, phys, c, 1)                                    # 5.0 s: 4.5 の tick の頭に呼ばれた
    assert (run.stage, run.pusher, run.dest_x, run.resume) == ("to", 0, X1, P.MOVING)
    assert run.home == pytest.approx((2.625, 10.25), abs=1e-9)
    assert a.phase is P.DEPOT_PUSH and a.pos == pytest.approx((2.625, 9.75), abs=1e-9)
    _steps(w, phys, c, 21)                                   # 15.5 s: 15.25 に拠点に着いて待っている
    assert (run.stage, a.pos, w.field.depot, run.n_moves) == ("ready", (X0, 0.0), (X0, 0.0), 0)
    assert run.ready_at == pytest.approx(15.25, abs=1e-9)
    assert (r0.phase, r0.pos) == (R.IDLE, (X0, 0.0))
    _steps(w, phys, c, 1)                                    # 16.0 s: 15.5 に押し始めた
    assert (run.stage, w.field.depot, run.open_at, run.n_moves, run.moved_m) == ("push", (X1, 0.0), 19.75, 1, 4.25)
    assert a.pos == pytest.approx((2.625, 0.0), abs=1e-9)
    assert r0.phase is R.RETURNING and r0.pos == pytest.approx((2.375, 0.0), abs=1e-9)
    assert r1.pos == pytest.approx((X1, 1.375), abs=1e-9) and w.delivered_kg == 0.0
    _steps(w, phys, c, 7)                                    # 19.5 s: ロボット 1 は 18.75 に着いて、待っている
    assert (r1.pos, r1.phase, r1.bin_count, w.delivered_kg) == ((X1, 0.0), R.TO_DEPOT, 1, 0.0)
    assert run.robot_block_s == pytest.approx(0.75, abs=1e-9)
    _steps(w, phys, c, 1)                                    # 20.0 s: 19.75 に開き、ロボット 1 が降ろし始めた
    assert (run.stage, w.delivered_kg, r1.phase, r1.bin_count, r1.n_tours) == ("back", 10.0, R.IDLE, 0, 1)
    assert run.robot_block_s == pytest.approx(1.0, abs=1e-9) and r1.busy_s == pytest.approx(9.75, abs=1e-9)
    assert a.pos == pytest.approx((X1, 0.25), abs=1e-9)
    _steps(w, phys, c, 8)                                    # 24.0 s: ロボット 0 が新しい位置に着いた
    assert (r0.phase, r0.pos) == (R.IDLE, (X1, 0.0)) and r0.travel_empty_m == pytest.approx(4.25, abs=1e-9)
    _steps(w, phys, c, 12)                                   # 30.0 s: ロボット 1 が 29.75 に降ろし終えた
    assert r1.busy_s == 0.0 and r1.busy_total_s == pytest.approx(29.75, abs=1e-9)
    _steps(w, phys, c, 8)                                    # 34.0 s: 33.75 に元の場所へ戻り、房の間の歩きを続けている
    assert (run.stage, run.pusher, run.home, run.resume, a.phase) == ("", None, None, None, P.MOVING)
    assert a.pos == pytest.approx((2.875, 10.25), abs=1e-9)
    assert a.phase_s[P.DEPOT_PUSH] == pytest.approx(29.25, abs=1e-9)     # 10.75 + 0.25 + 4.25 + 14.0
    _steps(w, phys, c, 8)                                    # 38.0 s: 37.5 に畝 1 の房に着いて摘んでいる
    assert (a.phase, a.pos) == (P.PICKING, (X1, 10.25))
    assert a.phase_s[P.MOVING] == pytest.approx(4.25, abs=1e-9) and a.travel_m == pytest.approx(33.25, abs=1e-9)
    assert a.crate_kg == pytest.approx(0.5 + 0.0625, abs=1e-9)
    assert sum(a.phase_s.values()) == pytest.approx(38.0, abs=1e-9)
    assert (run.n_moves, run.moved_m, run.picker_block_s) == (1, 4.25, 0.0)
    assert run.robot_block_s == pytest.approx(1.0, abs=1e-9)


def test_push_waits_for_unloading_and_late_arrivals_wait():
    """計画 §6.14.3 の 2。ロボット 0（2 箱）は 10.0〜30.0 に降ろす。ロボット 2 は 15.125 に着き（押す人の 15.25 より前）、
    降ろせる。ロボット 1 は 20.25 に着き（後）、待つ。押し始めは 30.0、開くのは 34.25。ロボット 1 が待つのは 9.75 s。"""
    w, phys, c = _hand_world(n_robots=3), _phys(2), Clock(dt=0.5)
    a, (r0, r1, r2), run = w.pickers[0], w.robots, w.depot_run
    _set(r0, **_loaded((X0, 5.0), 2))
    _set(r1, **_loaded((X0, 10.125), 1))
    _set(r2, **_loaded((X0, 7.5625), 1))
    _steps(w, phys, c, 31)                                   # 15.5 s
    assert (run.stage, w.delivered_kg) == ("ready", 30.0)    # ロボット 0 の 20 kg と、先に着いたロボット 2 の 10 kg
    assert (r2.phase, r2.n_tours) == (R.IDLE, 1) and r2.busy_s == pytest.approx(10.0 - 0.375, abs=1e-9)
    assert run.robot_block_s == 0.0
    _steps(w, phys, c, 29)                                   # 30.0 s: まだ押し始めていない（ロボット 0 が 30.0 に降ろし終えた）
    assert (run.stage, w.field.depot, run.n_moves) == ("ready", (X0, 0.0), 0)
    assert (r0.busy_s, r0.n_tours_2, r1.phase, r1.pos, r1.bin_count) == (0.0, 1, R.TO_DEPOT, (X0, 0.0), 1)
    assert run.robot_block_s == pytest.approx(9.75, abs=1e-9)             # 20.25 から 30.0 まで
    _steps(w, phys, c, 1)                                    # 30.5 s: 30.0 に押し始めた
    assert (run.stage, w.field.depot, run.open_at) == ("push", (X1, 0.0), 34.25)
    assert (r0.phase, r2.phase, r1.phase) == (R.RETURNING, R.RETURNING, R.TO_DEPOT)
    _steps(w, phys, c, 16)                                   # 38.5 s: ロボット 1 が新しい位置に着いた（開いている）
    assert (w.delivered_kg, r1.phase, r1.pos) == (40.0, R.IDLE, (X1, 0.0))
    assert run.robot_block_s == pytest.approx(9.75, abs=1e-9)
    _steps(w, phys, c, 27)                                   # 52.0 s: 48.25 に戻り、52.0 に畝 1 の房に着いた
    assert (run.stage, a.phase, a.pos) == ("", P.PICKING, (X1, 10.25))
    assert a.phase_s[P.DEPOT_PUSH] == pytest.approx(43.75, abs=1e-9)     # 10.75 + 14.75 + 4.25 + 14.0


def test_self_carrying_picker_waits_at_the_closed_depot():
    """計画 §6.14.3 の 3。自分で運ぶ作業者 1 は 16.0 に新しい位置へ着き、開く 19.75 まで待って、29.75 まで降ろす。"""
    b = PickerRT(pos=(X1, 16.0), seq=(), crate_kg=10.0, phase=P.SELF_TO_DEPOT, home=(X1, 16.0), rate_kg_s=0.125)
    w, phys, c = _hand_world(extra_pickers=(b,)), _phys(), Clock(dt=0.5)
    run = w.depot_run
    _steps(w, phys, c, 31)                                   # 15.5 s
    assert (run.stage, run.pusher) == ("ready", 0)           # 自分で運んでいる人は呼ばれない
    assert b.pos == pytest.approx((X1, 0.5), abs=1e-9)
    _steps(w, phys, c, 8)                                    # 19.5 s: 16.0 に着いて待っている
    assert (b.phase, b.pos, b.crates, w.delivered_kg) == (P.SELF_TO_DEPOT, (X1, 0.0), 0, 0.0)
    assert run.picker_block_s == pytest.approx(3.5, abs=1e-9)
    _steps(w, phys, c, 1)                                    # 20.0 s: 19.75 に降ろし始めた
    assert (b.phase, b.crates, w.delivered_kg) == (P.SELF_RETURN, 1, 10.0)
    assert run.picker_block_s == pytest.approx(3.75, abs=1e-9) and b.busy_s == pytest.approx(9.75, abs=1e-9)
    assert b.phase_s[P.SELF_TO_DEPOT] == pytest.approx(19.75, abs=1e-9)
    _steps(w, phys, c, 20)                                   # 30.0 s: 29.75 に降ろし終えて、終わった（摘む物が無い）
    assert b.phase is P.DONE and b.phase_s[P.SELF_RETURN] == pytest.approx(10.0, abs=1e-9)
    assert run.robot_block_s == 0.0


def _choice_world() -> World:
    """拠点 (2.125, 0)。行きたい位置は畝 1 の前。作業者 5 人の、拠点までの道のりは 5.25・34.25・16.25・9.25・16.25 m。"""
    def pk(y: float, phase: P, **kw) -> PickerRT:
        return PickerRT(pos=(X1, y), seq=(B1,), pick_left=8.0, phase=phase, rate_kg_s=0.125, **kw)
    ps = (pk(1.0, P.WAITING), pk(30.0, P.PICKING), pk(12.0, P.MOVING),
          pk(5.0, P.PICKING, rest_remaining_s=5.0), pk(12.0, P.PICKING))
    w = World(field=Field(8.5, 40.0), box_kg=10.0, pickers=ps, robots=(RobotRT(pos=(0.0, 0.0)),), lane_pitch=LP,
              board=UnitBoard(units=_units(), taken=[True, True]))
    depot.install(w, ROW)
    assert w.field.depot == (X1, 0.0)                        # 全員が畝 1 にいるので、初めは畝 1 の前
    w.field = replace(w.field, depot=(X0, 0.0))              # 拠点が畝 0 の前にある所から始める
    return w


def test_pusher_is_the_nearest_picker_who_is_picking_or_walking():
    w, phys = _choice_world(), _phys()
    run = w.depot_run
    depot.step(w, phys, 0.0)
    # 待っている 0 番（5.25 m）と休憩中の 3 番（9.25 m）は呼ばない。2 番と 4 番は同じ 16.25 m → 番号の小さい 2 番
    assert (run.stage, run.pusher, run.dest_x, run.home, run.resume) == ("to", 2, X1, (X1, 12.0), P.MOVING)
    assert [p.phase for p in w.pickers] == [P.WAITING, P.PICKING, P.DEPOT_PUSH, P.PICKING, P.PICKING]
    depot.step(w, phys, 0.5)                                 # 動かしている間は、次を呼ばない
    assert (run.stage, run.pusher) == ("to", 2)


def test_nobody_to_call_then_retry_and_no_call_when_in_place():
    w, phys = _choice_world(), _phys()
    run = w.depot_run
    for pid in (1, 2, 4):
        w.pickers[pid].phase = P.EXCHANGING
    depot.step(w, phys, 0.0)
    assert (run.stage, run.pusher) == ("", None)             # 呼べる人がいない
    assert w.field.depot == (X0, 0.0)
    w.pickers[4].phase = P.PICKING
    depot.step(w, phys, 0.5)
    assert (run.stage, run.pusher, run.resume) == ("to", 4, P.PICKING)   # 次の tick に呼べた
    w2 = _choice_world()
    w2.field = replace(w2.field, depot=(X1, 0.0))            # 行きたい位置にあれば、呼ばない
    depot.step(w2, phys, 0.0)
    assert w2.depot_run.stage == "" and all(p.phase is not P.DEPOT_PUSH for p in w2.pickers)
    for p in w2.pickers:
        p.phase = P.DONE                                     # 全員が終えたら、行きたい位置は無い
    w2.field = replace(w2.field, depot=(X0, 0.0))
    assert depot.target_x(w2) is None
    depot.step(w2, phys, 0.5)
    assert w2.depot_run.stage == ""


def test_wait_s_by_stage():
    w = _choice_world()
    run = w.depot_run
    w.tick_end = 20.0
    assert depot.wait_s(w, 0.5) == 0.0                       # 動かしていない（open_at = 0）
    run.stage, run.ready_at = "ready", 19.75
    assert depot.wait_s(w, 0.5) == 0.0                       # 19.5 に着いた（押す人より前）
    assert depot.wait_s(w, 0.25) == math.inf                 # 19.75 に着いた（同時は待つ）
    assert depot.wait_s(w, 0.0) == math.inf
    run.stage, run.open_at = "push", 20.25
    assert depot.wait_s(w, 0.5) == 0.75 and depot.wait_s(w, 0.0) == 0.25
    run.stage = "back"
    assert depot.wait_s(w, 0.5) == 0.75                      # 押す人が戻り始めても、開く時刻までは待つ
    run.open_at = 19.5
    assert depot.wait_s(w, 0.5) == 0.0 and depot.wait_s(w, 0.0) == 0.0


# ===== 配車の 2 つの変更 =====
def _gate_phys():
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=1),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=10.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0))


@pytest.mark.parametrize("phase,expect", [(P.PICKING, R.TO_PICKUP), (P.DEPOT_PUSH, R.IDLE)])
def test_history_dispatch_does_not_chase_the_pusher(phase, expect):
    """箱が 9.5 kg の人（満杯まで 0.5 kg ÷ 0.1 kg/s = 5 s。拠点から 10 m ÷ 0.5 m/s = 20 s）。摘んでいれば、出る期限を
    過ぎているのでロボットが向かう。拠点を動かしていれば、満杯の見込みに入れず、ロボットは拠点で待つ。"""
    p = PickerRT(pos=(0.0, 10.0), seq=(Bunch(0.0, 10.0, 5.0),), crate_kg=9.5, pick_left=5.0, phase=phase)
    r = RobotRT(pos=(0.0, 0.0))
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=(r,))
    pol, phys = PredictiveAdaptiveReject(), _gate_phys()
    _top, _kept, _free, fill, due = pol._plan(w, phys, 0.0)
    assert (list(fill), due) == (([0], [0]) if phase is P.PICKING else ([], []))
    if phase is P.PICKING:
        assert fill[0] == pytest.approx(5.0, abs=1e-9)
    pol.dispatch(w, phys, 0.0)
    assert (r.phase, r.serving) == (expect, 0 if expect is R.TO_PICKUP else None)


def test_ground_dispatch_takes_a_robot_following_the_depot():
    """置き運用: 動いた拠点へ空で向かっているロボット（RETURNING）にも、畝の箱を当てる。"""
    p = PickerRT(pos=(0.0, 40.0), seq=(), phase=P.DONE)
    r = RobotRT(pos=(0.0, 0.0), phase=R.RETURNING)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=(r,))
    w.ground, w.n_dropped = [GroundCrate(0, 0, (0.0, 40.0), 10.0, 0.0)], 1
    GroundOldest().dispatch(w, _phys(), 0.0)
    assert r.target is w.ground[0] and r.phase is R.TO_PICKUP


# ===== セルの集計 =====
def test_cell_aggregate_of_the_depot_columns():
    def run(rep: int, **kw) -> KappaRun:
        vals = {f.name: 0 for f in fields(Metrics)} | {"total_crates": 1} | kw
        return KappaRun(cell=KappaCell("M3row", "vsp", "adjacent", 0.5, 0.1, GROUND, 1, 5, 2),
                        rep=rep, seed=rep, design=KappaTheory(0.0, 0.0, 0.0), metrics=Metrics(**vals))
    (c,) = aggregate([
        run(0, depot_moves=30, depot_move_m=80.0, depot_push_s=3600.0, depot_robot_block_s=60.0,
            depot_picker_block_s=0.0),
        run(1, depot_moves=40, depot_move_m=100.0, depot_push_s=1800.0, depot_robot_block_s=180.0,
            depot_picker_block_s=30.0)])
    assert (c.depot_moves, c.depot_move_m, c.depot_push_min, c.depot_robot_block_min,
            c.depot_picker_block_min) == (35.0, 90.0, 45.0, 2.0, 0.25)


# ===== 動かす（実物の設定） =====
def _run(training: str, method: str, kappa: int, dt: float, spec: DepotSpec | None, *, u: float = 0.1,
         width: float = 30.0, length: float = 40.0, n: int = 4, r: int = 1, seed: int = 0, probe=None, want=None,
         aisles: tuple[float, ...] = (), aisle_width: float = 0.0):
    """1 試行を回す。probe は毎 tick の後に呼ぶ見張り。before は、その tick の頭（engine.step の前）の状態の控え。"""
    phys = _real(u, kappa, EXP)
    w = runner.build_world(_cond(training, width, length, n, spec, r, aisles, aisle_width), phys, u=u, seed=seed,
                           harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    depot.check_policy(w, pol)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        before = SimpleNamespace(
            depot=w.field.depot, tours=[r.n_tours for r in w.robots],
            pickers=[(p.phase, p.pos, p.crates, p.credit_s) for p in w.pickers],
            unloading=(any(r.busy_s > EPS and r.bin_count == 0 for r in w.robots)        # 拠点で降ろしている途中
                       or any(p.phase is P.SELF_RETURN and p.busy_s > EPS for p in w.pickers)),
            want=want(w) if want is not None else None)
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w, c.t, before)
    erec.finalize(w, c.t)
    # 満杯と同じ tick に閉じる箱の記録（09 が足した、追従だけの道）は、10 の 2 つの運び方では 1 件も無い（計画 §6.11）
    assert all(e.t_done > e.t_full for e in erec.events)
    return w, metrics(w, c, erec.events)


# ===== 動かして確かめる 2: 足し算との一致（1 人・1 台・置き運用・ばらつきなし。計画 §6.14.4） =====
@pytest.mark.parametrize("training,width,crates,kg,t_fixed,detour,dist", [
    # 棚 2 畝: 隅に固定の終わり 25,930.836446。畝 0 を 12,959.201726 に終え、拠点を畝 1 の前へ 4 m 動かす
    ("overhead", 8.0, 25, 499.2, 25930.836446, 111.362568, 4.0),
    # 垣根 1 畝 2 面: 隅に固定の終わり 6,591.049520。左の面を 3,290.829044 に終え、拠点を右の通路の前へ 2.5 m 動かす
    ("vsp", 2.5, 7, 126.75, 6591.049520, 107.589651, 2.5),
])
def test_one_picker_matches_the_sum(training, width, crates, kg, t_fixed, detour, dist):
    _, fixed = _run(training, GROUND, 1, 0.5, None, u=0.0, width=width, n=1)
    w, moved = _run(training, GROUND, 1, 0.5, ROW, u=0.0, width=width, n=1)
    for m in (fixed, moved):
        assert (m.total_crates, m.n_ground) == (crates, crates)
        assert m.wait_s == pytest.approx(0.0, abs=1e-9) and m.delivered_kg == pytest.approx(kg, abs=1e-6)
    assert fixed.harvest_end_s == pytest.approx(t_fixed, abs=1e-3)
    assert (fixed.depot_moves, fixed.depot_move_m, fixed.depot_push_s) == (0, 0.0, 0.0)
    assert moved.harvest_end_s == pytest.approx(t_fixed + detour, abs=1e-3)
    assert moved.depot_moves == 1 and moved.depot_move_m == pytest.approx(dist, abs=1e-9)
    assert moved.depot_push_s == pytest.approx(detour, abs=1e-3)
    assert (moved.depot_robot_block_s, moved.depot_picker_block_s) == (0.0, 0.0)
    assert w.field.depot == (pytest.approx(dist + (2.0 if training == "overhead" else 0.0), abs=1e-9), 0.0)


# ===== 動かして確かめる 1: 刻みの一致（作業中の畝の前に置く。4 人・1 台・積載 5 箱） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_dt05_matches_dt005_with_a_moving_depot(training, method):
    _, a = _run(training, method, 5, 0.5, ROW)
    _, b = _run(training, method, 5, 0.05, ROW)
    assert a.total_crates == b.total_crates
    assert a.depot_moves == b.depot_moves >= 1
    assert a.depot_move_m == pytest.approx(b.depot_move_m, abs=1e-6)
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.depot_push_s - b.depot_push_s) <= max(1.5 * b.depot_moves, 0.02 * b.depot_push_s)
    if method == GROUND:                                                 # 07・08 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                # 02・03・08 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 3: 毎 tick の見張り（2 つの置き方 × 2 つの仕立て × 2 つの運び方 × 台数と積載の 2 組） =====
def _watch(training, method, spec, *, width, h, n, fleet, kappa, seed, stops, total_kg,
           aisles=(), aisle_width=0.0, line_y=0.0):
    """1 試行を、毎 tick の見張りつきで回す。stops は、帯ごとの置き方の、帯の止まる位置（手計算。ほかでは空）。
    cea11: aisles・aisle_width は横断用の通路、line_y は拠点を置く線の y（手計算。既定は手前の枕地）。"""
    tr = load_training_specs(EXP)[training]
    n_rows = math.floor(width / tr.row_spacing)
    rw = width / n_rows
    vsp, off = tr.topology == "vsp", 0.0 if tr.topology == "vsp" else 0.5
    bad, prev_p, prev_r, seen, key_at = [], [], [], [], {}
    last = {"stage": "", "stage2": "", "pusher_at_depot": False, "closed": False, "moves": 0, "moved": 0.0,
            "from_x": 0.0}

    def on_aisle(y, tol=1e-9):
        """y が横断用の通路の線の上（tol [m] 以内）か（cea11。線の上では、樹冠の線を越えられる）。"""
        return any(abs(y - c) <= tol for c in aisles)

    def want(w):
        """置きたい位置を、depot.py と別の出し方で出す（§2 (c)）: 作業者の今の単位を、房の x がいちばん近い単位の
        キー（畝, 面）で引く。道の番号は、棚が畝、垣根が畝 + 面。帯の止まる位置は、手計算の値。"""
        if spec.placement == "fixed":                       # cea11: 通路の端に固定は、置きたい位置を持たない
            return None
        keys = []
        for p in w.pickers:
            if p.phase is not P.DONE and p.seq:
                x = p.seq[0].x
                if x not in key_at:
                    key_at[x] = min(w.board.units, key=lambda u: abs(u.bunches[0].x - x)).key
                keys.append(key_at[x])
        if spec.placement == "row_end":
            lanes = sorted(r + face if vsp else r for r, face in keys)
            return (lanes[(len(lanes) - 1) // 2] + off) * rw if lanes else None
        rows = [u.key[0] for k, u in enumerate(w.board.units) if not w.board.taken[k]] + [r for r, _ in keys]
        return stops[min(rows) * len(stops) // n_rows] if rows else None

    def probe(w, t, before):
        run, (dx, dy) = w.depot_run, w.field.depot
        depot_before = before.depot
        now_p, now_r = [p.pos for p in w.pickers], [r.pos for r in w.robots]
        # --- 08 と同じ見張り（動きすぎ・樹冠を越える・圃場の外・箱と荷台の上限・ロボットの道・質量） ---
        for a, b in zip(prev_p, now_p):
            if geometry.distance(a, b) > 0.79 * 1.0 + 1e-6:
                bad.append(f"人が 1 tick に動きすぎた {a} {b}")
            # cea11: 通路の線から 1 m 以内は見ない（03b の見張りと同じ）。待ちが明けた tick は、持ち越しの分も動けて、
            #   線へ出る → 樹冠の線を越える → 反対側へ入る（合わせて 0.4 m 以上）が、1 tick に収まりうる
            if vsp and 0 < a[1] < h and 0 < b[1] < h and not on_aisle(a[1], 1.0) and not on_aisle(b[1], 1.0) and (
                    math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5)):
                bad.append(f"人が畝の途中で樹冠を越えた {a} {b}")
        for a, b in zip(prev_r, now_r):
            if geometry.distance(a, b) > 0.5 * 0.5 + 1e-6:
                bad.append(f"ロボットが 1 tick に動きすぎた {a} {b}")
        prev_p[:], prev_r[:] = now_p, now_r
        for x, y in now_p + now_r:
            if not (-1e-9 <= x <= width + 1e-9 and -1e-9 <= y <= h + 1e-9):
                bad.append(f"圃場の外に出た {(x, y)}")
        for who in range(len(w.pickers)):
            if crate_too_heavy(w, who):
                bad.append(f"箱が 20 kg を超えた {w.pickers[who].crate_kg}")
        for r in w.robots:
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if vsp and 0 < r.pos[1] < h and not on_aisle(r.pos[1]) and (
                    abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6):
                bad.append(f"ロボットが通路の中心にいない {r.pos}")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")
        # --- 拠点の見張り ---
        if spec.placement == "fixed":                       # cea11: 通路の端に固定は、線の端から動かない
            if (dx, dy) != (0.0, line_y):
                bad.append(f"固定の拠点が、置く線の端にない {(dx, dy)}")
        elif dy != line_y or not -1e-9 <= dx <= width + 1e-9 or abs(dx / rw - off - round(dx / rw - off)) > 1e-6:
            bad.append(f"拠点が、置く線の上の、道の線の上にない {(dx, dy)}")
        pushing = [i for i, p in enumerate(w.pickers) if p.phase is P.DEPOT_PUSH]
        if pushing != ([run.pusher] if run.stage else []) or (run.pusher is None) != (run.stage == ""):
            bad.append(f"押す人と相が合わない {run.stage} {run.pusher} {pushing}")
        if last["stage"] == "":                             # tick の頭に、動かしていなかった: 呼ぶ判断（§2 (e)・(f)）
            ok = [i for i, (phase, _, _, _) in enumerate(before.pickers) if phase in (P.PICKING, P.MOVING)]
            due = before.want is not None and abs(before.want - depot_before[0]) > 1e-9 and bool(ok)
            if due != (run.stage != ""):
                bad.append(f"押す人を呼ぶ・呼ばないが、決まりと違う {t} {before.want} {depot_before} {run.stage}")
            elif due:
                near = min(ok, key=lambda i: (geometry.field_distance(before.pickers[i][1], depot_before, h,
                                                                      w.lane_pitch), i))
                if (run.pusher, run.home, run.resume) != (near, before.pickers[near][1], before.pickers[near][0]):
                    bad.append(f"押す人が、いちばん近い人でない（または、戻る場所・戻る相が違う） {t} {run.pusher} {near}")
                if abs(run.dest_x - before.want) > 1e-9:
                    bad.append(f"行き先が、置きたい位置でない {t} {run.dest_x} {before.want}")
        if (dx, dy) != depot_before:                        # 拠点が動いた tick（tick の頭に押し始めた）
            if not (last["stage"] == "ready" and last["pusher_at_depot"] and run.stage == "push"):
                bad.append(f"押す人が拠点にいないのに拠点が動いた {t} {last} {run.stage}")
            if before.unloading:
                bad.append(f"降ろしている途中の主体がいるのに、押し始めた {t}")
            if abs(dx - run.dest_x) > 1e-9:
                bad.append(f"拠点が、呼んだ時に決めた行き先でない所へ動いた {t} {dx} {run.dest_x}")
            last["moves"] += 1
            last["moved"] += abs(dx - depot_before[0])
            last["from_x"] = depot_before[0]
            seen.append(dx)
        elif last["stage"] == "ready" and not before.unloading:
            bad.append(f"降ろしている途中の主体がいないのに、押し始めなかった {t}")
        if run.stage == "push":
            px, py = w.pickers[run.pusher].pos
            lo, hi = sorted((last["from_x"], dx))
            if py != line_y or not lo - 1e-9 <= px <= hi + 1e-9:
                bad.append(f"押している人が、置く線の上の、前の位置と行き先の間にいない {(px, py)}")
        for r, tours in zip(w.robots, before.tours):
            if r.phase is R.IDLE and r.pos != (dx, dy):
                bad.append(f"待機のロボットが、拠点の位置にいない {t} {r.pos}")
            if r.n_tours != tours and r.pos != (dx, dy):
                bad.append(f"ロボットが、拠点でない所で降ろし始めた {t} {r.pos}")
        unloaded = [p for p, (phase, _, crates, _) in zip(w.pickers, before.pickers)
                    if phase is P.SELF_TO_DEPOT and p.crates != crates]      # この tick に、自分で運んで降ろし始めた人
        if any(p.pos != (dx, dy) for p in unloaded):
            bad.append(f"自分で運んできた作業者が、拠点でない所で降ろし始めた {t}")
        closed = run.stage in ("ready", "push")             # この tick の終わりに閉じている
        if closed and last["closed"]:                       # 前の tick の終わりにも閉じていた（§6.13.6）
            if [r.n_tours for r in w.robots] != before.tours:
                bad.append(f"閉じている拠点に、ロボットが降ろし始めた {t}")
            pushed = "push" in (run.stage, last["stage"])
            first = last["stage2"] != "ready"               # 押す人が着いたのは、前の tick の中
            for p, (phase, _, crates, credit) in zip(w.pickers, before.pickers):
                # 前の tick から持ち越した秒がある人は、押す人より先に着いたことになりうる。それは、押す人が着いた
                # 次の tick だけ（持ち越しは 1 tick 以下なので、着いた時刻は、前の tick の頭より前にならない）
                if phase is P.SELF_TO_DEPOT and p.crates != crates and (pushed or credit <= 1e-9 or not first):
                    bad.append(f"閉じている拠点に、自分で運んできた作業者が降ろし始めた {t}")
        last["closed"] = closed
        last["stage2"] = last["stage"]
        last["stage"] = run.stage
        last["pusher_at_depot"] = run.stage != "" and w.pickers[run.pusher].pos == w.field.depot

    w, m = _run(training, method, kappa, 0.5, spec, width=width, length=h, n=n, r=fleet, seed=seed,
                probe=probe, want=want, aisles=aisles, aisle_width=aisle_width)
    assert (len(w.robots), len(w.pickers), w.field.W, w.field.H) == (fleet, n, width, h)
    assert (w.field.aisles, w.depot_run.plan.line_y) == (tuple(aisles), line_y)
    assert bad == []
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量
    assert m.n_crates_eff == m.total_crates
    assert (m.n_ground, m.n_self) == ((m.total_crates, 0) if method == GROUND else (0, m.n_self))
    run = w.depot_run
    assert (run.stage, run.pusher) == ("", None)                         # 終わりに、動かしている途中でない
    moving = spec.placement != "fixed"                                   # cea11: 通路の端に固定は、1 回も動かない
    assert (m.depot_moves, last["moves"]) == (run.n_moves, run.n_moves) and (m.depot_moves >= 1) == moving
    assert m.depot_move_m == pytest.approx(last["moved"], abs=1e-9)
    assert m.depot_push_s == pytest.approx(sum(p.phase_s[P.DEPOT_PUSH] for p in w.pickers), abs=1e-9)
    assert (m.depot_push_s > 0.0) == moving and (method == GATE or m.depot_picker_block_s == 0.0)
    for p in w.pickers:                                                  # 作業者ごとの相の時間の合計 = 完了時間
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
    if spec.placement == "subblock":                                     # 帯ごと: 帯 1 から後の止まる位置へ、番号の順にだけ動く
        assert all(min(abs(x - s) for s in stops[1:]) <= 1e-9 for x in seen)
        assert all(a < b for a, b in zip(seen, seen[1:]))                # 戻らない・同じ帯へ 2 度動かない


@pytest.mark.parametrize("fleet,kappa", [(1, 5), (3, 1)])               # 1 台・積載 5 箱と、3 台・積載 1 箱（本番は 1〜3 台・1 と 5 箱）
@pytest.mark.parametrize("spec", [ROW, SUB])
@pytest.mark.parametrize("training,total_kg", [("overhead", 1747.2), ("vsp", 1521.0)])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_with_a_moving_depot(fleet, kappa, spec, training, total_kg, method):
    """小さな圃場（30 × 40 m・4 人・種 0）。帯の止まる位置は §6.14.1 の手計算。"""
    stops = (5.0, 15.0, 25.0) if training == "vsp" else (45.0 / 7.0, 15.0, 165.0 / 7.0)
    _watch(training, method, spec, width=30.0, h=40.0, n=4, fleet=fleet, kappa=kappa, seed=0,
           stops=stops if spec is SUB else (), total_kg=total_kg)


# 本番の区画そのもの（置き方つきの 4 つ）。2 台・種 1。帯の止まる位置は §3 の表（§6.14.1 の手計算）、届く量は §4 の手計算
_REAL = {  # 区画: (幅, 畝の長さ, 人数, 積載, 置き方, 帯の止まる位置 {仕立て: x}, 届く量 {仕立て: kg})
    "S1row":   (60.0, 40.0, 8, 5, ROW, {"overhead": (), "vsp": ()}, {"overhead": 3744.0, "vsp": 3042.0}),
    "M3row":   (100.0, 100.0, 5, 1, ROW, {"overhead": (), "vsp": ()}, {"overhead": 15840.0, "vsp": 12870.0}),
    "M3sub05": (100.0, 100.0, 5, 1, DepotSpec("subblock", 5000.0),
                {"overhead": (26.0, 74.0), "vsp": (25.0, 75.0)}, {"overhead": 15840.0, "vsp": 12870.0}),
    "M3sub03": (100.0, 100.0, 5, 1, DepotSpec("subblock", 3000.0),
                {"overhead": (18.0, 50.0, 82.0), "vsp": (17.5, 50.0, 82.5)}, {"overhead": 15840.0, "vsp": 12870.0}),
}


@pytest.mark.parametrize("name", list(_REAL))
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_on_the_real_fields(name, training, method):
    """本番の区画・人数・置き方で、同じ見張りを通す（2 台・種 1。S1 は積載 5 箱、M3 は積載 1 箱）。"""
    width, h, n, kappa, spec, stops, kg = _REAL[name]
    by = {c.name: c for c in load_setup(EXP).conditions}[name]           # 設定の区画と同じ値であること
    assert (by.width, by.length, by.pickers, by.depot_placement, by.depot_block_area) == (
        width, h, n, spec.placement, spec.block_area or None)
    _watch(training, method, spec, width=width, h=h, n=n, fleet=2, kappa=kappa, seed=1,
           stops=stops[training], total_kg=kg[training])


# ===== 本番と同じ道（掃引 → 集計 → CSV）を、小さな圃場で頭から終わりまで通す =====
def test_sweep_pipeline_writes_the_depot_columns(tmp_path):
    """run_cea02_milkrun.main が呼ぶ run_sweep・aggregate・write_records を、30 × 40 m・4 人の 2 区画（隅に固定・
    作業中の畝の前）× 台数 1・2 × 積載 1 × 仕立て 2 × 運び方 2 × 反復 1 の 16 試行で通す。"""
    s = load_setup(EXP)
    small = [ConditionSpec(name="T", scale="t", width=30.0, length=40.0, pickers=4, robots=1),
             ConditionSpec(name="Trow", scale="t", width=30.0, length=40.0, pickers=4, robots=1,
                           depot_placement="row_end")]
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
    assert len(rows) == len(cells) == 16 and list(rows[0]) == report.columns.runs      # 反復 1 なので、行 = セル
    assert list(cells[0]) == report.columns.cells
    key = lambda r: (r["training"], r["method"], r["R"])                                # noqa: E731
    fixed = {key(r): r for r in rows if r["cond"] == "T"}
    moved = {key(r): r for r in rows if r["cond"] == "Trow"}
    assert len(fixed) == len(moved) == 8 and set(fixed) == set(moved)
    cols = ("depot_moves", "depot_move_m", "depot_push_s", "depot_robot_block_s", "depot_picker_block_s")
    for k, a in fixed.items():
        b = moved[k]
        assert all(float(a[c]) == 0.0 for c in cols)                                    # 隅に固定: 5 列とも 0
        assert int(b["depot_moves"]) >= 1 and float(b["depot_move_m"]) > 0.0 and float(b["depot_push_s"]) > 0.0
        assert float(a["delivered_kg"]) == pytest.approx(float(b["delivered_kg"]), abs=1e-6)   # 届く量は置き方に依らない
        assert float(a["delivered_kg"]) == pytest.approx(1747.2 if k[0] == "overhead" else 1521.0, abs=1e-6)
