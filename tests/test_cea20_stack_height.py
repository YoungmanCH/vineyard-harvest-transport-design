"""cea20（棚の下の高さと段積み）: 積める段と箱の数、設定、箱の差し替え、出力、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/20-stack-height/plan.md。期待値は計画書 §6.12 の手計算。
シミュレーターのコードは変えない（積める数の計算と、設定と、箱の種類を順に回す実行スクリプトだけの実験）。
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import fields, replace

import pytest

import run_cea20_stack_height as run20
from run_cea20_stack_height import (LoadRow, StackCell, StackRun, cells_of, crate_levels,
                                    crate_setup, load_rows, n_trials)
from src.analysis.kappa import KappaCellAgg
from src.config.loader import (load_report, load_setup, load_training_specs, load_yaml, report_path,
                               setup_path)
from src.config.schema import Cea20Setup, KappaReportSpec, StackReportSpec
from src.domain import geometry, stacking
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.domain.stacking import Body, Crate, Load
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, grid_setup, tree_setup
from src.experiment.records import check_columns, record_columns
from src.sim_rt import engine, runner
from src.sim_rt import kinematics as kin
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import Nearest, get_policy
from src.sim_rt.state import P, PickerRT, Request, RobotRT, World

EXP = "cea20_stack_height"
EXP03 = "cea03_milkrun_sweep"
GATE = "predictive_adaptive_reject"

# 積める数（計画 §6.12 の手計算）。(機体, 箱, 積み方) →
#   (平積みの数, 房・肩・重さ・現場の上限で積める段, 上限を決める物, 段, 積載, 荷の上端 [m])
LOADS = {
    ("w038", "kg10", "flat"): (1, 5, 4, 5, 2, "cap", 1, 1, 0.473),
    ("w038", "kg10", "max"): (1, 5, 4, 5, 2, "cap", 2, 2, 0.713),
    ("w038", "kg20", "flat"): (1, 4, 3, 2, 2, "weight+cap", 1, 1, 0.538),
    ("w038", "kg20", "max"): (1, 4, 3, 2, 2, "weight+cap", 2, 2, 0.843),
    ("w060", "kg10", "flat"): (2, 4, 3, 4, 2, "cap", 1, 2, 0.75),
    ("w060", "kg10", "max"): (2, 4, 3, 4, 2, "cap", 2, 4, 0.99),
    ("w060", "kg20", "flat"): (2, 3, 2, 2, 2, "lift+weight+cap", 1, 2, 0.815),
    ("w060", "kg20", "max"): (2, 3, 2, 2, 2, "lift+weight+cap", 2, 4, 1.12),
    ("w132", "kg10", "flat"): (8, 3, 3, 3, 2, "cap", 1, 8, 0.88),
    ("w132", "kg10", "max"): (8, 3, 3, 3, 2, "cap", 2, 16, 1.12),
    ("w132", "kg20", "flat"): (8, 3, 2, 1, 2, "weight", 1, 8, 0.945),
    ("w132", "kg20", "max"): (8, 3, 2, 1, 2, "weight", 1, 8, 0.945)}
LEVELS = {"kg10": [1, 2, 4, 8, 16], "kg20": [1, 2, 4, 8]}        # 箱の種類ごとの積載（重なりを除いた水準）
KG = {"kg10": 10.0, "kg20": 20.0}                                # 1 箱の量 [kg]
RATE = {"kg10": 7.0, "kg20": 3.5}                                # 摘む速さ [箱/h]（どちらも 70 kg/h）


def _setup() -> Cea20Setup:
    s = load_setup(EXP)
    assert isinstance(s, Cea20Setup)
    return s


def _phys(crate: str, u: float, kappa: int):
    """その箱の種類の、1 つの掃引の実効設定（割当 adjacent・走る速さ 0.5 m/s）。"""
    return tree_setup(crate_setup(_setup(), crate), "adjacent", 0.5, u, kappa)


def _cond(width: float, length: float, n: int, robots: int = 1) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=robots,
                     training=load_training_specs(EXP)["overhead"])


def _run(crate: str, kappa: int, dt: float, probe=None, *, width: float = 30.0, n: int = 4,
         robots: int = 1):
    """幅 width × 40 m・棚・n 人・robots 台・u = 0.1・種 0 を、その箱の種類と積載で刻み dt で回す
    （tests/test_cea16_vehicle_handling._run と同じ形。既定は 16 と同じ 30 × 40 m・4 人）。"""
    phys = _phys(crate, 0.1, kappa)
    w = runner.build_world(_cond(width, 40.0, n, robots), phys, u=0.1, seed=0,
                           harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(GATE)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# ===== 積める段（domain.stacking。シミュレーターを使わない） =====
@pytest.mark.parametrize("ceiling,deck,step,below,up_to", [
    (1.60, 0.64, 0.24, 3, 4),        # 0.64 + 4 × 0.24 = 1.60 ちょうど: 「より低く」は 3 段、「以下」は 4 段
    (1.6001, 0.64, 0.24, 4, 4),      # 天井が 0.1 mm 高い: どちらも 4 段
    (1.5999, 0.64, 0.24, 3, 3),      # 天井が 0.1 mm 低い: どちらも 3 段
    (1.3635, 0.64, 0.24, 3, 3),      # 肩の高さ: 0.64 + 3 × 0.24 = 1.36（3.5 mm の余り）
    (1.36, 0.64, 0.24, 2, 3),        # 3 段がちょうど: 「より低く」は 2 段、「以下」は 3 段
    (1.3599, 0.64, 0.24, 2, 2),      # 0.1 mm 低い: どちらも 2 段
    (1.60, 0.233, 0.305, 4, 4),      # 0.233 + 4 × 0.305 = 1.453、5 段は 1.758
    (0.50, 0.64, 0.24, 0, 0),        # 荷台の面が天井より高い: 0 段（負にしない）
    (0.64, 0.64, 0.24, 0, 0),        # 荷台の面が天井ちょうど: 0 段
    (0.88, 0.64, 0.24, 0, 1),        # 1 段がちょうど: 「より低く」は 0 段、「以下」は 1 段
])
def test_levels_at_the_boundaries(ceiling, deck, step, below, up_to):
    assert stacking.levels_below(ceiling, deck, step) == below
    assert stacking.levels_up_to(ceiling, deck, step) == up_to


@pytest.mark.parametrize("payload,flat,capacity,tare,want", [
    (60.0, 1, 20.0, 2.0, 2),         # 60 ÷ 22 = 2.7
    (60.0, 1, 20.0, 0.0, 3),         # 箱の重さが 0 なら 60 ÷ 20 = 3 ちょうど（以下なので数える）
    (60.0, 1, 20.0, 0.001, 2),       # 箱が 1 g でもあれば 3 段は 60.003 kg で超える
    (100.0, 2, 10.0, 2.5, 4),        # 100 ÷ (2 × 12.5) = 4 ちょうど
    (100.0, 2, 10.0, 2.501, 3),      # 1 g 重いと 4 段は 100.008 kg で超える
    (300.0, 8, 20.0, 2.0, 1),        # 300 ÷ 176 = 1.7
    (300.0, 8, 10.0, 2.5, 3),        # 300 ÷ (8 × 12.5) = 3 ちょうど
    (300.0, 8, 10.0, 2.501, 2),      # 1 g 重いと 3 段は 300.024 kg で超える
    (100.0, 2, 20.0, 5.0, 2),        # 100 ÷ (2 × 25) = 2 ちょうど
    (100.0, 2, 20.0, 5.001, 1),      # 1 g 重いと 2 段は 100.004 kg で超える
    (10.0, 1, 20.0, 2.0, 0),         # 1 箱も載らない
])
def test_levels_by_weight(payload, flat, capacity, tare, want):
    assert stacking.levels_by_weight(payload, flat, Crate(capacity, tare, 0.3)) == want


def test_load_rows_match_the_hand_calculation():
    rows = load_rows(_setup())
    assert [(r.body, r.crate, r.stack) for r in rows] == list(LOADS)     # 機体 × 箱 × 積み方の順
    for r in rows:
        *head, top = LOADS[(r.body, r.crate, r.stack)]
        assert r.load == Load(*head, pytest.approx(top, abs=1e-12))
        assert r.load.levels <= 2                                        # 現場で積む段の上限
    assert max(r.load.top for r in rows) == pytest.approx(1.12, abs=1e-12)


def test_load_refuses_what_does_not_fit():
    body, box = Body(0.64, 1.061, 300.0, 8), Crate(10.0, 1.5, 0.24)
    assert stacking.load(body, box, 1.60, 1.3635, 3, "max").kappa == 24     # 上限 3 段: 房・肩・重さも 3 段
    assert stacking.load(body, box, 1.60, 1.3635, 9, "max").kappa == 24     # 上限を上げても、房・肩・重さで止まる
    two = stacking.load(body, box, 1.60, 1.3635, 2, "max")                  # 上限 2 段: 現場の上限だけが止める
    assert (two.levels, two.kappa, two.limit, two.by_cap) == (2, 16, "cap", 2)
    assert stacking.load(body, box, 1.60, 1.3635, 1, "max").kappa == 8      # 上限 1 段は平積みと同じ
    assert stacking.load(body, box, 1.0611, 1.3635, 3, "flat").by_fruit == 1   # 全高 + 0.1 mm の空き: 通る
    with pytest.raises(ValueError, match="全高"):
        stacking.load(body, box, 1.061, 1.3635, 3, "flat")               # 全高ちょうどの空き: 当たる
    with pytest.raises(ValueError, match="fruit"):
        stacking.load(Body(0.64, 0.70, 300.0, 8), box, 0.88, 1.3635, 3, "flat")   # 1 段の上端が空きちょうど
    with pytest.raises(ValueError, match="lift"):
        stacking.load(body, box, 1.60, 0.8799, 3, "flat")                # 肩が 1 段の上端より 0.1 mm 低い
    assert stacking.load(body, box, 1.60, 0.88, 3, "max").kappa == 8     # 肩が 1 段の上端ちょうど: 1 段
    with pytest.raises(ValueError, match="weight"):
        stacking.load(Body(0.64, 1.061, 91.9, 8), box, 1.60, 1.3635, 3, "flat")   # 8 箱で 92 kg
    with pytest.raises(ValueError, match=r"fruit.*lift"):                # 足りない決まりは全部を言う
        stacking.load(Body(0.64, 0.70, 300.0, 8), box, 0.88, 0.8799, 3, "flat")
    with pytest.raises(ValueError, match="積み方"):
        stacking.load(body, box, 1.60, 1.3635, 3, "double")
    with pytest.raises(ValueError, match="1 以上"):
        stacking.load(body, box, 1.60, 1.3635, 0, "max")                 # 段の上限 0
    for bad_body, bad_box in ((Body(0.64, 1.061, 300.0, 0), box),            # 平積み 0 箱
                              (body, Crate(10.0, 1.5, 0.00004)),             # 高さが 0.1 mm に満たない
                              (body, Crate(0.0004, 0.0, 0.24))):             # 箱と中身が 1 g に満たない
        with pytest.raises(ValueError, match="1 以上"):
            stacking.load(bad_body, bad_box, 1.60, 1.3635, 3, "flat")


# ===== 設定 =====
def test_setup_is_cea03_physics_with_stacking():
    s, ref = _setup(), load_setup(EXP03)
    for part in ("conditions", "robot", "picker", "crate", "dispatch", "breaks", "base_speed",
                 "robot_speed_levels", "u_levels", "harvest_modes"):
        assert getattr(s, part) == getattr(ref, part)                    # 03 と同じ値
    assert (s.trainings, s.methods, s.kappa.levels, s.kappa.robots) == (
        ["overhead"], [GATE], [1], [1, 2, 4])
    assert (s.rt.dt, s.rt.seed, s.rt.n_reps) == (0.5, 0, 2)
    st = s.stacking
    assert (st.fruit_clearance, st.lift_height, st.max_levels, st.stacks) == (
        1.60, 1.3635, 2, ["flat", "max"])
    assert {k: (c.capacity, c.tare, c.height) for k, c in st.crates.items()} == {
        "kg10": (10.0, 1.61, 0.240), "kg20": (20.0, 1.93, 0.305)}
    assert {k: (b.deck_height, b.height, b.payload, b.flat) for k, b in st.bodies.items()} == {
        "w038": (0.233, 0.764, 60.0, {"kg10": 1, "kg20": 1}),
        "w060": (0.510, 0.870, 100.0, {"kg10": 2, "kg20": 2}),
        "w132": (0.640, 1.061, 300.0, {"kg10": 8, "kg20": 8})}
    assert load_training_specs(EXP) == {"overhead": load_training_specs(EXP03)["overhead"]}


def test_crate_setup_changes_only_the_crate_values():
    s = _setup()
    assert {c: crate_levels(s, c) for c in s.stacking.crates} == LEVELS
    assert n_trials(s) == {"kg10": 60, "kg20": 48} and sum(n_trials(s).values()) == 108
    for crate in LEVELS:
        t = crate_setup(s, crate)
        assert (t.crate.capacity, t.picker.harvest_rate, t.kappa.levels) == (
            KG[crate], RATE[crate], LEVELS[crate])
        assert kin.pick_rate(t) == kin.pick_rate(s) == 70.0 / 3600.0     # 人が摘む量 [kg/s] は箱によらず同じ
        assert kin.pick_rate_net(t, 0.2) == kin.pick_rate_net(s, 0.2)    # 房の間の歩きを引いた速さも同じ
        changed = {"crate", "picker", "kappa"}
        for name in type(s).model_fields:
            if name not in changed:
                assert getattr(t, name) == getattr(s, name)
        assert t.picker.model_copy(update={"harvest_rate": 3.5}) == s.picker
        assert t.kappa.robots == [1, 2, 4]
    assert (s.crate.capacity, s.picker.harvest_rate, s.kappa.levels) == (20.0, 3.5, [1])   # 元のまま


@pytest.mark.parametrize("change,message", [
    (lambda d: d["kappa"].update(levels=[1, 2]), r"kappa.levels は \[1\]"),
    (lambda d: d["kappa"].update(robots=[]), "台数"),
    (lambda d: d["stacking"]["stacks"].append("max"), "重複"),
    (lambda d: d["stacking"]["bodies"]["w038"]["flat"].update(kg30=1), "無い箱の種類"),
    (lambda d: d["stacking"]["bodies"]["w038"]["flat"].update(kg10=0), "flat の箱の数は 1 以上"),
    (lambda d: d["stacking"]["bodies"]["w038"].update(height=0.2), "荷台の面"),
    (lambda d: d["stacking"].update(max_levels=0), "max_levels"),
    (lambda d: d["stacking"]["crates"].update(kg30={"capacity": 30.0, "tare": 2.0, "height": 0.3}),
     "機体が"),
    (lambda d: d["stacking"].update(fruit_clearance=1.061), "w132.*全高"),
    (lambda d: d["stacking"].update(lift_height=0.87), r"w132.*kg10.*lift"),
    (lambda d: d["stacking"]["bodies"]["w038"].update(payload=20.0), r"w038.*kg20.*weight"),
])
def test_setup_rejects_what_cannot_be_run(change, message):
    d = load_yaml(setup_path(EXP))
    Cea20Setup(**d)                                                      # 元の設定は通る
    change(d)
    with pytest.raises(ValueError, match=message):
        Cea20Setup(**d)


def test_report_columns_cover_cea03():
    report = load_report(EXP, StackReportSpec)
    runs, cells, loads = report.columns.runs, report.columns.cells, report.columns.loads
    check_columns({"runs": (runs, StackRun), "cells": (cells, StackCell),
                   "loads": (loads, LoadRow)})
    assert runs[0] == "crate" and cells[0] == "crate"
    assert loads == ["body", "crate", "stack", *(f.name for f in fields(Load))]
    for cls in (StackRun, StackCell, LoadRow):                           # 足した列が、記録のほかの列と重ならない
        names = record_columns(cls)
        assert len(names) == len(set(names))
    ref = load_report(EXP03, KappaReportSpec).columns                    # 03 の列を全部含む
    assert set(ref.runs) <= set(runs) and set(ref.cells) <= set(cells)
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(runs + cells)   # 式の列は出さない


# ===== 出力（シミュレーションは回さない。掃引を偽物に差し替えて、列と行の数だけを見る） =====
def _mark(s, kappa: int, rep: int) -> float:
    """偽物の掃引が完了時間に入れる値（その試行に渡された設定の 1 箱の量・摘む速さと、積載・反復から決まる）。"""
    return 1000.0 * s.crate.capacity + 100.0 * s.picker.harvest_rate + kappa + 3600.0 * rep


def _fake_sweep(s, _trainings):
    """kappa_sweep.run_sweep と同じ格子の記録を返す偽物。完了時間に、渡された設定の値を埋める。"""
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    out = []
    for c in grid_setup(s).conditions:
        for tr in s.trainings:
            for method in s.methods:
                for v in s.robot_speed_levels:
                    for kappa in s.kappa.levels:
                        for rep in range(s.rt.n_reps):
                            cell = KappaCell(cond=c.name.rpartition("R")[0], training=tr,
                                             mode="adjacent", v=v, u=0.1, method=method,
                                             kappa=kappa, N=c.pickers, R=c.robots)
                            m = replace(zero, total_crates=1, makespan_s=_mark(s, kappa, rep))
                            out.append(KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0), m))
    return out


def test_main_writes_the_crate_column_for_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(run20, "HERE", tmp_path)
    monkeypatch.setattr(run20, "run_sweep", _fake_sweep)
    run20.main()
    out = tmp_path / "results" / EXP
    report = load_report(EXP, StackReportSpec)
    with open(out / "runs.csv", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with open(out / "cells.csv", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    with open(out / "loads.csv", encoding="utf-8") as f:
        loads = list(csv.DictReader(f))
    assert list(runs[0]) == report.columns.runs and list(cells[0]) == report.columns.cells
    assert list(loads[0]) == report.columns.loads
    assert (len(runs), len(cells), len(loads)) == (108, 54, 12)
    for r in runs:                                       # 行の箱の種類 = その行を回した設定の箱
        assert int(r["kappa"]) in LEVELS[r["crate"]]
        assert (r["training"], r["method"], float(r["v"])) == ("overhead", GATE, 0.5)
        assert float(r["makespan_s"]) == pytest.approx(
            1000.0 * KG[r["crate"]] + 100.0 * RATE[r["crate"]] + int(r["kappa"])
            + 3600.0 * int(r["rep"]), abs=1e-9)
    keys = {(r["crate"], r["cond"], r["kappa"], r["R"], r["rep"]) for r in runs}
    assert len(keys) == 108                              # 同じ試行が 2 行無い
    assert {(r["cond"], r["R"]) for r in runs} == {(c, r) for c in ("S1", "M3") for r in "124"}
    assert [sum(1 for r in runs if r["crate"] == c) for c in LEVELS] == [60, 48]
    for c in cells:                                      # セルは箱の種類ごと。反復 2 回の平均
        assert int(c["n_reps"]) == 2
        mean = 1000.0 * KG[c["crate"]] + 100.0 * RATE[c["crate"]] + int(c["kappa"]) + 1800.0
        assert float(c["makespan_h"]) == pytest.approx(mean / 3600.0, rel=1e-12)
    for row in loads:                                    # 機体の行の積載が、その箱の種類の cells にある
        want = LOADS[(row["body"], row["crate"], row["stack"])]
        assert (int(row["levels"]), int(row["kappa"]), row["limit"]) == (want[6], want[7], want[5])
        assert float(row["top"]) == pytest.approx(want[8], abs=1e-12)
        key = (row["crate"], row["kappa"])
        assert sum(1 for c in cells if (c["crate"], c["kappa"]) == key) == 6     # 区画 2 × 台数 3
    for name, src in (("setup.yaml", setup_path(EXP)), ("report.yaml", report_path(EXP))):
        assert (out / name).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["kappa_levels"] == LEVELS and meta["robot_levels"] == [1, 2, 4]
    assert meta["stacking"]["fruit_clearance"] == 1.60


def test_cells_of_does_not_mix_crates():
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    cell = KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, GATE, 8, 8, 1)   # 積載 8 箱は両方の箱にある
    runs = [StackRun(crate, KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0),
                                     replace(zero, total_crates=1, makespan_s=3600.0 * (k + rep))))
            for k, crate in enumerate(LEVELS) for rep in (0, 1)]
    got = cells_of(runs)
    assert all(isinstance(c.agg, KappaCellAgg) and c.agg.n_reps == 2 for c in got)
    assert [(c.crate, c.agg.makespan_h) for c in got] == [("kg10", 0.5), ("kg20", 1.5)]


# ===== 動かして確かめる 2: 足し算との一致（手組みの世界。x = 0 の 1 本の線の上。距離は y の差） =====
@pytest.mark.parametrize("crate,kappa,tours,total", [
    ("kg10", 16, 1, 292.0), ("kg20", 8, 1, 292.0),       # 積載が 3 箱より多い: 1 巡回
    ("kg10", 2, 2, 444.0), ("kg20", 2, 2, 444.0)])       # 積載 2 箱: 2 箱で満載になり、拠点へ戻ってから 3 箱め
def test_three_crates_match_the_sum(crate, kappa, tours, total):
    """(0, 20)・(0, 40)・(0, 60) で、0 s から満杯で待つ作業者 3 人（摘む房は無い）。ロボットは拠点 (0, 0) に 1 台。

    手前 2.0 m で止まる: (20 − 2) ÷ 0.5 = 36 s → 交換 10（46）→ 20 m 先へ 40 s（86）→ 交換 10（96）。
    積載が 3 箱より多い時: → 40 s（136）→ 交換 10（146）→ 拠点へ 58 ÷ 0.5 = 116 s（262）→ 降ろす 3 × 10（292）。
    積載 2 箱の時（満載 → 拠点の分かれ道）: → 拠点へ 38 ÷ 0.5 = 76 s（172）→ 降ろす 2 × 10（192）
    → 58 m 先へ 116 s（308）→ 交換 10（318）→ 拠点へ 116 s（434）→ 降ろす 10（444）。
    箱の量は時間に入らない（どちらの箱でも同じ秒）。
    配車は、満杯で待つ人へ近い順に行く決まり（Nearest。tests/test_cea16_vehicle_handling と同じ）。
    """
    phys = _phys(crate, 0.0, kappa)
    box = phys.crate.capacity
    pickers = tuple(PickerRT(pos=(0.0, 20.0 * (i + 1)), seq=(), crate_kg=box, phase=P.WAITING)
                    for i in range(3))
    w = World(field=Field(10.0, 100.0), box_kg=box, pickers=pickers,
              robots=(RobotRT(pos=(0.0, 0.0)),))
    w.requests = [Request(i, p.pos) for i, p in enumerate(pickers)]
    c, pol, most = Clock(dt=0.5), Nearest(), 0
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        most = max(most, w.robots[0].bin_count)
    r = w.robots[0]
    assert box == KG[crate] and (r.n_served, r.n_tours) == (3, tours)
    assert most == min(3, kappa)                             # 荷台のいちばん多い時（積載 2 箱は満載になる）
    assert r.busy_total_s == pytest.approx(total, abs=1e-6)  # 初めから終わりまで動き続ける
    assert total - 1e-6 <= c.t <= total + 0.5 + 1e-6         # 終わりは tick の終わり（最大 0.5 s）
    for p in pickers:
        assert p.phase is P.DONE
        assert p.phase_s[P.EXCHANGING] == pytest.approx(10.0, abs=1e-6)
    assert w.delivered_kg == pytest.approx(3 * box)


# ===== 動かして確かめる 1: 刻みの一致 =====
S1_KG = 3744.0                                           # 60 × 40 m の棚の総量（計画 §6.12）


@pytest.mark.parametrize("crate", ["kg10", "kg20"])
def test_dt05_matches_dt005_at_load_one(crate):
    """積載 1 箱（02・16 と同じ基準）。10 kg の箱は、箱の数が 2 倍になる新しい条件。"""
    _, a = _run(crate, 1, 0.5)
    _, b = _run(crate, 1, 0.05)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


@pytest.mark.parametrize("crate,kappa", [("kg10", 16), ("kg20", 8)])
def test_dt_gap_at_the_largest_load_is_measured(crate, kappa, capsys):
    """積載 2 箱以上の History-gate は、刻みで配車の分かれ道が入れ替わることがある（13 の result.md §2.2 の限界）。

    本番の区画 S1（60 × 40 m・8 人）で、いちばん大きい積載の差を測って出す（合否は付けない。値は result.md に書く）。
    落とすのは、刻みに依らないはずの 2 つ（箱の数・届いた量）が食い違った時だけ。
    """
    _, a = _run(crate, kappa, 0.5, width=60.0, n=8)
    _, b = _run(crate, kappa, 0.05, width=60.0, n=8)
    gap = (a.makespan_s - b.makespan_s) / b.makespan_s
    with capsys.disabled():
        print(f"\ncea20 dt gap {crate} kappa={kappa}: 0.5 s {a.makespan_s:.1f} s / "
              f"0.05 s {b.makespan_s:.1f} s / {gap:+.3%}")
    assert a.total_crates == b.total_crates              # S1 は 1 人 2 畝まで（15 畝・8 人）で、箱の数は動かない
    assert a.delivered_kg == pytest.approx(S1_KG, abs=1e-6)
    assert b.delivered_kg == pytest.approx(S1_KG, abs=1e-6)


# ===== 動かして確かめる 3: 毎 tick の見張り =====
@pytest.mark.parametrize("crate,kappa,robots", [
    ("kg10", 16, 1), ("kg20", 8, 1),                     # いちばん大きい積載・1 台
    ("kg10", 2, 1),                                      # 積載 2 箱・1 台: 満載 → 拠点の分かれ道を通る
    ("kg10", 16, 4), ("kg20", 8, 4), ("kg10", 2, 2)])    # 2 台・4 台（本番の台数）
def test_no_impossible_moves(crate, kappa, robots, capsys):
    box, bad, prev_p, prev_r, far, most = KG[crate], [], [], [], [0.0], [0]

    def probe(w):
        now_p, now_r = [p.pos for p in w.pickers], [r.pos for r in w.robots]
        for a, b in zip(prev_p, now_p):
            if geometry.distance(a, b) > 0.79 * 1.0 + 1e-6:      # 歩く速さ × (刻み + 持ち越しの上限 0.5 s)
                bad.append(f"人が 1 tick に動きすぎた {a} {b}")
        for a, b in zip(prev_r, now_r):
            far[0] = max(far[0], geometry.distance(a, b))
            if geometry.distance(a, b) > 0.5 * 0.5 + 1e-6:       # 走る速さ × 刻み
                bad.append(f"ロボットが 1 tick に動きすぎた {a} {b}")
        prev_p[:], prev_r[:] = now_p, now_r
        for x, y in now_p + now_r:
            if not (-1e-9 <= x <= 60.0 + 1e-9 and -1e-9 <= y <= 40.0 + 1e-9):
                bad.append(f"圃場の外に出た {(x, y)}")
        for p in w.pickers:
            if p.crate_kg > box + 1e-9:
                bad.append(f"箱が 1 箱の量を超えた {p.crate_kg}")
        for r in w.robots:
            most[0] = max(most[0], r.bin_count)
            if not 0 <= r.bin_count <= kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if not -1e-9 <= r.carrying_kg <= r.bin_count * box + 1e-6:
                bad.append(f"荷台の重さが箱の数に合わない {r.carrying_kg} {r.bin_count}")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")

    w, m = _run(crate, kappa, 0.5, probe=probe, width=60.0, n=8, robots=robots)   # 区画 S1 と同じ大きさ・人数
    with capsys.disabled():
        print(f"\ncea20 watch {crate} kappa={kappa} R={robots}: 荷台の最大 {most[0]} 箱 / "
              f"巡回 {m.n_tours} 回 / 交換 {m.n_exchanges} 箱 / 自分で運ぶ {m.n_self} 箱")
    assert bad == []
    assert far[0] == pytest.approx(0.5 * 0.5, abs=1e-6)                  # 最大の移動 = 走る速さ × 刻み
    assert w.delivered_kg == pytest.approx(S1_KG, abs=1e-6)              # 届いた量 = 手計算の総量
    assert m.n_crates_eff == m.total_crates
    # 端数の箱は 1 人 1 つまで（8 人）。10 kg の箱は 375〜382 箱、20 kg の箱は 188〜195 箱
    assert math.ceil(S1_KG / box) <= m.total_crates <= math.floor(S1_KG / box) + 8
    assert m.n_ground == 0 and len(w.robots) == robots
    assert sum(r.n_served for r in w.robots) == m.n_exchanges           # 交換の数 = ロボットが受け取った箱
    if robots == 1:
        assert m.n_tours < m.n_exchanges and most[0] >= 2               # 2 箱以上を積んだ巡回がある
    if kappa == 2:
        assert most[0] == 2                                              # 満載になった（満載 → 拠点を通る）
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
