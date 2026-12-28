"""cea16（機体の条件: 箱を扱う時間・走る速さ）: 設定、水準の差し替え、出力、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/16-vehicle-handling/plan.md。期待値は計画書 §6.11 の手計算。
シミュレーターのコードは変えない（設定と、水準を順に回す実行スクリプトだけの実験）。
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import fields, replace

import pytest

import run_cea16_vehicle_handling as run16
from run_cea16_vehicle_handling import VehicleCell, VehicleRun, cells_of, level_setup, sweeps
from src.analysis.kappa import KappaCellAgg
from src.config.loader import (load_report, load_setup, load_training_specs, load_yaml, report_path,
                               setup_path)
from src.config.schema import Cea16Setup, KappaReportSpec, VehicleReportSpec
from src.domain import geometry
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, grid_setup, tree_setup
from src.experiment.records import check_columns, record_columns
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import GroundOldest, Nearest, get_policy
from src.sim_rt.state import GroundCrate, P, PickerRT, Request, RobotRT, World
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea16_vehicle_handling"
EXP03 = "cea03_milkrun_sweep"
EXP07 = "cea07_crate_buffer"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"

# 水準の名前 → (運び方, 人との交換 [s], 拠点で 1 箱を降ろす [s], 畝の箱を積む [s], 走る速さ [m/s])。計画 §3
LEVELS = {"hw_th10": (GATE, 10.0, 10.0, 10.0, 0.5), "hw_th05": (GATE, 5.0, 5.0, 10.0, 0.5),
          "hw_th15": (GATE, 15.0, 15.0, 10.0, 0.5), "hw_v03": (GATE, 10.0, 10.0, 10.0, 0.3),
          "hw_v09": (GATE, 10.0, 10.0, 10.0, 0.9),
          "gm_tm10": (GROUND, 10.0, 10.0, 10.0, 0.5), "gm_tm15": (GROUND, 10.0, 15.0, 15.0, 0.5),
          "gm_tm20": (GROUND, 10.0, 20.0, 20.0, 0.5), "gm_tm25": (GROUND, 10.0, 25.0, 25.0, 0.5),
          "gm_tm30": (GROUND, 10.0, 30.0, 30.0, 0.5), "gm_v03": (GROUND, 10.0, 20.0, 20.0, 0.3),
          "gm_v09": (GROUND, 10.0, 20.0, 20.0, 0.9)}
SLOW = ["hw_v03", "gm_v03"]                              # 4・5 台を足す水準


def _setup() -> Cea16Setup:
    s = load_setup(EXP)
    assert isinstance(s, Cea16Setup)
    return s


def _phys(level: str, u: float, kappa: int):
    """その水準の、1 つの掃引の実効設定（割当 adjacent。走る速さは、その水準の robot_speed_levels の値）。"""
    s = _setup()
    t = level_setup(s, {x.name: x for x in s.vehicle.levels}[level])
    (v,) = t.robot_speed_levels
    return tree_setup(t, "adjacent", v, u, kappa)


def _cond(training: str, width: float, length: float, n: int) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=1,
                     training=load_training_specs(EXP)[training])


def _run(level: str, training: str, kappa: int, dt: float, probe=None):
    """30 × 40 m・4 人・1 台・u = 0.1・種 0 を、その水準で刻み dt で回す（tests/test_cea02_milkrun._run_real と同じ形）。"""
    phys = _phys(level, 0.1, kappa)
    w = runner.build_world(_cond(training, 30.0, 40.0, 4), phys, u=0.1, seed=0,
                           harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(LEVELS[level][0])
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# ===== 設定 =====
def test_setup_is_cea07_physics_with_vehicle_levels():
    s, ref = _setup(), load_setup(EXP07)
    for part in ("conditions", "robot", "picker", "crate", "breaks"):
        assert getattr(s, part) == getattr(ref, part)                    # 区画・基準のロボットと作業者は 07 と同じ
    assert s.dispatch == ref.dispatch.model_copy(update={"second_robot": True}) and not ref.dispatch.second_robot   # 配車は、2 台めだけが違う（cea15 F19）
    assert (s.robot.exchange_time, s.robot.unload_time, s.robot.unload_time_per_crate,
            s.robot.ground_load_time, s.robot.speed) == (10.0, 0.0, 10.0, 10.0, 0.5)
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed)
    assert (s.kappa.levels, s.kappa.robots) == ([1, 5], [1, 2, 3])
    assert s.rt == ref.rt.model_copy(update={"n_reps": 2})               # 刻み 0.5 s・種 0 から・反復 2 回
    assert s.output_formats == ref.output_formats.model_copy(update={"figures_png": False})
    assert (s.methods, s.trainings) == ([GATE, GROUND], ["overhead", "vsp"])
    got = {lv.name: (lv.method, lv.exchange_time, lv.unload_time_per_crate, lv.ground_load_time,
                     lv.speed) for lv in s.vehicle.levels}
    assert list(got) == list(LEVELS)
    assert got == {
        "hw_th10": (GATE, None, None, None, None), "hw_th05": (GATE, 5.0, 5.0, None, None),
        "hw_th15": (GATE, 15.0, 15.0, None, None), "hw_v03": (GATE, None, None, None, 0.3),
        "hw_v09": (GATE, None, None, None, 0.9),
        "gm_tm10": (GROUND, None, None, None, None), "gm_tm15": (GROUND, None, 15.0, 15.0, None),
        "gm_tm20": (GROUND, None, 20.0, 20.0, None), "gm_tm25": (GROUND, None, 25.0, 25.0, None),
        "gm_tm30": (GROUND, None, 30.0, 30.0, None), "gm_v03": (GROUND, None, 20.0, 20.0, 0.3),
        "gm_v09": (GROUND, None, 20.0, 20.0, 0.9)}
    assert [(e.levels, e.kappa.levels, e.kappa.robots) for e in s.vehicle.extra] == [
        (SLOW, [1], [4, 5])]
    assert len(s.robot_speed_levels) == 1                                # 基準の速さは 1 つ（水準が差し替える）
    # 運び方が読む値の組が、水準の間で重ならない（History-gate は交換・降ろす・速さ、置き運用は積む・降ろす・速さ）
    read = [(m, x if m == GATE else g, u, v) for m, x, u, g, v in LEVELS.values()]
    assert len(set(read)) == len(LEVELS)
    tr, ref_tr = load_training_specs(EXP), load_training_specs(EXP03)
    assert tr == {name: ref_tr[name] for name in ("overhead", "vsp")}    # 仕立ては 03 と同じ値


def test_sweeps_change_only_the_vehicle_values():
    s = _setup()
    base = s.model_dump()
    n_by_level: dict[str, int] = {}
    n_by_part = [0, 0]                                                   # 本体・台数を足す分
    for k, (lv, t) in enumerate(sweeps(s)):
        method, exchange, unload, load, speed = LEVELS[lv.name]
        assert t.methods == [method]
        get_policy(method)                                               # 知らない運び方の名前は、ここで落ちる
        assert (t.robot.exchange_time, t.robot.unload_time_per_crate, t.robot.ground_load_time) == (
            exchange, unload, load)
        assert (t.robot_speed_levels, t.base_speed) == ([speed], speed)
        part = 0 if k < 12 else 1
        assert (t.kappa.levels, t.kappa.robots) == (([1, 5], [1, 2, 3]), ([1], [4, 5]))[part]
        for mode in t.harvest_modes:                                     # 掃引が実際に使う実効の設定
            for kappa in t.kappa.levels:
                r = tree_setup(grid_setup(t), mode, speed, 0.1, kappa).robot
                assert (r.exchange_time, r.unload_time, r.unload_time_per_crate, r.ground_load_time,
                        r.speed, r.bin_capacity, r.pickup_radius) == (
                    exchange, 0.0, unload, load, speed, kappa, 2.0)
        got = t.model_dump()
        for key in base:                                                 # ほかの値は元のまま
            if key == "robot":
                diff = {f for f in base["robot"] if got["robot"][f] != base["robot"][f]}
                assert diff <= {"exchange_time", "unload_time_per_crate", "ground_load_time"}
            elif key not in ("methods", "kappa", "robot_speed_levels", "base_speed"):
                assert got[key] == base[key]
        n = (len(t.conditions) * len(t.kappa.robots) * len(t.kappa.levels) * len(t.trainings)
             * len(t.methods) * t.rt.n_reps)
        n_by_level[lv.name] = n_by_level.get(lv.name, 0) + n
        n_by_part[part] += n
    assert [lv.name for lv, _ in sweeps(s)] == [*LEVELS, *SLOW]
    assert n_by_part == [576, 32] and sum(n_by_part) == 608
    assert n_by_level == {name: (64 if name in SLOW else 48) for name in LEVELS}
    assert (s.methods, s.robot_speed_levels, s.robot.exchange_time) == (
        [GATE, GROUND], [0.5], 10.0)                                     # 元の設定は変わらない


@pytest.mark.parametrize("change,message", [
    (lambda d: d["vehicle"]["levels"].append({"name": "hw_th05", "method": GATE}), "重複"),
    (lambda d: d["vehicle"]["levels"].append({"name": "x", "method": "self_transport"}), "無い運び方"),
    (lambda d: d["vehicle"]["extra"][0]["levels"].append("hw_v99"), "無い名前"),
    (lambda d: d["vehicle"]["extra"][0]["kappa"].update(robots=[]), "台数"),
    (lambda d: d["vehicle"]["extra"][0]["kappa"].update(robots=[3, 4]), "2 度"),
    (lambda d: d["vehicle"]["extra"][0]["levels"].append("gm_v03"), "2 度"),
])
def test_setup_rejects_inconsistent_vehicle_sweeps(change, message):
    d = load_yaml(setup_path(EXP))
    Cea16Setup(**d)                                                      # 元の設定は通る
    change(d)
    with pytest.raises(ValueError, match=message):
        Cea16Setup(**d)


def test_report_columns_cover_cea03_and_cea07():
    report = load_report(EXP, VehicleReportSpec)
    runs, cells = report.columns.runs, report.columns.cells
    check_columns({"runs": (runs, VehicleRun), "cells": (cells, VehicleCell)})
    head = ["level", "exchange_time", "unload_time_per_crate", "ground_load_time"]
    assert runs[:4] == head and cells[:4] == head
    for cls in (VehicleRun, VehicleCell):                                # 水準の列が、記録のほかの列と重ならない
        names = record_columns(cls)
        assert len(names) == len(set(names))
    for other in (EXP03, EXP07):                         # 03・07 の列を全部含む（13 の基準の行と列ごとに比べる）
        ref = load_report(other, KappaReportSpec).columns
        assert set(ref.runs) <= set(runs) and set(ref.cells) <= set(cells)
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(runs + cells)   # 式の列は出さない


# ===== 出力（シミュレーションは回さない。掃引を偽物に差し替えて、列と行の数だけを見る） =====
def _mark(s, rep: int) -> float:
    """偽物の掃引が完了時間に入れる値（その試行に渡された設定の 3 つの秒数と反復から決まる）。"""
    r = s.robot
    return (1000.0 * r.exchange_time + 100.0 * r.unload_time_per_crate + r.ground_load_time
            + 3600.0 * rep)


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
                            m = replace(zero, total_crates=1, makespan_s=_mark(s, rep))
                            out.append(KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0), m))
    return out


def test_main_writes_level_columns_for_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(run16, "HERE", tmp_path)
    monkeypatch.setattr(run16, "run_sweep", _fake_sweep)
    run16.main()
    out = tmp_path / "results" / EXP
    report = load_report(EXP, VehicleReportSpec)
    with open(out / "runs.csv", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with open(out / "cells.csv", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    assert list(runs[0]) == report.columns.runs and list(cells[0]) == report.columns.cells
    assert (len(runs), len(cells)) == (608, 304)
    for r in runs:                                       # 行の水準の列 = その行を回した設定の値
        method, exchange, unload, load, speed = LEVELS[r["level"]]
        got = (r["method"], float(r["exchange_time"]), float(r["unload_time_per_crate"]),
               float(r["ground_load_time"]), float(r["v"]))
        assert got == (method, exchange, unload, load, speed)
        assert float(r["makespan_s"]) == pytest.approx(
            1000.0 * exchange + 100.0 * unload + load + 3600.0 * int(r["rep"]), abs=1e-9)
    keys = {(r["level"], r["cond"], r["training"], r["kappa"], r["R"], r["rep"]) for r in runs}
    assert len(keys) == 608                              # 同じ試行が 2 行無い
    for c in cells:                                      # セルは水準ごと。反復 2 回の平均
        _, exchange, unload, load, _ = LEVELS[c["level"]]
        assert int(c["n_reps"]) == 2
        mean = 1000.0 * exchange + 100.0 * unload + load + 1800.0
        assert float(c["makespan_h"]) == pytest.approx(mean / 3600.0, rel=1e-12)
    assert sum(1 for r in runs if r["R"] in ("4", "5")) == 32
    assert {r["level"] for r in runs if r["R"] in ("4", "5")} == set(SLOW)
    for name, src in (("setup.yaml", setup_path(EXP)), ("report.yaml", report_path(EXP))):
        assert (out / name).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert [lv["name"] for lv in meta["vehicle"]["levels"]] == list(LEVELS)


def test_cells_of_does_not_mix_levels():
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    cell = KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, GROUND, 1, 8, 1)
    runs = [VehicleRun(name, x[1], x[2], x[3], KappaRun(
                cell, rep, rep, KappaTheory(0.0, 0.0, 0.0),
                replace(zero, total_crates=1, makespan_s=3600.0 * (k + rep))))
            for k, (name, x) in enumerate(LEVELS.items()) for rep in (0, 1)]
    got = cells_of(runs)
    assert all(isinstance(c.agg, KappaCellAgg) and c.agg.n_reps == 2 for c in got)
    assert [(c.level, c.exchange_time, c.unload_time_per_crate, c.ground_load_time,
             c.agg.makespan_h) for c in got] == [
        (name, x[1], x[2], x[3], k + 0.5) for k, (name, x) in enumerate(LEVELS.items())]


# ===== 動かして確かめる 2: 足し算との一致（手組みの世界。x = 0 の 1 本の線の上。距離は y の差） =====
#   物理は、その水準の実効の設定（_phys）。手前で止まる距離は設定の 2.0 m。箱は 10 kg（手組みの世界の箱の大きさ）。
def _run_line(w: World, phys, pol) -> Clock:
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


@pytest.mark.parametrize("level,kappa,n,log,end", [
    # 積載 5・2 箱・30 s: (20 − 2) ÷ 0.5 = 36 → 積む 30（66）→ 20 m 先へ 40 s（106）→ 積む 30（136）
    #   → 拠点へ 38 ÷ 0.5 = 76 s（212）→ 降ろす 2 × 30（272）
    ("gm_tm30", 5, 2, [(0, 0.0, 36.0, 212.0), (1, 0.0, 106.0, 212.0)], 272.0),
    # 積載 1・2 箱・30 s: 36 → 66 → 拠点 102 → 降ろす 30（132）→ 2 箱目へ 76 s（208）→ 238 → 拠点 314 → 344
    ("gm_tm30", 1, 2, [(0, 0.0, 36.0, 102.0), (1, 0.0, 208.0, 314.0)], 344.0),
    # 0.3 m/s・20 s・1 箱: 18 ÷ 0.3 = 60 → 積む 20（80）→ 拠点 140 → 降ろす 20（160）
    ("gm_v03", 1, 1, [(0, 0.0, 60.0, 140.0)], 160.0),
    # 0.9 m/s・20 s・1 箱: 18 ÷ 0.9 = 20 → 積む 20（40）→ 拠点 60 → 降ろす 20（80）
    ("gm_v09", 1, 1, [(0, 0.0, 20.0, 60.0)], 80.0),
])
def test_ground_tours_match_the_sum(level, kappa, n, log, end):
    """(0, 20) と (0, 40) に、0 s に置かれた箱（n 箱まで）。作業者はいない。ロボットは拠点 (0, 0) に 1 台。"""
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(), robots=(RobotRT(pos=(0.0, 0.0)),))
    w.ground = [GroundCrate(i, 0, (0.0, 20.0 * (i + 1)), 10.0, 0.0) for i in range(n)]
    w.n_dropped = n
    c = _run_line(w, _phys(level, 0.0, kappa), GroundOldest())
    r = w.robots[0]
    assert [x[0] for x in w.crate_log] == [x[0] for x in log]
    for got, want in zip(w.crate_log, log):
        assert got == pytest.approx(want, abs=1e-6)
    assert r.n_served == n and r.busy_total_s == pytest.approx(end, abs=1e-6)   # 初めから終わりまで動き続ける
    assert end - 1e-6 <= c.t <= end + 0.5 + 1e-6            # 終わりは tick の終わり（最大 0.5 s）
    assert w.delivered_kg == pytest.approx(10.0 * n) and w.ground == []


@pytest.mark.parametrize("level,kappa,n,end", [
    # 積載 5・2 人・15 s: 36 → 交換 15（51）→ 20 m 先へ 40 s（91）→ 交換 15（106）→ 拠点へ 76 s（182）
    #   → 降ろす 2 × 15（212）
    ("hw_th15", 5, 2, 212.0),
    # 積載 1・1 人・5 s: 36 → 交換 5（41）→ 拠点 77 → 降ろす 5（82）
    ("hw_th05", 1, 1, 82.0),
    # 0.3 m/s・10 s・1 人: 60 → 交換 10（70）→ 拠点 130 → 降ろす 10（140）
    ("hw_v03", 1, 1, 140.0),
    # 0.9 m/s・10 s・1 人: 20 → 交換 10（30）→ 拠点 50 → 降ろす 10（60）
    ("hw_v09", 1, 1, 60.0),
])
def test_exchange_tours_match_the_sum(level, kappa, n, end):
    """(0, 20) と (0, 40) で、0 s から満杯で待つ作業者（n 人まで。摘む房は無い）。ロボットは拠点に 1 台。

    配車は、満杯で待つ人へ近い順に行く決まり（Nearest。tests/test_cea02_milkrun と同じ）。交換と降ろす時間は、
    配車の決まりに依らず同じ関数（agents._pickup・_deliver）が読む。
    """
    pickers = tuple(PickerRT(pos=(0.0, 20.0 * (i + 1)), seq=(), crate_kg=10.0, phase=P.WAITING)
                    for i in range(n))
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=pickers,
              robots=(RobotRT(pos=(0.0, 0.0)),))
    w.requests = [Request(i, p.pos) for i, p in enumerate(pickers)]
    c = _run_line(w, _phys(level, 0.0, kappa), Nearest())
    r = w.robots[0]
    assert (r.n_served, r.n_tours) == (n, 1)
    assert r.busy_total_s == pytest.approx(end, abs=1e-6)   # 初めから終わりまで動き続ける
    assert end - 1e-6 <= c.t <= end + 0.5 + 1e-6            # 終わりは tick の終わり（最大 0.5 s）
    for p in pickers:                                       # 作業者が手を止めるのは、その水準の交換の秒数
        assert p.phase is P.DONE
        assert p.phase_s[P.EXCHANGING] == pytest.approx(LEVELS[level][1], abs=1e-6)
    assert w.delivered_kg == pytest.approx(10.0 * n)


# ===== 動かして確かめる 1・3 で使う組（水準の両端。計画 §6.12） =====
# History-gate は積載 1 箱（積載 2 箱以上の予測型の刻みの差は、13 で限界として確かめた）。置き運用は積載 5 箱
CASES = [("hw_th05", "vsp", 1), ("hw_th15", "overhead", 1),
         ("hw_v03", "vsp", 1), ("hw_v09", "overhead", 1),
         ("gm_tm30", "vsp", 5), ("gm_v03", "overhead", 5), ("gm_v09", "vsp", 5)]
TOTAL_KG = {"overhead": 1747.2, "vsp": 1521.0}           # 30 × 40 m の総量（計画 §6.11.3）


# ===== 動かして確かめる 1: 刻みの一致 =====
@pytest.mark.parametrize("level,training,kappa", CASES)
def test_dt05_matches_dt005_at_the_level_extremes(level, training, kappa):
    _, a = _run(level, training, kappa, 0.5)
    _, b = _run(level, training, kappa, 0.05)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    if LEVELS[level][0] == GROUND:                                       # 07 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                # 02 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 3: 毎 tick の見張り =====
@pytest.mark.parametrize("level,training,kappa", CASES)
def test_no_impossible_moves_at_the_level_extremes(level, training, kappa):
    spec = load_training_specs(EXP)[training]
    method, v_robot, total_kg = LEVELS[level][0], LEVELS[level][4], TOTAL_KG[training]
    rw = 30.0 / math.floor(30.0 / spec.row_spacing)
    h, vsp, bad, prev_p, prev_r, far = 40.0, spec.topology == "vsp", [], [], [], [0.0]

    def probe(w):
        now_p, now_r = [p.pos for p in w.pickers], [r.pos for r in w.robots]
        for a, b in zip(prev_p, now_p):
            if geometry.distance(a, b) > 0.79 * 1.0 + 1e-6:      # 歩く速さ × (刻み + 持ち越しの上限 0.5 s)
                bad.append(f"人が 1 tick に動きすぎた {a} {b}")
            if vsp and 0 < a[1] < h and 0 < b[1] < h and (
                    math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5)):
                bad.append(f"人が畝の途中で樹冠を越えた {a} {b}")
        for a, b in zip(prev_r, now_r):
            far[0] = max(far[0], geometry.distance(a, b))
            if geometry.distance(a, b) > v_robot * 0.5 + 1e-6:           # その水準の走る速さ × 刻み
                bad.append(f"ロボットが 1 tick に動きすぎた {a} {b}")
        prev_p[:], prev_r[:] = now_p, now_r
        for x, y in now_p + now_r:
            if not (-1e-9 <= x <= 30.0 + 1e-9 and -1e-9 <= y <= h + 1e-9):
                bad.append(f"圃場の外に出た {(x, y)}")
        for who in range(len(w.pickers)):
            if crate_too_heavy(w, who):
                bad.append(f"箱が 20 kg を超えた {w.pickers[who].crate_kg}")
        for r in w.robots:
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")

    w, m = _run(level, training, kappa, 0.5, probe=probe)
    assert bad == []
    assert far[0] == pytest.approx(v_robot * 0.5, abs=1e-6)              # 最大の移動 = その水準の速さ × 刻み
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量
    assert m.n_crates_eff == m.total_crates
    # 端数の箱は 1 人 1 つまで（4 人）。最後の房の残りを載せた箱（F17）も 1 人 1 つまで
    assert math.ceil(total_kg / 20.0) - 4 <= m.total_crates <= math.floor(total_kg / 20.0) + 4
    if method == GROUND:
        assert m.n_ground == m.total_crates and m.n_self == 0
        assert m.n_tours < m.n_exchanges                                 # 積載 5 箱: 2 箱以上を積んだ巡回がある
    else:
        assert m.n_ground == 0
        assert m.n_exchanges > 0                                         # ロボットが実際に交換している
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
