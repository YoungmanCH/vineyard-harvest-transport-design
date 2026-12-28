"""cea13（作業者の条件: 収穫速度・歩く速さ）: 設定、水準の差し替え、出力、摘む速さの合わせ込み、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/13-worker-inputs/plan.md。期待値は計画書 §6.11 の手計算。
シミュレーターのコードは変えない（設定と、水準を順に回す実行スクリプトだけの実験）。
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import fields, replace

import pytest

import run_cea13_worker_inputs as run13
from run_cea13_worker_inputs import WorkerCell, WorkerRun, cells_of, level_setup, sweeps
from src.analysis.kappa import KappaCellAgg
from src.config.loader import (load_report, load_setup, load_training_specs, load_yaml, report_path,
                               setup_path)
from src.config.schema import Cea13Setup, KappaReportSpec, WorkerReportSpec
from src.domain import geometry
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, grid_setup, tree_setup
from src.experiment.records import check_columns, record_columns
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea13_worker_inputs"
EXP03 = "cea03_milkrun_sweep"
EXP07 = "cea07_crate_buffer"
GATE, GROUND, SELF = "predictive_adaptive_reject", "ground_oldest", "self_transport"

# 水準の名前 → (収穫速度 [箱/h], 歩く速さ [m/s])。計画 §3
LEVELS = {"base": (3.5, 0.79), "h15": (1.5, 0.79), "h60": (6.0, 0.79), "h85": (8.5, 0.79),
          "w050": (3.5, 0.5), "w100": (3.5, 1.0), "w120": (3.5, 1.2)}
# 手計算（計画 §6.11.1）: 仕立て → 房の間の道のり [m/kg]（畝 40 m）
WALK_M = {"overhead": 0.159631929, "vsp": 0.625823092}
V_REF = 0.79          # 摘む手の速さを出す時の歩く速さ [m/s]（基準の作業者）


def _setup() -> Cea13Setup:
    s = load_setup(EXP)
    assert isinstance(s, Cea13Setup)
    return s


def _phys(level: str, u: float, kappa: int):
    """その水準の、1 つの掃引の実効設定（割当 adjacent・基準のロボットの速さ）。"""
    s = _setup()
    lv = {x.name: x for x in s.worker.levels}[level]
    return tree_setup(level_setup(s, lv), "adjacent", s.base_speed, u, kappa)


def _cond(training: str, width: float, length: float, n: int) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=1,
                     training=load_training_specs(EXP)[training])


def _run(level: str, training: str, method: str, kappa: int, dt: float, probe=None):
    """30 × 40 m・4 人・1 台・u = 0.1・種 0 を、その水準で刻み dt で回す（tests/test_cea02_milkrun._run_real と同じ形）。"""
    phys = _phys(level, 0.1, kappa)
    w = runner.build_world(_cond(training, 30.0, 40.0, 4), phys, u=0.1, seed=0,
                           harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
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
def test_setup_is_cea07_physics_with_worker_levels():
    s, ref = _setup(), load_setup(EXP07)
    for part in ("conditions", "robot", "picker", "crate", "breaks"):
        assert getattr(s, part) == getattr(ref, part)                    # 区画・物理・基準の作業者は 07 と同じ
    assert s.dispatch == ref.dispatch.model_copy(update={"second_robot": True}) and not ref.dispatch.second_robot   # 配車は、2 台めだけが違う（cea15 F19）
    assert (s.picker.harvest_rate, s.picker.walk_speed_mean, s.picker.rate_walk_ref) == (
        3.5, V_REF, V_REF)
    assert "rate_walk_ref" in load_yaml(setup_path(EXP))["picker"]       # 設定に明示してある
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed)
    assert (s.kappa.levels, s.kappa.robots) == ([1, 5], [1, 2, 3])
    assert s.rt == ref.rt.model_copy(update={"n_reps": 2})               # 刻み 0.5 s・種 0 から・反復 2 回
    assert s.output_formats == ref.output_formats.model_copy(update={"figures_png": False})
    assert (s.methods, s.trainings) == ([GATE, GROUND], ["overhead", "vsp"])
    got = {lv.name: (lv.harvest_rate, lv.walk_speed_mean) for lv in s.worker.levels}
    assert list(got) == list(LEVELS)
    assert got == {"base": (None, None), "h15": (1.5, None), "h60": (6.0, None), "h85": (8.5, None),
                   "w050": (None, 0.5), "w100": (None, 1.0), "w120": (None, 1.2)}
    tr, ref_tr = load_training_specs(EXP), load_training_specs(EXP03)
    assert tr == {name: ref_tr[name] for name in ("overhead", "vsp")}    # 仕立ては 03 と同じ値


def test_sweeps_change_only_the_two_worker_values():
    s = _setup()
    base = s.model_dump()
    n_by_level: dict[str, int] = {}
    n_by_part = [0, 0, 0]                                                # 本体・台数を足す分・自分で運ぶだけ
    for k, (lv, t) in enumerate(sweeps(s)):
        assert (t.picker.harvest_rate, t.picker.walk_speed_mean) == LEVELS[lv.name]
        assert t.picker.rate_walk_ref == V_REF                           # 摘む手の速さの基準は動かない
        for method in t.methods:
            get_policy(method)                                           # 知らない方式の名前は、ここで落ちる
        got = t.model_dump()
        part = 0 if k < 7 else (1 if k < 9 else 2)
        assert (t.methods, t.kappa.levels, t.kappa.robots) == (
            ([GATE, GROUND], [1, 5], [1, 2, 3]), ([GATE, GROUND], [1], [4, 5]),
            ([SELF], [1], [1]))[part]
        for key in base:                                                 # ほかの値は元のまま
            if key == "picker":
                diff = {f for f in base["picker"] if got["picker"][f] != base["picker"][f]}
                assert diff <= {"harvest_rate", "walk_speed_mean"}
            elif key not in ("methods", "kappa"):
                assert got[key] == base[key]
        n = (len(t.conditions) * len(t.kappa.robots) * len(t.kappa.levels) * len(t.trainings)
             * len(t.methods) * t.rt.n_reps)
        n_by_level[lv.name] = n_by_level.get(lv.name, 0) + n
        n_by_part[part] += n
    assert [lv.name for lv, _ in sweeps(s)] == [*LEVELS, "h60", "h85", *LEVELS]
    assert n_by_part == [672, 64, 56] and sum(n_by_part) == 792
    assert n_by_level == {"base": 104, "h15": 104, "h60": 136, "h85": 136,
                          "w050": 104, "w100": 104, "w120": 104}
    assert s.picker.harvest_rate == 3.5 and s.methods == [GATE, GROUND]  # 元の設定は変わらない


@pytest.mark.parametrize("change,message", [
    (lambda d: d["worker"]["levels"].append({"name": "h15", "harvest_rate": 2.0}), "重複"),
    (lambda d: d["picker"].update(rate_walk_ref=1.0), "rate_walk_ref"),
    (lambda d: d["worker"]["extra"][0]["levels"].append("h99"), "無い名前"),
    (lambda d: d["worker"]["extra"][0]["kappa"].update(robots=[]), "台数"),
    (lambda d: d["worker"]["extra"][0]["kappa"].update(robots=[3, 4]), "2 度"),
    (lambda d: d["worker"]["extra"][0]["levels"].append("h60"), "2 度"),
])
def test_setup_rejects_inconsistent_worker_sweeps(change, message):
    d = load_yaml(setup_path(EXP))
    Cea13Setup(**d)                                                      # 元の設定は通る
    change(d)
    with pytest.raises(ValueError, match=message):
        Cea13Setup(**d)


def test_report_columns_cover_cea03_and_cea07():
    report = load_report(EXP, WorkerReportSpec)
    runs, cells = report.columns.runs, report.columns.cells
    check_columns({"runs": (runs, WorkerRun), "cells": (cells, WorkerCell)})
    head = ["level", "harvest_rate", "walk_speed_mean"]
    assert runs[:3] == head and cells[:3] == head
    for cls in (WorkerRun, WorkerCell):                                  # 水準の列が、記録のほかの列と重ならない
        names = record_columns(cls)
        assert len(names) == len(set(names))
    for other in (EXP03, EXP07):                         # 03・07 の列を全部含む（基準を 03・07 の runs.csv と比べる）
        ref = load_report(other, KappaReportSpec).columns
        assert set(ref.runs) <= set(runs) and set(ref.cells) <= set(cells)
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(runs + cells)   # 式の列は出さない


# ===== 出力（シミュレーションは回さない。掃引を偽物に差し替えて、列と行の数だけを見る） =====
def _mark(harvest_rate: float, walk_speed_mean: float, rep: int) -> float:
    """偽物の掃引が完了時間に入れる値（その試行に渡された 2 つの値と反復から決まる）。"""
    return 1000.0 * harvest_rate + walk_speed_mean + 3600.0 * rep


def _fake_sweep(s, _trainings):
    """kappa_sweep.run_sweep と同じ格子の記録を返す偽物。完了時間に、渡された設定の 2 つの値を埋める。"""
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    out = []
    for c in grid_setup(s).conditions:
        for tr in s.trainings:
            for method in s.methods:
                for kappa in s.kappa.levels:
                    for rep in range(s.rt.n_reps):
                        cell = KappaCell(cond=c.name.rpartition("R")[0], training=tr,
                                         mode="adjacent", v=0.5, u=0.1, method=method, kappa=kappa,
                                         N=c.pickers, R=c.robots)
                        m = replace(zero, total_crates=1, makespan_s=_mark(
                            s.picker.harvest_rate, s.picker.walk_speed_mean, rep))
                        out.append(KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0), m))
    return out


def test_main_writes_level_columns_for_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(run13, "HERE", tmp_path)
    monkeypatch.setattr(run13, "run_sweep", _fake_sweep)
    run13.main()
    out = tmp_path / "results" / EXP
    report = load_report(EXP, WorkerReportSpec)
    with open(out / "runs.csv", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with open(out / "cells.csv", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    assert list(runs[0]) == report.columns.runs and list(cells[0]) == report.columns.cells
    assert (len(runs), len(cells)) == (792, 396)
    for r in runs:                                       # 行の水準の列 = その行を回した設定の値
        assert (float(r["harvest_rate"]), float(r["walk_speed_mean"])) == LEVELS[r["level"]]
        assert float(r["makespan_s"]) == pytest.approx(
            _mark(float(r["harvest_rate"]), float(r["walk_speed_mean"]), int(r["rep"])), abs=1e-9)
    keys = {(r["level"], r["cond"], r["training"], r["method"], r["kappa"], r["R"], r["rep"])
            for r in runs}
    assert len(keys) == 792                              # 同じ試行が 2 行無い
    for c in cells:                                      # セルは水準ごと。反復 2 回の平均
        p, v = LEVELS[c["level"]]
        assert int(c["n_reps"]) == 2
        mean = (_mark(p, v, 0) + _mark(p, v, 1)) / 2.0
        assert float(c["makespan_h"]) == pytest.approx(mean / 3600.0, rel=1e-12)
    assert sum(1 for r in runs if r["method"] == SELF) == 56
    assert sum(1 for r in runs if r["R"] in ("4", "5")) == 64
    for name, src in (("setup.yaml", setup_path(EXP)), ("report.yaml", report_path(EXP))):
        assert (out / name).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert [lv["name"] for lv in meta["worker"]["levels"]] == list(LEVELS)


def test_cells_of_does_not_mix_levels():
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    cell = KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, GROUND, 1, 8, 1)
    runs = [WorkerRun(name, p, v, KappaRun(
                cell, rep, rep, KappaTheory(0.0, 0.0, 0.0),
                replace(zero, total_crates=1, makespan_s=3600.0 * (k + rep))))
            for k, (name, (p, v)) in enumerate(LEVELS.items()) for rep in (0, 1)]
    got = cells_of(runs)
    assert all(isinstance(c.agg, KappaCellAgg) and c.agg.n_reps == 2 for c in got)
    assert [(c.level, c.harvest_rate, c.walk_speed_mean, c.agg.makespan_h) for c in got] == [
        (name, p, v, k + 0.5) for k, (name, (p, v)) in enumerate(LEVELS.items())]


# ===== 摘む速さの合わせ込み（シミュレーションは回さない。世界を組むだけ） =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("level", list(LEVELS))
def test_pick_rate_is_calibrated_at_the_base_walking_speed(level, training):
    p_hat, v = LEVELS[level]
    w = runner.build_world(_cond(training, 60.0, 40.0, 8), _phys(level, 0.0, 1), u=0.0, seed=0,
                           harvest_mode="adjacent")
    assert w.walk_s_per_kg == pytest.approx(WALK_M[training] / v, abs=5e-9)   # 予測は、その水準の歩く速さ
    for p in w.pickers:        # 1 kg を摘む秒 + 0.79 m/s で房の間を歩く秒 = 3600 ÷ (20 × 収穫速度) s
        assert 1.0 / p.rate_kg_s + WALK_M[training] / V_REF == pytest.approx(
            3600.0 / (20.0 * p_hat), abs=1e-7)


@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_walking_speed_levels_keep_the_picking_hand_rate(training):
    def rates(level: str) -> list[float]:
        w = runner.build_world(_cond(training, 60.0, 40.0, 8), _phys(level, 0.1, 1), u=0.1, seed=0,
                               harvest_mode="adjacent")
        return [p.rate_kg_s for p in w.pickers]

    base = rates("base")
    assert len(set(base)) == 8                           # u = 0.1: 人ごとに違う
    for level in ("w050", "w100", "w120"):
        assert rates(level) == base                      # 歩く速さの水準は、摘む手の速さを変えない（同じ数）
    for level in ("h15", "h60", "h85"):                  # 収穫速度の水準は、人ごとの倍率を変えない
        mean = 1.0 / (3600.0 / (20.0 * LEVELS[level][0]) - WALK_M[training] / V_REF)
        mean0 = 1.0 / (3600.0 / 70.0 - WALK_M[training] / V_REF)
        for r, r0 in zip(rates(level), base):
            assert r / mean == pytest.approx(r0 / mean0, rel=1e-9)


# ===== 動かして確かめる 2: 足し算との一致（1 人・1 台・ばらつきなし・畝 40 m。計画 §6.11.2） =====
@pytest.mark.parametrize("level,training,width,crates,kg,t_done", [
    # 収穫の終わり = 歩き（入る + 単位を移る + 房の間）÷ 歩く速さ + 総量 × 摘む秒 + 置く 10 s × 箱数
    ("h15", "overhead", 4.0, 13, 249.6, 30084.630298),   # 53.065905 + 29901.564393 + 130
    ("h85", "overhead", 4.0, 13, 249.6, 5418.277357),    # 53.065905 + 5235.211452 + 130
    ("w050", "vsp", 2.5, 7, 126.75, 6650.724009),        # 162.561538 + 6418.162470 + 70
    ("w120", "vsp", 2.5, 7, 126.75, 6555.896445),        # 67.733974 + 6418.162470 + 70
])
def test_one_picker_ground_matches_the_sum(level, training, width, crates, kg, t_done):
    phys = _phys(level, 0.0, 1)
    m = runner.run_condition(_cond(training, width, 40.0, 1), phys, get_policy(GROUND), 0.5,
                             phys.rt.max_time, u=0.0, seed=0, harvest_mode="adjacent")
    assert (m.total_crates, m.n_ground) == (crates, crates)
    assert m.wait_s == pytest.approx(0.0, abs=1e-9)
    assert m.delivered_kg == pytest.approx(kg, abs=1e-6)
    assert m.harvest_end_s == pytest.approx(t_done, abs=1e-3)


@pytest.mark.parametrize("level,training,width,crates,kg,travel_m,move_s,carry_s,t_done", [
    # 収穫の終わり = 歩き ÷ 歩く速さ + 総量 × 摘む秒 + Σ（拠点との往復 ÷ 歩く速さ + 降ろす 10 s）。最後の箱は片道
    ("w050", "overhead", 4.0, 13, 249.6, 632.188259, 83.844130, 1310.532389, 14180.512340),
    ("w120", "vsp", 2.5, 7, 126.75, 350.807692, 67.733974, 294.605769, 6780.502214),
])
def test_one_picker_self_transport_matches_the_sum(level, training, width, crates, kg, travel_m,
                                                   move_s, carry_s, t_done):
    phys = _phys(level, 0.0, 1)
    m = runner.run_condition(_cond(training, width, 40.0, 1), phys, get_policy(SELF), 0.5,
                             phys.rt.max_time, u=0.0, seed=0, harvest_mode="adjacent")
    assert (m.total_crates, m.n_self, m.n_exchanges, m.n_ground) == (crates, crates, 0, 0)
    assert m.wait_s == pytest.approx(0.0, abs=1e-9)
    assert m.robot_travel_m == 0.0                                       # ロボットは動かない
    assert m.delivered_kg == pytest.approx(kg, abs=1e-6)
    assert m.picker_travel_m == pytest.approx(travel_m, abs=1e-5)
    assert m.move_per_picker_s == pytest.approx(move_s, abs=1e-5)        # 空身で房へ歩いた秒
    assert m.carry_per_picker_s == pytest.approx(carry_s, abs=1e-5)      # 運んだ秒（行き・降ろす・戻り）
    assert m.harvest_end_s == pytest.approx(t_done, abs=1e-3)
    assert 0.0 <= m.makespan_s - m.harvest_end_s < 0.5                   # 完了は、その tick の終わり


# ===== 動かして確かめる 1・3 で使う組（水準の両端。計画 §6.12） =====
# 収穫速度の両端は、ロボットを使う 2 つの運び方。歩く速さの両端は、作業者が箱を運ぶ 2 つ（History-gate・自分で運ぶだけ）
CASES = [("h15", "vsp", GATE), ("h15", "vsp", GROUND),
         ("h85", "overhead", GATE), ("h85", "overhead", GROUND),
         ("w050", "vsp", GATE), ("w050", "vsp", SELF),
         ("w120", "overhead", GATE), ("w120", "overhead", SELF)]
KAPPA = {GATE: 5, GROUND: 5, SELF: 1}                    # 積載 [箱]。自分で運ぶだけは積載を読まない
TOTAL_KG = {"overhead": 1747.2, "vsp": 1521.0}           # 30 × 40 m の総量（計画 §6.11.3）


# ===== 動かして確かめる 1: 刻みの一致 =====
@pytest.mark.parametrize("level,training,method", CASES)
def test_dt05_matches_dt005_at_the_level_extremes(level, training, method):
    _, a = _run(level, training, method, KAPPA[method], 0.5)
    _, b = _run(level, training, method, KAPPA[method], 0.05)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    if method == GROUND:                                                 # 07 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    elif method == GATE:                                                 # 02 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)
    else:                                                                # 自分で運ぶだけ: 待たない。運ぶ秒が同じ
        assert a.wait_s == pytest.approx(0.0, abs=1e-6) and b.wait_s == pytest.approx(0.0, abs=1e-6)
        assert abs(a.carry_per_picker_s - b.carry_per_picker_s) <= 1e-3 * b.carry_per_picker_s


# ===== 動かして確かめる 3: 毎 tick の見張り =====
@pytest.mark.parametrize("level,training,method", CASES)
def test_no_impossible_moves_at_the_level_extremes(level, training, method):
    spec = load_training_specs(EXP)[training]
    v_walk, kappa, total_kg = LEVELS[level][1], KAPPA[method], TOTAL_KG[training]
    rw = 30.0 / math.floor(30.0 / spec.row_spacing)
    h, vsp, bad, prev_p, prev_r = 40.0, spec.topology == "vsp", [], [], []

    def probe(w):
        now_p, now_r = [p.pos for p in w.pickers], [r.pos for r in w.robots]
        for a, b in zip(prev_p, now_p):
            if geometry.distance(a, b) > v_walk * 1.0 + 1e-6:    # 歩く速さ × (刻み + 持ち越しの上限 0.5 s)
                bad.append(f"人が 1 tick に動きすぎた {a} {b}")
            if vsp and 0 < a[1] < h and 0 < b[1] < h and (
                    math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5)):
                bad.append(f"人が畝の途中で樹冠を越えた {a} {b}")
        for a, b in zip(prev_r, now_r):
            if geometry.distance(a, b) > 0.5 * 0.5 + 1e-6:               # ロボットの速さ × 刻み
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

    w, m = _run(level, training, method, kappa, 0.5, probe=probe)
    assert bad == []
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量
    assert m.n_crates_eff == m.total_crates
    # 端数の箱は 1 人 1 つまで（4 人）。最後の房の残りを載せた箱（F17）も 1 人 1 つまで
    assert math.ceil(total_kg / 20.0) - 4 <= m.total_crates <= math.floor(total_kg / 20.0) + 4
    if method == GROUND:
        assert m.n_ground == m.total_crates and m.n_self == 0
    elif method == GATE:
        assert m.n_ground == 0
    else:
        assert (m.n_ground, m.n_exchanges, m.n_self) == (0, 0, m.total_crates)
        assert m.robot_travel_m == 0.0                                   # ロボットは動かない
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
