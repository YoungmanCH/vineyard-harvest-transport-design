"""cea14_cart_transport: 乗り物で運ぶ（運搬専任の人が 1 台を運転する）。計画は
CEA/experiments/projects/14-cart-transport/plan.md。

setup.yaml の cart.levels（水準の行）ごとに、設定を差し替える（level_setup）: 混雑の設定（機体 + 箱 + cart.common）・
14 の値（haul:）・積載・走る速さ・載せる/積む時間・拠点で降ろす時間・仕立て・運び方・1 箱の量・摘む速さ [箱/h]。
part: self の行は、混雑も 14 も書かず、自分で運ぶだけ。全部の行の試行を 1 つの列に並べ、重いと見込む試行から流す
（流す順と同時に回す本数は、結果を変えない。書く順は、並べた順のまま）。出力は results/cea14_cart_transport/ の
runs.csv・cells.csv（頭の 4 列が、水準・部分・作る用か検証用か・箱の種類。runs の最後に 14 の列）。
試行が 1 つ済むたびに results/cea14_cart_transport/partial/<番号>.pkl に書き留め、--resume で、済んだ試行を読む。
実行: uv run python run_cea14_cart_transport.py --workers <本数> [--resume]
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import (SELF_PART, CartLevel, Cea14CartSetup, ExperimentSpec, HaulParams,
                               TrafficParams, TrafficReportSpec)
from src.domain import theory
from src.domain.condition import Condition
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, base_name, grid_setup, tree_setup
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records
from src.experiment.runner import expand_by_training
from src.sim_rt import haul, runner
from src.sim_rt.policy import get_policy

EXP = "cea14_cart_transport"
HERE = Path(__file__).resolve().parent
SELF_METHOD, HAUL_METHOD = "self_transport", "haul"


@dataclass(frozen=True)
class HaulStats:
    """14 の列（haul.stats）。自分で運ぶだけの行は、どれも 0。"""
    worker_h: float = 0.0              # h  作業者の延べ時間（各人の、全部の箱を運び終えた時刻の和）
    driver_h: float = 0.0              # h  運転する人の時間（= 完了時間）
    driver_run_s: float = 0.0          # s  走る（空・荷）
    driver_load_s: float = 0.0         # s  載せる・積む（C は空ける）
    driver_unload_s: float = 0.0       # s  拠点で降ろす（C は積み替え）
    driver_stand_s: float = 0.0        # s  止めて待つ
    driver_depot_s: float = 0.0        # s  拠点の空きを待つ
    driver_jam_s: float = 0.0          # s  混雑で待つ
    driver_sum_s: float = 0.0          # s  内訳の和（= 完了時間。見張り）
    n_two: int = 0                     # A: 二人で載せた箱
    n_help_load: int = 0               # A: 作業者が手伝って積んだ箱
    n_direct: int = 0                  # 乗り物へ直に載せた箱
    n_spot: int = 0                    # 置き場に置いた箱
    n_cross: int = 0                   # B・C: 垣根越しに渡した箱
    n_round: int = 0                   # 止めた乗り物の向こうへ、枕地を回って行った回数
    max_pile: int = 0                  # 置き場に同時にあった箱の最大
    entrance_wait_s: float = 0.0       # s  B・C: 止める位置が無く、入口で待った秒
    walk_m_mean: float = 0.0           # m  作業者が乗り物・置き場まで歩いた 1 回の道のり（平均）
    walk_s_mean: float = 0.0           # s  同じ秒


@dataclass(frozen=True)
class CartRun:
    """1 試行の記録に、水準・部分・作る用か検証用か・箱の種類と、14 の列を付けたもの（runs.csv の 1 行）。"""
    level: str
    part: str
    split: str
    crate: str
    run: KappaRun
    haul: HaulStats


@dataclass(frozen=True)
class CartCell:
    """1 セルの集計（反復の平均）に、水準・部分・作る用か検証用か・箱の種類を付けたもの（cells.csv の 1 行）。"""
    level: str
    part: str
    split: str
    crate: str
    agg: KappaCellAgg


@dataclass(frozen=True)
class Trial:
    """1 試行: どの水準・箱の、どの世界を、どの種で回すか。"""
    level: str
    part: str
    split: str
    crate: str
    cond: Condition
    phys: ExperimentSpec
    mode: str
    v: float
    u: float
    kappa: int
    method: str
    rep: int
    seed: int


def level_setup(setup: Cea14CartSetup, level: CartLevel, crate: str) -> Cea14CartSetup:
    """水準 level・箱の種類 crate の設定（元は変えない）。

    摘む速さは kg/h を変えない: 箱/h = 元の箱/h × 元の 1 箱の量 ÷ この箱の 1 箱の量。
    A・B: load → ground_load_time、unload → unload_time_per_crate（unload_time は 0）。
    C: load（容器を空ける）→ ground_load_time、transfer（積み替え）→ unload_time（1 回にまとめて）、unload_time_per_crate は 0。
    """
    c = setup.cart
    box = c.crates[crate]
    per_hour = setup.picker.harvest_rate * setup.crate.capacity / box.capacity
    common = {"trainings": list(level.trainings),
              "crate": setup.crate.model_copy(update={"capacity": box.capacity}),
              "picker": setup.picker.model_copy(update={"harvest_rate": per_hour})}
    if level.part == SELF_PART:
        return setup.model_copy(update={**common, "methods": [SELF_METHOD]})
    v = c.values(level)
    body = c.bodies[v.body]
    traffic = TrafficParams(
        vehicle={"width": body.width, "length": body.length, "turn": body.turn, "turn_radius": body.turn_radius},
        crate={"length": box.length, "width": box.width, "height": box.height},
        **c.common.model_dump())
    stack = None if body.bed_height is None else body.bed_height + box.height * body.tiers[crate]
    hp = HaulParams(part=level.part, reposition_m=v.reposition_m, cross_time=v.cross or 0.0,
                    stack_height=stack, clearance=c.clearance)
    if level.part == "C":
        robot = setup.robot.model_copy(update={"ground_load_time": v.load, "unload_time": v.transfer,
                                               "unload_time_per_crate": 0.0})
    else:
        robot = setup.robot.model_copy(update={"ground_load_time": v.load, "unload_time": 0.0,
                                               "unload_time_per_crate": v.unload})
    return setup.model_copy(update={
        **common, "methods": [HAUL_METHOD], "traffic": traffic, "haul": hp, "robot": robot,
        "robot_speed_levels": [v.speed],
        "kappa": setup.kappa.model_copy(update={"levels": [body.kappa[crate]]})})


def level_trials(setup: Cea14CartSetup, level: CartLevel, crate: str,
                 trainings: dict[str, TrainingSpec]) -> list[Trial]:
    """水準 1 つ・箱 1 つの試行。並べる順は、土台の掃引と同じ: 割当 → 速さ → ばらつき → 積載 → 仕立て → 区画 → 反復。
    種は 設定の種 + 反復の番号。"""
    s = level_setup(setup, level, crate)
    grid = grid_setup(s)
    conds = expand_by_training(grid, trainings, s.trainings)
    (method,) = s.methods
    out: list[Trial] = []
    for mode in s.harvest_modes:
        for v in s.robot_speed_levels:
            for u in s.u_levels:
                for kappa in s.kappa.levels:
                    phys = tree_setup(grid, mode, v, u, kappa)
                    out += [Trial(level.name, level.part, level.split, crate, cond, phys, mode, v, u, kappa, method,
                                  rep, phys.rt.seed + rep)
                            for cond in conds for rep in range(phys.rt.n_reps)]
    return out


def all_trials(setup: Cea14CartSetup, trainings: dict[str, TrainingSpec]) -> list[Trial]:
    """全部の水準の試行を、書いた順（水準 → 箱）に 1 つの列にする。"""
    get_policy(HAUL_METHOD), get_policy(SELF_METHOD)
    return [t for lv in setup.cart.levels for k in lv.crates for t in level_trials(setup, lv, k, trainings)]


def count_by_part(trials: list[Trial]) -> dict[str, int]:
    """部分ごとの試行数（回す前に出す。計画書 §3.3: A 176・B 192・C 68・self 8）。"""
    out: dict[str, int] = {}
    for t in trials:
        out[t.part] = out.get(t.part, 0) + 1
    return out


def heaviness(t: Trial) -> tuple[int, float, float]:
    """重いと見込む順の鍵（流す順は結果を変えないので、見込みでよい）: 乗り物あり → 収穫の量 → 箱が小さい。"""
    c = t.cond
    return (int(t.method == HAUL_METHOD), c.field.W * c.field.H * c.training.crop_yield, -t.phys.crate.capacity)


def run_trial(t: Trial) -> CartRun:
    """1 試行を回して、記録 1 行にする（別のプロセスから呼べるように、モジュールの直下に置く）。"""
    m, w = runner.run_condition_world(t.cond, t.phys, get_policy(t.method), t.phys.rt.dt, t.phys.rt.max_time,
                                      u=t.u, seed=t.seed, harvest_mode=t.mode)
    cell = KappaCell(cond=base_name(t.cond.name), training=t.cond.training.name, mode=t.mode,
                     v=t.v, u=t.u, method=t.method, kappa=t.kappa, N=t.cond.N, R=t.cond.R)
    design = KappaTheory(rho_kappa=theory.rho_tour(t.cond, t.phys, t.kappa),
                         mu_r_kappa=theory.mu_per_r_tour(t.cond, t.phys, t.kappa),
                         t_tour_s=theory.t_tour(t.cond, t.phys, t.kappa))
    stats = HaulStats(**haul.stats(w, m.makespan_s)) if w.haul is not None else HaulStats()
    return CartRun(t.level, t.part, t.split, t.crate,
                   KappaRun(cell=cell, rep=t.rep, seed=t.seed, design=design, metrics=m), stats)


def tag_of(t: Trial) -> tuple[object, ...]:
    """試行の名札（書き留めが、今の試行の物かを見分ける）。"""
    return (t.level, t.crate, t.cond.name, t.cond.training.name, t.mode, t.v, t.u, t.kappa, t.method, t.rep, t.seed)


def run_saved(i: int, t: Trial, partial: Path) -> CartRun:
    """1 試行を回し、記録を partial/<番号>.pkl に書き留める（書きかけを残さないよう、別名で書いてから替える）。"""
    r = run_trial(t)
    tmp = partial / f"{i}.tmp"
    tmp.write_bytes(pickle.dumps((tag_of(t), r)))
    tmp.replace(partial / f"{i}.pkl")
    return r


def load_saved(trials: list[Trial], partial: Path) -> dict[int, CartRun]:
    """書き留めのうち、名札が今の試行と同じ物を読む。名札が違えば、設定が変わっているので止める。"""
    done: dict[int, CartRun] = {}
    for i, t in enumerate(trials):
        p = partial / f"{i}.pkl"
        if p.exists():
            tag, r = pickle.loads(p.read_bytes())
            if tag != tag_of(t):
                raise SystemExit(f"{p}: 書き留めの名札が、今の試行と違う（--resume を外して回し直す）")
            done[i] = r
    return done


def run_all(trials: list[Trial], workers: int, partial: Path, resume: bool = False) -> list[CartRun]:
    """試行を重い順に流し、並べた順で返す。workers が 1 なら、同じプロセスで順に回す。"""
    if not resume:
        shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    done: dict[int, CartRun] = load_saved(trials, partial) if resume else {}
    order = sorted((i for i in range(len(trials)) if i not in done),
                   key=lambda i: heaviness(trials[i]), reverse=True)
    logging.info("saved=%d to_run=%d", len(done), len(order))
    if workers <= 1 or not order:
        for n, i in enumerate(order, 1):
            done[i] = run_saved(i, trials[i], partial)
            logging.info("%d/%d done", n, len(order))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(order))) as pool:
            jobs = [(i, pool.submit(run_saved, i, trials[i], partial)) for i in order]
            for n, (i, job) in enumerate(jobs, 1):
                done[i] = job.result()
                logging.info("%d/%d done", n, len(jobs))
    return [done[i] for i in range(len(trials))]


def cells_of(runs: list[CartRun]) -> list[CartCell]:
    """水準 × 箱の種類ごとに分けて、セルの平均を取る（kappa.aggregate のセルは、水準と箱を持たない）。"""
    parts: dict[tuple[str, str, str, str], list[KappaRun]] = {}
    for r in runs:
        parts.setdefault((r.level, r.part, r.split, r.crate), []).append(r.run)
    return [CartCell(*key, agg) for key, part in parts.items() for agg in aggregate(part)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3, help="同時に回す本数（1 = 同じプロセスで順に）")
    ap.add_argument("--resume", action="store_true", help="書き留め（results/cea14_cart_transport/partial）を読む")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea14CartSetup)
    report = load_report(EXP, TrafficReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, CartRun), "cells": (report.columns.cells, CartCell)})
    trials = all_trials(setup, trainings)
    logging.info("trials: %s total=%d workers=%d", count_by_part(trials), len(trials), args.workers)

    runs = run_all(trials, args.workers, results / "partial", args.resume)
    cells = cells_of(runs)

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    shutil.copy2(setup_path(EXP), results / "setup.yaml")
    shutil.copy2(report_path(EXP), results / "report.yaml")
    if setup.output_formats.meta_json:
        write_rt_meta(results / "meta.json", EXP, setup, [],
                      extra={"u_levels": list(setup.u_levels), "harvest_modes": list(setup.harvest_modes),
                             "trials": count_by_part(trials), "cart": setup.cart.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
