"""cea15_traffic: すれ違いと混雑（15-4）。計画は CEA/experiments/projects/15-sim-fixes/F9-passing-congestion.md。

設定のかたまり（passing.blocks）ごとに、設定を 6 つだけ差し替える（block_setup）: 混雑の設定・仕立て・運び方・
1 箱の量・摘む速さ [箱/h]・積載。全部のかたまりの試行を 1 つの列に並べ、重いと見込む試行から流す。試行は互いに
独立で、種は試行ごとに決まっているので、流す順と同時に回す本数は、結果を変えない。書く順は、並べた順のまま。
出力は results/cea15_traffic/ の runs.csv・cells.csv（頭の 2 列が、機体と箱の種類）。
試行が 1 つ済むたびに results/cea15_traffic/partial/<番号>.pkl に書き留め、--resume で、済んだ試行を回さずに読む。
実行: uv run python run_cea15_traffic.py --workers <本数> [--resume]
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
from src.config.schema import (NO_BODY, Cea15TrafficSetup, ExperimentSpec, TrafficBlock,
                               TrafficParams, TrafficReportSpec)
from src.domain import theory
from src.domain.condition import Condition
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import (KappaCell, KappaRun, KappaTheory, base_name, grid_setup,
                                        tree_setup)
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records
from src.experiment.runner import expand_by_training
from src.sim_rt import runner
from src.sim_rt.metrics import Metrics
from src.sim_rt.policy import get_policy

EXP = "cea15_traffic"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TrafficRun:
    """1 試行の記録に、機体の名前と箱の種類の名前を付けたもの（runs.csv の 1 行）。"""
    body: str
    crate: str
    run: KappaRun


@dataclass(frozen=True)
class TrafficCell:
    """1 セルの集計（反復の平均）に、機体の名前と箱の種類の名前を付けたもの（cells.csv の 1 行）。"""
    body: str
    crate: str
    agg: KappaCellAgg


@dataclass(frozen=True)
class Trial:
    """1 試行: どのかたまりの、どの世界を、どの種で回すか。"""
    body: str
    crate: str
    cond: Condition
    phys: ExperimentSpec                 # このツリー（割当 × 速さ × ばらつき × 積載）の実効の設定
    mode: str
    v: float
    u: float
    kappa: int
    method: str
    rep: int
    seed: int


def traffic_of(setup: Cea15TrafficSetup, block: TrafficBlock) -> TrafficParams | None:
    """かたまりの混雑の設定: 混雑なしは無し。機体のかたまりは、機体の外形 + 箱の外寸 + passing.common。"""
    if block.body == NO_BODY:
        return None
    ps = setup.passing
    body, box = ps.bodies[block.body], ps.crates[block.crate]
    return TrafficParams(
        vehicle={"width": body.width, "length": body.length, "turn": body.turn,
                 "turn_radius": body.turn_radius},
        crate={"length": box.length, "width": box.width, "height": box.height},
        **ps.common.model_dump())


def block_setup(setup: Cea15TrafficSetup, block: TrafficBlock) -> Cea15TrafficSetup:
    """かたまり block の設定（元は変えない）。差し替えるのは 6 つだけ（計画書 (e1)(e2)）:
    ①混雑の設定 ②仕立て ③運び方 ④1 箱の量 ⑤摘む速さ [箱/h] ⑥積載。

    ⑤は kg/h を変えない: 箱/h = 元の箱/h × 元の 1 箱の量 ÷ この箱の 1 箱の量（3.5 × 20 ÷ 10 = 7.0）。
    """
    kg = setup.passing.crates[block.crate].capacity
    per_hour = setup.picker.harvest_rate * setup.crate.capacity / kg
    return setup.model_copy(update={
        "traffic": traffic_of(setup, block),
        "trainings": list(block.trainings),
        "methods": list(block.methods),
        "crate": setup.crate.model_copy(update={"capacity": kg}),
        "picker": setup.picker.model_copy(update={"harvest_rate": per_hour}),
        "kappa": setup.kappa.model_copy(update={"levels": setup.passing.loads(block)})})


def block_trials(setup: Cea15TrafficSetup, block: TrafficBlock,
                 trainings: dict[str, TrainingSpec]) -> list[Trial]:
    """かたまり 1 つの試行。並べる順は、土台の掃引（kappa_sweep.run_sweep）と同じ:
    割当 → 速さ → ばらつき → 積載 → 仕立て → 区画（× 台数）→ 運び方 → 反復。種は 設定の種 + 反復の番号。"""
    s = block_setup(setup, block)
    grid = grid_setup(s)
    conds = expand_by_training(grid, trainings, s.trainings)
    out: list[Trial] = []
    for mode in s.harvest_modes:
        for v in s.robot_speed_levels:
            for u in s.u_levels:
                for kappa in s.kappa.levels:
                    phys = tree_setup(grid, mode, v, u, kappa)
                    out += [Trial(block.body, block.crate, cond, phys, mode, v, u, kappa, method,
                                  rep, phys.rt.seed + rep)
                            for cond in conds for method in s.methods
                            for rep in range(phys.rt.n_reps)]
    return out


def all_trials(setup: Cea15TrafficSetup, trainings: dict[str, TrainingSpec]) -> list[Trial]:
    """全部のかたまりの試行を、書いた順に 1 つの列にする。知らない運び方は、ここで止める（(e1)。1 試行も回さない）。"""
    for block in setup.passing.blocks:
        for m in block.methods:
            get_policy(m)
    return [t for block in setup.passing.blocks for t in block_trials(setup, block, trainings)]


def count_by_body(trials: list[Trial]) -> dict[str, int]:
    """機体ごとの試行数（回す前に出す。計画書 §3: none 288・w038 96・w060 96・w132 72）。"""
    out: dict[str, int] = {}
    for t in trials:
        out[t.body] = out.get(t.body, 0) + 1
    return out


def heaviness(t: Trial) -> tuple[int, float, float, int]:
    """重いと見込む順に並べる鍵（大きいほど先に流す）。流す順は結果を変えないので、見込みでよい:
    混雑あり → 動かす延べ（収穫の量 ÷ 人数 × 〈人数 + 台数〉。tick の数 × 1 tick に動かす数の目安）→
    箱が小さい（箱の数が多い）→ History-gate（箱ごとに、自分で運ぶかを見積もる）。"""
    c = t.cond
    work = c.field.W * c.field.H * c.training.crop_yield / c.N * (c.N + c.R)
    return (int(t.phys.traffic is not None), work, -t.phys.crate.capacity,
            int(t.method != "ground_oldest"))


def run_trial(t: Trial) -> TrafficRun:
    """1 試行を回して、記録 1 行にする（別のプロセスから呼べるように、モジュールの直下に置く）。"""
    m: Metrics = runner.run_condition(t.cond, t.phys, get_policy(t.method), t.phys.rt.dt,
                                      t.phys.rt.max_time, u=t.u, seed=t.seed,
                                      harvest_mode=t.mode)
    cell = KappaCell(cond=base_name(t.cond.name), training=t.cond.training.name, mode=t.mode,
                     v=t.v, u=t.u, method=t.method, kappa=t.kappa, N=t.cond.N, R=t.cond.R)
    design = KappaTheory(rho_kappa=theory.rho_tour(t.cond, t.phys, t.kappa),
                         mu_r_kappa=theory.mu_per_r_tour(t.cond, t.phys, t.kappa),
                         t_tour_s=theory.t_tour(t.cond, t.phys, t.kappa))
    return TrafficRun(t.body, t.crate,
                      KappaRun(cell=cell, rep=t.rep, seed=t.seed, design=design, metrics=m))


def tag_of(t: Trial) -> tuple[object, ...]:
    """試行の名札（書き留めが、今の試行の物かを見分ける）。"""
    return (t.body, t.crate, t.cond.name, t.cond.training.name, t.mode, t.v, t.u, t.kappa,
            t.method, t.rep, t.seed)


def run_saved(i: int, t: Trial, partial: Path) -> TrafficRun:
    """1 試行を回し、記録を partial/<番号>.pkl に書き留める（書きかけを残さないよう、別名で書いてから替える）。"""
    r = run_trial(t)
    tmp = partial / f"{i}.tmp"
    tmp.write_bytes(pickle.dumps((tag_of(t), r)))
    tmp.replace(partial / f"{i}.pkl")
    return r


def load_saved(trials: list[Trial], partial: Path) -> dict[int, TrafficRun]:
    """書き留めのうち、名札が今の試行と同じ物を読む。名札が違えば、設定が変わっているので止める。"""
    done: dict[int, TrafficRun] = {}
    for i, t in enumerate(trials):
        p = partial / f"{i}.pkl"
        if p.exists():
            tag, r = pickle.loads(p.read_bytes())
            if tag != tag_of(t):
                raise SystemExit(f"{p}: 書き留めの名札が、今の試行と違う（--resume を外して回し直す）")
            done[i] = r
    return done


def run_all(trials: list[Trial], workers: int, partial: Path,
            resume: bool = False) -> list[TrafficRun]:
    """試行を、重い順に流し、並べた順（trials の順）で返す。workers が 1 なら、同じプロセスで順に回す。
    resume なら、書き留めの有る試行は回さない。そうでなければ、書き留めを消して初めから回す。"""
    if not resume:
        shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)
    done: dict[int, TrafficRun] = load_saved(trials, partial) if resume else {}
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


def cells_of(runs: list[TrafficRun]) -> list[TrafficCell]:
    """機体 × 箱の種類ごとに分けて、セルの平均を取る（kappa.aggregate のセルは、機体と箱を持たない）。"""
    parts: dict[tuple[str, str], list[KappaRun]] = {}
    for r in runs:
        parts.setdefault((r.body, r.crate), []).append(r.run)
    return [TrafficCell(body, crate, agg)
            for (body, crate), part in parts.items() for agg in aggregate(part)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 3) - 2),
                    help="同時に回す本数（1 = 同じプロセスで順に）")
    ap.add_argument("--resume", action="store_true",
                    help="書き留め（results/cea15_traffic/partial）の有る試行を回さずに読む")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea15TrafficSetup)
    report = load_report(EXP, TrafficReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, TrafficRun),
                   "cells": (report.columns.cells, TrafficCell)})
    trials = all_trials(setup, trainings)
    logging.info("trials: %s total=%d workers=%d", count_by_body(trials), len(trials),
                 args.workers)

    runs = run_all(trials, args.workers, results / "partial", args.resume)
    cells = cells_of(runs)

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    shutil.copy2(setup_path(EXP), results / "setup.yaml")
    shutil.copy2(report_path(EXP), results / "report.yaml")
    if setup.output_formats.meta_json:
        u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
        write_rt_meta(results / "meta.json", EXP, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "kappa_levels": list(setup.kappa.levels),
                             "robot_levels": list(setup.kappa.robots),
                             "trials": count_by_body(trials),
                             "passing": setup.passing.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
