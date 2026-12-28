"""cea15 F16（15-7）: 最後の端数の箱の直しの確かめ。12 と 02 の History-gate の 156 試行を回し、前の結果と比べる。

計画は CEA/experiments/projects/15-sim-fixes/F16-last-crate.md。実行: uv run python run_cea15_last_crate.py
設定は、土台の params/cea12_help_harvest・params/cea02_milkrun のまま（02 は、15-5 と同じく反復だけ 2）。
書く物: results/cea15_last_crate/runs.csv（156 行）と compare.csv（前の結果の同じ行との差）。
前の結果: results/cea12_help_harvest/runs.csv と results/cea15_order/cea02_milkrun/fifo/runs.csv（どちらも 61310d3）。
"""
from __future__ import annotations

import csv
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import run_cea15_order
from run_cea12_help_harvest import level_setup
from src.config.loader import load_setup, load_training_specs
from src.experiment.kappa_sweep import grid_setup, tree_setup
from src.experiment.results import write_csv
from src.experiment.runner import expand_by_training
from src.sim_rt import engine, helping
from src.sim_rt.clock import Clock
from src.sim_rt.depot import check_policy as check_depot_policy
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.runner import build_world

EXP = "cea15_last_crate"
HERE = Path(__file__).resolve().parent
GATE = "predictive_adaptive_reject"
BEFORE = {"12": "results/cea12_help_harvest/runs.csv", "02": "results/cea15_order/cea02_milkrun/fifo/runs.csv"}
KEY = ("exp", "help", "cond", "training", "kappa", "R", "seed")
NEW = ("wait_end_s", "n_wait_end")                       # 前の結果には無い列
JOBS = ([("12", f, tr, k, r, on, s) for f in ("S1", "M3") for tr in ("overhead", "vsp") for r in (1, 2, 3)
         for k in (1, 5) for on in (False, True) for s in (0, 1)]
        + [("02", f, tr, k, 0, False, s) for f in ("S1", "M3", "L") for tr in ("overhead", "vsp")
           for k in (1, 2, 3, 5, 10) for s in (0, 1)])


def run_one(exp: str, cond_name: str, training: str, kappa: int, robots: int, on: bool, seed: int) -> dict:
    """本番と同じ作り方で 1 試行を回す（12 は run_cea12_help_harvest、02 は run_cea15_order の fifo と同じ設定）。"""
    if exp == "12":
        setup = load_setup("cea12_help_harvest")
        s_lv = level_setup(setup, next(x for x in setup.help_sweep.levels if x.enabled == on))
        grid = grid_setup(s_lv)
        conds = expand_by_training(grid, load_training_specs("cea12_help_harvest"), s_lv.trainings)
        cond = next(c for c in conds if c.name == f"{cond_name}R{robots}" and c.training.name == training)
    else:
        s_lv = run_cea15_order.setup_for("cea02_milkrun", "fifo")
        grid = grid_setup(s_lv)
        conds = expand_by_training(grid, load_training_specs("cea02_milkrun"), s_lv.trainings)
        cond = next(c for c in conds if c.name == cond_name and c.training.name == training)
    u = s_lv.u_levels[0]
    phys = tree_setup(grid, "adjacent", s_lv.robot_speed_levels[0], u, kappa)
    pol = get_policy(GATE)
    w = build_world(cond, phys, u=u, seed=seed, harvest_mode="adjacent", grouped=getattr(pol, "grouped", False))
    check_depot_policy(w, pol)
    helping.check(w, phys, pol)
    clock, erec = Clock(dt=phys.rt.dt), CrateEventRecorder()
    erec.capture(w, clock.t)
    while not engine.done(w) and clock.t < phys.rt.max_time:
        engine.step(w, phys, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
    erec.finalize(w, clock.t)
    m = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    return {"exp": exp, "help": "on" if on else "off", "cond": cond_name, "training": training, "kappa": kappa,
            "R": cond.R, "seed": seed, **{f.name: getattr(m, f.name) for f in fields(Metrics)}}


def before_rows() -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for exp, path in BEFORE.items():
        with open(HERE / path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["method"] == GATE:
                    out[(exp, r.get("help", "off"), r["cond"], r["training"], r["kappa"], r["R"], r["seed"])] = r
    return out


def compare(rows: list[dict]) -> list[dict]:
    """試行ごとに、前の結果の同じ行と比べる。same は、前の結果にある指標の列が、全部同じか。"""
    old = before_rows()
    out = []
    for r in rows:
        o = old[tuple(str(r[k]) for k in KEY)]
        names = [f.name for f in fields(Metrics) if f.name in o]
        diff = [k for k in names if float(o[k]) != float(r[k])]
        out.append({**{k: r[k] for k in KEY}, "same": int(not diff), "n_diff": len(diff),
                    "wait_s_before": float(o["wait_robot_s"]) + float(o["wait_self_s"]),
                    "wait_s": r["wait_robot_s"] + r["wait_self_s"], "wait_end_s": r["wait_end_s"],
                    "n_wait_end": r["n_wait_end"], "makespan_s_before": float(o["makespan_s"]),
                    "makespan_s": r["makespan_s"]})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(run_one, *zip(*JOBS)))
    out = HERE / "results" / EXP
    write_csv(out / "runs.csv", rows, list(rows[0]))
    cmp = compare(rows)
    write_csv(out / "compare.csv", cmp, list(cmp[0]))
    logging.info("wrote %s (%d rows). same: %d / %d", out, len(rows), sum(c["same"] for c in cmp), len(cmp))


if __name__ == "__main__":
    main()
