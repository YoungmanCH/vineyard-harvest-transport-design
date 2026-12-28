"""cea15 F14（15-5）: 配車の順の決まり（満杯になった順・近い順・待ちを見た順）を替えて、02 と 07 の条件を回す。

計画は CEA/experiments/projects/15-sim-fixes/F14-dispatch-order.md。実行: uv run python run_cea15_order.py
設定は、土台の params/cea02_milkrun・params/cea07_crate_buffer を読み、dispatch.full_order と rt.n_reps だけを
替える（新しい設定ファイルは作らない）。書く物: results/cea15_order/<土台>/<決まり>/runs.csv と compare.csv。
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from src.config.loader import load_report, load_training_specs, load_yaml, setup_path
from src.config.schema import SETUP_SCHEMAS, Cea02Setup, KappaReportSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.records import check_columns, flatten, write_records
from src.experiment.results import write_csv

EXP = "cea15_order"
HERE = Path(__file__).resolve().parent
BASES = ("cea02_milkrun", "cea07_crate_buffer")     # 箱を渡す運用・置き運用
ORDERS = ("fifo", "nearest", "wait_aware")          # 基準は fifo（今の決まり）
N_REPS = 2
KEY = ("cond", "training", "method", "kappa", "R")
METRICS = {
    "cea02_milkrun": ("makespan_s", "mean_wait_s", "max_wait_s", "n_self", "n_tours", "robot_travel_m"),
    "cea07_crate_buffer": ("makespan_s", "harvest_end_s", "dwell_mean_s", "dwell_max_s", "n_tours",
                           "robot_travel_m"),
}
COMPARE_COLS = ["base", *KEY, "metric", *ORDERS, "d_nearest", "d_wait_aware"]


def setup_for(base: str, order: str) -> Cea02Setup:
    """土台の設定に、配車の順と反復だけを上書きした設定（検査を通す）。"""
    d = load_yaml(setup_path(base))
    d["dispatch"] = {**d["dispatch"], "full_order": order}
    d["rt"] = {**d["rt"], "n_reps": N_REPS}
    return SETUP_SCHEMAS[base](**d)


def compare_rows(base: str, by_order: dict[str, list[KappaRun]]) -> list[dict]:
    """条件（区画・仕立て・方式・積載・台数）ごとに、反復の平均を決まりの間で並べる。d_* は fifo との差。"""
    mean: dict[tuple, float] = {}
    for order, runs in by_order.items():
        acc: dict[tuple, list[float]] = defaultdict(list)
        for run in runs:
            row = flatten(run)
            for m in METRICS[base]:
                acc[(tuple(row[k] for k in KEY), m)].append(float(row[m]))
        for (key, m), vals in acc.items():
            mean[(order, key, m)] = sum(vals) / len(vals)
    out: list[dict] = []
    for key, m in sorted({(key, m) for _order, key, m in mean}):
        v = {order: mean[(order, key, m)] for order in ORDERS}
        out.append({"base": base, **dict(zip(KEY, key)), "metric": m, **v,
                    "d_nearest": v["nearest"] - v["fifo"], "d_wait_aware": v["wait_aware"] - v["fifo"]})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    compare: list[dict] = []
    for base in BASES:
        report = load_report(base, KappaReportSpec)
        trainings = load_training_specs(base)
        check_columns({"runs": (report.columns.runs, KappaRun)})
        by_order: dict[str, list[KappaRun]] = {}
        for order in ORDERS:
            runs = run_sweep(setup_for(base, order), trainings)
            write_records(results / base / order / "runs.csv", runs, report.columns.runs)
            by_order[order] = runs
        compare += compare_rows(base, by_order)
    write_csv(results / "compare.csv", compare, COMPARE_COLS)
    logging.info("wrote %s (%d rows)", results / "compare.csv", len(compare))


if __name__ == "__main__":
    main()
