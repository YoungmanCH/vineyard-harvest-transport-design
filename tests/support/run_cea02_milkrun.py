"""cea02: 複数箱の巡回集荷（κ）を実装した sim_rt を、3 つの区画で κ ごとに回す。

計画は CEA/experiments/projects/02-milkrun/plan.md。実行: uv run python run_cea02_milkrun.py
cea03（台数も振る）は run_cea03_milkrun_sweep.py が、この main に実験名を渡して回す。
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from src.analysis import kappa, kappa_figures
from src.analysis.rt.data import load_cells
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea02Setup, KappaReportSpec
from src.experiment import kappa_viz
from src.experiment.kappa_sweep import KappaRun, grid_setup, run_sweep, tree_setup
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea02_milkrun"
HERE = Path(__file__).resolve().parent


def reference_rows(report: KappaReportSpec, setup: Cea02Setup) -> kappa.Reference:
    """会議版の summary_rt.csv（読み取り専用リンク）から、全条件 × 両割当 × 対象方式の行を集める。

    report.yaml に regression を書いた時だけ呼ぶ（cea02 の回し直しは書かない＝会議版と突き合わせない）。
    """
    spec = report.regression
    assert spec is not None
    names = {c.name for c in setup.conditions}
    out: dict[tuple[str, str, str], dict[str, float]] = {}
    for mode in setup.harvest_modes:
        path = (HERE / "results" / spec.source / mode / f"speed_{spec.speed}" / f"u_{spec.u}"
                / "data" / "summary_rt.csv")
        for row in load_cells(path):
            if row.cond in names and row.method in setup.methods:
                out[(row.cond, row.training, mode, row.method)] = {
                    m: row.value(m) for m in spec.metrics}
    for alias, base in spec.aliases.items():                  # 別名の仕立ては会議版の仕立ての行を参照
        for (cond, tr, mode, method), v in list(out.items()):
            if tr == base:
                out[(cond, alias, mode, method)] = v
    return out


def viz_plan(report: KappaReportSpec, results: Path) -> kappa_viz.VizPlan:
    return kappa_viz.VizPlan(cells=tuple(report.viz_cells), viz=report.viz,
                             kappas=tuple(report.viz_kappas), modes=tuple(report.viz_modes),
                             root=results)


def render_viz(vp: kappa_viz.VizPlan, setup: Cea02Setup, trainings: dict) -> int:
    """全ツリーの bundle から mp4 を描く（sim 0・欠損は fail-fast）。描いた本数を返す。setup は台数の格子にした後の設定。"""
    n = 0
    for mode in setup.harvest_modes:
        for v in setup.robot_speed_levels:
            for u in setup.u_levels:
                for k in setup.kappa.levels:
                    s = tree_setup(setup, mode, v, u, k)
                    n += len(kappa_viz.render(vp, mode, u, k, s, trainings))
    return n


def main(exp: str = EXP) -> None:
    """exp の設定で掃引を回し、results/<exp>/ に書く（cea02 と cea03 が使う）。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / exp
    setup = load_setup(exp)
    assert isinstance(setup, Cea02Setup)
    report = load_report(exp, KappaReportSpec)
    trainings = load_training_specs(exp)
    check_columns({"runs": (report.columns.runs, KappaRun),
                   "cells": (report.columns.cells, kappa.KappaCellAgg),
                   "regression": (report.columns.regression, kappa.RegressionRow)})
    spec = report.regression                    # None＝会議版と突き合わせない（cea02 の回し直し）

    vp = viz_plan(report, results)
    runs = run_sweep(setup, trainings,
                     plan_for=lambda mode, u, kappa, s, conds: kappa_viz.record_plan(
                         vp, mode, u, kappa, s, conds, trainings))
    cells = kappa.aggregate(runs)
    regression = (kappa.regression_rows(runs, reference_rows(report, setup), spec.metrics,
                                        v=spec.speed, u=spec.u) if spec is not None else [])

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    if spec is not None:
        write_records(results / "regression.csv", regression, report.columns.regression)
    shutil.copy2(setup_path(exp), results / "setup.yaml")
    shutil.copy2(report_path(exp), results / "report.yaml")
    u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
    if setup.output_formats.meta_json:
        write_rt_meta(results / "meta.json", exp, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,          # 掃引した水準（01 と同じ扱い）
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "kappa_levels": list(setup.kappa.levels),
                             "robot_levels": list(setup.kappa.robots)})
    if setup.output_formats.figures_png:
        kappa_figures.emit_kappa_figures(cells, report.figures, trainings=list(setup.trainings),
                                         base_speed=setup.base_speed, out_dir=results / "figures")
    n_viz = render_viz(vp, grid_setup(setup), trainings)
    logging.info("viz: %d files (from the recorded rep 0 of this run)", n_viz)
    for line in kappa.summary_lines(cells):
        logging.info(line)
    if spec is not None:
        worst = max((r.abs_diff for r in regression), default=0.0)
        logging.info("kappa=1 vs %s: %d rows, max |diff| = %.6g", spec.source, len(regression), worst)


if __name__ == "__main__":
    main()
