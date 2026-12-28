"""cea01: 台数を固定して作業者数を掃引し、1 箱あたり総費用が最小の人数を出す。

計画は CEA/experiments/projects/01-crew-size/plan.md。
実行: uv run python run_cea01_crew_size.py [--setup A|B]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.analysis import crew, crew_figures
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea01Setup, CrewReportSpec
from src.experiment.crew_results import check_columns, write_results
from src.experiment.crew_sweep import run_sweep

EXP = "cea01_crew_size"
RESULTS = Path(__file__).resolve().parent / "results" / EXP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", default="A",
                   help=f"params/{EXP}/setup_<部分>.yaml の部分名（A: 3 方式 / B: 全方式）")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    setup = load_setup(EXP, variant=args.setup)
    assert isinstance(setup, Cea01Setup)
    report = load_report(EXP, CrewReportSpec)
    trainings = load_training_specs(EXP)
    check_columns(report)
    out = RESULTS / args.setup

    runs = run_sweep(setup, trainings)
    cells = crew.cost_cells(runs, setup.crew.cost_ratios)
    nstars = crew.nstar_table(cells, max(setup.crew.pickers))

    write_results(out, runs, cells, nstars, report, setup, exp=EXP,
                  setup_file=setup_path(EXP, variant=args.setup), report_file=report_path(EXP))
    if setup.output_formats.figures_png:
        crew_figures.emit_crew_figures(cells, report.figures, base_speed=setup.base_speed,
                                       robots=setup.crew.robots,
                                       reference_method=setup.crew.reference_method,
                                       out_dir=out / "figures")
    for line in crew.summary_lines(nstars, v=setup.base_speed, u=report.stdout.u):
        logging.info(line)


if __name__ == "__main__":
    main()
