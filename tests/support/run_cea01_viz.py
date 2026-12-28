"""cea01 の mp4（窓）: report.yaml の viz_cells を同じ seed で記録付きに回し直し、runs.csv と厳密一致を
確かめてから描く。計画は CEA/experiments/projects/01-crew-size/plan.md。
実行: uv run python run_cea01_viz.py --setup A
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea01Setup, CrewReportSpec
from src.experiment import crew_viz

EXP = "cea01_crew_size"
HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", default="A", help="setup_<X>.yaml と results/<exp>/<X>/（既定 A）")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    setup = load_setup(EXP, variant=args.setup)
    assert isinstance(setup, Cea01Setup)
    report = load_report(EXP, CrewReportSpec)
    trainings = load_training_specs(EXP)
    root = HERE / "results" / EXP / args.setup
    measured = crew_viz.measured_rows(root / "runs.csv")
    for cell in report.viz_cells:
        bundle = crew_viz.rerecord(cell, setup, trainings, measured)
        logging.info("verified against runs.csv: N%d R%d %s %s %s", cell.N, cell.R, cell.training,
                     cell.mode, cell.method)
        for path in crew_viz.render(bundle, cell, report.viz, setup.rt.dt, root):
            logging.info("wrote %s", path)


if __name__ == "__main__":
    main()
