"""cea12: 終盤の手伝いと、畝間を振る。計画は CEA/experiments/projects/12-help-harvest/plan.md。

手伝いの水準（なし・あり）ごとに、picker.help.enabled と仕立ての並びを差し替えた設定で、cea03・cea07 と同じ掃引
（kappa_sweep.run_sweep）を順に回し、水準の列と畝間の列を付けて 1 つの runs.csv・cells.csv に書く。
実行: uv run python run_cea12_help_harvest.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea12Setup, HelpLevel, HelpReportSpec
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea12_help_harvest"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class HelpRun:
    """1 試行の記録に、手伝いの水準と、その試行の畝間を付けたもの。"""
    help: str                  # 手伝いの水準の名前（off・on）
    row_spacing: float         # m  その試行の仕立ての畝間
    run: KappaRun


@dataclass(frozen=True)
class HelpCell:
    """1 セルの集計（反復の平均）に、手伝いの水準と畝間を付けたもの。"""
    help: str
    row_spacing: float
    agg: KappaCellAgg


def level_setup(setup: Cea12Setup, level: HelpLevel) -> Cea12Setup:
    """手伝いの入り切りと、回す仕立ての並びを、水準に書いた値へ差し替えた設定（ほかは変えない。元は変えない）。"""
    help_params = setup.picker.help.model_copy(update={"enabled": level.enabled})
    return setup.model_copy(update={"picker": setup.picker.model_copy(update={"help": help_params}),
                                    "trainings": list(level.trainings)})


def run_levels(setup: Cea12Setup, trainings: dict[str, TrainingSpec]) -> list[HelpRun]:
    """水準ごとの掃引を、書いた順に回し、試行の記録に水準の名前と畝間を付けて返す。"""
    runs: list[HelpRun] = []
    for lv in setup.help_sweep.levels:
        s = level_setup(setup, lv)
        logging.info("help %s: enabled=%s trainings=%s", lv.name, s.picker.help.enabled, s.trainings)
        runs += [HelpRun(lv.name, trainings[r.cell.training].row_spacing, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[HelpRun]) -> list[HelpCell]:
    """水準ごとに分けて、セルの平均を取る（kappa.aggregate のセルは水準を持たないので、水準を混ぜて渡さない）。
    畝間は仕立てで決まるので、同じセルの試行は同じ畝間を持つ。"""
    by: dict[str, list[HelpRun]] = {}
    for r in runs:
        by.setdefault(r.help, []).append(r)
    out: list[HelpCell] = []
    for name, part in by.items():
        spacing = {r.run.cell.training: r.row_spacing for r in part}
        out += [HelpCell(name, spacing[agg.cell.training], agg) for agg in aggregate([r.run for r in part])]
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea12Setup)
    report = load_report(EXP, HelpReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, HelpRun),
                   "cells": (report.columns.cells, HelpCell)})

    runs = run_levels(setup, trainings)
    cells = cells_of(runs)

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    shutil.copy2(setup_path(EXP), results / "setup.yaml")
    shutil.copy2(report_path(EXP), results / "report.yaml")
    if setup.output_formats.meta_json:
        u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
        write_rt_meta(results / "meta.json", EXP, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,   # cea02 と同じ扱い
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "kappa_levels": list(setup.kappa.levels),
                             "robot_levels": list(setup.kappa.robots),
                             "help_sweep": setup.help_sweep.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
