"""cea13: 作業者の条件（収穫速度・歩く速さ）を振る。計画は CEA/experiments/projects/13-worker-inputs/plan.md。

水準ごとに picker.harvest_rate・picker.walk_speed_mean を差し替えた設定で、cea03・cea07 と同じ掃引
（kappa_sweep.run_sweep）を順に回し、水準の列を付けて 1 つの runs.csv・cells.csv に書く。シミュレーターは変えない。
実行: uv run python run_cea13_worker_inputs.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea13Setup, WorkerLevel, WorkerReportSpec
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea13_worker_inputs"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class WorkerRun:
    """1 試行の記録に、作業者の水準を付けたもの。"""
    level: str
    harvest_rate: float        # 箱/h  その水準の収穫速度
    walk_speed_mean: float     # m/s   その水準の歩く速さ
    run: KappaRun


@dataclass(frozen=True)
class WorkerCell:
    """1 セルの集計（反復の平均）に、作業者の水準を付けたもの。"""
    level: str
    harvest_rate: float
    walk_speed_mean: float
    agg: KappaCellAgg


def level_setup(setup: Cea13Setup, level: WorkerLevel) -> Cea13Setup:
    """作業者の 2 つの値を、水準に書いた値へ差し替えた設定（書いていない値は基準のまま。元は変えない）。

    差し替えるのは picker.harvest_rate と picker.walk_speed_mean だけ。picker.rate_walk_ref（摘む手の速さを
    出す時の歩く速さ）は基準のまま残る。
    """
    update = {name: value for name, value in (("harvest_rate", level.harvest_rate),
                                              ("walk_speed_mean", level.walk_speed_mean))
              if value is not None}
    return setup.model_copy(update={"picker": setup.picker.model_copy(update=update)})


def sweeps(setup: Cea13Setup) -> list[tuple[WorkerLevel, Cea13Setup]]:
    """回す掃引の並び（水準, その掃引の設定）。本体（全部の水準 × setup の方式・積載・台数）の後に、
    worker.extra の掃引（水準の一部 × そこに書いた方式・積載・台数）を、書いた順に足す。"""
    out = [(lv, level_setup(setup, lv)) for lv in setup.worker.levels]
    by_name = {lv.name: lv for lv in setup.worker.levels}
    for e in setup.worker.extra:
        part = setup.model_copy(update={"methods": list(e.methods), "kappa": e.kappa})
        out += [(by_name[name], level_setup(part, by_name[name])) for name in e.levels]
    return out


def run_levels(setup: Cea13Setup, trainings: dict[str, TrainingSpec]) -> list[WorkerRun]:
    """sweeps の掃引を順に回し、試行の記録に水準の名前と、その水準の 2 つの値を付けて返す。"""
    runs: list[WorkerRun] = []
    for lv, s in sweeps(setup):
        logging.info("level %s: harvest_rate=%s walk_speed_mean=%s methods=%s kappa=%s robots=%s",
                     lv.name, s.picker.harvest_rate, s.picker.walk_speed_mean, s.methods,
                     s.kappa.levels, s.kappa.robots)
        runs += [WorkerRun(lv.name, s.picker.harvest_rate, s.picker.walk_speed_mean, r)
                 for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[WorkerRun]) -> list[WorkerCell]:
    """水準ごとに分けて、セルの平均を取る（kappa.aggregate のセルは水準を持たないので、水準を混ぜて渡さない）。"""
    by: dict[tuple[str, float, float], list[KappaRun]] = {}
    for r in runs:
        by.setdefault((r.level, r.harvest_rate, r.walk_speed_mean), []).append(r.run)
    return [WorkerCell(*key, agg) for key, part in by.items() for agg in aggregate(part)]


def main(exp: str = EXP) -> None:
    """exp は設定の名前（params/<exp>/）。cea21 の傾斜（run_cea21_slope.py）が、同じ本体を別の設定で回す。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / exp
    setup = load_setup(exp)
    assert isinstance(setup, Cea13Setup)
    report = load_report(exp, WorkerReportSpec)
    trainings = load_training_specs(exp)
    check_columns({"runs": (report.columns.runs, WorkerRun),
                   "cells": (report.columns.cells, WorkerCell)})

    runs = run_levels(setup, trainings)
    cells = cells_of(runs)

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    shutil.copy2(setup_path(exp), results / "setup.yaml")
    shutil.copy2(report_path(exp), results / "report.yaml")
    if setup.output_formats.meta_json:
        u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
        write_rt_meta(results / "meta.json", exp, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,   # cea02 と同じ扱い
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "kappa_levels": list(setup.kappa.levels),
                             "robot_levels": list(setup.kappa.robots),
                             "worker": setup.worker.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
