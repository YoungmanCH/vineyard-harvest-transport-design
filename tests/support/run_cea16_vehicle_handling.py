"""cea16: 機体の条件（箱を扱う時間・走る速さ）を振る。計画は CEA/experiments/projects/16-vehicle-handling/plan.md。

水準ごとに、ロボットの 4 つの値（人との交換・拠点で 1 箱を降ろす・畝の箱を積む時間、走る速さ）と運び方を
差し替えた設定で、cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を順に回し、水準の列を付けて 1 つの
runs.csv・cells.csv に書く。シミュレーターは変えない。
実行: uv run python run_cea16_vehicle_handling.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea16Setup, VehicleLevel, VehicleReportSpec
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea16_vehicle_handling"
HERE = Path(__file__).resolve().parent
TIMES = ("exchange_time", "unload_time_per_crate", "ground_load_time")   # 水準が差し替える robot: の 3 つの秒数


@dataclass(frozen=True)
class VehicleRun:
    """1 試行の記録に、機体の水準を付けたもの（走る速さは run.cell.v）。"""
    level: str
    exchange_time: float            # s  その水準の、人との交換（History-gate の行で効く）
    unload_time_per_crate: float    # s  その水準の、拠点で 1 箱を降ろす時間
    ground_load_time: float         # s  その水準の、畝の箱を 1 箱積む時間（置き運用の行で効く）
    run: KappaRun


@dataclass(frozen=True)
class VehicleCell:
    """1 セルの集計（反復の平均）に、機体の水準を付けたもの。"""
    level: str
    exchange_time: float
    unload_time_per_crate: float
    ground_load_time: float
    agg: KappaCellAgg


def level_setup(setup: Cea16Setup, level: VehicleLevel) -> Cea16Setup:
    """運び方を水準のものにし、ロボットの値を水準に書いた値へ差し替えた設定（書いていない値は基準のまま。元は変えない）。

    差し替えるのは、methods（水準の運び方 1 つ）、robot の 3 つの秒数（TIMES）、走る速さ（robot_speed_levels と
    base_speed。掃引は robot_speed_levels の値で robot.speed を上書きして回す）だけ。
    """
    times = {name: getattr(level, name) for name in TIMES if getattr(level, name) is not None}
    update: dict = {"methods": [level.method], "robot": setup.robot.model_copy(update=times)}
    if level.speed is not None:
        update |= {"robot_speed_levels": [level.speed], "base_speed": level.speed}
    return setup.model_copy(update=update)


def sweeps(setup: Cea16Setup) -> list[tuple[VehicleLevel, Cea16Setup]]:
    """回す掃引の並び（水準, その掃引の設定）。本体（全部の水準 × setup の積載・台数）の後に、
    vehicle.extra の掃引（水準の一部 × そこに書いた積載・台数）を、書いた順に足す。"""
    out = [(lv, level_setup(setup, lv)) for lv in setup.vehicle.levels]
    by_name = {lv.name: lv for lv in setup.vehicle.levels}
    for e in setup.vehicle.extra:
        part = setup.model_copy(update={"kappa": e.kappa})
        out += [(by_name[name], level_setup(part, by_name[name])) for name in e.levels]
    return out


def run_levels(setup: Cea16Setup, trainings: dict[str, TrainingSpec]) -> list[VehicleRun]:
    """sweeps の掃引を順に回し、試行の記録に水準の名前と、その水準の 3 つの秒数を付けて返す。"""
    runs: list[VehicleRun] = []
    for lv, s in sweeps(setup):
        times = [getattr(s.robot, name) for name in TIMES]
        logging.info("level %s: method=%s times=%s speed=%s kappa=%s robots=%s", lv.name, s.methods,
                     times, s.robot_speed_levels, s.kappa.levels, s.kappa.robots)
        runs += [VehicleRun(lv.name, *times, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[VehicleRun]) -> list[VehicleCell]:
    """水準ごとに分けて、セルの平均を取る（kappa.aggregate のセルは水準を持たないので、水準を混ぜて渡さない）。"""
    by: dict[tuple[str, float, float, float], list[KappaRun]] = {}
    for r in runs:
        key = (r.level, r.exchange_time, r.unload_time_per_crate, r.ground_load_time)
        by.setdefault(key, []).append(r.run)
    return [VehicleCell(*key, agg) for key, part in by.items() for agg in aggregate(part)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea16Setup)
    report = load_report(EXP, VehicleReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, VehicleRun),
                   "cells": (report.columns.cells, VehicleCell)})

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
                             "vehicle": setup.vehicle.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
