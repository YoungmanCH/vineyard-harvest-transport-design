"""cea15 F18（15-10）: 10 kg の箱を、自分で運ぶ時に 2 箱まとめて運ぶ。計画は
CEA/experiments/projects/15-sim-fixes/F18-two-crate-carry.md。

setup.yaml の two_crates.cases の掃引を、書いた順に回す。掃引ごとに、箱の量・摘む速さ [箱/h]・自分で運ぶ時に 1 回に
持つ箱の数・運び方・仕立て・台数・積載を差し替え、cea03 と同じ掃引（kappa_sweep.run_sweep）を回す。掃引の名前・
箱の種類・持つ数の列を付けて、1 つの runs.csv・cells.csv に書く。
実行: uv run python run_cea15_two_crates.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import CarryReportSpec, Cea15TwoCratesSetup, TwoCrateCase
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea15_two_crates"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CarryRun:
    """1 試行の記録に、掃引の名前・箱の種類・自分で運ぶ時に 1 回に持つ箱の数を付けたもの。"""
    case: str
    crate: str
    carry: int
    run: KappaRun


@dataclass(frozen=True)
class CarryCell:
    """1 セルの集計（反復の平均）に、同じ 3 つを付けたもの。"""
    case: str
    crate: str
    carry: int
    agg: KappaCellAgg


def case_setup(setup: Cea15TwoCratesSetup, case: TwoCrateCase) -> Cea15TwoCratesSetup:
    """掃引 case の設定（元は変えない）。差し替えるのは、1 箱の量、摘む速さ（箱/h）、持つ数、積載と台数の水準、仕立て、運び方。

    摘む速さは kg/h を変えない: 箱/h = setup の箱/h × setup の 1 箱の量 ÷ この箱の種類の 1 箱の量（cea20 と同じ）。
    """
    kg = setup.two_crates.crates[case.crate]
    rate = setup.picker.harvest_rate * setup.crate.capacity / kg
    return setup.model_copy(update={
        "crate": setup.crate.model_copy(update={"capacity": kg}),
        "picker": setup.picker.model_copy(update={"harvest_rate": rate, "self_carry_crates": case.carry}),
        "kappa": setup.kappa.model_copy(update={"levels": list(case.kappa), "robots": list(case.robots)}),
        "trainings": list(case.trainings),
        "methods": [case.method]})


def n_trials(setup: Cea15TwoCratesSetup) -> dict[str, int]:
    """掃引ごとの試行数（回す前に数える）: 積載 × 台数 × 区画 × 仕立て × 反復（× 割当の方式 × 走る速さ × ばらつき。どれも 1 つ）。"""
    per = (len(setup.conditions) * setup.rt.n_reps * len(setup.harvest_modes)
           * len(setup.robot_speed_levels) * len(setup.u_levels))
    return {c.name: len(c.kappa) * len(c.robots) * len(c.trainings) * per for c in setup.two_crates.cases}


def run_cases(setup: Cea15TwoCratesSetup, trainings: dict[str, TrainingSpec]) -> list[CarryRun]:
    """掃引を書いた順に回し、試行の記録に、掃引の名前・箱の種類・持つ数を付けて返す。"""
    runs: list[CarryRun] = []
    for case in setup.two_crates.cases:
        s = case_setup(setup, case)
        logging.info("case %s: capacity=%s kg rate=%s crates/h carry=%s method=%s kappa=%s robots=%s trainings=%s",
                     case.name, s.crate.capacity, s.picker.harvest_rate, s.picker.self_carry_crates,
                     s.methods, s.kappa.levels, s.kappa.robots, s.trainings)
        runs += [CarryRun(case.name, case.crate, case.carry, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[CarryRun]) -> list[CarryCell]:
    """掃引ごとに分けて、セルの平均を取る（kappa.aggregate のセルは掃引の名前を持たないので、混ぜて渡さない）。"""
    by: dict[tuple[str, str, int], list[KappaRun]] = {}
    for r in runs:
        by.setdefault((r.case, r.crate, r.carry), []).append(r.run)
    return [CarryCell(case, crate, carry, agg) for (case, crate, carry), part in by.items()
            for agg in aggregate(part)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea15TwoCratesSetup)
    report = load_report(EXP, CarryReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, CarryRun),
                   "cells": (report.columns.cells, CarryCell)})
    trials = n_trials(setup)
    logging.info("trials: %s total=%d", trials, sum(trials.values()))

    runs = run_cases(setup, trainings)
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
                             "two_crates": setup.two_crates.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
