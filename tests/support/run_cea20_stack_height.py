"""cea20: 棚の下の高さと段積み。計画は CEA/experiments/projects/20-stack-height/plan.md。

機体 × 箱 × 積み方ごとに、積む段と箱の数（積載）を、房の下の空き・人が積む高さ・機体の最大積載・現場で積む段の上限から決める
（domain.stacking）。箱の種類ごとに、1 箱の量・摘む速さ [箱/h]・積載の水準を差し替えた設定で、cea03 と同じ掃引
（kappa_sweep.run_sweep）を回し、箱の種類の列を付けて 1 つの runs.csv・cells.csv に書く。積める数の表は loads.csv。
棚の下では機体の幅を見ないので、結果を決めるのは箱の種類と積載だけである。同じ箱・同じ積載の試行は 1 度だけ回し、
機体ごとの結果は、loads.csv の（箱の種類, 積載）で cells.csv を引く。シミュレーターは変えない。
実行: uv run python run_cea20_stack_height.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea20Setup, StackReportSpec
from src.domain import stacking
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea20_stack_height"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LoadRow:
    """機体 × 箱の種類 × 積み方の、積める数（loads.csv の 1 行）。"""
    body: str
    crate: str
    stack: str
    load: stacking.Load


@dataclass(frozen=True)
class StackRun:
    """1 試行の記録に、箱の種類の名前を付けたもの。"""
    crate: str
    run: KappaRun


@dataclass(frozen=True)
class StackCell:
    """1 セルの集計（反復の平均）に、箱の種類の名前を付けたもの。"""
    crate: str
    agg: KappaCellAgg


def load_rows(setup: Cea20Setup) -> list[LoadRow]:
    """積める数の表。機体（書いた順）× その機体に積む箱の種類（書いた順）× 積み方（書いた順）。"""
    st = setup.stacking
    out: list[LoadRow] = []
    for bname, b in st.bodies.items():
        for cname, flat in b.flat.items():
            c = st.crates[cname]
            body = stacking.Body(b.deck_height, b.height, b.payload, flat)
            box = stacking.Crate(c.capacity, c.tare, c.height)
            out += [LoadRow(bname, cname, stack,
                            stacking.load(body, box, st.fruit_clearance, st.lift_height,
                                          st.max_levels, stack))
                    for stack in st.stacks]
    return out


def crate_levels(setup: Cea20Setup, crate: str) -> list[int]:
    """箱の種類 crate で回す積載（小さい順・重なりなし）: その箱を積む全部の機体 × 積み方の、積む箱の数。"""
    return sorted({r.load.kappa for r in load_rows(setup) if r.crate == crate})


def crate_setup(setup: Cea20Setup, crate: str) -> Cea20Setup:
    """箱の種類 crate の設定（元は変えない）。差し替えるのは、1 箱の量、摘む速さ（箱/h）、積載の水準の 3 つだけ。

    摘む速さは kg/h を変えない: 箱/h = setup の箱/h × setup の 1 箱の量 ÷ この箱の種類の 1 箱の量
    （kin.pick_rate は 箱/h × 1 箱の量。箱を小さくしても、人が 1 時間に摘む量は同じ）。
    """
    kg = setup.stacking.crates[crate].capacity
    rate = setup.picker.harvest_rate * setup.crate.capacity / kg
    return setup.model_copy(update={
        "crate": setup.crate.model_copy(update={"capacity": kg}),
        "picker": setup.picker.model_copy(update={"harvest_rate": rate}),
        "kappa": setup.kappa.model_copy(update={"levels": crate_levels(setup, crate)})})


def n_trials(setup: Cea20Setup) -> dict[str, int]:
    """箱の種類ごとの試行数（回す前に数える）: 積載 × 区画 × 台数 × 反復 × 仕立て × 運び方
    （× 割当の方式 × 走る速さ × ばらつき。この実験はどれも 1 つ）。"""
    per = (len(setup.conditions) * len(setup.kappa.robots) * setup.rt.n_reps * len(setup.trainings)
           * len(setup.methods) * len(setup.harvest_modes) * len(setup.robot_speed_levels)
           * len(setup.u_levels))
    return {crate: len(crate_levels(setup, crate)) * per for crate in setup.stacking.crates}


def run_crates(setup: Cea20Setup, trainings: dict[str, TrainingSpec]) -> list[StackRun]:
    """箱の種類を書いた順に回し、試行の記録に箱の種類の名前を付けて返す。"""
    runs: list[StackRun] = []
    for crate in setup.stacking.crates:
        s = crate_setup(setup, crate)
        logging.info("crate %s: capacity=%s kg rate=%s crates/h kappa=%s robots=%s", crate,
                     s.crate.capacity, s.picker.harvest_rate, s.kappa.levels, s.kappa.robots)
        runs += [StackRun(crate, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[StackRun]) -> list[StackCell]:
    """箱の種類ごとに分けて、セルの平均を取る（kappa.aggregate のセルは箱の種類を持たないので、混ぜて渡さない）。"""
    by: dict[str, list[KappaRun]] = {}
    for r in runs:
        by.setdefault(r.crate, []).append(r.run)
    return [StackCell(crate, agg) for crate, part in by.items() for agg in aggregate(part)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea20Setup)
    report = load_report(EXP, StackReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, StackRun),
                   "cells": (report.columns.cells, StackCell),
                   "loads": (report.columns.loads, LoadRow)})
    loads = load_rows(setup)
    trials = n_trials(setup)
    logging.info("trials: %s total=%d", trials, sum(trials.values()))

    runs = run_crates(setup, trainings)
    cells = cells_of(runs)

    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    write_records(results / "loads.csv", loads, report.columns.loads)
    shutil.copy2(setup_path(EXP), results / "setup.yaml")
    shutil.copy2(report_path(EXP), results / "report.yaml")
    if setup.output_formats.meta_json:
        u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
        kappas = {c: crate_levels(setup, c) for c in setup.stacking.crates}
        write_rt_meta(results / "meta.json", EXP, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,   # cea02 と同じ扱い
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "kappa_levels": kappas,
                             "robot_levels": list(setup.kappa.robots),
                             "stacking": setup.stacking.model_dump()})
    logging.info("%d runs, %d cells, %d loads", len(runs), len(cells), len(loads))


if __name__ == "__main__":
    main()
