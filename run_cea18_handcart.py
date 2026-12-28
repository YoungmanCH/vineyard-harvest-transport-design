"""cea18: 手押し運搬車で運ぶ。計画は CEA/experiments/projects/18-handcart/plan.md。

水準ごとに、箱の容量・収穫速度・運び方（手押し運搬車の入り切り・組の人数・箱の数・押す速さの個人差、または
比べる相手の運び方と台数）を差し替えた設定で、cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を順に回し、
水準の列を付けて 1 つの runs.csv・cells.csv に書く。
実行: uv run python run_cea18_handcart.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea18Setup, HandcartReportSpec
from src.domain.models.training_spec import TrainingSpec
from src.experiment.kappa_sweep import KappaRun, run_sweep
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records

EXP = "cea18_handcart"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Level:
    """1 つの掃引の水準（出力の先頭の 6 列）。"""
    level: str                 # 水準の名前
    kind: str                  # handcart（手押し運搬車）・compare（比べる相手）
    crate_kg: float            # kg  箱の容量
    team_size: int             # 人  組の人数（比べる相手は 0）
    cart_crates_cap: int       # 箱  1 台に載せる箱の数（比べる相手は 0）
    push_speed_cv: float       # -   押して歩く速さの変動係数（比べる相手は 0）


@dataclass(frozen=True)
class CartRun:
    """1 試行の記録に、水準を付けたもの。"""
    lv: Level
    run: KappaRun


@dataclass(frozen=True)
class CartCell:
    """1 セルの集計（反復の平均）に、水準を付けたもの。"""
    lv: Level
    agg: KappaCellAgg


def _base(setup: Cea18Setup, crate_kg: float, harvest_rate: float, method: str, robots: list[int],
          handcart: dict) -> Cea18Setup:
    """箱の容量・収穫速度・運び方・台数・手押し運搬車の値を差し替えた設定（ほかは変えない。元は変えない）。"""
    picker = setup.picker.model_copy(update={
        "harvest_rate": harvest_rate, "handcart": setup.picker.handcart.model_copy(update=handcart)})
    return setup.model_copy(update={
        "picker": picker, "crate": setup.crate.model_copy(update={"capacity": crate_kg}),
        "methods": [method], "kappa": setup.kappa.model_copy(update={"robots": list(robots)})})


def sweeps(setup: Cea18Setup) -> list[tuple[Level, Cea18Setup]]:
    """回す掃引の並び（水準, その掃引の設定）。手押し運搬車（積み方 × 組の人数 × 個人差）の後に、比べる相手。

    手押し運搬車の掃引は、ロボットを 1 台置くだけ（動かない）。
    """
    sw = setup.handcart_sweep
    out: list[tuple[Level, Cea18Setup]] = []
    for ld in sw.loads:
        for size in sw.team_sizes:
            for cv in sw.push_speed_cvs:
                lv = Level(ld.name, "handcart", ld.crate_kg, size, ld.crates, cv)
                out.append((lv, _base(setup, ld.crate_kg, ld.harvest_rate, "handcart", [1],
                                      {"enabled": True, "team_size": size, "crates": ld.crates,
                                       "push_speed_cv": cv})))
    for cp in sw.compare:
        lv = Level(cp.name, "compare", cp.crate_kg, 0, 0, 0.0)
        out.append((lv, _base(setup, cp.crate_kg, cp.harvest_rate, cp.method, cp.robots, {"enabled": False})))
    return out


def run_levels(setup: Cea18Setup, trainings: dict[str, TrainingSpec]) -> list[CartRun]:
    """sweeps の掃引を順に回し、試行の記録に水準を付けて返す。"""
    runs: list[CartRun] = []
    for lv, s in sweeps(setup):
        logging.info("level %s: method=%s crate=%s kg team=%s crates=%s cv=%s robots=%s", lv.level, s.methods[0],
                     lv.crate_kg, lv.team_size, lv.cart_crates_cap, lv.push_speed_cv, s.kappa.robots)
        runs += [CartRun(lv, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[CartRun]) -> list[CartCell]:
    """水準ごとに分けて、セルの平均を取る（kappa.aggregate のセルは水準を持たないので、水準を混ぜて渡さない）。"""
    by: dict[Level, list[KappaRun]] = {}
    for r in runs:
        by.setdefault(r.lv, []).append(r.run)
    return [CartCell(lv, agg) for lv, part in by.items() for agg in aggregate(part)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea18Setup)
    report = load_report(EXP, HandcartReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, CartRun),
                   "cells": (report.columns.cells, CartCell)})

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
                             "handcart_sweep": setup.handcart_sweep.model_dump()})
    logging.info("%d runs, %d cells", len(runs), len(cells))


if __name__ == "__main__":
    main()
