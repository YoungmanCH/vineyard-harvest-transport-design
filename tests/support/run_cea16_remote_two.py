"""cea16-2: 遠隔操作で、1 人が 2 台を受け持つ（同時に走らせるのは 1 台）。計画は
CEA/experiments/projects/16-2-remote-two-vehicles/plan.md。

setup.yaml の remote.cases の掃引を書いた順に回す（1 人 1 台 48・1 人 2 台 切り替え 0 s 32・10 s 32 = 112 試行）。
掃引ごとに、1 人の台数・切り替えの秒・台数・積載を差し替え、cea03 と同じ掃引（kappa_sweep.run_sweep）を回す。
掃引の名前・1 人の台数・切り替えの秒の列を付けて、1 つの runs.csv・cells.csv に書く。
続けて、刻みを細かくした結果との一致（remote.dt_check の 6 組 × 1 人 1 台・1 人 2 台 × 刻み 2 = 24 試行）を回し、
dt.csv に書く。並列の数は SIM_WORKERS（計算は同時 3 本まで。SIM_WORKERS=3 で回す）。
実行: SIM_WORKERS=3 uv run python run_cea16_remote_two.py
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, report_path, setup_path
from src.config.schema import Cea16RemoteSetup, RemoteCase, RemoteReportSpec
from src.domain.models.training_spec import TrainingSpec
from src.experiment.batch_rt import _sims
from src.experiment.kappa_sweep import KappaRun, base_name, grid_setup, run_sweep, tree_setup
from src.experiment.meta import write_rt_meta
from src.experiment.records import check_columns, write_records
from src.experiment.runner import expand_by_training

EXP = "cea16_remote_two"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RemoteRun:
    """1 試行の記録に、掃引の名前・1 人の台数・切り替えの秒を付けたもの。"""
    case: str
    per_operator: int
    switch_time: float
    run: KappaRun


@dataclass(frozen=True)
class RemoteCell:
    """1 セルの集計（反復の平均）に、同じ 3 つを付けたもの。"""
    case: str
    per_operator: int
    switch_time: float
    agg: KappaCellAgg


@dataclass(frozen=True)
class DtRow:
    """刻みの一致の 1 組（刻み 0.5 s と細かい刻みの 2 試行）。"""
    cond: str
    training: str
    R: int
    per_operator: int
    switch_time: float
    kappa: int
    seed: int
    dt_fine: float
    makespan_s: float                # 刻み 0.5 s の完了時間
    makespan_fine_s: float           # 細かい刻みの完了時間
    gap: float                       # (makespan_s − makespan_fine_s) ÷ makespan_fine_s
    within: bool                     # |gap| ≤ tolerance
    total_crates: int
    total_crates_fine: int
    delivered_kg: float
    delivered_kg_fine: float
    op_wait_s: float
    op_wait_fine_s: float


def case_setup(setup: Cea16RemoteSetup, case: RemoteCase) -> Cea16RemoteSetup:
    """掃引 case の設定（元は変えない）。差し替えるのは、1 人の台数、切り替えの秒、積載と台数の水準。"""
    return setup.model_copy(update={
        "robot": setup.robot.model_copy(update={"per_operator": case.per_operator,
                                                "switch_time": case.switch_time}),
        "kappa": setup.kappa.model_copy(update={"levels": list(case.kappa), "robots": list(case.robots)})})


def n_trials(setup: Cea16RemoteSetup) -> dict[str, int]:
    """掃引ごとの試行数（回す前に数える）: 積載 × 台数 × 区画 × 仕立て × 反復（× 割当の方式 × 走る速さ × ばらつき。どれも 1 つ）。

    刻みの一致は "dt_check" の名前で数える（組 × 1 人の台数 2 × 刻み 2）。
    """
    per = (len(setup.conditions) * len(setup.trainings) * setup.rt.n_reps * len(setup.harvest_modes)
           * len(setup.robot_speed_levels) * len(setup.u_levels))
    out = {c.name: len(c.kappa) * len(c.robots) * per for c in setup.remote.cases}
    out["dt_check"] = len(setup.remote.dt_check.cells) * 2 * 2
    return out


def run_cases(setup: Cea16RemoteSetup, trainings: dict[str, TrainingSpec]) -> list[RemoteRun]:
    """掃引を書いた順に回し、試行の記録に、掃引の名前・1 人の台数・切り替えの秒を付けて返す。"""
    runs: list[RemoteRun] = []
    for case in setup.remote.cases:
        s = case_setup(setup, case)
        logging.info("case %s: per_operator=%s switch_time=%s kappa=%s robots=%s",
                     case.name, s.robot.per_operator, s.robot.switch_time, s.kappa.levels, s.kappa.robots)
        runs += [RemoteRun(case.name, case.per_operator, case.switch_time, r) for r in run_sweep(s, trainings)]
    return runs


def cells_of(runs: list[RemoteRun]) -> list[RemoteCell]:
    """掃引ごとに分けて、セルの平均を取る（kappa.aggregate のセルは掃引の名前を持たないので、混ぜて渡さない）。"""
    by: dict[tuple[str, int, float], list[KappaRun]] = {}
    for r in runs:
        by.setdefault((r.case, r.per_operator, r.switch_time), []).append(r.run)
    return [RemoteCell(case, per, sw, agg) for (case, per, sw), part in by.items() for agg in aggregate(part)]


def dt_tasks(setup: Cea16RemoteSetup, trainings: dict[str, TrainingSpec]) -> list[tuple]:
    """刻みの一致の試行（組 × 1 人 1 台・1 人 2 台 × 刻み 0.5 s・細かい刻み）。並びは、組・1 人の台数・刻みの順。

    区画・仕立て・台数・積載・ばらつき・種は、本番の rep 0 の試行と同じ（種 = rt.seed）。
    返すのは (DtRow の頭の 8 つ, _sims の 1 試行) の組。
    """
    chk = setup.remote.dt_check
    u, mode, method = setup.u_levels[0], setup.harvest_modes[0], setup.methods[0]
    out: list[tuple] = []
    for cell in chk.cells:
        for per in (1, 2):
            case = RemoteCase(name="dt", per_operator=per, switch_time=chk.switch_time,
                              robots=[cell.robots], kappa=[chk.kappa])
            grid = grid_setup(case_setup(setup, case))
            cond = next(c for c in expand_by_training(grid, trainings, [cell.training])
                        if base_name(c.name) == cell.cond)
            phys = tree_setup(grid, mode, setup.base_speed, u, chk.kappa)
            head = (cell.cond, cell.training, cell.robots, per, chk.switch_time, chk.kappa, phys.rt.seed, chk.dt_fine)
            for dt in (phys.rt.dt, chk.dt_fine):
                out.append((head, (cond, phys, method, dt, phys.rt.max_time, u, phys.rt.seed, mode, None)))
    return out


def run_dt(setup: Cea16RemoteSetup, trainings: dict[str, TrainingSpec]) -> list[DtRow]:
    """刻みの一致を回して、組ごとに 1 行にする（基準は remote.dt_check.tolerance。外れても行は書く）。"""
    tasks = dt_tasks(setup, trainings)
    ms = list(_sims([t for _, t in tasks]))
    tol = setup.remote.dt_check.tolerance
    rows: list[DtRow] = []
    for k in range(0, len(tasks), 2):
        head = tasks[k][0]
        a, b = ms[k], ms[k + 1]
        gap = (a["makespan_s"] - b["makespan_s"]) / b["makespan_s"]
        rows.append(DtRow(*head, makespan_s=a["makespan_s"], makespan_fine_s=b["makespan_s"], gap=gap,
                          within=abs(gap) <= tol,
                          total_crates=a["total_crates"], total_crates_fine=b["total_crates"],
                          delivered_kg=a["delivered_kg"], delivered_kg_fine=b["delivered_kg"],
                          op_wait_s=a["op_wait_s"], op_wait_fine_s=b["op_wait_s"]))
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = HERE / "results" / EXP
    setup = load_setup(EXP)
    assert isinstance(setup, Cea16RemoteSetup)
    report = load_report(EXP, RemoteReportSpec)
    trainings = load_training_specs(EXP)
    check_columns({"runs": (report.columns.runs, RemoteRun),
                   "cells": (report.columns.cells, RemoteCell),
                   "dt": (report.columns.dt, DtRow)})
    trials = n_trials(setup)
    logging.info("trials: %s total=%d", trials, sum(trials.values()))

    runs = run_cases(setup, trainings)
    cells = cells_of(runs)
    write_records(results / "runs.csv", runs, report.columns.runs)
    write_records(results / "cells.csv", cells, report.columns.cells)
    dts = run_dt(setup, trainings)
    write_records(results / "dt.csv", dts, report.columns.dt)
    shutil.copy2(setup_path(EXP), results / "setup.yaml")
    shutil.copy2(report_path(EXP), results / "report.yaml")
    if setup.output_formats.meta_json:
        u_levels, modes = list(setup.u_levels), list(setup.harvest_modes)
        write_rt_meta(results / "meta.json", EXP, setup, [],
                      extra={"u": u_levels[0] if len(u_levels) == 1 else None,   # cea02 と同じ扱い
                             "harvest_mode": modes[0] if len(modes) == 1 else None,
                             "u_levels": u_levels, "harvest_modes": modes,
                             "remote": setup.remote.model_dump()})
    logging.info("%d runs, %d cells, %d dt rows (%d within)", len(runs), len(cells), len(dts),
                 sum(r.within for r in dts))


if __name__ == "__main__":
    main()
