"""積載容量 κ の掃引: κ ごとに robot.bin_capacity を上書きした物理で sim_rt を回し、試行の記録を返す。

計画は CEA/experiments/projects/02-milkrun/plan.md §6（κ の軸）と 03-milkrun-sweep/plan.md §6（台数の軸）。
sim は batch_rt.rep_rows（並列・CRN）に任せる。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

from ..config.schema import Cea02Setup, ConditionSpec, ExperimentSpec
from ..domain import theory
from ..domain.condition import Condition
from ..domain.models.training_spec import TrainingSpec
from ..sim_rt.metrics import Metrics
from .batch_rt import rep_rows
from .recording import RecordPlan
from .runner import expand_by_training, mode_setup, speed_setup, u_setup

# 記録計画の供給者（viz・record-once）: (mode, u, κ, そのツリーの setup, 条件) → RecordPlan。
# None か {} なら記録なし。描画はこの記録からだけ行う（再シムしない）。
PlanFor = Callable[[str, float, int, ExperimentSpec, list[Condition]], RecordPlan]


@dataclass(frozen=True)
class KappaCell:
    """1 セルのラベル（条件・仕立て・割当・速度・u・方式・κ・人数・台数）。"""
    cond: str
    training: str
    mode: str
    v: float
    u: float
    method: str
    kappa: int
    N: int
    R: int


@dataclass(frozen=True)
class KappaTheory:
    """設計式の値（κ を含む需要対能力比と 1 巡回の時間）。"""
    rho_kappa: float      # ρ(κ) [-]
    mu_r_kappa: float     # μ_R(κ) [箱/h]
    t_tour_s: float       # T_tour(κ) [s]


@dataclass(frozen=True)
class KappaRun:
    """1 試行の記録。"""
    cell: KappaCell
    rep: int
    seed: int
    design: KappaTheory
    metrics: Metrics


def base_name(cond_name: str) -> str:
    """台数の格子の名前 <区画>R<台数> から区画の名前を取り出す（格子でなければそのまま・cea03）。"""
    head, sep, tail = cond_name.rpartition("R")
    return head if sep and tail.isdigit() and head else cond_name


def robot_grid(specs: list[ConditionSpec], robots: list[int]) -> list[ConditionSpec]:
    """区画 × 台数の格子（cea03）。名前は <区画>R<台数>、台数だけを上書きする。robots が空なら区画の台数のまま。"""
    if not robots:
        return list(specs)
    return [c.model_copy(update={"name": f"{c.name}R{r}", "robots": r})
            for c in specs for r in robots]


def grid_setup(setup: Cea02Setup) -> Cea02Setup:
    """区画を台数の格子に差し替えた設定（kappa.robots が空なら元と同じ内容）。掃引と動画が同じ格子を見る（cea03）。"""
    return setup.model_copy(update={"conditions": robot_grid(setup.conditions, setup.kappa.robots)})


def with_kappa(s: ExperimentSpec, kappa: int) -> ExperimentSpec:
    """robot.bin_capacity を κ に上書きした複製（元は不変・speed_setup と同型）。"""
    return s.model_copy(update={"robot": s.robot.model_copy(update={"bin_capacity": kappa})})


def _to_run(row: dict, cond: Condition, s: ExperimentSpec, mode: str, v: float, u: float,
            kappa: int) -> KappaRun:
    cell = KappaCell(cond=base_name(cond.name), training=cond.training.name, mode=mode, v=v, u=u,
                     method=row["method"], kappa=kappa, N=cond.N, R=cond.R)
    design = KappaTheory(rho_kappa=theory.rho_tour(cond, s, kappa),
                         mu_r_kappa=theory.mu_per_r_tour(cond, s, kappa),
                         t_tour_s=theory.t_tour(cond, s, kappa))
    metrics = Metrics(**{f.name: row[f.name] for f in fields(Metrics)})
    return KappaRun(cell=cell, rep=row["rep"], seed=row["seed"], design=design, metrics=metrics)


def tree_setup(setup: Cea02Setup, mode: str, v: float, u: float, kappa: int) -> ExperimentSpec:
    """1 ツリー（割当 × 速度 × u × κ）の実効設定。sweep・記録計画・描画が同じ関数で組む（単一ソース）。"""
    return with_kappa(u_setup(speed_setup(mode_setup(setup, mode), v), u), kappa)


def run_sweep(setup: Cea02Setup, trainings: dict[str, TrainingSpec],
              plan_for: PlanFor | None = None) -> list[KappaRun]:
    """全（割当 × 速度 × u × κ）で、区画（× 台数）× 仕立て × 方式を回す。基準は κ=1 の行。

    plan_for が与えられたツリーでは、計画にあるセルの rep 0 を受動記録する（rep_rows の record_plan。
    返る指標は記録の有無で変わらない＝tests/test_batch_rt_record）。
    """
    grid = grid_setup(setup)                    # cea03: 台数の格子（kappa.robots が空なら setup と同じ）
    conds = expand_by_training(grid, trainings, setup.trainings)
    by_name = {(c.name, c.training.name): c for c in conds}
    runs: list[KappaRun] = []
    for mode in setup.harvest_modes:
        for v in setup.robot_speed_levels:
            for u in setup.u_levels:
                for kappa in setup.kappa.levels:
                    s = tree_setup(grid, mode, v, u, kappa)
                    plan = plan_for(mode, u, kappa, s, conds) if plan_for is not None else None
                    rows = rep_rows(s, conds, list(setup.methods), s.rt.dt, s.rt.max_time, u,
                                    s.rt.seed, s.rt.n_reps, harvest_mode=mode,
                                    record_plan=plan or None)
                    runs += [_to_run(r, by_name[(r["cond"], r["training"])], s, mode, v, u, kappa)
                             for r in rows]
    return runs
