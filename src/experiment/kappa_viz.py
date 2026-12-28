"""κ 掃引の viz（record-once）: 本ランの rep 0 を受動記録した bundle からだけ mp4 を描く。再シムはしない。

どのセルを描くかは report.yaml（viz_cells・viz_kappas・viz_modes・viz）が単一ソース。記録の計画は
recording.viz_record_plan、描画は batch_viz_rt.render_bundle_jobs（bundle 欠損は fail-fast）。
計画は CEA/experiments/projects/02-milkrun/plan.md §6。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dataclasses import fields

from ..config.schema import ExperimentSpec, VizCellSpec, VizSpec
from ..domain.condition import Condition
from ..domain.models.training_spec import TrainingSpec
from ..sim_rt.metrics import Metrics
from . import recording
from .batch_rt import rep_rows
from .recording import RecordPlan

# 本ランの行の鍵: (cond, training, mode, u, method, kappa, R)。値は runs.csv の列 → 値（文字列のまま）
MeasuredRows = dict[tuple[str, str, str, float, str, int, int], dict[str, str]]


class VizMismatch(RuntimeError):
    """回し直した走りの指標が本ランの行と一致しない＝描かない（描画は計測した走りからだけ）。"""


@dataclass(frozen=True)
class VizPlan:
    """描く対象（主要なセルだけ）と置き場所。"""
    cells: tuple[VizCellSpec, ...]
    viz: VizSpec
    kappas: tuple[int, ...]
    modes: tuple[str, ...]
    root: Path                 # results/<exp>


def tree_dir(root: Path, kind: str, mode: str, u: float, kappa: int) -> Path:
    """traces/viz の置き場所: results/<exp>/<kind>/<mode>/u_<u>/kappa_<κ>/。"""
    return root / kind / mode / f"u_{u:g}" / f"kappa_{kappa}"


def _wanted(vp: VizPlan, mode: str, u: float, kappa: int) -> list[VizCellSpec]:
    from .viz_jobs import level_match          # 遅延 import（viz_jobs は analysis.viz→matplotlib を引く）
    if mode not in vp.modes or kappa not in vp.kappas:
        return []
    return [c for c in vp.cells if level_match(c.u, u)]


def record_plan(vp: VizPlan, mode: str, u: float, kappa: int, setup: ExperimentSpec,
                conds: list[Condition], trainings: dict[str, TrainingSpec]) -> RecordPlan:
    """このツリーで記録するセル（kappa_sweep.run_sweep の plan_for に渡す形）。該当なしは {}。"""
    cells = _wanted(vp, mode, u, kappa)
    if not cells:
        return {}
    return recording.viz_record_plan(cells, vp.viz, setup, conds, trainings,
                                     tree_dir(vp.root, "traces", mode, u, kappa), u=u)


def render(vp: VizPlan, mode: str, u: float, kappa: int, setup: ExperimentSpec,
           trainings: dict[str, TrainingSpec]) -> list[str]:
    """このツリーの bundle から mp4 を描く（sim 0）。bundle が無ければ BundleError で止まる。"""
    cells = _wanted(vp, mode, u, kappa)
    if not cells:
        return []
    from ..config.conditions import build_conditions
    from .batch_viz_rt import render_bundle_jobs
    from .viz_jobs import build_jobs
    jobs = build_jobs(cells, tree_dir(vp.root, "viz", mode, u, kappa),
                      conditions=build_conditions(setup, trainings, setup.trainings[0]),
                      training_specs=trainings, setup=setup, hierarchical=True, viz_spec=vp.viz)
    return render_bundle_jobs(jobs, tree_dir(vp.root, "traces", mode, u, kappa), vp.viz,
                              title_suffix=f" kappa={kappa} {mode} u={u:g}")


def rerecord(vp: VizPlan, mode: str, u: float, kappa: int, setup: ExperimentSpec,
             conds: list[Condition], trainings: dict[str, TrainingSpec],
             measured: MeasuredRows, base_name) -> list[str]:
    """viz セルだけを同じ seed で記録付きに回し直し、指標が本ランの行（runs.csv）と厳密に一致することを確かめる。

    本ランで窓の系列を記録していないときに使う。sim は決定論（CRN・同 seed）なので同じ走りが再現され、
    一致の検査がそれを証明する。1 列でも違えば VizMismatch で止まり、描かない。
    返り値は検査に通ったセル（"cond/training/method"）。
    """
    plan = record_plan(vp, mode, u, kappa, setup, conds, trainings)
    if not plan:
        return []
    wanted = {(c, tr, m) for (c, tr, m) in plan}
    sub = [c for c in conds if any((c.name, c.training.name, m) in wanted for m in setup.methods)]
    methods = sorted({m for (_c, _tr, m) in wanted})
    rows = rep_rows(setup, sub, methods, setup.rt.dt, setup.rt.max_time, u, setup.rt.seed, 1,
                    harvest_mode=mode, record_plan=plan)
    ok: list[str] = []
    names = {f.name for f in fields(Metrics)}
    for row in rows:
        if (row["cond"], row["training"], row["method"]) not in wanted:
            continue
        cond = next(c for c in sub if c.name == row["cond"] and c.training.name == row["training"])
        key = (base_name(cond.name), cond.training.name, mode, u, row["method"], kappa, cond.R)
        ref = measured.get(key)
        if ref is None:
            raise VizMismatch(f"本ランに行が無い: {key}")
        for col, val in ref.items():
            if col in names and str(row[col]) != val:
                raise VizMismatch(f"{key} の {col} が本ランと違う: 回し直し {row[col]} / 本ラン {val}")
        ok.append("/".join((row["cond"], row["training"], row["method"])))
    return ok
