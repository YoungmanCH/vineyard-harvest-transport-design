"""sim_rt バッチ実行層: 条件×方式×反復 の sim 実行（並列）と集計・列定義（全 run スクリプト共有の単一ソース）。

run_exp004/005/006/007 はここから run_rows / rep_rows / aggregate_* / *_cols を輸入する（run スクリプト間の
相互依存を断つ＝旧 run_exp004.py から昇格）。並列度は SIM_WORKERS 環境変数（1=直列・未指定=cpu-2）。
seed は各タスクに焼き込み（CRN）＝実行順に依らず直列と同一結果。
"""
from __future__ import annotations

import logging
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields

from src.domain.condition import Condition
from src.domain.ports import PhysicsParams
from src.experiment import recording
from src.experiment.recording import RecordPlan, RecordSpec
from src.sim_rt import runner
from src.sim_rt.metrics import Metrics
from src.sim_rt.policy import get_policy

# (cond, phys, method, dt, max_time, u, seed, harvest_mode, rep0 の記録指示)
_SimTask = tuple[Condition, PhysicsParams, str, float, float, float, int, str, RecordSpec | None]


# 列はキー（cond/training/method）＋ Metrics 全フィールド ＋ eff_std（指標名は metrics 由来＝直書きしない）
def _numeric_keys(row: dict) -> list[str]:
    """dict の数値列（int/float・bool 除く）のキー列。std/median を当てる対象を列名から導出（ハードコードしない）。"""
    return [k for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]


def aggregate_reps(reps: list[dict], n_reps: int, *, with_std: bool = False, with_median: bool = False) -> dict:
    """rep（Metrics dict）列 → 1 セルの集計（数値列は mean・要求で <k>_std/<k>_median を付す）。純関数＝直接テスト可能。

    <k>_std は母標準偏差（n_reps<2 は 0＝決定論）。対象列は _numeric_keys で導出＝列名を手書きしない。ラベル
    （cond/training/method/n_reps）は呼び出し側が付す（この関数は数値だけ扱う＝単一責務）。集計の数学の単一ソース。
    """
    num = _numeric_keys(reps[0])
    agg: dict = {k: st.mean([d[k] for d in reps]) for k in num}
    if with_std:
        agg.update({f"{k}_std": (st.pstdev([d[k] for d in reps]) if n_reps > 1 else 0.0) for k in num})
    if with_median:
        agg.update({f"{k}_median": st.median([d[k] for d in reps]) for k in num})
    return agg


KEY_COLS: tuple[str, ...] = ("cond", "training", "method")   # summary/reps 行の識別列（単一ソース・regress 等が参照）


def summary_cols(*, with_std: bool = False, with_median: bool = False) -> list[str]:
    """summary_rt.csv の列順（キー ＋ Metrics ＋ 要求で <k>_std/<k>_median）。3 run スクリプト共有の単一ソース。

    既定（with_std=with_median=False）は現行 _COLS と完全一致（後方互換＝exp004/005 の CSV/表/テスト不変）。
    Metrics 全フィールドは数値なので <k>_std は全列に付けられる（列名を fields から導出＝ハードコードしない）。
    """
    names = [f.name for f in fields(Metrics)]
    if not with_std and not with_median:
        return [*KEY_COLS, "n_reps", "eff_std"] + names                              # 現行と一致
    cols = [*KEY_COLS, "n_reps"] + names
    if with_std:
        cols += [f"{n}_std" for n in names]
    if with_median:
        cols += [f"{n}_median" for n in names]
    return cols


def rep_cols() -> list[str]:
    """per-rep CSV（summary_rt_reps.csv）の列＝ラベル(KEY_COLS + rep/seed) ＋ Metrics 全列。"""
    return [*KEY_COLS, "rep", "seed"] + [f.name for f in fields(Metrics)]


_COLS = summary_cols()          # 既定＝従来と完全一致（後方互換）。_DATA_KEYS も従来どおり（<k>_std は入らない）


def _sim_workers() -> int:
    """並列 sim のワーカー数。SIM_WORKERS 環境変数が単一ソース（1=直列）。既定＝cpu-2（図/親プロセスに余裕を残す）。"""
    n = int(os.environ.get("SIM_WORKERS", "0"))
    return n if n > 0 else max(1, (os.cpu_count() or 3) - 2)


def _sim_one(task: _SimTask) -> dict:
    """1 sim（cond × method × rep）を回して Metrics dict を返す。ProcessPool worker＝module-level（picklable）。

    rec（RecordSpec）付きなら記録つき実行＋**worker がディスクへ直接保存**（設計04 §3.5）。
    返り値の形は不変（Metrics の dict）＝rep_rows/run_rows の集計コードは無改修。
    trace をプロセス間で運ばない（親へ返すのは dict のみ）＝メモリ有界（基準5）。
    """
    cond, phys, method, dt, max_time, u, seed, harvest_mode, rec = task
    if rec is None:
        return asdict(runner.run_condition(cond, phys, get_policy(method), dt, max_time,
                                           u=u, seed=seed, harvest_mode=harvest_mode))
    run = runner.run_recorded(cond, phys, get_policy(method), dt, max_time,
                              u=u, seed=seed, harvest_mode=harvest_mode,
                              series=rec.series, with_paths=rec.with_paths)
    recording.save(rec.out, recording.Bundle(
        version=recording.BUNDLE_VERSION,
        cell=(cond.name, cond.training.name, method),
        u=u, seed=seed, harvest_mode=harvest_mode, run=run))
    return asdict(run.metrics)


def _sims(tasks: list[_SimTask]):
    """独立 sim 列を並列実行し**タスク順に** yield する。seed はタスクに焼き込み済み（CRN）＝実行順に依らず直列と同一結果。"""
    workers = min(_sim_workers(), len(tasks))
    if workers <= 1:
        for t in tasks:
            yield _sim_one(t)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(_sim_one, tasks)


def run_rows(
    phys: PhysicsParams,
    conds: list[Condition],
    methods: list[str],
    dt: float,
    max_time: float,
    u: float = 0.0,
    seed: int = 0,
    n_reps: int = 1,
    *,
    with_std: bool = False,
    with_median: bool = False,
    harvest_mode: str = "zone",
    record_plan: RecordPlan | None = None,
) -> list[dict]:
    """条件 × 方式 を sim_rt で回し、集計行（dict）列を返す（純・テスト可能）。

    n_reps>1 は seed=seed..seed+n_reps-1 の CRN 平均（同 rep は全方式で同一 seed＝同じ個人差シナリオで対比）。
    既定（with_std=with_median=False）は従来と同一出力（数値列 mean ＋ 単一 eff_std）。集計の数学は
    aggregate_reps が単一ソース（rep_rows 経路と共有）。harvest_mode="adjacent"（exp007）は最寄り空き単位
    （既定 "zone" は均等分割＝exp004/5/6 と byte 一致）。
    record_plan＝rep 0 にだけ RecordSpec を焼き込み worker が traces を保存（既定 None＝現行と同一タスク列。設計04）。
    """
    rows: list[dict] = []
    pairs = [(cond, method) for cond in conds for method in methods]
    plan: RecordPlan = record_plan or {}
    it = _sims([(cond, phys, method, dt, max_time, u, seed + r, harvest_mode,
                 plan.get((cond.name, cond.training.name, method)) if r == 0 else None)
                for cond, method in pairs for r in range(n_reps)])
    for cond, method in pairs:
        reps = [next(it) for _ in range(n_reps)]
        agg = aggregate_reps(reps, n_reps, with_std=with_std, with_median=with_median)
        agg.update(cond=cond.name, training=cond.training.name, method=method, n_reps=n_reps)
        if not with_std:
            agg["eff_std"] = st.pstdev([d["eff"] for d in reps]) if n_reps > 1 else 0.0   # 後方互換（単一 eff_std 列）
        rows.append(agg)
        logging.info("%s × %s × %s: eff=%.3f±%.3f makespan=%.0f (n=%d)",
                     cond.name, cond.training.name, method, agg["eff"], agg["eff_std"], agg["makespan_s"], n_reps)
    return rows


def rep_rows(
    phys: PhysicsParams,
    conds: list[Condition],
    methods: list[str],
    dt: float,
    max_time: float,
    u: float = 0.0,
    seed: int = 0,
    n_reps: int = 1,
    *,
    harvest_mode: str = "zone",
    record_plan: RecordPlan | None = None,
) -> list[dict]:
    """条件 × 方式 を n_reps 反復し per-rep 生行（cond/training/method/rep/seed ＋ Metrics 全列）を返す（純・sim を回す）。

    CRN: 同 rep は全方式で同一 seed（seed+r）。分布図（variability）と集計（aggregate_rep_rows）の素。単一責務＝生データ生成。
    harvest_mode＝"zone" 直書きの引数化（既定＝現行と同一挙動・設計04 修正点5）。
    record_plan＝rep 0 にだけ RecordSpec を焼き込み worker が traces を保存（既定 None＝現行と同一タスク列）。
    """
    rows: list[dict] = []
    pairs = [(cond, method) for cond in conds for method in methods]
    plan: RecordPlan = record_plan or {}
    it = _sims([(cond, phys, method, dt, max_time, u, seed + r, harvest_mode,
                 plan.get((cond.name, cond.training.name, method)) if r == 0 else None)
                for cond, method in pairs for r in range(n_reps)])
    for cond, method in pairs:
        for r in range(n_reps):
            rows.append({"cond": cond.name, "training": cond.training.name, "method": method,
                         "rep": r, "seed": seed + r, **next(it)})
        logging.info("%s × %s × %s: %d reps (u=%.3f)", cond.name, cond.training.name, method, n_reps, u)
    return rows


def aggregate_rep_rows(reps: list[dict], *, with_std: bool = False, with_median: bool = False) -> list[dict]:
    """per-rep 生行を (cond, training, method) で畳んだ集計行に（数値列 mean・要求で <k>_std/<k>_median）。純関数。

    集計の数学は aggregate_reps が単一ソース。ラベルはそのまま担ぐ。rep_rows を再実行せず集計する（sim は 1 回で済む）。
    """
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in reps:
        key = (row["cond"], row["training"], row["method"])
        metric = {k: v for k, v in row.items() if k not in ("cond", "training", "method", "rep", "seed")}
        groups.setdefault(key, []).append(metric)
    out: list[dict] = []
    for (cond, training, method), cell in groups.items():
        n = len(cell)
        agg = aggregate_reps(cell, n, with_std=with_std, with_median=with_median)
        agg.update(cond=cond, training=training, method=method, n_reps=n)
        if not with_std:
            agg["eff_std"] = st.pstdev([d["eff"] for d in cell]) if n > 1 else 0.0
        out.append(agg)
    return out

