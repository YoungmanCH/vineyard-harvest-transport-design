"""実験の実行ドライバ（全実験の単一の所在）。

3 実験の反復は形が本質的に違う（exp001=条件×方式 総当たり／exp002=速度ばらつき u 掃引・対応比較／
exp003=N×R 設計格子）ので別関数として co-locate する（無理に1関数化しない）。共有する並列足場は
`execution.imap_ordered`、条件生成は `config.conditions.build_conditions`。全 run_* がこのモジュールを使う。
"""
from __future__ import annotations

import argparse
import logging
import statistics as st
from collections import defaultdict
from dataclasses import dataclass, fields
from typing import NamedTuple, Protocol

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.config.schema import ExperimentSpec
from src.domain.condition import Condition
from src.domain.models.training_spec import TrainingSpec
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.sim.crew import make_crew, Crew, calendar_from_config
from src.sim.records import RunRecord
from src.analysis.metrics import Metrics
from src.analysis.report import ReportSpec, load_report_spec, summary_row
from src.experiment.execution import imap_ordered

Row = dict[str, object]   # CSV 1 行（メタ + 指標。値は str/float/int 混在）


def run_arg_parser() -> argparse.ArgumentParser:
    """run_expNN 共通フラグ（record-once・設計04 §3.8）。parser を**返すだけ**＝parse/dispatch は run_expNN の main。

    src/ はライブラリ（main を持たない・基準8）。各 run スクリプトはこれを使い exp 固有の引数を足してよい。
    """
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--defer-viz", action="store_true", help="viz を後回し（gallery まで実行して終了）")
    g.add_argument("--viz-only", action="store_true", help="sim を回さず traces から viz + gallery 更新のみ")
    g.add_argument("--regen", choices=["summary", "detail"], help="sim を回さず既存データから図を再生成")
    ap.add_argument("--u", type=float, default=None, help="対象ツリーの u（省略時は全ツリー）")
    ap.add_argument("--speed", type=float, default=None, help="対象ツリーの速度 v（省略時は全速度水準）")
    ap.add_argument("--rm-traces", action="store_true", help="--viz-only 完了後に traces/ を削除")
    return ap


def speed_setup(setup: ExperimentSpec, v: float) -> ExperimentSpec:
    """robot.speed を v[m/s] に上書きした複製（pydantic model_copy・元は不変）。ρ は theory が v から再計算する。

    掃引の単一ソースは robot_speed_levels（設計 projects/exp007/04 §B・先頭=基準速度）。
    """
    return setup.model_copy(update={"robot": setup.robot.model_copy(update={"speed": v})})


def u_setup(setup: ExperimentSpec, u: float) -> ExperimentSpec:
    """rt.u を u に上書きした複製（u=0 は決定論＝n_reps=1 に落とす・元は不変）。

    rt は Exp004 以降の Config 側フィールド（注釈はコードベース慣習で ExperimentSpec）。
    """
    n_reps: int = setup.rt.n_reps if u > 0 else 1
    return setup.model_copy(update={"rt": setup.rt.model_copy(update={"u": u, "n_reps": n_reps})})


def mode_setup(setup: ExperimentSpec, mode: str) -> ExperimentSpec:
    """harvest_mode を mode に上書きした複製（speed_setup/u_setup と同型・元は不変・実験非依存）。

    掃引の単一ソースは HarvestModesConfig.harvest_modes（先頭=基準モード・設計 projects/exp008/06）。
    harvest_mode は Exp006 以降の Config 側フィールド（注釈はコードベース慣習で ExperimentSpec）。
    """
    return setup.model_copy(update={"harvest_mode": mode})


def expand_by_training(
    setup: ExperimentSpec,
    training_specs: dict[str, TrainingSpec],
    training_names: list[str]
) -> list[Condition]:
    """各仕立てで条件群（圃場幾何 × その仕立て）を生成して連結する＝比較軸の展開（仕立てが外側）。

    単一仕立て（[overhead]）なら同じ幾何の 1 仕立てぶんを返す。training_name は config.build_conditions が
    明示で受ける（既定を埋め込まない）。
    """
    return [
        cond
        for name in training_names
        for cond in build_conditions(setup, training_specs, name).values()
    ]


def run_experiment(
    conditions: list[Condition],
    methods: list[str],
    setup: ExperimentSpec,
    record_trace: bool = False
) -> list[RunRecord]:
    """各 (条件, 方式) で 1 回ずつシミュレーションし、生レコード（RunRecord）のリストを返す。

    各条件に作業班 `make_crew(N, u=0, seed=条件index)` を与える＝u=0 で rate は全員 p̂（既存5方式は
    crew 無しと byte 一致）だが v_walk を供給するため self_transport/reject も実行できる。
    setup＝実験の解決済み設定を sim/crew に physics として注入する。
    """
    return [
        Simulator(
            cond,
            get_dispatcher(method),
            setup,
            crew=make_crew(cond.N, 0.0, gci, setup),
            record_trace=record_trace,
        ).run()
        for gci, cond in enumerate(conditions)
        for method in methods
    ]


class SweepConfig(Protocol):
    """sweep が必要とする config の構造的契約（Exp002 setup が満たす＝DIP）。掃引に要るフィールドだけ宣言。"""
    u_levels: list[float]
    n_reps: int
    methods: list[str]


@dataclass
class ResultRow:
    """runs.csv の 1 行＝1 試行（メタ + summary 指標）。指標列は report.yaml 駆動で可変＝metrics dict で保持。"""
    cond: str
    training: str
    method: str
    u: float
    rep: int
    seed: int
    metrics: Row

    @classmethod
    def of(
        cls,
        cond: Condition,
        method: str,
        u: float,
        rep: int,
        seed: int,
        rec: RunRecord, spec: ReportSpec
    ) -> "ResultRow":
        return cls(
            cond.name,
            cond.training.name,
            method,
            u,
            rep,
            seed,
            summary_row(rec, Metrics.from_record(rec), spec)
        )

    def as_dict(self) -> Row:
        return {
            "cond": self.cond,
            "training": self.training,
            "method": self.method,
            "u": self.u,
            "rep": self.rep,
            "seed": self.seed,
            **self.metrics
        }


@dataclass(frozen=True)
class CrewRow:
    """crews.csv の 1 行＝1 作業者（収穫速度・歩行速度。runs.csv と同一シード＝同一クルー）。"""
    cond: str
    training: str
    u: float
    rep: int
    seed: int
    pid: int
    rate: float
    v_walk: float

    @classmethod
    def of(cls, cond: Condition, u: float, rep: int, seed: int, pid: int, sc: Crew) -> "CrewRow":
        return cls(cond.name, cond.training.name, u, rep, seed, pid, sc.rates[pid], sc.v_walk[pid])

    def as_dict(self) -> Row:          # CSV 用に rate/v_walk を小数第4位で丸め
        return {
            "cond": self.cond,
            "training": self.training,
            "u": self.u,
            "rep": self.rep,
            "seed": self.seed, "pid": self.pid,
            "rate": round(self.rate, 4),
            "v_walk": round(self.v_walk, 4)
        }

    @staticmethod
    def fieldnames() -> list[str]:
        """crews.csv のヘッダ＝モデルのフィールド順（単一ソース）。"""
        return [f.name for f in fields(CrewRow)]


def seed_for(cfg: SweepConfig, cond_idx: int, u_idx: int, rep: int) -> int:
    """方式に依らない一意 seed（同じ (条件,u,rep) は全方式で同一作業班）。

    (条件, u) を行優先で畳んでから n_reps でずらす＝rep<n_reps の範囲で衝突しない。
    """
    return (cond_idx * len(cfg.u_levels) + u_idx) * cfg.n_reps + rep


def reps_for(cfg: SweepConfig, u: float) -> int:
    """u の反復回数（モンテカルロ試行数）。u=0 は決定論で 1 回、u>0 は cfg.n_reps 回。"""
    return 1 if u == 0.0 else cfg.n_reps


def _trials(cfg: SweepConfig, setup: ExperimentSpec, training_specs: dict[str, TrainingSpec]):
    """全 (条件×仕立て, u, rep) を列挙し (cond, u, rep, seed, crew) を yield する。

    seed 規約（seed_for）とクルー生成（make_crew）を一元化し、run_sweep / crew_rows が同じ列挙を共有する
    （同一 (条件,u,rep) は全方式で同一作業班＝対応のある比較）。仕立てを外側に展開した通し番号 gci で
    seed を採るので、単一仕立て（[overhead]）なら gci=条件 index と一致し従来 seed を保つ。
    """
    for gci, cond in enumerate(expand_by_training(setup, training_specs, setup.trainings)):
        for ui, u in enumerate(cfg.u_levels):
            for rep in range(reps_for(cfg, u)):
                seed = seed_for(cfg, gci, ui, rep)
                yield cond, u, rep, seed, make_crew(cond.N, u, seed, setup)


def _sweep_task(args) -> list[ResultRow]:
    """1 タスク = (条件, u, rep, seed, 方式列, report_spec, setup) → その作業班で全方式を回した結果行群。

    クルーは seed から再生成（決定論＝pickle 不要）。setup(physics)・report 仕様はタスクに同梱して注入。
    """
    cond, u, rep, seed, methods, report_spec, setup = args
    sc = make_crew(cond.N, u, seed, setup)              # seed 固定＝逐次と同一クルー
    cal = calendar_from_config(setup)
    return [
        ResultRow.of(
            cond,
            m,
            u,
            rep,
            seed,
            Simulator(
                cond,
                get_dispatcher(m),
                setup,
                crew=sc,
                calendar=cal
            ).run(),
            report_spec)
        for m in methods
    ]


def run_sweep(
    cfg: SweepConfig,
    parallel: bool = True,
    *,
    setup: ExperimentSpec,
    report_spec: ReportSpec,
    training_specs: dict[str, TrainingSpec]
) -> list[ResultRow]:
    """全 (条件 × u × rep × 方式) を回し、1 試行 = 1 ResultRow のリストを返す（CSV 化は as_dict）。

    parallel=True は (条件,u,rep) 粒度で imap_ordered 並列（投入順保持＝逐次と byte 一致）。各タスク内で
    全方式を同一クルーで回すので「同一作業班＝対応のある比較」は保たれる。
    setup/report_spec/training_specs＝実験の解決済み設定を run_* が per-exp で注入する。
    """
    tasks = [
        (cond, u, rep, seed, list(cfg.methods), report_spec, setup)
        for cond, u, rep, seed, _ in _trials(cfg, setup, training_specs)
    ]
    if not parallel:                                    # 逐次＝デバッグ/テストの seam（基盤へは漏らさない）
        return [row for t in tasks for row in _sweep_task(t)]
    return [row for rows in imap_ordered(_sweep_task, tasks) for row in rows]


def crew_rows(
    cfg: SweepConfig,
    *,
    setup: ExperimentSpec,
    training_specs: dict[str, TrainingSpec]
) -> list[CrewRow]:
    """各試行の作業班（pid ごとの rate・v_walk）。runs.csv と同一シード＝同一クルー。"""
    rows: list[CrewRow] = []
    for cond, u, rep, seed, sc in _trials(cfg, setup, training_specs):
        for pid in range(cond.N):
            rows.append(CrewRow.of(cond, u, rep, seed, pid, sc))
    return rows


def per_picker_wait(
    cfg: SweepConfig,
    cond: Condition,
    cond_idx: int,
    method: str,
    u: float,
    setup: ExperimentSpec
) -> dict[int, tuple[float, float]]:
    """(cond, method, u) で reps を回し、pid → (平均待ち [s], 標準偏差) を返す（distance-fairness 図用）。

    sim を回す責務は実験層のここに置く（analysis/figures から sim 依存を切り離すため）。
    setup＝実験の解決済み設定（physics として注入）。
    """
    ui = cfg.u_levels.index(u)
    acc: dict[int, list[float]] = defaultdict(list)
    for rep in range(reps_for(cfg, u)):
        seed = seed_for(cfg, cond_idx, ui, rep)
        res = Simulator(
            cond,
            get_dispatcher(method),
            setup,
            crew=make_crew(cond.N, u, seed, setup), calendar=calendar_from_config(setup),
        ).run()
        per: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for c in res.crates:
            per[c.picker_id][0] += c.wait
            per[c.picker_id][1] += 1
        for pid, (s, n) in per.items():
            acc[pid].append(s / n if n else 0.0)
    return {pid: (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0) for pid, v in acc.items()}


# runs.csv の列順（単一ソース）。_row / _fail はこの順・このキーで dict を返す（test_design が一致を番兵）。
COLS = [
    "field",
    "training",
    "N",
    "R",
    "ratio",
    "method",
    "ok",
    "rho",
    "T_cycle",
    "total_crates",
    "Eff",
    "mean_wait",
    "max_wait",
    "p95_wait",
    "makespan_min",
    "util",
    "E_t",
    "total_dist",
    "wait_p_gap",
    "n_active",
    "busy_cv",
]


class DoRowTask(NamedTuple):
    """並列タスク 1 件＝(field, N) の全 仕立て×R×methods を回す入力（名前付き＝引数の取り違え防止）。

    設計掃引は実験非依存の汎用機能。worker（do_row）が読む config は `exp`（実験名）で指定＝caller が渡す
    （ハードコードしない）。run_exp003 がこの型で構築（位置タプルだと欠落が黙る・過去の事故）。
    """
    field: str
    fi: int
    n: int
    methods: list[str]
    training_names: list[str]
    u: float
    r_min: int
    r_max: int
    breaks: bool
    exp: str                 # この掃引が読む params/<exp>（caller=run_* が指定。do_row が worker で再ロード）


def seed_for_cell(fi: int, n: int, r: int) -> int:
    """設計セル (field index, N, R) → 決定論 seed（格子内で一意。run_exp003 で共通規約）。"""
    return fi * 1_000_000 + n * 1000 + r


def _design_row(field: str, training: str, n: int, r: int, method: str, res: RunRecord) -> dict:
    # 指標は生レコード res から下流で導出（res 自体は Eff 等を持たない）
    me = Metrics.from_record(res)
    busy = [rb.busy for rb in res.robots]
    n_active = sum(1 for rb in res.robots if rb.n_served > 0)
    cv = st.pstdev(busy) / st.mean(busy) if busy and st.mean(busy) > 0 else 0.0
    return {
        "field": field,
        "training": training,
        "N": n,
        "R": r,
        "ratio": round(n / r, 4),
        "method": method, "ok": 1,
        "rho": round(res.design["rho"], 4),
        "T_cycle": round(res.design["T_cycle"], 1),
        "total_crates": me.total_crates,
        "Eff": round(me.Eff, 4),
        "mean_wait": round(me.mean_wait, 1),
        "max_wait": round(me.max_wait, 1),
        "p95_wait": round(me.p95_wait, 1),
        "makespan_min": round(res.makespan / 60, 1),
        "util": round(me.util, 4),
        "E_t": round(me.E_t, 4),
        "total_dist": round(me.total_dist, 0),
        "wait_p_gap": round(me.wait_p_gap, 1),
        "n_active": n_active,
        "busy_cv": round(cv, 4),
    }


def _design_fail(field: str, training: str, n: int, r: int, method: str) -> dict:
    d = {c: "" for c in COLS}
    d.update({
        "field": field,
        "training": training,
        "N": n,
        "R": r,
        "ratio": round(n / r, 4),
        "method": method,
        "ok": 0,
    })
    return d


def do_row(task: DoRowTask) -> list[dict]:
    """1タスク（DoRowTask）= (field, N) → その N の 仕立て×R×methods を全部回して rows を返す。"""
    field, fi, n, methods, training_names, u, r_min, r_max, breaks, exp = task

    # この掃引の解決済み設定（physics/条件）を worker で注入（実験名は caller 指定＝task.exp）
    setup = load_setup(exp)
    tspecs = load_training_specs(exp)

    # 方式が成立する最小作業者数（縮退判定）
    min_n = load_report_spec(exp).method_min_n

    # 幾何のみ使用（training は下で差替）
    base = build_conditions(setup, tspecs, training_names[0])[field]

    # 休憩は task.breaks で ON/OFF（schedule は setup.breaks）
    cal = calendar_from_config(setup, enabled=breaks)
    out: list[dict] = []
    for tname in training_names:
        tr = tspecs[tname]
        for r in range(r_min, r_max + 1):
            cond = Condition(
                f"{field}_N{n}R{r}",
                base.scale,
                base.field,
                N=n,
                R=r,
                training=tr
            )
            sc = make_crew(n, u, seed_for_cell(fi, n, r), setup)
            for m in methods:
                # 縮退（例: round_robin は N=1）
                if n < min_n[m]:
                    out.append(_design_fail(field, tname, n, r, m))
                    continue
                try:
                    out.append(_design_row(
                        field,
                        tname,
                        n,
                        r,
                        m,
                        Simulator(
                            cond,
                            get_dispatcher(m),
                            setup,
                            crew=sc,
                            calendar=cal
                        ).run()
                    ))
                except Exception as exc:
                    # 設計格子は「成立しない構成」を ok=0 に落として継続する。ただし真のバグを
                    # 縮退と混同しないよう、握り潰す例外は必ず警告ログに残す（無言にしない）。
                    logging.warning("design cell failed (field=%s training=%s N=%d R=%d method=%s): %r",
                                    field, tname, n, r, m, exc)
                    out.append(_design_fail(field, tname, n, r, m))
    return out
