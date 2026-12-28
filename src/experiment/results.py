"""実験成果物の出力統括（IO・全 run_* の単一窓口）。

純粋な集計/整形は analysis.report（副作用なし）、図の描画は analysis.figures が担い、本モジュールは
「どこへ・どの成果物を・ON/OFF で書くか」という IO/オーケストレーションだけを担う（旧 analysis.report.save を
実験層へ移設＋各 run の _write_csv 重複を吸収）。依存方向は run_* → experiment.results → analysis(純粋) で一方向。
"""
from __future__ import annotations
import csv
import json
import logging
import subprocess
import shutil
import sys
from datetime import datetime
from pathlib import Path

from src.analysis import figures
from src.analysis.report import (
    ReportSpec,
    load_report_spec,
    summary_frame,
    crate_frame,
    robot_frame,
    summary_text
)
from src.config.schema import ExperimentSpec, OutputFormats
from src.sim.records import RunRecord

logger = logging.getLogger(__name__)
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def write_csv(path: Path | str, rows: list[dict], cols: list[str] | None = None) -> Path:
    """行 dict 列を CSV に書く（全 run 共通の出力ヘルパ）。cols 既定= rows[0] のキー順。親 dir は自動作成。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = cols if cols is not None else list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def _git_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent
        )
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "N/A"
    except Exception:
        return "N/A"


def _meta(results: list[RunRecord], spec: ReportSpec, name: str, setup: ExperimentSpec) -> dict:
    design = {}
    for r in results:
        design.setdefault(r.cond, r.design)
    return {
        "name": name,
        "datetime": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "git": _git_hash(),
        "methods": list(dict.fromkeys(r.method for r in results)),
        "conditions": list(dict.fromkeys(r.cond for r in results)),
        "design": design,              # 条件別の設計値 ρ/FO/T_cycle
        "setup": setup.model_dump(),   # setup.yaml（注入された解決済み設定）
        "report": spec.model_dump(),   # report.yaml
    }


def _write_raw_csv(results: list[RunRecord], data_dir: Path) -> list[Path]:
    """生データ（箱別・ロボ別の全項目）を data/ へ。"""
    data_dir.mkdir(exist_ok=True)
    cp = data_dir / "crates.csv"
    crate_frame(results).to_csv(cp, index=False)
    rp = data_dir / "robots.csv"
    robot_frame(results).to_csv(rp, index=False)
    return [cp, rp]


def _write_summary_csv(df, data_dir: Path) -> list[Path]:
    """要約表（report.yaml の指標・全列）を data/summary.csv へ。"""
    data_dir.mkdir(exist_ok=True)
    sp = data_dir / "summary.csv"
    df.to_csv(sp, index=False)
    return [sp]


def _write_summary_txt(df, spec: ReportSpec, name: str, data_dir: Path) -> list[Path]:
    """要約表を人が読む整形テキストで data/summary.txt へ（display:true の列のみ）。"""
    data_dir.mkdir(exist_ok=True)
    tp = data_dir / "summary.txt"
    tp.write_text(
        f"=== {name} ===\n\n{summary_text(df, spec)}\n",
        encoding="utf-8"
    )
    return [tp]


def _write_figures(results: list[RunRecord], spec: ReportSpec, name: str, fig_dir: Path) -> list[Path]:
    """report.yaml の figures 指定を REGISTRY で描いて figures/ へ（複数仕立ては仕立て別サブフォルダ）。"""
    if fig_dir.exists():
        shutil.rmtree(fig_dir)                     # 旧仕立て構成・古い図の残骸を一掃してから生成
    fig_dir.mkdir(parents=True)
    trainings = list(dict.fromkeys(r.training for r in results))
    paths: list[Path] = []
    for tr in trainings:
        subset = [r for r in results if r.training == tr]
        # 複数仕立て→figures/<tr>/・単一→直下
        out = figures.training_dir(fig_dir, tr, trainings)
        title = name if len(trainings) == 1 else f"{name} [{tr}]"
        paths.extend(
            figures.REGISTRY[f.key](subset, out, title) for f in spec.figures
        )
    return paths


def _write_meta(
    results: list[RunRecord],
    spec: ReportSpec,
    name: str,
    base: Path,
    setup: ExperimentSpec
) -> list[Path]:
    """再現性メタ（解決済み設定・git 等）を <name>/meta.json へ。"""
    mp = base / "meta.json"
    mp.write_text(
        json.dumps(
            _meta(results, spec, name, setup),
            ensure_ascii=False, indent=2
        ),
        encoding="utf-8")
    return [mp]


def write_records(
    results: list[RunRecord],
    name: str,
    setup: ExperimentSpec,
    outdir: Path = _RESULTS_DIR,
    spec: ReportSpec | None = None,
    output_formats: OutputFormats | None = None,
) -> list[Path]:
    """report.yaml の指標/図カタログに従って成果物を `results/<name>/` へ出力し、パス一覧を返す（実験非依存）。

    name は実験 ID（出力先ディレクトリ名・report.yaml の所在）＝caller が指定。出力 ON/OFF は既定で setup.output_formats。
    """
    spec = spec or load_report_spec(name)
    of = output_formats if output_formats is not None else setup.output_formats
    df = summary_frame(results, spec)

    # report.yaml が参照する指標 key が計算済み指標に存在するか（整合チェック）
    missing = [m.key for m in spec.metrics if m.key not in df.columns]
    if missing:
        raise ValueError(
            f"report.yaml が未知の指標を参照: {missing}（summary_row / metrics の指標を確認）"
        )

    unknown_fig = [
        f.key for f in spec.figures if f.key not in figures.REGISTRY
    ]
    if unknown_fig:
        raise ValueError(
            f"report.yaml が未知の図を参照: {unknown_fig}（figures.REGISTRY を確認）"
        )

    # results/<name>/ 配下へ整理: data/（CSV・TXT）/ figures/（PNG）/ viz/（gif は replay）/ meta.json
    base = outdir / name
    data_dir, fig_dir = base / "data", base / "figures"
    base.mkdir(parents=True, exist_ok=True)

    # 出力アーティファクト: (有効フラグ, それを書く処理)。何を・どこへ・どう出すかを 1 表で宣言する。
    artifacts = [
        (of.raw_csv, lambda: _write_raw_csv(results, data_dir)),
        (of.summary_csv, lambda: _write_summary_csv(df, data_dir)),
        (of.summary_txt, lambda: _write_summary_txt(df, spec, name, data_dir)),
        (of.figures_png, lambda: _write_figures(results, spec, name, fig_dir)),
        (of.meta_json, lambda: _write_meta(results, spec, name, base, setup)),
    ]
    paths: list[Path] = []
    for enabled, write in artifacts:
        if enabled:
            paths.extend(write())

    for p in paths:
        logger.info("wrote %s", p)
    return paths
