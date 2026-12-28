"""実験結果の作図（matplotlib・Peng 様式）。analysis の唯一の作図モジュール。

3 系統を「何を描くか」で関数化（実験名・実験活動名でモジュールを分けない）:
- 単一実行レジストリ: report.yaml の figures 指定で `REGISTRY[key]` 経由（exp001）。`(records, outdir, name)->Path`。
- 掃引（u 振り）: `degradation_curve`（u 依存劣化）・`wait_by_distance`（距離不公平）。算出済みデータを受け取り描く。
- 設計空間（N×R）: `design_space`（rho 散布・ヒートマップ・R 断面・方式比較）。runs.csv 行を受け取り描く。
色・線種・解像度は METHOD_STYLE / DPI に単一ソース化。図中ラベルは ASCII。sim を回す責務は実験層。
"""
from __future__ import annotations
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
import statistics as st

import matplotlib  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from matplotlib.axes import Axes  # type: ignore
from matplotlib.figure import Figure  # type: ignore
import numpy as np

from .metrics import Metrics, eff_per_crate, nearest_rank
from ..sim.records import RunRecord
from ..domain import theory
from ..domain.condition import Condition
from ..domain.models.training_spec import TrainingSpec

matplotlib.use("Agg")


# 方式ごとに色・線種・マーカーを変える。
METHOD_STYLE: dict[str, dict] = {
    "round_robin":         dict(color="#1f77b4", linestyle="--",          marker="o"),
    "fifo":                dict(color="#ff7f0e", linestyle="-",           marker="o", linewidth=3.0),
    "nearest_neighbor":    dict(color="#2ca02c", linestyle=(0, (6, 4)),   marker="s", linewidth=2.0),
    "predictive":          dict(color="#d62728", linestyle="--",          marker="^"),
    "wait_aware":          dict(color="#9467bd", linestyle=(0, (1, 3)),   marker="D", linewidth=1.5),
    "predictive_adaptive": dict(color="#2ca02c", linestyle="-",           marker="^", linewidth=1.5),
    "predictive_oracle":   dict(color="#7f7f7f", linestyle=":",           marker="^"),
    "wait_aware_reject":   dict(color="#17becf", linestyle="-",           marker="D"),
    "self_transport":      dict(color="#8c564b", linestyle="--",          marker="P"),
}
_REACTIVE = ("fifo", "nearest_neighbor", "wait_aware")

DPI = 150        # 図の保存解像度（全図共通の単一ソース）
_FILL_ALPHA = 0.12   # 帯（fill_between）の塗り透明度（全図共通の単一ソース）

Row = dict[str, object]            # CSV / 掃引 1 行（メタ + 指標。値は str/float/int 混在）
Cell = tuple[str, int, int, str]   # design_space の代表セル (field, N, R, label)


def training_dir(base: Path | str, training: str, trainings: list[str]) -> Path:
    """図の出力先: 複数仕立てなら base/<training>（サブフォルダで分ける）、単一なら base 直下。

    全実験（exp001/002/003）で同じ「仕立て別サブフォルダ」規則を共有する単一ソース。作って返す。
    """
    out = Path(base) if len(trainings) == 1 else Path(base) / training
    out.mkdir(parents=True, exist_ok=True)
    return out


def _order(seq: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def _conds_methods(records: list[RunRecord]) -> tuple[list[str], list[str]]:
    return _order(r.cond for r in records), _order(r.method for r in records)


def _by(records: list[RunRecord]) -> dict[tuple[str, str], RunRecord]:
    """(条件名, 方式名) → 生レコード（crates など生データの参照口）。"""
    return {(r.cond, r.method): r for r in records}


def _metrics_by(records: list[RunRecord]) -> dict[tuple[str, str], Metrics]:
    """(条件名, 方式名) → 計算済み指標（スカラ）。"""
    return {(r.cond, r.method): Metrics.from_record(r) for r in records}


def _coincide_note(ax: Axes, mets: dict, conds: list[str], methods: list[str], attr: str) -> None:
    """fifo/nearest_neighbor/wait_aware が全条件で同値なら、重なりの旨を図に注記する。"""
    present = [m for m in _REACTIVE if m in methods]
    if len(present) < 2:
        return
    base = [getattr(mets[(c, present[0])], attr) for c in conds]
    same = all(
        abs(getattr(mets[(c, m)], attr) - b) < 1e-9
        for m in present[1:] for c, b in zip(conds, base)
    )
    if same:
        ax.text(
            0.02,
            0.02,
            "note: " + " = ".join(present) +
            " (coincide across all conditions)",
            transform=ax.transAxes,
            fontsize=7,
            color="#555555"
        )


# ===== 単一実行レジストリ（report.yaml の figures 指定。各図 (records, outdir, name) -> Path）=====

def eff_curve(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """収穫効率カーブ: x=圃場規模 C1→C3, y=Eff, 線=方式, 帯=箱間ばらつき(std)。"""
    conds, methods = _conds_methods(records)
    mets = _metrics_by(records)
    x = range(len(conds))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.9 * len(conds)), 4.8))
    for m in methods:
        y = [mets[(c, m)].Eff for c in conds]
        sd = [mets[(c, m)].Eff_std for c in conds]
        lo = [v - s for v, s in zip(y, sd)]
        hi = [v + s for v, s in zip(y, sd)]
        style = METHOD_STYLE.get(m, {"marker": "o"})
        ax.plot(x, y, label=m, **style)
        ax.fill_between(x, lo, hi, alpha=_FILL_ALPHA, color=style.get("color"))

    ax.set_xticks(list(x))
    ax.set_xticklabels(conds)
    ax.set_ylabel("Eff (harvest efficiency)")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"{name}  Eff by field scale (band = per-crate std, deterministic)"
    )
    ax.legend(fontsize=8, ncol=min(len(methods), 3))
    _coincide_note(ax, mets, conds, methods, "Eff")
    return _save(fig, outdir, "eff_curve.png")


def wait_curve(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """待ち時間カーブ（効率の対図）: x=規模, y=平均待ち[s], 線=方式。"""
    conds, methods = _conds_methods(records)
    mets = _metrics_by(records)
    x = range(len(conds))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.9 * len(conds)), 4.8))
    for m in methods:
        style = METHOD_STYLE.get(m, {"marker": "o"})
        ax.plot(x, [mets[(c, m)].mean_wait for c in conds], label=m, **style)

    ax.set_xticks(list(x))
    ax.set_xticklabels(conds)
    ax.set_ylabel("mean wait [s]")
    ax.set_title(f"{name}  Mean wait by field scale")
    ax.legend(fontsize=8, ncol=min(len(methods), 3))
    _coincide_note(ax, mets, conds, methods, "mean_wait")
    return _save(fig, outdir, "wait_curve.png")


def eff_box(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """箱ひげ: 条件ごとに、方式別の「箱ごと Eff」分布（平均で隠れる外れ値・偏りを見る）。"""
    conds, methods = _conds_methods(records)
    by = _by(records)
    fig, axes = plt.subplots(1, len(conds), figsize=(
        4.0 * len(conds), 4.5), squeeze=False)
    for j, c in enumerate(conds):
        ax = axes[0][j]
        data = [eff_per_crate(by[(c, m)].crates) for m in methods]
        ax.boxplot(data, tick_labels=methods, showfliers=True)
        ax.set_title(c)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        if j == 0:
            ax.set_ylabel("per-crate Eff")

    fig.suptitle(f"{name}  Per-crate Eff distribution")
    return _save(fig, outdir, "eff_box.png")


def robot_util(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """ロボ稼働率の方式比較（条件ごとグループ棒）。"""
    conds, methods = _conds_methods(records)
    mets = _metrics_by(records)
    n = len(methods)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(6.0, 1.8 * len(conds)), 4.5))
    for i, m in enumerate(methods):
        offs = [j + (i - (n - 1) / 2) * width for j in range(len(conds))]
        ax.bar(offs, [mets[(c, m)].util for c in conds], width=width, label=m)

    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_ylabel("robot utilization")
    ax.set_ylim(0, 1)
    ax.set_title(f"{name}  Robot utilization")
    ax.legend(fontsize=8, ncol=min(n, 3))
    return _save(fig, outdir, "robot_util.png")


def crates_over_time(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """累積収穫箱数の時間推移（throughput）: 条件ごとに、x=時刻[h]・y=処理済み箱数の累積、線=方式。

    各箱の処理時刻 t_done を昇順に並べた階段（i 番目の箱が処理された時刻＝x、累積 i＝y）。
    傾きが処理速度、頭打ち＝完了。makespan の長短や立ち上がりの差が読める。
    """
    conds, methods = _conds_methods(records)
    by = _by(records)
    fig, axes = plt.subplots(1, len(conds), figsize=(
        4.6 * len(conds), 4.6), squeeze=False)
    for j, c in enumerate(conds):
        ax = axes[0][j]
        for m in methods:
            ts = sorted(cr.t_done for cr in by[(c, m)].crates)
            xs = [t / 3600.0 for t in ts]
            ys = list(range(1, len(ts) + 1))
            style = METHOD_STYLE.get(m, {})
            ax.plot(
                xs,
                ys,
                label=m,
                color=style.get("color"),
                linestyle=style.get("linestyle", "-"),
                linewidth=style.get("linewidth", 1.5)
            )
        ax.set_title(c)
        ax.set_xlabel("t [h]")
        ax.grid(alpha=0.25)
        if j == 0:
            ax.set_ylabel("cumulative crates collected c")

    axes[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{name}  Crates collected over time (c vs t)")
    return _save(fig, outdir, "crates_over_time.png")


def wait_scatter(records: list[RunRecord], outdir: Path, name: str) -> Path:
    """箱ごとの待ち時間の散布: 条件ごとに、x=処理時刻[h]・y=その箱の待ち[s]、色=方式。

    平均では見えない待ちの時間的な出方（起動時の競合スパイク・特定時間帯への集中）を見る。
    自己運搬の箱は待ち 0（ロボ非使用）として点が並ぶ。
    """
    wait_scatter_png = "wait_scatter.png"
    conds, methods = _conds_methods(records)
    by = _by(records)
    fig, axes = plt.subplots(1, len(conds), figsize=(
        4.6 * len(conds), 4.6), squeeze=False)
    for j, c in enumerate(conds):
        ax = axes[0][j]
        for m in methods:
            crates = by[(c, m)].crates
            xs = [cr.t_done / 3600.0 for cr in crates]
            ys = [cr.wait for cr in crates]
            style = METHOD_STYLE.get(m, {})
            ax.scatter(
                xs,
                ys,
                s=6,
                alpha=0.3,
                color=style.get("color"),
                marker=style.get("marker", "o"),
                label=m
            )
        ax.set_yscale("symlog")               # 待ちは桁が広い（外れ値あり）ので symlog（元図と同じ）
        ax.set_title(c)
        ax.set_xlabel("t [h] (collection time)")
        ax.grid(alpha=0.25)
        if j == 0:
            ax.set_ylabel("wait [s] (1 point = 1 crate)")

    # 凡例は点と重ならないよう図の上部（データ域の外）に横一列で出す
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(methods),
        fontsize=7,
        markerscale=2,
        bbox_to_anchor=(0.5, 0.95),
        frameon=True
    )
    fig.suptitle(
        f"{name}  Per-crate wait scatter (outliers visible, y=symlog)", y=1.0
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = outdir / wait_scatter_png
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def _save(fig: Figure, outdir: Path, filename: str) -> Path:
    fig.tight_layout()
    out = outdir / filename
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def summary_bar(rows: list[dict], cond: str, metric: str, group_by: str,
                outdir: Path, name: str, title: str = "",
                order: list[str] | None = None, ylabel: str = "") -> Path:
    """summary CSV の行（dict）から棒グラフ（sim_rt/DES 共用・sim 非依存・指標名は呼び側＝metrics/report 由来）。

    rows: summary の行（cond/training/method/各指標を持つ dict）。cond で絞り、group_by（training/method）を x、
    metric を y にする。ラベルは ASCII（フォント依存回避）。
    order: x（group_by）の表示順を **正規順に固定**する値リスト（report.yaml 由来）。指定時は order に無い
    カテゴリ（撤去した仕立て等）を除外し必ずこの順で並べる＝条件間で並びが一致（データ行順に依存しない）。
    """
    sel = [r for r in rows if r["cond"] == cond]
    if order is not None:                                  # 正規順へ整列＋order 外（stale）を除外
        rank = {v: i for i, v in enumerate(order)}
        sel = sorted((r for r in sel if r[group_by] in rank), key=lambda r: rank[r[group_by]])
    fig, ax = plt.subplots(figsize=(max(6.0, len(sel) * 0.9), 4.0))
    ax.bar([r[group_by] for r in sel], [float(r[metric]) for r in sel], color="#4C72B0")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f"{cond}: {metric} by {group_by}")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, outdir, f"{name}.png")


FigureFn = Callable[[list[RunRecord], Path, str], Path]
REGISTRY: dict[str, FigureFn] = {
    "eff_curve": eff_curve,
    "wait_curve": wait_curve,
    "eff_box": eff_box,
    "robot_util": robot_util,
    "crates_over_time": crates_over_time,
    "wait_scatter": wait_scatter,
}


# ===== 掃引（u 振り）系: u 依存の劣化曲線・距離による待ち不公平 =====
# 算出済みデータ（掃引行 / per-picker 待ち）を受け取って描くだけ。ラベルは図ごとに意味が違うのでローカル。

_DIST_LABELS = {
    "round_robin": "round_robin (no-dispatch)",
    "fifo": "reactive (fifo/nearest/wait_aware)",
    "predictive": "predictive: legacy",
    "predictive_adaptive": "predictive: history-est",
}

DIST_METHODS: tuple[str, ...] = tuple(_DIST_LABELS)   # 図が描く方式（呼び出し側が待ちを算出する対象）

_PerPickerWait = dict[int, tuple[float, float]]        # pid → (平均待ち [s], 標準偏差)
_WaitByDistance = dict[
    tuple[float, str, str, str],
    _PerPickerWait
]   # (u, 条件, 仕立て, 方式) → per-picker 待ち

_DEG_LABELS = {
    "round_robin": "round_robin (no-dispatch)",
    "fifo": "fifo (reactive)",
    "nearest_neighbor": "nearest (reactive)",
    "wait_aware": "wait_aware (reactive)",
    "predictive": "predictive: legacy (fixed p_hat)",
    "predictive_adaptive": "predictive: history-estimate",
    "predictive_oracle": "predictive: perfect (upper bound)",
    "wait_aware_reject": "wait_aware+reject (self-carry option)",
    "self_transport": "self_transport (no robot, util=0)",
}

_IQR = (0.25, 0.75)   # 帯＝四分位範囲（中央値線まわりの散らばりを示す統計の標準区間）


def _agg(
    rows: list[Row],
    cond: str,
    method: str,
    metric: str,
    training: str,
    band: tuple[float, float] = _IQR
):
    """(cond,仕立て,method) の u→(中央値, 帯下限, 帯上限, 生点list)。band は分位 (lo,hi)（既定=IQR）。

    仕立てで絞らないと複数仕立ての行が混ざって中央値/IQR が無意味になるため training は必須。
    """
    by_u: dict[float, list[float]] = {}
    for r in rows:
        if r["cond"] == cond and r["method"] == method and r["training"] == training:
            by_u.setdefault(r["u"], []).append(float(r[metric]))

    us = sorted(by_u)
    q_lo, q_hi = band
    med = [st.median(by_u[u]) for u in us]
    lo = [nearest_rank(by_u[u], q_lo) for u in us]
    hi = [nearest_rank(by_u[u], q_hi) for u in us]
    pts = [(u, v) for u in us for v in by_u[u]]
    return us, med, lo, hi, pts


def degradation_curve(
    rows: list[Row],
    metric: str,
    ylabel: str,
    fname: str,
    outdir: Path,
    name: str,
    conditions: dict[str, Condition],
) -> Path:
    """方式 × u の劣化曲線を仕立て(行) × 条件(列) のグリッドに facet して outdir/fname に保存。

    単一仕立てなら 1 行＝従来レイアウト。複数仕立てなら行ごとに仕立てを並べて比較する。
    """
    conds = [c.name for c in conditions.values()]
    trainings = sorted({str(r["training"]) for r in rows})
    multi = len(trainings) > 1
    fig, axes = plt.subplots(
        len(trainings),
        len(conds),
        figsize=(
            6.2 * len(conds),
            4.8 * len(trainings)
        ),
        squeeze=False
    )

    for i, tr in enumerate(trainings):
        for j, cond in enumerate(conds):
            ax = axes[i][j]
            for m, label in _DEG_LABELS.items():
                sty = METHOD_STYLE[m]
                us, med, lo, hi, pts = _agg(rows, cond, m, metric, tr)
                ax.fill_between(
                    us, lo, hi, color=sty["color"], alpha=_FILL_ALPHA)
                ax.plot(
                    us,
                    med,
                    color=sty["color"],
                    linestyle=sty["linestyle"],
                    label=label,
                    linewidth=2
                )
                ax.scatter(
                    [u for u, _ in pts],
                    [v for _, v in pts],
                    s=8,
                    alpha=0.25,
                    color=sty["color"]
                )

            ax.set_title(f"{cond} / {tr}" if multi else cond)
            ax.set_xlabel("u = speed CV")
            ax.grid(alpha=0.25)

            if j == 0:
                ax.set_ylabel(f"{ylabel}  [{tr}]" if multi else ylabel)

    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle(
        f"{name}  {ylabel} vs uncertainty u  (median line / IQR band / per-trial points)")
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / fname
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def wait_by_distance(outdir: Path, name: str, u_rep: float, wait_data: _WaitByDistance,
                     conditions: dict[str, Condition],
                     training_specs: dict[str, TrainingSpec]) -> Path:
    """距離（担当範囲の代表 x）→ 作業者の平均待ち を、仕立て×u(行) × 条件(列) に facet して保存。

    wait_data は呼び出し側（実験層）が `(u, 条件名, 仕立て名, 方式) → {pid: (平均, 標準偏差)}` を算出して渡す。
    仕立てで M（畝数）が変わり xc（担当範囲の x 中心）も変わるため、build_plots は仕立て付き条件で行う。
    単一仕立てなら 2 行（u=0 / u_rep）＝従来レイアウト。
    """
    conds = list(conditions.values())
    trainings = sorted({k[2] for k in wait_data})
    multi = len(trainings) > 1
    # 行 = (仕立て, u, 行見出し)。仕立てごとに u=0 / u_rep の 2 段を積む。
    rowspecs = [
        (tr, u, f"{('['+tr+'] ') if multi else ''}{title}")
        for tr in trainings
        for u, title in [
            (0.0, "u=0  (isolates distance)"),
            (u_rep, f"u={u_rep}  (realistic; mean +/- std)")
        ]
    ]
    fig, axes = plt.subplots(
        len(rowspecs),
        len(conds),
        figsize=(6.2 * len(conds), 4.5 * len(rowspecs)),
        squeeze=False
    )

    for i, (tr, u, rowtitle) in enumerate(rowspecs):
        for j, cond in enumerate(conds):
            ax = axes[i][j]
            # 仕立てごとに M・xc が変わる
            cond_t = replace(cond, training=training_specs[tr])
            xc = {
                # 担当範囲の代表 x（≈ 拠点からの近さ）
                k: sum(s.x for s in p.segs) / len(p.segs)
                for k, p in enumerate(theory.build_plots(cond_t))
            }
            for m, label in _DIST_LABELS.items():
                sty = METHOD_STYLE[m]
                d = wait_data[(u, cond.name, tr, m)]
                xs = [xc[p] for p in sorted(d)]
                mu = [d[p][0] for p in sorted(d)]
                sd = [d[p][1] for p in sorted(d)]
                ax.plot(
                    xs,
                    mu,
                    marker=sty["marker"],
                    color=sty["color"],
                    label=label,
                    lw=1.5,
                    ms=5
                )
                if u > 0:
                    ax.fill_between(
                        xs,
                        [m_ - s for m_, s in zip(mu, sd)],
                        [m_ + s for m_, s in zip(mu, sd)],
                        color=sty["color"],
                        alpha=_FILL_ALPHA
                    )

            ax.set_title(
                f"{cond.name}  —  {rowtitle}" if j == 1 else cond.name
            )
            ax.set_xlabel("x-center [m]  (= distance from depot)")
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("per-picker mean wait [s]")

    axes[0][0].legend(fontsize=7)
    fig.suptitle(
        f"{name}  distance-driven wait unfairness  (top: u=0 isolates distance / bottom: realistic)"
    )
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "wait_by_distance.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# ===== 設計空間（作業者数 N × ロボット台数 R）掃引: rho 散布・ヒートマップ・R/N 断面・方式比較 =====
# runs.csv 行と「どの field/方式・vs-N の固定 R・代表セル」を受け取り描く。色/線種は本図固有。

_NLAB, _RLAB = "workers N [people]", "robots R [units]"
_FOCUS_C = ["tab:red", "tab:purple"]   # R 断面で focus_methods に割り当てる線色（描画上の固定）
_RSEC_STYLES = ["-", "--", ":", "-."]  # R 断面で N サンプルに割り当てる線種（最大4本・描画上の固定）
_RSEC_COLORS = ["tab:blue", "tab:red", "tab:green", "tab:gray"]  # R 断面の N サンプル線色（最大4本）


def _section_ns(rows_ok: list[Row], k: int = 4) -> list[int]:
    """R 断面（vs-R 図）で描く代表 N を実データから選ぶ：実在 N の最小〜最大を等間隔に最大 k 個。

    N 値を関数内に直書きしない（格子が変わっても追従＝空プロットを避ける）。実在 N が k 以下なら全採用。
    """
    ns = sorted({int(r["N"]) for r in rows_ok})
    if len(ns) <= k:
        return ns
    step = (len(ns) - 1) / (k - 1)
    return [ns[round(i * step)] for i in range(k)]


def design_space(
    rows: list[Row],
    fields: list[str],
    methods: list[str],
    rfix: dict[str, int],
    cells: list[Cell],
    outdir: Path | str,
    focus_methods: list[str],
    field_colors: dict[str, str],
    training: str | None = None
) -> list[str]:
    """runs.csv 行から設計空間 figures を outdir に生成し、生成したファイル名一覧を返す。

    fields/methods=描画対象（config 由来）、focus_methods=rho/heatmap/R 断面で主役にする方式、
    field_colors=rho 散布の field→識別色、rfix=vs-N 図で field ごとに固定する R、
    cells=method_compare の代表セル列 (field, N, R, label)。ok!=1 の行は除外。
    training を渡すとその仕立ての行に絞る（仕立て別の出力先 outdir は呼び出し側がサブフォルダで分ける）。
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    def _save_fig(fname: str, dpi: int) -> None:
        plt.tight_layout()
        plt.savefig(outdir / fname, dpi=dpi)
        plt.close()
        made.append(fname)

    R = [r for r in rows if r["ok"] == "1" and (
        training is None or r["training"] == training)]

    def F(r: Row, k: str) -> float: return float(r[k])

    idx: dict[tuple[str, str], dict[tuple[int, int], Row]] = defaultdict(dict)
    for r in R:
        idx[(r["field"], r["method"])][(int(r["N"]), int(r["R"]))] = r

    G = max(int(r["R"]) for r in R)
    section_ns = _section_ns(R)             # R 断面で描く代表 N（実データ由来・直書きしない）

    def grid(field: str, method: str, key: str) -> np.ndarray:
        Z = np.full((G, G), np.nan)
        for (N, Rr), r in idx[(field, method)].items():
            Z[N - 1, Rr - 1] = F(r, key)
        return Z

    # 1) mean wait vs rho (full range, log-x, fifo & oracle, rho=1 marked)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, m in zip(axes, focus_methods):
        for fld in fields:
            pts = sorted(
                (F(r, "rho"), F(r, "mean_wait"))
                for r in R if r["field"] == fld and r["method"] == m
            )
            ax.scatter(
                [p[0] for p in pts], [p[1] for p in pts],
                s=3, alpha=0.18, color=field_colors[fld], label=fld
            )

        ax.axvline(1.0, ls="--", c="k", lw=1, label="rho=1 (saturation)")
        ax.set_xscale("log")
        ax.set_xlabel("rho = (N/R)/FO [-]")
        ax.set_title(f"{m}: mean wait vs rho (full, log-x)")

    axes[0].set_ylabel("mean wait [s] (per-crate mean)")
    axes[0].legend(title="field", fontsize=8)
    _save_fig("rho_vs_wait.png", 110)

    def heatmaps(
        key: str,
        fname: str,
        title: str,
        logc: bool = False,
        cmap: str = "viridis",
        clabel: str = ""
    ) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
        for i, m in enumerate(focus_methods):
            for j, fld in enumerate(fields):
                ax = axes[i][j]
                Z = grid(fld, m, key)
                Zc = np.log10(Z + 1) if logc else Z
                im = ax.imshow(
                    Zc,
                    origin="lower",
                    aspect="auto",
                    extent=[1, G, 1, G],
                    cmap=cmap
                )
                Zr = grid(fld, m, "rho")
                if np.isfinite(Zr).any():
                    ax.contour(
                        np.arange(1, G + 1),
                        np.arange(1, G + 1),
                        Zr,
                        levels=[1.0],
                        colors="white",
                        linewidths=1.3
                    )
                cs = ax.contour(
                    np.arange(1, G + 1),
                    np.arange(1, G + 1),
                    Zc, colors="k", linewidths=0.4, alpha=0.5)
                ax.clabel(cs, inline=True, fontsize=6, fmt="%.1f")
                ax.set_title(f"{fld} / {m}")
                ax.set_xlabel(_RLAB)
                ax.set_ylabel(_NLAB)
                plt.colorbar(im, ax=ax, fraction=0.046, label=clabel)

        fig.suptitle(
            title + "  (white=rho=1 overload boundary, black=iso-contours)",
            fontsize=12
        )
        _save_fig(fname, 105)

    heatmaps(
        "mean_wait",
        "heatmap_meanwait.png",
        "mean wait [s] (log10 color)",
        logc=True,
        clabel="log10(wait[s]+1)"
    )
    heatmaps(
        "Eff",
        "heatmap_eff.png",
        "harvest efficiency Eff [-] (0-1)",
        cmap="RdYlGn",
        clabel="Eff [-]"
    )
    heatmaps(
        "util",
        "heatmap_util.png",
        "robot utilization util [-] (0-1)",
        cmap="plasma",
        clabel="util [-]"
    )
    heatmaps(
        "wait_p_gap",
        "heatmap_fairness.png",
        "worker wait gap [s] (log10 color)",
        logc=True,
        clabel="log10(gap[s]+1)"
    )

    # 6) mean wait vs R (knee=R*)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, fld in zip(axes, fields):
        for m, c in zip(focus_methods, _FOCUS_C):
            for N, ls in zip(section_ns, _RSEC_STYLES):
                pts = [
                    (rr, F(idx[(fld, m)][(N, rr)], "mean_wait"))
                    for rr in range(1, G + 1) if (N, rr) in idx[(fld, m)]
                ]
                if pts:
                    ax.plot(
                        *zip(*pts),
                        ls,
                        color=c,
                        lw=1.1,
                        label=f"{m[:4]} N={N}"
                    )

        ax.set_yscale("log")
        ax.set_title(f"{fld}: wait vs R (knee=R*)")
        ax.set_xlabel(_RLAB)

    axes[0].set_ylabel("mean wait [s]")
    axes[0].legend(fontsize=6, ncol=2)
    _save_fig("wait_vs_R.png", 110)

    # 7) Eff vs R
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, fld in zip(axes, fields):
        for m, c in zip(focus_methods, _FOCUS_C):
            for N, ls in zip(section_ns, _RSEC_STYLES):
                pts = [
                    (rr, F(idx[(fld, m)][(N, rr)], "Eff"))
                    for rr in range(1, G + 1) if (N, rr) in idx[(fld, m)]
                ]
                if pts:
                    ax.plot(
                        *zip(*pts),
                        ls,
                        color=c,
                        lw=1.1,
                        label=f"{m[:4]} N={N}"
                    )

        ax.set_title(f"{fld}: Eff vs R")
        ax.set_xlabel(_RLAB)
        ax.set_ylim(0, 1)

    axes[0].set_ylabel("Eff [-]")
    axes[0].legend(fontsize=6, ncol=2)
    _save_fig("eff_vs_R.png", 110)

    # 8) effective robots vs R
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, fld in zip(axes, fields):
        for N, c in zip(section_ns, _RSEC_COLORS):
            for m, ls in zip(focus_methods, ["-", ":"]):
                pts = [
                    (rr, int(idx[(fld, m)][(N, rr)]["n_active"]))
                    for rr in range(1, G + 1) if (N, rr) in idx[(fld, m)]
                ]
                if pts:
                    ax.plot(
                        *zip(*pts),
                        ls,
                        color=c,
                        lw=1.1,
                        label=f"{m[:4]} N={N}"
                    )

        ax.plot([1, G], [1, G], ls="--", c="gray", lw=0.7)
        ax.set_title(f"{fld}: effective robots vs R")
        ax.set_xlabel(_RLAB)

    axes[0].set_ylabel("effective robots (n_served>=1)")
    axes[0].legend(fontsize=6, ncol=2)
    _save_fig("effective_robots.png", 110)

    # 9-11) worker axis: wait / Eff / fairness vs N (R fixed per field)
    for key, fname, ylab, ylog, ylim in [
            ("mean_wait", "wait_vs_N.png", "mean wait [s]", True, None),
            ("Eff", "eff_vs_N.png", "Eff [-]", False, (0, 1)),
            ("wait_p_gap", "fairness_vs_N.png",
             "worker wait gap [s]", True, None)
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
        for ax, fld in zip(axes, fields):
            rr = rfix[fld]
            # focus 方式（線色は _FOCUS_C）＋ round_robin をベースラインとして併記
            for m, c in [*zip(focus_methods, _FOCUS_C), ("round_robin", "tab:gray")]:
                pts = [
                    (nn, F(idx[(fld, m)][(nn, rr)], key))
                    for nn in range(1, G + 1) if (nn, rr) in idx[(fld, m)]
                ]
                if pts:
                    ax.plot(*zip(*pts), "-", color=c, lw=1.1, label=m)

            if ylog:
                ax.set_yscale("log")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(f"{fld}: {ylab.split('[')[0].strip()} vs N (R={rr})")
            ax.set_xlabel(_NLAB)

        axes[0].set_ylabel(ylab)
        axes[0].legend(fontsize=7)
        _save_fig(fname, 110)

    # 12) all methods compared at representative cells
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    n = len(methods)
    for j, (fld, N, Rr, lbl) in enumerate(cells):
        effs = [
            F(idx[(fld, m)][(N, Rr)], "Eff") if (N, Rr)
            in idx[(fld, m)] else np.nan for m in methods
        ]
        wts = [
            F(idx[(fld, m)][(N, Rr)], "mean_wait") if (N, Rr)
            in idx[(fld, m)] else np.nan for m in methods
        ]
        axes[0][j].bar(range(n), effs, color="tab:green")
        axes[0][j].set_title(f"{fld} N{N}R{Rr} ({lbl}): Eff")
        axes[0][j].set_ylim(0, 1)
        axes[1][j].bar(range(n), wts, color="tab:red")
        axes[1][j].set_title("mean wait [s]")
        for ax in (axes[0][j], axes[1][j]):
            ax.set_xticks(range(n))
            ax.set_xticklabels(methods, rotation=90, fontsize=6)

    axes[0][0].set_ylabel("Eff [-]")
    axes[1][0].set_ylabel("mean wait [s]")
    _save_fig("method_compare.png", 110)

    return made
