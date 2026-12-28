"""κ 掃引の集計: 試行の記録 → セルの平均、κ=1 と会議版の突き合わせ（純関数・実験名を含まない）。"""
from __future__ import annotations

import statistics as st
from collections import defaultdict
from dataclasses import dataclass

from ..experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory


@dataclass(frozen=True)
class KappaCellAgg:
    """1 セルの集計（反復の平均）。"""
    cell: KappaCell
    n_reps: int
    design: KappaTheory
    makespan_h: float
    mean_wait_s: float
    max_wait_s: float
    eff: float
    self_share: float
    robot_travel_per_crate_m: float
    crates_per_tour: float      # 1 巡回で拠点に降ろした箱数の平均 = n_exchanges / n_tours [箱/回]（巡回が 0 回なら 0）
    # cea03: 巡回の箱数の内訳（巡回の回数に対する割合）と、空きを残した交換の後の行き先（その回数に対する割合）
    tours_1_share: float        # 1 箱の巡回の割合
    tours_2_share: float        # 2 箱の巡回の割合
    tours_3p_share: float       # 3 箱以上の巡回の割合
    next_full_share: float      # 満杯で待つ人へ向かった割合
    next_early_share: float     # 満杯前の人（出る期限が来た人）へ向かった割合
    next_depot_share: float     # 回る相手が無く拠点へ向かった割合（cea15 F11: 途中で呼び戻された分は、相手の方に数える）
    waiting_at_next: float      # その時に満杯で待っていた人数の平均 [人]
    due_at_next: float          # その時に出る期限が来ていた満杯前の人数の平均 [人]
    # cea07: 置き運用（畝に置いた箱）。置き運用でない方式では、harvest_end_h・tail_min 以外は 0
    dwell_mean_min: float       # 置かれてから拠点に着くまでの時間の平均 [分]
    dwell_p95_min: float        # 同じく 95 パーセンタイル [分]
    dwell_max_min: float        # 同じく最長 [分]
    ground_mean_min: float      # 置かれてからロボットが積み始めるまでの時間の平均 [分]
    ground_peak: float          # 畝で積まれるのを待つ箱が同時にあった数の最大 [箱]
    out_peak: float             # 置かれてから拠点に着くまでの箱が同時にあった数の最大 [箱]
    harvest_end_h: float        # 全員が収穫を終えた時刻 [h]
    tail_min: float             # 収穫が終わってから、全部の箱を拠点で降ろし終えるまで [分] = 完了時間 − 収穫の終わり
    # cea10: 拠点を動かす（隅に固定の条件では 0）
    depot_moves: float          # 拠点を動かした回数 [回]
    depot_move_m: float         # 拠点を動かした距離の合計 [m]
    depot_push_min: float       # 作業者が拠点を動かすのに使った時間の合計 [人・分]
    depot_robot_block_min: float    # 閉じた拠点の前でロボットが待った時間の合計 [台・分]
    depot_picker_block_min: float   # 同じく、自分で運んできた作業者が待った時間の合計 [人・分]
    # cea12: 終盤の手伝い（手伝いなしでは 0）
    n_help: float               # 手伝いに入った回数 [回]
    help_share: float           # 手伝う人が摘んだ量の割合 [-] = help_kg ÷ delivered_kg
    help_walk_m: float          # 手伝う相手の残りの末尾まで歩いた道のりの合計 [m]
    # cea18: 手押し運搬車（手押し運搬車でなければ 0）
    cart_trips: float           # 運搬車が拠点へ往復した回数 [回]
    cart_crates_per_trip: float     # 1 回の往復で降ろした箱の数の平均 [箱/回]（往復が 0 回なら 0）
    cart_trip_wait_min: float   # 組の人が、運搬車の往復を待った時間の合計 [人・分]
    cart_sync_wait_min: float   # 組の人が、組がそろうのを待った時間の合計 [人・分]
    cart_gap_max_m: float       # 摘んでいる人と、押す人の距離の最大 [m]（反復の中の最大）


@dataclass(frozen=True)
class RegressionRow:
    """κ=1 の 1 セル × 指標の、会議版の結果との突き合わせ。"""
    cond: str
    training: str
    mode: str
    method: str
    metric: str
    reference: float     # 会議版（results/exp008）の値
    measured: float      # 本実験 κ=1 の値
    abs_diff: float


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _n_next(x) -> int:
    """空きを残した交換の後の行き先を数えた回数（cea03）。"""
    return x.n_next_full + x.n_next_early + x.n_next_depot


def aggregate(runs: list[KappaRun]) -> list[KappaCellAgg]:
    by: dict[KappaCell, list[KappaRun]] = defaultdict(list)
    for r in runs:
        by[r.cell].append(r)
    out: list[KappaCellAgg] = []
    for cell, reps in by.items():
        m = [r.metrics for r in reps]
        out.append(KappaCellAgg(
            cell=cell, n_reps=len(reps), design=reps[0].design,
            makespan_h=st.fmean(x.makespan_s for x in m) / 3600.0,
            mean_wait_s=st.fmean(x.mean_wait_s for x in m),
            max_wait_s=st.fmean(x.max_wait_s for x in m),
            eff=st.fmean(x.eff for x in m),
            self_share=st.fmean(x.n_self / x.total_crates for x in m),
            robot_travel_per_crate_m=st.fmean(x.robot_travel_per_crate_m for x in m),
            crates_per_tour=st.fmean((x.n_exchanges / x.n_tours) if x.n_tours else 0.0 for x in m),
            tours_1_share=st.fmean(_share(x.n_tours_1, x.n_tours) for x in m),
            tours_2_share=st.fmean(_share(x.n_tours_2, x.n_tours) for x in m),
            tours_3p_share=st.fmean(_share(x.n_tours_3p, x.n_tours) for x in m),
            next_full_share=st.fmean(_share(x.n_next_full, _n_next(x)) for x in m),
            next_early_share=st.fmean(_share(x.n_next_early, _n_next(x)) for x in m),
            next_depot_share=st.fmean(_share(x.n_next_depot, _n_next(x)) for x in m),
            waiting_at_next=st.fmean(x.waiting_at_next for x in m),
            due_at_next=st.fmean(x.due_at_next for x in m),
            dwell_mean_min=st.fmean(x.dwell_mean_s for x in m) / 60.0,   # cea07（以下 8 つ）
            dwell_p95_min=st.fmean(x.dwell_p95_s for x in m) / 60.0,
            dwell_max_min=st.fmean(x.dwell_max_s for x in m) / 60.0,
            ground_mean_min=st.fmean(x.ground_mean_s for x in m) / 60.0,
            ground_peak=st.fmean(x.ground_peak for x in m),
            out_peak=st.fmean(x.out_peak for x in m),
            harvest_end_h=st.fmean(x.harvest_end_s for x in m) / 3600.0,
            tail_min=st.fmean(x.makespan_s - x.harvest_end_s for x in m) / 60.0,
            depot_moves=st.fmean(x.depot_moves for x in m),              # cea10（以下 5 つ）
            depot_move_m=st.fmean(x.depot_move_m for x in m),
            depot_push_min=st.fmean(x.depot_push_s for x in m) / 60.0,
            depot_robot_block_min=st.fmean(x.depot_robot_block_s for x in m) / 60.0,
            depot_picker_block_min=st.fmean(x.depot_picker_block_s for x in m) / 60.0,
            n_help=st.fmean(x.n_help for x in m),                        # cea12（以下 3 つ）
            help_share=st.fmean(_share(x.help_kg, x.delivered_kg) for x in m),
            help_walk_m=st.fmean(x.help_walk_m for x in m),
            cart_trips=st.fmean(x.cart_trips for x in m),                # cea18（以下 5 つ）
            cart_crates_per_trip=st.fmean(_share(x.cart_crates, x.cart_trips) for x in m),
            cart_trip_wait_min=st.fmean(x.cart_trip_wait_s for x in m) / 60.0,
            cart_sync_wait_min=st.fmean(x.cart_sync_wait_s for x in m) / 60.0,
            cart_gap_max_m=max(x.cart_gap_max_m for x in m)))
    return out


# (cond, training, mode, method) → {metric: value}
Reference = dict[tuple[str, str, str, str], dict[str, float]]


def regression_rows(runs: list[KappaRun], reference: Reference, metrics: list[str], *,
                    v: float, u: float) -> list[RegressionRow]:
    """κ=1・指定速度・u の試行を、会議版の行 {(cond, training, mode, method): {metric: value}} と突き合わせる。

    u=0 は 1 反復なので試行の値そのもの。参照に無いセルは飛ばす（件数は呼び出し側が標準出力に出す）。
    """
    out: list[RegressionRow] = []
    for r in runs:
        c = r.cell
        if c.kappa != 1 or c.v != v or c.u != u:
            continue
        ref = reference.get((c.cond, c.training, c.mode, c.method))
        if ref is None:
            continue
        for metric in metrics:
            meas = float(getattr(r.metrics, metric))
            out.append(RegressionRow(c.cond, c.training, c.mode, c.method, metric,
                                     ref[metric], meas, abs(meas - ref[metric])))
    return out


def summary_lines(cells: list[KappaCellAgg]) -> list[str]:
    """標準出力用: 区画 × 台数 × 仕立て × 割当 × 方式 × κ の待ち・完了・ρ(κ) を並べる。"""
    sel = sorted(cells, key=lambda c: (c.cell.cond, c.cell.R, c.cell.training, c.cell.mode,
                                       c.cell.method, c.cell.kappa))
    return [f"{c.cell.cond:3s} R={c.cell.R} {c.cell.training:16s} {c.cell.mode:9s} {c.cell.method:28s} "
            f"kappa={c.cell.kappa} "
            f"rho={c.design.rho_kappa:.2f} wait={c.mean_wait_s:7.1f}s "
            f"makespan={c.makespan_h:6.2f}h "
            f"eff={c.eff:.3f} self={c.self_share:.2f}"
            for c in sel]
