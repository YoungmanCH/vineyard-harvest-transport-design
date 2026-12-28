"""結果抽出（最終 World の純粋読み取り）: per-entity 成績（PickerStat/RobotStat）と、その下流の scenario 集計（Metrics）。

per-entity と per-scenario は同じ機構（最終 World を読むだけ）なので同居する（doc25）。集計は Σ/平均で個別成績から導き、
aggregate ≡ Σ per-entity を構成上保証する。per-tick 記録（CrateEvent）は機構が違うので events.py に分ける。
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median, pstdev

from ..domain import geometry                # cea21: ロボットが入れない区間（shut_kg_share）
from ..domain.ports import BreaksParamsPort
from .clock import Clock
from .events import CrateEvent, aggregate_crates
from . import traffic                            # cea15 F9: すれ違いと混雑（試行の記録）
from .state import P, World


@dataclass(frozen=True)
class Metrics:
    eff: float                # 箱効率 Eff = mean_i h_i/(h_i+wait_i+e_i+sc_i)（Peng Eq.14・idle 不在・doc05）★再定義
    eff_pooled: float         # micro（時間重み）＝Σh/Σ(h+down)（CrateEvent 由来・aggregate_crates が単一ソース）
    eff_macro: float          # 作業者 macro（人を等重み・idle 除外）
    eff_median: float         # 箱効率の中央値
    n_crates_eff: int         # 箱効率の母数＝集計 CrateEvent 数（＝total_crates と一致すべき・整合性チェック）
    eff_span_macro: float     # 旧 eff（mean_p 収穫/makespan・idle 込み）。idle 損失 ＝ eff − eff_span_macro（doc05）
    wait_s: float             # 全ピッカーの待ち合計 [s]
    delivered_kg: float       # デポ到着総質量（運搬量）[kg]
    makespan_s: float         # 総所要 [s]
    picker_travel_m: float    # 全ピッカー累積移動距離 [m]
    robot_travel_m: float     # 全ロボ累積移動距離 [m]
    total_crates: int         # 総箱数（交換＋自己運搬）[件]（doc21）
    n_exchanges: int          # ロボ交換回数 [件]（doc21）
    n_self: int               # 自己運搬回数 [件]（doc21）
    util: float               # ロボ稼働率 = robot_busy_s / (R·makespan) [-]（doc21）
    mean_wait_s: float        # 1箱あたり平均待ち = wait_s / total_crates [s]（doc21）
    wait_per_picker_s: float  # 作業者あたり待ち = wait_s / N [s]（doc21）
    # 時間バジェットの相分解（作業者あたり＝Σ_i phase_s / N [s]）。eff_span_macro(=収穫/makespan)・wait_per_picker_s/makespan と
    # 合わせて 7 相が makespan 比で和=1（各 picker の Σphase_s=makespan）。stacked_budget 図の単一ソース（harvest 分は eff_span_macro）。
    # cea10: 拠点を動かす世界では、これに depot_push_s / N（下）の makespan 比を足して和 = 1 になる（隅に固定の世界では 0 で、従来と同じ）。
    move_per_picker_s: float  # 作業者あたり歩行（空身の移動）= Σ move_s / N [s]
    carry_per_picker_s: float # 作業者あたり自己運搬（往路＋復路）= Σ carry_s / N [s]
    idle_per_picker_s: float  # 作業者あたり手すき（担当完了後の遊休）= Σ idle_s / N [s]
    break_per_picker_s: float # 作業者あたり固定休憩 = Σ break_s / N [s]（breaks OFF なら 0・doc04 付録A）
    exchange_per_picker_s: float  # 作業者あたり交換拘束 = Σ exchange_s / N [s]（Peng e_i・doc05）
    makespan_min: float       # 完了時間 [min]（doc21）
    # ρ の妥当区間（全員稼働の [0, t*]。ρ 式は不変・FORMULAS §5.2・doc05）
    t_star_s: float           # 最初の 1 人が担当を終える時刻 ＝ makespan − max_p(idle) [s]
    active_frac: float        # t*/makespan（1 に近いほど ρ が全行程を代表・小さいほど公称 ρ は終盤を過大評価）
    # 作業者間の分布（公平性）。per-picker の pick_s/wait_s から集計。u=0 でも非0＝幾何/割当による作業量の偏りを捉える。
    eff_p_min: float          # 最も効率が低い作業者の Eff（手待ちで遊んでいないか）
    eff_p_max: float          # 最も効率が高い作業者の Eff
    eff_p_gap: float          # eff_p_max − eff_p_min（作業者間の公平性ギャップ・小さいほど均等）
    eff_p_std: float          # 作業者間 Eff の標準偏差
    wait_p_gap: float         # 作業者間 待ちの 最大−最小 [s]
    wait_p_std: float         # 作業者間 待ちの標準偏差 [s]
    # スループット・空間効率（sim_rt の主眼＝移動が出る）。
    throughput_kg_h: float    # 収穫スループット = delivered_kg / makespan_h [kg/h]
    picker_travel_per_crate_m: float   # 箱あたり作業者移動 = picker_travel_m / total_crates [m/箱]
    robot_travel_per_crate_m: float    # 交換あたりロボ移動 = robot_travel_m / n_exchanges [m/件]（配車の遠回り）
    eff_p_median: float       # 作業者間 Eff の中央値（min/max を補完・外れ値に頑健）
    # ロボ別の稼働分布（R>1 の公平性）。per-robot busy_total_s / makespan。
    util_r_min: float         # 最も遊んでいるロボの稼働率
    util_r_max: float         # 最も酷使されているロボの稼働率
    util_r_gap: float         # util_r_max − util_r_min（ロボ間の負荷の偏り）
    # 待ちの最悪値/裾（待ちイベント毎＝平均が隠す最悪ケース）。
    max_wait_s: float         # 1回の待ちの最長 [s]
    p95_wait_s: float         # 待ちイベントの 95 パーセンタイル [s]
    median_wait_s: float      # 待ちイベントの中央値 [s]（典型値・裾に頑健。mean との差＝裾の重さ）
    # 給仕公平（割当量に不変・遊休除外）と割当偏り（構造）。fairness_aggregates から（doc28）。
    active_eff_min: float      # 最も冷遇された作業者の active_eff（遊休除外効率）
    active_eff_max: float      # 最も厚遇された作業者の active_eff
    active_eff_gap: float      # active_eff_max − active_eff_min（給仕公平の主軸・割当端数に不変）
    active_eff_cv: float       # 作業者間 active_eff の変動係数（外れ値頑健）
    burden_pc_gap: float       # s/crate 給仕負担(待ち+自己運搬)/箱 の max−min
    burden_pc_worst: float     # s/crate 最冷遇作業者の給仕負担
    crates_gap: float          # [-]  割当偏り＝箱数 (max−min)/mean（端数畝・A）
    n_tours: int               # [回] 全ロボットが拠点で降ろした回数の合計（cea02。κ=1 では n_exchanges に一致）
    # cea03: 巡回ごとの箱数と、空きを残した交換の後の行き先（全ロボットの合計）
    n_tours_1: int             # [回] 1 箱で降ろした巡回
    n_tours_2: int             # [回] 2 箱で降ろした巡回
    n_tours_3p: int            # [回] 3 箱以上で降ろした巡回
    n_next_full: int           # [回] 空きを残した交換の後、満杯で待つ人へ向かった
    n_next_early: int          # [回] 同じく、満杯前の人（出る期限が来た人）へ向かった
    n_next_depot: int          # [回] 同じく、回る相手が無く拠点へ向かった（cea15 F11: 途中で呼び戻された分は、相手の方に数え直す）
    waiting_at_next: float     # [人] 上の 3 つを数えた時に満杯で待っていた人数の平均（数えた回数が 0 なら 0）
    due_at_next: float         # [人] 同じ時に、出る期限が来ていた満杯前の人数の平均（予測型の配車だけ。ほかは 0）。cea15 early: path では、ロボットが向かっている人・この tick に出した人・ロボットが残っておらず出せないが拠点から出ても間に合わない人
    # cea07: 置き運用（畝に置いた箱）。置き運用でない方式では、harvest_end_s 以外は 0
    n_ground: int              # [件] 畝に置いた箱
    dwell_mean_s: float        # [s]  置かれてから拠点に着くまでの時間の平均（拠点に着いた箱。無ければ 0）
    dwell_p95_s: float         # [s]  同じく 95 パーセンタイル
    dwell_max_s: float         # [s]  同じく最長
    ground_mean_s: float       # [s]  置かれてからロボットが積み始めるまで（畝に置かれていた時間）の平均
    ground_peak: int           # [箱] 畝に置かれて、積まれるのを待っている箱が、同時にあった数の最大
    out_peak: int              # [箱] 置かれてから拠点に着くまでの箱（畝の上と荷台の上）が、同時にあった数の最大
    harvest_end_s: float       # [s]  全員が収穫を終えた時刻 = makespan_s − いちばん短い手すき（どの方式でも出る）
    # cea10: 拠点を動かす（隅に固定の世界では、下の 5 つは 0）
    depot_moves: int           # [回] 拠点を動かした回数（初めに置くのは数えない）
    depot_move_m: float        # [m]  拠点を動かした距離の合計
    depot_push_s: float        # [s]  作業者が拠点を動かすのに使った時間の合計（拠点まで歩く・そばで待つ・押す・戻る。全員の和）
    depot_robot_block_s: float   # [s]  閉じた拠点の前で、ロボットが積んだまま待った時間の合計
    depot_picker_block_s: float  # [s]  同じく、自分で運んできた作業者が待った時間の合計（自己運搬の時間にも入っている）
    # cea15 記録（15-2）。動きは変えない。内訳の合計は、上の合計の列と一致する
    picker_walk_free_m: float    # [m]  作業者が空身で歩いた距離（摘む間・畝の変わり目・拠点を動かす歩き）= picker_travel_m − 下の 2 つ
    picker_walk_carry_m: float   # [m]  箱を持って拠点へ歩いた距離（自分で運ぶ行き）
    picker_walk_return_m: float  # [m]  拠点から空身で戻った距離（自分で運ぶ帰り）
    carry_out_per_picker_s: float   # [s]  作業者あたり、自分で運ぶ行き（箱を持って歩く。閉じた拠点の前で待つ秒を含む）。下と足すと carry_per_picker_s
    carry_back_per_picker_s: float  # [s]  作業者あたり、自分で運ぶ帰り（拠点で降ろす秒 ＋ 空身で戻る）
    handed_kg: float             # [kg] 作業者がロボットの荷台に載せた箱の重さ（交換・追従）。下の 2 つと足すと delivered_kg
    dropped_kg: float            # [kg] 作業者が畝に置いた箱の重さ（置き運用）
    self_kg: float               # [kg] 作業者が自分で拠点へ運んだ箱の重さ
    self_kg_m: float             # [kg·m] 自分で運んだ 重さ × 距離 の合計
    picker_travel_p_max_m: float # [m]  いちばん歩いた作業者の距離
    self_kg_m_p_max: float       # [kg·m] 自分で運んだ 重さ × 距離 が、いちばん大きい作業者の値
    wait_robot_s: float          # [s]  ロボットに載せた箱の待ちの合計
    wait_self_s: float           # [s]  待ってから自分で運ぶに切り替えた箱の、切り替えるまでの待ちの合計
    n_self_waited: int           # [件] 待ってから自分で運ぶに切り替えた箱の数（n_self の内訳）
    wait_end_s: float            # [s]  最後の端数の箱（空いた単位も手伝う相手も無くなって出した箱）の待ちの合計。wait_robot_s + wait_self_s の内数
    n_wait_end: int              # [件] そのうち、待ちが 0 より長かった箱の数
    n_self_trips: int            # [回] 作業者が自分で拠点へ運んだ回数（cea15 F18。2 箱を運んだ 1 往復は 1 回。n_self は箱の数）
    robot_travel_empty_m: float  # [m]  ロボットが空で走った距離。下と足すと robot_travel_m
    robot_travel_loaded_m: float # [m]  ロボットが箱を積んで走った距離
    robot_wait_empty_s: float    # [s]  ロボットが空で、相手（見込んだ場所）のそばで満杯を待った時間（稼働の内訳）
    robot_wait_loaded_s: float   # [s]  ロボットが箱を積んだまま、同じく待った時間（稼働の内訳）
    n_tours_3: int               # [回] 3 箱で降ろした巡回。下の 3 つと足すと n_tours_3p
    n_tours_4: int               # [回] 4 箱で降ろした巡回
    n_tours_5: int               # [回] 5 箱で降ろした巡回
    n_tours_6p: int              # [回] 6 箱以上で降ろした巡回
    n_tours_full: int            # [回] 満載（積載と同じ箱数）で降ろした巡回
    n_recalled: int              # [回] 荷台に空きを残して拠点へ向かう途中で、次の相手・箱へ呼び戻した回数（15-1 の①）
    n_second: int                # [回] cea15 F19: 2 台めとして出した回数（最後の端数の箱のため。second_robot が偽なら 0）
    robot_wait_second_s: float   # [s]  cea15 F19: 2 台めの役の間だけ、ロボットが相手（見込んだ場所）のそばで待った時間（robot_wait_empty_s・robot_wait_loaded_s の内訳）。1 台めに替わった後の待ちは入らない
    aisle_wait_after_second_s: float   # [s]  cea15 F20: 2 台めから 1 台めになった台が、その用の間に、通路の入口で待った時間（aisle_wait_s の内訳。混雑の世界）
    full_out_peak: int           # [箱] 満杯になってから拠点に着くまでの箱（手元・畝・荷台）が、同時にあった数の最大
    # cea16-2: 遠隔操作（1 人 1 台では、op_drive_s・n_op_switch・op_wait_s は 0、n_operators は台数、util_less_op は util と同じ）
    n_operators: int             # [人] 操作する人の数（1 人 1 台は台数、1 人 2 台は台数 ÷ 2）
    operator_h: float            # [人時] 操作する人の拘束時間 = n_operators × makespan_s ÷ 3600
    op_drive_s: float            # [s]  1 人 2 台で、操作する人が台を走らせた秒の合計
    n_op_switch: int             # [回] 1 人 2 台で、走らせる台を替えた回数の合計
    op_wait_s: float             # [s]  1 人 2 台で、台が人を待った秒の合計（稼働 util の内訳）
    util_less_op: float          # [-]  稼働率から、人を待った秒を引いた値（台ごとの (稼働秒 − 人を待った秒) ÷ 全体時間 の平均）
    # cea12: 終盤の手伝い（手伝いなしでは、下の 3 つは 0）
    n_help: int                # [回] 手伝いに入った回数（全員の和）
    help_kg: float             # [kg] 単位を取った人から、手伝う人へ移った質量の合計（同じ房は 1 度だけ数える）
    help_walk_m: float         # [m]  手伝う相手の残りの末尾まで歩いた道のりの合計（決めた時の位置からの道のり）
    # cea15 F9: すれ違いと混雑（混雑なしの世界では、下の 27 列は 0）。数えるのは sim_rt.traffic
    vehicle_width_m: float          # [m]  機体の全幅
    vehicle_length_m: float         # [m]  機体の全長
    one_lane: int                   # [0/1] すれ違えない世界か
    aisle_wait_s: float             # [s]  台が、通路の入口で待った時間の合計
    n_aisle_waits: int              # [回] 同じく回数
    person_wait_s: float            # [s]  台が、人・箱のために待った時間の合計
    n_person_waits: int             # [回] 同じく回数
    vehicle_wait_s: float           # [s]  台が、ほかの台と並べずに待った時間の合計
    n_vehicle_waits: int            # [回] 同じく回数
    depot_wait_s: float             # [s]  台が、拠点で降ろす場所が空くのを待った時間の合計
    n_depot_waits: int              # [回] 同じく回数
    n_yield: int                    # [回] 人が乗り物をよけた回数
    yield_per_picker_s: float       # [s]  作業者あたり、よけて手を止めた時間
    person_block_per_picker_s: float# [s]  作業者あたり、乗り物の横・行く手の手前で待った時間
    n_person_blocks: int            # [回] 同じく回数
    n_step_back: int                # [回] 人が道を空けた回数
    make_way_per_picker_s: float    # [s]  作業者あたり、道を空けて失った時間（歩く・待つ・戻る）
    n_forced: int                   # [人] 0.5 m 取れずに横を通った人の数（確かめ用。0 のはず）
    n_forced_crate: int             # [箱] 同じく箱の数（0 のはず）
    n_detour: int                   # [回] 遠回り
    n_retreat: int                  # [回] 途中でふさがれて引き返した
    n_retreat_served: int           # [回] 用を済ませた後、来た側へ出た
    n_drop_shift: int               # [回] 箱をずらして置いた
    drop_shift_m: float             # [m]  ずらした距離の合計
    n_drop_nowhere: int             # [回] 置ける所が通路に無く、今の位置に置いた（0 のはず）
    max_in_segment: int             # [台] 同じ通路にいた台数の最大
    stalled: int                    # [0/1] 詰まりで打ち切ったか
    # cea18: 手押し運搬車（手押し運搬車でなければ、下の 5 つは 0）
    cart_trips: int            # [回] 運搬車が拠点へ往復した回数（全部の運搬車の和。最後の片道も 1 回）
    cart_crates: int           # [箱] 運搬車が拠点で降ろした箱の数（total_crates と同じ値）
    cart_trip_wait_s: float    # [人・s] 組の人が、運搬車の往復を待った時間の合計（待ちの内訳）
    cart_sync_wait_s: float    # [人・s] 組の人が、組がそろうのを待った時間の合計（待ちの内訳）
    cart_gap_max_m: float      # [m]  摘んでいる人と、押す人の距離の最大
    # cea21: 通れない所（通れない所の無い世界では、下の 6 つは 0）
    n_step_out: int            # [回] 箱を渡す場所まで運んだ回数（全員の和）
    step_out_m: float          # [m]  箱を持って渡す場所へ歩いた距離の合計（picker_travel_m の内訳。picker_walk_free_m に入れない）
    step_back_m: float         # [m]  渡す場所から空身で元の場所へ戻った距離の合計（同上）
    step_out_per_picker_s: float   # [s]  作業者あたり、箱を持って渡す場所へ歩いた時間
    step_back_per_picker_s: float  # [s]  作業者あたり、渡す場所から元の場所へ戻った時間
    shut_kg_share: float       # [-]  ロボットが入れない区間にある房の質量の割合（圃場の作りで決まる。収穫単位を持たない世界は 0）
    aside_m: float             # [m]  cea21 F21: 行き止まりのある通路で、人が頼まれてよけて歩いた道のりの合計（無い世界は 0）
    aside_max_m: float         # [m]  同じく、1 回のよけの最大（上限は付けない。ユーザー 2026-12-25）


def _disp(vals: list[float]) -> tuple[float, float, float, float]:
    """分布の (最小, 最大, ギャップ=最大−最小, 母標準偏差)。要素0/1 でも安全（1要素は std=0）。"""
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    lo, hi = min(vals), max(vals)
    return lo, hi, hi - lo, (pstdev(vals) if len(vals) > 1 else 0.0)


def _cv(vals: list[float]) -> float:
    """変動係数＝母標準偏差/平均。空・平均0・1要素は0（0除算回避）。max−min の外れ値感度を補う。"""
    if len(vals) < 2:
        return 0.0
    m = fmean(vals)
    return pstdev(vals) / m if m > 0 else 0.0


def _percentile(vals: list[float], q: float) -> float:
    """q 分位（0..1）。ソート＋線形補間。空なら 0・1要素ならその値。"""
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = q * (len(s) - 1)
    lo = int(idx)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (idx - lo)


def _peak_overlap(spans: list[tuple[float, float]]) -> int:
    """区間 [始まり, 終わり) が同時に重なる数の最大（cea07）。同じ時刻では、終わる方を先に数える。空なら 0。"""
    events = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans])   # 同じ時刻は −1 が先に並ぶ
    peak = cur = 0
    for _t, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


# ===== per-entity 成績（最終 World を読むだけ・per-entity 指標の定義の単一ソース）=====

def shut_kg_share(w: World) -> float:
    """ロボットが入れない区間にある房の質量 ÷ 全部の房の質量（cea21）。収穫単位を持たない世界・房の無い世界は 0。

    入れない区間は geometry.reachable（乗り物の道）で見る。圃場の作りで決まる値で、動きは読まない。
    """
    if w.board is None:
        return 0.0
    vp, H = w.vehicle_pitch, w.field.H
    total = shut = 0.0
    for u in w.board.units:
        for b in u.bunches:
            total += b.mass
            if not geometry.reachable((b.x, b.y), H, vp):
                shut += b.mass
    return shut / total if total > 0.0 else 0.0


@dataclass(frozen=True)
class PickerStat:
    """作業者ひとりの成績。相→分類の写像をプロパティで持つ（文字列辞書を持たない）。"""

    pid: int
    phase_s: dict[P, float]     # 相ごと時間（PickerRT.phase_s のスナップショット）
    waits: tuple[float, ...]    # 完了した待ちイベント毎の長さ [s]（裾＝max/p95 の素）
    travel_m: float
    crates: int
    carried_kg: float
    makespan_s: float

    def _s(self, k: P) -> float:                      # 部分辞書でも安全（fixture の footgun を断つ）
        return self.phase_s.get(k, 0.0)

    @property
    def harvest_s(self) -> float: return self._s(P.PICKING)
    @property
    def wait_s(self) -> float: return self._s(P.WAITING)
    @property
    def move_s(self) -> float: return self._s(P.MOVING)
    @property
    def carry_s(self) -> float:                       # 自己運搬（往路＋復路）
        return self._s(P.SELF_TO_DEPOT) + self._s(P.SELF_RETURN)
    @property
    def idle_s(self) -> float: return self._s(P.DONE)   # 担当を終えて手が空いた時間
    @property
    def break_s(self) -> float: return self._s(P.BREAK)   # 固定休憩の合計 [s]（breaks OFF なら 0・doc04 付録A）
    @property
    def exchange_s(self) -> float: return self._s(P.EXCHANGING)   # ロボ交換ハンドシェイクの合計 [s]（Peng e_i・doc05）
    @property
    def push_s(self) -> float: return self._s(P.DEPOT_PUSH)   # 拠点を動かすのに使った時間 [s]（cea10。隅に固定なら 0）
    @property
    def yield_s(self) -> float: return self._s(P.YIELD)   # 乗り物をよけた・待った・道を空けた時間 [s]（cea15 F9）

    @property
    def active_s(self) -> float: return self.makespan_s - self.idle_s   # 働いていた時間（遊休を除く）
    @property
    def active_eff(self) -> float:                    # 働いている間だけの収穫効率（ロボ待ちは勘定・遊休は除外）
        return self.harvest_s / self.active_s if self.active_s > 0 else 0.0
    @property
    def eff(self) -> float:                           # 最後まで（遊休も含む）測った効率＝metrics.eff の per-picker 定義
        return self.harvest_s / self.makespan_s if self.makespan_s > 0 else 0.0

    @property
    def burden_pc(self) -> float:                     # 箱1つあたりの給仕負担＝(ロボ待ち＋自己運搬)/箱数 [s/crate]
        return (self.wait_s + self.carry_s) / self.crates if self.crates > 0 else 0.0   # 箱0はガード（self_transport のロボ無関与・空担当）


@dataclass(frozen=True)
class RobotStat:
    """ロボ一台の成績。"""

    rid: int
    busy_s: float
    travel_empty_m: float
    travel_loaded_m: float
    n_served: int
    makespan_s: float

    @property
    def travel_m(self) -> float: return self.travel_empty_m + self.travel_loaded_m
    @property
    def util(self) -> float:                          # 稼働率＝稼働秒/全体時間
        return self.busy_s / self.makespan_s if self.makespan_s > 0 else 0.0
    @property
    def deadhead(self) -> float:                      # 空走率＝空車移動/全移動（配車の遠回り）
        return self.travel_empty_m / self.travel_m if self.travel_m > 0 else 0.0


def picker_stats(w: World, makespan_s: float) -> list[PickerStat]:
    return [
        PickerStat(pid=i, phase_s=dict(p.phase_s), waits=tuple(p.waits), travel_m=p.travel_m,
                   crates=p.crates, carried_kg=p.carried_kg, makespan_s=makespan_s)
        for i, p in enumerate(w.pickers)
    ]


def robot_stats(w: World, makespan_s: float) -> list[RobotStat]:
    return [
        RobotStat(rid=i, busy_s=r.busy_total_s, travel_empty_m=r.travel_empty_m,
                  travel_loaded_m=r.travel_loaded_m, n_served=r.n_served, makespan_s=makespan_s)
        for i, r in enumerate(w.robots)
    ]


# ===== 公平性集計（給仕公平 active_eff/burden_pc と割当偏り crates_gap を分離・doc28）=====

@dataclass(frozen=True)
class FairnessAgg:
    """給仕公平(active_eff・burden_pc)と割当偏り(crates_gap)の集計。per-picker から純導出（doc28）。"""

    active_eff_min: float
    active_eff_max: float
    active_eff_gap: float     # 主軸：active_eff の max−min（割当量に不変＝給仕公平）
    active_eff_cv: float
    burden_pc_gap: float      # s/crate：給仕負担(待ち+自己運搬)/箱 の max−min
    burden_pc_worst: float    # s/crate：最冷遇 picker の負担
    crates_gap: float         # [-]：割当偏り＝箱数 (max−min)/mean（端数畝＝A）


def fairness_aggregates(ps: list[PickerStat]) -> FairnessAgg:
    """作業者成績から公平性を導く。割当量に不変な active_eff を主軸に、割当偏り crates_gap を分離。

    aggregate ≡ Σ/分布 per-entity（doc25）に従い PickerStat の定義（active_eff/burden_pc/crates）だけを使う。
    """
    active = [p.active_eff for p in ps]
    burden = [p.burden_pc for p in ps]
    crates = [float(p.crates) for p in ps]
    ae_min, ae_max, ae_gap, _ = _disp(active)                  # 既存 _disp を再利用（重複しない）
    crates_mean = fmean(crates) if crates else 0.0
    return FairnessAgg(
        active_eff_min=ae_min, active_eff_max=ae_max, active_eff_gap=ae_gap,
        active_eff_cv=_cv(active),
        burden_pc_gap=_disp(burden)[2],                       # [2]=gap=max−min
        burden_pc_worst=max(burden) if burden else 0.0,
        crates_gap=(_disp(crates)[2] / crates_mean) if crates_mean > 0 else 0.0,
    )


# ===== scenario 集計（個別成績の純下流＝Σ/平均で導く）=====

def metrics(w: World, clock: Clock, events: Sequence[CrateEvent] | None = None,
            breaks: BreaksParamsPort | None = None) -> Metrics:
    # makespan(work)＝実休憩を除いた作業時間（doc06/02 §12）。実休憩は代表(=最も休んだ=最終稼働)picker の phase_s[BREAK]。
    #   OFF は全 picker BREAK=0＝rest=0＝clock.t＝byte 一致。バックログ効果は待ち(work-time)に残る＝無休憩とは一致しない(u>0)。
    rest = max((p.phase_s.get(P.BREAK, 0.0) for p in w.pickers), default=0.0)
    t = clock.t - rest
    ps = picker_stats(w, t)              # picker/eff は work-time（休憩を除く）
    rs = robot_stats(w, clock.t)         # ロボは休憩しない＝可用時間は wall(clock.t)＝util 分母（§12「分けて検討」）
    n = len(ps)
    n_exch = sum(r.n_served for r in rs)
    total = sum(p.crates for p in ps)
    wait = sum(p.wait_s for p in ps)
    move = sum(p.move_s for p in ps)
    carry = sum(p.carry_s for p in ps)
    idle = sum(p.idle_s for p in ps)
    brk = sum(p.break_s for p in ps)                                     # 固定休憩の合計（breaks OFF なら 0・doc04 付録A）
    exch = sum(p.exchange_s for p in ps)                                 # ロボ交換ハンドシェイク合計（Peng e_i・doc05）
    ca = aggregate_crates(events or ())                                  # 箱効率 4 集計（events 無し＝viz-only 経路は全 0・doc05）
    t_star = t - max((p.idle_s for p in ps), default=0.0)               # 最初の 1 人が終える時刻（全員稼働区間 [0,t*] の右端）
    delivered = sum(p.carried_kg for p in ps)
    pt = sum(p.travel_m for p in ps)
    rt = sum(r.travel_m for r in rs)
    effs_p = [p.eff for p in ps]
    util_r = [r.util for r in rs]
    e_min, e_max, e_gap, e_std = _disp(effs_p)
    _, _, w_gap, w_std = _disp([p.wait_s for p in ps])
    ur_min, ur_max, ur_gap, _ = _disp(util_r)
    wait_events = [e for p in ps for e in p.waits]                       # 裾は stats.waits から（World へ触らない）
    fa = fairness_aggregates(ps)                                         # 給仕公平・割当偏り（doc28）
    mh = t / 3600.0
    n_next = sum(r.n_next_full + r.n_next_early + r.n_next_depot for r in w.robots)   # cea03
    dwell = [t_depot - t_put for _cid, t_put, _t_load, t_depot in w.crate_log]        # cea07: 畝の箱の滞留
    on_ground = [t_load - t_put for _cid, t_put, t_load, _t_depot in w.crate_log]     # cea07
    run = w.depot_run                                                                 # cea10: 拠点の移動の状態（隅に固定なら None）
    ts = traffic.stats(w) if w.traffic is not None else None   # cea15 F9: 混雑の記録（混雑なしは None）
    return Metrics(
        eff=ca.eff_box,                                                 # ★箱効率（Peng Eq.14・idle 不在）。旧値は eff_span_macro へ
        eff_pooled=ca.eff_pooled,
        eff_macro=ca.eff_macro,
        eff_median=ca.eff_median,
        n_crates_eff=ca.n_crates,
        eff_span_macro=fmean(effs_p) if effs_p else 0.0,               # 旧 eff（作業者 macro・makespan 基準・idle 込み）
        wait_s=wait,
        delivered_kg=delivered,
        makespan_s=t,
        picker_travel_m=pt,
        robot_travel_m=rt,
        total_crates=total,
        n_exchanges=n_exch,
        n_self=total - n_exch,                                          # 残差＝自己運搬（計上点を一本化）
        util=fmean(util_r) if util_r else 0.0,
        mean_wait_s=(wait / total) if total else 0.0,
        wait_per_picker_s=(wait / n) if n else 0.0,
        move_per_picker_s=(move / n) if n else 0.0,
        carry_per_picker_s=(carry / n) if n else 0.0,
        idle_per_picker_s=(idle / n) if n else 0.0,
        break_per_picker_s=(brk / n) if n else 0.0,
        exchange_per_picker_s=(exch / n) if n else 0.0,
        makespan_min=t / 60.0,
        t_star_s=t_star,
        active_frac=(t_star / t) if t > 0 else 0.0,
        eff_p_min=e_min, eff_p_max=e_max, eff_p_gap=e_gap, eff_p_std=e_std,
        wait_p_gap=w_gap, wait_p_std=w_std,
        throughput_kg_h=(delivered / mh) if mh > 0 else 0.0,
        picker_travel_per_crate_m=(pt / total) if total else 0.0,
        robot_travel_per_crate_m=(rt / n_exch) if n_exch else 0.0,
        eff_p_median=median(effs_p) if effs_p else 0.0,
        util_r_min=ur_min, util_r_max=ur_max, util_r_gap=ur_gap,
        max_wait_s=max(wait_events) if wait_events else 0.0,
        p95_wait_s=_percentile(wait_events, 0.95),
        median_wait_s=median(wait_events) if wait_events else 0.0,   # 典型待ち（max/p95 と同じ wait_events から・空なら 0.0）
        active_eff_min=fa.active_eff_min, active_eff_max=fa.active_eff_max,
        active_eff_gap=fa.active_eff_gap, active_eff_cv=fa.active_eff_cv,
        burden_pc_gap=fa.burden_pc_gap, burden_pc_worst=fa.burden_pc_worst,
        crates_gap=fa.crates_gap,
        n_tours=sum(r.n_tours for r in w.robots),                       # cea02
        n_tours_1=sum(r.n_tours_1 for r in w.robots),                   # cea03（以下 8 つ）
        n_tours_2=sum(r.n_tours_2 for r in w.robots),
        n_tours_3p=sum(r.n_tours_3p for r in w.robots),
        n_next_full=sum(r.n_next_full for r in w.robots),
        n_next_early=sum(r.n_next_early for r in w.robots),
        n_next_depot=sum(r.n_next_depot for r in w.robots),
        waiting_at_next=(sum(r.wait_seen for r in w.robots) / n_next) if n_next else 0.0,
        due_at_next=(sum(r.due_seen for r in w.robots) / n_next) if n_next else 0.0,
        # cea15 記録（15-2）
        picker_walk_free_m=(pt - sum(p.carry_m for p in w.pickers) - sum(p.return_m for p in w.pickers)
                            - sum(p.step_out_m for p in w.pickers) - sum(p.step_back_m for p in w.pickers)),   # cea21: 段差との往復も引く
        picker_walk_carry_m=sum(p.carry_m for p in w.pickers),
        picker_walk_return_m=sum(p.return_m for p in w.pickers),
        carry_out_per_picker_s=(sum(p.phase_s.get(P.SELF_TO_DEPOT, 0.0) for p in ps) / n) if n else 0.0,
        carry_back_per_picker_s=(sum(p.phase_s.get(P.SELF_RETURN, 0.0) for p in ps) / n) if n else 0.0,
        handed_kg=sum(p.handed_kg for p in w.pickers),
        dropped_kg=sum(p.dropped_kg for p in w.pickers),
        self_kg=sum(p.self_kg for p in w.pickers),
        self_kg_m=sum(p.self_kg_m for p in w.pickers),
        picker_travel_p_max_m=max((p.travel_m for p in ps), default=0.0),
        self_kg_m_p_max=max((p.self_kg_m for p in w.pickers), default=0.0),
        wait_robot_s=sum(p.wait_robot_s for p in w.pickers),
        wait_self_s=sum(p.wait_self_s for p in w.pickers),
        n_self_waited=sum(p.n_self_waited for p in w.pickers),
        wait_end_s=sum(p.waits[i] for p in w.pickers for i in p.end_wait_ids if i < len(p.waits)),
        n_wait_end=sum(1 for p in w.pickers for i in p.end_wait_ids if i < len(p.waits) and p.waits[i] > 1e-9),
        n_self_trips=sum(p.self_trips for p in w.pickers),
        robot_travel_empty_m=sum(r.travel_empty_m for r in rs),
        robot_travel_loaded_m=sum(r.travel_loaded_m for r in rs),
        robot_wait_empty_s=sum(r.wait_empty_s for r in w.robots),
        robot_wait_loaded_s=sum(r.wait_loaded_s for r in w.robots),
        n_tours_3=sum(r.n_tours_3 for r in w.robots),
        n_tours_4=sum(r.n_tours_4 for r in w.robots),
        n_tours_5=sum(r.n_tours_5 for r in w.robots),
        n_tours_6p=sum(r.n_tours_6p for r in w.robots),
        n_tours_full=sum(r.n_tours_full for r in w.robots),
        n_recalled=sum(r.n_recalled for r in w.robots),
        n_second=sum(r.n_second for r in w.robots),                     # cea15 F19
        robot_wait_second_s=sum(r.wait_second_s for r in w.robots),     # cea15 F19
        aisle_wait_after_second_s=sum(r.aisle_wait_after_second_s for r in w.robots),   # cea15 F20
        full_out_peak=w.full_out_peak,
        n_operators=len(w.operators) if w.operators else len(w.robots),   # cea16-2（以下 6 つ）
        operator_h=(len(w.operators) if w.operators else len(w.robots)) * t / 3600.0,
        op_drive_s=sum(o.drive_s for o in w.operators),
        n_op_switch=sum(o.n_switch for o in w.operators),
        op_wait_s=sum(r.op_wait_s for r in w.robots),
        util_less_op=(fmean([(r.busy_total_s - r.op_wait_s) / clock.t for r in w.robots])
                      if w.robots and clock.t > 0 else 0.0),
        n_ground=w.n_dropped,                                           # cea07（以下 8 つ）
        dwell_mean_s=fmean(dwell) if dwell else 0.0,
        dwell_p95_s=_percentile(dwell, 0.95),
        dwell_max_s=max(dwell) if dwell else 0.0,
        ground_mean_s=fmean(on_ground) if on_ground else 0.0,
        ground_peak=_peak_overlap([(t_put, t_load) for _cid, t_put, t_load, _t_depot in w.crate_log]),
        out_peak=_peak_overlap([(t_put, t_depot) for _cid, t_put, _t_load, t_depot in w.crate_log]),
        harvest_end_s=t - min((p.idle_s for p in ps), default=0.0),
        depot_moves=run.n_moves if run is not None else 0,              # cea10（以下 5 つ）
        depot_move_m=run.moved_m if run is not None else 0.0,
        depot_push_s=sum(p.push_s for p in ps),
        depot_robot_block_s=run.robot_block_s if run is not None else 0.0,
        depot_picker_block_s=run.picker_block_s if run is not None else 0.0,
        n_help=len(w.help_log),                                         # cea12（以下 3 つ）
        help_kg=sum(e.kg for e in w.help_log if e.from_owner),
        help_walk_m=sum(e.walk_m for e in w.help_log),
        n_step_out=sum(p.n_step_out for p in w.pickers),                # cea21（以下 6 つ）
        step_out_m=sum(p.step_out_m for p in w.pickers),
        step_back_m=sum(p.step_back_m for p in w.pickers),
        step_out_per_picker_s=(sum(p.phase_s.get(P.STEP_OUT, 0.0) for p in ps) / n) if n else 0.0,
        step_back_per_picker_s=(sum(p.phase_s.get(P.STEP_BACK, 0.0) for p in ps) / n) if n else 0.0,
        shut_kg_share=shut_kg_share(w),
        # cea15 F9: 混雑の本体の、試行の記録（混雑なしの世界は、どれも 0）
        vehicle_width_m=ts.vehicle_width_m if ts is not None else 0.0,
        vehicle_length_m=ts.vehicle_length_m if ts is not None else 0.0,
        one_lane=int(ts.one_lane) if ts is not None else 0,
        aisle_wait_s=ts.aisle_wait_s if ts is not None else 0.0,
        n_aisle_waits=ts.n_aisle_waits if ts is not None else 0,
        person_wait_s=ts.person_wait_s if ts is not None else 0.0,
        n_person_waits=ts.n_person_waits if ts is not None else 0,
        vehicle_wait_s=ts.vehicle_wait_s if ts is not None else 0.0,
        n_vehicle_waits=ts.n_vehicle_waits if ts is not None else 0,
        depot_wait_s=ts.depot_wait_s if ts is not None else 0.0,
        n_depot_waits=ts.n_depot_waits if ts is not None else 0,
        n_yield=ts.n_yield if ts is not None else 0,
        yield_per_picker_s=ts.yield_per_picker_s if ts is not None else 0.0,
        person_block_per_picker_s=ts.person_block_per_picker_s if ts is not None else 0.0,
        n_person_blocks=ts.n_person_blocks if ts is not None else 0,
        n_step_back=ts.n_step_back if ts is not None else 0,
        make_way_per_picker_s=ts.make_way_per_picker_s if ts is not None else 0.0,
        n_forced=ts.n_forced if ts is not None else 0,
        n_forced_crate=ts.n_forced_crate if ts is not None else 0,
        n_detour=ts.n_detour if ts is not None else 0,
        n_retreat=ts.n_retreat if ts is not None else 0,
        n_retreat_served=ts.n_retreat_served if ts is not None else 0,
        n_drop_shift=ts.n_drop_shift if ts is not None else 0,
        drop_shift_m=ts.drop_shift_m if ts is not None else 0.0,
        n_drop_nowhere=ts.n_drop_nowhere if ts is not None else 0,
        max_in_segment=ts.max_in_segment if ts is not None else 0,
        stalled=int(ts.stalled) if ts is not None else 0,
        aside_m=w.traffic.aside_m if w.traffic is not None else 0.0,    # cea21 F21 (r13): TrafficState から直に
        aside_max_m=w.traffic.aside_max_m if w.traffic is not None else 0.0,
        cart_trips=sum(c.n_trips for c in w.carts),                     # cea18（以下 5 つ）
        cart_crates=sum(c.n_crates for c in w.carts),
        cart_trip_wait_s=sum(c.trip_wait_s for c in w.carts),
        cart_sync_wait_s=sum(c.sync_wait_s for c in w.carts),
        cart_gap_max_m=max((c.gap_max_m for c in w.carts), default=0.0),
    )
