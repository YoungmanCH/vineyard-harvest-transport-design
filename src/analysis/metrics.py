"""1 実行（条件 × 方式）分の指標計算。責務は「メトリクス」だけ。

設計方針（§3 指標設計）: **情報を早すぎる平均化で捨てない**。Recorder が箱(crate)別・ロボ別の
生データ（records.RunRecord）を貯め、本モジュールがそこから Eff（箱平均・Peng Eq.14）・分布統計・
ピッカー集計・ロボ指標を**下流で導出**する。`Metrics` は計算済みの値そのもの（report.yaml の
measured 集合に一致する frozen dataclass）。生レコードは持たず、`from_record` が値を組み立てる。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from statistics import mean, pstdev, median

from ..sim.records import CrateRow, RunRecord


def nearest_rank(values: list[float], q: float) -> float:
    """最近接順位パーセンタイル（q∈[0,1]・順位 = ⌈q·N⌉）。空なら 0.0。

    最悪側の外れ値を除いた「実質的な値」を見るための分位（線形補間でなく既存データ点を返す素朴版）。
    待ちの p95/p99（下記 from_record）と figures の IQR 帯が共有する分位の単一実装。
    """
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, ceil(q * len(s)) - 1))
    return s[k]


def _eff(harvest: float, wait: float, exchange: float, self_carry: float = 0.0) -> float:
    """1 箱の収穫効率 = 生産的時間 / 総拘束時間（harvest>0）。

    非生産時間は、ロボ回収なら wait+exchange、作業者の自己運搬(reject/self_transport)なら self_carry。
    """
    return harvest / (harvest + wait + exchange + self_carry)


def eff_per_crate(crates: list[CrateRow]) -> list[float]:
    """箱ごとの収穫効率分布。"""
    return [_eff(c.harvest, c.wait, c.exchange, c.self_carry) for c in crates]


def _picker_eff(crates: list[CrateRow]) -> dict[int, float]:
    """ピッカーごとの収穫効率（その人の全 crate を時間で集計）。"""
    agg: dict[int, list[float]] = {}
    for c in crates:
        agg.setdefault(c.picker_id, [0.0, 0.0])
        agg[c.picker_id][0] += c.harvest
        agg[c.picker_id][1] += c.harvest + c.wait + c.exchange + c.self_carry
    return {pid: (h / tot if tot > 0 else 0.0) for pid, (h, tot) in agg.items()}


def _picker_wait_mean(crates: list[CrateRow]) -> dict[int, float]:
    """ピッカーごとの平均待ち時間 [s]（その人の全 crate の待ちの平均）。"""
    agg: dict[int, list[float]] = {}
    for c in crates:
        agg.setdefault(c.picker_id, [0.0, 0])
        agg[c.picker_id][0] += c.wait
        agg[c.picker_id][1] += 1
    return {pid: (s / n if n else 0.0) for pid, (s, n) in agg.items()}


@dataclass(frozen=True)
class Metrics:
    """1 実行ぶんの計算済み指標（値の束）。フィールドは report.yaml の measured 集合に一致する。

    新しい指標を増やすときは「ここにフィールド追加 → from_record で算出 → report.yaml に宣言」の一筋（conformance テストが担保）。
    """
    # ---- 箱(crate)レベル ----
    Eff: float            # 主指標：箱(トレイ)平均（Peng Eq.14・N=トレイ数）
    Eff_std: float        # 箱分布：同一 eff_i 上の母標準偏差
    Eff_min: float
    Eff_max: float
    Eff_median: float
    Eff_picker: float     # 補助：作業者 macro（各人を等重み。Peng の主指標ではない）
    Eff_pooled: float     # 補助：micro（総収穫/総拘束＝時間重み）
    mean_wait: float      # s
    min_wait: float       # s
    max_wait: float       # s
    p95_wait: float       # s  待ちの95%点（最悪5%＝起動時競合などの外れ値を除いた実質最大）
    p99_wait: float       # s  待ちの99%点（最悪1%だけ除いた実質最大）
    total_crates: int     # 総箱数（全方式で不変・保存則の整合性チェック）
    n_exchanges: int      # 実際にロボが交換した箱数（自己運搬の箱は含まない）

    # ---- 合計（総量・規模インパクト）----
    total_harvest: float    # s  全箱の純収穫時間の合計（条件で一定・整合性チェック）
    total_wait: float       # s  全箱の待ち時間の合計（＝作業者が待ちで失った総時間）
    total_exchange: float   # s  全箱の交換時間の合計（条件で一定・整合性チェック）
    total_self_carry: float  # s 全箱の自己運搬時間の合計（reject/self_transport のみ非ゼロ）
    total_loss: float       # s  全箱の非生産時間の合計（待ち＋交換＋自己運搬）

    # ---- 非効率の分解（総拘束に占める割合・合計＝1−Eff_pooled）----
    wait_share: float       # 総待ち / 総拘束
    exchange_share: float   # 総交換 / 総拘束
    self_carry_share: float  # 総自己運搬 / 総拘束

    # ---- ピッカーレベル（作業者視点・公平性）----
    wait_per_picker: float  # s  ピッカー 1 人あたりの総待ち時間（総待ち ÷ N）
    eff_p_gap: float        # 公平性（速度交絡あり）：ピッカー間 Eff の max−min
    eff_p_std: float        # 公平性：ピッカー間 Eff の母標準偏差
    eff_p_min: float        # ピッカー間 Eff の最小（最も効率が低い人）
    eff_p_max: float        # ピッカー間 Eff の最大
    wait_p_gap: float       # s  公平性（配車起因）：ピッカー間 平均待ちの max−min
    wait_p_std: float       # s  ピッカー間 平均待ちの標準偏差（公平性・分布の広がり）

    # ---- ロボットレベル ----
    E_t: float              # 運搬効率＝積荷時間 / 全稼働時間
    util: float             # 稼働率＝稼働時間 / (台数 × makespan)
    total_dist: float       # m

    # ---- 全体 ----
    makespan_h: float       # h
    makespan_min: float     # min（表示用。秒/分の丸め一致のため専用フィールド）

    @classmethod
    def from_record(cls, rec: RunRecord) -> "Metrics":
        """生レコードから全指標を一度に算出する。式の単一ソース。"""
        crates, robots = rec.crates, rec.robots
        effs = eff_per_crate(crates)
        waits = [c.wait for c in crates]
        pe = list(_picker_eff(crates).values())            # ピッカー別 Eff
        pw = list(_picker_wait_mean(crates).values())      # ピッカー別 平均待ち
        busy = sum(r.busy for r in robots)
        loaded = sum(r.loaded for r in robots)
        total_wait = sum(waits)
        total_harvest = sum(c.harvest for c in crates)
        total_exchange = sum(c.exchange for c in crates)
        total_self_carry = sum(c.self_carry for c in crates)
        total_loss = total_wait + total_exchange + total_self_carry
        total_constrained = total_harvest + total_loss     # 総拘束時間（Eff_pooled / share の分母）

        # 台数は self.robots と一致（将来の脱落整合のため）
        denom_util = len(robots) * rec.makespan
        makespan_h = rec.makespan / 3600.0
        return cls(
            Eff=mean(effs) if effs else 0.0,
            Eff_std=pstdev(effs) if len(effs) > 1 else 0.0,
            Eff_min=min(effs) if effs else 0.0,
            Eff_max=max(effs) if effs else 0.0,
            Eff_median=median(effs) if effs else 0.0,
            Eff_picker=mean(pe) if pe else 0.0,
            Eff_pooled=total_harvest / total_constrained if total_constrained > 0 else 0.0,
            mean_wait=mean(waits) if waits else 0.0,
            min_wait=min(waits) if waits else 0.0,
            max_wait=max(waits) if waits else 0.0,
            p95_wait=nearest_rank(waits, 0.95),
            p99_wait=nearest_rank(waits, 0.99),
            total_crates=len(crates),
            n_exchanges=sum(1 for c in crates if c.exchange > 0),
            total_harvest=total_harvest,
            total_wait=total_wait,
            total_exchange=total_exchange,
            total_self_carry=total_self_carry,
            total_loss=total_loss,
            wait_share=total_wait / total_constrained if total_constrained > 0 else 0.0,
            exchange_share=total_exchange / total_constrained if total_constrained > 0 else 0.0,
            self_carry_share=total_self_carry /
            total_constrained if total_constrained > 0 else 0.0,
            wait_per_picker=total_wait / rec.N if rec.N > 0 else 0.0,
            eff_p_gap=(max(pe) - min(pe)) if pe else 0.0,
            eff_p_std=pstdev(pe) if len(pe) > 1 else 0.0,
            eff_p_min=min(pe) if pe else 0.0,
            eff_p_max=max(pe) if pe else 0.0,
            wait_p_gap=(max(pw) - min(pw)) if pw else 0.0,
            wait_p_std=pstdev(pw) if len(pw) > 1 else 0.0,
            E_t=loaded / busy if busy > 0 else 0.0,
            util=busy / denom_util if denom_util > 0 else 0.0,
            total_dist=sum(r.distance for r in robots),
            makespan_h=makespan_h,
            makespan_min=makespan_h * 60.0,
        )
