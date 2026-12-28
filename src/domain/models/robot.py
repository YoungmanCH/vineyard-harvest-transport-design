"""運搬ロボットエンティティ。識別子のみを保持する純データ。

実行中に変わる状態（位置・FSM・割当先）は sim 層の `RobotRuntime`（sim/state.py）が持つ。
設計の詳細は docs/robot_state_model.md。
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum

# ロボの取りうる状態（StrEnum）。


class RobotStatus(StrEnum):
    WAITING_AT_DEPOT = "waiting_at_depot"        # 集荷拠点で待機・利用可
    WAITING_FOR_RELEASE = "waiting_for_release"  # 割当済み・出発時刻 release まで拠点で待機
    MOVING_TO_PICKER = "moving_to_picker"        # ピッカーへ移動中
    WAITING_AT_PICKER = "waiting_at_picker"      # ピッカー位置で満杯を現地待ち（予測型の早着）
    EXCHANGING_CRATE = "exchanging_crate"        # 満杯 crate ↔ 空 crate を交換中
    MOVING_TO_DEPOT = "moving_to_depot"          # 満杯 crate を集荷拠点へ運搬中
    UNLOADING = "unloading"                      # 集荷拠点で荷下ろし中
    PATROLLING = "patrolling"                    # 固定巡回中（ウェイポイント間を移動）のみ使用


@dataclass(frozen=True, kw_only=True)
class Robot:
    """運搬ロボット 1 台の不変パラメータ（純データ・実行で変わらない）。

    フィールド（括弧内は単位、— は無次元）。None の任意項は config 既定にフォールバック（RobotRuntime が解決）:
        rid            (—)    ロボット識別番号 0..R-1
        speed          (m/s)  走行速度。None=config 既定（個体別 override 用・低速/故障機の表現）
        exchange_time  (s)    箱交換時間。None=config 既定（個体別 override 用）
        unload_time    (s)    拠点での荷下ろし時間。None=config 既定（個体別 override 用）
    """

    rid: int
    speed: float | None = None
    exchange_time: float | None = None
    unload_time: float | None = None
