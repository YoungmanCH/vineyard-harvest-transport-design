"""ピッカー（作業者）エンティティ。識別子と方式非依存の不変パラメータのみを保持する純データ。

5 方式共通の方式非依存モデル。実行中に変わる状態（位置・FSM・収穫進捗）は sim 層の
`PickerRuntime`（sim/state.py）が持つ。完了などの判定は sim が駆動し、通知の仕組み（Web UI 発信か等）は
配車システム層の関心で picker には含めない。設計の詳細は docs/picker_state_model.md。
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum


class PickerStatus(StrEnum):
    HARVESTING = "harvesting"                # 担当範囲（畝）を蛇行しながら房を選別収穫中
    WAITING_FOR_ROBOT = "waiting_for_robot"  # crate 満杯。運搬要求を発行しロボ到着を待つ
    EXCHANGING_CRATE = "exchanging_crate"    # ロボ到着、満杯 crate ↔ 空 crate を交換中
    SELF_TRANSPORTING = "self_transporting"  # reject。満杯 crate を作業者自身が拠点へ運搬中（収穫停止）
    COMPLETED = "completed"                  # 担当範囲の収穫を終えた終端状態


@dataclass(frozen=True, kw_only=True)
class Picker:
    """ピッカー 1 人の不変パラメータ（純データ・実行で変わらない）。

    フィールド（括弧内は単位、— は無次元）。None の任意項は config 既定にフォールバック（PickerRuntime が解決）:
        pid               (—)        ピッカー識別番号 0..N-1
        rate              (crates/h) この作業者の収穫速度。全員一律 p̂ も個人差 base_k も表せる（exp002 §3.1）
        v_walk            (m/s)      満杯運搬時の積載歩行速度（reject/self_transport 用）。None=自己運搬不可
        request_delay     (s)        満杯→運搬要求(call)の遅れ。None=config 既定（個体別 override 用）
        self_unload_time  (s)        自己運搬の荷下ろし時間（reject 用）。None=config 既定（個体別 override 用）
    """

    pid: int
    rate: float
    v_walk: float | None = None
    request_delay: float | None = None
    self_unload_time: float | None = None
