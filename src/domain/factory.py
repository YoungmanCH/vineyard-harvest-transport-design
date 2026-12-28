"""エンティティ生成の factory 層（docs/*_state_model.md の生成規約）。

Robot/Picker（純データ＝不変パラメータ）は必ずここ経由で生成し、直接コンストラクタを呼ばない規約。
モデルは純 dataclass（raise を持たない）ため、入力検証はこの層に集約する。初期 status・位置などの
実行時状態の付与は builder（runtime への組み立て）の責務であり、ここでは扱わない。
"""
from __future__ import annotations

from .models.picker import Picker
from .models.robot import Robot


def create_robot(
    rid: int,
    speed: float | None = None,
    exchange_time: float | None = None,
    unload_time: float | None = None
) -> Robot:
    """Robot（純データ）を生成する（検証込み）。個体別 param は None=config 既定。"""
    if rid < 0:
        raise ValueError(f"rid must be >= 0, got {rid}")
    return Robot(
        rid=rid,
        speed=speed,
        exchange_time=exchange_time,
        unload_time=unload_time
    )


def create_picker(
    pid: int,
    rate: float,
    v_walk: float | None = None,
    request_delay: float | None = None,
    self_unload_time: float | None = None
) -> Picker:
    """Picker（純データ）を生成する（検証込み）。

    rate は収穫速度 [crates/h]。v_walk は満杯運搬時の歩行速度 [m/s]
    （reject/self_transport 用・None=自己運搬不可）。request_delay/self_unload_time は個体別。
    """
    if pid < 0:
        raise ValueError(f"pid must be >= 0, got {pid}")
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    return Picker(
        pid=pid,
        rate=rate,
        v_walk=v_walk,
        request_delay=request_delay,
        self_unload_time=self_unload_time
    )
