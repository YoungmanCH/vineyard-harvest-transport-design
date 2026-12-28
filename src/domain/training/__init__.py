"""仕立て（training system）レジストリ: topology 名 → 実装。

`theory.build_plots` がここで `cond.training.topology` を解決する（空間モデルの差し替え点）。
仕立てを増やすときは実装を追加してここに登録するだけ（sim/metrics は無改修）。
"""
from __future__ import annotations

from dataclasses import replace            # cea21

from ..condition import Condition          # 改訂 2
from ..geometry import LanePitch           # 改訂 2
from .base import TrainingSystem
from .overhead import Overhead
from .vsp import VSP

_TOPOLOGIES: dict[str, TrainingSystem] = {
    "overhead": Overhead(),
    "vsp": VSP(),
}


def get_topology(name: str) -> TrainingSystem:
    """topology 名から仕立て実装を返す。"""
    try:
        return _TOPOLOGIES[name]
    except KeyError:
        raise ValueError(f"unknown training topology: {name!r} (available: {list(_TOPOLOGIES)})")


def lane_pitch_of(cond: Condition) -> LanePitch:
    """条件の仕立ての畝幅と lane の並び方（改訂 2）。sim はここから取る（単一の出所）。"""
    return get_topology(cond.training.topology).lane_pitch(cond)


def unit_pitch_of(cond: Condition, lanes: LanePitch) -> LanePitch:
    """収穫の単位を分ける時に渡す道の値（cea21）。lanes は lane_pitch_of(cond)（世界の人の道の値）。

    「分けるだけ」（split）の条件は、種類だけを both に替えた条件の道の値（同じ置き方の「人もロボットも」と同じ点で、
    単位だけを分ける。世界の道には点を入れない）。それ以外は lanes のまま。
    """
    if cond.blocks is None or cond.blocks.kind != "split":
        return lanes
    return lane_pitch_of(replace(cond, blocks=replace(cond.blocks, kind="both")))
