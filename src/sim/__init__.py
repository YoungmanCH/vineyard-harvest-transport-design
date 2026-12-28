"""離散イベント・シミュレータ（sim パッケージ）。

- simulator.Simulator   : オーケストレータ（初期化 → ステップ駆動 → 終了判定 → 結果）
- engine.Engine         : エンジン（状態クエリ・コマンド・物理メカニクス・1 ステップ実行）
- state.SimState        : 場・エンティティ + run 状態 + 読み取りクエリ
- builder.build_state   : 条件から SimState を構築
- events.EventKind / SERVICE_EVENTS / EventQueue : イベント種別の定義と時刻順キュー
- recorder.Recorder（＋ TraceEmitter）/ records.RunRecord : run 中の生データ収集と 1 実行ぶんの生レコード（指標は analysis が導出）
"""
from .events import EventKind, SERVICE_EVENTS, EventQueue
from .state import SimState
from .builder import build_state
from .engine import Engine
from .simulator import Simulator

__all__ = [
    "Simulator", "Engine", "SimState", "build_state",
    "EventQueue", "EventKind", "SERVICE_EVENTS",
]
