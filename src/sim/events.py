"""離散イベントの機構: 種別 `EventKind` と、時刻順に取り出す優先度付きキュー `EventQueue`。

種別の定義（何が起きるか）と、それを時刻順・投入順に並べるキュー（いつ処理するか）を 1 モジュールに。
"""
from __future__ import annotations

import heapq
from enum import Enum, auto
from typing import Any


class EventKind(Enum):
    """イベント種別（旧: 文字列キー）。スケジューリングと処理の対応付けに使う。"""
    CRATE_FULL = auto()      # ピッカーの crate 満杯（収穫停止）
    REQUEST = auto()         # ピッカーが運搬要求を発行（満杯から request_delay 後。0 なら満杯と同時＝即時）
    DEPART = auto()          # 割当済みロボが集荷拠点を出発
    ARRIVE_SERVICE = auto()  # ロボがピッカー位置へ到着
    ARRIVE_PATROL = auto()   # ロボが巡回ウェイポイントへ到着
    EXCHANGE_DONE = auto()   # 満杯 crate ↔ 空 crate の交換完了
    ARRIVE_DEPOT = auto()    # ロボが集荷拠点へ到着（荷下ろし前）
    UNLOAD_DONE = auto()     # 荷下ろし完了 → ロボ idle
    SELF_CARRY_DONE = auto()  # reject。作業者の自己運搬（往復＋荷下ろし）完了 → 収穫再開 or 完了
    WAKE = auto()            # 休憩(breaks)で depot 待機させたロボの再稼働判定（作業再開時刻）


# 運搬がまだ進行中であることを示すイベント種別（終了判定の番兵）。全完了∧全ロボ待機でも
# これらがキューに残る間は終了しない（運搬の後始末を取りこぼさないため）。
SERVICE_EVENTS = frozenset({
    EventKind.DEPART,
    EventKind.ARRIVE_SERVICE,
    EventKind.EXCHANGE_DONE,
    EventKind.ARRIVE_DEPOT,
    EventKind.UNLOAD_DONE,
})


class EventQueue:
    """(t, seq, kind, payload) を時刻昇順で取り出す優先度付きキュー（min-heap）。

    seq は投入順の通し番号で、同時刻イベントを決定的に並べる（種別 kind は比較に使わない）。
    """

    def __init__(self) -> None:
        self._seq = 0
        self._heap: list[tuple[float, int, EventKind, tuple[Any, ...]]] = []

    def push(self, t: float, kind: EventKind, *payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, kind, payload))

    def pop(self) -> tuple[float, EventKind, tuple[Any, ...]]:
        t, _, kind, payload = heapq.heappop(self._heap)
        return t, kind, payload

    def __bool__(self) -> bool:
        return bool(self._heap)

    def contains_kind(self, kinds: frozenset[EventKind]) -> bool:
        """指定種別のイベントがキューに残っているか（終了判定の番兵用）。"""
        return any(ev[2] in kinds for ev in self._heap)
