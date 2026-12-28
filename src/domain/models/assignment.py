"""作業者の明示担当範囲 assignment（C3）。1 区間 = 畝 × 面 × 縦区間（純データ）。

自動分割（topology の _partition）の代わりに「誰がどの畝のどの面のどこを収穫するか」を yaml で明示するための
topology 非依存表現。x 座標・収量は仕立て（overhead/vsp）の幾何が解釈する（domain/training/assignment_routes.py）。
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class AssignmentSeg:
    """1 作業者の担当範囲の 1 区間。

    row    (—)  畝 index 0..M-1（M=⌊W/列間⌋）
    face   (—)  面 index（overhead は 0 のみ／vsp は 0=畝中心-δ, 1=畝中心+δ）
    y_lo   (—)  縦区間の下端（圃場高さ H に対する割合 0..1）
    y_hi   (—)  縦区間の上端（割合・y_lo < y_hi）
    """
    row: int
    face: int = 0
    y_lo: float = 0.0
    y_hi: float = 1.0
