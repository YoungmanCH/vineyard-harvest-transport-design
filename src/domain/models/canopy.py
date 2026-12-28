"""樹冠（1 樹の果房が実る領域）の値オブジェクト（純データ・仕立て固有）。

仕立ての違い（垣根=細い壁／棚=線〜面 など）は、この樹冠の広がり width×length で表す（config から注入＝
仕立て名を持たない汎用モデル）。
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Canopy:
    """1 樹の果房が実る領域 [m]。width＝畝直交(x)の樹冠リーチ、length＝畝沿い(y)の広がり（≈株間）。

    one_pass_width（F12）: 作業者が畝に沿って 1 回通るだけで、両側の房に手が届く樹冠の幅の上限 [m]。
    幅がこれ以下の樹冠は、房の数に依らず 1 列に並べる（layout.grow_bunches）。
    """

    width: float
    length: float
    one_pass_width: float = 1.0      # F12: m  仮定値（立った位置から左右に約 0.5 m 手が届く）
