"""仕立て（training system）の指定（純データ）: 経路トポロジ＋植栽パラメータ。

config が params/training/<name>.yaml を検証して構築し、Condition が1つ保持する。crop_yield・列間・
株間は**仕立て/品種ごとに異なる**（仕立て間で収量が変わる単一ソース）。face_offset は VSP の面オフセット δ。
"""
from __future__ import annotations
from dataclasses import dataclass

from .canopy import Canopy


@dataclass(frozen=True)
class TrainingSpec:
    """1 仕立ての設定（純データ）。Condition.training が保持する。"""
    name: str                  # 仕立て名（例 "overhead" / "vsp"）。実験はこの名で掃引する
    topology: str              # 経路トポロジ実装の選択キー: "overhead" | "vsp"
    crop_yield: float          # kg/m^2  反収（仕立て/品種ごとに異なる）
    row_spacing: float         # m       列間（畝間）→ 畝数 M = floor(W/列間)
    vine_spacing: float        # m       株間 → 1畝の株数 = floor(H/株間)
    face_offset: float | None = None  # m  VSP の面オフセット δ（樹冠半厚み・畝中心±δ）。yaml をそのまま（overhead は未設定=None）
    canopy: Canopy | None = None       # 1樹の樹冠（果房が実る領域）。build_planting（圃場構築）で使用（DES/legacy では None）
    bunch_mass: float | None = None    # kg  1果房平均質量
    robot_cross_rows: bool = False     # 棚の下を横切れる圃場か（cea02）。true の棚では、人もロボットも畝の途中で隣の畝へ直行する
    # F12: 摘む速さを合わせる基準の仕立て。None なら、この仕立ての圃場で合わせる（従来）。反収の水準が、基準の水準を持つ
    rate_ref: TrainingSpec | None = None
    # 出典(source)は yaml/TrainingSpecSchema が人向けに保持。domain では未使用なので持たせない（dead 排除）。

    @property
    def yield_per_vine(self) -> float:
        """1株あたり収量 [kg] = 反収 × 1株の占有面積（列間 × 株間）。容量・収量の真値の元。"""
        return self.crop_yield * self.row_spacing * self.vine_spacing
