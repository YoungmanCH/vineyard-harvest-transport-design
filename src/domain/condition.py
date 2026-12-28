"""実験条件（シナリオ）のドメインモデル（純データ）。

仕立て(training)は条件と直交する比較軸。条件の生成（config DTO→Condition）は config.conditions が、
複数仕立ての展開は experiment.runner.expand_by_training が担う。待ち行列解析量（ρ, λ, μ, T_cycle, FO,
プロット容量）は theory.py が計算する（設計値の層を分離）。
"""
from __future__ import annotations
from dataclasses import dataclass

from .models.field import Field
from .models.assignment import AssignmentSeg
from .models.training_spec import TrainingSpec


@dataclass(frozen=True)
class DepotSpec:
    """拠点の置き方（cea10・cea11）。拠点を、隅 (0, 0) でない所に置く条件が持つ。

    subblock: 畝の帯（区画）ごとに置く。実が残っている、番号のいちばん小さい畝の帯の中央に置く。
    row_end : 作業中の畝の前に置く。まだ畑にいる作業者の、今の単位に面した道の中央に置く。
    fixed   : 動かさない（cea11）。隅と同じ x（0）の、置く線の上に置く。横断用の通路の上（line = aisle）だけ。
    line は、拠点を置く線（cea11）。headland = 手前の枕地（y = 0）。aisle = 横断用の通路（畝の真ん中に
    いちばん近い 1 本）。拠点は、この線の上だけに置き、この線の上だけを動く。
    動かし方は sim_rt.depot。
    """
    placement: str              # "subblock" | "row_end" | "fixed"
    block_area: float = 0.0     # m^2  subblock の 1 区画の面積の目安（ほかでは 0）
    line: str = "headland"      # "headland" | "aisle"（cea11）

    def __post_init__(self) -> None:
        if self.placement not in ("subblock", "row_end", "fixed"):
            raise ValueError(f"拠点の置き方は subblock・row_end・fixed: {self.placement!r}")
        if (self.placement == "subblock") != (self.block_area > 0.0):
            raise ValueError("区画の面積は、subblock では 0 より大きく、ほかでは書かない")
        if self.line not in ("headland", "aisle"):
            raise ValueError(f"拠点を置く線は headland・aisle: {self.line!r}")
        if self.placement == "fixed" and self.line != "aisle":
            raise ValueError("動かさない置き方（fixed）は、横断用の通路の上（line: aisle）だけ。隅に固定は、置き方を書かない")


@dataclass(frozen=True)
class CropSpec:
    """その年の実の付き方（cea19）。房を乱数で減らす（被害）か、収穫を何回かに分けた 1 回分だけを残す。

    被害: 区画の房のうち loss の割合を失う。房ごとの失いやすさは、畝の倍率 × 株の倍率。倍率は対数正規で、
    row_spread・vine_spread がその対数の標準偏差（0 なら、どの房も同じ確率）。
    回分け: 房を乱数で passes 個の組に等分し、pass_no 回目の組だけを残す（ほかの回は別の日に摘む）。
    被害と回分けは一緒に書かない。減らし方は domain.layout.thin_planting。
    """
    loss: float = 0.0           # 被害で失う房の割合（区画全体。0 以上 1 未満）
    row_spread: float = 0.0     # 畝ごとの失いやすさのばらつき（倍率の対数の標準偏差）
    vine_spread: float = 0.0    # 株ごとの失いやすさのばらつき（同上。垣根の左右の面は同じ株）
    passes: int = 1             # 収穫を分ける回数
    pass_no: int = 1            # 何回目か（1 から passes まで）

    def __post_init__(self) -> None:
        if not 0.0 <= self.loss < 1.0:
            raise ValueError(f"失う房の割合は 0 以上 1 未満: {self.loss}")
        if self.row_spread < 0.0 or self.vine_spread < 0.0:
            raise ValueError("ばらつきは 0 以上")
        if self.passes < 1 or not 1 <= self.pass_no <= self.passes:
            raise ValueError(f"回は 1 から回数まで: {self.pass_no}/{self.passes}")
        if (self.loss > 0.0) == (self.passes > 1):
            raise ValueError("被害（loss）か回分け（passes）の、どちらか 1 つを書く")
        if self.loss == 0.0 and (self.row_spread > 0.0 or self.vine_spread > 0.0):
            raise ValueError("ばらつきは、被害（loss）と一緒に書く")


@dataclass(frozen=True)
class BlocksSpec:
    """通れない所（cea21）。畝間の上の点で、そこを畝に沿って越えられない。

    kind: robot = ロボットだけ通れない（人は箱を持って越えられる）。both = 人もロボットも通れない。
          split = 人もロボットも通れる。収穫の単位だけを、同じ置き方の both と同じ点の所で分ける（both と比べる相手）。
    置き方は 2 つのうち片方だけ: 乱数（per_ha = 1 ha あたりの数、seed = 置き方の種）か、手で書いた点
    （at = (lane の番号, y [m]) の並び）。点にするのは domain.blocks.lane_args（仕立てが lane の数を渡す）。
    """
    kind: str                                   # "robot" | "both" | "split"
    per_ha: float = 0.0                         # 1 ha あたりの数（乱数で置く時）
    seed: int = 0                               # 置き方の種（乱数で置く時）
    at: tuple[tuple[int, float], ...] = ()      # 手で書いた点 (lane の番号, y)

    def __post_init__(self) -> None:
        if self.kind not in ("robot", "both", "split"):
            raise ValueError(f"通れない所の種類は robot・both・split: {self.kind!r}")
        if self.per_ha < 0.0:
            raise ValueError(f"1 ha あたりの数は 0 以上: {self.per_ha}")
        if (self.per_ha > 0.0) == bool(self.at):
            raise ValueError("通れない所は、1 ha あたりの数（乱数）か、手で書いた点の、どちらか片方を書く")
        if self.at and self.seed != 0:
            raise ValueError("置き方の種は、1 ha あたりの数（乱数）と一緒に書く")


@dataclass(frozen=True)
class Condition:
    """1 実験条件（純データ）。幾何（圃場・人員）＋ 仕立て（training）。仕立てと幾何は直交。"""
    name: str
    scale: str          # 規模区分
    field: Field        # 圃場モデル（幾何データ。計算は geometry / theory）
    N: int              # ピッカー数
    R: int              # ロボット数
    training: TrainingSpec   # 仕立て（収穫トポロジ＋植栽 param。params/training/*.yaml 由来）

    # 任意の明示担当範囲（pid→区間列）。None なら topology の自動分割。
    assignments: tuple[tuple[AssignmentSeg, ...], ...] | None = None

    # 拠点の置き方（cea10・cea11）。None なら隅（field.depot）に固定＝従来。
    depot: DepotSpec | None = None

    # その年の実の付き方（cea19）。None なら、全部の房を 1 回で摘む＝従来。
    crop: CropSpec | None = None

    # 通れない所（cea21）。None なら 0 か所＝従来。
    blocks: BlocksSpec | None = None
