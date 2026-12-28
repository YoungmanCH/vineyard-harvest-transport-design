"""検証済み設定（ExperimentSpec）→ ドメインの実験条件（Condition）への変換アダプタ。

config が own する境界関数。config の DTO（ConditionSpec / AssignmentSegSpec）を読み、domain の値
オブジェクト（Condition / Field / AssignmentSeg）を組み立てる＝依存は config→domain（正しい向き）。
仕立て(training)は条件と直交する比較軸なので **呼び出し側が training_name を明示**する（既定は持たない）。
複数仕立ての総当たりは experiment 層の `expand_by_training` が担う。
"""
from __future__ import annotations

from ..domain import geometry
from ..domain.condition import BlocksSpec, Condition, CropSpec, DepotSpec
from ..domain.models.assignment import AssignmentSeg
from ..domain.models.field import Field
from ..domain.models.training_spec import TrainingSpec
from .schema import AssignmentSegSpec, ConditionSpec, ExperimentSpec


def assignments_from_spec(spec_assignments: list[list[AssignmentSegSpec]] | None) -> tuple[tuple[AssignmentSeg, ...], ...] | None:
    """ConditionSpec.assignments（pydantic AssignmentSegSpec）→ 純データ AssignmentSeg のタプルへ変換（None は None）。"""
    if spec_assignments is None:
        return None
    return tuple(
        tuple(AssignmentSeg(s.row, s.face, s.y[0], s.y[1]) for s in a)
        for a in spec_assignments
    )


def _depot(c: ConditionSpec) -> DepotSpec | None:
    """拠点の置き方（cea10・cea11）。置き方を書かなければ None（隅に固定）。値の組み合わせは DepotSpec が確かめる。"""
    if c.depot_placement is None:
        if c.depot_block_area is not None:
            raise ValueError(f"{c.name}: depot_block_area は depot_placement: subblock と一緒に書く")
        if c.depot_line is not None:
            raise ValueError(f"{c.name}: depot_line は depot_placement と一緒に書く")
        return None
    return DepotSpec(c.depot_placement, c.depot_block_area or 0.0, c.depot_line or "headland")


def _crop(c: ConditionSpec) -> CropSpec | None:
    """その年の実の付き方（cea19）。被害も回分けも書かなければ None（全部の房を 1 回で摘む）。値の組み合わせは CropSpec が確かめる。"""
    if c.crop_loss == 0.0 and c.crop_passes == 1:
        if c.crop_row_spread > 0.0 or c.crop_vine_spread > 0.0 or c.crop_pass != 1:
            raise ValueError(f"{c.name}: crop_row_spread・crop_vine_spread は crop_loss と、crop_pass は crop_passes と一緒に書く")
        return None
    return CropSpec(c.crop_loss, c.crop_row_spread, c.crop_vine_spread, c.crop_passes, c.crop_pass)


def _blocks(c: ConditionSpec) -> BlocksSpec | None:
    """通れない所（cea21）。種類を書かなければ None（0 か所）。置き方は、乱数（数と種）か、手で書いた点の片方だけ。"""
    if c.blocks_kind is None:
        if c.blocks_per_ha is not None or c.blocks_seed is not None or c.blocks_at is not None:
            raise ValueError(f"{c.name}: blocks_per_ha・blocks_seed・blocks_at は blocks_kind と一緒に書く")
        return None
    if (c.blocks_per_ha is None) == (c.blocks_at is None):
        raise ValueError(f"{c.name}: blocks_per_ha（乱数）か blocks_at（手で書く点）の、どちらか片方を書く")
    if (c.blocks_per_ha is None) != (c.blocks_seed is None):
        raise ValueError(f"{c.name}: blocks_seed は blocks_per_ha と一緒に書く（blocks_at とは書かない）")
    return BlocksSpec(c.blocks_kind, c.blocks_per_ha or 0.0, c.blocks_seed or 0,
                      tuple((k, y) for k, y in c.blocks_at or ()))


def _condition(c: ConditionSpec, training: TrainingSpec) -> Condition:
    aisles = geometry.aisle_positions(c.length, c.aisle_spacing)   # cea03b: 横断用の通路（間隔を書かなければ空）
    return Condition(
        c.name,
        c.scale,
        Field(c.width, c.length, aisles=aisles, aisle_width=c.aisle_width if aisles else 0.0),
        N=c.pickers,
        R=c.robots,
        training=training,
        assignments=assignments_from_spec(c.assignments),
        depot=_depot(c),                                           # cea10: 拠点の置き方（書かなければ None）
        crop=_crop(c),                                             # cea19: その年の実の付き方（書かなければ None）
        blocks=_blocks(c),                                         # cea21: 通れない所（書かなければ None）
    )


def build_conditions(
    spec: ExperimentSpec,
    training_specs: dict[str, TrainingSpec],
    training_name: str,
) -> dict[str, Condition]:
    """spec.conditions（圃場幾何・人員）× 指定の 1 仕立て → 条件 dict（name→Condition）。

    training_name を明示で受ける（既定を埋め込まない）。複数仕立ての比較は expand_by_training が展開する。
    """
    training = training_specs[training_name]
    return {c.name: _condition(c, training) for c in spec.conditions}
