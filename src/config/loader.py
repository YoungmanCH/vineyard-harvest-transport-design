"""設定の読み込み（YAML → 検証済みモデル）。

各実験は **1 つの params/<exp>/setup.yaml** に世界（物理/条件/dispatch/breaks/trainings）と実験ノブ
（methods/掃引グリッド/出力 ON-OFF）を同居させ、`load_setup(name)` で 1 つの検証済みモデルに読む。
1 つの実験に性質の違う部分があるときは setup_<部分>.yaml に分け、`load_setup(name, variant=部分)` で読む。
指標/図・方式カタログは params/<exp>/report.yaml（analysis.report.load_report_spec。実験固有の型で読むときは
`load_report(name, schema)`）。仕立ては training/*.yaml（load_training_specs）。いずれも import 時グローバルには
しない（呼び出し側が明示ロード）。
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

from ..domain.models.canopy import Canopy
from ..domain.models.training_spec import TrainingSpec
from .schema import ExperimentSpec, SETUP_SCHEMAS, TrainingSpecSchema

_PARAMS = Path(__file__).resolve().parents[2] / "params"
_ReportT = TypeVar("_ReportT", bound=BaseModel)                      # 追加


class _StrictLoader(yaml.SafeLoader):
    """重複キーを error にする SafeLoader。`yaml.safe_load` は重複を last-wins で黙認し、
    エディタ自動整形による重複（過去 trainings が黙って [overhead] に化けた事故）を見逃すため。"""


def _no_duplicate_keys(loader: _StrictLoader, node, deep: bool = False) -> dict:
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"YAML 重複キー: {key!r}（自動整形による重複の可能性）")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys)


def load_yaml(path: Path) -> dict:
    """params/*.yaml を**重複キー=error**で読む（全 config の入口を一本化）。"""
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, _StrictLoader)


def setup_path(name: str, variant: str | None = None) -> Path:                 # 追加
    """params/<name>/setup.yaml、または部分名つきの setup_<variant>.yaml のパス。"""
    return _PARAMS / name / ("setup.yaml" if variant is None else f"setup_{variant}.yaml")


def report_path(name: str) -> Path:                                            # 追加
    """params/<name>/report.yaml のパス。"""
    return _PARAMS / name / "report.yaml"


def load_setup(name: str, variant: str | None = None) -> ExperimentSpec:      # 変更: variant を追加
    """params/<name>/setup.yaml（世界＋実験ノブ）を、その実験のスキーマで検証して返す（exp001/exp002/exp003）。

    返り値は ExperimentSpec（PhysicsParams を満たす＝sim へ注入可）であり、同時に methods/掃引/出力などの
    実験ノブも持つ（Exp00NSetup）。run_* はこの 1 オブジェクトを使う。
    variant を与えると setup_<variant>.yaml を読む（1 つの実験に性質の違う部分があるとき）。
    """
    if name not in SETUP_SCHEMAS:
        raise KeyError(f"未知の実験: {name}（{list(SETUP_SCHEMAS)}）")
    # 重複キーは error
    return SETUP_SCHEMAS[name](**load_yaml(setup_path(name, variant)))   # 変更: パスは setup_path


def load_report(name: str, schema: type[_ReportT]) -> _ReportT:                # 追加
    """params/<name>/report.yaml を、与えた型で検証して返す（実験固有の出力仕様）。"""
    return schema(**load_yaml(report_path(name)))


def load_training_specs(name: str) -> dict[str, TrainingSpec]:
    """params/<name>/training/*.yaml を検証し、name→ドメイン TrainingSpec の辞書に展開する。

    仕立てごとに1ファイル。schema（形の検証）→ domain の値オブジェクトへ変換する境界。
    F12: rate_ref（摘む速さを合わせる基準の仕立ての名前）を書いた仕立てには、その名前の仕立てを持たせる。
    基準は、同じフォルダにあり、同じ topology で、自分は rate_ref を持たないこと。
    """
    specs: dict[str, TrainingSpec] = {}
    refs: dict[str, str] = {}                      # F12: 仕立ての名前 → 基準の仕立ての名前
    for path in sorted((_PARAMS / name / "training").glob("*.yaml")):
        s = TrainingSpecSchema(**load_yaml(path))
        specs[s.name] = TrainingSpec(
            name=s.name,
            topology=s.topology,
            crop_yield=s.crop_yield,
            row_spacing=s.row_spacing,
            vine_spacing=s.vine_spacing,
            # source(出典) は schema が保持・domain では未使用
            face_offset=s.face_offset,
            canopy=(Canopy(s.canopy.width, s.canopy.length, s.canopy.one_pass_width)   # F12: 1 回の通過で摘める幅
                    if s.canopy else None),
            bunch_mass=s.bunch_mass,
            robot_cross_rows=s.robot_cross_rows,   # 追加（cea02）
        )
        if s.rate_ref is not None:
            refs[s.name] = s.rate_ref
    for own, base in refs.items():                 # F12: 基準の仕立てを持たせる
        if base not in specs or base in refs or specs[base].topology != specs[own].topology:
            raise ValueError(f"{name}/{own}: rate_ref は、同じフォルダの、同じ topology の、rate_ref を持たない仕立ての名前: {base!r}")
        specs[own] = replace(specs[own], rate_ref=specs[base])
    return specs
