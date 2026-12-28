"""F12: 細い樹冠の房は 1 列。摘む速さは、仕立てが持つ基準の仕立て（rate_ref）の圃場で合わせる。

計画は CEA/experiments/projects/15-sim-fixes/F12-single-row-rate-ref.md。08 の水準での値は tests/test_cea08_field_inputs.py。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import loader
from src.config.loader import load_training_specs
from src.domain.layout import grow_bunches
from src.domain.models.canopy import Canopy

PARAMS = Path(__file__).resolve().parent.parent / "params"
YAML = """name: {name}
topology: {topology}
crop_yield: 1.6
row_spacing: 4.0
vine_spacing: 3.0
bunch_mass: 0.5
canopy: {{width: 0.3, length: 3.0}}
{extra}
"""


# ===== ② 細い樹冠は、房の数に依らず 1 列 =====
@pytest.mark.parametrize("total_kg,n", [(11.52, 23), (19.2, 38), (23.04, 46), (30.72, 61), (46.08, 92)])
def test_thin_canopy_is_one_column_for_any_bunch_count(total_kg, n):
    bs = grow_bunches(2.0, 30.0, Canopy(0.3, 3.0), total_kg, 0.5)
    assert len(bs) == n and {b.x for b in bs} == {2.0}                    # 樹の線の上に 1 列
    for j, b in enumerate(bs):                                            # 樹冠の長さに等間隔で、下から上へ
        assert b.y == pytest.approx(30.0 + ((j + 0.5) / n - 0.5) * 3.0, abs=1e-12)
        assert b.mass == pytest.approx(total_kg / n, rel=1e-12)


def test_canopy_wider_than_one_pass_keeps_its_columns():
    wide = grow_bunches(2.0, 30.0, Canopy(2.5, 3.0), 19.2, 0.5)           # 2.5 m > 1.0 m: 従来どおり多列
    assert len({round(b.x, 6) for b in wide}) == 5                        # floor(√(38 × 2.5 ÷ 3.0)) = 5
    narrow_reach = grow_bunches(2.0, 30.0, Canopy(0.3, 3.0, one_pass_width=0.2), 30.72, 0.5)
    assert len({round(b.x, 6) for b in narrow_reach}) == 2                # 手が届く幅より広ければ、元の式（61 房 → 2 列）
    assert Canopy(0.3, 3.0).one_pass_width == 1.0                         # 既定は 1.0 m（仮定値）


def test_canopy_exactly_one_pass_wide_is_one_column():
    """境目: 樹冠の幅が、1 回で届く幅とちょうど同じなら 1 列。それより少しでも広ければ、元の式。"""
    edge = grow_bunches(2.0, 30.0, Canopy(1.0, 3.0), 30.72, 0.5)          # 幅 1.0 m ＝ 1 回で届く幅 1.0 m
    assert len(edge) == 61 and {b.x for b in edge} == {2.0}
    over = grow_bunches(2.0, 30.0, Canopy(1.01, 3.0), 30.72, 0.5)
    assert len({round(b.x, 6) for b in over}) == 4                        # floor(√(61 × 1.01 ÷ 3.0)) = 4


# ===== ① 基準の仕立て（rate_ref）の読み込み =====
def _write(tmp_path: Path, files: dict[str, tuple[str, str]]) -> None:
    d = tmp_path / "x" / "training"
    d.mkdir(parents=True)
    for name, (topology, extra) in files.items():
        (d / f"{name}.yaml").write_text(YAML.format(name=name, topology=topology, extra=extra))


@pytest.mark.parametrize("own,base", [("a_lo", "a"), ("a", "b")])       # 基準のファイルが、名前の順で前でも後でも
def test_rate_ref_points_to_the_base_training(tmp_path, monkeypatch, own, base):
    _write(tmp_path, {base: ("overhead", ""), own: ("overhead", f"rate_ref: {base}")})
    monkeypatch.setattr(loader, "_PARAMS", tmp_path)
    specs = load_training_specs("x")
    assert specs[base].rate_ref is None and specs[own].rate_ref == specs[base]


def test_one_pass_width_is_read_from_the_training_yaml(tmp_path, monkeypatch):
    _write(tmp_path, {"a": ("overhead", "")})
    text = YAML.format(name="b", topology="overhead", extra="")
    (tmp_path / "x" / "training" / "b.yaml").write_text(
        text.replace("length: 3.0}", "length: 3.0, one_pass_width: 0.2}"))
    monkeypatch.setattr(loader, "_PARAMS", tmp_path)
    specs = load_training_specs("x")
    assert specs["a"].canopy == Canopy(0.3, 3.0)                          # 書かなければ既定（設定の既定と Canopy の既定が同じ）
    assert specs["b"].canopy == Canopy(0.3, 3.0, one_pass_width=0.2)       # 書けば、その値


@pytest.mark.parametrize("files", [
    {"a": ("overhead", "rate_ref: nothing")},                                              # 無い名前
    {"a": ("overhead", ""), "b": ("overhead", "rate_ref: a"), "c": ("overhead", "rate_ref: b")},   # 基準が基準を持つ
    {"a": ("overhead", ""), "v": ("vsp", "face_offset: 0.2\nrate_ref: a")},                # topology が違う
    {"a": ("overhead", "rate_ref: a")},                                                    # 自分を指す
])
def test_bad_rate_ref_is_rejected(tmp_path, monkeypatch, files):
    _write(tmp_path, files)
    monkeypatch.setattr(loader, "_PARAMS", tmp_path)
    with pytest.raises(ValueError, match="rate_ref は、同じフォルダの"):     # 型の検査ではなく、基準の検査で止まる
        load_training_specs("x")


def test_only_the_cea08_levels_have_a_rate_ref():
    """基準の仕立てを持つのは 08 の 8 水準だけ。ほかの実験の仕立ては持たない（摘む速さの合わせ方は変わらない）。"""
    got = {(d.parent.name, name) for d in sorted(PARAMS.glob("*/training")) if any(d.glob("*.yaml"))
           for name, spec in load_training_specs(d.parent.name).items() if spec.rate_ref is not None}
    assert got == {("cea08_field_inputs", base + suffix) for base in ("overhead", "vsp")
                   for suffix in ("_y060", "_y080", "_y120", "_y160")}


def test_no_other_training_had_two_columns():
    """直す前の式（floor(√(房の数 × 幅 ÷ 長さ))）で 2 列以上になるのは、08 の棚の 1.2 倍・1.6 倍と、12 の棚の畝間 6.0 m だけ。

    ほかの仕立ては、直す前も 1 列で、房の位置は変わらない。樹冠の幅は、どの設定も 1 m 以下。
    """
    multi = set()
    for d in sorted(PARAMS.glob("*/training")):
        if not any(d.glob("*.yaml")):
            continue
        for name, spec in load_training_specs(d.parent.name).items():
            if spec.canopy is None:
                continue
            assert spec.canopy.width <= spec.canopy.one_pass_width
            faces = 2 if spec.topology == "vsp" else 1
            n = max(1, round(spec.yield_per_vine / faces / spec.bunch_mass))
            if int((n * spec.canopy.width / spec.canopy.length) ** 0.5) > 1:
                multi.add((d.parent.name, name))
    assert multi == {("cea08_field_inputs", "overhead_y120"), ("cea08_field_inputs", "overhead_y160"),
                     ("cea12_help_harvest", "overhead_r60")}
