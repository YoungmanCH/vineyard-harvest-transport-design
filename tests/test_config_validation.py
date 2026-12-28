"""doc30 §5.1: あり得ない値を構築時に弾く（schema の担保）。

- inf/nan は allow_inf_nan=False で全 float が弾く。
- フィールドをまたぐ矛盾（集荷半径 >= 圃場）は ExperimentSpec の model_validator が弾く。
正常な設定は素通りする（既存を壊さない）。
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import load_setup


def test_normal_setup_loads():
    assert load_setup("exp004") is not None                       # 正常な設定は通る


def test_inf_speed_is_rejected():
    s = load_setup("exp004")
    bad = s.model_dump()
    bad["robot"]["speed"] = float("inf")
    with pytest.raises(ValidationError):
        type(s).model_validate(bad)                               # inf は >0 をすり抜けず弾かれる


def test_nan_speed_is_rejected():
    s = load_setup("exp004")
    bad = s.model_dump()
    bad["picker"]["walk_speed_mean"] = float("nan")
    with pytest.raises(ValidationError):
        type(s).model_validate(bad)


def test_pickup_radius_larger_than_field_is_rejected():
    s = load_setup("exp004")
    bad = s.model_dump()
    bad["robot"]["pickup_radius"] = max(c["width"] for c in bad["conditions"]) + 1.0
    with pytest.raises(ValidationError):
        type(s).model_validate(bad)                               # 圃場以上の集荷半径は矛盾として弾かれる
