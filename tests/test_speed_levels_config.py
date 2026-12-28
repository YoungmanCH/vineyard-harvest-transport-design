"""robot_speed_levels（速度の単一ソース・設計 projects/exp007/04 §B）の検証。

yaml 境界（スキーマ）で確立する不変条件のみをテストする（DDD: 腐敗防止層の仕様化テスト）:
  必須・robot.speed 直書き禁止・先頭=基準速度の注入・正値・重複禁止。
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config.loader import SETUP_SCHEMAS


# 3 実験共通の最小 setup 素材（params/*/setup.yaml の実キーに一致・robot に speed は書かない）
def _base() -> dict[str, object]:
    return {
        "conditions": [{"name": "C1", "scale": "小規模", "width": 50.0, "length": 60.0,
                        "pickers": 3, "robots": 1}],
        "robot": {"exchange_time": 10.0, "unload_time": 10.0, "pickup_radius": 2.0,
                  "initial_status": "waiting_at_depot"},
        "picker": {"harvest_rate": 3.5, "walk_speed_mean": 0.79, "walk_speed_cv": 0.0,
                   "carry_speed_factor": 1.0, "self_unload_time": 10.0, "request_delay": 0.0},
        "crate": {"capacity": 20.0},
        "dispatch": {"wait_aware_dwell_weight": 1.0},
        "breaks": {"enabled": False, "work_block": 12600.0, "break_dur": 3600.0},
        "trainings": ["overhead"],
        "methods": ["fifo"],
        "robot_speed_levels": [0.5, 1.0],
    }


EXPS: list[str] = ["exp005", "exp006", "exp007"]

# exp006 以降は harvest_mode(s) の宣言が必須（コード既定なし・設計 projects/exp008/06）＝fixture 側で実験別に足す。
_MODE: dict[str, dict[str, object]] = {"exp006": {"harvest_mode": "zone"},
                                       "exp007": {"harvest_mode": "adjacent"},
                                       "exp008": {"harvest_modes": ["adjacent", "zone"]}}


def _data(exp: str) -> dict[str, object]:
    return {**_base(), **_MODE.get(exp, {})}


@pytest.mark.parametrize("exp", EXPS)
def test_levels_required(exp: str) -> None:
    """robot_speed_levels の省略は load エラー（ハードコード既定 [0.5] の廃止）。"""
    data = _data(exp)
    del data["robot_speed_levels"]
    with pytest.raises((ValidationError, ValueError), match="robot_speed_levels"):
        SETUP_SCHEMAS[exp](**data)


@pytest.mark.parametrize("exp", EXPS)
def test_robot_speed_forbidden(exp: str) -> None:
    """robot.speed の直書きは load エラー（速度の単一ソースは robot_speed_levels）。"""
    data = _data(exp)
    data["robot"]["speed"] = 0.5          # type: ignore[index]
    with pytest.raises((ValidationError, ValueError), match="単一ソース"):
        SETUP_SCHEMAS[exp](**data)


@pytest.mark.parametrize("exp", EXPS)
def test_head_is_base_speed(exp: str) -> None:
    """先頭要素＝基準速度が robot.speed に注入される（下流 sim の型・コードは不変のまま充足）。"""
    data = _data(exp)
    data["robot_speed_levels"] = [0.7, 1.0]
    setup = SETUP_SCHEMAS[exp](**data)
    assert setup.robot.speed == 0.7
    assert setup.robot_speed_levels == [0.7, 1.0]


@pytest.mark.parametrize("exp", EXPS)
@pytest.mark.parametrize("bad", [[], [0.0], [-1.0], [0.5, 0.5]])
def test_levels_validation(exp: str, bad: list[float]) -> None:
    """空・非正値・重複は load エラー（重複は speed_<v>/ ツリー名の衝突）。"""
    data = _data(exp)
    data["robot_speed_levels"] = bad
    with pytest.raises((ValidationError, ValueError)):
        SETUP_SCHEMAS[exp](**data)


def test_exp005_old_key_rejected() -> None:
    """旧キー robot_speed_sweep は extra=forbid で即エラー（黙って無視されない・§A）。"""
    data = _base()
    data["robot_speed_sweep"] = data.pop("robot_speed_levels")
    with pytest.raises(ValidationError):
        SETUP_SCHEMAS["exp005"](**data)
