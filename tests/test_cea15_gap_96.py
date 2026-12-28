"""15-4 組 F の足し（ed。2026-12-23）: 読む時・試行の初めに止める物のうち、base で止まらなかった 3 つ。

(w1)「枕地で曲がれる: √(w² + L²) + 2 × 0.3 ≤ 枕地の幅（その場で回る機体）。どちらかを満たさない機体は、
設定の誤りとして試行の初めに止める」。曲がれるかを決める文は、その場で回る機体の分だけなので、
回り方が radius の機体は、曲がれるかを決められない → 設定の誤りとして、読む時に止める。
(e1)「知らない名前、同じ試行を 2 度回す書き方、`traffic:` を直に書く設定は、読む時に止める」。
区画の名前・u の水準が重なると、同じ試行を 2 度回す。頭の表（methods・trainings）にだけ足した知らない名前は、
かたまりの確かめ（頭の表に在るか）を通ってしまうので、試行を組む時（回す前）に止める。
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import run_cea15_traffic as run
from src.config.loader import load_setup, load_training_specs
from tests import _world15 as W

STOP = (ValueError, KeyError)


def _setup_dict() -> dict[str, object]:
    with open(Path("params") / W.EXP / "setup.yaml", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    assert isinstance(d, dict)
    return d


def _read(d: dict[str, object]):
    return type(load_setup(W.EXP)).model_validate(d)


def test_w1_body_turning_with_a_radius_is_stopped_when_read() -> None:
    """(w1) 回り方が radius の機体（半径 3.0 m）は、曲がれるかを文で決められないので、読む時に止める。"""
    d = _setup_dict()
    d["passing"]["bodies"]["w038"].update(turn="radius", turn_radius=3.0)       # type: ignore[index]
    with pytest.raises(STOP, match="回り方"):
        _read(d)


def test_e1_condition_name_written_twice_is_stopped_when_read() -> None:
    """(e1) 同じ名前の区画を 2 つ書くと、同じ試行を 2 度回す → 読む時に止める。"""
    d = _setup_dict()
    conds = d["conditions"]                                                      # type: ignore[index]
    conds.append(dict(conds[0]))
    with pytest.raises(STOP, match="区画の名前"):
        _read(d)


def test_e1_u_level_written_twice_is_stopped_when_read() -> None:
    """(e1) u の水準 [0.10, 0.10] は、同じ試行を 2 度回す → 読む時に止める。"""
    d = _setup_dict()
    d["u_levels"] = [0.10, 0.10]
    with pytest.raises(STOP, match="u_levels"):
        _read(d)


@pytest.mark.parametrize("key, bad", [("methods", "nope"), ("trainings", "vsp_r99")])
def test_e1_unknown_name_in_the_top_list_is_stopped_before_running(key: str, bad: str) -> None:
    """(e1) 頭の表とかたまりの両方に書いた、知らない運び方・知らない仕立ては、試行を組む時に止める
    （1 試行も回さない）。"""
    d = _setup_dict()
    d[key] = list(d[key]) + [bad]                                                # type: ignore[arg-type]
    d["passing"]["blocks"][2][key] = [bad]                                       # type: ignore[index]
    s = _read(d)                                                                 # 読む型は、頭の表の中だけを見る
    with pytest.raises(STOP, match=bad):
        run.all_trials(s, load_training_specs(W.EXP))


def test_e1_the_real_setup_still_gives_the_planned_trials() -> None:
    """足した確かめが、本番の設定を止めない: 計画書 §3 の数（none 288・w038 96・w060 96・w132 72 = 552）。"""
    ts = run.all_trials(load_setup(W.EXP), load_training_specs(W.EXP))
    assert run.count_by_body(ts) == {"none": 288, "w038": 96, "w060": 96, "w132": 72}
    assert len(ts) == 552
