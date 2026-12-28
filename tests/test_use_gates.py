"""use_gates.py（gates の (h7)(h8) を、世界と状態から呼ぶ所）のテスト。期待値は手計算。

世界は、場面のテストの助け（R/scenes/tests/_world15.py）で作る: 60 × 40 m の垣根・畝間 2.0 m・2 台。
畝の長さ 40 m、速さ 0.5 m/s、重み 1.0、拠点 (0, 0)（拠点の側の枕地は y = 0）、通路 k の中心は x = 2k。
回し方: cd R/implB/work2 && PYTHONPATH=.:R/scenes/tests <python> -m pytest -q tests/test_use_gates.py
"""
from __future__ import annotations


import pytest

from tests import _world15 as W
from src.sim_rt.state import World
from src.sim_rt.traffic import use_gates
from src.sim_rt.traffic.core import TrafficState


def world(body: str) -> tuple[World, TrafficState]:
    w = W.build(W.phys_real(body, "kg20"), "vsp_r20", r=2)
    tr = w.traffic
    assert isinstance(tr, TrafficState)
    return w, tr


def test_world_values() -> None:
    """手計算の前提: 畝 40 m・速さ 0.5・重み 1.0・拠点 (0, 0)・w132 は型 3、w060 は型 2・すれ違えない。"""
    w, tr = world("w132")
    assert (tr.rules.height, tr.rules.speeds[0], tr.rules.weight) == (40.0, 0.5, 1.0)
    assert w.field.depot == (0.0, 0.0)
    assert tr.rules.regime == 3 and tr.rules.one_lane
    _, tr2 = world("w060")
    assert tr2.rules.regime == 2 and tr2.rules.one_lane


def test_entry_return_s() -> None:
    """w132・用を済ませる所 y = 10。y = 0 から入る（拠点の側）: 10 ÷ 0.5 = 20 s。

    y = 40 から入る（拠点の側でない）: 30 ÷ 0.5 + 40 ÷ 0.5 = 60 + 80 = 140 s。w060 は、どちらも 0。
    """
    w, tr = world("w132")
    assert use_gates.entry_return_s(w, tr, 0, 10.0, 0.0) == pytest.approx(20.0)
    assert use_gates.entry_return_s(w, tr, 0, 10.0, 40.0) == pytest.approx(140.0)
    w2, tr2 = world("w060")
    assert use_gates.entry_return_s(w2, tr2, 0, 10.0, 0.0) == 0.0
    assert use_gates.entry_return_s(w2, tr2, 0, 10.0, 40.0) == 0.0
