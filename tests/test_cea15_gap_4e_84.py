"""一覧 84（(h15)。判断と采配の決め 2026-12-23）: 「通路の中で、相手の満杯を待って止まっている台」と見るのは、
その相手を待って、もう止まっている（前の tick から、同じ相手のために、その所に居る）台だけ。頼まれたばかりで、
まだ動いていない台は、荷役の残り + 通路を出るまで、だけを数える。期待は、文からの手計算（4e。2e の直しは見ない）。

畝 40 m・通路 2・台 0.5 m/s・拠点は手前（y = 0）。中の台 q は (xc, 16.0)。その前の tick までは用事が無く（IDLE）、
この tick に人 1（面 15.0、箱は空、摘む速さ RATE = 70 kg/h）へ頼まれる。荷役の残り 0。行く手はまだ無い。
  通路を出るまで: 拠点の側へ 16.0 ÷ 0.5 = 32.0 s。
  満杯まで: 20 kg ÷ (70/3600 kg/s) = 1028.571… s。交換 10 s。→ 止まって待つ台なら 1028.571 + 10 + 32.0 = 1070.571 s。
待つ台 rid は、奥の枕地の入口 (xc, 40)。
"""
from __future__ import annotations

import pytest

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import fleet
from tests import _world15 as W

W060, W038, W132 = (0.60, 0.89), (0.38, 0.53), (1.32, 2.023)
OUT_S = 16.0 / 0.5                                 # 32.0
FILL_S = 20.0 / W.RATE                             # 1028.571…
EXCH_S = 10.0


def _world(size: tuple[float, float], training: str, q: int, rid: int) -> World:
    xc = 4.0 if training == "vsp_r20" else 5.0
    face = 3.2 if training == "vsp_r20" else 3.95
    w = W.lane_world(W.phys_fix(1, size), training, r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    W.enter(w, q, (xc, 16.0))
    w.robots[rid].pos = (xc, 40.0)
    W.place(w, 1, (face, 15.0), kg=50.0)
    w.pickers[1].crate_kg = 0.0
    traffic.begin_tick(w, 0.5)                     # 用事の無いまま、その所に居る tick を 2 つ
    traffic.begin_tick(w, 0.5)
    r = w.robots[q]
    r.serving, r.phase = 1, R.TO_PICKUP            # この tick に頼まれた（まだ動いていない・行く手は無い）
    assert w.traffic is not None and w.box_kg == pytest.approx(20.0)
    assert w.field.depot[1] == pytest.approx(0.0)
    return w


@pytest.mark.parametrize("q, rid", [pytest.param(0, 1, id="inside_is_0"), pytest.param(1, 0, id="inside_is_1")])
@pytest.mark.parametrize("size", [pytest.param(W060, id="w060"), pytest.param(W132, id="W132")])
@pytest.mark.parametrize("y1", [pytest.param(10.0, id="past_it"), pytest.param(28.0, id="short_of_it")])
def test_84_just_asked_vehicle_counts_only_running_out(q: int, rid: int, size: tuple[float, float],
                                                       y1: float) -> None:
    """① 649 の形（すれ違えない世界）: 頼まれた tick は 32.0 s（満杯までの 1028.6 s は入らない）。
    ② 次の tick も同じ相手のためにその所に居れば、止まって待つ台: 1028.571 + 10 + 32.0 = 1070.571 s。
    ③ 中の台・待つ台の番号を入れ替えても同じ。"""
    training = "vsp_r20" if size == W060 else "vsp_r25"
    w = _world(size, training, q, rid)
    xc = 4.0 if training == "vsp_r20" else 5.0
    assert w.traffic is not None and w.traffic.rules.one_lane
    assert fleet.car_wait_s(w, w.traffic, rid, 2, 40.0, y1, 0.0) == pytest.approx(OUT_S, abs=1e-6)
    traffic.begin_tick(w, 0.5)
    assert W.at(w.robots[q].pos, xc, 16.0)
    assert fleet.car_wait_s(w, w.traffic, rid, 2, 40.0, y1, 0.0) == pytest.approx(
        FILL_S + EXCH_S + OUT_S, abs=1e-6)


@pytest.mark.parametrize("q, rid", [pytest.param(0, 1, id="inside_is_0"), pytest.param(1, 0, id="inside_is_1")])
@pytest.mark.parametrize("size, training", [pytest.param(W038, "vsp_r20", id="w038_2.0"),
                                            pytest.param(W060, "vsp_r25", id="w060_2.5")])
def test_84_same_in_a_passing_world(q: int, rid: int, size: tuple[float, float], training: str) -> None:
    """④ すれ違える幅: 離れるまでの見込み（_leave_s）は、頼まれた tick には満杯まで + 交換を含まず、次の tick
    （同じ相手のために、その所に居る）には含む。台は動かないので、ほかの項は同じ: 差 = 1028.571 + 10 s。"""
    w = _world(size, training, q, rid)
    assert w.traffic is not None and not w.traffic.rules.one_lane
    first = fleet._leave_s(w, w.traffic, q, rid, 40.0, [q])
    assert first < FILL_S
    traffic.begin_tick(w, 0.5)
    second = fleet._leave_s(w, w.traffic, q, rid, 40.0, [q])
    assert second - first == pytest.approx(FILL_S + EXCH_S, abs=1e-6)
