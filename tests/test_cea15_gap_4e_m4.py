"""early._ahead の ②③（書き手 4e）。期待は計画書の文からの手計算。

[a] (h10)「②③ で入り直す入口も、この見込みで比べる」+ (h7) の戻る時間（_gates と同じ形。w132 だけ）。
  w132（横の範囲 1.5115）・畝間 2.5（通路 2 の中心 5.0・面 3.95）・畝の長さ 40・台 0.5 m/s。台は (5, 12.5)、
  相手は (3.95, 10)（房 10 だけ・満杯まで 200 s・奥へ摘む）。相手の後ろ 10 − 1.5115 − 0.05 = 8.4385、
  先 10 + 1.5615 = 11.5615。拠点の側は手前（y = 0）。ほかの人はいない。
  ③ 渡って手前から: 道 27.5 + 45 + 8.4385 = 80.9385 m → 161.877 s ＜ 200 → 200。戻る 8.4385 ÷ 0.5 = 16.877 → 216.877 s。
  ③ 奥から同じ入口: 道 27.5 + 28.4385 = 55.9385 m → 111.877 s ＜ 200 → 200。戻る (40 − 11.5615) ÷ 0.5 + 40 ÷ 0.5
  = 56.877 + 80 = 136.877 → 336.877 s。
[b] (h5) 先へ入り直す道は、先の側の入口から、そこまでの道のりを引いて見る（印 I と同じ形）。
  w038（横の範囲 0.765）・畝間 2.0。台 (4, 30)、相手 (3.2, 30 → 30.25)、先 30.25 + 0.815 = 31.065。組は
  (3.2, 36)・(4.8, 36)（房 1 つ 6000 s）。③ 奥から同じ入口: 入口 40 → 31.065 の道で「待つ」=
  6000 − (10 + 40 − 36 − 0.765) ÷ 0.5 = 6000 − 26.47 = 5973.53 s。今の所から ① の道（30 → 31.065）に組は無い。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import early
from src.sim_rt.traffic.est import wait_place


def test_a_inside_options_add_the_return_to_the_entrance() -> None:
    w = W.lane_world(W.phys_fix(3, W.W132), r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (5.0, 12.5))
    W.walker(w, 0, 3.95, [10.0], 6000 * W.RATE, w.box_kg - 200 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 10.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr.rules.band(0) == pytest.approx(1.5115)
    got = {c.key[:3]: c.cost_s for c, _j in early._ahead(w, tr, 0, 2, 0, 12.5, 10.0, 10.0, 1.0, 200.0)}
    assert got[("go_round", 40.0, 0.0)] == pytest.approx(216.877, abs=1e-6)
    assert got[("go_round", 40.0, 40.0)] == pytest.approx(336.877, abs=1e-6)


def test_b_way_back_in_beyond_is_seen_from_the_far_entrance(monkeypatch: pytest.MonkeyPatch) -> None:
    w = W.lane_world(W.phys_real("w038", "kg20"), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 0, 3.2, [30.0, 30.25], 6000 * W.RATE, w.box_kg - 60 * W.RATE)
    W.walker(w, 1, 3.2, [36.0], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [36.0], 6000 * W.RATE, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.25)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    legs = early._legs(w, tr, 0, 2, 40.0, 31.065, 0, lead_m=10.0)
    assert dict((h, c) for h, c, _p in legs)["wait"] == pytest.approx(5973.53, abs=1e-6)
    best = min(((c, p) for _h, c, p in legs), key=lambda g: g[0] + g[1] * tr.rules.weight)
    seen: list[dict] = []
    real = wait_place.ahead_options

    def spy(*a, **k):
        seen.append(k)
        return real(*a, **k)
    monkeypatch.setattr(early.wait_place, "ahead_options", spy)
    early._ahead(w, tr, 0, 2, 0, 30.0, 30.0, 30.25, 1.0, 60.0)
    assert seen and all(k["far_beyond_car_s"] == pytest.approx(best[0]) and
                        k["far_beyond_others_s"] == pytest.approx(best[1]) for k in seen)
    assert best[0] + best[1] > 0.0                         # 組がある: 先の側の入口からの道は、ただではない


def test_c_way_back_in_is_chosen_after_the_time_until_full() -> None:
    """[c][d] (h10)「台の時間は、相手が満杯になるまでの見込みまでは数えない」を当ててから、入り直す道の通り方を選ぶ。
    印 I の場面（w038）で、満杯まで 300 s、y = 12 の組が解けるまで 200 s。③ 渡って手前から相手の後ろ 29.185 へ:
    道 10 + 44 + 29.185 = 83.185 m → 166.37 s。待つ = 200 − (10 + 44 + 11.235) ÷ 0.5 = 200 − 130.47 = 69.53 s →
    max(300, 166.37 + 69.53 = 235.9) = 300.0 s。頼む方（台 0 s・人 8.06 s）は 300 + 8.06 = 308.06 s → 待つ方の 300.0 s。
    （着くまでの道のり 54 m を引かないと、待つ = 177.53 s で 343.9 s になり、頼む方の 308.06 s を選ぶ。）"""
    w = W.lane_world(W.phys_real("w038", "kg20"), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 0, 3.2, [30.0, 30.25], 6000 * W.RATE, w.box_kg - 300 * W.RATE)
    W.walker(w, 1, 3.2, [12.0], 200 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [12.0], 200 * W.RATE, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.25)
    traffic.begin_tick(w, 0.5)
    got = {c.key[:3]: c.cost_s for c, _j in early._ahead(w, w.traffic, 0, 2, 0, 30.0, 30.0, 30.25, 1.0, 300.0)}
    assert got[("go_round", 40.0, 0.0)] == pytest.approx(300.0, abs=1e-6)
