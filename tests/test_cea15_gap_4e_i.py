"""印 I（書き手 4e）: 入り直す道の「待つ」見込みは、そこへ着くまでの走る時間を、今の所から引く（(h5)・(h9)）。

置き方（71 の s3 の F）: w038（kg20・横の範囲 0.765）・畝間 2.0・通路 2（中心 4.0）・畝の長さ 40 m・台 0.5 m/s。
台 0 は (4, 30) で、相手（人 0、面 3.2 の 30.0 → 30.25 を摘む。満杯まで 60 s）の先の側にいる。人 1 (3.2, 12)・
人 2 (4.8, 12) は、向かい合って房 1 つ（6000 s 分）を摘む → 組が解けるのは、摘み終える 6000 s（(h9)）。
③ の渡って入り直す道: 奥の枕地へ 40 − 30 = 10 m、渡る 2 × 2.0 + 40 = 44 m、手前の入口 0 から、組の横の範囲の
始まり 12 − 0.765 = 11.235 まで。着くまで (10 + 44 + 11.235) ÷ 0.5 = 130.47 s。待つ = 6000 − 130.47 = 5869.53 s。
② の同じ入口から入り直す道: 手前の枕地へ 30 m、入口から 11.235 m。着くまで 82.47 s。待つ = 5917.53 s。
相手の後ろの待つ所は 30.0 − 0.765 − 0.05 = 29.185。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import early
from src.sim_rt.traffic.est import wait_place


def _scene():
    w = W.lane_world(W.phys_real("w038", "kg20"), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 0, 3.2, [30.0, 30.25], 6000 * W.RATE, w.box_kg - 60 * W.RATE)
    W.walker(w, 1, 3.2, [12.0], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [12.0], 6000 * W.RATE, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.25)
    traffic.begin_tick(w, 0.5)
    return w


def test_i_wait_on_the_way_back_in_subtracts_the_run_from_here(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _scene()
    tr = w.traffic
    legs = dict((h, c) for h, c, _p in early._legs(w, tr, 0, 2, 0.0, 29.185, 0, lead_m=54.0))
    assert legs["wait"] == pytest.approx(5869.53, abs=1e-6)
    seen: list[dict] = []
    real = wait_place.ahead_options

    def spy(*a, **k):
        seen.append(k)
        return real(*a, **k)
    monkeypatch.setattr(early.wait_place, "ahead_options", spy)
    early._ahead(w, tr, 0, 2, 0, 30.0, 30.0, 30.25, 1.0, 60.0)
    # どちらの入り直す道も、いちばん小さい通り方は「頼む」（台 0 s・人 8.06 s）で、待つより小さい
    assert seen and all(k["behind_car_s"] == 0.0 and k["round_behind_car_s"] == 0.0 for k in seen)
    # 「待つ」だけを見れば、② は 5917.53 s・③ は 5869.53 s（出る道 + 渡る分を引く）
    two = dict((h, c) for h, c, _p in early._legs(w, tr, 0, 2, 0.0, 29.185, 0, lead_m=30.0))
    assert two["wait"] == pytest.approx(5917.53, abs=1e-6)
