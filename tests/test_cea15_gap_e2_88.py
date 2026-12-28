"""(h15) 台が離れるまでの見込みの「相手の満杯を待って止まっている台」（一覧 84・88）。書き手 daily-command-list-e2。

文: 「通路の中で、相手の満杯を待って止まっている台は、満杯までの残り + 交換の残り」「走っている台は、この最後の項だけ
になる」「その相手のために、同じ通路の中の待つ所へ動く間も続ける」。

場面（幅 0.60・全長 0.80・畝間 2.0。通路 2 の中心 x = 4.0）: 台 0 が通路 2 の中で人 1 の満杯を待つ。人 1 は面 4.8 で、
今の房を摘み続け（1 房 600 s ぶん）、箱は満杯まで 600 s。動かす順は本物の engine.step と同じ（tick の頭 → 人 → 配車 →
台）で、配車が見込んだ場所 goal を替える所だけを、手で置く。

手計算に使う値: 横の範囲 0.80 ÷ 2 + 0.5 = 0.9 m、速さ 0.5 m/s（1 tick に 0.25 m）、交換 10 s、待つ所は、相手の摘む範囲の
端から 0.9 + 0.05 = 0.95 m。最後の項は、ふだんは 0.9 × 2 ÷ 0.5 = 3.6 s。待つ台のいる側へ走って来る台は、すれ違える所
までの道のり ÷ 0.5。台 2 台は 0.6 + 0.6 + 0.5 + 0.3 × 2 = 2.3 m > 2.0 m で、通路の中ではすれ違えないので、枕地まで。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import fleet
from src.sim_rt.traffic.core import key_of
from tests import _world15 as W

LAST = 3.6                                       # 横の範囲 × 2 を走る秒
CHANGE = 10                                      # goal を替える tick


def _run(y0: float, ys: list[float], to: tuple[float, float],
         n: int) -> list[tuple[float, float | None]]:
    """tick ごとの (台 0 の y, 台 1 から見た、台 0 が離れるまでの見込み〈通路の外なら None〉)。台 0 は y0 から、人 1 の
    先頭の房へ向かう。CHANGE の tick の配車で、見込んだ場所を to に替える。台 1 は、枕地 y = 0 の側で待つとして見る。"""
    phys = W.phys_fix(1, (0.60, 0.80))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    w.robots[0].serving = None
    W.enter(w, 0, (4.0, y0))
    W.walker(w, 1, 4.8, ys, 600.0 * W.RATE, w.box_kg - 600.0 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.8, ys[0])
    tr = w.traffic
    assert tr is not None
    out: list[tuple[float, float | None]] = []
    for t in range(1, n + 1):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (t - 1) * 0.5, 0.5)
        if t == CHANGE:
            r.goal = to
        agents.step_robot(w, 0, phys, 0.5)
        inside = key_of(tr.rules, w.lane_pitch, r.pos) is not None
        out.append((r.pos[1], fleet._leave_s(w, tr, 0, 1, 0.0, [0]) if inside else None))
    return out


def _waiting(t: int) -> float:
    """tick t の終わりの、満杯を待つ台の見込み: 満杯までの残り 600 − 0.5 t + 交換 10 + 最後の項。"""
    return 600.0 - 0.5 * t + 10.0 + LAST


def test_h15_car_leaving_the_aisle_for_another_one_is_not_waiting_for_the_partner() -> None:
    """見込んだ場所が、隣の通路（面 8.8）へ替わった台は、枕地 0 へ走って出て行く。もう満杯を待って止まっていない。
    - 待つ所 = 10.5 − 0.95 = 9.55。9.0 から 3 tick で着く。4〜9 tick は、満杯を待つ見込み（この場面で、控えが効いている
      事を見る。4 tick で 611.6 s）。
    - 10 tick 目の配車の後に走り出す。t tick の終わりの y = 9.55 − 0.25 × (t − 9)。11 tick 目から枕地の手前（47 tick で
      0.05）まで、見込みは y ÷ 0.5 だけ（11 tick で 9.05 ÷ 0.5 = 18.1 s。満杯までを数えると 600 s を超える）。48 tick で枕地。"""
    rows = _run(9.0, [10.5, 11.0], (8.8, 10.5), 48)
    for t in range(4, CHANGE):
        assert rows[t - 1] == (pytest.approx(9.55), pytest.approx(_waiting(t))), t
    for t in range(CHANGE + 1, 48):
        y = 9.55 - 0.25 * (t - 9)
        assert rows[t - 1] == (pytest.approx(y), pytest.approx(y / 0.5)), t
    assert rows[47] == (pytest.approx(0.0), None)


def test_h15_car_moving_to_a_new_waiting_place_in_the_same_aisle_keeps_waiting() -> None:
    """見込んだ場所が、同じ通路の先（20.0）へ替わった台は、待つ所へ動く間も、満杯を待つ台のまま。
    - 台は相手の先の側。待つ所 = 次の房 12.5 + 0.95 = 13.45。14.0 から 3 tick で着く。
    - 10 tick 目の配車の後、20.0 + 0.95 = 20.95 へ走る。7.5 m ÷ 0.25 = 30 tick で、39 tick の終わりに着く。t tick の終わりの
      y = 13.45 + 0.25 × (t − 9)。
    - 走る間も、着いた後も、見込みは満杯までの残り + 10 + 3.6（枕地 0 から離れる向きなので、最後の項は 3.6 s のまま）。"""
    rows = _run(14.0, [12.0, 12.5], (4.8, 20.0), 45)
    for t in range(4, 46):
        y = 13.45 if t < CHANGE else min(20.95, 13.45 + 0.25 * (t - 9))
        assert rows[t - 1] == (pytest.approx(y), pytest.approx(_waiting(t))), t
