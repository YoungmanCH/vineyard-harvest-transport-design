"""決め D2（判断と采配の最適化 2026-12-23。下書き R/plan/head.md (h10)）: 相手が、向かうその台に止められて歩けない間、
候補（①②③）ごとの満杯まで = その候補の道を進んで、台が相手の次の歩き（今の所〜次の房の区間）に当たらなくなるまでの秒
（unblock_s）+ 箱の残り ÷ 摘む速さ（書き手 4e。期待は文と寸法だけからの手計算。入口の形は 71 が決めた
unblock_s(y_car, y_partner, y_next, y_dest, band, speed, headland)。中の式は見ていない）。

W132（横の範囲 1.5115）・畝間 2.5・通路 0〜40・台 0.5 m/s。台 (5, 21.0)。相手は (3.95, 20.0) で房を摘み終え、次の房 20.5 へ
歩こうとして止められている（歩き = [20.0, 20.5]）。摘み進む向きは +y。見込んだ場所 22.5、箱の残り ÷ 摘む速さ = 60 s。
+y へ進んで当たらなくなるのは、台の y − 1.5115 > 20.5、つまり y > 22.0115 になった時。
- ① 待つ所 22.5 + 1.5115 + 0.05 = 24.0615 へ: (22.0115 − 21.0) ÷ 0.5 = 2.023 s。満杯まで 62.023 s。
- ② 相手のいる側を通って、摘み終えた側の枕地 0 へ出る: 文「② は、相手のいる側を通って枕地へ出るまで」→ 21.0 ÷ 0.5 =
  42.0 s。満杯まで 102.0 s（相手の後ろ 18.4885 を過ぎた所 5.023 s ではない。② の相手は、台が出るまで道を空けている）。
- ③ 先の枕地 40 へ: 相手の範囲から離れる 2.023 s が、枕地へ出る 38 s より早い → 2.023 s。満杯まで 62.023 s。
- ① で台がもう待つ所 24.0615 にいて、相手 (22.5) の次の房 22.6 が横の範囲（22.55 から）に入る: 動かないので ∞。
一覧 29（端の近く）: 相手 38.0 → 次の房 39.0、台 38.8。③ 先の枕地 40 へ: 離れるには 39.0 + 1.5115 = 40.5115 まで要り、
  枕地 40 より先 → 文「③ は、離れるか、先の枕地へ出るかの早い方」で、枕地へ出る (40 − 38.8) ÷ 0.5 = 2.4 s（∞ ではない）。
一覧 30（歩きの途中に台）: 相手 20.0 → 次の房 24.0（房の間が広い）、台 22.0。台は次の房から 2.0 > 1.5115 離れているが、
  歩き [20, 24] に当たる。① 待つ所 27.0 へ: 24.0 + 1.5115 − 22.0 = 3.5115 m ÷ 0.5 = 7.023 s（0 ではない）。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est.wait_place import unblock_s

BAND, V, REST = 1.5115, 0.5, 60.0


@pytest.mark.parametrize("y_dest, headland, want", [
    (24.0615, False, 2.023),     # ① 待つ所へ進む
    (0.0, True, 42.0),           # ② 摘み終えた側の枕地へ出る
    (40.0, True, 2.023),         # ③ 先の枕地へ（離れる方が早い）
])
def test_d2_unblock_seconds_for_each_option(y_dest: float, headland: bool, want: float) -> None:
    s = unblock_s(21.0, 20.0, 20.5, y_dest, BAND, V, headland)
    assert s == pytest.approx(want, abs=1e-6)
    assert s + REST == pytest.approx(want + REST, abs=1e-6)     # 満杯まで（62.023・102.0・62.023）


def test_d2_unblock_is_infinite_when_the_vehicle_already_waits_and_still_holds_the_partner() -> None:
    assert math.isinf(unblock_s(24.0615, 22.5, 22.6, 24.0615, BAND, V, False))


def test_29_going_out_to_the_far_headland_frees_the_partner_near_the_row_end() -> None:
    assert unblock_s(38.8, 38.0, 39.0, 40.0, BAND, V, True) == pytest.approx(2.4, abs=1e-6)


def test_30_vehicle_on_the_walk_between_two_bunches_still_holds_the_partner() -> None:
    assert unblock_s(22.0, 20.0, 24.0, 27.0, BAND, V, False) == pytest.approx(7.023, abs=1e-6)
