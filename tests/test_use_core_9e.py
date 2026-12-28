"""core.py の、1 度も通らなかった行（R/fc/unexecuted.md）を、置いた世界で直に呼ぶ確かめ（書き手 daily-command-list-9e。
2026-12-23。66 の頼み）。実装 B の中の覚え（w.traffic）を読み書きするので、場面のテスト（R/scenes/tests）には
置かず、ここに置く。**書いただけで、まだ 1 度も回していない**（機械の決まり）。

期待値は、要件の文（R/plan/head.md §2）からの手計算。世界は tests/_world15.py の 60 × 40 m の垣根・畝間 2.5 m
（通路 2 は中心 x = 5.0・面 3.95 と 6.05）。機体 w132（幅 1.32・全長 2.023。横の範囲 1.5115）は、寄った人
1 人の横も通れない（0.9 + 1.32 + 0.3 = 2.52 > 2.5）。箱 1 つの横は通れる（0.864 + 1.32 + 0.3 = 2.484）。
両側の箱の間は通れない（0.864 × 2 + 1.32 = 3.048）。人 0.79 m/s（1 tick に 0.395 m）。
回し方: cd R/implB/work2 && PYTHONPATH=. <python> -m pytest -q -p no:cacheprovider tests/test_use_core_9e.py
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.models.field import Coordinate
from src.domain.ports import PhysicsParams
from src.sim_rt import traffic
from src.sim_rt.state import P, World
from src.sim_rt.traffic import core


def _w132(r: int = 1) -> tuple[PhysicsParams, World, core.TrafficState]:
    phys = W.phys_fix(8, W.W132)
    w = M.free_world(phys, "vsp_r25", r)
    tr = w.traffic
    assert tr is not None and tr.rules.band(0) == pytest.approx(1.5115)
    return phys, w, tr


def _go(w: World, tr: core.TrafficState, a: Coordinate, b: Coordinate) -> tuple[int, int]:
    """台 0 を a から b へ動かした事にして、(m2) の確かめを呼ぶ。0.5 m 取れなかった (人, 箱) の数を返す。"""
    w.robots[0].pos = b
    core.moved(w, tr, 0, a, b)
    return tr.n_forced, tr.n_forced_crate


def test_m2_forced_person_counts_once_per_pass() -> None:
    """427・429 行。(m2) 通る 1 回につき、人 1 人を 1。人 1 が左の面 (3.95, 20)。台が y = 18 → 19 へ動くと、
    人は横の範囲の中（|20 − 19| = 1 ≤ 1.5115）で、幅の式が破れる（2.52 > 2.5）→ 1。同じ通りの次の動き
    （19 → 19.25）は増えない。25 へ抜け（|20 − 25| = 5 > 1.5115。通りの終わり）、21 へ戻る（2 度めの通り）→ 2。"""
    _, w, tr = _w132()
    W.place(w, 1, (3.95, 20.0))
    assert _go(w, tr, (5.0, 18.0), (5.0, 19.0)) == (1, 0)
    assert _go(w, tr, (5.0, 19.0), (5.0, 19.25)) == (1, 0)
    assert _go(w, tr, (5.0, 19.25), (5.0, 25.0)) == (1, 0)
    assert _go(w, tr, (5.0, 25.0), (5.0, 21.0)) == (2, 0)


def test_m2_forced_crates_count_once_per_pass() -> None:
    """428・430 行。箱も同じ。両側の面の y = 20 に箱（3.048 > 2.5）。台が 18 → 19 → 箱 2 つで 2。次の動きは増えない。"""
    _, w, tr = _w132()
    w.ground.append(W.crate(0, (3.95, 20.0)))
    w.ground.append(W.crate(1, (6.05, 20.0)))
    assert _go(w, tr, (5.0, 18.0), (5.0, 19.0)) == (0, 2)
    assert _go(w, tr, (5.0, 19.0), (5.0, 19.25)) == (0, 2)


def test_m2_crates_left_where_loaded_are_not_counted_when_leaving() -> None:
    """423 行。(h1) ③ 積んだ所（y = 20）に残る箱（両側の面の y = 20）から離れる向きは、見ない: 20 → 20.5 は 0。
    近づく向き（20.5 → 20.25）は見る → 箱 2 つで 2。"""
    _, w, tr = _w132()
    w.ground.append(W.crate(0, (3.95, 20.0)))
    w.ground.append(W.crate(1, (6.05, 20.0)))
    w.robots[0].pos = (5.0, 20.0)
    core.loaded_at(w, 0, (5.0, 20.0))
    assert _go(w, tr, (5.0, 20.0), (5.0, 20.5)) == (0, 0)
    assert _go(w, tr, (5.0, 20.5), (5.0, 20.25)) == (0, 2)


def test_p4_asked_person_does_not_stand_still_for_the_yield_time() -> None:
    """455 行。(p4) 頼まれている間は、よける時間でも止まらない。標準 κ3 の台 0 が通路 2 の y = 10。人 1 は (3.95, 20)
    で摘んでいて、よける時間が 5 s 残る。頼みが無ければ: 手を止める（True）。残り 4.5 s・「よける」0.5 s。
    台 0 から y = 25 へ道を空けるよう頼まれていれば: 止まらない（False）。残りも「よける」も変わらない。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 1)
    tr = w.traffic
    assert tr is not None
    W.enter(w, 0, (5.0, 10.0))
    W.place(w, 1, (3.95, 20.0))
    traffic.begin_tick(w, 0.5)
    assert tr.at.get(0) is not None
    p = w.pickers[1]
    tr.hold_s[1] = 5.0
    assert core.hold(w, 1, 0.5) is True
    assert (tr.hold_s[1], p.phase_s[P.YIELD]) == (4.5, 0.5)
    tr.ask[1] = (0, tr.tick, 25.0)
    assert core.hold(w, 1, 0.5) is False
    assert (tr.hold_s[1], p.phase_s[P.YIELD]) == (4.5, 0.5)


@pytest.mark.parametrize("y_end, ends_inside, expect", [(10.0, True, []), (40.0, False, [0])])
def test_p5_vehicle_at_the_end_of_its_way_has_no_way_ahead(y_end: float, ends_inside: bool,
                                                         expect: list[int]) -> None:
    """578・609 行。(p5) w132 の台 0 が通路 2 の y = 10 にいる。人 1 が、奥の枕地 (3.95, 40) から通路へ入り、
    通路を抜けて拠点 (0, 0) へ歩く（1 歩めは 39.605。歩く先は通路の外 → 比べる時の行く先は、出る端 y = 0）。
    - 台の道の終わりが y = 10（もう着いている）: 行く手を持たない → 待たせない（[]）。
    - 台の道が奥の出口 y = 40 まで: 行く手 10〜40。人は、寄っても横を通れない機体（2.52 > 2.5）の行く手に
      新しく入る。歩く先は通路の外なので、入っても進めない → 比べずに待つ（[0]）。"""
    _, w, tr = _w132()
    W.enter(w, 0, (5.0, 10.0))
    traffic.begin_tick(w, 0.5)
    k = core.key_of(tr.rules, w.lane_pitch, (5.0, 10.0))
    assert k is not None and tr.at.get(0) == k
    tr.path[0] = core.Ahead(k=k, y_end=y_end, ends_inside=ends_inside, task_s=10.0, tick=tr.tick)
    assert core.cut_hit(w, tr, 1, (3.95, 40.0), (3.95, 39.605), (0.0, 0.0)) == expect


@pytest.mark.parametrize("other_car", [True, False])
def test_p4_asked_person_does_not_walk_in_beside_another_vehicle(other_car: bool) -> None:
    """659 行。(p4)(p1) 道を空けに歩く人も、ほかの台の横の範囲へ、幅の式が破れる形では入らない。w132。
    台 0 は手前の入口 (5, 0) で、通路 2 を奥 y = 40 まで行く手に持ち、人 1（左の面 (3.95, 16.8)）に、y = 14 へ
    道を空けるよう頼んでいる。人の 1 歩は 16.8 − 0.395 = 16.405。
    - ほかの台 1 が通路 2 の y = 15 にいる（横の範囲 13.4885〜16.5115）: 16.405 はその中で、2.52 > 2.5 →
      歩けない。位置は 16.8 のまま。「道を空けに歩けなかった tick」に今の tick を控える。
    - 台 1 がいない: 16.405 へ歩く。控えない。
    どちらも、道を空けている間なので、相は進めない（True）。道を空けた回数は、歩いた時だけ 1（1 歩も動けない人は数えない）。"""
    phys, w, tr = _w132(2)
    if other_car:
        W.enter(w, 1, (5.0, 15.0))
    w.robots[0].pos = (5.0, 0.0)
    W.place(w, 1, (3.95, 16.8))
    traffic.begin_tick(w, 0.5)
    k = core.key_of(tr.rules, w.lane_pitch, (5.0, 15.0))
    assert k is not None
    tr.path[0] = core.Ahead(k=k, y_end=40.0, ends_inside=False, task_s=0.0, asked=True, tick=tr.tick)
    tr.ask[1] = (0, tr.tick, 14.0)
    assert core.blocked(w, 1, phys, 0.5) is True
    assert tr.n_step_back == (0 if other_car else 1)
    if other_car:
        assert W.at(w.pickers[1].pos, 3.95, 16.8) and tr.jam.get(1) == tr.tick
    else:
        assert W.at(w.pickers[1].pos, 3.95, 16.405) and 1 not in tr.jam
