"""15-4 の 1 周目の照らしで「文と違う」と出た 4 つ（一覧の 10〜13）。値は要件の文（head.md）からの手計算（書き手 11。2026-12-23）。

台 0.5 m/s・人 0.79 m/s・畝 40 m。幅 0.38 × 0.53 m（横の範囲 b = 0.765）は畝間 2.0 m、幅 1.32 × 2.023 m（b = 1.5115）は 2.5 m。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import cars, loss
from src.sim_rt.traffic.cars import Job
from tests import _world15 as W


def _world(size: tuple[float, float], training: str) -> World:
    """人はみな終わり、台はみな用が無い世界。"""
    w = W.lane_world(W.phys_fix(1, size), training, r=2)
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for q in w.pickers:
        q.phase = P.DONE
    return w


@pytest.mark.parametrize("who", ["次の房へ歩く人", "運んで戻る人", "道を空けた後に戻る人"])
def test_p5_person_is_compared_as_standing_and_picking_where_they_go(who: str) -> None:
    """(p5) 人が行く手に入るかの比べでは、その人は、行く先（次の房・戻る元の位置）に立って摘む人。3 つとも、行く先は
    左の面の y = 20、摘む残りは 75 s 分で、その後の房は無い。向かい (4.8, 20) の人 2 は 6,000 s 摘む。
    左右の人の間は 2.18 m > 2.0 m で通れない。人 1 が摘み終える 75 s で解ける。台 0 は (4, 5) から奥へ。組の
    横の範囲の始まり 19.235 まで 14.235 m = 28.47 s → 台が待つのは、3 つとも 75 − 28.47 = 46.53 s。"""
    w = _world((0.38, 0.53), "vsp_r20")
    W.enter(w, 0, (4.0, 5.0))
    W.walker(w, 2, 4.8, [20.0], 6000.0 * W.RATE, 0.0)
    W.walker(w, 1, 3.2, [20.0], 75.0 * W.RATE, 0.0)
    p, tr = w.pickers[1], w.traffic
    p.pos = (3.2, 23.0)
    if who == "次の房へ歩く人":
        p.phase, p.pick_left = P.MOVING, 0.0
    elif who == "運んで戻る人":                              # 房の途中で満杯になった人: 残りを摘みに戻る
        p.phase, p.home = P.SELF_RETURN, (3.2, 20.0)
    else:
        tr.displaced[1] = (3.2, 20.0)
    leg = loss.leg(w, tr, 0, 2, 5.0, 40.0, ghost=(1, 20.0, True, 2))
    assert leg.blocked
    assert leg.wait_s == pytest.approx(46.53, abs=1e-3)


@pytest.mark.parametrize("pick_s, wait", [(50.0, 3.53), (40.0, 0.0)])
def test_h15_way_back_subtracts_the_headland_drive_from_the_wait(pick_s: float, wait: float) -> None:
    """(h5)「枕地を走って入口へ着くまでの分も、同じに引く」・(h15) 余分 = 反対へ出る道の見込み − 今の道の見込み。
    台 0 は通路 2 の (4, 10) から奥へ出て、通路 4 の (8, 20) へ行く道: 30 + 4 + 20 = 54 m = 108 s。
    - 手前へ出る道: 10 + 4 + 20 = 34 m = 68 s。通路 4 の y = 10 に、向かい合う 2 人（1 人は pick_s で終わり、1 人は
      6,000 s）。範囲の始まり 9.235 まで 10 + 4 + 9.235 = 23.235 m = 46.47 s。待つ = pick_s − 46.47（0 より小さければ 0）。
    - 頼む方は、人が 1.53 m 歩いて戻るだけで 3.87 s を超えるので、選ばれない。もう 1 つの道は 148 s で長い。
    余分 = 68 + 待つ − 108。"""
    w = _world((0.38, 0.53), "vsp_r20")
    W.enter(w, 0, (4.0, 10.0))
    W.walker(w, 1, 7.2, [10.0], pick_s * W.RATE, 0.0)
    W.walker(w, 2, 8.8, [10.0], 6000.0 * W.RATE, 0.0)
    pts = [(4.0, 10.0), (4.0, 40.0), (8.0, 40.0), (8.0, 20.0)]
    got = cars._reverse_extra(w, w.traffic, 0, Job((8.0, 20.0)), pts, True)
    assert got == pytest.approx(68.0 + wait - 108.0, abs=1e-3)


@pytest.mark.parametrize("face", ["人", "箱", None])
def test_h9_stop_estimate_sees_people_and_crates_outside_the_group(face: str | None) -> None:
    """(h9) ②(h15) 台が止まった時に出す見込みも、空けに歩く人が、組の外の向かいの人・箱のために止められるなら ∞。
    台 0 は (4, 20) から奥へ。止める組は、左の人 1（19.45）と、右の人 2（20.965。ロボットを待って立つので ∞）: 差 1.515 ≤
    2b = 1.53。台は 20.2 で両方の横に入るので、20.0 で止まる。
    - 人 1 は、台 1 に頼まれて 19.30 へ歩く: 0.15 ÷ 0.79 = 0.190 s。人 2 との差 1.665 > 1.53 で、着けば通れる。
      その間に台が走っても 20.095、横の範囲の先は 20.860 < 20.965 で、人 2 は入らない → 見込みは 0.190 s。
    - 行く先 19.30 は、まだ台の横の範囲（19.235〜）の中なので、離れて行く人でも、向かいを見る（決め。一覧の 15）。右の 19.25 に
      人か箱がいれば、台の横の範囲の中（組の範囲 20.2 − 0.765 = 19.435 からは外）→ 人 1 は止められ、∞。"""
    w = _world((0.38, 0.53), "vsp_r20")
    W.enter(w, 0, (4.0, 20.0))
    W.walker(w, 1, 3.2, [19.45], 6000.0 * W.RATE, 0.0)
    W.place(w, 2, (4.8, 20.965), 0.0, P.WAITING)
    if face == "人":
        W.walker(w, 3, 4.8, [19.25], 6000.0 * W.RATE, 0.0)
    elif face == "箱":
        w.ground.append(W.crate(1, (4.8, 19.25)))
    tr = w.traffic
    tr.ask[1] = (1, tr.tick, 19.30)
    tr.at[1], w.robots[1].pos = 2, (4.0, 30.0)
    y, why, who, crates, _, _ = cars._sweep(w, tr, 0, 2, 20.0, 20.25, 40.0)
    assert (y, why, sorted(who), crates) == (20.0, "person", [1, 2], [])
    got = cars._held_s(w, tr, 0, 2, 20.0, 40.0, who, crates, frozenset())
    assert got == (pytest.approx(0.15 / 0.79, abs=1e-3) if face is None else math.inf)


@pytest.mark.parametrize("pick_s, held_s, wait", [(85.0, 70.0, 26.59), (87.0, 60.0, 20.53)])
def test_h15_way_back_takes_the_larger_of_people_and_vehicles(pick_s: float, held_s: float, wait: float) -> None:
    """(h5)(h15) 枕地から入る通路では、人のために失う秒と、ほかの台を待つ秒は、大きい方（足さない）。
    台 0 は通路 2 の (4, 10) から、通路 4 の (8, 30) へ。今の道 30 + 4 + 10 = 44 m = 88 s。手前へ出る道 10 + 4 + 30 = 44 m = 88 s。
    - 台 1 は (8, 10) で止まっている（止まった時の見込み held_s）。その横に人 1 がいて、並ぶと 0.9 + 0.38 + 0.5 + 0.38 + 0.3 =
      2.46 > 2.0 で通れない。離れるまで held_s + 1.53 ÷ 0.5 = held_s + 3.06 s。範囲の始まり 9.235 まで 23.235 m = 46.47 s。
      70 s なら 26.59 s、60 s なら 16.59 s 待つ。
    - y = 20 に向かい合う 2 人（1 人は pick_s で終わる）。範囲の始まり 19.235 まで 33.235 m = 66.47 s。
      85 s なら 18.53 s、87 s なら 20.53 s 待つ。
    待つ = 大きい方。頼む方は、台の秒（大きい方の決まりで、26.59・16.59 s 以上）+ 人 8.06 s（2.0 歩く + 1.0 余り + 3.06 通る +
    2.0 戻る）で長い。奥から入る道は 10 + 4 + 40 + 10 = 64 m = 128 s で長い。"""
    w = _world((0.38, 0.53), "vsp_r20")
    W.enter(w, 1, (8.0, 10.0))
    W.enter(w, 0, (4.0, 10.0))
    W.walker(w, 1, 7.2, [10.0], 6000.0 * W.RATE, 0.0)
    W.walker(w, 2, 7.2, [20.0], pick_s * W.RATE, 0.0)
    W.walker(w, 3, 8.8, [20.0], 6000.0 * W.RATE, 0.0)
    tr = w.traffic
    tr.wait_est[1] = (held_s, tr.tick)
    pts = [(4.0, 10.0), (4.0, 40.0), (8.0, 40.0), (8.0, 30.0)]
    got = cars._reverse_extra(w, tr, 0, Job((8.0, 30.0)), pts, True)
    assert got == pytest.approx(wait, abs=1e-3)
