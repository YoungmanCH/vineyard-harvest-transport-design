"""(h15) の、止めている台が「止まっている」時の見込み（決め c と、満杯を待つ台の決め）と、(h11) の「見ない相手も組に
入れる」の、場面のテスト。

(h15)「台が離れるまでの見込み」= 荷役の残り + 止まっている分 + 横の範囲 × 2 を走る時間。止まっている分は、
- 人・箱のために止まっている台: 止まった時に選んだ方（待つ・道を空けてもらう）で、台が止まっている時間（決め c）。
  止まった時の値で固定し、毎 tick 出し直さない。
- 通路の中で相手の満杯を待って止まっている台: 満杯までの残り + 交換の残り（決め 2026-12-23）。

今ある (h15) のテストは、荷役の途中の台（busy_s）だけを見る。期待値は、計画書 §2 の要件の文と寸法からの手計算
（docstring の式）。コードを動かして出た値は写していない。見るのは、台の位置と記録の列だけ。
畝間 2.0 m の通路 2（中心 x = 4.0・面 3.2 と 4.8）・畝の長さ 40 m・台 0.5 m/s（1 tick 0.25 m）・人 0.79 m/s
（1 tick 0.395 m）。台は 2 台。台 1 が、通路の中で止まっている台。台 0 が、待つか回るかを決める台。
b = 横の範囲（(w5) 全長 ÷ 2 + 0.5）: w038 = 0.38 × 0.53 m は 0.765、w060 = 0.60 × 0.89 m は 0.945。
w038 は 2 台が並べる（1.86 ≤ 2.0）が、人の横では並べない（寄っても 0.9 + 0.38 + 0.88 + 0.3 = 2.46 > 2.0）。
w060 は並べない（2 × 0.60 + 1.1 = 2.30 > 2.0。中心の差が 0.89 + 0.5 = 1.39 以内で並ぶ）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World

W038, W060 = (0.38, 0.53), (0.60, 0.89)
LONG = 6000.0 * W.RATE                          # 6,000 s 摘み続ける量


def _world(size: tuple[float, float], weight: float = 1.0) -> tuple[World, PhysicsParams]:
    """畝間 2.0 m・2 台（みな拠点・用事なし）。人はみな終えている（使う人だけ、後で置く）。"""
    phys = W.phys_fix(1, size)
    assert phys.traffic is not None
    phys = phys.model_copy(update={"traffic": phys.traffic.model_copy(update={"person_time_weight": weight})})
    w = W.lane_world(phys, "vsp_r20", r=2)
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for q in w.pickers:
        q.phase = P.DONE
    return w, phys


def _tick(w: World, phys: PhysicsParams, n: int, pids: list[int], goals: dict[int, tuple[float, float]],
          pickup: bool = False) -> None:
    """n 番めの tick: 人 pids → 台（番号順。goals に無い台は動かさない）。pickup なら、台 1 は配車の用事で動く。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    for rid, goal in sorted(goals.items()):
        w.robots[rid].pos, _ = traffic.drive(w, rid, goal, 0.25, stop=0.0)
    if pickup:
        agents.step_robot(w, 1, phys, 0.5)


def test_h15_inside_counts_a_vehicle_that_asked_by_the_time_it_really_stops() -> None:
    """決め c（道を空けてもらう方）。w038。通路の中で、前の台が、頼んだ人のどくのを待って短く止まっている時。
    台 1 (4, 10) は (4, 39) へ。人 1 (3.2, 10.8) と人 2 (4.8, 10.8) は 6,000 s 摘み続け、間を通れない
    （0.9 + 0.38 + 0.9 = 2.18 > 2.0。横の範囲の始まり 10.8 − 0.765 = 10.035 < 次の 10.25）→ 台 1 は 10.0 で止まる。
    - 台 1 が選ぶ方: 待つ = 6,000 s 近く。頼む = 1 人が 2b + 0.05 = 1.58 m 先の 12.38 へ歩く 2.0 s 分の遅れ + その人が失う
      十数 s。回る = 10 + 2 + 40 + 2 + 1 = 55 m で、今の道 29 m より 52 s 長い。→ 頼む。
    - 頼むのは 1 tick 目（台は人の後に動く）→ 台 1 は 1 tick 目だけ止まる。2 tick 目に人は 10.8 + 0.395 = 11.195 にいて、
      台 1 の次の 10.25 の横の範囲（〜11.015）の先に出ている。その後も、人（0.79 m/s）は台（0.5 m/s）より速く、範囲の
      先にいるまま、2 人が 1.58 m > 2b 離れる → 台 1 は n tick 目に 10 + 0.25 (n − 1)。
    台 0 (4, 8.25) は (4, 30) へ。人 3 (3.2, 9.25) が台 1 の横（差 0.75 ≤ 0.765）にいて、台 0 の次の 8.5 で、台 0 の横にも
    入る（9.25 − 0.765 = 8.485）→ 台 0 は台 1 のために 8.25 で止まる（人 3 と人 2 は 1.55 > 2b = 1.53 で、組でない）。
    - 台 1 が離れるまでの見込み = 止まっている時間（どう測っても、人が歩き終える 2.0 s + 余り 1.0 s = 3.0 以下）+
      2 × 0.765 ÷ 0.5 = 3.06 → 6.06 s 以下。
    - 手前へ出て回る余分 = いちばん短くても、出て戻る 2 × 8.25 ÷ 0.5 = 33 s。→ 待つ。
      （「待つ」の方の見込み 6,000 s や ∞ を使うと、奥から入る道の余分 (8.25 + 2 + 40 + 2 + 10 − 21.75) ÷ 0.5 = 81 s より
      長くなり、後退してしまう。）
    期待: 台 0 は 1・2 tick 目に 8.25（2 tick 目は、台 1 より先に動く）。2 tick 目に台 1 が 10.25 へ進むと、人 3 は台 1 の
    横から出る（差 1.0）→ 3 tick 目に 8.5。台 0 が台のために待った秒 1.0・1 回、引き返し 0。"""
    w, phys = _world(W038)
    W.enter(w, 1, (4.0, 10.0))
    W.enter(w, 0, (4.0, 8.25))
    for pid, pos in ((1, (3.2, 10.8)), (2, (4.8, 10.8)), (3, (3.2, 9.25))):
        W.place(w, pid, pos, kg=LONG)
    for n in range(1, 4):
        _tick(w, phys, n, [1, 2, 3], {0: (4.0, 30.0), 1: (4.0, 39.0)})
        assert W.at(w.robots[1].pos, 4.0, 10.0 + 0.25 * (n - 1)), (n, w.robots[1].pos)
        assert W.at(w.robots[0].pos, 4.0, 8.25 if n <= 2 else 8.5), (n, w.robots[0].pos)
    st = W.stats(w)
    assert (st.vehicle_wait_s, st.n_vehicle_waits) == (pytest.approx(1.0), 1)
    assert (st.n_retreat, st.n_retreat_served, st.n_forced, st.n_step_back) == (0, 0, 0, 1)


def test_h15_before_entering_counts_a_vehicle_that_asked_by_the_time_it_really_stops() -> None:
    """決め c（道を空けてもらう方）。w060（すれ違えない）。通路に入る前に、入口を選ぶ時。
    台 1 (4, 10) は、手前の枕地 (4, 0) へ出て来る。人 1 (3.2, 9)・人 2 (4.8, 9) は 6,000 s 摘み続け、間を通れない（0.9 + 0.60 +
    0.9 = 2.4。範囲の始まり 9 + 0.945 = 9.945）→ 台 1 は 10.0 で止まり、上のテストと同じ訳で、1 人に頼む。2 tick 目に
    人は 8.605 で、台 1 の次の 9.75 の横の範囲（8.805〜）の先に出ている → 台 1 は 1 tick 目だけ止まり、n tick 目に
    10 − 0.25 (n − 1)。
    台 0 は、入口 (4, 0) から (4, 30) へ。
    - 待つ見込み（(h15)。すれ違えない世界の入口）= 台 1 が通路を出るまで − 入口へ着くまで（0）= 止まっている時間
      （どう測っても、人が 2b + 0.05 = 1.94 m を歩き終える 2.46 s + 余り 1.0 s = 3.46 以下）+ 10 ÷ 0.5 = 20 → 23.46 s 以下。
    - 人 1・2 の組も、頼んだ人が歩き終える 2.46 s で通れるようになり、着くまでの 8.055 ÷ 0.5 = 16.1 s より早い → 0。
    → 手前の入口から入る道は 60 + 23.46 = 83.46 s 以下。奥から入る道 2 + 40 + 2 + 10 = 54 m = 108 s へは回らない。
    （「待つ」の方の見込み 6,000 s や ∞ を使うと、奥へ走り出す。）
    期待: 台 1 が通路にいる間は入れない（(l1)）ので、台 0 は 1〜8 tick 目に、入口 (4, 0) で待つ。"""
    w, phys = _world(W060)
    W.enter(w, 1, (4.0, 10.0))
    w.robots[0].pos = (4.0, 0.0)
    W.place(w, 1, (3.2, 9.0), kg=LONG)
    W.place(w, 2, (4.8, 9.0), kg=LONG)
    for n in range(1, 9):
        _tick(w, phys, n, [1, 2], {0: (4.0, 30.0), 1: (4.0, 0.0)})
        assert W.at(w.robots[1].pos, 4.0, 10.0 - 0.25 * (n - 1)), (n, w.robots[1].pos)
        assert W.at(w.robots[0].pos, 4.0, 0.0), (n, w.robots[0].pos)
    assert W.stats(w).n_detour == 0


@pytest.mark.parametrize("size, pair_y, third, end, left_s, tick, x_after", [
    (W038, 10.8, 9.25, 10.5, 80.0, 81, 3.75), (W038, 10.8, 9.25, 10.5, 50.0, 81, 4.0),
    (W060, 9.0, None, 0.0, 60.0, 81, 3.75), (W060, 9.0, None, 0.0, 25.0, 21, 4.0)])
def test_h15_estimate_of_a_stopped_vehicle_keeps_the_value_of_when_it_stopped(
        size: tuple[float, float], pair_y: float, third: float | None, end: float, left_s: float,
        tick: int, x_after: float) -> None:
    """決め c（待つ方）と「止まった時の値で固定し、毎 tick 出し直さない」。人の時間の重みを 100 にして、待つ方を選ばせる。
    台 1 (4, 10) は、w038 では (4, 10.5) へ、w060 では手前の枕地 (4, 0) へ。向かい合う 2 人（pair_y）は、今の房を left_s
    秒で摘み終え、次の房は無い。間は通れず、台 1 は 10.0 で止まる（範囲の始まり 10.035・9.945）。
    待つ = 1 + left_s 以下。頼む = 人が歩いて戻るだけで 4 s × 100 = 400 s 以上。
    回る = 10 + 2 + 40 + 2 + 29.5 = 83.5 m = 167 s（w060 は 30 + 2 + 40 + 2 = 74 m = 148 s。待つ方は 20 + T）。
    → 待つ。止まった時（1 tick 目。人は 0.5 s 摘んだ後）の見込み T = left_s − 0.5。
    台 1 は止まり続け、81 tick 目（left_s = 25 は 21 tick 目）に、台 0 が、入口 (4, 0) から (4, 30) へ、どちらの入口から
    入るかを決める。
    - 奥から入る道: 2 + 40 + 2 + 10 = 54 m = 108 s（失う時間 0）。
    - 手前から入る道: 60 + 着いた後に待つ分。
      w038: 60 + (T + 2b ÷ 0.5) − (通れない所の始まりまで走る時間)。人 3 (3.2, 9.25) が台 1 の
        横にいるので、始まりは 9.25 − 0.765 = 8.485 → 60 + T + 3.06 − 16.97 = T + 46.09。
      w060（すれ違えない）: 60 + (T + 通路を出るまで 10 ÷ 0.5 = 20) − (入口へ着くまで 0) = T + 80。
      w038 の left_s = 80: 125.6 > 108、w060 の 60: 139.5 > 108 → 奥へ。
        渡る通路は x = 2 と 6 が同じ早さ・同じ近さ → 番号の若い x = 2 → (3.75, 0)。
      w038 の 50: 95.6 < 108、w060 の 25: 104.5 < 108 → 手前の入口（x = 4 のまま。入るか、入口で待つかは、ここでは見ない）。
    - 毎 tick 出し直すと、残りは、w038 の 80 で 39.5 s → 85.6、w060 の 60 で 19.5 s → 99.5 < 108 → 手前になる。
      2 人の組だけなら、w038 は 60 + 39.5 − 20.07 = 79.4、w060 は 60 + 19.5 − 16.11 = 63.4 < 108 で、手前のまま（組の
      見込みは、今の位置から出す）。"""
    w, phys = _world(size, weight=100.0)
    W.enter(w, 1, (4.0, 10.0))
    w.robots[0].pos = (4.0, 0.0)
    W.place(w, 1, (3.2, pair_y), kg=W.RATE * left_s)
    W.place(w, 2, (4.8, pair_y), kg=W.RATE * left_s)
    pids = [1, 2]
    if third is not None:
        W.place(w, 3, (3.2, third), kg=LONG)
        pids.append(3)
    for n in range(1, tick):
        _tick(w, phys, n, pids, {1: (4.0, end)})
        assert W.at(w.robots[1].pos, 4.0, 10.0), (n, w.robots[1].pos)
    assert W.stats(w).n_step_back == 0
    _tick(w, phys, tick, pids, {0: (4.0, 30.0), 1: (4.0, end)})
    x, y = w.robots[0].pos
    assert x == pytest.approx(x_after, abs=1e-6), w.robots[0].pos
    assert y == pytest.approx(0.0, abs=1e-6) if x_after < 4.0 else 0.0 <= y <= 0.25 + 1e-6


@pytest.mark.parametrize("size, wait_y, third, fill_s, x_after", [
    (W038, 9.185, 9.0, 100.0, 3.75), (W038, 9.185, 9.0, 30.0, 4.0),
    (W060, 9.005, None, 100.0, 3.75), (W060, 9.005, None, 15.0, 4.0)])
def test_h15_vehicle_waiting_for_its_partner_to_fill_counts_the_time_until_full(
        size: tuple[float, float], wait_y: float, third: float | None, fill_s: float, x_after: float) -> None:
    """(h15)「通路の中で、相手の満杯を待って止まっている台は、満杯までの残り + 交換の残り」（決め 2026-12-23）。
    台 1 は、相手（人 1。(3.2, 10) で摘み続け、満杯まで fill_s）の後ろ 10 − b − 0.05 = 9.185・9.005 で、満杯を待って
    止まっている。2 tick 目に、台 0 が、入口 (4, 0) から (4, 30) へ、どちらの入口から入るかを決める。
    満杯までの残り F = fill_s − 0.5（1 tick 目）〜 fill_s − 1.0（人が先に動く 2 tick 目）。交換 10 s。
    - 奥から入る道: 54 m = 108 s（失う時間 0）。
    - 手前から入る道:
      w038: 60 + (F + 10 + 2b ÷ 0.5) − (通れない所の始まりまで走る時間)。人 3 (3.2, 9.0) が台 1 の
        横（差 0.185）にいて、始まりは 9.0 − 0.765 = 8.235 → 60 + F + 13.06 − 16.47 = F + 56.59。
      w060（すれ違えない）: 台 1 は止まっていて進む向きが分からないので、拠点の側（手前）へ出るとして、60 +
      (F + 10 + 9.005 ÷ 0.5 = 18.01) − (入口へ着くまで 0) = F + 88.01。
      fill_s = 100: F ≥ 99 → 155 以上 > 108 → 奥へ。番号の若い x = 2 を渡る → (3.75, 0)。
      w038 の 30: F ≤ 29.5 → 86.1 以下、w060 の 15: F ≤ 14.5 → 102.6 以下 < 108 → 手前の入口（x = 4 のまま）。
    - 満杯までと交換を数えないと、離れる見込みは 3.06・18.01 s だけで、fill_s = 100 でも手前になる。"""
    w, phys = _world(size)
    assert phys.robot.exchange_time == 10.0
    W.enter(w, 1, (4.0, wait_y))
    w.robots[0].pos = (4.0, 0.0)
    W.walker(w, 1, 3.2, [10.0], LONG, w.box_kg - W.RATE * fill_s)
    pids = [1]
    if third is not None:
        W.place(w, 3, (3.2, third), kg=LONG)
        pids.append(3)
    r1 = w.robots[1]
    r1.serving, r1.phase, r1.goal = 1, R.TO_PICKUP, (3.2, 10.0)
    _tick(w, phys, 1, pids, {}, pickup=True)
    assert W.at(r1.pos, 4.0, wait_y) and r1.phase is R.TO_PICKUP, r1.pos
    _tick(w, phys, 2, pids, {0: (4.0, 30.0)}, pickup=True)
    assert W.at(r1.pos, 4.0, wait_y), r1.pos
    x, y = w.robots[0].pos
    assert x == pytest.approx(x_after, abs=1e-6), w.robots[0].pos
    assert y == pytest.approx(0.0, abs=1e-6) if x_after < 4.0 else 0.0 <= y <= 0.25 + 1e-6


@pytest.mark.parametrize("size, training, cx, face, halt, goal_y", [
    (W038, "vsp_r20", 4.0, 3.2, 8.5, 8.8), (W060, "vsp_r25", 5.0, 3.95, 8.25, 9.05)])
def test_h11_crates_a_vehicle_does_not_look_at_count_when_another_vehicle_is_beside_them(
        size: tuple[float, float], training: str, cx: float, face: float, halt: float, goal_y: float) -> None:
    """(h11)「並ぶ台がいる時は、自分の見ない相手（(h1) の 3 つ）も、組に入れて幅を取る（1 台なら近づいてよい相手・箱でも、
    その横に先にほかの台がいれば、幅は足りない）」。w038・畝間 2.0 m と、w060・畝間 2.5 m（どちらも 2 台だけなら並べる:
    1.86 ≤ 2.0、2.30 ≤ 2.5）。
    台 0 (cx, 7.5) が、箱 A (face, 10) を積みに行く。止まる所は、受け渡しの距離 2 m の手前: 10 − (2 − 0.8) = 8.8、
    10 − (2 − 1.05) = 9.05。箱 B (face, 9.3) は、A から 0.7 m（横の範囲 0.765・0.945 以内）で、A に並ぶ箱 = 見ない相手。
    台 1 が (cx, 10) で荷役の途中（残りを 2 s に保つ）。B は台 1 の横にもいる（0.7 m）。
    - B の横に 2 台: 0.864 + w + (w + 0.5) + 0.3 = 2.424 > 2.0、2.864 > 2.5 → 台 0 は、B が横に入る 9.3 − b = 8.535・8.355
      の手前で待つ（1 tick 0.25 m なので 8.5・8.25）。
    - 待つか回るか（(h15)）: 台 1 が離れる見込み 2 + 3.06・3.78 = 5.78 s 以下 < 出て戻る 2 × 8.25 ÷ 0.5 = 33 s → 待つ。
    - 9 tick 目から台 1 が奥へ走る。9 tick 目の終わりに 10.25 で、B は台 1 の横から出る（0.95 > 0.765・0.945）→ 台 0 は
      10 tick 目から進み、goal_y で止まる（(8.8 − 8.5) → 2 tick、(9.05 − 8.25) → 4 tick。14 tick 目までに着く）。"""
    w = W.lane_world(W.phys_fix(1, size), training, r=2)
    r0, r1 = w.robots
    r0.serving, r0.phase = None, R.IDLE
    W.enter(w, 1, (cx, 10.0))
    W.enter(w, 0, (cx, 7.5))
    a, b = W.crate(0, (face, 10.0)), W.crate(1, (face, 9.3))
    w.ground.extend([a, b])
    r0.target, r0.phase = a, R.TO_PICKUP
    for n in range(1, 15):
        r1.busy_s = 2.0 if n <= 8 else 0.0
        traffic.begin_tick(w, 0.5)
        r0.pos, _ = traffic.drive(w, 0, a.pos, 0.25, stop=2.0)
        if n >= 9:
            r1.pos, _ = traffic.drive(w, 1, (cx, 39.0), 0.25, stop=0.0)
        want = min(7.5 + 0.25 * n, halt) if n <= 9 else min(halt + 0.25 * (n - 9), goal_y)
        assert W.at(r0.pos, cx, want), (n, r0.pos)
        assert W.at(r1.pos, cx, 10.0 + 0.25 * max(n - 8, 0)), (n, r1.pos)
    st = W.stats(w)
    assert st.n_vehicle_waits == 1 and st.person_wait_s == 0.0
    assert (st.n_forced, st.n_forced_crate, st.n_retreat, st.n_detour) == (0, 0, 0, 0)
