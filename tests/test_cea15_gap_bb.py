"""15-4（すれ違いと混雑）: 読みで見つけた食い違いを持たせる場面のテスト（読み手 bb。芯 1 = 台と人・箱）。

元の行は R/4e_B_core1.md の「無い・合わない・一部」と、R/shared の review_*.md の同じ印の行。行との対応は
R/4e_tests_bb.md。期待値は、要件の文（計画書 §2 の (h5)〜(h10)）からの手計算で、式と数字は各 docstring にある。
見える量（台と人の位置・相・秒・記録の列）だけで言う。`w.traffic` の中は読まない。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064 m）、w132 = 1.32 × 2.023 m（横の範囲 1.5115 m）、
w038 = 0.38 × 0.53 m（横の範囲 0.765 m）。畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・
面 3.2 と 4.8。畝の長さ 40 m。台 0.5 m/s、人 0.79 m/s（1 tick に 0.395 m）。摘む速さ RATE = 70 kg/h。
人 1 人の横も通れない機体が、通路の面の相手の手前で止まる所は、相手の y から 2.0 − 0.8 = 1.2 m（畝間 2.0 m）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.models.bunch import Bunch
from src.domain.models.field import Coordinate
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, PickerRT, RobotRT, World

B3 = 1.064                                      # 標準 κ3 の横の範囲
B132 = 1.5115                                   # w132 の横の範囲


def _step(w: World, phys: PhysicsParams, pids: list[int], n: int) -> None:
    """n 番めの tick を engine.step と同じ順で（配車は呼ばない）: 人 pids → 台 0。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


def _rows(p: PickerRT, x: float, ys: list[float], kgs: list[float], left_s: float,
          box_kg: float, phase: P = P.PICKING) -> None:
    """人 p を、面 x の房 ys（房ごとに kgs）の先頭に置く。箱の残りは RATE × left_s kg。"""
    p.seq = tuple(Bunch(x, y, kg) for y, kg in zip(ys, kgs))
    p.i, p.pos, p.phase, p.rate_kg_s = 0, (x, ys[0]), phase, W.RATE
    p.pick_left = kgs[0] if phase is P.PICKING else 0.0
    p.crate_kg = box_kg - W.RATE * left_s


def _inside(training: str, size: tuple[float, float], pos: Coordinate
            ) -> tuple[World, PhysicsParams, RobotRT, PickerRT]:
    """台 0（相手なし）を、手前の枕地から、空の通路の pos まで走らせて置く。人は、みな終えた事にする。"""
    phys = W.phys_fix(3, size)
    w = W.lane_world(phys, training)
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, pos)
    for q in w.pickers:
        q.phase = P.DONE
    return w, phys, r, w.pickers[0]


def _early(r: RobotRT, goal: Coordinate) -> None:
    """台を、満杯前の相手（人 0）へ向かう台にする（配車が見込んだ場所は goal）。"""
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, goal


def _wide_waiting_partner(y: float) -> tuple[World, PhysicsParams]:
    """幅 1.32 m・畝間 2.0 m。相手（人 0）は通路 2 の左の面 (3.2, y) で、満杯の箱を持ってロボットを待つ。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.place(w, 0, (3.2, y), phase=P.WAITING)
    w.pickers[0].crate_kg = 20.0
    return w, phys


# ===== (h5) 道の候補・見込みの式・毎 tick・同じ時間・どれも選べない時 =====
def test_gap_h5_wide_vehicle_inside_goes_out_and_comes_in_from_the_other_end() -> None:
    """(h5)「通路の中にいる時は、どちらの枕地へ出るか × どちらの枕地から入るか」。行き先が、今いる通路の中。
    幅 1.32 m・畝間 2.0 m。台は手前から入って (4, 30)。相手は同じ通路の (3.2, 38)（ロボットを待つ）。
    間の右の面 (4.8, 33) に、休憩中の人（あと 600 s。終わるまで頼めない。待っても 600 s より長い）。
    - まっすぐ: 止まる所 36.8 まで 6.8 m = 13.6 s + 頼めるまでの遅れ 600 − (33 − 1.5115 − 30) ÷ 0.5 = 597.0 s
      + (h7) の戻り 36.8 ÷ 0.5 = 73.6 s = 684.2 s（人が失う時間を足す前で、もうこの大きさ）。
    - 手前へ出て、隣の通路（x = 2。x = 6 と同じ道のりなので、番号の若い方）を渡り、奥から入る: 止まる所は
      38 + 1.2 = 39.2。30 + 2 + 40 + 2 + 0.8 = 74.8 m = 149.6 s + (h7) の戻り 0.8 ÷ 0.5 + 渡る 80 s
      = 231.2 s。
      奥からの道の横の範囲（39.2 − 1.5115 = 37.69 から先）に、休憩中の人（33）は入らない。
    231.2 < 684.2 → 引き返す。1 tick 0.5 m で (4, 29.5)・(4, 29.0)。(4, 0)・(2, 40) を通り、74.8 ÷ 0.5 = 149.6 →
    150 tick 目に (4, 39.2) に着く。途中で引き返した 1 回。人の横（33 ± 1.5115）は通らない。頼まない。待ち 0 s。"""
    w, _ = _wide_waiting_partner(40.0)
    W.enter(w, 0, (4.0, 30.0))
    w.pickers[0].pos = (3.2, 38.0)
    W.place(w, 1, (4.8, 33.0))
    w.pickers[1].rest_remaining_s = 600.0
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(1, 201):
        if W.tick(w) and not arrived:
            arrived = n
        pts.append(w.robots[0].pos)
    st = W.stats(w)
    assert W.at(pts[0], 4.0, 29.5) and W.at(pts[1], 4.0, 29.0)
    assert W.visited(pts, 4.0, 0.0) and W.visited(pts, 2.0, 40.0)
    assert arrived == 150 and W.at(pts[-1], 4.0, 39.2)
    assert not W.beside(pts, 33.0, B132, 4.0)
    assert (st.n_retreat, st.n_step_back, st.n_forced, st.person_wait_s) == (1, 0, 0, 0.0)
    assert W.at(w.pickers[1].pos, 4.8, 33.0)


def test_gap_h5_waiting_for_people_who_leave_soon_beats_a_short_detour() -> None:
    """(h5) の見込みは、通路ごとに「待つ」と「道を空けてもらう」の小さい方（人の時間の重みは設定のまま 1.0）。
    標準 κ3・畝間 2.5 m。台は拠点 (0, 0)。相手は奥の枕地のそば (3.95, 39.2)。手前の両面 y = 10 に 2 人
    （間は通れない: 0.9 + 1.192 + 0.9 = 2.992 > 2.5）。2 人とも、あと 2.0 s で摘み終えて離れる（2.0 × RATE kg）。
    - 近い入口から: 5 + 38.25 = 43.25 m = 86.5 s + 失う時間。待つ = max(0, 離れるまで 2.0 s − 2 人の横の範囲
      （10 − 1.064 = 8.936）へ着くまで (5 + 8.936) ÷ 0.5 = 27.872 s) = 0 s（(h5)。起点の決め 2026-12-23）。
      1 人に道を空けてもらう = 10.770 s（2.178 m 歩いてもらう: 歩く 2.757 s、失う max(2.757,
      (1.878 + 2.128) ÷ 0.5 = 8.013) + 2.757。待つ分は、残った人の横を通り過ぎるまで。(h6)。起点の決め
      2026-12-23）。小さい方は、待つ → 86.5 s。
    - 反対の枕地から: 40 + 4.85 = 44.85 m = 89.7 s（通路に入らずに届く）。
    86.5 < 89.7 → 近い入口へ: n tick 目に (0.5 n, 0)。遠回り 0 回。
    （失う時間を「道を空けてもらう」だけで出すと 86.5 + 10.770 = 97.27 > 89.7 で、回る事になる。）"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.place(w, 0, (3.95, 39.2))
    W.place(w, 1, (3.95, 10.0), kg=2.0 * W.RATE)
    W.place(w, 2, (6.05, 10.0), kg=2.0 * W.RATE)
    for n in range(1, 5):
        assert not W.tick(w)
        assert W.at(w.robots[0].pos, 0.5 * n, 0.0), n
    assert W.stats(w).n_detour == 0


@pytest.mark.parametrize("secs,near", [(31.072, True), (31.08, False)])
def test_gap_h5_equal_waiting_and_detour_takes_the_waiting(secs: float, near: bool) -> None:
    """(h5)「同じ時間の時: まだ何も選んでいなければ、待つ → 回る → 道を空けてもらう、の順」の、待つ = 回る。
    上の件と同じ形（標準 κ3・畝間 2.5 m。相手 (3.95, 39.2)。手前の両面 y = 10 に 2 人）で、2 人とも、あと secs 秒で
    摘み終えて離れる。待つで台が失う時間 = max(0, secs − 今の所から組の横の範囲の始まりまで走る時間)（ユーザー
    の答え 2026-12-23 朝）= secs − (入口まで 5 + 範囲の始まり 10 − 1.064 = 8.936) ÷ 0.5 = secs − 27.872 s。
    近い入口から 86.5 s + 待つ、反対の枕地から 89.7 s。頼むなら 10.770 s（上の件と同じ式）。
    - secs = 31.072: 待つ 3.200 s → 86.5 + 3.2 = 89.7 s で、回る道と同じ（1e-6 s に丸めて比べる）→ 待つ方:
      近い入口へ (0.5, 0)。遠回り 0 回。
    - secs = 31.08: 待つ 3.208 s → 89.708 > 89.7 → 回る: 通路 0 を上へ (0, 0.5)。遠回り 1 回。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.place(w, 0, (3.95, 39.2))
    W.place(w, 1, (3.95, 10.0), kg=secs * W.RATE)
    W.place(w, 2, (6.05, 10.0), kg=secs * W.RATE)
    assert not W.tick(w)
    assert W.at(w.robots[0].pos, *((0.5, 0.0) if near else (0.0, 0.5)))
    assert W.stats(w).n_detour == (0 if near else 1)


def test_gap_h5_way_out_is_compared_again_every_tick() -> None:
    """(h5)「毎 tick、道の候補を出し、いちばん小さい道を進む」（続けるのは、同じ時間の時だけ）。
    標準 κ3・畝間 2.5 m。台は通路 2 の (5, 5) から、奥の相手 (3.95, 20) へ（止まる所 19.05）。前の両面 y = 7 に、
    休憩中の 2 人（あと 600 s）→ 引き返す（S の test_req01_21 と同じ形: まっすぐ 639.469 s、回る 138.1 s）。
    1・2 tick 目に (5, 4.5)・(5, 4.0)。ここで、手前の両面 y = 2 にも、休憩中の 2 人（あと 600 s）を置く
    （台の横の範囲 4.0 − 1.064 = 2.936 の外）。(5, 4.0) からの見込み:
    - 奥へ: 15.05 m = 30.1 s + 頼めるまでの遅れ 600 − (7 − 1.064 − 4) ÷ 0.5 = 596.128 s = 626.2 s + 人が失う時間。
    - 手前へ出て回る: 4 + 2.5 + 40 + 2.5 + 19.05 = 68.05 m = 136.1 s + 頼めるまでの遅れ 600 − (4 − 2 − 1.064)
      ÷ 0.5 = 598.128 s = 734.2 s + 人が失う時間（同じ形の 1 人。奥へ、と同じ大きさ）。
    奥への道の方が 108 s 小さい → 向きを戻す: 3〜5 tick 目に (5, 4.5)・(5, 5.0)・(5, 5.5)。次の 6.0 は、横の範囲
    （4.936〜7.064）に 2 人が入るので、そこで止まる（6〜10 tick 目）。手前の 2 人の横（2 ± 1.064）へは行かない。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    r = w.robots[0]
    W.enter(w, 0, (5.0, 5.0))
    W.place(w, 0, (3.95, 20.0))
    for pid, x in ((1, 3.95), (2, 6.05)):
        W.place(w, pid, (x, 7.0))
        w.pickers[pid].rest_remaining_s = 600.0
    for y in (4.5, 4.0):
        W.tick(w)
        assert W.at(r.pos, 5.0, y)
    for pid, x in ((3, 3.95), (4, 6.05)):
        W.place(w, pid, (x, 2.0))
        w.pickers[pid].rest_remaining_s = 600.0
    for n in range(3, 11):
        W.tick(w)
        assert W.at(r.pos, 5.0, min(4.0 + 0.5 * (n - 2), 5.5)), n
    st = W.stats(w)
    assert (st.n_step_back, st.n_forced, st.n_detour) == (0, 0, 0)


def test_gap_h5_equal_entrances_keep_the_entrance_being_taken() -> None:
    """(h5)「同じ時間の時: まず、今やっている事を続ける」を、2 つの入口の見込みが同じ秒の時に見る。
    幅 0.38 m・畝間 2.0 m。相手は通路 2 の奥 (3.2, 36) で、満杯まで 360 s。配車が見込んだ場所は (3.2, 34)。
    満杯前に出た台の見込み = max(満杯まで, 走る) + 人が失う（(h10)）。
    - 1 tick 目: 手前の道の y = 10 の両面に、摘み続ける 2 人（100 kg。前は、ロボットを待って立つ 2 人: 待って
      立つ人は、比べに出す人が失う時間が 0〈(p4)(h6)〉で、入口の差が出ないので替えた）。1 人に頼むと、人が
      失う max(2.0, (1.5 + 1.53) ÷ 0.5 = 6.06) + 2.0 = 8.06 s（(p4) の戻る時・(h6)。起点の決め 2026-12-23）。
      手前から max(360, 73.6) + 8.06 = 368.06 s、奥から max(360, 97.6) = 360 s → 奥の入口へ。通路 0 を上へ
      (0, 0.5)。
    - ここで 2 人を除く。2 tick 目（(0, 0.5)）: 手前の入口から 0.5 + 4 + 32.8 = 37.3 m = 74.6 s、奥の入口から
      39.5 + 4 + 4.8 = 48.3 m = 96.6 s。どちらも満杯までの 360 s より短く、見込みは 360 s で同じ → 今の道
      （奥の入口へ）を続ける: (0, 1.0)・(0, 1.5)。引き返さない（引き返し 0 回）。"""
    w = W.lane_world(W.phys_fix(1, M.W038), "vsp_r20")
    r = w.robots[0]
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].crate_kg = 20.0 - 360.0 * W.RATE
    r.goal = (3.2, 34.0)
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.place(w, pid, (x, 10.0))
    assert not W.tick(w) and W.at(r.pos, 0.0, 0.5)
    w.pickers[1].pos = w.pickers[2].pos = (40.0, 40.0)
    for y in (1.0, 1.5):
        assert not W.tick(w) and W.at(r.pos, 0.0, y), y
    st = W.stats(w)
    assert (st.n_retreat, st.n_step_back) == (0, 0)


def test_gap_h5_served_vehicle_stays_when_crates_close_both_ways() -> None:
    """(h5)「どれも選べない時（箱だけで通れず、回る道も無い）は、その場で待ち続ける」を、用を済ませた後に見る。
    幅 1.32 m・畝間 2.0 m（箱 1 つの横も通れない: 0.864 + 1.32 + 0.3 = 2.484 > 2.0）。台は、相手（左・y = 10）
    の 1.2 m 手前 (4, 8.8) で受け渡した後、奥の枕地 (4, 40) へ向かう。奥の側 (4.8, 20) と、手前の側 (3.2, 4) に
    箱（箱だけで通れない。頼める人がいない）: 奥へ抜ける道も、来た側へ出て回る道も ∞。
    箱は、どちらも、この tick に進む範囲の横（8.8 ± 0.5 ± 1.5115）に無いので、後退の決まりは当たらない。
    → 20 tick の間、(4, 8.8) にいる。受け渡した相手にも頼まない（道を空けた 0 回。相手は (3.2, 10) のまま）。
    箱の横を 0.5 m 取れずに通った数 0。"""
    w, _ = _wide_waiting_partner(40.0)
    r, p = w.robots[0], w.pickers[0]
    W.enter(w, 0, (4.0, 8.8))
    p.pos = (3.2, 10.0)
    traffic.handed(w, 0, 0)
    r.serving, r.phase, r.bin_count = None, R.IDLE, 1
    w.ground.append(W.crate(0, (4.8, 20.0)))
    w.ground.append(W.crate(1, (3.2, 4.0)))
    for n in range(1, 21):
        assert not W.tick(w, target=(4.0, 40.0), stop=0.0)
        assert W.at(r.pos, 4.0, 8.8) and W.at(p.pos, 3.2, 10.0), n
    st = W.stats(w)
    assert (st.n_step_back, st.n_forced_crate, st.n_forced) == (0, 0, 0)


def test_gap_h5_wide_vehicle_waits_on_the_headland_for_a_person_picking_away() -> None:
    """(h5)「通路に入る所では、選んだ道が『待つ』なら、入口（枕地の上）で待つ」。人に、次の房がある形
    （B の test_req09_…because_of_the_way_back は、房の並びの無い人）。
    幅 1.32 m・畝間 2.0 m。台は拠点。相手は (3.2, 30)（ロボットを待つ。止まる所 28.8）。右の面の人 1 は、
    y = 10 の房を 50 s 摘み（50 × RATE kg）、次の房は 31（道の範囲 28.8 + 1.5115 = 30.3115 の外）。
    - 通れるようになるまで（(h9): 範囲の外の房へ歩き終えるまで）= 50 + 21 ÷ 0.79 = 76.58 s。t 秒後は 76.58 − t。
    - 待つで台が失う時間 = max(0, 76.58 − t − 人の横の範囲（10 − 1.5115 = 8.4885）へ着くまでの走る時間)
      （起点の決め 2026-12-23）。枕地を走る間（t ≤ 8）は 76.58 − (4 + 8.4885) ÷ 0.5 = 51.6 s のまま。入口に
      着いた後は 76.58 − t − 16.98 = 59.6 − t。人が y = 10 で摘んでいる間（t < 50）は、9.6 s より大きい。
    - 道を空けてもらう: 先へ歩く方は、人が失う (0.5 + 1.5115 + 18.8) ÷ 0.5 + 10 + (18.8 + 1.5115) ÷ 0.5 =
      92.2 s（次の房へ歩く 26.58 s を引く数え方でも 65.6 s）。入口へ出る方は、台の遅れ 10 ÷ 0.79 = 12.7 s +
      人の 2 度（1 度が、出る 12.7 s + 台が 10 + 1.5115 を過ぎるまで 23.0 s）= 84.0 s。どれも 51.6 s より長い。
    - 手前から: (4 + 28.8) ÷ 0.5 + 51.6 + 戻る 57.6 = 174.8 s。奥から: (40 + 4 + 8.8) ÷ 0.5 + 戻る 8.8 ÷ 0.5
      + 80 = 203.2 s → 手前の入口で待つ。
    期待: 0.25 m ずつ 16 tick で入口 (4, 0)。17〜96 tick 目（人が摘み終える 100 tick 目の前）は入口にいる。
    頼まない（道を空けた 0 回。人は、面 4.8 の上を奥へ進むだけ）。人が 31 に着く（100 + 54 = 154 tick 目ごろ）
    までに入り、28.8 ÷ 0.25 = 115.2 → 275 tick 目までに (4, 28.8) に着く。人で待った秒は 40.0 s（17〜96 tick 目）
    以上・70 s 以下で、1 回。遠回り 0 回。（人が歩き出した後の、入る tick は、決めない: 通れない所が動く間の
    「そこへ着くまで」の測り方が、文から 1 通りに出ない。）"""
    w, phys = _wide_waiting_partner(30.0)
    r, v = w.robots[0], w.pickers[1]
    _rows(v, 4.8, [10.0, 31.0], [50.0 * W.RATE, 100.0], 1000.0, 20.0)
    arrived, last = 0, 10.0
    for n in range(1, 276):
        if W.tick_with(w, phys, [1], n) and not arrived:
            arrived = n
        assert v.pos[0] == pytest.approx(4.8) and v.pos[1] >= last - 1e-9, n
        last = v.pos[1]
        if n <= 96:
            assert W.at(r.pos, min(0.25 * n, 4.0), 0.0), n
        assert W.stats(w).n_step_back == 0, n
    st = W.stats(w)
    assert 0 < arrived <= 275 and W.at(r.pos, 4.0, 28.8)
    assert 40.0 <= st.person_wait_s <= 70.0 and st.n_person_waits == 1
    assert (st.n_detour, st.n_retreat, st.n_forced) == (0, 0, 0)


# ===== (h6) だれに頼むか・いつ頼むか =====
def test_gap_h6_wide_vehicle_asks_everyone_on_its_way() -> None:
    """(h6)「人 1 人の横も通れない機体（幅 1.32 m）は、行き先までの道にいる人みな」に頼む。
    幅 1.32 m・畝間 2.0 m。台は拠点。相手は (3.2, 30)（ロボットを待つ。止まる所 28.8）。道の上の右の面
    y = 10（人 1）と y = 20（人 2）に、ロボットを待って立つ人（向かう台はいない = 待っても離れない: 待つは
    ∞。待つか・回るか・頼むかの比べに出す、ロボットを待って立つ人が失う時間は 0）。奥から入る道は 203.2 s、
    手前は 123.2 s + 台の遅れ（入口へ出てもらっても 10 ÷ 0.79 = 12.7 s）→ 手前から入り、2 人ともに頼む。
    歩く先（(p4)。起点の決め 2026-12-23: 人の種類で直す前の、台の遅れ + 歩く + 待つ + 戻る、で比べる）:
    - 人 1（y = 10）: 先へ歩く (0.5 + 1.5115 + 18.8) ÷ 0.5 + 10 + (18.8 + 1.5115) ÷ 0.5 = 92.2 s。入口へ出る
      = 台の遅れ 12.7 s + 行きの 1 度（出る 12.7 s + 台が 10 + 1.5115 を過ぎるまで 23.0 s）+ 帰りの 1 度（同じ）
      = 84.0 s → 入口へ出る。台は、入口で、人が出るまで待つ（10 ÷ 0.395 = 25.3 → 26 tick）。
    - 人 2（y = 20）: 先へ歩く (0.5 + 1.5115 + 8.8) ÷ 0.5 + 10 + (8.8 + 1.5115) ÷ 0.5 = 52.2 s。入口へ出るのは、
      台の遅れだけで 20 ÷ 0.79 = 25.3 s + 2 × (25.3 + 43.0) → 先へ歩く（止まる所の先 30.3615 へ）。
    台は、16 tick で入口、人 1 を待って 44 tick 目ごろに入り、28.8 ÷ 0.25 = 115.2 → 160 tick 目ごろに着く。
    古いコードの写しでは落ちる（fc が回した: 奥へ回り、だれにも頼まない）。訳は、古いコードの後の決め:
    「ロボットを待って立つ人が失う時間 = 0」（(h6)。起点の決め 2026-12-22）。この 2 人を、元へ戻る人として
    数えると 92.2 + 52.2 = 144.4 s で、手前 267.6 s > 奥 203.2 s になり、回る。場面の置き方の誤りではない
    （12-23 の「入口の枕地へ出た人」の決めは、元の位置が止まる所から横の範囲以内の人だけで、ここには当たらない）。
    期待: 道を空けた回数 2。2 人とも、元の位置から動く。台は、170 tick 目までに (4, 28.8) に着く（頼む tick の
    端数を見た線）。遠回り・引き返し 0 回。0.5 m 取れずに横を通った人 0。"""
    w, phys = _wide_waiting_partner(30.0)
    r = w.robots[0]
    W.place(w, 1, (4.8, 10.0), phase=P.WAITING)
    W.place(w, 2, (4.8, 20.0), phase=P.WAITING)
    moved, arrived = set[int](), 0
    for n in range(1, 171):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = n
            break
        for pid, y in ((1, 10.0), (2, 20.0)):
            if not W.at(w.pickers[pid].pos, 4.8, y):
                moved.add(pid)
    st = W.stats(w)
    assert 0 < arrived <= 170 and W.at(r.pos, 4.0, 28.8)
    assert moved == {1, 2} and st.n_step_back == 2
    assert (st.n_detour, st.n_retreat, st.n_forced) == (0, 0, 0)


def test_gap_h6_wide_vehicle_asks_every_picking_person_on_its_way() -> None:
    """(h6)「幅 1.32 m は、行き先までの道にいる人みな」を、摘んでいる 2 人で見る（上の件と違い、「ロボットを
    待って立つ人が失う時間 = 0」の決めに寄らない）。
    幅 1.32 m・畝間 2.0 m。台は拠点。相手は (3.2, 22)（ロボットを待つ。止まる所 20.8）。右の面 y = 10（人 1）と
    y = 16（人 2）に、摘み続ける人（100 kg = 5,143 s。待つより、頼む方が短い）。
    - 歩く先は、2 人とも、道の終わりの先 20.8 + 1.5115 + 0.05 = 22.3615。人が失う時間（元へ戻る人。
      d = 止まる所 − 人の y）= (0.5 + 1.5115 + d) ÷ 0.5 + 交換 10 + (d + 1.5115) ÷ 0.5:
      人 1（d = 10.8）25.623 + 10 + 24.623 = 60.2 s、人 2（d = 4.8）13.623 + 10 + 12.623 = 36.2 s。
      合計 96.5 s。台の遅れ 0。
      人 1 が入口へ出る方は、台が入口で待つ 10 ÷ 0.79 = 12.7 s と、行きと帰りの 2 度（1 度が、出る 12.7 s +
      台が 10 + 1.5115 を過ぎるまで 23.0 s）で 84 s を超えるので、先へ歩く方（60.2 s）。
    - 手前から: 走る (4 + 20.8) ÷ 0.5 = 49.6 s + 96.5 s + 戻る 41.6 s = 187.7 s。
    - 奥から（通路 0 を渡る）: 止まる所 23.2（横の範囲 21.69 から先。2 人は入らない）。走る (40 + 4 + 16.8)
      ÷ 0.5 = 121.6 s + 戻る 16.8 ÷ 0.5 + 80 = 113.6 s = 235.2 s。
    187.7 < 235.2 → 手前から入り、2 人ともに頼む。台 0.25 m/tick、人 0.395 m/tick（台より速く、台は止まらない）。
    - 16 tick で入口。n tick 目の終わりに y = 0.25 × (n − 16)。
    - 人 1 に頼むのは、横の範囲（10 − 1.5115 = 8.4885）に着く 1.0 秒前（0.5 m 手前）: 初めの y が 8.0 の
      49 tick 目。50〜81 tick 目に歩く（12.3615 ÷ 0.395 = 31.3 → 32 tick）。
    - 人 2 に頼むのは、初めの y が 14.0（14.4885 まで 0.4885 ≤ 0.5）の 73 tick 目。74〜90 tick 目に歩く
      （6.3615 ÷ 0.395 = 16.1 → 17 tick）。74 tick 目: 台 14.5（横の範囲の端 16.0115）< 人 16.395。
    - 台は 20.8 ÷ 0.25 = 83.2 → 84 tick 進んで、100 tick 目に (4, 20.8) に着く。人で待った秒 0。
    道を空けた回数は、49 tick 目まで 0、50〜73 tick 目は 1、74 tick 目から 2。遠回り・引き返し 0 回。
    古いコードの写しでは、終わりの 1 つだけ落ちる（fc が回した: 人 2 が 22.32 = 16 + 0.395 × 16 で止まり、
    残りの 0.0415 m を歩かない。ほかの assert は通る = 古いコードも、手前から入って 2 人ともに頼む）。
    (p4) の「渡された行く先へ、止まらずに歩き、着いたら、そこで待つ」（ユーザー判断 2026-12-22）と違う動きで、
    場面の置き方の誤りではない（「通れない組が無くなった時に、頼みは終わる」は、向かい合う 2 人の間だけ
    通れない機体の文で、この機体には当たらない。4e の読み）。"""
    w, phys = _wide_waiting_partner(22.0)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    W.place(w, 1, (4.8, 10.0))
    W.place(w, 2, (4.8, 16.0))
    arrived = 0
    for n in range(1, 101):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = n
        assert W.at(r.pos, *((0.25 * n, 0.0) if n <= 16 else (4.0, min(0.25 * (n - 16), 20.8)))), n
        assert W.at(a.pos, 4.8, min(10.0 + 0.395 * max(n - 49, 0), 22.3615)), n
        if n <= 73:
            assert W.at(b.pos, 4.8, 16.0), n
        assert W.stats(w).n_step_back == (0 if n <= 49 else 1 if n <= 73 else 2), n
    st = W.stats(w)
    assert arrived == 100 and b.pos[0] == pytest.approx(4.8) and b.pos[1] >= 22.3615 - 1e-6
    assert (st.person_wait_s, st.n_detour, st.n_retreat, st.n_forced) == (0.0, 0, 0, 0)


def test_gap_h6_h10_person_beside_the_stop_is_asked_only_when_the_vehicle_comes() -> None:
    """(h6)「いつ頼むか」を、満杯前に出た台で見る: 止まる所の横の相手でない人を、近づくまで歩かせない
    （待つ間ずっと頼み続けない）。
    標準 κ3・畝間 2.0 m。台は通路 2 の (4, 5.0)。相手は (3.2, 20) で摘み続け、満杯まで 25.0 s。見込んだ場所も
    (3.2, 20)。止まる所は 18.8 で、そこまで 13.8 ÷ 0.5 = 27.6 s ≥ 25.0 → 着く時には満杯: 止まらずに進む。
    右の面 (4.8, 18.0) に、相手でない人 1（止まる所から 0.8 ≤ 1.064）。
    - 台は、n tick 目に y = 5 + 0.25 n。13.8 ÷ 0.25 = 55.2 → 56 tick 目に 18.8 に着く。
    - 頼むのは、台が人の横の範囲（18 − 1.064 = 16.936）に着く 1.0 秒前（0.5 m 手前）: 初めの y が 16.5 の
      47 tick 目（46 tick 目は 16.25 で、間 0.686 > 0.5）。この時、満杯まで 25 − 23 = 2.0 s ≤ 止まる所まで
      (18.8 − 16.5) ÷ 0.5 = 4.6 s なので、(h10) の「まだ頼まない」は掛からない。
    - 人 1 は 46 tick 目まで (4.8, 18.0) で摘み続ける（道を空けた 0 回）。48〜53 tick 目に、止まる所の先
      18.886 + 1.064 + 0.05 = 20.0 へ歩く（2.0 m = 5 × 0.395 + 0.025。待つ所は、(h10)「横の範囲 + 0.05 m」離れた
      20 − 1.114 = 18.886）。53 tick 目に着く。道を空けた 1 回。
    - 相手は 50 tick 目に満杯。台は 56 tick 目に着き、60 tick 目までに受け渡しが始まる（荷台 1 箱）。
    人で待った秒 0。"""
    w, phys, r, p = _inside("vsp_r20", W.STANDARD3, (4.0, 5.0))
    v = w.pickers[1]
    W.place(w, 0, (3.2, 20.0))
    p.crate_kg = w.box_kg - W.RATE * 25.0
    W.place(w, 1, (4.8, 18.0))
    _early(r, (3.2, 20.0))
    for n in range(1, 61):
        _step(w, phys, [0, 1], n)
        st = W.stats(w)
        if n <= 56:
            assert W.at(r.pos, 4.0, min(5.0 + 0.25 * n, 18.8)), n
        if n <= 46:
            assert W.at(v.pos, 4.8, 18.0) and st.n_step_back == 0, n
        if n == 53:
            assert W.at(v.pos, 4.8, 20.0) and st.n_step_back == 1
    st = W.stats(w)
    assert r.bin_count == 1 and (st.person_wait_s, st.n_forced) == (0.0, 0)


# ===== (h7)(h8) 入口選び・渡る通路 =====
def test_gap_h7_far_entrance_counts_the_headland_run_to_the_crossing_aisle() -> None:
    """(h7)(h5) 反対の入口から入る道の「道のり ÷ 速さ」には、渡る通路までの枕地の往復が入る。
    幅 1.32 m・畝間 2.0 m。台は、通路 2 の手前の入口 (4, 0) にいる。相手は (3.2, 38)（ロボットを待つ。手前から
    の止まる所 36.8）。右の面 y = 18 に、53 s で摘み終える人（53 × RATE kg。房の並びは無いので、摘み終えた時に
    離れる）。
    - 手前から: 走る 36.8 ÷ 0.5 = 73.6 s + 待つ + 戻る 73.6 s。待つで台が失う時間 = max(0, 53 − t − 人の横の
      範囲（18 − 1.5115 = 16.4885）へ着くまで 32.977 s) = 20.02 − t（起点の決め 2026-12-23）。初めは 167.2 s。
      道を空けてもらう方は、先へ歩く (0.5 + 1.5115 + 18.8) ÷ 0.5 + 10 + (18.8 + 1.5115) ÷ 0.5 = 92.2 s、入口へ
      出るのは台の遅れだけで 18 ÷ 0.79 = 22.8 s で、待つ 20.0 s より長い。
    - 奥から（隣の通路 x = 2 を渡る）: 止まる所 39.2。(2 + 40 + 2 + 0.8) ÷ 0.5 = 89.6 s + 戻る 0.8 ÷ 0.5 + 80
      = 171.2 s。人（18）は、奥からの道の横の範囲（37.69 から先）に入らない。
    167.2 < 171.2 → 手前の入口の枕地の上で待つ。待つは 1 tick に 0.5 s 減るので、替わらない。n tick 目の人の
    後は 20.02 − 0.5 n: 38 tick 目まで (4, 0) にいる（40 tick 目は 0.02 s。41 tick 目に 0 になり、土台の道に
    失う時間が無いので入る）。44 tick 目には通路の中。遠回り 0 回。頼まない（人は (4.8, 18) のまま）。
    （隣の通路までの枕地の往復 2 × 2 ÷ 0.5 = 8 s を足さないと、奥から 163.2 < 167.2 で、回る事になる。）"""
    w, phys = _wide_waiting_partner(38.0)
    r = w.robots[0]
    r.pos = (4.0, 0.0)
    W.place(w, 1, (4.8, 18.0), kg=53.0 * W.RATE)
    for n in range(1, 45):
        assert not W.tick_with(w, phys, [1], n)
        st = W.stats(w)
        if n <= 38:
            assert W.at(r.pos, 4.0, 0.0), (n, r.pos)
        assert W.at(w.pickers[1].pos, 4.8, 18.0) and (st.n_detour, st.n_step_back) == (0, 0), n
    assert r.pos[0] == pytest.approx(4.0) and r.pos[1] > 0.0


def test_gap_h8_crossing_aisle_counts_waiting_not_only_asking() -> None:
    """(h8) 渡る通路で失う見込みは、(h5) と同じに「待つか、道を空けてもらうかの小さい方」。
    標準 κ3・畝間 2.5 m。相手のいない台が、通路 2 の手前の入口 (5, 0) から、奥の枕地 (5, 40) へ。通路 2 の
    両面 y = 10 に 2 人（間は通れない）。2 人とも、あと 5.0 s で摘み終えて離れる（5.0 × RATE kg）。
    - 通路 2 を渡る: 40 m = 80 s + 待つ max(0, 5.0 − 横の範囲へ着くまで 8.936 ÷ 0.5 = 17.872 s) = 0 s
      （起点の決め 2026-12-23）。頼むなら max(2.757, (1.878 + 2.128) ÷ 0.5) + 2.757 = 10.770 s。
    - 隣の通路（x = 2.5 か 7.5）を渡る: 枕地 2.5 + 2.5 = 5 m = 10 s 余分で、90 s。
    80 < 90 → 通路 2 のまま: 8 tick の間、台の x は 5.0（枕地を横へ走らない）。遠回り 0 回。頼まない。
    （失う見込みを「道を空けてもらう」だけで出すと 80 + 10.770 = 90.77 > 90 で、隣の通路へ回る事になる。）"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    r = w.robots[0]
    r.serving, r.phase, r.pos = None, R.IDLE, (5.0, 0.0)
    W.place(w, 1, (3.95, 10.0), kg=5.0 * W.RATE)
    W.place(w, 2, (6.05, 10.0), kg=5.0 * W.RATE)
    for n in range(1, 9):
        W.tick_with(w, phys, [1, 2], n, target=(5.0, 40.0), stop=0.0)
        st = W.stats(w)
        assert r.pos[0] == pytest.approx(5.0), (n, r.pos)
        assert (st.n_detour, st.n_step_back) == (0, 0), n


# ===== (h10) 満杯前に出た台 =====
def test_gap_h10_early_vehicle_enters_by_the_run_to_the_stop_before_the_spot() -> None:
    """(h10)「満杯までの見込みが、入口から見込んだ場所の手前まで走る時間以下になった時に、入る」。
    標準 κ3・畝間 2.0 m。相手は (3.2, 14) で摘んでいて、見込んだ場所も (3.2, 14)。台は入口 (4, 0)。
    見込んだ場所の手前（受け渡しの距離）まで 14 + 0.8 − 2.0 = 12.8 m ÷ 0.5 = 25.6 s。
    - 満杯まで 25.7 s（> 25.6）: まだ入らない（入口で 0.5 s 待つ）。
    - 満杯まで 25.5 s（≤ 25.6）: 入る → (4, 0.25)。
    （待つ所〈相手の後ろ 14 − 1.064 − 0.05 = 12.886 m。25.77 s〉までの時間で見ると、25.7 s でも入る事になる。
    S の test_req19 の 30 s・25 s は、どちらの数え方でも同じ結果になる。）"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, p = w.robots[0], w.pickers[0]
    W.place(w, 0, (3.2, 14.0))
    r.pos = (4.0, 0.0)
    _early(r, (3.2, 14.0))
    p.crate_kg = w.box_kg - W.RATE * 25.7
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.0) and r.wait_empty_s == 0.5
    p.crate_kg = w.box_kg - W.RATE * 25.5
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.25)


@pytest.mark.parametrize("y,near", [(28.0, True), (20.0, False)])
def test_gap_h10_entrance_of_an_early_wide_vehicle_counts_the_way_back(y: float, near: bool
                                                                        ) -> None:
    """(h10)「待つ入口は、max(満杯まで, 道のり ÷ 速さ + 台が失う) + 人が失う × 重み（+ (h7) の戻る時間）」。
    幅 1.32 m・畝間 2.0 m。台は拠点。相手は (3.2, 30) で摘み続け、満杯まで 200 s。見込んだ場所も (3.2, 30)。
    手前の道の右の面 (4.8, y) に、摘み続ける相手でない人（100 kg。待っても離れない）。
    - 手前から: 止まる所 28.8。走る (4 + 28.8) ÷ 0.5 = 65.6 s。人に、道の終わりの先（28.8 + 1.5615）へ歩いて
      もらう: 人が失う L = (0.5 + 1.5115 + d) ÷ 0.5 + 交換 10 + (d + 1.5115) ÷ 0.5（d = 28.8 − y）。戻る 57.6 s。
      max(200, 65.6) + L + 57.6 = 257.6 + L。
    - 奥から（通路 0 を渡る）: 止まる所 31.2（横の範囲 29.69 から先。人は入らない）。走る (40 + 4 + 8.8)
      ÷ 0.5 = 105.6 s。戻る 8.8 ÷ 0.5 + 80 = 97.6 s。max(200, 105.6) + 97.6 = 297.6 s。
    - y = 28（d = 0.8）: L = 5.623 + 10 + 4.623 = 20.2 s → 手前 277.8 < 297.6 → 手前の入口へ: n tick 目に
      (0.5 n, 0)。遠回り 0 回。（戻る時間を足さないと、手前 220.2 > 奥 200 で、回る事になる。）
    - y = 20（d = 8.8）: L = 21.623 + 10 + 20.623 = 52.2 s → 手前 309.8 > 297.6 → 奥の入口へ: n tick 目に
      (0, 0.5 n)。遠回り 1 回。（人が失う時間を入れないと、手前 257.6 で、回らない事になる。）"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.place(w, 0, (3.2, 30.0))
    w.pickers[0].crate_kg = 20.0 - 200.0 * W.RATE
    w.robots[0].goal = (3.2, 30.0)
    W.place(w, 1, (4.8, y))
    for n in range(1, 5):
        assert not W.tick(w)
        assert W.at(w.robots[0].pos, *((0.5 * n, 0.0) if near else (0.0, 0.5 * n))), n
    assert W.stats(w).n_detour == (0 if near else 1)


def test_gap_h10_vehicle_behind_its_partner_does_not_ask_the_person_beside_its_place() -> None:
    """(h10)「着いた後に相手が満杯になる見込みの間は、まだ道を空けてもらわない」を、相手の後ろで待つ台が
    付いて行く形で見る（摘み終えた側の待つ所の横に、相手でない人がいる時。待つ間、その人を歩かせない）。
    標準 κ3・畝間 2.0 m。台は通路 2 の (4, 3.0)。相手（人 0）は、左の面を y = 5.0 から 0.4 m おきに奥へ摘み進む
    （1 房 10 s = 10 × RATE kg）。箱の残りは 115 s 分で、12 房めの y = 9.4 の途中で満杯（見込んだ場所 (3.2, 9.4)）。
    右の面 (4.8, 5.3) に、摘み続ける相手でない人 1（100 kg）。
    - 台は、相手の摘み終えた側（手前）にいて、相手の後ろ（相手から 横の範囲 + 0.05 = 1.114 m。初めは
      5.0 − 1.114 = 3.886 まで詰める。2e の決め 2026-12-22）で待ち、相手が進めば付いて行く。人 1 が横の
      範囲に入るのは、台の y ≥ 5.3 − 1.064 = 4.236 の時（3.886 の次の 4.136 までは進める）。
    - 60 s（120 tick）の間、満杯までの見込みは 115 − 0.5 n ≥ 55 s で、台が走る時間（見込んだ場所の手前まで
      (9.4 + 0.8 − 2.0 − 3.0) ÷ 0.5 = 10.4 s 以下）より長い → 人 1 には頼まない（相手の後ろへ付いて行く
      動きは「すぐ頼む」に入らない。起点の決め 2026-12-22）。
    - 台の動き（0.25 m/tick）: 1〜4 tick 目に 3.25・3.5・3.75・3.886（相手 5.0 の後ろ）。相手は、1 房めを
      20 tick 目に摘み終え、0.4 m を歩いて（0.395 + 0.005）5.4 へ。台は、その tick に詰め始める: 3.886 → 4.136
      （横の範囲の端 5.2 < 5.3）。次に進む先 4.286（= 5.4 − 1.114）は、進む範囲の横（〜 5.35）に人 1 が入る
      ので、その場 4.136 で止まる（(h5): この tick に進む範囲の横に通れない組がいる間、その場で止まる）。
      その後、相手が 5.8・6.2・… と進んでも、4.136 のまま（詰める道のりは、120 tick 目でも 7.0 − 1.114 −
      4.136 = 1.75 m = 3.5 s で、満杯まで 55 s より短い → まだ頼まない）。4.236 を越える tick は無い。
    期待（120 tick の間）: 人 1 は (4.8, 5.3) のまま摘み続ける（道を空けた 0 回。よけて止まった秒 0。摘む量は
    100 − RATE × 60 kg に減る）。台は通路の中で 3.0 ≤ y < 4.236、かつ y ≤ 相手の y − 1.064。4〜20 tick 目は
    (4, 3.886)、24 tick 目から（相手が歩く tick の端数を 1〜2 tick 見て）は (4, 4.136)。人で待った秒 0
    （止まった秒は、満杯を待った秒）。"""
    w, phys, r, p = _inside("vsp_r20", W.STANDARD3, (4.0, 3.0))
    k = 10.0 * W.RATE
    _rows(p, 3.2, [5.0 + 0.4 * i for i in range(30)], [k] * 30, 115.0, w.box_kg)
    W.place(w, 1, (4.8, 5.3))
    v = w.pickers[1]
    _early(r, (3.2, 9.4))
    for n in range(1, 121):
        _step(w, phys, [0, 1], n)
        assert W.at(v.pos, 4.8, 5.3) and W.stats(w).n_step_back == 0, n
        assert r.pos[0] == pytest.approx(4.0) and 3.0 - 1e-6 <= r.pos[1] < 4.236, (n, r.pos)
        assert r.pos[1] <= p.pos[1] - B3 + 1e-6, (n, r.pos, p.pos)
        if 4 <= n <= 20:
            assert W.at(r.pos, 4.0, 3.886), (n, r.pos)
        if n >= 24:
            assert W.at(r.pos, 4.0, 4.136), (n, r.pos)
    st = W.stats(w)
    assert v.pick_left == pytest.approx(100.0 - W.RATE * 60.0, abs=1e-6)
    assert v.phase_s[P.YIELD] == 0.0 and (st.person_wait_s, st.n_forced) == (0.0, 0)


def _ahead_world(left_s: float, bunch_s: float) -> tuple[World, PhysicsParams, RobotRT, PickerRT]:
    """幅 1.32 m・畝間 2.0 m。台は通路 2 の (4, 34)。相手（人 0）は、左の面を y = 30.0 から 0.5 m おきに奥へ
    摘み進む（1 房 bunch_s 秒）。箱の残りは left_s 秒分（12.5 房分）で、13 房めの y = 36.0 の途中で満杯。
    配車が見込んだ場所は (3.2, 36)。台は、相手がこれから摘む範囲（30〜36）の中 = 相手の先の側にいる。"""
    w, phys, r, p = _inside("vsp_r20", W.W132, (4.0, 34.0))
    k = bunch_s * W.RATE
    _rows(p, 3.2, [30.0 + 0.5 * i for i in range(19)], [k] * 19, left_s, w.box_kg)
    _early(r, (3.2, 36.0))
    return w, phys, r, p


def test_gap_h10_vehicle_ahead_of_its_partner_waits_beyond_the_spot() -> None:
    """(h10)「満杯を待つ場所」の、台が相手の先の側にいる時の ①（見込んだ場所の先で待つ）。_ahead_world
    （1 房 12 s・満杯まで 150 s + 房の間の歩き 12 × 0.5 ÷ 0.79 = 7.6 s）。相手でない人・箱はいない。
    - ① 見込んだ場所の先 = 36 + 横の範囲 1.5115 + 0.05 = 37.5615（奥の端まで 2.4385 > 1.5115 なので、通路の中）。
      移る道にだれもいない: 人が失う時間 0。台の時間は、満杯までは数えない → 見込み 0。
    - ② 相手に、入口の枕地まで 30 m 歩いてもらう: 相手が失う時間が、行き帰りの歩きだけで 2 × 30 ÷ 0.79 = 76 s。
    - ③ 奥の枕地へ出て入り直す: 見込み 0（① と同じ）。同じ時は ① → ③ → ② の順 → ①。
    期待: 台は、奥へ 3.5615 m（0.25 m ずつ 14 tick で 37.5、15 tick 目に 37.5615）。決めるのが 2 tick 遅れても
    18 tick 目には (4, 37.5615) にいて、相手が 36 の房に着くまで、そこにいる。着いた後は、相手が次に摘む房 36.5 も
    区間に入る（(h10)「今の位置・次に摘む房・見込んだ場所を、全部含む区間」）ので、36.5 + 1.5615 = 38.0615 へ離れる。y は減らない。相手には頼まない
    （道を空けた 0 回）。人で待った秒 0。相手が満杯で待ち始めたら、受け渡しの距離（36 + 1.2 = 37.2）へ寄り、
    満杯から 10 s（20 tick）以内に受け渡しが始まる（荷台 1 箱）。"""
    w, phys, r, p = _ahead_world(150.0, 12.0)
    full, served, top, beside, moved_on = 0, 0, 34.0, 0, False
    for n in range(1, 361):
        _step(w, phys, [0], n)
        if not full and p.phase is P.WAITING:
            full = n
        if not full:
            assert r.pos[0] == pytest.approx(4.0) and r.pos[1] >= top - 1e-9, (n, r.pos)
            top = r.pos[1]
            assert W.stats(w).n_step_back == 0, n
            if n >= 18 and p.pos[1] < 36.0 - 1e-6:
                assert W.at(r.pos, 4.0, 37.5615), (n, r.pos)
            beside = beside + 1 if p.pos[1] >= 36.0 - 1e-6 else 0
            if beside >= 3:                                # 0.5 m ÷ 0.25 m = 2 tick で離れ終える（1 tick の遅れまで）
                assert W.at(r.pos, 4.0, 38.0615), (n, r.pos)
                moved_on = True
        if r.bin_count == 1:
            served = n
            break
    st = W.stats(w)
    assert moved_on
    assert 300 <= full <= 330 and 0 < served - full <= 20, (full, served)
    assert (st.person_wait_s, st.n_forced, st.n_retreat, st.n_detour) == (0.0, 0, 0, 0)


def test_gap_h10_vehicle_ahead_does_not_choose_a_place_it_cannot_stop_at() -> None:
    """(h10) ①「途中か着く所に、相手でない人・箱がいて、頼んでも止まれない時は、選ばない」。_ahead_world
    （1 房 32 s・満杯まで 400 s）に、右の面 (4.8, 37.5) の箱を足す（幅 1.32 m は、箱 1 つの横も通れない:
    0.864 + 1.32 + 0.3 = 2.484 > 2.0。箱には頼めない）。
    - ① 37.5615 は、箱の横（37.5 ± 1.5115）なので、止まれない。その手前で、見込んだ場所から 1.5615 m
      離れる所は無い → 選ばない。③ の奥の枕地へ出る道も、箱の横を通るので ∞。
    - 残るのは、相手のいる側（手前）へ出る形（②。③ の手前へ出る道も、② と同じに、相手に空けてもらう）:
      相手は、台の前を、入口の枕地まで 30 m 歩く（76 tick）。台は 34 m（136 tick）。相手は、台が枕地へ
      出て来るまで枕地で待ち、30 m 戻る（76 tick）。満杯まで 400 s あるので、台は、その後も入口で待つ。
    期待: 選んだら、すぐ頼む → 10 tick 目までに、道を空けた 1 回。台は、箱の側（奥）へは進まない（y ≤ 34）。
    150 tick 目までに (4, 0) へ出る。240 tick 目には、相手は (3.2, 30) へ戻って摘んでいて、台は (4, 0) にいる
    （入り直すのは、満杯までの見込みが、入口から見込んだ場所の手前まで 34.8 ÷ 0.5 = 69.6 s 以下になった時）。
    箱の横を 0.5 m 取れずに通った数 0。"""
    w, phys, r, p = _ahead_world(400.0, 32.0)
    w.ground.append(W.crate(0, (4.8, 37.5)))
    out = 0
    for n in range(1, 241):
        _step(w, phys, [0], n)
        assert r.pos[0] == pytest.approx(4.0) and r.pos[1] <= 34.0 + 1e-9, (n, r.pos)
        if n == 10:
            assert W.stats(w).n_step_back == 1
        if not out and W.at(r.pos, 4.0, 0.0):
            out = n
    st = W.stats(w)
    assert 0 < out <= 150 and W.at(r.pos, 4.0, 0.0)
    assert W.at(p.pos, 3.2, 30.0) and p.phase is P.PICKING
    assert (st.n_step_back, st.n_forced_crate, st.n_forced) == (1, 0, 0)


def test_gap_h10_vehicle_in_the_way_of_its_partner_moves_just_beyond_the_spot() -> None:
    """(h10) 台が相手の先の側にいて、相手がその台に当たって歩けなくなる形（「満杯を待つ場所」の比べが先）。
    標準 κ3・畝間 2.0 m（機体の真横へは、相手も入れない: 2.0 ÷ 2 − 1.192 ÷ 2 = 0.404 < 0.75）。台は通路 2 の
    (4, 3.0)。相手（人 0）は、左の面 (3.2, 5.0) から、手前の房 (3.2, 2.0)（100 kg）へ歩く。満杯まで 300 s。
    見込んだ場所は (3.2, 2.0)。相手がこれから摘む範囲（5.0 → 2.0）の中に、台がいる。
    - ① 見込んだ場所の先（相手の進む向きの先 = 手前）= 2.0 − 1.064 − 0.05 = 0.886（入口まで 2.0 > 1.064 なので、
      通路の中）。移る道にだれもいない: 見込み 0。
    - ③ 手前の枕地へ出て入り直す: 見込み 0。同じ時は ① → ③ → ② の順 → ①。② は、相手が奥の枕地まで歩く。
    期待: 台は、手前へ 2.114 m（0.25 m ずつ 8 tick で 1.0、9 tick 目に 0.886）。決めるのが遅れても 12 tick 目
    には (4, 0.886) にいて、60 tick 目まで、そこにいる（枕地へは出ない）。y は増えない。相手は、25 tick 目
    までに (3.2, 2.0) で摘んでいる（3.0 m ÷ 0.395 = 7.6 tick + 台が空けるまで）。相手には頼まない
    （道を空けた 0 回）。人で待った秒 0。"""
    w, phys, r, p = _inside("vsp_r20", W.STANDARD3, (4.0, 3.0))
    _rows(p, 3.2, [2.0], [100.0], 300.0, w.box_kg, phase=P.MOVING)
    p.pos = (3.2, 5.0)
    _early(r, (3.2, 2.0))
    top = 3.0
    for n in range(1, 61):
        _step(w, phys, [0], n)
        assert r.pos[0] == pytest.approx(4.0) and r.pos[1] <= top + 1e-9, (n, r.pos)
        top = r.pos[1]
        if n >= 12:
            assert W.at(r.pos, 4.0, 0.886), (n, r.pos)
        if n >= 25:
            assert W.at(p.pos, 3.2, 2.0) and p.phase is P.PICKING, (n, p.pos)
    st = W.stats(w)
    assert (st.n_step_back, st.person_wait_s, st.n_forced) == (0, 0.0, 0)
