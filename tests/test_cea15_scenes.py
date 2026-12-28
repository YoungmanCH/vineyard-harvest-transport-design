"""15-4（すれ違いと混雑）の、要件ごとの場面のテスト。見える量（台と人の位置・相・秒・記録の 27 列）だけで言う。

元は、4e の場面の表（cea154/scenes.md。今あるテストの docstring の手計算）。内部の名前に寄る確かめ（道の候補・
見込みの値・頼みの覚え）は、見える結果に言い直せる物だけを移した。要件との対応は、関数名の req の番号と、
下の REQ。今日のユーザー判断（2026-12-22）の 2 つは、test_judgment_ で始まる。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064 m）、w132 = 1.32 × 2.023 m（横の範囲 1.5115 m）。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。台 0.5 m/s、人 0.79 m/s。
"""
from __future__ import annotations

from dataclasses import fields

import pytest

from tests import _world15 as W  # noqa: E402
from src.sim_rt import agents, predict, traffic  # noqa: E402
from src.sim_rt.metrics import Metrics  # noqa: E402
from src.sim_rt.state import P, R  # noqa: E402

REQ = {
    1: ["test_req01_waits_at_the_near_entrance_for_people_who_leave_soon",
        "test_req01_detours_from_the_far_headland",
        "test_req01_03_06_11_13_14_asks_one_of_a_pair",
        "test_req01_21_turns_back_inside_for_people_it_cannot_ask",
        "test_req01_turns_back_away_from_what_blocks_it",
        "test_req01_wide_vehicle_enters_and_asks_rather_than_waits"],
    2: [], 3: ["test_req01_03_06_11_13_14_asks_one_of_a_pair"],
    4: ["test_req01_03_06_11_13_14_asks_one_of_a_pair"],
    5: ["test_req05_08_waits_at_the_entrance_when_only_crates_block_both_ways",
        "test_req05_waits_at_the_entrance_for_people_it_cannot_ask"],
    6: ["test_req01_03_06_11_13_14_asks_one_of_a_pair",
        "test_req06_07_11_12_13_wide_vehicle_asks"],
    7: ["test_req06_07_11_12_13_wide_vehicle_asks"],
    8: ["test_req05_08_waits_at_the_entrance_when_only_crates_block_both_ways"],
    9: [], 10: [],
    11: ["test_req01_03_06_11_13_14_asks_one_of_a_pair",
         "test_req06_07_11_12_13_wide_vehicle_asks"],
    12: ["test_req06_07_11_12_13_wide_vehicle_asks"],
    13: ["test_req01_03_06_11_13_14_asks_one_of_a_pair",
         "test_req06_07_11_12_13_wide_vehicle_asks"],
    14: ["test_req01_03_06_11_13_14_asks_one_of_a_pair"],
    15: ["test_req15_person_beside_a_stopped_vehicle_keeps_picking"],
    16: [], 17: [], 18: [],
    19: ["test_req19_early_vehicle_enters_when_the_fill_estimate_reaches_the_run_time"],
    20: ["test_req20_waits_outside_while_the_partner_is_not_in_the_aisle"],
    21: ["test_req21_record_has_the_27_columns",
         "test_req01_21_turns_back_inside_for_people_it_cannot_ask"],
}


# ===== 要件 1（待つ・回る・道を空けてもらうを、時間で比べる） =====
def test_req01_waits_at_the_near_entrance_for_people_who_leave_soon():
    """相手 (3.95, 20) の手前の両面 y = 10 に 2 人。2 人ともすぐ離れる（摘む量 0.1 kg ÷ RATE = 5.1 s）。待つ 5.1 s <
    道を空けてもらう 10.8 s < 回る 80 s（反対の枕地から入る道は 40 m 長い）なので、近い入口へ向かう:
    0.5 m ずつ、n tick 目に (0.5 n, 0)。遠回りの回数は 0。
    道を空けてもらう = 歩く 2.178 ÷ 0.79 = 2.757 s、失う max(2.757, (1.878 + 2.128) ÷ 0.5 = 8.013) + 2.757 =
    10.770 s（人が失う時間の待つ分は、残った人の横を通り過ぎるまで。(h6)。起点の決め 2026-12-23）。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.place(w, 0, (3.95, 20.0))
    W.place(w, 1, (3.95, 10.0), kg=0.1)
    W.place(w, 2, (6.05, 10.0), kg=0.1)
    for n in range(1, 5):
        assert not W.tick(w) and W.at(w.robots[0].pos, 0.5 * n, 0.0)
    assert W.stats(w).n_detour == 0


def test_req01_detours_from_the_far_headland():
    """相手が奥の枕地のそば (3.95, 39.2)。手前の両面 y = 10 に、離れない 2 人（100 kg ÷ RATE = 5,143 s）。
    近い入口から入る道は 5 + 38.25 = 43.25 m で、1 人に道を空けてもらう見込み 10.770 s が乗る。反対の枕地から
    入る道は、通路に入らずに届く（枕地の上の (4.85, 40) から相手まで 0.15 + 0.8 + 1.05 = 2.0 m）: 40 + 4.85 =
    44.85 m で、1.6 m（3.2 s）長いだけ → 回る。0.5 m ずつ 90 tick 目（44.85 ÷ 0.5 = 89.7）に (4.85, 40) に着く。
    遠回り 1 回。人・箱で待った秒 0。だれにも頼まない（道を空けた回数 0）。
    10.770 s = max(2.757, (1.878 + 2.128) ÷ 0.5 = 8.013) + 2.757（人が失う時間の待つ分は、残った人の横を
    通り過ぎるまで。(h6)。起点の決め 2026-12-23）。
    近い入口 86.5 + 10.770 = 97.27 s > 反対の枕地 89.7 s。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.place(w, 0, (3.95, 39.2))
    W.place(w, 1, (3.95, 10.0))
    W.place(w, 2, (6.05, 10.0))
    n = 1
    while not W.tick(w):
        n += 1
        assert n <= 90
        if n == 2:
            assert W.at(w.robots[0].pos, 0.0, 0.5)                     # 1 tick 目: x = 0 の通路を奥へ
    st = W.stats(w)
    assert n == 90 and W.at(w.robots[0].pos, 4.85, 40.0)
    assert (st.n_detour, st.person_wait_s, st.n_forced, st.n_step_back) == (1, 0.0, 0, 0)


def test_req01_03_06_11_13_14_asks_one_of_a_pair():
    """向かい合う 2 人（y = 10・摘む量 100 kg）の間は通れない機体（標準 κ3・畝間 2.5 m。寄った 1 人の横なら通れる:
    0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5、2 人の間は 0.9 + 1.192 + 0.9 = 2.992 > 2.5）。待つ 5,143 s・回る 80 s より、
    1 人に道を空けてもらう（10.8 s）方が早いので、近い入口から入り、近づいてから頼む。台 0.25 m/tick、人 0.395。
    10.8 s = 歩く 2.757 + 待つ (8.013 − 2.757 = 5.256) + 戻る 2.757 = 10.770 s。待つ分は、頼んでから、台が残った
    人の横を通り過ぎるまで (1.878 + 2.128) ÷ 0.5 = 8.013 s（(h6)。起点の決め 2026-12-23）。世界が数える秒は、
    下の 10.5 s（tick の刻み: 歩く 3.0 + 待つ 4.5 + 戻る 3.0）。
    - 20 tick で入口 (5, 0)。n tick 目の終わりに y = 0.25 × (n − 20)。
    - 歩く先: 残る人から 2 × 1.064 + 0.05 = 2.178 m 先（12.178）。歩く 2.178 ÷ 0.79 = 2.757 s。頼むのは、台が
      横の範囲（10 − 1.064 = 8.936）に着くまでが 2.757 + 1.0 = 3.757 s 以下（残り 1.878 m 以下）になった tick:
      初めの y が 7.25 の 50 tick 目。同じ見込みの 2 人のうち、番号の若い人（左・人 1）。
    - 人 1 は 51〜56 tick 目に歩いて 12.178 に着く（5 × 0.395 + 0.203）。台は止まらない。56 tick 目に 9.0 へ
      進み、残った人（右）の横に入る（よける 1 回）。65 tick 目に 11.25 へ進み、人 1 の横に入る（よける 1 回）。
    - 人 1 は、57〜65 tick 目は 12.178 で待ち、66〜75 tick 目はよけて止まり（5.0 s）、76〜81 tick 目に戻る。
      道を空けて失った秒 (6 + 9 + 6) × 0.5 = 10.5 s（よける 5.0 s は別）。回数 1。
    - 台は 97 tick 目に 19.05 に着く（24.05 m ÷ 0.25 = 96.2）。待ち 0。
    1 人あたり（8 人）: 道を空けて失った 10.5 ÷ 8、よけた (5 + 5) ÷ 8。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    W.place(w, 0, (3.95, 20.0))
    W.place(w, 1, (3.95, 10.0))
    W.place(w, 2, (6.05, 10.0))
    arrived = 0
    for n in range(1, 98):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = n
        assert W.at(r.pos, *((0.25 * n, 0.0) if n <= 20 else (5.0, min(0.25 * (n - 20), 19.05)))), n
        want = (min(10.0 + 0.395 * max(n - 50, 0), 12.178) if n <= 75
                else max(12.178 - 0.395 * (n - 75), 10.0))
        assert a.pos == pytest.approx((3.95, want), abs=1e-6), n
        assert W.at(b.pos, 6.05, 10.0), n
        st = W.stats(w)
        assert st.n_step_back == (1 if n >= 51 else 0), n
        assert st.n_yield == (1 if n >= 56 else 0) + (1 if n >= 65 else 0), n
    st = W.stats(w)
    assert arrived == 97 and st.person_wait_s == 0.0 and st.n_person_waits == 0
    assert (st.n_detour, st.n_retreat, st.n_retreat_served, st.n_forced) == (0, 0, 0, 0)
    assert a.phase_s[P.YIELD] == pytest.approx(15.5) and b.phase_s[P.YIELD] == pytest.approx(5.0)
    assert st.make_way_per_picker_s == pytest.approx(10.5 / 8)
    assert st.yield_per_picker_s == pytest.approx(10.0 / 8)
    assert (st.n_step_back, st.n_yield, st.person_block_per_picker_s) == (1, 2, 0.0)


def _resting_pair(w, y: float) -> None:
    for pid, x in ((1, 3.95), (2, 6.05)):
        W.place(w, pid, (x, y))
        w.pickers[pid].rest_remaining_s = 600.0


def test_req01_21_turns_back_inside_for_people_it_cannot_ask():
    """通路の中 (5, 5) を奥へ進んで来た台。前の 2 人（y = 7）が休憩中（あと 600 s。終わるまで頼まない）で、
    離れるまでも長い（600 s + 5,143 s）。今の道は 14.05 m = 28.1 s + 頼めるまでの遅れ 600 − 0.936 ÷ 0.5 =
    598.128 s + 人が失う 13.241 s = 639.469 s。手前の枕地へ出て、隣の通路（x = 2.5）を渡り、反対から入る道は
    5 + 2.5 + 40 + 2.5 + 19.05 = 69.05 m = 138.1 s。先を見て、止まらずに、すぐ引き返す: 1 tick 目に (5, 4.5)、
    2 tick 目に (5, 4.0)。(5, 0)・(2.5, 40) を通り、139 tick 目に (5, 20.95) に着く（200 tick 後もそこ）。
    引き返し 1 回（遠回りには数えない）。2 人の横（7 ± 1.064）は通らない。人・箱で待った秒 0。頼まない。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.enter(w, 0, (5.0, 5.0))
    W.place(w, 0, (3.95, 20.0))
    _resting_pair(w, 7.0)
    pts = []
    for _ in range(200):
        W.tick(w)
        pts.append(w.robots[0].pos)
    st = W.stats(w)
    assert W.at(pts[0], 5.0, 4.5) and W.at(pts[1], 5.0, 4.0)
    assert W.visited(pts, 5.0, 0.0) and W.visited(pts, 2.5, 40.0) and W.at(pts[-1], 5.0, 20.95)
    assert not W.beside(pts, 7.0, 1.064, 5.0)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.n_forced) == (1, 0, 0, 0)
    assert (st.n_step_back, st.person_wait_s) == (0, 0.0)


def test_req01_turns_back_away_from_what_blocks_it():
    """引き返すのは、相手から離れる向きの枕地へ。奥から (5, 15) まで下って来た台が、拠点 (0, 0) へ向かう。前に、
    休憩中（あと 600 s）の 2 人（y = 12）: 今の道は 20 m = 40 s + 頼めるまでの遅れ 600 − 1.936 ÷ 0.5 = 596.128 s
    + 人が失う 10.770 s = 646.898 s。奥の枕地へ出て、隣の通路（x = 2.5）を通る道は 25 + 2.5 + 40 + 2.5 = 70 m
    = 140 s。すぐ引き返す: (5, 15.5)・(5, 16)・(5, 16.5)・(5, 17)。(5, 40)・(2.5, 40)・(2.5, 0) を通って (0, 0)。
    引き返し 1 回・遠回り 0 回。後退の途中（6 tick 後 (5, 18)）で 2 人がいなくなれば、次の tick に (5, 17.5)。
    10.770 s = max(2.757, (1.878 + 2.128) ÷ 0.5 = 8.013) + 2.757（人が失う時間の待つ分は、残った人の横を
    通り過ぎるまで。(h6)。起点の決め 2026-12-23）。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    w.robots[0].serving = None
    W.enter(w, 0, (5.0, 15.0), far=True)
    _resting_pair(w, 12.0)
    pts = []
    for _ in range(4):
        W.tick(w, target=(0.0, 0.0), stop=0.0)
        pts.append(w.robots[0].pos)
    assert [q for q in pts] == [pytest.approx((5.0, y), abs=1e-6) for y in (15.5, 16.0, 16.5, 17.0)]
    assert W.stats(w).n_retreat == 1
    for _ in range(400):
        if W.tick(w, target=(0.0, 0.0), stop=0.0):
            break
        pts.append(w.robots[0].pos)
    st = W.stats(w)
    assert W.visited(pts, 5.0, 40.0) and W.visited(pts, 2.5, 40.0) and W.visited(pts, 2.5, 0.0)
    assert not W.visited(pts, 0.0, 40.0) and not W.beside(pts, 12.0, 1.064, 5.0)
    assert w.robots[0].pos == (0.0, 0.0)
    assert (st.n_retreat, st.n_detour, st.n_forced, st.person_wait_s) == (1, 0, 0, 0.0)

    w = W.lane_world(W.phys_fix(3, W.STANDARD3))                        # 後退の途中で、前の 2 人がいなくなった
    w.robots[0].serving = None
    W.enter(w, 0, (5.0, 15.0), far=True)
    _resting_pair(w, 12.0)
    for _ in range(6):
        W.tick(w, target=(0.0, 0.0), stop=0.0)
    assert W.at(w.robots[0].pos, 5.0, 18.0)
    w.pickers[1].pos = w.pickers[2].pos = (40.0, 40.0)
    W.tick(w, target=(0.0, 0.0), stop=0.0)
    assert W.at(w.robots[0].pos, 5.0, 17.5) and W.stats(w).n_retreat == 1


# ===== 要件 5・8（頼まない相手・どれも選べない時） =====
def _facing_pair_world():
    """幅 1.32 m・畝間 2.0 m。通路 2 の y = 10 に、向かい合う 2 人（左が台 0 の相手。2 人とも、ロボットを待つ）。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.place(w, 0, (3.2, 10.0), phase=P.WAITING)
    W.place(w, 1, (4.8, 10.0), phase=P.WAITING)
    w.pickers[0].crate_kg = 20.0
    return w, phys


def test_req05_08_waits_at_the_entrance_when_only_crates_block_both_ways():
    """箱だけで通れない組には、頼む相手がいない。幅 1.32 m・畝間 2.0 m は、箱 1 つの横も通れない（0.864 + 1.32 +
    0.3 = 2.484 > 2.0）。相手は (3.2, 10)。近い入口の側 (3.2, 5) と、反対の側 (3.2, 15) の両方に箱: 待つのも、
    頼むのも、回るのも ∞ → 土台の道の入口 (4, 0) まで走り、枕地の上で待つ（通路へ入らない）。
    0.5 m ずつ 8 tick で入口。9〜12 tick 目の 4 tick = 2.0 s を待つ（待ち始めた回数 1）。遠回り・引き返し 0。
    箱が無くなれば、次の tick に入る: (4, 0.5)（向かいの人には、近づいてから頼む。まだ歩かせない）。"""
    w, _ = _facing_pair_world()
    r = w.robots[0]
    w.ground.append(W.crate(0, (3.2, 5.0)))
    w.ground.append(W.crate(1, (3.2, 15.0)))
    for n in range(1, 13):
        assert not W.tick(w)
        assert W.at(r.pos, min(0.5 * n, 4.0), 0.0), n
        assert W.stats(w).n_person_waits == (0 if n <= 8 else 1), n
    st = W.stats(w)
    assert st.person_wait_s == pytest.approx(2.0)
    assert (st.n_detour, st.n_retreat, st.n_aisle_waits, st.n_step_back) == (0, 0, 0, 0)
    w.ground.clear()
    assert not W.tick(w) and W.at(r.pos, 4.0, 0.5)
    st = W.stats(w)
    assert st.person_wait_s == pytest.approx(2.0) and st.n_step_back == 0
    assert W.at(w.pickers[1].pos, 4.8, 10.0)


def test_req01_wide_vehicle_enters_and_asks_rather_than_waits():
    """幅 1.32 m・畝間 2.0 m。相手 (3.2, 10)。向かいの人 (4.8, 10) が摘み続ける（100 kg = 5,143 s で離れる）。
    道を空けてもらう見込みは 12.246 s（下の test_req06_… の手計算）で、待つより早い → 入口で待たずに入る:
    8 tick で入口 (4, 0)、9 tick 目に (4, 0.5)。人・箱で待った秒 0。"""
    w, _ = _facing_pair_world()
    W.place(w, 1, (4.8, 10.0))
    for _ in range(9):
        assert not W.tick(w)
    assert W.at(w.robots[0].pos, 4.0, 0.5) and W.stats(w).person_wait_s == 0.0


def test_req05_waits_at_the_entrance_for_people_it_cannot_ask():
    """手前（y = 10）にも奥（y = 30）にも、寄っても通れない 2 人の組がいて、みな休憩中（あと 600 s。終わるまで
    頼まない）→ 近い入口（枕地の上）で止まって待つ（中へ入って、人の手前で止まらない。頼めるまでの遅れは、
    どちらの入口からも 600 − 8.936 ÷ 0.5 = 582.128 s。回る道は 80 s 長い）。0.5 m ずつ 10 tick で入口 (5, 0)、
    80 tick までの 70 tick = 35.0 s を待つ（1 回）。手前の 2 人が離れたら、次の tick に入る: (5, 0.5)。"""
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    W.place(w, 0, (3.95, 20.0))
    for pid, pos in ((1, (3.95, 10.0)), (2, (6.05, 10.0)), (3, (3.95, 30.0)), (4, (6.05, 30.0))):
        W.place(w, pid, pos)
        w.pickers[pid].rest_remaining_s = 600.0
    for _ in range(80):
        W.tick(w)
    st = W.stats(w)
    assert W.at(w.robots[0].pos, 5.0, 0.0)
    assert st.person_wait_s == pytest.approx(35.0) and st.n_person_waits == 1
    assert (st.n_detour, st.n_forced, st.aisle_wait_s, st.n_step_back) == (0, 0, 0.0, 0)
    w.pickers[1].pos = w.pickers[2].pos = (40.0, 40.0)
    W.tick(w)
    assert W.at(w.robots[0].pos, 5.0, 0.5) and W.stats(w).n_yield == 0


# ===== 要件 6・7・11・12・13（人 1 人の横も通れない機体が、道を空けてもらう） =====
def test_req06_07_11_12_13_wide_vehicle_asks():
    """人 1 人の横も通れない機体（幅 1.32 m・畝間 2.0 m。横の範囲 1.5115 m）は、道の上の人に、台の前を歩いて、道の
    終わりの先へ出てもらう。相手（左・y = 10）の 1.2 m 手前の 8.8 で止まる（道のり 0.8 + 1.2 = 2.0 m）。向かいの
    人（右・y = 10。ロボットを待つ人で、向かう台はいない = 待っても離れない）が、機体の中心が 8.4885 より先で
    横に入る。
    - 歩く先: 8.8 + 1.5115 + 0.05 = 10.3615（歩く 0.3615 m）。頼むのは、台が横の範囲に着く 1.0 秒前（0.5 m =
      2 tick 分）。失う見込み = (0.5 + 1.5115 − 1.2) ÷ 0.5 = 1.623 s + 交換 10 s
      + (1.5115 − 1.2) ÷ 0.5 = 0.623 s = 12.246 s。待つ ∞ より短い。反対の入口から入っても同じ人に頼むので、回らない。
    - 0.25 m ずつ 16 tick で入口 (4, 0)。n tick 目の終わりに y = 0.25 × (n − 16)。49 tick 目（初めの y が 8.0。
      横の範囲 8.4885 まで 0.4885 m ≤ 0.5）に頼み、50 tick 目に、人は 10.3615 へ歩く（1 tick。回数 1）。
      台は止まらずに、52 tick 目に 8.8 に着き、相手と受け渡す。
    - 道を空けた人は、台が用を済ませる間（53〜56 tick 目）、そこで待つ。台が出て行く 57 tick 目（8.55・8.3・8.05・
      7.8 と離れる）に頼みが終わり、58 tick 目から戻れる（(p4)）。58 tick 目の頭は、元の位置 10 が、まだ台の横の範囲の
      中（8.55 + 1.5115 = 10.0615）なので、手前で待つ。59 tick 目の頭に外へ出て（8.3 + 1.5115 = 9.8115）、
      0.3615 m を 1 tick で戻る。ロボットを待つ人なので、道を空けた秒は「よける」に入らず、待ちのまま（60 tick = 30 s）。"""
    w, phys = _facing_pair_world()
    r, v = w.robots[0], w.pickers[1]
    arrived = 0
    for n in range(1, 53):
        if W.tick_with(w, phys, [1], n):
            arrived = n
        assert W.at(r.pos, *((0.25 * n, 0.0) if n <= 16 else (4.0, min(0.25 * (n - 16), 8.8)))), n
        assert v.pos == pytest.approx((4.8, 10.0 if n < 50 else 10.3615), abs=1e-6), n
        assert W.stats(w).n_step_back == (1 if n >= 50 else 0), n
    st = W.stats(w)
    assert arrived == 52 and st.person_wait_s == 0.0 and st.n_person_waits == 0
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.n_forced) == (0, 0, 0, 0)
    assert st.make_way_per_picker_s == 0.0
    assert agents._pickup(w, 0, phys, 0.5) == pytest.approx(0.5)        # 受け渡す
    assert r.serving is None and r.bin_count == 1 and w.pickers[0].phase is P.EXCHANGING
    for n in range(53, 57):
        W.people_tick(w, phys, [1], n)
        assert v.pos == pytest.approx((4.8, 10.3615), abs=1e-6), n
    r.busy_s = 0.0          # 用を済ませた（本物の流れでは、台は、荷役の残りが 0 になってから走る。cc の指摘）
    for n in range(57, 61):
        W.tick_with(w, phys, [1], n, target=(0.0, 0.0), stop=0.0)
        assert v.pos == pytest.approx((4.8, 10.3615 if n < 59 else 10.0), abs=1e-6), n
    assert W.at(r.pos, 4.0, 7.8) and W.stats(w).n_step_back == 1
    assert v.phase_s[P.YIELD] == 0.0 and v.cur_wait_s == pytest.approx(0.5 * 60)


# ===== 要件 15（止まって用を済ませている乗り物のそばの人） =====
def test_req15_person_beside_a_stopped_vehicle_keeps_picking():
    """標準 κ3・畝間 2.5 m。台は通路の中 (5, 10) で止まって、用を済ませている（交換の残り 10 s）。そのそば
    (3.95, 10.5) で、人 1 が摘んでいる（歩かない）。止まっている台のそばに人がいるのは普通のことで、何もしない:
    10 tick（5 s）の間、人は動かず、摘み続ける（100 − RATE × 5 = 100 − 0.0972 kg）。よける・道を空ける・
    手前で待つは、どれも 0。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    W.enter(w, 0, (5.0, 10.0))
    r, p = w.robots[0], w.pickers[1]
    r.serving, r.phase, r.busy_s = None, R.AT_PICKUP, 10.0
    W.place(w, 1, (3.95, 10.5))
    for n in range(1, 11):
        W.people_tick(w, phys, [1], n)
    st = W.stats(w)
    assert W.at(p.pos, 3.95, 10.5) and p.phase is P.PICKING and p.phase_s[P.YIELD] == 0.0
    assert p.pick_left == pytest.approx(100.0 - W.RATE * 5.0, abs=1e-6)
    assert (st.n_yield, st.n_step_back, st.n_person_blocks) == (0, 0, 0)


# ===== 要件 19・20（満杯前に出た台） =====
def _early_robot(w, goal) -> None:
    r = w.robots[0]
    r.pos, r.phase, r.serving, r.goal = (4.0, 0.0), R.TO_PICKUP, 0, goal


def test_req19_early_vehicle_enters_when_the_fill_estimate_reaches_the_run_time():
    """標準 κ3・畝間 2.0 m（人 1 人の横も通れない: 0.9 + 1.192 + 0.3 = 2.392 > 2.0）。相手は通路の中 (3.2, 14) で
    摘んでいて、見込んだ場所も (3.2, 14)。台は入口 (4, 0)。入口から見込んだ場所の手前まで: 14 + 0.8 − 2.0 =
    12.8 m ÷ 0.5 = 25.6 s。相手が満杯になるまでの見込み = 箱の残り ÷ 摘む速さ。
    - 残り RATE × 30 kg（30 s > 25.6 s）: まだ入らない。入口で 0.5 s 待ち、満杯を待った秒に数える（混雑の待ちには
      入らない）。
    - 残り RATE × 25 kg（25 s ≤ 25.6 s）: 入る。1 tick に 0.25 m → (4, 0.25)。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, p = w.robots[0], w.pickers[0]
    W.place(w, 0, (3.2, 14.0))
    p.crate_kg = w.box_kg - W.RATE * 30.0
    _early_robot(w, (3.2, 14.0))
    traffic.begin_tick(w, 0.5)
    assert agents._pickup(w, 0, phys, 0.5) == 0.5
    assert W.at(r.pos, 4.0, 0.0) and (r.wait_empty_s, r.travel_empty_m) == (0.5, 0.0)
    assert W.stats(w).person_wait_s == 0.0
    p.crate_kg = w.box_kg - W.RATE * 25.0
    traffic.begin_tick(w, 0.5)
    assert agents._pickup(w, 0, phys, 0.5) == 0.5
    assert W.at(r.pos, 4.0, 0.25) and r.travel_empty_m == pytest.approx(0.25)


def test_req20_waits_outside_while_the_partner_is_not_in_the_aisle():
    """標準 κ3・畝間 2.0 m、走る 0.5 m/s。相手は、まだその通路にいない（奥の枕地の上）。
    - 入口 (4, 0) で 1 tick: 動かない。待った 0.5 s は、ロボットの「満杯を待った秒」に入る（人・箱で待った秒は 0）。
    - 通路の中 (4, 1.0) にいて、見込んだ場所 (3.2, 1.5) のすぐそば（道のり 0.5 + 0.8 = 1.3 m ≤ 2 m）でも、
      相手がいなければ外へ出る: 1 tick に 0.25 m、手前の枕地へ → (4, 0.75)。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r = w.robots[0]
    _early_robot(w, (3.2, 14.0))
    traffic.begin_tick(w, 0.5)
    assert agents._pickup(w, 0, phys, 0.5) == 0.5
    assert W.at(r.pos, 4.0, 0.0)
    assert (r.wait_empty_s, r.wait_loaded_s, r.travel_empty_m) == (0.5, 0.0, 0.0)
    st = W.stats(w)
    assert (st.person_wait_s, st.n_person_waits) == (0.0, 0)
    r.serving, r.goal = None, None                # 置く間は、用事を外す（満杯前の台は、相手のいない通路に入らない）
    W.enter(w, 0, (4.0, 1.0))
    r.serving, r.goal = 0, (3.2, 1.5)
    traffic.begin_tick(w, 0.5)
    assert agents._pickup(w, 0, phys, 0.5) == 0.5
    assert W.at(r.pos, 4.0, 0.75) and r.travel_empty_m == pytest.approx(0.25)
    assert r.wait_empty_s == 0.5


# ===== 要件 21（記録） =====
def test_req21_record_has_the_27_columns():
    """記録は 27 列（名前と順は API.md）。同じ名前の列が、試行の記録（Metrics）にある。混雑を書かない世界は
    記録が無い（None）。機体の寸法の 2 列は、設定の値。"""
    assert [f.name for f in fields(traffic.TrafficStats)] == W.NAMES and len(W.NAMES) == 27
    assert set(W.NAMES) <= {f.name for f in fields(Metrics)}
    w = W.lane_world(W.phys_fix(3, W.STANDARD3))
    st = W.stats(w)
    assert (st.vehicle_width_m, st.vehicle_length_m) == pytest.approx(W.STANDARD3)
    assert st.one_lane is True                    # 2 × 1.192 + 1.1 = 3.484 > 2.5
    assert traffic.stats(W.lane_world(W.phys_plain(3))) is None


# ===== 合否（小さい圃場を終わりまで） =====
@pytest.mark.parametrize("real", [False, True])
def test_pass_small_field_runs_to_the_end_without_impossible_moves(real):
    """小さい圃場（30 × 40 m・4 人・2 台・畝間 2.5 m・満杯で待つ）を終わりまで。機体は、標準 κ3 と、実験の w132・
    10 kg の箱。詰まらない。0.5 m 取れずに横を通った人・箱は 0。置けない箱 0。みな終わる。相の時間の和 =
    経過時間（人ごと）。届いた量 = 摘んだ量。"""
    phys = W.phys_real("w132", "kg10") if real else W.phys_fix(3, W.STANDARD3)
    w, m, t = W.run_small("vsp_r25", W.GATE, phys, 2)
    st = W.stats(w)
    assert st.stalled is False and (st.n_forced, st.n_forced_crate, st.n_drop_nowhere) == (0, 0, 0)
    assert all(p.phase is P.DONE for p in w.pickers)
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(t, abs=1e-6)
    assert m.n_forced == 0 and not m.stalled


# ===== 今日のユーザー判断（2026-12-22） =====
def test_judgment_waiting_vehicle_keeps_out_of_where_its_partner_will_pick():
    """満杯を待つ台は、相手がこれから摘む範囲とその横に止まらず、相手の摘み終えた側で待つ（見回りの試行 105 の形）。
    幅 1.32 × 2.023 m（横の範囲 1.5115 m）・畝間 2.5 m・10 kg の箱・1 台。通路 2（中心 x = 5.0）。
    - 台は (5, 1.06) で人 1 から箱を受け取った直後（荷台 1 箱）。次の相手は人 0: 面 6.05 の y = 0.47 から奥へ、
      0.3575 m おきの房（1 房 0.49 kg）を摘み進む。箱は 7.795 kg。残り 2.205 kg = 0.49 × 4 + 0.245 なので、
      5 つめの房 y = 0.47 + 4 × 0.3575 = 1.9 の途中で満杯（見込んだ場所 (6.05, 1.9)）。満杯まで 2.205 ÷ RATE =
      113.4 s + 歩く 4 × 0.3575 ÷ 0.79 = 1.8 s = 115.2 s。
    - 人 1（相手でない。受け渡したばかりで箱は空）は、面 3.95 の y = 2.31 から奥へ、0.30 m おきに摘み進む。
    要件（(h10) の「満杯を待つ場所」）からの手計算。台 (y = 1.06) は、相手 (0.47) の先の側で、相手がこれから摘む
    範囲 0.47〜1.9 の中にいる。3 つの候補のうち、①見込んだ場所の先 1.9 + 1.5115 = 3.4115 は、人 1（2.31。頼むと、
    台が 115 s そこにいる間、戻れない）、③奥の枕地は、人 1 が 37.7 m 歩く。②相手に入口の枕地へ出てもらい、台も
    手前の枕地へ出るのが、いちばん短い:
    - 相手は 0.47 m を 2 tick で枕地へ出る（0.395 + 0.075）。台は、相手が出る 2 tick 目から動ける。止まるのは
      1 tick 目の 0.5 s。2〜6 tick 目に枕地へ出る（1.06 m = 0.25 × 4 + 0.06）。
    - 台が入口から横の範囲 1.5115 m だけ離れる（0.25 × 6 = 1.5 < 1.5115 → 7 tick。13 tick 目）と、相手は
      14〜15 tick 目に戻る。相手が失うのは 15 tick = 7.5 s。満杯は 115.2 + 7.5 = 122.7 s。
    - 満杯の後、台は、枕地から、相手の 2 m 手前（1.9 − (2.0 − 1.05) = 0.95）まで: 入口から 0.95 m = 1.9 s、
      入口から 1.5115 m 離れたままなら + 3.0 s = 4.9 s。ちょうど着くように入っていれば 0 に近い。
    - 人 1 は、台から離れる向きに摘み進むので、止められない（よけも無い）。
    期待（線は、上の手計算に、刻みの端数と、頼むまでの 1.0 s の余りを見た値。どの道を選ぶかは決めない）:
    1. 相手が満杯になるまでに、台が「相手の今の位置 − 1.5115 〜 1.9 + 1.5115」の中（通路の中）で止まっていた秒の
       合計が 5.0 s 以下（手計算 0.5 s。入り直しが、房の間の歩き 1.8 s だけ早く着く分を見る）。
    2. 人 1 が、位置も摘む量も変えずに続けて止まった秒は 5.0 s 以下（手計算 0。よける 1 回 5 s まで）。
       古いコードでは 55.5 s と 46.0 s。
    3. 相手は 130 s までに満杯になり（手計算 122.7 s）、満杯から 10 s 以内に受け渡しが始まる（手計算 4.9 s 以下）。
    4. 0.5 m 取れずに横を通った人は 0。詰まらない。"""
    phys = W.phys_real("w132", "kg10")
    w = W.lane_world(phys, "vsp_r25", r=1)
    r, p, q = w.robots[0], w.pickers[0], w.pickers[1]
    band, goal = 1.5115, (6.05, 1.9)
    assert w.box_kg == pytest.approx(10.0)
    W.enter(w, 0, (5.0, 1.06))
    W.walker(w, 0, 6.05, [0.47 + 0.3575 * k for k in range(41)], 0.49, 7.795)
    W.walker(w, 1, 3.95, [2.31 + 0.30 * k for k in range(41)], 0.49, 0.0)
    r.serving = 1
    traffic.handed(w, 0, 1)
    r.serving, r.phase, r.goal, r.bin_count, r.carrying_kg = 0, R.TO_PICKUP, goal, 1, 10.0
    in_zone = stall = worst = 0.0
    full = served = None
    for n in range(1, 401):
        was, seen = r.pos, (q.pos, q.pick_left, q.crate_kg)
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if full is None and p.phase is P.WAITING:
            full = n
        if full is None:
            inside = abs(r.pos[0] - 5.0) <= 1e-6 and 0.0 < r.pos[1] < 40.0
            if inside and r.pos == was and p.pos[1] - band <= r.pos[1] <= goal[1] + band:
                in_zone += 0.5
        stall = stall + 0.5 if (q.pos, q.pick_left, q.crate_kg) == seen else 0.0
        worst = max(worst, stall)
        if r.bin_count == 2:
            served = n
            break
    st = W.stats(w)
    assert full is not None and full * 0.5 <= 130.0, (full, in_zone, worst)
    assert served is not None and (served - full) * 0.5 <= 10.0, (full, served)
    assert in_zone <= 5.0, in_zone
    assert worst <= 5.0, worst
    assert st.n_forced == 0 and st.stalled is False


@pytest.mark.parametrize("partner,goal_y", [(True, 9.5), (True, 13.0), (False, 9.5)])
def test_judgment_nobody_walks_beside_the_body_where_there_is_no_room(partner, goal_y):
    """人は、台の横に体が入らない所を、相手でも通らない。幅 1.32 × 2.023 m・畝間 2.0 m: 機体の横の空きは片側
    (2.0 − 1.32) ÷ 2 = 0.34 m で、寄った人（樹冠の半分 0.15 + 人 0.25 = 0.40 m）も入らない。台は通路の中
    (4, 10) で止まっている（機体は y = 10 ± 1.0115、横の範囲は 10 ± 1.5115）。人は (3.2, 7.0) から、次の房
    （y = 9.5 = 機体の横。y = 13 = 機体の向こう）へ歩く（1 tick に 0.395 m）。
    - 3 tick は歩ける（7.0 + 3 × 0.395 = 8.185 < 8.4885）。その先は、止められる。
    - 相手でない人は、横の範囲の手前（8.4885 以下）で待つ（(p1)）。
    - 相手で、歩く先が台の向こう（13）の時も、同じ線（8.4885）で待つ（(p1): 横を通り抜けるので、ほかの人と同じ）。
    - 相手で、歩く先が機体の真横（9.5）の時は、0.5 m を取らずに近づいてよいが、機体の真横へは、摘む人の体が入る
      時だけ入れる: 畝間 ÷ 2 − 全幅 ÷ 2 = 1.0 − 0.66 = 0.34 < 摘む人の端 0.75 → 入れない。機体の端
      10 − 1.0115 = 8.9885 の手前まで（5 tick 目に 7.0 + 5 × 0.395 = 8.975。起点の決め 2026-12-22）。
    20 tick 後: 8.185 ≤ y ≤ 上の線。手前で待った秒は、線 8.4885 の 2 件は 7.5 s 以上（5〜20 tick 目の 16 tick =
    8.0 s。4 tick 目は、線まで詰めるかで 0.5 s の幅）、線 8.9885 の 1 件は 6.5 s 以上（7〜20 tick 目の 14 tick =
    7.0 s。6 tick 目は、同じ 0.5 s の幅）。待ち始めた回数 1 以上。"""
    limit = 8.9885 if partner and goal_y < 10.0 else 8.4885
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.enter(w, 0, (4.0, 10.0))
    pid = 0 if partner else 1
    r, p = w.robots[0], w.pickers[pid]
    r.phase, r.serving = R.TO_PICKUP, 0
    W.walker(w, pid, 3.2, [goal_y], 0.49, 0.0, phase=P.MOVING)
    p.pos = (3.2, 7.0)
    top = 7.0
    for n in range(1, 21):
        W.people_tick(w, phys, [pid], n)
        top = max(top, p.pos[1])
        if n == 3:
            assert W.at(p.pos, 3.2, 8.185)
    assert 8.185 - 1e-6 <= p.pos[1] <= top <= limit + 1e-6, (p.pos, top)
    least = 6.5 if limit > 8.5 else 7.5
    assert p.phase_s[P.YIELD] >= least - 1e-9 and W.stats(w).n_person_blocks >= 1


def test_judgment_partner_may_walk_up_to_a_place_short_of_the_body():
    """(p1) の「向かう相手の乗り物は除く」が残る所。上と同じ台（(4, 10) で止まる。機体は 8.9885〜11.0115、横の範囲は
    8.4885〜11.5115）。向かう相手（人 0）の次の房が y = 8.7（横の範囲の中で、機体の端 8.9885 より手前）なら、
    止められずに歩く: 1.7 m ÷ 0.395 = 4.3 → 5 tick 目に 8.7 に着く（4 tick 目は 7.0 + 4 × 0.395 = 8.58）。
    手前で待った秒・回数は 0。相手でない人（人 1）が同じ房へ歩く時は、8.4885 の手前で待つ（3 tick で 8.185）。"""
    for pid, want in ((0, 8.7), (1, 8.185)):
        phys = W.phys_fix(1, W.W132)
        w = W.lane_world(phys, "vsp_r20")
        W.enter(w, 0, (4.0, 10.0))
        r, p = w.robots[0], w.pickers[pid]
        r.phase, r.serving = R.TO_PICKUP, 0
        W.walker(w, pid, 3.2, [8.7], 0.49, 0.0, phase=P.MOVING)
        p.pos = (3.2, 7.0)
        for n in range(1, 7):
            W.people_tick(w, phys, [pid], n)
            if n == 4 and pid == 0:
                assert W.at(p.pos, 3.2, 8.58)
        blocks = W.stats(w).n_person_blocks
        if pid == 0:
            assert W.at(p.pos, 3.2, 8.7) and p.phase_s[P.YIELD] == 0.0 and blocks == 0
        else:
            assert 8.185 - 1e-6 <= p.pos[1] <= 8.4885 + 1e-6 and blocks >= 1


def test_judgment_forecast_counts_the_bunch_in_hand_without_traffic():
    """満杯の見込みは、混雑を書かない世界でも、今摘んでいる房の残りを数える（承認済みの要件のまま）。
    標準の畝（畝間 2.0 m）: どの単位も房 104 個（先頭〜末尾 39.58654 m）、1 房 m = 0.4875 kg、平均の収量
    ρ = 50.7 ÷ 39.58654 = 1.28074 kg/m。畑の房 B = 104 U 個なので (B − U) ÷ B = 103 ÷ 104、
    ρ' = 1.26842 kg/m。人 0 が、最後から 3 つめの房（先の長さ L = 0.75 m）に着いた所。ρ'L = 0.95132 kg。
    箱の空き = ρ'L + 0.5 m = 1.19507 kg。まだ摘める量 m + ρ'L = 1.43882 kg ≥ 空き → この単位の中で満杯。
    場所は、今の房から (空き − m) ÷ ρ' = 0.75 − 0.24375 ÷ 1.26842 = 0.55783 m 先。時刻は 空き ÷ 速さ。
    0.3 kg 摘んだ後も、次の房へ歩いている途中（摘み終えた房から測る）も、場所は同じ。"""
    phys = W.phys_plain(3)
    w = W.build(phys, "vsp_r20")
    assert w.traffic is None
    p = w.pickers[0]
    n = len(p.seq)
    j = n - 3
    m, rho = p.seq[j].mass, w.yield_per_m
    rho1 = rho * (n - 1) / n
    x, y, end = p.seq[j].x, p.seq[j].y, p.seq[-1].y
    length = abs(end - y)
    sgn = 1.0 if end > y else -1.0
    space = rho1 * length + 0.5 * m
    assert n == 104 and m == pytest.approx(0.4875) and length == pytest.approx(0.75)
    assert rho1 == pytest.approx(1.26842, abs=1e-5) and space == pytest.approx(1.19507, abs=1e-5)
    assert length - 0.5 * m / rho1 == pytest.approx(0.55783, abs=1e-5)
    spot = (pytest.approx(x), pytest.approx(y + sgn * (length - 0.5 * m / rho1)))

    def fc(i: int, phase: P, pos: tuple[float, float], left: float, room: float
           ) -> predict.Forecast:
        p.i, p.phase, p.pos, p.pick_left, p.busy_s = i, phase, pos, left, 0.0
        p.crate_kg = w.box_kg - room
        return predict.forecast(w, phys, 0, W.RATE)

    f = fc(j, P.PICKING, (x, y), m, space)
    assert (f.place, f.last) == (spot, False) and f.dt == pytest.approx(space / W.RATE)
    f = fc(j, P.PICKING, (x, y), m - 0.3, space - 0.3)
    assert (f.place, f.last) == (spot, False) and f.dt == pytest.approx((space - 0.3) / W.RATE)
    mid = (x, (y + p.seq[j + 1].y) / 2.0)
    f = fc(j + 1, P.MOVING, mid, 0.0, space - m)
    assert (f.place, f.last) == (spot, False) and f.dt == pytest.approx((space - m) / W.RATE)
