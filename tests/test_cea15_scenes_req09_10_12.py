"""15-4 の場面のテスト: 要件 9・10 と、要件 12・13 の「入口の枕地へ出る」場面（場面 9-1・10-1・10-2・12-2・13-3）。

見える量（台と人の位置・相・秒・記録の 27 列）だけで言う。道の候補・見込みの値・頼みの覚えは読まない。
見込みの式（(h5)(h7)）は、docstring の手計算に書き、どちらの入口へ進んだか・位置・回数で確かめる。
機体: w132 = 1.32 × 2.023 m（横の範囲 2.023 ÷ 2 + 0.5 = 1.5115 m）、標準 κ1 = 0.671 × 0.764 m（横の範囲 0.882 m）、
標準 κ3 = 1.192 × 1.128 m（横の範囲 1.064 m）。畝間 2.0 m の通路 2 は中心 x = 4.0・面 3.2 と 4.8（通路 0 は x = 0、
通路 1 は x = 2）。畝間 2.5 m の通路 2 は中心 5.0・面 3.95 と 6.05。台 0.5 m/s（1 tick 0.25 m）、人 0.79 m/s
（1 tick 0.395 m）。拠点は (0, 0)（手前の枕地の側）。
"""
from __future__ import annotations


import pytest

from tests import _world15 as W  # noqa: E402
from src.domain.models.field import Coordinate  # noqa: E402
from src.domain.ports import PhysicsParams  # noqa: E402
from src.sim_rt import agents, traffic  # noqa: E402
from src.sim_rt.state import P, R, World  # noqa: E402

STANDARD1 = (0.671, 0.764)                      # 標準 κ1（全幅・全長）。横の範囲 0.764 ÷ 2 + 0.5 = 0.882
BAND132 = 1.5115                                # w132 の横の範囲

REQ = {
    9: ["test_req09_wide_vehicle_takes_the_near_entrance_when_nothing_is_in_the_way",
        "test_req09_wide_vehicle_waits_at_the_near_entrance_because_of_the_way_back",
        "test_req09_wide_vehicle_goes_round_to_the_depot_side_entrance",
        "test_req09_vehicle_that_passes_one_person_does_not_count_the_way_back"],
    10: ["test_req10_served_wide_vehicle_leaves_the_way_it_came_when_asking_loses_more",
         "test_req10_served_wide_vehicle_asks_its_partner_near_the_far_headland",
         "test_req10_vehicle_leaves_the_pile_it_loaded_from_the_way_it_came",
         "test_req10_vehicle_does_not_pass_between_the_crates_left_at_the_pile"],
    12: ["test_req12_13_person_near_the_entrance_goes_out_and_follows_the_vehicle_back"],
    13: ["test_req12_13_person_near_the_entrance_goes_out_and_follows_the_vehicle_back",
         "test_req10_served_wide_vehicle_asks_its_partner_near_the_far_headland"],
}


def _run(w: World, target: Coordinate | None, stop: float, limit: int,
         step: float = 0.25) -> tuple[int, list[Coordinate]]:
    """着くまで（limit tick まで）台 0 を進める。着いた tick（着かなければ 0）と、毎 tick の位置を返す。"""
    pts: list[Coordinate] = []
    for n in range(1, limit + 1):
        arrived = W.tick(w, target=target, step=step, stop=stop)
        pts.append(w.robots[0].pos)
        if arrived:
            return n, pts
    return 0, pts


def _in_aisle(pts: list[Coordinate], cx: float, height: float = 40.0) -> bool:
    """通路（中心 cx）の中を通った位置があるか。"""
    return any(abs(q[0] - cx) <= 1e-6 and 0.0 < q[1] < height for q in pts)


# ===== 要件 9（人 1 人の横も通れない機体の入口選び。(h7)） =====
def _wide_world(partner: Coordinate, start: Coordinate = (0.0, 0.0)) -> World:
    """幅 1.32 m・畝間 2.0 m。台 0 は start（枕地の上）。相手（人 0）は partner で、ロボットを待つ。"""
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20")
    w.robots[0].pos = start
    W.place(w, 0, partner, phase=P.WAITING)
    return w


def test_req09_wide_vehicle_takes_the_near_entrance_when_nothing_is_in_the_way() -> None:
    """場面 9-1。相手は通路 2 の左・y = 14（ロボットを待つ）。台は拠点 (0, 0)。道に人も箱も無い。
    - 手前から: 止まる所は 14 − 1.2 = 12.8（相手まで 横 0.8 + 縦 1.2 = 2.0 m）。走る (4 + 12.8) ÷ 0.5 = 33.6 s
      ＋ 戻る 12.8 ÷ 0.5 = 25.6 s ＝ 59.2 s。
    - 奥から（通路 0 を渡る）: 止まる所は 15.2。走る (40 + 4 + 24.8) ÷ 0.5 = 137.6 s ＋ 戻る（奥へ出て、通路を
      1 本渡る）24.8 ÷ 0.5 + 40 ÷ 0.5 = 129.6 s ＝ 267.2 s。
    手前から入る: 0.25 m ずつ 16 tick で入口 (4, 0)、16.8 ÷ 0.25 = 67.2 → 68 tick 目に (4, 12.8) に着く。
    遠回り 0 回・待ち 0 s。（土台の道に失う時間が無いので、(h5) のとおり、比べずに土台の道でもある。
    見込みの値 59.2・267.2 は内部なので、ここでは確かめていない。相手の 2.0 m 手前で止めるのは混雑の側の
    仕事なので、何もしない stub は、止まらずに走って外れる。）"""
    w = _wide_world((3.2, 14.0))
    n, pts = _run(w, None, 2.0, 68)
    st = W.stats(w)
    assert W.at(pts[0], 0.25, 0.0) and W.at(pts[15], 4.0, 0.0) and W.at(pts[16], 4.0, 0.25)
    assert n == 68 and W.at(pts[-1], 4.0, 12.8)
    assert (st.n_detour, st.n_retreat, st.person_wait_s, st.n_step_back) == (0, 0, 0.0, 0)


def test_req09_wide_vehicle_waits_at_the_near_entrance_because_of_the_way_back() -> None:
    """（新しく置いた場面。入口選びに、戻る時間が入る事を、進んだ入口で見る。）
    相手は通路 2 の左・y = 30（ロボットを待つ）。手前の側の右・y = 10 に、70 s で摘み終える人（70 × RATE kg。
    房の並びは無いので、摘み終えた時に離れる）。台は拠点 (0, 0)。
    - 手前から: 止まる所 28.8。走る (4 + 28.8) ÷ 0.5 = 65.6 s ＋ 失う L ＋ 戻る 28.8 ÷ 0.5 = 57.6 s ＝ 123.2 + L。
      L = 待つと、道を空けてもらうの小さい方。
      待つ（(h5)。起点の決め 2026-12-23: 着くまでの走る時間を引く）= 70 − 台が人の横の範囲に着くまでの
      (4 + 10 − 1.5115) ÷ 0.5 = 25.0 s = 45.0 s。
      空けてもらう（(p4)「戻る時」と起点の決め 2026-12-23 の (イ)）: 入口の枕地へ出た人は、台が入口を通り過ぎたら、
      台の後ろを歩いて戻る。台は入った側へ戻るので、帰りにもう 1 度空けてもらう。人の秒 = 行きの 1 度 + 帰りの
      1 度。1 度は、少なく見ても、出る 10 ÷ 0.79 = 12.66 s + 台が入口を通り過ぎる 1.5115 ÷ 0.5 = 3.02 s + 戻る
      12.66 s = 28.34 s（台の後ろを歩くので、台が元の位置の横を過ぎる (10 + 1.5115) ÷ 0.5 = 23.02 s までは戻れ
      ない、と数えれば 12.66 + 23.02 = 35.68 s）。2 度で 56.7〜71.4 s、台の遅れ 12.66 s と合わせて 69.3〜84.0 s。
      先へ歩く方は (0.5 + 1.5115 + 18.8) ÷ 0.5 + 10 + (18.8 + 1.5115) ÷ 0.5 = 92.2 s。どれも、待つ 45.0 s より
      長い → 待つ。L = 45.0 s。
    - 奥から: 止まる所 31.2。走る (40 + 4 + 8.8) ÷ 0.5 = 105.6 s ＋ 戻る 8.8 ÷ 0.5 + 40 ÷ 0.5 = 97.6 s ＝ 203.2 s
      （人は道の上にいない）。
    123.2 + 45.0 = 168.2 < 203.2 なので、手前の入口へ進み、枕地の上で待つ（(h5): 選んだ道が「待つ」なら入口で）。
    戻る時間を足さない比べ（65.6 + 45.0 = 110.6 > 105.6）なら、奥へ回る。ここが (h7) の見える所。
    16 tick で入口 (4, 0)。17〜40 tick 目は入口で待つ（待ち 0.5 × (n − 16) s・1 回）。遠回り 0 回。頼まない:
    人も毎 tick 動かす（摘み続ける）ので、頼まれれば歩く。人は (4.8, 10) のまま、道を空けた回数 0、摘む量は
    n tick で RATE × 0.5 n kg 減る（40 tick 目の残りの待ち 50 s でも、115.2 + 50 < 203.2 で手前のまま）。
    （前の版の「台が出るまで枕地で待ち通す 150.5 s」は、起点が取り消した。）"""
    w = _wide_world((3.2, 30.0))
    phys = W.phys_fix(1, W.W132)
    W.place(w, 1, (4.8, 10.0), kg=70.0 * W.RATE)
    v = w.pickers[1]
    for n in range(1, 41):
        assert not W.tick_with(w, phys, [1], n, step=0.25)
        assert W.at(w.robots[0].pos, min(0.25 * n, 4.0), 0.0), n
        st = W.stats(w)
        assert st.person_wait_s == pytest.approx(0.5 * max(n - 16, 0)), n
        assert (st.n_person_waits, st.n_detour, st.n_step_back) == (1 if n > 16 else 0, 0, 0), n
        assert W.at(v.pos, 4.8, 10.0) and v.phase is P.PICKING, n
        assert v.pick_left == pytest.approx((70.0 - 0.5 * n) * W.RATE, abs=1e-6), n
    assert v.phase_s[P.YIELD] == 0.0 and W.stats(w).make_way_per_picker_s == 0.0


def test_req09_wide_vehicle_goes_round_to_the_depot_side_entrance() -> None:
    """（新しく置いた場面。入口選びに、戻る時間が入る事を、進んだ入口で見る。）
    台は奥の枕地 (0, 40)。相手は通路 2 の左・y = 14（ロボットを待つ）。土台の道は、奥から入る道
    （4 + 24.8 = 28.8 m。手前から入る道は 40 + 4 + 12.8 = 56.8 m）。
    (a) 道に人がいない: 土台の道に失う時間が無いので、比べずに土台の道（(h7) の「反対の枕地にいる台が、近い
        入口から入る時も同じ」）。16 tick で (4, 40)、28.8 ÷ 0.25 = 115.2 → 116 tick 目に (4, 15.2)。遠回り 0 回。
    (b) 奥の側の右・y = 30 に、40 s で摘み終える人（40 × RATE kg）:
        - 奥から: 走る 28.8 ÷ 0.5 = 57.6 s ＋ 失う L ＋ 戻る（奥へ出て、通路を 1 本渡る）24.8 ÷ 0.5 + 40 ÷ 0.5 =
          129.6 s ＝ 187.2 + L。L = 待つ 40 s（着くまでの (4 + 10 − 1.5115) ÷ 0.5 = 25.0 s を引く数え方でも
          15.0 s）と、道を空けてもらう（入口へ出る方 84.0 s、先へ歩く方 (0.5 + 1.5115 + 14.8) ÷ 0.5 + 10 +
          (14.8 + 1.5115) ÷ 0.5 = 76.2 s）の小さい方で、15〜40 s。
        - 手前から（通路 0 を渡る。x = 2 の通路も同じ道のりで、近い通路 0）: 走る 56.8 ÷ 0.5 = 113.6 s ＋ 戻る
          12.8 ÷ 0.5 = 25.6 s ＝ 139.2 s（人は道の上にいない）。
        187.2 + L > 139.2 なので、回る: 1 tick 目に (0, 39.75)。(0, 0)・(4, 0) を通り、56.8 ÷ 0.25 = 227.2 →
        228 tick 目に (4, 12.8)。遠回り 1 回。待ち 0 s。頼まない。
        戻る時間を足さない比べ（57.6 + L ≤ 97.6 < 113.6）なら、奥の入口のまま。ここが (h7) の見える所。"""
    w = _wide_world((3.2, 14.0), start=(0.0, 40.0))
    n, pts = _run(w, None, 2.0, 116)
    assert W.at(pts[0], 0.25, 40.0) and W.at(pts[15], 4.0, 40.0)
    assert n == 116 and W.at(pts[-1], 4.0, 15.2) and W.stats(w).n_detour == 0

    w = _wide_world((3.2, 14.0), start=(0.0, 40.0))
    W.place(w, 1, (4.8, 30.0), kg=40.0 * W.RATE)
    n, pts = _run(w, None, 2.0, 228)
    st = W.stats(w)
    assert W.at(pts[0], 0.0, 39.75) and W.at(pts[159], 0.0, 0.0) and W.at(pts[175], 4.0, 0.0)
    assert n == 228 and W.at(pts[-1], 4.0, 12.8)
    assert not W.beside(pts, 30.0, BAND132, 4.0)
    assert (st.n_detour, st.n_retreat, st.person_wait_s, st.n_step_back) == (1, 0, 0.0, 0)
    assert W.at(w.pickers[1].pos, 4.8, 30.0)


def test_req09_vehicle_that_passes_one_person_does_not_count_the_way_back() -> None:
    """（新しく置いた場面。場面 9-1 の「寄った人 1 人の横なら通れる機体は、戻りを足さない」を、進んだ入口で見る。）
    標準 κ3・畝間 2.5 m（寄った 1 人の横は通れる。向かい合う 2 人の間は通れない）。台は奥の枕地 (0, 40)。
    相手は通路 2 の左 (3.95, 14)（ロボットを待つ）。奥の側の両面 y = 30 に、摘み続ける 2 人（100 kg = 5,143 s）。
    - 奥から: 止まる所 14 + 0.95 = 14.95（横 1.05 + 縦 0.95 = 2.0 m）。走る (5 + 25.05) ÷ 0.5 = 60.1 s ＋ 失う L。
      L は、待つ（5,143 s）と、1 人に道を空けてもらう（2.178 m 歩いてもらう。max(2.757, (1.878 + 2.128)
      ÷ 0.5 = 8.013) + 2.757 = 10.770 s。待つ分は、残った人の横を通り過ぎるまで。(h6)。起点の決め 2026-12-23）
      の小さい方で、10.770 s。合わせて 70.87 s。
    - 手前から: 走る (40 + 5 + 13.05) ÷ 0.5 = 116.1 s。
    戻る時間を足さないので、奥の入口のまま: 0.25 m ずつ 20 tick で (5, 40)。遠回り 0 回。
    （戻る時間を足す比べなら、60.1 + L + 25.05 ÷ 0.5 + 80 = 190.2 + L > 116.1 + 13.05 ÷ 0.5 = 142.2 で、回る。）
    その先も、人を動かして見る（何もしない実装では、ここで外れる）: n tick 目の終わりに y = 40 − 0.25 × (n − 20)。
    頼むのは、台が横の範囲（30 + 1.064 = 31.064）に着くまでが、歩く 2.178 ÷ 0.79 = 2.757 s + 1.0 s 以下
    （残り 1.878 m 以下）になった tick: 初めの y が 32.75 の 50 tick 目。頼まれた 1 人が 51 tick 目に歩き始める
    （道を空けた回数 1）。台は止まらない（待ち 0 s）。60 tick 目まで見る。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    w.robots[0].pos = (0.0, 40.0)
    W.place(w, 0, (3.95, 14.0), phase=P.WAITING)
    W.place(w, 1, (3.95, 30.0))
    W.place(w, 2, (6.05, 30.0))
    for n in range(1, 61):
        assert not W.tick_with(w, phys, [1, 2], n, step=0.25)
        want = (0.25 * n, 40.0) if n <= 20 else (5.0, 40.0 - 0.25 * (n - 20))
        assert W.at(w.robots[0].pos, *want), n
        st = W.stats(w)
        assert st.n_step_back == (1 if n >= 51 else 0), n
        assert (st.n_detour, st.person_wait_s, st.n_forced) == (0, 0.0, 0), n


# ===== 要件 10（用を済ませた後の、人 1 人の横も通れない機体。(h7)） =====
def _served_world(y: float) -> tuple[World, PhysicsParams]:
    """幅 1.32 m・畝間 2.0 m。台 0 は、通路 2 を手前から (4, y − 1.2) まで入り、左の面 (3.2, y) の相手（人 0）と
    受け渡しを終えた所（相手は摘み始めていて、100 kg 残る）。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    W.enter(w, 0, (4.0, y - 1.2))
    W.place(w, 0, (3.2, y))
    traffic.handed(w, 0, 0)
    w.robots[0].serving = None
    return w, phys


def test_req10_served_wide_vehicle_leaves_the_way_it_came_when_asking_loses_more() -> None:
    """場面 10-1 の前半。受け渡した相手（左・y = 10）の 1.2 m 手前 (4, 8.8) から、奥の枕地 (4, 40) へ向かう。
    相手は、もう機体の横の範囲の中（10 − 8.8 = 1.2 ≤ 1.5115）で、奥へ進むと、その横を通り抜ける向きになる
    （(h1) ③ の「離れる向き」ではないので、ほかの人と同じに見る）。人 1 人の横は通れない。
    - 相手に、台の前を奥の枕地まで歩いてもらう: 走る 31.2 ÷ 0.5 = 62.4 s ＋ 人が失う max(30 ÷ 0.79 = 37.97,
      (0 + 1.5115 + 30) ÷ 0.5 = 63.02) + 30 ÷ 0.79 = 101.0 s ＝ 163.4 s。
    - 来た側へ出て、隣の通路（x = 2）で回る: (8.8 + 2 + 40 + 2) ÷ 0.5 = 105.6 s。
    回る。1 tick 目から、止まらずに手前へ（8.55、8.3）。通路 1 を渡り、52.8 ÷ 0.25 = 211.2 → 212 tick 目に
    (4, 40) に着く。用を済ませた後に来た側へ出た回数 1（途中でふさがれた回数・遠回りは 0）。待ち 0 s。
    相手は頼まれない（動かない。道を空けた回数 0）。通路 2 の 8.8 より先へは、進まない。"""
    w, phys = _served_world(10.0)
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(1, 213):
        if W.tick_with(w, phys, [0], n, target=(4.0, 40.0), stop=0.0):
            arrived = n
        pts.append(w.robots[0].pos)
        st = W.stats(w)
        assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 1, 0), n
    st = W.stats(w)
    assert W.at(pts[0], 4.0, 8.55) and W.at(pts[1], 4.0, 8.3)
    assert _in_aisle(pts, 2.0) and not _in_aisle(pts, 0.0) and not _in_aisle(pts, 6.0)
    assert arrived == 212 and W.at(pts[-1], 4.0, 40.0)
    assert not any(abs(q[0] - 4.0) <= 1e-6 and 8.8 < q[1] < 40.0 for q in pts)
    assert (st.person_wait_s, st.n_step_back, st.n_forced) == (0.0, 0, 0)
    assert st.make_way_per_picker_s == 0.0
    assert W.at(w.pickers[0].pos, 3.2, 10.0) and w.pickers[0].phase_s[P.YIELD] == 0.0


def test_req10_served_wide_vehicle_asks_its_partner_near_the_far_headland() -> None:
    """場面 10-1 の後半（戻る所は、要件 13 の「枕地へ出て空けた人」）。受け渡した相手が y = 38（台は 36.8）。
    - 歩いてもらう: 走る 3.2 ÷ 0.5 = 6.4 s ＋ 人が失う（台が枕地へ出るまで 6.4 s。歩く 2 ÷ 0.79 = 2.53 s より
      長い）＋ 戻る 2.53 s ＝ 15.33 s（初めに台が待つ 1.0 s を足しても 17 s 以下）。
    - 来た側へ出て回る: (36.8 + 2 + 40 + 2) ÷ 0.5 = 161.6 s。
    歩いてもらう。tick ごと（人が先に動き、台が後）:
    - 1 tick 目: 台が頼む（もう横の範囲の中なので、すぐ）。台は待つ。2 tick 目: 相手は 38.395、台は待つ（相手は
      まだ横の範囲 36.8 + 1.5115 = 38.3115 … 進む先 37.05 + 1.5115 = 38.5615 の中）。3 tick 目: 相手は 38.79 で
      範囲を出て、台が 37.05 へ。待ち 2 tick = 1.0 s（1 回）。
    - 相手は 2〜7 tick 目に歩いて、奥の枕地（y = 40）へ出る（2 ÷ 0.395 = 5.06 → 6 tick）。台は 3 tick 目から
      0.25 m ずつ、3.2 ÷ 0.25 = 12.8 → 13 tick 進んで、15 tick 目に (4, 40) に着く（相手の歩きの方が速い）。
    - 相手は、台が枕地へ出て来る 15 tick 目まで枕地で待ち（8〜15 tick 目）、16〜21 tick 目に 38 へ戻る
      （39.605・39.21・38.815・38.42・38.025・38.0）。
    道を空けて失った秒 = (6 + 8 + 6) × 0.5 = 10.0 s（「よける」の秒に入る。1 人あたり 10 ÷ 8）。回数 1。
    摘めた秒は 30 tick のうち 1 tick 目と 22〜30 tick 目の 10 tick = 5.0 s（100 − RATE × 5 kg 残る）。
    引き返し・遠回り 0 回。0.5 m 取れずに横を通った数 0。"""
    w, phys = _served_world(38.0)
    r, p = w.robots[0], w.pickers[0]
    back = {16: 39.605, 17: 39.21, 18: 38.815, 19: 38.42, 20: 38.025}
    for n in range(1, 31):
        if n <= 15:
            arrived = W.tick_with(w, phys, [0], n, target=(4.0, 40.0), stop=0.0)
            assert arrived is (n == 15), n
        else:
            W.people_tick(w, phys, [0], n)
        assert W.at(r.pos, 4.0, min(36.8 + 0.25 * max(n - 2, 0), 40.0)), n
        want = min(38.0 + 0.395 * max(n - 1, 0), 40.0) if n <= 15 else back.get(n, 38.0)
        assert p.pos == pytest.approx((3.2, want), abs=1e-6), n
        st = W.stats(w)
        assert st.person_wait_s == pytest.approx(0.5 * min(n, 2)) and st.n_person_waits == 1, n
        assert st.n_step_back == (1 if n >= 2 else 0), n
    st = W.stats(w)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour, st.n_forced) == (0, 0, 0, 0)
    assert p.phase_s[P.YIELD] == pytest.approx(10.0)
    assert st.make_way_per_picker_s == pytest.approx(10.0 / 8)
    assert p.phase is P.PICKING and p.pick_left == pytest.approx(100.0 - W.RATE * 5.0, abs=1e-6)


def _loaded_world() -> World:
    """畝間 2.0 m の標準 κ1（横の範囲 0.882 m）。回収する箱 A（左・y = 10）のそばに、箱 B（左・9.3）と C（右・9.4）。
    台 0 は、拠点から A の 2 m 手前（縦 1.2 + 横 0.8）の (4, 8.8) まで走って、A を積んだ所（土台の _collect で）。
    B・C は機体の横（8.8 ± 0.882）にあり、両側の組（0.864 + 0.671 + 0.864 = 2.399 > 2.0）だが、積む所に並ぶ箱
    （A から 0.882 m 以内）なので、見ない: 止められずに、12.8 ÷ 0.25 = 51.2 → 52 tick 目に着いて積む。"""
    phys = W.phys_fix(1, STANDARD1)
    w = W.lane_world(phys, "vsp_r20")
    a = W.crate(0, (3.2, 10.0))
    w.ground += [a, W.crate(1, (3.2, 9.3)), W.crate(2, (4.8, 9.4))]
    r = w.robots[0]
    r.serving, r.target, r.phase = None, a, R.TO_PICKUP
    n = 0
    while r.target is not None:
        n += 1
        assert n <= 52
        traffic.begin_tick(w, 0.5)
        agents._collect(w, 0, phys, 0.5)
    st = W.stats(w)
    assert n == 52 and W.at(r.pos, 4.0, 8.8) and r.bin_count == 1 and len(w.ground) == 2
    assert (st.person_wait_s, st.n_person_waits, st.n_forced_crate) == (0.0, 0, 0)
    return w


def test_req10_vehicle_leaves_the_pile_it_loaded_from_the_way_it_came() -> None:
    """場面 10-2 の前半。A を積んだ後、来た向き（手前）へは、積んだ所に残る箱 B・C を見ずに離れられる
    （(h1) ③ 離れる向き）。拠点 (0, 0) へ: 止まらずに 8.3・7.8・7.3、12.8 ÷ 0.5 = 25.6 → 26 tick 目に着く
    （1 tick 0.5 m）。待ち 0 s・引き返し 0 回・遠回り 0 回・0.5 m 取れずに横を通った箱 0。
    （着いて積むまで〈_loaded_world〉も、この先も、箱を見ない動きなので、何もしない実装でも通る。
    箱を見る実装が、積む所の箱で止まらない事の確かめである。）"""
    w = _loaded_world()
    n, pts = _run(w, (0.0, 0.0), 0.0, 26, step=0.5)
    st = W.stats(w)
    assert [q for q in pts[:3]] == [pytest.approx((4.0, y), abs=1e-6) for y in (8.3, 7.8, 7.3)]
    assert n == 26 and w.robots[0].pos == (0.0, 0.0)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 0, 0)
    assert (st.person_wait_s, st.n_person_waits, st.n_forced_crate) == (0.0, 0, 0)


def test_req10_vehicle_does_not_pass_between_the_crates_left_at_the_pile() -> None:
    """場面 10-2 の後半。A を積んだ後、奥の枕地 (4, 40) へ向かう。B（左・9.3）・C（右・9.4）の間を通り抜ける
    向きなので、ほかの箱と同じに見る: 箱だけの組（2.399 > 2.0）は、待っても頼んでも通れない（∞）。先を見て、
    止まらずに、箱から離れる向きの枕地（手前）へ出て、隣の通路（x = 2）で回る: 1 tick 0.5 m で 8.3・7.8、
    (8.8 + 2 + 40 + 2) ÷ 0.5 = 105.6 → 106 tick 目に (4, 40) に着く。用を済ませた後に来た側へ出た回数 1
    （途中でふさがれた回数・遠回りは 0）。待ち 0 s。箱の横（y = 9.3 − 0.882 = 8.418 より先の通路 2）は通らない。"""
    w = _loaded_world()
    pts: list[Coordinate] = []
    arrived = 0
    for n in range(1, 107):
        if W.tick(w, target=(4.0, 40.0), stop=0.0):
            arrived = n
        pts.append(w.robots[0].pos)
        st = W.stats(w)
        assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 1, 0), n
    st = W.stats(w)
    assert W.at(pts[0], 4.0, 8.3) and W.at(pts[1], 4.0, 7.8)
    assert _in_aisle(pts, 2.0) and not _in_aisle(pts, 0.0) and not _in_aisle(pts, 6.0)
    assert arrived == 106 and W.at(pts[-1], 4.0, 40.0)
    assert not any(abs(q[0] - 4.0) <= 1e-6 and 8.8 < q[1] < 40.0 for q in pts)
    assert (st.person_wait_s, st.n_person_waits, st.n_forced_crate) == (0.0, 0, 0)


# ===== 要件 12・13（入口の枕地へ出て、乗り物の後ろを歩いて戻る。(p4)） =====
def test_req12_13_person_near_the_entrance_goes_out_and_follows_the_vehicle_back() -> None:
    """場面 12-2・13-3。幅 1.32 m・畝間 2.5 m（寄った人 1 人の横も通れない: 0.9 + 1.32 + 0.3 = 2.52 > 2.5）。
    相手は通路 2 の左 (3.95, 20)（ロボットを待つ）。右の面の y = 0.5（人 1）と y = 39.5（人 2）に、ロボットを待つ
    人（向かう台はいない = 待っても離れない）。台は拠点から。止まる所は 20 − 0.95 = 19.05。
    - 人 1 の歩く先: 道の終わりの先（19.05 + 1.5615）までは 20.1 m、入口までは 0.5 m。入口へ出る 1 回に失う
      時間 = 出る 0.5 ÷ 0.79 = 0.633 s ＋ 台が、いた所の横を過ぎるまで (0.5 + 1.5115) ÷ 0.5 = 4.023 s ＝ 4.656 s。
      中で用を済ませる道なので、用を済ませた台が同じ側へ出て来る時の、もう 1 度も足して 9.312 s。台の遅れ
      0.633 s。合わせて 9.945 s。先へ歩く方は (0 + 1.5115 + 18.55) ÷ 0.5 + 交換 10 + (18.55 + 1.5115) ÷ 0.5 =
      90.246 s なので、入口へ。人 2 は、道（19.05 まで）の上にいないので、動かない。
    - 0.25 m ずつ 20 tick で入口 (5, 0)。入口の手前を走っている間は頼まない（人 1 は 0.5 のまま）。21 tick 目に
      台が入口で頼む（待ち 0.5 s）。人は台より先に動くので、22 tick 目に 0.105 へ（待ち 1.0 s。道を空けた回数 1）、
      23 tick 目に枕地（y = 0）へ出て、台が入る: n tick 目の終わりに y = 0.25 × (n − 22)。待ちは 1 回・1.0 s。
    - 戻る時: 機体の中心が、入口から横の範囲（1.5115）だけ先へ出るのは 29 tick 目の終わり（1.75。28 tick 目は
      1.5）。30 tick 目は、台（1.75）の横の範囲（0.2385 から先）に次の 1 歩（0.395）が入るので、枕地で待つ。
      だから、23〜30 tick 目は、人 1 は枕地 (6.05, 0) にいる。31 tick 目は、台（2.0）の横の範囲は 0.4885 から先。
      1 歩（0.395）は範囲の手前で、元の位置 0.5 は範囲の中。要件の文（横の範囲の手前で待つ）は、0.395 まで歩いて
      待つ形と、枕地で待つ形の、どちらとも読める。32 tick 目は、範囲は 0.7385 から先で、0.5 まで歩ける。
      → 戻り終えるのは、32 tick 目（31 に 0.395）か、33 tick 目（32 に 0.395）。テストは、この 2 つを許す。
      どちらでも: 31 tick 目の位置は 0 か 0.395、32 tick 目は 0.395 か 0.5、33 tick 目から 0.5。
    - 台は 19.05 ÷ 0.25 = 76.2 → 77 tick 進んで、99 tick 目に着く（入った後は止まらない）。
    ロボットを待つ人なので、道を空けた秒は「よける」に入らず、待ちのまま（33 tick で 16.5 s。道を空けて失った
    時間の列は 0）。遠回り・引き返し 0 回。0.5 m 取れずに横を通った数 0。"""
    phys = W.phys_fix(1, W.W132)
    w = W.lane_world(phys, "vsp_r25")
    r, v, far = w.robots[0], w.pickers[1], w.pickers[2]
    W.place(w, 0, (3.95, 20.0), phase=P.WAITING)
    W.place(w, 1, (6.05, 0.5), phase=P.WAITING)
    W.place(w, 2, (6.05, 39.5), phase=P.WAITING)
    fixed = {22: 0.105, **{n: 0.0 for n in range(23, 31)}}
    arrived = 0
    for n in range(1, 100):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = n
        want = (0.25 * n, 0.0) if n <= 22 else (5.0, min(0.25 * (n - 22), 19.05))
        assert W.at(r.pos, min(want[0], 5.0), want[1]), n
        assert v.pos[0] == pytest.approx(6.05) and W.at(far.pos, 6.05, 39.5), n
        if n == 31:
            assert any(v.pos[1] == pytest.approx(y, abs=1e-6) for y in (0.0, 0.395)), n
        elif n == 32:
            assert any(v.pos[1] == pytest.approx(y, abs=1e-6) for y in (0.395, 0.5)), n
        else:
            assert v.pos[1] == pytest.approx(fixed.get(n, 0.5), abs=1e-6), n
        st = W.stats(w)
        assert st.person_wait_s == pytest.approx(0.5 * min(max(n - 20, 0), 2)), n
        assert st.n_person_waits == (1 if n >= 21 else 0), n
        assert st.n_step_back == (1 if n >= 22 else 0), n
        assert (st.n_forced, st.n_detour, st.n_retreat, st.n_retreat_served) == (0, 0, 0, 0), n
        if n == 33:
            assert v.cur_wait_s == pytest.approx(16.5) and v.phase is P.WAITING
    st = W.stats(w)
    assert arrived == 99
    assert st.make_way_per_picker_s == 0.0 and v.phase_s[P.YIELD] == 0.0
    assert v.cur_wait_s == pytest.approx(0.5 * 99) and far.phase_s[P.YIELD] == 0.0
