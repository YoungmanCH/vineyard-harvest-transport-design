"""15-4（すれ違いと混雑）の場面のテスト: 読みで見つけた食い違い（芯 3 = 人の側と記録）を、場面に持たせる（読み手 09）。

元の行は、R/4e_B_core3.md の「合わない・一部」と、R/shared の review_core_B.md・review_cut_in.md・review_record.md の
同じ印の行（表は R/4e_tests_09.md）。期待値は、計画書 §2 の要件の文と §3 の寸法からの手計算（docstring の式）。
実装を動かして出た値は、期待値に写していない。見える量（位置・相・相の時間・記録の 27 列）だけで言う。
`w.traffic` の中は読まない。
機体: w132 = 1.32 × 2.023 m（横の範囲 1.5115 m）、標準 κ3 = 1.192 × 1.128 m（1.064 m）、
w038 = 0.38 × 0.53 m（0.765 m）。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。
台 0.5 m/s（1 tick に 0.25 m）、人 0.79 m/s（1 tick に 0.395 m）。摘む速さ RATE = 70 kg/h（1 kg に 51.43 s）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.models.field import Coordinate
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, PickerRT, World
from src.sim_rt.traffic import core
from src.sim_rt.traffic import decide, early
from src.sim_rt.traffic.est.pick import ASK, DETOUR, WAIT, Cand

REQ = {
    "p5 乗り物が失う時間": ["test_p5_wide_vehicle_loss_is_the_forecast_difference",
                    "test_p5_wide_vehicle_leaving_loss_is_the_forecast_difference",
                    "test_p5_pair_vehicle_loss_is_the_forecast_difference"],
    "p5 w7 離れた所の台": ["test_p5_vehicle_far_from_the_place_is_not_added_to_the_width"],
    "p1 w7 並ぶ台": ["test_p1_vehicle_beside_the_same_person_is_added_to_the_width"],
    "d2 原理 5": ["test_d2_same_tick_arrivals_do_not_depend_on_the_order_of_moving"],
    "h3 m1 よけた回数": ["test_h3_two_vehicles_in_a_row_are_counted_once_each"],
    "p2 休憩までの作業時間": ["test_h3_two_vehicles_in_a_row_are_counted_once_each"],
}


def _free(w: World) -> None:
    """台をみな、用事なしにする（相手なし・行き先なし・相 IDLE）。助けの lane_world は、台 0 を「人 0 へ向かう台」
    （TO_PICKUP）で作るので、相手なしの場面では、台を置く前に呼ぶ。"""
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE


def _alone(w: World) -> None:
    """人はみな終えた事にする（使う人は、この後に置く）。"""
    for q in w.pickers:
        q.phase = P.DONE


def _to_bunch(w: World, pid: int, x: float, start: float, bunch_y: float, kg: float) -> PickerRT:
    """人 pid を (x, start) に置き、(x, bunch_y) の房（kg。担当の房はこれだけ）へ歩かせる。"""
    W.walker(w, pid, x, [bunch_y], kg, 0.0, phase=P.MOVING)
    p = w.pickers[pid]
    p.pos = (x, start)
    return p


# ===== (p5) 乗り物が失う時間 = (h5) の見込みが、人が入る前と後で増える分 =====
@pytest.mark.parametrize("kg", [0.1, 100.0])
def test_p5_wide_vehicle_loss_is_the_forecast_difference(kg: float) -> None:
    """R/4e_B_core3.md の (p5)「乗り物が失う時間」（合わない）・review_core_B.md の食い違い 1。
    幅 1.32 m・畝間 2.0 m（人 1 人の横も通れない）。台 0（相手なし）は、通路 2 を奥へ、y = 35 まで走る。
    1 tick 目は台だけ動かす（4.75 → 5.0）。行く手は、中心 5.0〜35 の横 = y ≤ 35 + 1.5115 = 36.5115。
    人 1 は、右の面 (4.8, 36.6)（範囲の外）から、y = 20 の房（kg。担当はこれだけ）へ歩く。1 歩で 36.205 = 範囲の横。
    歩いて行く先 20 が範囲の中なので、そこに立って摘む人として比べる（(p5) の「比べる場所」）。
    - 人が待つ時間（起点の決め 2026-12-22: その人が、行く先へ歩いて着けるようになるまで = 台が、入る所を
      通り過ぎ、かつ、人と行く先の間 ± 横の範囲からいなくなる時）: 人と行く先の間 ± 横の範囲は
      20 − 1.5115 = 18.4885 〜 36.6 + 1.5115 = 38.1115。台は 30 m ÷ 0.5 = 60 s 後に 35 に着き、そこ（間の中）が
      道の終わり → **60 s より長い**（その後いつ出るかは、この場面では決まらない。答えには要らない）。
      （入る所を通り過ぎるだけなら (20 + 1.5115 − 5.0) ÷ 0.5 = 33.023 s。この読みは採らない、という決め。）
    - 入る前の見込み = 30 m ÷ 0.5 = 60 s（失う時間 0）。
    - kg = 0.1: 入った後の「待つ」は、人が摘み終える（終えた人は、範囲を出た事になる。(h9)）まで = 0.1 ÷ RATE =
      5.143 s。そこへ歩く時間（16.6 ÷ 0.79 = 21.013 s）を足す読みでも 26.156 s。増える分 ≤ 26.156 s。
    - kg = 100: 待つ = 5,143 s。回る = 手前へ出て（5 m）、隣の通路を渡り（2 + 40 + 2 m）、奥から 35 まで（5 m。
      人 20 は、その道 35〜40 の横 33.4885 より手前で、当たらない）= 54 m = 108 s で、増える分 48 s。
      道を空けてもらうの秒は、(p4) の戻り方で変わるが、答えには要らない（増える分は、いちばん短い物なので
      ≤ 48 s。(h5) の「待つ」を「通れるようになるまで − そこへ着くまで」と読んでも、同じ）。
    - どちらも、人が待つ時間（60 s より長い）> 乗り物が失う時間（48 s 以下）→ **入って摘む**:
      n tick 目（n ≥ 2）に 36.6 − 0.395 × (n − 1)。手前で待った秒・回数は 0。
    古いコードの写し（fc が回した。中は読んでいない）: kg = 100 で「待つ」を期待した前の形は落ちた（入る側の値）。
    前の形は、人が待つ時間を 33.023 s と読んだ、場面の置き方の側の誤りで、上の決めで直した。"""
    phys = W.phys_fix(8, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    r = w.robots[0]
    _free(w)
    W.enter(w, 0, (4.0, 4.75))
    _alone(w)
    p = _to_bunch(w, 1, 4.8, 36.6, 20.0, kg)
    target = (4.0, 35.0)
    assert not W.tick(w, target=target, step=0.25, stop=0.0) and W.at(r.pos, 4.0, 5.0)
    for n in range(2, 6):
        W.tick_with(w, phys, [1], n, target=target, stop=0.0)
        assert p.pos == pytest.approx((4.8, 36.6 - 0.395 * (n - 1)), abs=1e-6), n
    st = W.stats(w)
    assert p.phase_s[P.YIELD] == 0.0 and st.n_person_blocks == 0
    assert (st.n_step_back, st.n_forced) == (0, 0)


def test_p5_wide_vehicle_leaving_loss_is_the_forecast_difference() -> None:
    """同じ行（(p5) 乗り物が失う時間）。上の場面は、人が待つ時間の決め（60 s より長い）の後は、仮の式
    （道を空けてもらう分だけ）でも「入る」になり、失う時間の出し方を突かなくなったので、突く場面を足した。
    幅 1.32 m・畝間 2.0 m。台 0（相手なし）は、奥から通路 2 を下り、手前の枕地へ出る。1 tick 目は台だけ動かす
    （10.25 → 10.0）。人 1 は、手前の枕地 (4.8, 0) から、y = 8 の房（0.1 kg。担当はこれだけ）へ歩く。
    1 歩で 0.395 = 行く手（中心 10.0〜0）の横。行く先 8 も横なので、そこに立って摘む人として比べる。
    - 人が待つ時間 = 台が枕地へ出るまで = 10.0 ÷ 0.5 = 20.0 s（台は、人と行く先の間を通って出る）。
    - 入る前の見込み = 10 m ÷ 0.5 = 20 s（失う時間 0）。
    - 入った後の「待つ」は、人が 8 へ歩いて（8 ÷ 0.79 = 10.127 s）、摘み終える（0.1 ÷ RATE = 5.143 s）まで
      = 15.270 s 以下（立って摘む人として 5.143 s、着くまでの走る時間を引けば、もっと短い）。増える分 ≤ 15.270 s。
    - 20.0 s > 15.270 s → **入って摘む**: n tick 目（n ≥ 2）に 0.395 × (n − 1)。手前で待った秒・回数は 0。
    （道を空けてもらう分だけで出すと 2 × (8 + 1.5115 + 0.05) ÷ 0.79 = 24.206 s ≥ 20.0 s で、待つになる。）"""
    phys = W.phys_fix(8, W.W132)
    w = W.lane_world(phys, "vsp_r20")
    r = w.robots[0]
    _free(w)
    W.enter(w, 0, (4.0, 10.25), far=True)
    _alone(w)
    p = _to_bunch(w, 1, 4.8, 0.0, 8.0, 0.1)
    out = (0.0, 0.0)
    assert not W.tick(w, target=out, step=0.25, stop=0.0) and W.at(r.pos, 4.0, 10.0)
    for n in range(2, 6):
        W.tick_with(w, phys, [1], n, target=out, stop=0.0)
        assert p.pos == pytest.approx((4.8, 0.395 * (n - 1)), abs=1e-6), n
    st = W.stats(w)
    assert p.phase_s[P.YIELD] == 0.0 and st.n_person_blocks == 0
    assert (st.n_step_back, st.n_forced) == (0, 0)


def test_p5_pair_vehicle_loss_is_the_forecast_difference() -> None:
    """同じ行（(p5) 乗り物が失う時間）の、向かい合う 2 人の間だけ通れない機体。標準 κ3・畝間 2.5 m
    （寄った 1 人の横 0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5、寄った 2 人の間 2.992 > 2.5）。台 0（相手なし）は、通路 2 の
    y = 3 から手前の枕地へ出る。右の面 (6.05, 3) の人 2 は、最後の房の残り 0.05 kg（2.571 s で終える）。
    人 1 は、左の面 (3.95, 0.79) から、1 歩先 (3.95, 1.185) の房（100 kg）へ歩く（人 2 と 1.815 ≤ 2.128 で組）。
    1 tick 目は台だけ動かす（3.0 → 2.75）。
    - 人が待つ時間 = 台の中心が 1.185 − 1.064 = 0.121 へ出るまで = (2.75 − 0.121) ÷ 0.5 = 5.258 s。
      （起点の決め「人と行く先の間からもいなくなる時」で、枕地へ出るまでと読めば 2.75 ÷ 0.5 = 5.5 s。答えは同じ。）
    - 入る前の見込みに、失う時間は無い（人 2 だけなら、寄れば通れる）。入った後の「待つ」は、組が解けるまで =
      人 2 が摘み終えるまで ≤ 2.571 s。増える分 ≤ 2.571 s < 5.258 s → **入って摘む**。
      （人 2 の残りが 100 kg なら、道を空けてもらう 6.901 s ≥ 5.258 s で待つ:
      test_req16_18_person_weighs_forming_a_facing_pair[3.0]。この場面は、相手が違うだけで答えが逆になる。）
    期待: 2 tick 目に (3.95, 1.185) に着いて摘む。3 tick 目まで、手前で待った秒・回数は 0（3 tick 目の人の番に、
    台は 2.5 で、横の範囲は 1.436 まで。人 1 は外なので、よける秒は混ざらない）。
    古いコードの写し（fc が回した。中は読んでいない）: 落ちる。場面の置き方は、古いコードで通る
    test_req16_18_person_weighs_forming_a_facing_pair[3.0] と同じで、違うのは人 2 の房の残り（100 kg → 0.05 kg）
    だけ。「待つ」の見込みが短い時にも、失う時間に入れる = (p5) の「待つ・回る・道を空けてもらうの、いちばん短い
    時間」の文。古いコードの動きと違う要件と見る（場面の置き方の誤りは、見つけていない）。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r25")
    r = w.robots[0]
    _free(w)
    W.enter(w, 0, (5.0, 3.0), far=True)
    _alone(w)
    W.place(w, 2, (6.05, 3.0), kg=0.05)
    p = _to_bunch(w, 1, 3.95, 0.79, 1.185, 100.0)
    out = (0.0, 0.0)
    assert not W.tick(w, target=out, step=0.25, stop=0.0) and W.at(r.pos, 5.0, 2.75)
    for n in (2, 3):
        W.tick_with(w, phys, [1, 2], n, target=out, stop=0.0)
        assert p.pos == pytest.approx((3.95, 1.185)) and p.phase is P.PICKING, n
    assert p.phase_s[P.YIELD] == 0.0 and W.stats(w).n_person_blocks == 0


# ===== (p5)(w7) 並ぶ台の分は、その人・箱の横にいる台だけ =====
def test_p5_vehicle_far_from_the_place_is_not_added_to_the_width() -> None:
    """review_core_B.md の食い違い 2（行く手のどこかに、ほかの台がいるだけで、その台の分を足していた）。
    幅 0.38 m・畝間 2.5 m（2 台は並べる: 0.76 + 0.6 + 0.5 = 1.86 ≤ 2.5。寄った 2 人の間も通れる: 0.9 + 0.38 + 0.9 =
    2.18 ≤ 2.5）。台 1 は、通路 2 の (5, 6) に止まっている（用事なし）。台 0（相手なし）は、y = 10 から手前の枕地へ
    出る（1 tick 目は台だけ: 9.75）。右の面 (6.05, 3) で人 2 が摘んでいる。人 1 は、左の面 (3.95, 1.205) から、
    1 歩先 (3.95, 1.6) の房（100 kg）へ歩く（人 2 と 1.4 ≤ 横の範囲 × 2 = 1.53 で、向かい合う組になる所）。
    - 台 1（y = 6）は、人 1 の入る所（差 4.4）にも、人 2（差 3.0）にも、横の範囲 0.765 より遠い → (w7) で足さない。
    - 組の幅は 2.18 ≤ 2.5 で、台 0 は通れる → 「通れなくなる形」ではないので、比べずに入る。
      （台 1 の分 0.38 + 0.5 を足すと 3.06 > 2.5 で、通れない組になり、比べる事になる。）
    期待: 2 tick 目に (3.95, 1.6) に着いて摘む。4 tick 目まで、手前で待った秒・回数は 0（台 0 は 9 より奥）。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r25", 2)
    _free(w)
    W.enter(w, 1, (5.0, 6.0))
    W.enter(w, 0, (5.0, 10.0), far=True)
    _alone(w)
    W.place(w, 2, (6.05, 3.0))
    p = _to_bunch(w, 1, 3.95, 1.205, 1.6, 100.0)
    out = (0.0, 0.0)
    assert not W.tick(w, target=out, step=0.25, stop=0.0) and W.at(w.robots[0].pos, 5.0, 9.75)
    for n in range(2, 5):
        W.tick_with(w, phys, [1, 2], n, target=out, stop=0.0)
        assert p.pos == pytest.approx((3.95, 1.6)) and p.phase is P.PICKING, n
    assert p.phase_s[P.YIELD] == 0.0 and W.stats(w).n_person_blocks == 0
    assert W.at(w.robots[1].pos, 5.0, 6.0)


# ===== (p1)(w7) その乗り物の横の人が、ほかの台の横の範囲にも入っていれば、その台の分を足す =====
@pytest.mark.parametrize("second", [True, False])
def test_p1_vehicle_beside_the_same_person_is_added_to_the_width(second: bool) -> None:
    """review_core_B.md の食い違い 3（2 台の中心の差が (L₁ + L₂) ÷ 2 + 0.5 = 1.03 を超える時に、足していなかった）。
    幅 0.38 m・畝間 2.5 m。台 0 は通路 2 の (5, 10)、台 1 は (5, 11.2) に止まっている（用事なし。中心の差 1.2 > 1.03）。
    右の面 (6.05, 10.6) で人 2 が摘んでいる: 台 0 の横（差 0.6 ≤ 0.765）でも、台 1 の横（差 0.6）でもある
    （この 3 つは収まっている: 0.3 + 0.38 + 0.88 + 0.9 = 2.46 ≤ 2.5）。
    人 1 は、左の面 (3.95, 8.0) から、y = 9.5 の房（100 kg）へ歩く: 8.395・8.79・9.185 の次の 1 歩（9.5）が、
    台 0 の横の範囲（9.235〜10.765）に入る。9.5 は、台 1 の横の範囲（10.435〜）の外。
    - second = True（(p1): その乗り物の横の人 2 が、台 1 の横の範囲にも入っている → 台 1 の分を足す）:
      0.9 + 0.38 + (0.38 + 0.5) + 0.9 = 3.06 > 2.5 → 入らず、手前 (3.95, 9.185) で待つ。
      4〜6 tick 目の 1.5 s・回数 1。
    - second = False（台 1 は拠点にいる）: 0.9 + 0.38 + 0.9 = 2.18 ≤ 2.5 → 入る。4 tick 目に (3.95, 9.5) で摘む。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r25", 2)
    _free(w)
    if second:
        W.enter(w, 1, (5.0, 11.2))
    W.enter(w, 0, (5.0, 10.0))
    _alone(w)
    W.place(w, 2, (6.05, 10.6))
    p = _to_bunch(w, 1, 3.95, 8.0, 9.5, 100.0)
    for n in range(1, 7):
        W.people_tick(w, phys, [1, 2], n)
        y = 8.0 + 0.395 * n if n <= 3 else 9.185 if second else 9.5
        assert p.pos == pytest.approx((3.95, y), abs=1e-6), n
    st = W.stats(w)
    if second:
        assert p.phase is P.MOVING and p.phase_s[P.YIELD] == pytest.approx(1.5)
        assert st.n_person_blocks == 1 and st.person_block_per_picker_s == pytest.approx(1.5 / 8)
    else:
        assert p.phase is P.PICKING and p.phase_s[P.YIELD] == 0.0 and st.n_person_blocks == 0
    assert W.at(w.robots[0].pos, 5.0, 10.0) and st.n_forced == 0


# ===== (d2)・原理 5 拠点: tick の中の着いた時刻の順。結果は、台を動かす順によらない =====
@pytest.mark.parametrize("early", [0, 1])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_d2_same_tick_arrivals_do_not_depend_on_the_order_of_moving(early: int,
                                                                    order: tuple[int, int]) -> None:
    """R/4e_B_core3.md の (d2)・原理 5（一部: 順が「呼ばれた順」で、台を動かす順を変えると変わる）。
    起点の決め（2026-12-22。4e から）: 拠点は、tick の中の着いた時刻の順。ちょうど同じ時刻なら番号の順。
    標準 κ3・2 台。どちらも 20 kg の箱 1 つを積んで、手前の枕地を拠点 (0, 0) へ走る（0.5 m/s）。先に着く台 early は
    (1.1, 0)、もう 1 台 late は (1.2, 0) から。降ろす場所は 1 台分。降ろす時間は 1 箱 10 s。
    - early は 1.1 ÷ 0.5 = 2.2 s、late は 1.2 ÷ 0.5 = 2.4 s に着く。どちらも 5 tick 目（2.0〜2.5 s）の途中。
    - early が 2.2 s から降ろし、12.2 s（25 tick 目の途中）に終える。5 tick 目の終わりに、届いた量 20 kg・
      early の荷役の残り 10 − 0.3 = 9.7 s。
    - late は、2.4 s から 12.2 s まで拠点で待つ: 9.8 s・1 回（5 tick 目の残り 0.1 s + 6〜24 tick 目の 19 × 0.5 =
      9.5 s + 25 tick 目の頭 0.2 s）。12.2 s から降ろす: 25 tick 目の終わりに、届いた量 40 kg・荷役の残り 9.7 s。
      45 tick 目の途中（22.2 s）に終える。
    - early = 1 は、番号の大きい台が先に着く場面（台 1 が先に降ろす。番号の順ではない）。
    - (d2): 結果は、台を動かす順によらない → 1 tick の中で、台 0 → 台 1 の順に動かしても、台 1 → 台 0 の順に
      動かしても、同じ値（late を先に動かすと、late が動く時点では、early はまだ拠点に着いていない）。
    見る量は、届いた量・荷役の残りの秒・位置・拠点で待った秒（相の名前では見ない）。届いた量は、降ろし始めた
    時に増える（今ある test_d1_d2_one_vehicle_unloads_at_a_time_in_order_of_arrival と同じ見方）。
    古いコードの写し（fc が回した。中は読んでいない）: 4 組のうち 2 組が落ちる。落ちるのは、どちらも、後に着く台を
    先に動かした組（先に着くのが台 1 で 台 0 → 台 1 の順、先に着くのが台 0 で 台 1 → 台 0 の順）で、先に着く台を
    先に動かした 2 組は通る。古いコードは、動かした順で拠点を取る動きに見える。「tick の中の着いた時刻の順」は
    起点の決め（2026-12-22）で、古いコードの動きと違う要件（着いた tick の数え方のずれではない）。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = M.free_world(phys, "vsp_r25", 2)
    _free(w)
    a, b = w.robots[early], w.robots[1 - early]
    a.pos, b.pos = (1.1, 0.0), (1.2, 0.0)
    for r in w.robots:
        r.phase, r.bin_count, r.carrying_kg, r.ready = R.TO_DEPOT, 1, 20.0, False
    w.full_out = 2
    assert a.busy_s == 0.0 and b.busy_s == 0.0
    for n in range(1, 46):
        traffic.begin_tick(w, 0.5)
        w.tick_end = 0.5 * n
        for rid in order:
            agents.step_robot(w, rid, phys, 0.5)
        assert w.delivered_kg == pytest.approx(0.0 if n < 5 else 20.0 if n < 25 else 40.0), n
        if n < 5:
            assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(0.0), n
        if 5 <= n < 25:                         # early が降ろす（残り 12.2 − 0.5 n 秒）。late は拠点で待つ
            assert a.busy_s == pytest.approx(12.2 - 0.5 * n) and b.busy_s == pytest.approx(0.0), n
            assert W.at(a.pos, 0.0, 0.0) and W.at(b.pos, 0.0, 0.0), n
        if 25 <= n < 45:                        # late が降ろす（残り 22.2 − 0.5 n 秒）
            assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(22.2 - 0.5 * n), n
    st = W.stats(w)
    assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(0.0)
    assert st.depot_wait_s == pytest.approx(9.8) and st.n_depot_waits == 1
    assert (a.n_tours, b.n_tours) == (1, 1)


# ===== (h3)(m1) 2 台が続けて横を通れば、台ごとに 1 回ずつ。(p2) 相の時間の和・休憩までの作業時間 =====
def _drive_all(w: World, phys: PhysicsParams, pids: list[int], target: Coordinate, n: int) -> None:
    """n 番めの tick を engine.step と同じ順で: 人 pids → 台 0・台 1 を、target へ 0.25 m ずつ。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    for rid in (0, 1):
        w.robots[rid].pos, _ = traffic.drive(w, rid, target, 0.25, stop=0.0)


def test_h3_two_vehicles_in_a_row_are_counted_once_each() -> None:
    """review_record.md の「決まらない所 C」（よけた回数の「台ごとに 1 回ずつ」。決めで、人 × 台で数える）と、
    review_core_B.md の食い違い 5（(p2)「休憩までの作業時間には、1 回だけ入れる」）。
    幅 0.38 m・畝間 2.5 m。通路 2 の y = 20 に、向かい合う 2 人（左 (3.95, 20) の人 1・右 (6.05, 20) の人 2。
    100 kg の房を摘む）。寄らなければ通れない（1.25 + 0.38 + 1.25 = 2.88 > 2.5）、寄れば通れる（2.18 ≤ 2.5）→ よける。
    台 0 は (5, 15)、台 1 は 2 m 後ろの (5, 13) から、同じ向きに、奥の枕地 (5, 40) へ走る（相手なし）。
    2 台は、2 人の横に同時には並べない（0.9 + 0.38 + 0.88 + 0.9 = 3.06 > 2.5。(h12) で、後の台が手前で待つ）。
    - よけた回数（(h3): 1 台が横を通る間に 1 回。2 台が続けて通れば、台ごとに 1 回ずつ）= 2 人 × 2 台 = 4。
      台 0 が横の範囲を出る（中心 20.765）時、台 1 は 2 m 後ろで、すぐ続いて入る（2 人の手が、まだ止まっている
      間 = よけている状態が切れない時でも、台 1 の分を 1 回ずつ数える）。
    - 手が止まる時間（1 人あたり）: 足し合わせず、通るたびに残りを 5 s に戻す → 5 s より長く、5 + 5 = 10 s 以下。
    - 0.5 m 取れずに横を通った人は 0（寄れば取れる）。人が手前で待った秒・道を空けた回数は 0（2 人は歩かない）。
    - (p2): 相の時間の和 = 経過時間。休憩までの作業時間には、よけた tick も 1 回だけ入る = 経過時間。
    期待: 200 tick（100 s）のうちに、2 台とも (5, 40) に着く（まっすぐなら 25 m・27 m = 100・108 tick）。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r25", 2)
    _free(w)
    W.enter(w, 0, (5.0, 15.0))
    W.enter(w, 1, (5.0, 13.0))
    _alone(w)
    W.place(w, 1, (3.95, 20.0))
    W.place(w, 2, (6.05, 20.0))
    for q in (w.pickers[1], w.pickers[2]):
        q.work_since_break_s = 0.0
        for k in q.phase_s:
            q.phase_s[k] = 0.0
    far = (5.0, 40.0)
    for n in range(1, 201):
        _drive_all(w, phys, [1, 2], far, n)
    assert W.at(w.robots[0].pos, 5.0, 40.0) and W.at(w.robots[1].pos, 5.0, 40.0)
    st = W.stats(w)
    assert st.n_yield == 4 and (st.n_forced, st.n_person_blocks, st.n_step_back) == (0, 0, 0)
    for q in (w.pickers[1], w.pickers[2]):
        assert 5.0 < q.phase_s[P.YIELD] <= 10.0 + 1e-9
        assert sum(q.phase_s.values()) == pytest.approx(100.0)
        assert q.work_since_break_s == pytest.approx(100.0)
    assert st.yield_per_picker_s == pytest.approx(
        (w.pickers[1].phase_s[P.YIELD] + w.pickers[2].phase_s[P.YIELD]) / 8)


# ===== 土台だけの場面（仕組み 3・4・5。書き手 4e。2026-12-23。起点の決め: 向かい合う 2 人の間だけ通れない機体の
# 形を 1 つだけ土台に数える）。手計算の元は R/d5/trunk_hand.md（4e が手で計算し直した） =====
TRUNK_BODY = (0.38, 0.53)                       # 機体 w038。横の範囲 0.53 ÷ 2 + 0.5 = 0.765 m


def _trunk_world(t_left: float, weight: float = 1.0) -> tuple[World, PhysicsParams]:
    """幅 0.38 m・畝間 2.0 m・1 台。通路 2（中心 x = 4.0。面 3.2 と 4.8）。台は手前から入って (4, 2)。相手（人 0）
    は奥の (3.2, 30)。y = 10 の両面に、向かい合って摘む 2 人（人 1 = 左・人 2 = 右）。2 人とも、最後の 1 房に
    t_left 秒分（t_left × RATE kg）を残し、次の房は無い。幅の式: 2 人の間 0.9 + 0.38 + 0.9 = 2.18 > 2.0（通れ
    ない）。1 人の横 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0（通れる）。weight = 人の時間の重み。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    if weight != 1.0:
        params = phys.traffic.model_copy(update={"person_time_weight": weight})
        phys = phys.model_copy(update={"traffic": params})
    w = W.lane_world(phys, "vsp_r20")
    W.enter(w, 0, (4.0, 2.0))
    W.place(w, 0, (3.2, 30.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [10.0], t_left * W.RATE, 0.0)
    return w, phys


def _trunk_waits(w: World, phys: PhysicsParams, last: int) -> None:
    """「待つ」を選んだ台: n tick 目に y = 2 + 0.25 n で進み、28 tick 目に 9.0 で止まる（次の 9.25 は、2 人の
    横の範囲 10 − 0.765 = 9.235 の中）。29 tick 目から待つ（1 回。0.5 s ずつ）。だれも歩かない。last tick 目まで。"""
    r = w.robots[0]
    for n in range(1, last + 1):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        stopped = max(n - 28, 0)
        assert W.at(r.pos, 4.0, 2.0 + 0.25 * (n - stopped)), n
        for pid, x in ((1, 3.2), (2, 4.8)):
            assert W.at(w.pickers[pid].pos, x, 10.0) and w.pickers[pid].phase is P.PICKING, n
        assert (st.n_step_back, st.n_yield) == (0, 0), n
        assert st.person_wait_s == pytest.approx(0.5 * stopped), n
        assert st.n_person_waits == (1 if n >= 29 else 0), n
    assert W.stats(w).make_way_per_picker_s == 0.0   # だれにも頼んでいない（世界が数えた秒も 0）


def _trunk_asks(w: World, phys: PhysicsParams, ask: int = 24) -> None:
    """「道を空けてもらう」を選んだ台: 止まらず、n tick 目に y = 2 + 0.25 n。横の範囲の始まり 9.235 まで 1.5 m
    以下になる 24 tick 目（初めの y = 7.75。間 1.485）に頼む。番号の若い人 1 が、25〜28 tick 目に 11.58 へ歩く
    （4 × 0.395 = 1.58）。台は 29 tick 目に 9.25（右の人 2 の横の範囲へ入る）、36 tick 目に 11.0（残った人 2 の
    横 10.765 を通り過ぎる。人 1 の横の範囲 10.815 へ入る）。どちらも、摘む人 1 人の横で、動かずに取れる
    （(h2): 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0）ので、だれもよけない（よけた回数 0）。
    戻る時（(p4)。起点の決め 2026-12-23: よけが起きない機体では、頼まれた人は、乗り物が残った人の横を通り
    過ぎたら戻り始める）: 人 1 は 36 tick 目まで 11.58 にいて、37〜40 tick 目に 10.0 へ歩いて戻る（4 × 0.395）。
    戻る歩きは、台の横（歩く人 1 人の横は取れる）を通り、台の行く手（台より先）に入らない: 台は 44 tick 目まで
    1 度も止まらない。人 2 は動かない。人で待った秒 0。無理に通した回数 0。道を空けた回数 1。
    ask = 頼む tick（既定は、間に合うように頼む 24）。遅れて頼む時は、人 1 は ask + 1 〜 ask + 4 tick 目に歩く。
    台は、歩いている人 1 と、残った人 2 が、同時に横の範囲（中心 ± 0.765）に入る所へは進めないが、ask = 26 では、
    29 tick 目の 9.25（範囲 8.485〜10.015）に人 1 は 11.185、30 tick 目の 9.5（〜10.265）に 11.58 で、入らない
    → 止まらない。"""
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    for n in range(1, 45):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        assert W.at(r.pos, 4.0, 2.0 + 0.25 * n), n
        want = (min(10.0 + 0.395 * max(n - ask, 0), 11.58) if n <= 36
                else max(11.58 - 0.395 * (n - 36), 10.0))
        assert a.pos == pytest.approx((3.2, want), abs=1e-6), n
        assert W.at(b.pos, 4.8, 10.0), n
        assert st.n_step_back == (1 if n >= ask + 1 else 0), n
        assert (st.n_yield, st.n_forced) == (0, 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n
    # 世界が数えた「道を空けて失った時間」: 歩く 4 tick・待つ（歩き終えてから 36 tick 目まで）・戻る 37〜40 tick
    # 目。ask = 24: (4 + 8 + 4) × 0.5 = 8.0 s（見込み 8.06 s を、tick の刻みで数えた値）。ask = 26: (4 + 6 + 4)
    # × 0.5 = 7.0 s（見込み 7.06 s）。1 人あたり（8 人）で持つ。
    assert W.stats(w).make_way_per_picker_s == pytest.approx((4 + (36 - ask - 4) + 4) * 0.5 / 8)


def test_trunk_3_waits_when_waiting_costs_least() -> None:
    """仕組み 3・4: 3 つの見込みのうち「待つ」がいちばん短い。_trunk_world で、2 人の残り T = 20 s。
    見込み = 道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み（重み 1.0）。止まる所は、相手の 2.0 m 手前 =
    横 0.8 + 縦 1.2 の (4, 28.8)。
    - 待つ: 走る (28.8 − 2) ÷ 0.5 = 53.6 s。2 人は同じ秒に摘み終える（早い方 1 人が除かれれば、残り 1 人の横は
      通れる）→ 通れるようになるまで T。そこ（横の範囲の始まり 9.235）へ着くまで (9.235 − 2) ÷ 0.5 = 14.47 s。
      人は台より先に動くので、1 tick 目の T は 19.5。台が失う = max(0, 19.5 − 14.47) = 5.03 s。計 58.63 s。
    - 道を空けてもらう: 1 人（同じ y・同じ式なので番号の若い人 1）に、残る人から 2 × 0.765 + 0.05 = 1.58 m 先へ
      歩いてもらう。歩く 1.58 ÷ 0.79 = 2.0 s。頼むのは、台が横の範囲に着く 2.0 + 1.0 = 3.0 s 前（1.5 m 手前）
      なので、台は遅れない。人が待つのは、台が残った人の横を通り過ぎるまで（(p4) の戻る時。よけが起きない
      機体。起点の決め 2026-12-23）: 人が失う = max(2.0, (1.5 + 2 × 0.765) ÷ 0.5) + 戻る 2.0 = 6.06 + 2.0 =
      8.06 s。計 53.6 + 8.06 = 61.66 s。
    - 回る: 手前へ出る 2 + 枕地 2（通路 1 = x 2。x 6 も同じ道のりで、番号の若い方）+ 渡る 40 + 枕地 2 + 奥から
      (4, 31.2) まで 8.8 = 54.8 m ÷ 0.5 = 109.6 s。
    58.63 < 61.66 < 109.6 → 待つ。台は進んで、2 人の手前 9.0 で止まる（28 tick 目）。止まった後も、その場から
    頼む（台が 0.235 m = 0.47 s 手前で 2.0 − 0.47 = 1.53 s 遅れる + 人 7.06 = 8.59 s）より、待つ（29 tick 目で
    20 − 14.5 − 9.235 へ着くまで 0.47 = 5.03 s）が短いので、待ち続ける。39 tick 目（19.5 s。摘み終える前）まで見る。"""
    w, phys = _trunk_world(20.0)
    _trunk_waits(w, phys, 39)


def test_trunk_3_asks_when_asking_costs_least() -> None:
    """仕組み 3・4・5: 「道を空けてもらう」がいちばん短い。_trunk_world で、2 人の残り T = 60 s。式は
    test_trunk_3_waits_when_waiting_costs_least と同じ。
    - 待つ: 53.6 + max(0, 59.5 − 14.47) = 53.6 + 45.03 = 98.63 s。頼む: 61.66 s。回る: 109.6 s。
    61.66 < 98.63 < 109.6 → 道を空けてもらう。動きは _trunk_asks。頼んだ後は選び直さない（仕組み 5）: 台が
    1 度も止まらない事で見る。"""
    w, phys = _trunk_world(60.0)
    _trunk_asks(w, phys)


def test_trunk_3_detours_when_the_detour_costs_least() -> None:
    """仕組み 3・4: 「回る」がいちばん短い。_trunk_world で、2 人の残り T = 120 s、人の時間の重み 1000
    （重み 1.0 のままでは、頼む 61.66 < 回る 109.6 が T に寄らず成り立ち、回るは勝たない）。
    - 待つ: 53.6 + max(0, 119.5 − 14.47) = 53.6 + 105.03 = 158.63 s。
    - 頼む: 53.6 + 8.06 × 1000 = 8,113.6 s。
    - 回る: 109.6 s（道の横の範囲に、取れない人はいない。奥から入る足は、相手 1 人の横で通れる）。
    109.6 < 158.63 → 回る。台は来た枕地へ: n tick 目に y = 2 − 0.25 n、8 tick 目に (4, 0)。枕地を通路 1 へ:
    9〜16 tick 目に x = 4 − 0.25 (n − 8)、16 tick 目に (2, 0)。通路 1 を奥へ: 17〜20 tick 目に y = 0.25 (n − 16)。
    だれも歩かない・よけない。人で待った秒 0。"""
    w, phys = _trunk_world(120.0, weight=1000.0)
    r = w.robots[0]
    for n in range(1, 21):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        want = ((4.0, 2.0 - 0.25 * n) if n <= 8 else (4.0 - 0.25 * (n - 8), 0.0) if n <= 16
                else (2.0, 0.25 * (n - 16)))
        assert W.at(r.pos, *want), n
        for pid, x in ((1, 3.2), (2, 4.8)):
            assert W.at(w.pickers[pid].pos, x, 10.0) and w.pickers[pid].phase is P.PICKING, n
        assert (st.n_step_back, st.n_yield) == (0, 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n


@pytest.mark.parametrize("t_left,asks",
                         [(21.5, False), (21.9, False), (23.18, True), (23.5, True)])
def test_trunk_3_5_waiting_and_asking_change_over_at_the_hand_computed_second(t_left: float,
                                                                                asks: bool) -> None:
    """仕組み 3・4・5: 「待つ」と「道を空けてもらう」の境目。_trunk_world。待つで失う W = T − 0.5 − 14.47
    （人が先に動く 0.5 s。「そこへ着くまで」= 横の範囲の始まり 9.235 まで 14.47 s。(h5)）。走っている間、W は
    変わらない（残りも、着くまでも、1 tick に 0.5 s ずつ減る）。
    頼む方は、横の範囲まで τ 秒の所で頼むと（(h6)。起点の決め 2026-12-23: 実際に待つ秒で出す。1.0 s の余りは、
    歩き終えて 1.0 秒後に着くように頼めた時だけ。人が歩き終える前に台が着く分は、台の遅れ）:
      台の遅れ = max(0, 2.0 − τ)。人が失う = 歩く 2.0 + 待つ (max(τ, 2.0) + 1.53 ÷ 0.5 − 2.0) + 戻る 2.0
      = max(τ, 2.0) + 5.06 s。合計: τ ≥ 3.0 で 8.06 s（間に合うように頼む。1.0 s の余りの分）、τ = 2.0 で 7.06 s
      （いちばん小さい）、τ < 2.0 で 7.06 + (2.0 − τ)。台は 0.25 m ずつ進むので、tick の初めの τ は …・2.97
      （y = 7.75）・2.47（8.0）・1.97（8.25）・1.47（8.5）・0.97（8.75）・0.47（9.0）で、合計は 8.03・7.53・7.09・
      7.59・8.09・8.59 s。刻みの上で、いちばん小さいのは 7.09 s。
    - 待ち通す（W < 7.09）: T = 21.5（W = 6.53）・T = 21.9（W = 6.93）。台は 9.0 で止まる（28 tick 目）。止まった
      後の待つは T − 14.5 − 9.235 へ着くまで 0.47 = T − 14.97（6.53・6.93 s）から 0.5 s ずつ減り、
      その場から頼む 8.59 s より短い → 待ち続ける
      （仕組み 5）。39 tick 目（19.5 s。摘み終える前）まで、だれも歩かない。道を空けて失った時間 0。
    - 間に合うように頼む（W > 8.06 = 1 tick 目に見込む秒。24 tick 目〈τ = 2.97〉の刻みの値は 8.03）: T = 23.18
      （W = 8.21）・
      T = 23.5（W = 8.53）。24 tick 目（初めの y = 7.75）に頼む。動きは _trunk_asks。
    W が 7.09〜8.06 の間（近づいてから、遅れて頼む方が小さくなる）と、ちょうど同じ秒の場面は、ここでは見ない
    （同じ秒の順は、選ぶ所の単位のテスト test_cea15_unit_pick.py で見る）。"""
    w, phys = _trunk_world(t_left)
    if asks:
        _trunk_asks(w, phys)
    else:
        _trunk_waits(w, phys, 39)


def test_trunk_3_5_asks_late_when_asking_gets_cheaper_on_the_way() -> None:
    """仕組み 3・4: 初めは「待つ」が短く、近づいてから「道を空けてもらう」が短くなる組（起点の頼み。(h6) の決め
    2026-12-23: 頼む時を過ぎた後は、人の秒を、実際に待つ秒で出す）。_trunk_world で T = 22.27 s。式は
    test_trunk_3_5_waiting_and_asking_change_over_at_the_hand_computed_second の docstring。
    - 待つで失う W = 22.27 − 0.5 − 14.47 = 7.30 s（走っている間、変わらない）。
    - 頼む合計（台の遅れ + 人が失う）は、tick の初めの τ で: 23 tick 目まで 8.06（まだ頼む時でない）、24 tick 目
      （τ = 2.97）2.97 + 5.06 = 8.03、25 tick 目（τ = 2.47）7.53 → どちらも > 7.30 で、待つまま進む。
      26 tick 目（初めの y = 8.25。τ = 1.97）: 台の遅れ 2.0 − 1.97 = 0.03、人が失う 歩く 2.0 + 待つ (2.0 + 3.06 −
      2.0 = 3.06) + 戻る 2.0 = 7.06 → 7.09 < 7.30 → 頼む。
    - 動きは _trunk_asks（ask = 26）: 人 1 は 27〜30 tick 目に 11.58 へ歩き、36 tick 目（台 11.0。残った人の横
      10.765 を通り過ぎる）まで待ち、37〜40 tick 目に戻る。世界が数える「道を空けて失った時間」= (4 + 6 + 4)
      × 0.5 = 7.0 s（見込み 7.06 s の、tick の刻みの値）。"""
    w, phys = _trunk_world(22.27)
    _trunk_asks(w, phys, ask=26)


def test_trunk_6_vehicle_ahead_goes_out_when_it_cannot_reach_beyond_the_spot() -> None:
    """仕組み 6: (h10)「満杯を待つ場所」の、台が相手の先の側にいる時の ③（枕地へ出る）が選ばれる場面（起点の
    頼み 2026-12-23。①②③ は土台）。幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。通路 2（中心 x = 4.0）。
    - 相手（人 0）は、左の面を y = 20.0 から 0.5 m おきに奥へ摘み進む（1 房 32 s）。箱の残りは 400 s 分（12.5 房）
      で、13 房めの y = 26.0 の途中で満杯。配車が見込んだ場所は (3.2, 26)。台は (4, 24) = 相手がこれから摘む
      範囲（20〜26）の中 = 相手の先の側。y = 25.25 の両面に、箱（幅 0.38 m は、両側の箱の間は通れない）。
    - ① 見込んだ場所の先 = 26 + 0.765 + 0.05 = 26.815。途中（25.25）に、通れない箱の組。箱には頼めない →
      選ばない。③ の奥の枕地へ出る道も、同じ箱の間を通るので選べない。
    - ③ 手前の枕地へ出る: 途中にいるのは相手 1 人（左の面）だけ。幅 0.38 m は、人が動かなくても横を通れる
      （0.9 + 0.38 + 0.65 = 1.93 ≤ 2.0）。人が失う時間 0。見込み = max(満杯まで 400, 道のり ÷ 速さ) = 400 s
      （出る 24 m = 48 s と、入り直して相手の後ろまで走る分を足しても、400 s より短い）。
    - ② 相手に入口の枕地へ出てもらう: 相手が失う時間は、行き帰りの歩きだけで 2 × 20 ÷ 0.79 = 50.6 s →
      見込み 400 + 50.6 以上。→ ③。
    期待: 台は、手前へ 0.25 m ずつ（y は増えない）。決めるのが 4 tick 遅れても、100 tick 目には (4, 0) にいて
    （24 m = 96 tick）、240 tick 目（120 s）まで、そこにいる（入り直すのは、満杯までの見込みが、入口から見込んだ
    場所の手前まで走る時間 ≤ 26 ÷ 0.5 = 52 s 以下になった時 = 348 s より後）。相手には頼まない（道を空けた
    0 回）。よけた 0 回。0.5 m 取れずに横を通った数 0（人も箱も）。相手は止められない: 1 房 32 s + 歩く 0.5 ÷
    0.79 = 0.63 s → 4 房めは 97.9 s から 129.9 s → 240 tick 目には (3.2, 21.5) で摘んでいる（歩きの刻みで
    遅れても、4 房めの中）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 24.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [20.0 + 0.5 * i for i in range(19)], 32.0 * W.RATE,
             w.box_kg - 400.0 * W.RATE)
    w.ground.append(W.crate(0, (3.2, 25.25)))
    w.ground.append(W.crate(1, (4.8, 25.25)))
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 26.0)
    top = 24.0
    for n in range(1, 241):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert r.pos[0] == pytest.approx(4.0) and r.pos[1] <= top + 1e-9, (n, r.pos)
        assert r.pos[1] >= top - 0.25 - 1e-9, (n, r.pos)
        top = r.pos[1]
        if n >= 100:
            assert W.at(r.pos, 4.0, 0.0), (n, r.pos)
    st = W.stats(w)
    assert W.at(p.pos, 3.2, 21.5) and p.phase is P.PICKING
    assert (st.n_step_back, st.n_yield, st.n_forced, st.n_forced_crate) == (0, 0, 0, 0)


def test_trunk_6_vehicle_ahead_goes_out_to_the_headland_when_that_costs_least() -> None:
    """仕組み 6: (h10) の ③（枕地へ出る）が選ばれる場面を、箱を使わずに（箱で ① をふさぐ上の場面は、枝 B の
    「箱だけで通れない組」を使うので、土台の場面を別に持つ。2026-12-23）。幅 0.38 m（横の範囲 0.765）・
    畝間 2.0 m・1 台。相手（人 0）は、左の面を y = 20.0 から 0.5 m おきに 13 房（1 房 32 s）。箱の残りは 400 s 分
    で、13 房めの y = 26.0 の途中で満杯。見込んだ場所 (3.2, 26)。台は (4, 24) = 相手の先の側。y = 27.3 の両面に、
    相手でない 2 人が向かい合って摘む（今の房に 100 kg。2 人の間は通れない: 2.18 > 2.0）。
    見込み = max(満杯まで, 道のり ÷ 速さ + 台が失う時間) + 人が失う時間 × 重み（重み 1.0）。道のりは、どの候補も
    400 s より短い。「待つ場所へ移る道に、相手でない人がいる時は、その人が失う時間を、その候補の見込みに入れる」。
    - ① 見込んだ場所の先 = 26.815。2 人（27.3）の横の範囲（± 0.765）の中 = 通れない組の横で、1 人に道を空けて
      もらわないと止まれない。人が失う時間は、歩く 2.0 + 戻る 2.0 だけで 4.0 s 以上 → 404 s 以上。
    - ③ 奥の枕地へ出る: 2 人の間を通る。1 人に頼む 8.06 s（test_trunk_3_waits_when_waiting_costs_least の式）
      → 408.06 s 以上。
    - ③ 手前の枕地へ出る: 途中は相手 1 人だけ（人が動かなくても通れる: 1.93 ≤ 2.0）。人が失う 0 → 400 s。
    - ② 相手に出てもらう: 400 + 73.3 s（下の単位のテスト）。 → 手前へ出る ③。
    期待: 台は、手前へ 0.25 m ずつ（y は増えない）。100 tick 目には (4, 0) にいて、240 tick 目（120 s）まで、
    そこにいる。だれにも頼まない（道を空けた 0 回）。よけた 0 回。2 人は動かない。相手は止められない
    （240 tick 目に (3.2, 21.5) で摘んでいる。式は上の場面と同じ）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 24.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [20.0 + 0.5 * i for i in range(13)], 32.0 * W.RATE,
             w.box_kg - 400.0 * W.RATE)
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [27.3], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 26.0)
    top = 24.0
    for n in range(1, 241):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert r.pos[0] == pytest.approx(4.0) and r.pos[1] <= top + 1e-9, (n, r.pos)
        assert r.pos[1] >= top - 0.25 - 1e-9, (n, r.pos)
        top = r.pos[1]
        if n >= 100:
            assert W.at(r.pos, 4.0, 0.0), (n, r.pos)
        assert W.at(w.pickers[1].pos, 3.2, 27.3) and W.at(w.pickers[2].pos, 4.8, 27.3), n
    st = W.stats(w)
    assert W.at(p.pos, 3.2, 21.5) and p.phase is P.PICKING
    assert (st.n_step_back, st.n_yield, st.n_forced) == (0, 0, 0)


@pytest.mark.parametrize("opposite", ["person", "crate"])
def test_trunk_6_vehicle_ahead_waits_for_the_pair_with_its_partner_on_the_way_out(
        opposite: str) -> None:
    """仕組み 6・3: (h10)「満杯を待つ場所」の「通路から出る道（②③とも）で、相手が、通れない組の 1 人である時」:
    相手にも、向かいの人にも頼める物として、候補に並べる（向かいが箱なら、相手に頼む）。台の時間を、相手が満杯に
    なるまでの見込みまで数えない決まりは、その組が解けるのを待つ時間にも、同じに当てる。人が失う時間は、全部
    数える（聞く事 2 の答え。ユーザーの言葉 2026-12-23「2番は改善するべきだね」。当て方は判断と采配の決め）。
    (h1) ①: 道が相手を通り越す（通路を出る）ので、出る分では、相手もほかの人と同じに見る。
    置き方は 6.9.2 の 2 のまま: 幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台 (4, 24)。相手（人 0）は左の面を
    y = 20.0 から 0.5 m おきに奥へ 13 房（1 房 32 s。房の間の歩き 0.5 ÷ 0.79 = 0.633 s）、箱の残り 400 s 分。
    見込んだ場所 (3.2, 26)。y = 25.25 の両面に箱。相手の向かい (4.8, 20) に、摘む人 1（100 kg = 5,143 s）か、箱。
    - ① 見込んだ場所の先・③ 奥の枕地へ出る: 25.25 の箱の組で通れない → ∞。
    - ② 相手に手前の枕地へ出てもらう: 出る道に残るのは向かいの 1 つだけ（動かずに通れる）→ 473.316 s
      （test_trunk_6_asking_the_partner_out_is_listed_with_the_hand_computed_cost の式）。
    - ③ 手前の枕地へ出る: 出る道の y = 20 に、相手と向かいの通れない組（人なら 0.9 + 0.38 + 0.9 = 2.18、箱なら
      0.9 + 0.38 + 0.864 = 2.144 > 2.0）。(h9) の解ける見込み: 人の形 = 相手が道の範囲（〜 24 + 0.765）の外の
      房 25.0 へ歩き終える 10 × 32 + 10 × 0.633 = 326.33 s。箱の形 = 相手が箱から 2 × 0.765 = 1.53 m より離れた
      房 22.0 へ歩き終える 4 × 32 + 4 × 0.633 = 130.53 s。どちらも満杯まで 400 s より前 → 台の時間は数えない →
      待つ = 400 s（人が失う 0）。頼む = 400 + 人が失う時間（歩く 2.0 + 戻る 2.0 以上）＞ 400。
      → ③ を、待つで（400 ＜ 473.3）。
    期待: 台は手前へ 0.25 m ずつ下り、組の横の範囲の始まり 20 + 0.765 = 20.765 の手前の 21.0 で止まる（12 tick
    目。決めが 4 tick 遅れても 16 tick 目まで）。止まっている間、次の 20.75 の横の範囲（19.985〜21.515）には、
    相手（20.5・21.0・21.5 の房）と向かいが入る → 止まり続ける。相手は 21.5 の房を 129.899 s に摘み終え、22.0 へ
    歩く（130.0 s に 21.58 > 21.515）→ 260 tick 目（人が先に動く）に、向かいだけになって進む: y = 21.0 −
    0.25 × (n − 259)。343 tick 目に (4, 0)。その後 680 tick 目（340 s）まで (4, 0) にいる（入り直すのは、満杯まで
    の見込みが、入口から相手の後ろ 25.185 まで走る 50.37 s 以下になった時 = 349.6 s より後）。だれにも頼まない
    （道を空けた 0 回）。よけた 0 回・n_forced 0。向かいは動かない。止まった秒は、満杯（400 s）の前なので
    「満杯を待った秒」で、人で待った秒は 0・0 回（判断と采配の答え: 満杯の後に止まった秒だけが、人で待った秒）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (4.0, 24.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [20.0 + 0.5 * i for i in range(13)], 32.0 * W.RATE,
             w.box_kg - 400.0 * W.RATE)
    w.ground.append(W.crate(0, (3.2, 25.25)))
    w.ground.append(W.crate(1, (4.8, 25.25)))
    pids = [0]
    if opposite == "person":
        W.walker(w, 1, 4.8, [20.0], 100.0, 0.0)
        pids.append(1)
    else:
        w.ground.append(W.crate(2, (4.8, 20.0)))
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 26.0)
    top = 24.0
    for n in range(1, 681):
        traffic.begin_tick(w, 0.5)
        for pid in pids:
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        assert r.pos[0] == pytest.approx(4.0), (n, r.pos)
        assert top - 0.25 - 1e-9 <= r.pos[1] <= top + 1e-9, (n, r.pos)
        top = r.pos[1]
        if 16 <= n <= 259:
            assert W.at(r.pos, 4.0, 21.0), (n, r.pos)
        elif n >= 260:
            assert W.at(r.pos, 4.0, max(21.0 - 0.25 * (n - 259), 0.0)), (n, r.pos)
        if opposite == "person":
            assert W.at(w.pickers[1].pos, 4.8, 20.0), n
        assert (st.n_step_back, st.n_yield, st.n_forced) == (0, 0, 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n


@pytest.mark.parametrize("form", ["opposite", "partner", "crate"])
def test_trunk_6_vehicle_ahead_asks_the_cheaper_of_the_pair_with_its_partner(form: str) -> None:
    """仕組み 6・3: (h10)「通路から出る道（②③とも）で、相手が、通れない組の 1 人である時」の (ア): 相手にも、
    向かいの人にも頼める物として、候補に並べる。どちらに頼むかは、(h6) の比べ（失う時間の小さい方）。向かいが
    箱なら、相手に頼む（聞く事 2 の答え。当て方は判断と采配の決め）。組が、満杯の後まで解けない形で見る。
    置き方は上の場面と同じ（幅 0.38 m・畝間 2.0 m・1 台。台 (4, 24)。相手は左の面を y = 20.0 から 0.5 m おきに
    奥へ、1 房 32 s。y = 25.25 の両面に箱）で、相手の箱の残りを 310 s にする: 9 房と 9 回の歩き = 293.7 s の後、
    10 房め y = 24.5 の途中で満杯。見込んだ場所 (3.2, 24.5)。
    - ① 先 = 24.5 + 0.815 = 25.315: 25.25 の箱の組で ∞。③ 奥へ: 同じ箱で ∞。② 相手に出てもらう: 70 s 以上。
    - ③ 手前へ: 出る道の y = 20 に、相手と向かいの通れない組。相手は、道の範囲（〜 24.765）を出る房 25.0 より前に
      満杯になり、その後はロボットを待って立つ（(h9) ① = ∞）→ 待っても解けない → 頼む。頼まれた人は、台の進む
      向き（手前）へ、残る人・箱から 1.58 m 先の 18.42 へ歩く（(p4)）。
    - [opposite] 向かい (4.8, 20) は、ロボットを待って立つ人（満杯の箱）: 失う 0（(h6)）。相手（摘む人）は、
      間に合うように頼むので 8.06 s（_trunk_asks の式）→ 向かいに頼む。
    - [partner] 向かい (4.8, 20) は摘む人（100 kg）。(3.2, 17.5) に箱。向かいの歩く先 18.42 は、その箱と組になる
      （0.92 ≤ 1.53。2.144 > 2.0）ので、その先 17.5 − 1.53 − 0.05 = 15.92 まで歩く: 往復の歩きだけで
      2 × 4.08 ÷ 0.79 = 10.33 s ＞ 相手の 8.06 s → 相手に頼む（相手の歩く先 18.42 は、同じ面の箱の横で、通れる）。
    - [crate] 向かいは箱 (4.8, 22.5) の 1 つ。(h9) の解ける見込みは「相手がその箱から離れるまで」（先の箱は見ない）
      なので、離れるのが満杯の後になる置き方にする: 相手の房は 21.5 から 0.25 m おき（房の間 0.316 s）。9 房と
      9 回の歩き = 290.85 s の後、10 房め y = 23.75 の途中で満杯（21.5〜23.75 のどこも、箱から 1.25 m ≤ 1.53）。
      見込んだ場所 (3.2, 23.75): ① の待つ所 23.75 + 0.815 = 24.565 は台 (24) より先で、25.25 の両面の箱の組で
      通れない → ∞（見込んだ場所が 23.185 より手前だと、台はもう待つ所の先にいて、出る道を比べない）。
      満杯の後は立って待つ = ∞ → 解けない。箱には頼めない → 相手に頼む。歩く先は、箱から 1.58 m 先の 20.92
      （21.5 → 21.105 → 20.92 の 2 tick）。
    頼む tick（(h6)「いつ頼むか」: 横の範囲の始まりに着くまでの時間 ≤ 歩く時間 + 1.0 s。歩く長さ 1.58 m なら
    3.0 s = 1.5 m、0.58 m なら 0.734 + 1.0 = 1.734 s = 0.867 m）: 通れない所の始まりは、台の横の範囲に
    相手と向かいが同時に入る所 = 相手 (3.2, 20) の側の 20 + 0.765 = 20.765（[crate] は相手 21.5 と箱 22.5 で、中心
    21.735〜22.265 → 始まり 22.265）→ [opposite][partner] は初めの y が 20.765 + 1.5 以下の 22.25 の
    8 tick 目、[crate] は 22.265 + 0.867 = 23.132 以下の 23.0 の 5 tick 目。[crate] の相手は 6・7 tick 目に 20.92 へ
    歩く。
    頼まれた人は、着いた所から元の所へ歩くと、残った人・箱と通れない組になって台の行く手（今の中心から出口まで）を
    通れなくする間は、着いた所で待つ（(p4)「戻る時」。判断と采配の決め R/wait_until_past.md の【改め】）。人が先に
    動くので、前の tick の終わりの台の中心で見る: [partner] は、元の所 20 と残りの人 (4.8, 20) の組が通れないのは
    中心 19.235〜20.765 → 中心 < 19.235 になるのは 20 tick 目の終わり（19.0）→ 21〜24 tick 目に 0.395 m ずつ 20 へ
    戻る（18.42 + 1.58 = 20.0）。[crate] は、元の所 21.5 と箱 22.5 の組が中心 21.735〜22.265 → 中心 < 21.735 は
    10 tick 目の終わり（21.5。9 tick 目は 21.75）→ 11 tick 目 21.315・12 tick 目 21.5 に戻る。[opposite] の頼まれた
    人はロボットを待って立つ人で、(p4) の別の終わり方（今のまま）: 台が自分の横を通り過ぎるまで（中心 < 18.42 −
    0.765 = 17.655 = 26 tick 目の終わり 17.5）待ち、27〜30 tick 目に 20 へ戻る。戻る間、台の横には戻る人 1 人だけ
    （通れる）なので、台は止まらない（止まる tick は無い）。頼まれた人は、次の 4 tick に
    0.395 m ずつ歩いて 18.42 に着く（[crate] は 20.92 まで）。もう 1 人（摘む人）は動かない
    （[opposite] の相手は 64 tick 目まで 20.0 の房にいる）。
    期待: 台は止まらない: y = max(24 − 0.25 n, 0)。96 tick 目に (4, 0)、500 tick 目まで、そこにいる（入り直すのは、
    満杯までの見込みが、入口から相手の後ろ 23.685 まで走る 47.37 s 以下になった後 = 262 s より後）。道を空けた
    1 回（頼まれた人が歩き始めた tick から）。よけた 0 回・n_forced 0。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 24.0))
    for q in w.pickers:
        q.phase = P.DONE
    y0, gap = (21.5, 0.25) if form == "crate" else (20.0, 0.5)
    W.walker(w, 0, 3.2, [y0 + gap * i for i in range(13)], 32.0 * W.RATE,
             w.box_kg - 310.0 * W.RATE)
    w.ground.append(W.crate(0, (3.2, 25.25)))
    w.ground.append(W.crate(1, (4.8, 25.25)))
    pids = [0]
    if form == "opposite":
        W.place(w, 1, (4.8, 20.0), kg=0.0, phase=P.WAITING)
        w.pickers[1].crate_kg = w.box_kg
        pids.append(1)
    elif form == "partner":
        W.walker(w, 1, 4.8, [20.0], 100.0, 0.0)
        w.ground.append(W.crate(2, (3.2, 17.5)))
        pids.append(1)
    else:
        w.ground.append(W.crate(2, (4.8, 22.5)))
    asked, x_asked = (1, 4.8) if form == "opposite" else (0, 3.2)
    ask, stop, past = {"crate": (5, 20.92, 10), "partner": (8, 18.42, 20),
                       "opposite": (8, 18.42, 26)}[form]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 23.75 if form == "crate" else 24.5)
    for n in range(1, 501):
        traffic.begin_tick(w, 0.5)
        for pid in pids:
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        assert W.at(r.pos, 4.0, max(24.0 - 0.25 * n, 0.0)), (n, r.pos)
        if n <= past + 4:
            y = max(y0 - 0.395 * max(n - ask, 0), stop)
            if n > past:
                y = min(stop + 0.395 * (n - past), y0)
            assert w.pickers[asked].pos == pytest.approx((x_asked, y), abs=1e-6), (n, form)
        if form == "opposite" and n <= 64:
            assert W.at(p.pos, 3.2, 20.0), n
        if form == "partner":
            assert W.at(w.pickers[1].pos, 4.8, 20.0), n
        assert st.n_step_back == (1 if n > ask else 0), n
        assert (st.n_yield, st.n_forced) == (0, 0), n


def test_trunk_6_early_vehicle_enters_when_the_time_until_full_reaches_the_run_time() -> None:
    """仕組み 6: (h10)「相手が満杯になるまでの見込みが、入口から見込んだ場所の手前まで走る時間以下になった時に、
    入る」（土台の幅の場面。起点の指示 2026-12-23）。幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。相手は
    (3.2, 14) で摘んでいて、見込んだ場所も (3.2, 14)。台は入口 (4, 0)。道に、ほかの人・箱はいない。
    - 見込んだ場所の手前（受け渡しの距離 2.0 m = 横 0.8 + 縦 1.2）まで 14 − 1.2 = 12.8 m ÷ 0.5 = 25.6 s。
    - 満杯までの見込み = 箱の残り ÷ 摘む速さ。25.7 s（> 25.6）: まだ入らない（入口で 0.5 s 待ち、満杯を待った
      秒に数える）。25.5 s（≤ 25.6）: 入る → (4, 0.25)。
    （待つ所〈相手の後ろ 14 − 0.765 − 0.05 = 13.185 m。26.37 s〉までの時間で見る作りなら、25.7 s でも入って、
    外れる。）"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    W.place(w, 0, (3.2, 14.0))
    r.pos = (4.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 14.0)
    p.crate_kg = w.box_kg - W.RATE * 25.7
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.0) and r.wait_empty_s == 0.5
    p.crate_kg = w.box_kg - W.RATE * 25.5
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r.pos, 4.0, 0.25)


@pytest.mark.parametrize("standing", [False, True])
def test_trunk_6_early_vehicle_behind_its_partner_does_not_ask_until_the_time_until_full_is_near(
        standing: bool) -> None:
    """仕組み 6: (h10)「通路の中で、人のために通れない所があっても、着いた後に相手が満杯になる見込みの間は、
    まだ道を空けてもらわない（止まった秒は、満杯を待った秒に数える）。…摘み終えた側で、相手の後ろへ付いて行く
    動きは、すぐ頼む、に入れない（満杯の見込みが、相手の後ろまで詰める時間以下になったら、頼んでよい）」
    （起点の頼み 2026-12-23。頼む方が小さければ、その tick に頼む作りなら、外れる）。
    幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台は、通路 2 へ手前から入った (4, 2)。相手（人 0）は
    (3.2, 30) で、今の房（100 kg）を摘み続ける。箱の残りは 300 s 分。見込んだ場所も (3.2, 30)。台は、相手の
    摘み終えた側（手前）にいて、相手の後ろ 30 − 0.765 − 0.05 = 29.185 へ付いて行く。
    y = 10 の両面に、相手でない 2 人（間は通れない: 2.18 > 2.0）。standing でない組 = 2 人とも摘む（100 kg。
    待つと 5,142.9 s）。standing の組 = 2 人ともロボットを待って立つ（向かう台はいない = 待っても解けない）。
    - 台は 0.25 m ずつ進み、28 tick 目に 9.0 で止まる（次の 9.25 は、2 人の横の範囲 9.235〜 の中）。
    - 止まった所から、相手の後ろまで詰める時間 = (29.185 − 9.0) ÷ 0.5 = 40.37 s。満杯までの見込み（箱の残り ÷
      摘む速さ。人が先に動く）は、n tick 目に 300 − 0.5 n s。519 tick 目は 40.5 > 40.37、520 tick 目は
      40.0 ≤ 40.37 → 520 tick 目に頼む（詰める時間に、頼んだ時の台の遅れは足さない。文に無い。起点の答え）。
    期待: 520 tick 目までは、だれも歩かず（道を空けた 0 回）、台は 28 tick 目から 9.0 にいる。止まった秒は、
    人で待った秒でなく、満杯を待った秒に数える（29〜520 tick 目の 492 tick = 246.0 s 以上。人で待った秒 0）。
    521 tick 目に、頼まれた人 1（同じ式なので、番号の若い人）が 10.395 へ歩き出す（道を空けた 1 回）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 2.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 30.0))
    p.crate_kg = w.box_kg - 300.0 * W.RATE
    for pid, x in ((1, 3.2), (2, 4.8)):
        if standing:
            W.place(w, pid, (x, 10.0), kg=0.0, phase=P.WAITING)
            w.pickers[pid].crate_kg = w.box_kg
        else:
            W.walker(w, pid, x, [10.0], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    for n in range(1, 522):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        if n <= 520:
            assert W.at(r.pos, 4.0, min(2.0 + 0.25 * n, 9.0)), (n, r.pos)
            assert st.n_step_back == 0 and st.person_wait_s == 0.0, n
            assert W.at(w.pickers[1].pos, 3.2, 10.0) and W.at(w.pickers[2].pos, 4.8, 10.0), n
        if n == 520:
            assert 246.0 - 1e-6 <= r.wait_empty_s <= 260.0 + 1e-6, r.wait_empty_s
    assert W.stats(w).n_step_back == 1
    assert W.at(w.pickers[1].pos, 3.2, 10.395) and W.at(w.pickers[2].pos, 4.8, 10.0)


def test_trunk_5_early_vehicle_keeps_asking_when_the_time_until_full_grows() -> None:
    """仕組み 5・6: (h10)「もう頼んである時は、見込みが延びても、頼み続ける（(h5) の、頼んだら選び直さない）」
    （起点の頼み 2026-12-23。頼むかを毎 tick 条件から出し直す作りなら、頼みが消えて外れる）。
    上の test_trunk_6_early_vehicle_behind_its_partner_does_not_ask_until_the_time_until_full_is_near
    の、2 人とも摘む組の続き: 520 tick 目に頼む（満杯まで 40.0 ≤ 詰める時間 40.37 s）。
    - 522 tick 目の初めに、相手の箱の残りを 100 s 分に延ばす。その tick の満杯までの見込みは 99.5 s、詰める
      時間は (29.185 − 9.25) ÷ 0.5 = 39.87 s → 「頼んでよい」の条件は偽に戻る。それでも、頼み続ける。
    - 人 1 は、521〜524 tick 目に 11.58 へ歩く（残る人から 1.58 m 先。4 × 0.395）。台は、521 tick 目から
      0.25 m ずつ進み、止まらない（歩いている人 1 と、残った人 2 が、同時に横の範囲 ± 0.765 に入る所が無い:
      521 tick 目の 9.25 に人 1 は 10.395、524 tick 目の 10.0 に 11.58）。528 tick 目に 11.0（残った人 2 の横
      10.765 を通り過ぎる）。人 1 は、528 tick 目まで 11.58 にいて、529〜532 tick 目に 10.0 へ戻る（(p4) の
      戻る時。よけが起きない機体）。途中で戻らない。人 2 は動かない。
    - 道を空けた回数 1 のまま（頼み直さない）。人で待った秒 0。よけた 0 回。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 2.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 30.0))
    p.crate_kg = w.box_kg - 300.0 * W.RATE
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [10.0], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    a, b = w.pickers[1], w.pickers[2]
    for n in range(1, 533):
        if n == 522:
            p.crate_kg = w.box_kg - 100.0 * W.RATE
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if n <= 520:
            continue
        st = W.stats(w)
        assert W.at(r.pos, 4.0, 9.0 + 0.25 * (n - 520)), (n, r.pos)
        want = (min(10.0 + 0.395 * (n - 520), 11.58) if n <= 528
                else max(11.58 - 0.395 * (n - 528), 10.0))
        assert a.pos == pytest.approx((3.2, want), abs=1e-6), (n, a.pos)
        assert W.at(b.pos, 4.8, 10.0), n
        assert (st.n_step_back, st.n_yield, st.n_forced) == (1, 0, 0), n
        assert st.person_wait_s == 0.0, n


def test_trunk_6_early_vehicle_waits_on_the_headland_when_the_spot_is_on_the_headland() -> None:
    """仕組み 6: (h10)「相手がその通路にいない間は、入らずに、入口（枕地の上）で待つ」の、配車が見込んだ場所が
    枕地の上の時（71 の頼み 2026-12-23。early.py の、見込んだ場所が通路の中でない時の行）。幅 0.38 m・畝間
    2.0 m・1 台。台は拠点 (0, 0)。相手（人 0。満杯まで 300 s）は、奥の枕地 (40, 40) にいる（どの通路にもいない）。
    見込んだ場所は、手前の枕地の上 (6.0, 0.0)。
    - 台は、手前の枕地を 0.25 m ずつ走り、6.0 ÷ 0.25 = 24 tick 目に (6, 0) に着いて、そこで待つ。通路へは
      入らない（y は 0 のまま）。待った秒は、満杯を待った秒に数える（25〜60 tick 目の 36 tick = 18.0 s 以上。
      人で待った秒 0）。だれにも頼まない。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (40.0, 40.0))
    p.crate_kg = w.box_kg - 300.0 * W.RATE
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (6.0, 0.0)
    for n in range(1, 61):
        traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, min(0.25 * n, 6.0), 0.0), (n, r.pos)
    st = W.stats(w)
    assert 18.0 - 1e-6 <= r.wait_empty_s <= 30.0 + 1e-6, r.wait_empty_s
    assert (st.person_wait_s, st.n_step_back, st.n_forced) == (0.0, 0, 0)
    assert r.bin_count == 0


def test_trunk_6_vehicle_goes_to_a_full_partner_standing_on_the_headland() -> None:
    """仕組み 6: 満杯で待つ相手が、枕地の上にいる時（71 の頼み 2026-12-23。early.py の、寄る相手が通路の中で
    ない時の行。道を空けに枕地へ出た人が、戻り終える前に相手になった形）。幅 0.38 m・畝間 2.0 m・1 台。台は
    拠点 (0, 0)。相手（人 0）は、満杯の箱を持って、手前の枕地 (4.8, 0.0) でロボットを待つ。
    - (w4)「受け渡しの相手…へは、受け渡しの距離（2 m）の手前で止まる」（枕地の上でも同じ。起点の決め）:
      台は、手前の枕地を 0.25 m ずつ走り、11 tick 目に 2.75（相手まで 2.05 m）、12 tick 目に、相手まで 2.0 m
      の (2.8, 0) で止まる（3.0 へは入らない）。通路へは入らない（y は 0 のまま）。
    - 交換 10 s = 20 tick: 12〜31 tick 目は、人は交換の相で、台は (2.8, 0) から動かない。
    - だれにも頼まない。人で待った秒 0。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (4.8, 0.0), kg=0.0, phase=P.WAITING)
    p.crate_kg = w.box_kg
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (4.8, 0.0)
    for n in range(1, 32):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, min(0.25 * n, 2.8), 0.0), (n, r.pos)
        if n >= 12:
            assert p.phase == P.EXCHANGING, (n, p.phase)
        assert W.at(p.pos, 4.8, 0.0), (n, p.pos)
    st = W.stats(w)
    assert (st.person_wait_s, st.n_step_back, st.n_forced) == (0.0, 0, 0)


def test_trunk_1_vehicle_stops_at_the_handover_distance_in_the_aisle() -> None:
    """仕組み 1: (w4)「乗り物は通路の真ん中を走る。受け渡しの相手・回収する箱へは、受け渡しの距離（2 m）の
    手前で止まる（通路の中心の線の上）」。幅 0.38 m・畝間 2.0 m・1 台。台 (4, 20) は奥へ走る。満杯で待つ相手は
    (3.2, 30)。道にほかの人はいない。
    - 止まる所は、横 0.8 + 縦 1.2 = 2.0 m の (4, 28.8)。台は 0.25 m ずつ進み、35 tick 目に 28.75、36 tick 目に
      28.8 で止まる（29.0 へは入らない）。x は 4.0 のまま。
    - 交換 10 s = 20 tick: 36〜55 tick 目は、人は交換の相で、台は (4, 28.8) から動かない。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    W.enter(w, 0, (4.0, 20.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 30.0), kg=0.0, phase=P.WAITING)
    p.crate_kg = w.box_kg
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    for n in range(1, 56):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 4.0, min(20.0 + 0.25 * n, 28.8)), (n, r.pos)
        if n >= 36:
            assert p.phase == P.EXCHANGING, (n, p.phase)
        assert W.at(p.pos, 3.2, 30.0), (n, p.pos)


def test_trunk_7_person_already_beside_a_starting_vehicle_yields_once() -> None:
    """仕組み 7: (h3)「人が樹冠に寄れば取れるなら、通る。その組の人は、みなよける（1 台が横を通る間に 1 回…
    5 s・仮定値だけ手が止まる。止まるのは、摘む・歩く・自分で運ぶ相の人だけ）」。台が動き出す時に、もう横の
    範囲の中で先の側にいる人も、その組の人である（起点の頼み 2026-12-23。e2 が読みで見つけた形）。
    標準の機体（1.192 × 1.128 m。横の範囲 1.064）・畝間 2.5 m・1 台。台は (5, 5) にいて、奥へ走る（満杯で
    待つ相手は (3.95, 20)）。人 1 は (3.95, 5.5) で 100 kg の房を摘む（台の中心より 0.5 m 先 = 横の範囲の中）。
    - 幅: 寄らなければ 1.25 + 1.192 + 0.3 = 2.742 > 2.5、寄れば 0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5 → 通る・よける。
    - 台は 1 tick 目から 0.25 m ずつ進む（20 tick 目に 10.0）。止まらない。
    - よけた回数は、台が横を通り始める 1 tick 目に 1。その後も 1 のまま（1 台が通る間に 1 回。台が人の横の
      範囲を出るのは、6.564 を越える 7 tick 目）。
    - 手が止まるのは 5.0 s = 10 tick。人が先に動くので、1 tick 目は摘み（0.5 s）、2〜11 tick 目は止まり、
      12 tick 目から摘む。n tick 目の終わりに摘んだ秒 = 0.5 × (1 + max(0, n − 11))。「よける」の時間は、
      20 tick 目に 5.0 s。道は空けない（歩かない）。"""
    phys = W.phys_fix(1, W.STANDARD3)
    w = W.lane_world(phys, r=1)
    r, p, a = w.robots[0], w.pickers[0], w.pickers[1]
    W.enter(w, 0, (5.0, 5.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.95, 20.0), kg=0.0, phase=P.WAITING)
    p.crate_kg = w.box_kg
    W.walker(w, 1, 3.95, [5.5], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 20.0)
    for n in range(1, 21):
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        assert W.at(r.pos, 5.0, 5.0 + 0.25 * n), (n, r.pos)
        assert W.at(a.pos, 3.95, 5.5), (n, a.pos)
        assert (st.n_yield, st.n_step_back, st.n_forced) == (1, 0, 0), n
        picked_s = 0.5 * (1 + max(0, n - 11))
        assert a.pick_left == pytest.approx(100.0 - picked_s * W.RATE, abs=1e-9), (n, a.pick_left)
    assert a.phase_s.get(P.YIELD, 0.0) == pytest.approx(5.0, abs=1e-9)


def test_trunk_7_partner_just_served_does_not_yield_when_the_vehicle_leaves() -> None:
    """仕組み 7: (h1) 見ない相手 ③「受け渡した相手…から離れる向きに動く時の、その人」。受け渡した相手は、
    台が離れて行く時に、よけない（よけた 0 回）。向かう時も、道がその人の手前で終わるので見ない（①）。
    標準の機体（横の範囲 1.064）・畝間 2.5 m・1 台・積載 1 箱。台は (5, 2) から奥へ走る。満杯で待つ相手は
    (3.95, 10)（交換の後も、同じ所の房 100 kg を摘み続けて、動かない）。ほかの人はいない。
    - 止まる所は、横 1.05 + 縦 0.95 = 2.0 m の (5, 9.05)（(w4)）。7.05 ÷ 0.25 = 28.2 → 29 tick 目に着く。
      相手は、台の横の範囲の中（0.95 ≤ 1.064）にいる。
    - 交換 10 s の後、台は拠点へ戻る（相手から離れる向き）。110 tick 目までに、よけた回数は 0 のまま。
      相手の「よける」の時間も 0。"""
    phys = W.phys_fix(1, W.STANDARD3)
    w = W.lane_world(phys, r=1)
    r, p = w.robots[0], w.pickers[0]
    W.enter(w, 0, (5.0, 2.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.95, [10.0], 100.0, w.box_kg, phase=P.WAITING)
    p.pick_left = 100.0                           # 交換の後に摘む房（同じ所）
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 10.0)
    left = False
    for n in range(1, 111):
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if n <= 29:
            assert W.at(r.pos, 5.0, min(2.0 + 0.25 * n, 9.05)), (n, r.pos)
        left = left or (n > 29 and r.pos[1] < 9.05 - 1e-6)
        assert W.at(p.pos, 3.95, 10.0), (n, p.pos)
        assert W.stats(w).n_yield == 0, n
    assert left                                   # 台は、相手から離れた
    assert p.phase_s.get(P.YIELD, 0.0) == 0.0


def test_trunk_7_person_does_not_walk_past_a_vehicle_that_is_handing_over() -> None:
    """仕組み 7: (p1)「人は、通路の中の乗り物の横の範囲に、寄っても 0.5 m 取れない形では入らず、その手前で
    待つ（止まっている乗り物も同じ）」。形は、その所に実際にいる人・機体である。受け渡し中の相手も、そこに
    体が在るので、1 台の時も組に数える（**今のコードの形**。判断と采配の最適化の決め 2026-12-23。(p1) の
    終わりの句「この時は、その乗り物の見ない相手も数える」から「1 台の時は数えない」とも読めるので、朝に
    聞く一覧に載っている）。
    標準の機体（1.192 × 1.128 m。横の範囲 1.064）・畝間 2.5 m・1 台・積載 1 箱。台は (5, 2) から、満杯で待つ
    相手 (3.95, 10) へ。29 tick 目に (5, 9.05) で止まり（横 1.05 + 縦 0.95 = 2.0 m）、交換 10 s（〜48 tick 目）。
    相手は、台の横の範囲 7.986〜10.114 の中（左の面）。
    30 tick 目の初めに、人 1 を右の面 (6.05, 11.0) に置く。行き先は、台の向こうの房 (6.05, 6.0)。
    - 人 1 は 30・31 tick 目に 0.395 m ずつ歩いて 10.21。32 tick 目の 1 歩（9.815）は、台の横の範囲に入る。
      組は、相手（左）と人 1（右）: 0.9 + 1.192 + 0.9 = 2.992 > 2.5 → 入らない（相手を数えなければ
      0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5 で、入る）。
    - 32〜48 tick 目（交換の間）: 人 1 は、横の範囲の手前（10.114 以上・10.21 以下）にいる。"""
    phys = W.phys_fix(1, W.STANDARD3)
    w = W.lane_world(phys, r=1)
    r, p, a = w.robots[0], w.pickers[0], w.pickers[1]
    W.enter(w, 0, (5.0, 2.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.95, [10.0], 100.0, w.box_kg, phase=P.WAITING)
    p.pick_left = 100.0
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 10.0)
    for n in range(1, 49):
        if n == 30:
            W.walker(w, 1, 6.05, [6.0], 100.0, 0.0, phase=P.MOVING)
            a.pos = (6.05, 11.0)
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 5.0, min(2.0 + 0.25 * n, 9.05)), (n, r.pos)
        assert W.at(p.pos, 3.95, 10.0), (n, p.pos)
        if n in (30, 31):
            assert W.at(a.pos, 6.05, 11.0 - 0.395 * (n - 29)), (n, a.pos)
        if n >= 32:
            assert a.pos[0] == pytest.approx(6.05), (n, a.pos)
            assert 10.114 - 1e-6 <= a.pos[1] <= 10.21 + 1e-6, (n, a.pos)


def test_trunk_7_person_is_not_counted_as_yielding_while_the_vehicle_is_stopped_short() -> None:
    """仕組み 7: (h3)「人が樹冠に寄れば取れるなら、通る。その組の人は、みなよける（1 台が横を通る間に 1 回）」
    と、(h5)「通路の中では、この tick に進む範囲の横に通れない組がいる間、その場で止まる」。通れない組の手前で
    止まっている台は、手前の人の横をまだ通っていないので、その人は、よけない（回数 0・手は止まらない）。
    （手順 4 の読みで出た形。2e の答え 2026-12-23: 1 tick の進む範囲に、寄れば通れる 1 人の横の始まりと、
    通れない組の横の始まりの両方が入ると、止まっている間、毎 tick よけた数が増える。）
    標準の機体（横の範囲 1.064）・畝間 2.5 m・1 台。台は通路の中 (5, 2) から、奥の相手 (3.95, 30) へ。
    左の面 (3.95, 9.85) に人 1（最後の 1 房に 19.75 s 分・次の房は無い）、右の面 (6.05, 9.95) に人 2（100 kg）。
    - 横の範囲の始まり: 人 1 は 9.85 − 1.064 = 8.786、人 2 は 9.95 − 1.064 = 8.886。台は 27 tick 目に 8.75。
      28 tick 目の進む範囲（8.75〜9.0）に、両方が入る。8.786 からは人 1 だけ（寄れば 0.9 + 1.192 + 0.3 =
      2.392 ≤ 2.5）、8.886 からは 2 人の組（0.9 + 1.192 + 0.9 = 2.992 > 2.5。通れない）。
    - 待つ = (19.75 − 0.5) − 着くまで (8.786 − 2) ÷ 0.5 = 13.572 = 5.678 s ＜ 頼む 10.770 s（req02_03 の式）
      → 待つ。台は 8.75 で止まる（28 tick 目から。人で待った秒 0.5 × (n − 27)・1 回）。
    - 28〜39 tick 目（人 1 が摘み終える 19.75 s = 40 tick 目の前）: 台は 8.75（人 1 の横の範囲の外）。よけた
      回数 0。人 1 は摘み続ける: n tick 目の終わりの残り = (19.75 − 0.5 n) × RATE。だれにも頼まない。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, r=1)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    W.enter(w, 0, (5.0, 2.0))
    W.place(w, 0, (3.95, 30.0))
    W.walker(w, 1, 3.95, [9.85], 19.75 * W.RATE, 0.0)
    W.walker(w, 2, 6.05, [9.95], 100.0, 0.0)
    for n in range(1, 40):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        assert W.at(r.pos, 5.0, 2.0 + 0.25 * min(n, 27)), (n, r.pos)
        assert W.at(a.pos, 3.95, 9.85) and W.at(b.pos, 6.05, 9.95), n
        assert (st.n_yield, st.n_step_back, st.n_forced) == (0, 0, 0), n
        assert a.pick_left == pytest.approx((19.75 - 0.5 * n) * W.RATE, abs=1e-9), (n, a.pick_left)
        assert st.person_wait_s == pytest.approx(0.5 * max(n - 27, 0)), n
        assert st.n_person_waits == (1 if n >= 28 else 0), n
    assert a.phase_s.get(P.YIELD, 0.0) == 0.0


def test_trunk_6_standing_person_who_made_way_waits_until_the_vehicle_is_past_itself() -> None:
    """仕組み 7: (p4)「ロボットを待って立っている人は、よける時間が無いので、乗り物が自分の横を通り過ぎるまで
    （乗り物の後ろになり、通路に沿った差が横の範囲を超えるまで）、着いた所で待ってから戻る（その秒は、ロボット
    を待つ時間に数える）」（起点の答え 2026-12-23。読み手 B と 66: 見る行が無い）。
    _trunk_asks と同じ形（幅 0.38 m・畝間 2.0 m・1 台。台 (4, 2) → 相手 (3.2, 30)）で、y = 10 の 2 人を、
    ロボットを待って立つ人（満杯の箱を持つ）にする。待っても解けない（(h9) ①）ので、頼む。
    - 24 tick 目に、番号の若い人 1 に頼み、人 1 は 25〜28 tick 目に 11.58 へ歩く（_trunk_asks と同じ）。
    - 台は止まらない。人 1 は、台が自分の横を通り過ぎる（中心が 11.58 + 0.765 = 12.345 を越える）42 tick 目
      （12.5）まで 11.58 で待ち、43〜46 tick 目に 10.0 へ戻る（よけの起きる人の「残った人の横を過ぎたら戻る」
      37 tick 目ではない）。人 2 は動かない。道を空けた 1 回。台で待った秒 0。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20")
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    W.enter(w, 0, (4.0, 2.0))
    W.place(w, 0, (3.2, 30.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.place(w, pid, (x, 10.0), kg=0.0, phase=P.WAITING)
        w.pickers[pid].crate_kg = w.box_kg
    for n in range(1, 51):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        assert W.at(r.pos, 4.0, 2.0 + 0.25 * n), n
        want = (min(10.0 + 0.395 * max(n - 24, 0), 11.58) if n <= 42
                else max(11.58 - 0.395 * (n - 42), 10.0))
        assert a.pos == pytest.approx((3.2, want), abs=1e-6), (n, a.pos)
        assert W.at(b.pos, 4.8, 10.0), n
        assert st.n_step_back == (1 if n >= 25 else 0), n
        assert (st.n_forced, st.person_wait_s) == (0, 0.0), n


def _pair_behind(n_ticks: int, held: bool) -> "tuple[World, Monitor]":
    """後ろだけの組の世界を n_ticks 進める。幅 0.38 m・畝間 2.0 m（向かい合う 2 人の間だけ通れない機体）・
    1 台。台 (4, 20) は奥へ走る。満杯で待つ相手は (3.2, 30)。(3.2, 19.9) と (4.8, 19.9) に、摘む 2 人
    （中心より 0.1 m 後ろ。横の範囲 0.765 の中）。先には、だれもいない。
    held: 1 tick 目は、台を動かさない（人だけ進める。台は止まっていて、2 tick 目に動き出す）。held でない時は、
    W.enter が台を入口から走らせて置いた続きで、1 tick 目から動き続ける。
    動き（**今の形。要件の文に無い**。朝に聞く一覧）: 台は 1 tick に 0.25 m ずつ進む。2 人は動かない。"""
    from tests.monitor15 import Monitor, rules_from

    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    W.enter(w, 0, (4.0, 20.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 30.0), kg=0.0, phase=P.WAITING)
    p.crate_kg = w.box_kg
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [19.9], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    mon = Monitor(rules_from(w, phys))
    mon(w, 0.0)                                  # 動く前の位置を覚えさせる（1 tick 目の動きから見る）
    lag = 1 if held else 0
    for n in range(1, n_ticks + 1):
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):        # 全員を進める（見張り V7: 相の時間の和 = 経過時間）
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        if n > lag:
            agents.step_robot(w, 0, phys, 0.5)
        mon(w, n * 0.5)
        assert W.at(r.pos, 4.0, 20.0 + 0.25 * (n - lag)), (n, r.pos)
        assert W.at(w.pickers[1].pos, 3.2, 19.9) and W.at(w.pickers[2].pos, 4.8, 19.9), n
    return w, mon


def test_trunk_4_pair_wholly_behind_the_centre_is_not_looked_at() -> None:
    """仕組み 4: 後ろだけの組は見ない（**動きは今の形。要件の文に無い**。起点の決め 2026-12-23。食い違いは、
    朝に聞く事）。文で決まらない訳: (h6) 頼む相手は、機体の中心より先の人だけ。見込みで数える相手は、中心より
    手前でまだ台の横にいる人も含む → 左右の面の 2 人が、どちらも中心より少し後ろにいて、先にだれもいない時、
    通れない組が在るのに、頼む相手がいない。今のコードは、この組を見ない（待たない・頼まない）。
    見るのは動きだけ: 台が 1 tick に 0.25 m ずつ進む（10 tick 目に 22.5）・2 人は動かない・道を空けた 0 回・
    人で待った秒 0。"""
    w, _ = _pair_behind(10, False)
    st = W.stats(w)
    assert (st.n_step_back, st.person_wait_s) == (0, 0.0)


@pytest.mark.parametrize("held", [True, False])
def test_trunk_4_pair_wholly_behind_the_centre_is_recorded_as_passed_without_room(
        held: bool) -> None:
    """数え方 (m2): 上と同じ世界の、記録の数（**動きは今の形〈要件の文に無い〉。記録は (h1)(h9)(m2) と §6.3
    の V1・V1b の文のとおり。食い違いは、朝に聞く事**。起点の決め 2026-12-23: 動きも記録も、そろえない）。
    手で数える: (m2)「0.5 m 取れずに横を通った人・箱の数…通る 1 回につき、人・箱 1 つを 1 と数える（tick
    ごとではない）…台が、動き出す時に、もう横の範囲の中にいた人から、離れる向きに動いた分は、破れに数えない
    …組の相手が、全部その人の時は、n_forced でなく、別の欄に数える」。(w5) 横の範囲 0.765: 2 人（19.9）は、
    台が 20.0（0.1 m）・20.25（0.35）・20.5（0.6）の間、横の範囲の中で、20.75（0.85）で外れる。2 人が寄っても
    0.9 + 0.38 + 0.9 = 2.18 > 2.0 で、0.5 m は取れない → 通った 1 回 × 2 人 = 2。箱は 0。
    - [held]: 台は 1 tick 目に止まっていて、2 tick 目に動き出す（§6.3 V1b「前の tick に台の位置が変わらず、
      この tick に変わった tick」）。その tick の初めの 20.0 で、2 人はもう横の範囲の中（0.1 m）にいて、台は
      2 人から離れる向き（奥）に動き、通り越していない → 2 人とも「除く人」。2 人が範囲を出る 4 tick 目
      （20.75）まで、台は止まらない → 覚えは続く。見張り: 2 tick 目（20.25）と
      3 tick 目（20.5）× 2 人 = V1b 4・V1 0（§6.3 の道具のテストの数と同じ）。
    - [moving]: 台は W.enter の続きで止まらずに進み続ける（動き出しの tick が無い）→ 除く人は無く、
      見張りは、1 tick 目より前の台の動きを知らないので、V1 と V1b の分けは見ず、
      V1 + V1b = 1 tick 目（20.25）・2 tick 目（20.5）× 2 人 = 4 だけ見る。
    n_forced は、離れる向きの分も入った全部の数（27 列のまま。ユーザー判断 2026-12-22。内訳は見張りの出力
    だけ。判断と采配の最適化の決め 2026-12-23）→ どちらの組も n_forced 2。V1h（受け渡した相手へ寄る向き）は 0。"""
    w, mon = _pair_behind(11 if held else 10, held)
    st = W.stats(w)
    c = mon.count
    rec = (st.n_forced, st.n_forced_crate, c.get("V1h", 0))
    assert rec == (2, 0, 0), (rec, mon.viol)
    if held:
        assert (c.get("V1", 0), c.get("V1b", 0)) == (0, 4), mon.viol
    else:
        assert c.get("V1", 0) + c.get("V1b", 0) == 4, mon.viol


@pytest.mark.parametrize("t_left", [15.0, 50.0])
def test_trunk_3_vehicle_enters_at_once_when_the_pair_clears_before_it_arrives(
        t_left: float) -> None:
    """仕組み 3・4: (h5)「待つ」で台が失う時間 = max(0, 通れるようになるまでの見込み − 今の所から組の横の範囲
    の始まりまで走る時間)。組に着く頃には通れるなら、入口で待たずに入る（毎 tick、見込み ≤ 走る時間なら入る。
    ユーザーの答え 2026-12-23 朝）。
    幅 0.38 m・畝間 2.0 m・1 台。台は拠点 (0, 0)。相手は (3.2, 36)（止まる所 (4, 34.8)）。y = 30 の両面に、
    向かい合って摘む 2 人。2 人とも、最後の 1 房に t_left 秒分を残し、次の房は無い。
    - 横の範囲の始まり 30 − 0.765 = 29.235 まで、拠点から (4 + 29.235) ÷ 0.5 = 66.47 s。通れるようになるまで
      t_left − 0.5（人が先に動く）= 14.5・49.5 s。待つ = max(0, 14.5 − 66.47) = 0・max(0, 49.5 − 66.47) = 0。
      走っている間、見込みも走る時間も 1 tick に 0.5 s ずつ減るので、差は変わらない。
    - 待つ 0 ＜ 頼む 8.06 s。手前から 77.6 s ＜ 奥から 93.6 s。→ 手前から、待つ（失う 0）で、入口で止まらない:
      16 tick で入口 (4, 0)、その後は n tick 目に y = 0.25 × (n − 16)。156 tick 目に 34.8 に着く。道を空けた
      0 回・人で待った秒 0・遠回り 0 回。2 人の位置は、摘んでいる間（2 × t_left tick 目まで）だけ見る。
    - 15 s の組は、前の測り方（入口まで 8 s を引く: 14.5 − 8 = 6.5 s ＜ 頼む 8.06 s）なら、入口で 13 tick
      待つ形で、ここで違いが出る。50 s の組は、どちらの測り方でも動きは同じ。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    W.place(w, 0, (3.2, 36.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [30.0], t_left * W.RATE, 0.0)
    done = round(2 * t_left)
    arrived = 0
    for n in range(1, 157):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = arrived or n
        st = W.stats(w)
        want = (0.25 * n, 0.0) if n <= 16 else (4.0, min(0.25 * (n - 16), 34.8))
        assert W.at(r.pos, *want), (n, r.pos)
        for pid, x in ((1, 3.2), (2, 4.8)):
            if n <= done:                             # 摘み終えた後は、次の仕事へ歩く（見ない）
                assert W.at(w.pickers[pid].pos, x, 30.0), (n, pid)
            if n < done:
                assert w.pickers[pid].phase is P.PICKING, (n, pid)
        assert (st.n_step_back, st.n_detour, st.n_forced) == (0, 0, 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n
    assert arrived == 156


@pytest.mark.parametrize("form", ["entrance", "walk2"])
def test_trunk_6_vehicle_does_not_ask_people_walking_ahead_of_it(form: str) -> None:
    """仕組み 3・6: 台より先を、台と同じ向きへ歩いている人は、歩いている間の位置では組に数えず、歩いて行く先の
    房の所にいる人として数える。歩いて行く先が範囲の外で、歩く間に台が追いつかないなら、組に数えない（ユーザー
    の答え 2026-12-23 朝「先を、台と同じ向きへ歩いて行く人に…台が追いつかない見込みなら、頼まない」。当て方は
    判断と采配の最適化の決め）。世界の側（幅の式・見張り V1）は変えない: 近づけば、通れない所で止まる。
    幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。相手は (3.2, 36)（止まる所 34.8）。y = 30 の両面に、向かい
    合って摘む 2 人（最後の 1 房。次の房は無く、手伝いの板あり = 摘み終えると、次の所へ歩く。2e の回しでは、
    2 人とも台と同じ向き〈奥〉へ 0.79 m/s で歩き、行き先は台の道の範囲〈〜 34.8 + 0.765〉の外）。1 tick の
    中の順は、前の土台の順（人が先 → 台）。
    - [entrance]（元の置き方）: 台は拠点 (0, 0)、残り 70 s。入口の決まり（上の場面と同じ式）で、16 tick 目に
      入口、17〜23 tick 目に入口で待ち（3.5 s）、24 tick 目から y = 0.25 × (n − 23)。139 tick 目に 29.0
      （n tick 目の見込み 70 − 0.5 n、拠点からの走る時間 66.47 − 0.5 (n − 1) で、差 3.03 s ＞ 0 → 待つ。
      失う 3.03 ＜ 頼む 8.06、手前 80.63 ＜ 奥 93.6。入口から範囲の始まりまで 58.47 s で、70 − 0.5 n ≤ 58.47
      になる n = 24 に入る）。
      140 tick 目: 人が先に最後の 0.5 s を摘み終えるが、まだ (x, 30) にいる。台の次の 29.25 は 2 人の横の範囲
      （29.235〜）に入り、2 人とも寄っても 2.18 > 2.0 → 世界の側で 29.0 に止まる（0.5 s・2 回目）。
      141 tick 目: 2 人は 30.395（台が 29.25 に進んでも、横の範囲 〜30.015 の外）。2 人は先の範囲の外へ
      歩いて行き、台（0.5 m/s）は追いつかない → 組に数えない → 頼まない。台は y = 29.0 + 0.25 × (n − 140)、
      164 tick 目に 34.8。人で待った 4.0 s・2 回。
    - [walk2]: 台は通路の中 (4, 27.75)、残り 3.5 s。5 tick 目に 29.0。6 tick 目: 人が先に 0.5 s 摘んで残り
      0.5 s。待つ = 0.5 − 範囲の始まりまで (29.235 − 29.0) ÷ 0.5 = 0.47 → 0.03 s ＞ 0 ＜ 頼む → 29.0 で待つ。
      7 tick 目: 人が摘み終えるが (x, 30) にいる → 世界の側で 29.0 に止まる。8 tick 目: 2 人は 30.395 → 頼まず
      に進む: y = 29.0 + 0.25 × (n − 7)、31 tick 目に 34.8。人で待った 1.0 s・1 回（6〜7 tick 目の続けての待ち）。
    どちらも: 摘み終えた次の tick から 10 tick、2 人は y = 30 + 0.395 × (歩いた tick 数) で奥へ歩く（同じ x）。
    頼み 0（どの tick も、台の頼みは空）・道を空けた 0 回・遠回り 0 回・n_forced 0。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    entrance = form == "entrance"
    if not entrance:
        W.enter(w, 0, (4.0, 27.75))
    W.place(w, 0, (3.2, 36.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [30.0], (70.0 if entrance else 3.5) * W.RATE, 0.0)
    done, last = (140, 164) if entrance else (7, 31)
    tr = w.traffic
    assert tr is not None
    arrived = 0
    for n in range(1, last + 1):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = arrived or n
        st = W.stats(w)
        if n >= done:
            want = (4.0, min(29.0 + 0.25 * (n - done), 34.8))
        elif not entrance:
            want = (4.0, min(27.75 + 0.25 * n, 29.0))
        else:
            want = (0.25 * n, 0.0) if n <= 16 else (4.0, 0.25 * max(n - 23, 0))
        assert W.at(r.pos, *want), (n, r.pos)
        for pid, x in ((1, 3.2), (2, 4.8)):
            if n <= done + 10:
                y = 30.0 + 0.395 * max(n - done, 0)
                assert w.pickers[pid].pos == pytest.approx((x, y), abs=1e-6), (n, pid)
        assert not tr.asking.get(0), (n, tr.asking.get(0))
        assert (st.n_step_back, st.n_detour, st.n_forced) == (0, 0, 0), n
        if entrance:
            waited = 0.5 * min(max(n - 16, 0), 7) + (0.5 if n >= done else 0.0)
            waits = 2 if n >= done else 1 if n >= 17 else 0
        else:
            waited, waits = 0.5 * min(max(n - 5, 0), 2), (1 if n >= 6 else 0)
        assert st.person_wait_s == pytest.approx(waited), (n, st.person_wait_s)
        assert st.n_person_waits == waits, n
    assert arrived == last


def _walker_way(form: int, n: int) -> float:
    """test_trunk_6_person_walking_to_a_bunch_is_asked_once_by_the_same_vehicle の人 1 の、
    n tick 目の終わりの y。"""
    if form == 1:                    # 8 tick 目に房 20 に着いて頼まれ、9〜12 に 21.58、13〜20 待つ、21〜24 に戻る
        pts = (17.0, 0, 8, 12, 20)
    else:                            # 3 tick 目（19.235）に頼まれ、4〜9 に 21.58、10〜15 待つ、16〜19 に戻る
        pts = (18.05, 3, 3, 9, 15)
    y0, asked, start, there, past = pts
    if n <= start:
        return min(y0 + 0.395 * n, 20.0) if form == 1 else y0 + 0.395 * n
    if n <= there:
        y_ask = 20.0 if form == 1 else y0 + 0.395 * asked
        return min(y_ask + 0.395 * (n - start), 21.58)
    if n <= past:
        return 21.58
    return max(21.58 - 0.395 * (n - past), 20.0)


@pytest.mark.parametrize("form", [1, 2])
def test_trunk_6_person_walking_to_a_bunch_is_asked_once_by_the_same_vehicle(form: int) -> None:
    """仕組み 7・6: (p4)「戻る時」の終わり「歩いて行く先のある人は、戻らずに、そこへ向かう。ただし、そこへ歩くと、
    頼んだ乗り物の行く手を通れなくする間は、元へ戻る人と同じに、着いた所で待つ…回数は、行く先へ着くまで…同じ
    乗り物のためには 1 回」（判断と采配の決め 2026-12-23。2e が見つけた「同じ人に 3〜4 回 頼む形」）と、
    (h9) の終わり（先を同じ向きへ歩く人は、歩いて行く先の房の所にいる人として数える。答え 9）。
    置き方は 2e の 2 つ: 幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台は通路 2 の中を奥へ、満杯で待つ相手
    (3.2, 36) の受け渡しの距離 34.8 まで（止まらなければ [1] 76・[2] 71 tick 目に着く）。人 1 は左の面を、房
    y = 20（30 s 分）へ 0.79 m/s で歩く途中。人 2 は (4.8, 20) で摘む（600 s 分）。人が先に動く。
    - 台は、人 1 を、行き先の房 20 にいる人として見る（台の横の範囲の先の端は、人 1 に届かない: 人 1 の方が先で
      速い）。房 20 に人 1 と人 2 の通れない組（2.18 > 2.0）。待つ = 人 1 が 30 s 摘み終えるまで − 横の範囲の始まり
      19.235 まで（[1] 6.47 s）で 20 s 以上 ＞ 頼む 8.06 s → 頼む。頼む tick = 始まり 19.235 まで 1.5 m 以下になる、
      初めの y が 17.75 の tick（[1] 8・[2] 3）。
    - [1]: 人 1 は 8 tick 目に房 20 に着いて摘み始める（17 + 0.395 × 7 = 19.765 → 20）。頼む時、2 人とも房 20 で
      摘む人 → 失う時間は同じ（8.06 s）→ 番号の若い人 1。人 1 は 9〜12 tick 目に 21.58（人 2 から 1.58 m 先）へ。
    - [2]: 頼む時、人 1 は 19.235 を歩いている（房 20 へ、あと 0.765 m）。見込みは、(h9) のとおり、行く先の房 20 にいる
      人として数える（空ける歩きも 20 から。着いた後は摘む人なので、元へ戻る人。一覧 99）→ 2 人とも 2.0 + 4.06 + 2.0 =
      8.06 s・同じ y 20 → 番号の若い人 1。実際に歩くのは 19.235 から 2.345 m: 4〜9 tick 目に 21.58 へ
      （19.235 + 0.395 × 5 = 21.21、9 tick 目に 21.58）。歩く間、2 人と同時に並ぶ所は、人 1 の y − 0.765 から先。8 tick 目で
      21.21 − 0.765 = 20.445、台は 19.25 なので、届かず、止まらない。
    - 21.58 に着くと、組は無くなり頼みは終わる。人 1 の行く先（房 20）へ戻ると、人 2 と組になって台の行く手を
      通れなくするので、台が人 2 の横を過ぎる（中心が 20.765 を越える = 21.0。[1] 20・[2] 15 tick 目）まで 21.58 で
      待ち、次の tick から 0.395 m ずつ房 20 へ戻る（戻る間、台の横には人 1 だけ = 通れる）。房 20 で摘む。
    期待: 道を空けた回数は、頼まれて歩き始めた tick から 1（それ以上増えない）。台は止まらない（人で待った 0 s）。
    人 2 は動かない。よけた 0 回・n_forced 0。"""
    y_car, y_man, ask, last = (16.0, 17.0, 8, 76) if form == 1 else (17.25, 18.05, 3, 71)
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, a = w.robots[0], w.pickers[1]
    W.enter(w, 0, (4.0, y_car))
    W.place(w, 0, (3.2, 36.0), phase=P.WAITING)
    W.walker(w, 1, 3.2, [20.0], 30.0 * W.RATE, 0.0, phase=P.MOVING)
    a.pos = (3.2, y_man)
    W.place(w, 2, (4.8, 20.0), 600.0 * W.RATE)
    arrived = 0
    for n in range(1, last + 1):
        if W.tick_with(w, phys, [1, 2], n):
            arrived = arrived or n
        st = W.stats(w)
        assert W.at(r.pos, 4.0, min(y_car + 0.25 * n, 34.8)), (n, r.pos)
        assert a.pos == pytest.approx((3.2, _walker_way(form, n)), abs=1e-6), (n, a.pos)
        assert W.at(w.pickers[2].pos, 4.8, 20.0), n
        assert st.n_step_back == (1 if n > ask else 0), (n, st.n_step_back)
        assert (st.person_wait_s, st.n_yield, st.n_forced) == (0.0, 0, 0), n
    assert arrived == last


@pytest.mark.parametrize("nxt_y, dest_y, back, expect", [(21.975, 30.0, False, []),
                                                       (21.975, 30.0, True, []),
                                                       (21.185, 20.0, True, [0])])
def test_trunk_7_person_whose_next_walk_leaves_the_way_open_is_not_held(
        nxt_y: float, dest_y: float, back: bool, expect: list[int]) -> None:
    """仕組み 7: (p4)「戻る時」の【改め】（判断と采配の最適化 2026-12-23。R/wait_until_past.md）: 着いた人は、
    次に歩く所（元の所か、行く先）へ歩くと、頼んだ乗り物の行く手を通れなくする（残った人・箱と通れない組になる）
    間は、着いた所で待つ。通れなくしないなら、すぐ歩く。場面 ⑤（行く先が台の行く手から離れる向きの人）は、
    台（0.5 m/s）が歩く人（0.79 m/s。箱を運ぶ速さも 0.79 × 1.0）に追いつかないので組めず、決めのとおり、
    待たせる台を返す所（core.cut_hit）の単体で見る。
    幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台 0 は通路 2 の (4, 16) で、行く手は 16〜34.8（満杯で待つ相手
    (3.2, 36) の受け渡しの距離まで）。人 2 は (4.8, 20) で摘む。人 1 は、道を空けて (3.2, 21.58) に着いた。
    - 奥の行く先 (3.2, 30) へ 1 歩 21.975: 人 2 から 1.975 m ＞ 1.53 → 組にならない → 待たせない（[]）。戻る歩き
      として呼んでも同じ（[]）。
    - 房 (3.2, 20) へ戻る 1 歩 21.185: 人 2 から 1.185 m ≤ 1.53 → 組（0.9 + 0.38 + 0.9 = 2.18 > 2.0）。組が
      通れない台の中心は 20.42〜20.765 で、行く手の中 → 待たせる（[0]）。21.58 では 1.58 m ＞ 1.53（組でない）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    tr = w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 16.0))
    W.place(w, 0, (3.2, 36.0), phase=P.WAITING)
    W.place(w, 1, (3.2, 21.58))
    W.place(w, 2, (4.8, 20.0), 600.0 * W.RATE)
    traffic.begin_tick(w, 0.5)
    k = core.key_of(tr.rules, w.lane_pitch, (4.0, 16.0))
    assert k is not None and tr.at.get(0) == k
    tr.path[0] = core.Ahead(k=k, y_end=34.8, ends_inside=True, task_s=10.0, tick=tr.tick)
    got = core.cut_hit(w, tr, 1, (3.2, 21.58), (3.2, nxt_y), (3.2, dest_y), back=back)
    assert got == expect


def test_trunk_7_person_asked_at_the_entrance_walks_on_without_stopping() -> None:
    """仕組み 7・5: (p4)「渡された行く先へ、止まらずに歩き」と (h5)「頼んだら選び直さない」: 入口で頼んだ人への
    頼みは、台が通路へ入る tick にも切れない（2e が見つけた形。1 台でも起きる。判断と采配の決め 2026-12-23）。
    置き方は 2e の物: 幅 1.32 m（横の範囲 1.5115。人 1 人の横も通れない）・畝間 2.5 m（通路 2 の中心 x = 5.0）・
    10 kg の箱・1 台。台は手前の枕地 (3, 0) から、箱 (3.95, 2.01) を取りに行く。人 1 は左の面 (3.95, 1.71) で摘む
    （600 s 分）。
    - 止まる所: 箱の手前 2.0 m（通路の中心を走る道: 1.05 + |y − 2.01| ≤ 2.0）→ (5, 1.06)。道は枕地 2 m + 1.06 m。
    - 人 1 は、行き先までの道（中心より先、道の終わり 1.06 + 横の範囲まで）にいる → 頼む。歩く先（(h6)。通路の
      中で用を済ませる道）= 止まる所から横の範囲 + 0.05 m 先 = 1.06 + 1.5115 + 0.05 = 2.6215（奥へ 0.9115 m）。
    - 頼む時（(h6)。この機体）: 人の横の範囲の始まり 1.71 − 1.5115 = 0.1985 に着く 1.0 s（0.5 m）前。初めの位置
      (4.5, 0) は 0.6985 m（1.397 s）、(4.75, 0) は 0.4485 m（0.897 s）→ 8 tick 目に頼む。
    - 人が先に動く: 9・10・11 tick 目に 2.105・2.5・2.6215（止まらずに 0.395 m ずつ）。台は 8 tick 目に (5, 0)、
      9〜12 tick 目に y = 0.25 (n − 8)、13 tick 目に 1.06（人との差は、どの tick も 1.5115 より大きい: 1.855・
      2.0・1.8715・1.6215・1.5615）→ 台は止まらない。
    期待: 頼みは、人が歩いている 8〜10 tick 目のどの tick にも人 1 を含む（切れない。着く 11 tick 目は見ない）。道を空けた回数は 9 tick 目から 1。人 1 は
    11〜13 tick 目に 2.6215 にいる（台が積み終えるまで待つ）。"""
    phys = W.phys_real("w132", "kg10")
    w = W.lane_world(phys, "vsp_r25", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 1, 3.95, [1.71], 600.0 * W.RATE, 0.0)
    w.ground.append(W.crate(0, (3.95, 2.01)))
    r.serving, r.phase, r.target, r.pos = None, R.TO_PICKUP, w.ground[0], (3.0, 0.0)
    a = w.pickers[1]
    for n in range(1, 14):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        if n <= 8:
            assert W.at(r.pos, 3.0 + 0.25 * n, 0.0), (n, r.pos)
        else:
            assert W.at(r.pos, 5.0, min(0.25 * (n - 8), 1.06)), (n, r.pos)
        y = min(1.71 + 0.395 * max(n - 8, 0), 2.6215)
        assert a.pos == pytest.approx((3.95, y), abs=1e-6), (n, a.pos)
        if 8 <= n <= 10:
            assert 1 in tr.asking.get(0, {}), (n, tr.asking.get(0))
        assert st.n_step_back == (1 if n >= 9 else 0), (n, st.n_step_back)
        assert (st.person_wait_s, st.n_forced) == (0.0, 0), n


def test_trunk_7_vehicle_on_the_headland_asks_in_time_for_the_pair_at_the_entrance() -> None:
    """仕組み 7: (h6)「いつ頼むか」の、向かい合う 2 人の 1 人に頼む時（乗り物が横の範囲に着くまでの時間 ≤ 歩く時間
    + 1.0 秒 になった時）は、台がまだ枕地を走っている間にも当たる（判断と采配の決め 2026-12-23。R/reask.md。
    2e の答え: 0.60 m でも起きる）。置き方は 2e の物: 幅 0.60 m（横の範囲 0.945）・畝間 2.0 m・20 kg の箱・1 台。
    台は手前の枕地 (1.5, 0) から、通路 2 の奥で満杯で待つ相手 (3.2, 12) へ。人 1 (3.2, 0.9)・人 2 (4.8, 0.9) が
    摘む（600 s 分）。
    - 2 人は通れない組（0.9 + 0.60 + 0.9 = 2.4 > 2.0）。組が通れない台の中心は 0.9 ± 0.945 = −0.045〜1.845 で、
      入口 (4, 0) から、もう組の横。→ 横の範囲に着く = 入口に着く。枕地の道 2.5 m。
    - だれに: 2 人は同じ条件 → 番号の若い人 1。歩く先: 進む向き（奥）へ、人 2 から横の範囲 × 2 + 0.05 = 1.94 m 先の
      2.84（1.94 ÷ 0.79 = 2.456 s。5 tick: 1.295・1.69・2.085・2.48・2.84）。
    - いつ: 入口まで ≤ (2.456 + 1.0) × 0.5 = 1.728 m。初めの x 2.25 は 1.75 m（まだ）、2.5 は 1.5 m → 5 tick 目に頼む。
    - 人が先に動く: 人 1 は 6〜10 tick 目に歩いて 2.84 に着く。台は 10 tick 目の終わりに (4, 0)（その時、横には人 2
      だけ = 通れる）、11 tick 目から (4, 0.25 (n − 10))。人 1 と人 2 の差 1.94 ＞ 2 × 0.945 なので、組は無い。
    期待: 台は止まらない（人で待った 0 s）。頼みは 5〜9 tick 目に人 1 を含み（10 tick 目に 2.84 に着くと、道に
    通れない組が無くなり、頼みは終わる。(p4)「戻る時」）、人 2 には頼まない。道を空けた回数は
    6 tick 目から 1。人 1 は 10〜12 tick 目に 2.84 にいる（戻るのは、台が組の範囲 1.845 を過ぎた後）。人 2 は動かない。"""
    phys = W.phys_real("w060", "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 12.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    W.walker(w, 1, 3.2, [0.9], 600.0 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [0.9], 600.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal, r.pos = 0, R.TO_PICKUP, (3.2, 12.0), (1.5, 0.0)
    a, b = w.pickers[1], w.pickers[2]
    for n in range(1, 13):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        if n <= 10:
            assert W.at(r.pos, 1.5 + 0.25 * n, 0.0), (n, r.pos)
        else:
            assert W.at(r.pos, 4.0, 0.25 * (n - 10)), (n, r.pos)
        y = min(0.9 + 0.395 * max(n - 5, 0), 2.84)
        assert a.pos == pytest.approx((3.2, y), abs=1e-6), (n, a.pos)
        assert W.at(b.pos, 4.8, 0.9), (n, b.pos)
        asks = tr.asking.get(0, {})
        assert 2 not in asks, (n, asks)
        if 5 <= n <= 9:
            assert 1 in asks, (n, asks)
        elif n < 5:
            assert not asks, (n, asks)
        assert st.n_step_back == (1 if n >= 6 else 0), (n, st.n_step_back)
        assert (st.person_wait_s, st.n_forced) == (0.0, 0), n


def test_trunk_7_vehicle_held_by_a_near_pair_asks_the_far_pair_only_when_its_time_comes() -> None:
    """仕組み 7: (h6)「いつ頼むか」: 向かい合う 2 人の 1 人に頼む時は、乗り物が横の範囲に着くまでの時間 ≤ 歩く時間 +
    1.0 秒 になった時。それまで、人は摘み続ける。近い組に止められた tick にも、道の先の組には、その組の時が来る
    まで頼まない（起点の決め 2026-12-23。2e の見つけた形。土台）。置き方は 2e の far.py の 0.60 m の形:
    幅 0.60 m（横の範囲 0.945）・畝間 2.0 m・20 kg・1 台。台 (4, 5) から、奥で満杯で待つ相手 (3.2, 25) へ（受け渡し
    の距離まで: 0.8 + |y − 25| ≤ 2.0 → 23.8）。近い組 = 人 1 (3.2, 6.045)・人 3 (4.8, 6.045)。先の組 = 人 2 (3.2, 15)・
    人 4 (4.8, 15)。どの人も 600 s 分を摘む。2 人の組は通れない（0.9 + 0.60 + 0.9 = 2.4 > 2.0）。
    - 歩く先: 残る人から 横の範囲 × 2 + 0.05 = 1.94 m 先 → 歩く 1.94 ÷ 0.79 = 2.456 s。頼む時 = 着くまで ≤ 3.456 s
      = 1.728 m（0.5 m/s）。2 人は同じ条件 → 番号の若い人（近い組は人 1、先の組は人 2）。
    - 近い組: 範囲の始まり 6.045 − 0.945 = 5.1。台は 0.1 m（0.2 s）手前で、もう時を過ぎている → 1 tick 目に人 1 へ。
    - 先の組: 範囲の始まり 15 − 0.945 = 14.055。tick の初めの台の y が 14.055 − 1.728 = 12.327 以上になった、初めの
      tick に人 2 へ（その前の tick は、どれも 12.327 より手前）。近い組で止まる tick があっても、比べは初めの y で
      見るので、止まる形に依らない。
    期待: 1 tick 目の頼みは人 1 だけ。先の組の時が来るまで、人 2・人 4 は頼まれず、(・, 15) で摘み続ける。時が来た
    tick に人 2 を頼む（人 4 には頼まない）。"""
    phys = W.phys_real("w060", "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 25.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    W.enter(w, 0, (4.0, 5.0))
    near = 5.0 + 0.945 + 0.1
    W.walker(w, 1, 3.2, [near], 600.0 * W.RATE, 0.0)
    W.walker(w, 2, 3.2, [15.0], 600.0 * W.RATE, 0.0)
    W.walker(w, 3, 4.8, [near], 600.0 * W.RATE, 0.0)
    W.walker(w, 4, 4.8, [15.0], 600.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 25.0)
    due = 14.055 - 1.728
    asked_far = 0
    for n in range(1, 61):
        y0 = r.pos[1]
        traffic.begin_tick(w, 0.5)
        for pid in range(5):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        asks = tr.asking.get(0, {})
        if n == 1:
            assert set(asks) == {1}, asks
        assert 4 not in asks, (n, asks)
        if not asked_far:
            if y0 < due - 1e-9:
                assert 2 not in asks, (n, y0, asks)
                assert W.at(w.pickers[2].pos, 3.2, 15.0) and W.at(w.pickers[4].pos, 4.8, 15.0), n
            else:
                assert 2 in asks, (n, y0, asks)
                asked_far = n
    assert asked_far, "先の組に頼まないまま"


@pytest.mark.parametrize("form", ["asking", "free", "tie", "tie_cheaper", "tie_road", "tie_none"])
def test_trunk_6_early_vehicle_keeps_its_gate_while_it_is_asking(
        form: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """仕組み 6・5: (h10)「待つ入口は、(h5) と同じ見込みで比べる」と (h5)「頼んだら、頼める間は選び直さない」の
    当て方（判断と采配の決め 2026-12-23。R/stopfix_gate.md の【改め】・R/suite_go.md・R/batch_0925.md の 2）:
    この台が頼んでいる人がいて頼める間だけ、選んだ入口を替えない。だれにも頼んでいない間は毎 tick 比べ、小さい
    方の入口。同じ見込みなら、今の入口を続ける。
    場面は組みにくいので、待つ入口の候補（early._gates）を差し替えた単体で見る。幅 0.60 m・畝間 2.0 m・1 台。
    相手（人 0）は通路 2 の (3.2, 20) で摘む。台は枕地 (2, 0)（通路の外）で、相手へ満杯前に出ている。
    候補は 2 つ: 手前の入口 y = 0（待つ所 18.0）と、奥の入口 y = 40（待つ所 22.0）。1 度目はどちらも頼む通り方。
    - 1 度目: 手前 130 s・奥 120 s → 奥を選ぶ。
    - 2 度目 [asking]: 見込みが入れ替わる（手前 120 s・奥 130 s）。台に頼み（人 1 へ）が有る → 奥のまま。
    - 2 度目 [free]: 同じ入れ替わりで、頼みが無い → 小さい方 = 手前。
    - 2 度目 [tie]: 頼みが無い。手前・奥とも 120 s で、通り方が「頼む」から「待つ」に替わる（奥の候補の名前が
      替わる）→ 同じ見込みなので、今の入口 = 奥を続ける。
    - 2 度目 [tie_cheaper]: 頼みが無い。手前 120 s・奥の「待つ」120 s で、奥の「頼む」も 125 s で残る（前の名前の
      候補は在るが、いちばん小さくない）→ 入口どうしは 120 s で同じ → 奥を続ける。
    - 2 度目 [tie_road]: 頼みが無い。両方 120 s で、手前（いちばん短い道）の失う時間が 0 になる → 奥を続ける。
    - 2 度目 [tie_none]: 頼みが無い。両方とも選べない（∞）→ 奥を続ける。
    失う時間は、ほかの形では、どの候補も 1 s（人のために通れない所がある形）。"""
    phys = W.phys_real("w060", "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [20.0], 600.0 * W.RATE, 0.0)
    r.pos, r.serving, r.phase, r.goal = (2.0, 0.0), 0, R.TO_PICKUP, (3.2, 20.0)
    costs = {0.0: 130.0, 40.0: 120.0}
    hows = {0.0: ASK, 40.0: ASK}
    more: list[tuple[float, float, str, float]] = []
    loss = {0.0: 1.0, 40.0: 1.0}

    def gates(*_: object) -> list[tuple[Cand, tuple[float, float, bool, bool]]]:
        rows = [(e, spot, hows[e], costs[e]) for e, spot in ((0.0, 18.0), (40.0, 22.0))]
        # 選び方の種類は _gates と同じ: 頼む物 = 頼む、今いる枕地の入口 = 待つ、反対の枕地の入口 = 回る
        return [(Cand((early.GATE, e, how, 0), ASK if how == ASK else WAIT if e == 0.0 else DETOUR, cost, loss[e],
                      e == 0.0), (e, spot, True, how == ASK))
                for e, spot, how, cost in rows + more]

    monkeypatch.setattr(early, "_gates", gates)
    traffic.begin_tick(w, 0.5)
    assert tr.at.get(0) is None
    early._early(w, tr, 0, 2.0)
    assert decide.current(tr, 0, early.GATE)[1] == 40.0
    if form == "tie_road":
        costs.update({0.0: 120.0, 40.0: 120.0})
        loss[0.0] = 0.0
    elif form == "tie_none":
        costs.update({0.0: core.INF, 40.0: core.INF})
    elif form in ("tie", "tie_cheaper"):
        if form == "tie_cheaper":
            more.append((40.0, 22.0, ASK, 125.0))
        costs.update({0.0: 120.0, 40.0: 120.0})
        hows.update({0.0: WAIT, 40.0: WAIT})
    else:
        costs.update({0.0: 120.0, 40.0: 130.0})
    tr.asking[0] = {1: 25.0} if form == "asking" else {}
    early._early(w, tr, 0, 2.0)
    assert decide.current(tr, 0, early.GATE)[1] == (0.0 if form == "free" else 40.0)


def test_trunk_5_two_pairs_in_one_aisle_are_both_asked() -> None:
    """仕組み 3・5: (h5)「道が畝に沿って通る通路ごとに、人のために通れない所があれば、『待つ』…と『道を空けて
    もらう』…の小さい方を、その道の失う時間に入れる」。比べは通路ごとで、組ごとではない（起点の決め
    2026-12-23）。幅 0.38 m・畝間 2.0 m・1 台。台は通路の中 (4, 2) から、奥の相手 (3.2, 30) へ（止まる所 28.8）。
    同じ通路に、向かい合って摘む組が 2 つ: P1（人 1・2。y = 10）と P2（人 3・4。y = 20）。4 人とも 100 kg。
    - 待つ = 組が解けるまでの大きい方 = 5,143 s（100 kg ÷ RATE）。頼む = 1 組 8.06 s（_trunk_asks の式）× 2 =
      16.12 s。回る = 117.6 s（(2 + 4 + 40 + 4 + 8.8) ÷ 0.5）。走る 53.6 s は同じ → 頼む。
    - P1: 横の範囲の始まり 9.235 まで 1.5 m 以下になる 24 tick 目に、番号の若い人 1 に頼む。人 1 は 25〜28
      tick 目に 11.58 へ歩き、台が人 2 の横 10.765 を通り過ぎる 36 tick 目（11.0）まで待ち、37〜40 tick 目に戻る。
    - P2: 始まり 19.235 まで 1.5 m 以下（初めの y = 17.75）になる 64 tick 目に、人 3 に頼む。人 3 は 65〜68 tick
      目に 21.58 へ歩き、76 tick 目（21.0）まで待ち、77〜80 tick 目に戻る。
    - 台は止まらない（108 tick 目に 28.8。26.8 ÷ 0.25 = 107.2）。人で待った秒 0。道を空けた回数は 25 tick 目に
      1、65 tick 目に 2。人 2・人 4 は動かない。よけた 0 回。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    W.enter(w, 0, (4.0, 2.0))
    W.place(w, 0, (3.2, 30.0))
    for pid, x, y in ((1, 3.2, 10.0), (2, 4.8, 10.0), (3, 3.2, 20.0), (4, 4.8, 20.0)):
        W.walker(w, pid, x, [y], 100.0, 0.0)
    arrived = 0
    for n in range(1, 109):
        if W.tick_with(w, phys, [1, 2, 3, 4], n):
            arrived = arrived or n
        st = W.stats(w)
        assert W.at(r.pos, 4.0, min(2.0 + 0.25 * n, 28.8)), (n, r.pos)
        for pid, y0, ask, past in ((1, 10.0, 24, 36), (3, 20.0, 64, 76)):
            want = (min(y0 + 0.395 * max(n - ask, 0), y0 + 1.58) if n <= past
                    else max(y0 + 1.58 - 0.395 * (n - past), y0))
            assert w.pickers[pid].pos == pytest.approx((3.2, want), abs=1e-6), (n, pid)
        assert W.at(w.pickers[2].pos, 4.8, 10.0) and W.at(w.pickers[4].pos, 4.8, 20.0), n
        assert st.n_step_back == (2 if n >= 65 else 1 if n >= 25 else 0), n
        assert (st.n_yield, st.n_forced, st.person_wait_s) == (0, 0, 0.0), n
    assert arrived == 108


def test_trunk_5_waiting_vehicle_may_change_to_asking_while_it_has_not_moved() -> None:
    """仕組み 5: (h5)「頼んだら、選び直さない: 『道を空けてもらう』を選んで、その通路へ入った乗り物（通路の
    中では、進み始めた乗り物）は…替えない」。それより前の台は、毎 tick 選び直す（判断と采配の最適化の決め
    2026-12-23: 通路の中で立つのは、もう人に頼みを出したか、この tick に進んだ台）。1 つの通路の中で、組の
    見込みが時間で替わり、「待つ」の方が小さい → 「道を空けてもらう」の方が小さい、に変わる形。
    _trunk_world と同じ形（幅 0.38 m・畝間 2.0 m・1 台。台 (4, 2) → 相手 (3.2, 30)。y = 10 に向かい合う 2 人）で、
    2 人の残りを 18.75 s 分にする（次の房は無い）。
    - 1 tick 目: 待つ = (18.75 − 0.5) − 着くまで 14.47 = 3.78 s ＜ 頼む 8.06 s → 待つ。台は 28 tick 目に 9.0 で
      止まり、29〜31 tick 目は待つ（その場から頼む 1.53 + 7.06 = 8.59 s より、待つ = 残り − 横の範囲の始まり
      9.235 へ着くまで 0.47 = 4.28〜3.28 s が小さい）。
    - 32 tick 目の初めに、2 人の残りを 100 kg に延ばす（待つ ≈ 5,143 s）。台は止まっていて（進み 0）、まだ
      頼んでいない → 選び直して、頼む（8.59 s ＜ 待つ。回る道は、出て渡る分で 100 s 以上）。32 tick 目に、
      番号の若い人 1 に頼む（その tick は、台は 9.0 のまま。人で待った秒は 29〜32 tick 目の 2.0 s・1 回）。
    - 人 1 は 33〜36 tick 目に 11.58 へ歩く。台は 33 tick 目から進む（人 1 は 10.395 で、9.25 の横の範囲
      8.485〜10.015 の外）: n ≥ 33 で y = 9.0 + 0.25 × (n − 32)。40 tick 目に 11.0（人 2 の横 10.765 を過ぎる）。
      人 1 は 40 tick 目まで 11.58 にいて、41〜44 tick 目に戻る。台は 112 tick 目に 28.8 に着く。道を空けた 1 回。"""
    w, phys = _trunk_world(18.75)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    arrived = 0
    for n in range(1, 113):
        if n == 32:
            a.pick_left = b.pick_left = 100.0
        if W.tick_with(w, phys, [1, 2], n):
            arrived = arrived or n
        st = W.stats(w)
        y = 2.0 + 0.25 * min(n, 28) if n <= 32 else min(9.0 + 0.25 * (n - 32), 28.8)
        assert W.at(r.pos, 4.0, y), (n, r.pos)
        want = (min(10.0 + 0.395 * max(n - 32, 0), 11.58) if n <= 40
                else max(11.58 - 0.395 * (n - 40), 10.0))
        assert a.pos == pytest.approx((3.2, want), abs=1e-6), (n, a.pos)
        assert W.at(b.pos, 4.8, 10.0), n
        assert st.n_step_back == (1 if n >= 33 else 0), n
        waited = 0.5 * min(max(n - 28, 0), 4)
        assert st.person_wait_s == pytest.approx(waited), (n, st.person_wait_s)
        assert st.n_person_waits == (1 if n >= 29 else 0), n
        assert (st.n_yield, st.n_forced) == (0, 0), n
    assert arrived == 112


def test_trunk_6_person_the_vehicle_can_pass_costs_nothing_beside_the_waiting_spot() -> None:
    """仕組み 6: (h10)「待つ場所へ移る道に、相手でない人がいる時は、その人が失う時間を、その候補の見込みに
    入れて比べる」。台が動かずに横を通れる人は、台がそばで待っていても止められないので、失う時間は 0
    （起点の頼み 2026-12-23。手順 4 の食い違い A）。
    上の test_trunk_6_vehicle_ahead_goes_out_to_the_headland_when_that_costs_least と同じ形で、y = 27.3 の人を、
    右の面の 1 人だけにする（向かいに人も箱も無い）。幅 0.38 m・畝間 2.0 m・1 台。相手（人 0）は、左の面を
    y = 20.0 から 0.5 m おきに 13 房（1 房 32 s）。箱の残り 400 s 分。見込んだ場所 (3.2, 26)。台は (4, 24)。
    - ① 見込んだ場所の先 = 26 + 0.765 + 0.05 = 26.815。人 1（27.3）は横の範囲の中（0.485）だが、1 人の横は、
      動かずに取れる（1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0）→ 人が失う 0 → max(400, 走る 5.63) + 0 = 400 s。
    - ③ 手前の枕地へ出る: 400 s（上の場面と同じ）。③ 奥へ出る: 人 1 の横は通れる → 400 s。② 400 + 73.3 s。
    ① と ③ が同じ 400 s → 同じ時間の時の順（待つ → 回る → 道を空けてもらう）で、① の「先で待つ」。
    （人 1 が「満杯まで − 着くまで + 交換」を失うと数える形なら、① は 800 s 近くになり、③ で枕地へ出る。）
    期待: 台は、奥へ 0.25 m ずつ進み、12 tick 目に 26.815 に着いて（2.815 ÷ 0.25 = 11.26）、240 tick 目
    （120 s）まで、そこにいる。だれにも頼まない・よけた 0 回。人 1 は動かず、摘み続ける。相手は止められない
    （240 tick 目に (3.2, 21.5) で摘んでいる。上の場面と同じ式）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 24.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [20.0 + 0.5 * i for i in range(13)], 32.0 * W.RATE,
             w.box_kg - 400.0 * W.RATE)
    W.walker(w, 1, 4.8, [27.3], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 26.0)
    for n in range(1, 241):
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        assert W.at(r.pos, 4.0, min(24.0 + 0.25 * n, 26.815)), (n, r.pos)
        assert W.at(w.pickers[1].pos, 4.8, 27.3) and w.pickers[1].phase is P.PICKING, n
    st = W.stats(w)
    assert W.at(p.pos, 3.2, 21.5) and p.phase is P.PICKING
    assert (st.n_step_back, st.n_yield, st.n_forced) == (0, 0, 0)
    assert w.pickers[1].pick_left == pytest.approx(100.0 - 120.0 * W.RATE, abs=1e-9)


def test_trunk_6_vehicle_behind_a_partner_who_made_way_goes_out_to_the_headland() -> None:
    """仕組み 6: (h10)「通路の中にいて、相手がその通路を出た時・相手が乗り物のために歩けずにいる時は、枕地へ
    出て、入口で待つ（…相手の摘み終えた側にいる台と、相手のいない通路の台の決まり）」（起点の頼み 2026-12-23。
    手順 4 の食い違い C。形は 71: 前の用事で道を空けてもらった人が、戻り終える前に、次の相手になった）。
    幅 0.38 m・畝間 2.0 m・1 台。初めは _trunk_asks と同じ: 台は (4, 2) から、満杯で待つ人 0 (3.2, 30) へ。
    y = 10 に向かい合う 2 人（人 1 = 左。10.0 から 0.5 m おきに奥へ 5 房・1 房 100 kg。人 2 = 右・100 kg）。
    台は 24 tick 目に人 1 に頼み、人 1 は 25〜28 tick 目に 11.58 へ歩いて、そこで待つ。台は 29 tick 目に 9.25。
    30 tick 目の初めに、用事を替える: 相手 = 人 1（満杯前。箱は空 = 満杯まで 20 kg ÷ RATE = 1,029 s）・見込んだ
    場所 (3.2, 12)。人 1 は、道を空けていて、まだ戻っていない（乗り物のために歩けずにいる人。(h9) ②）。台は、
    人 1 の摘み終えた側（手前）にいる。
    期待（台だけ）: 人 1 が元の位置 (3.2, 10) に戻り終えていない tick（その tick の人の歩みの後に見る）は、
    人 1 に付いて行かず、摘み終えた側の枕地へ出る向きに、0.25 m ずつ下がる。30 tick 目は必ずその tick で、
    台は 9.0。新しくは頼まない（道を空けた回数は 1 のまま）。人 2 は動かない。
    見ない物: 人 1 が戻り終えた後の台（歩けずにいる人でなくなるので、この決まりは当たらない。出ると決めたら
    選び直さない、の句は (h10) の「ほかを待たせる時」の項だけに在る）。人 1 がいつ戻り始めるか（台が向きを
    変えた時の決まりの文が無い）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    W.enter(w, 0, (4.0, 2.0))
    for q in w.pickers:
        q.phase = P.DONE
    W.place(w, 0, (3.2, 30.0), kg=0.0, phase=P.WAITING)
    p.crate_kg = w.box_kg
    W.walker(w, 1, 3.2, [10.0 + 0.5 * i for i in range(5)], 100.0, 0.0)
    W.walker(w, 2, 4.8, [10.0], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    a = w.pickers[1]
    y_last = 0.0
    for n in range(1, 91):
        if n == 30:
            r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.2, 12.0)
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        away = not W.at(a.pos, 3.2, 10.0)                # 人 1 は、まだ元の位置に戻り終えていない
        agents.step_robot(w, 0, phys, 0.5)
        st = W.stats(w)
        if n <= 29:
            assert W.at(r.pos, 4.0, 2.0 + 0.25 * n), (n, r.pos)
        elif away:
            assert W.at(r.pos, 4.0, max(y_last - 0.25, 0.0)), (n, r.pos)
        if n == 30:
            assert away and W.at(r.pos, 4.0, 9.0), (a.pos, r.pos)
        y_last = r.pos[1]
        assert st.n_step_back == (1 if n >= 25 else 0), n
        assert W.at(w.pickers[2].pos, 4.8, 10.0), n
        if n == 29:
            assert W.at(a.pos, 3.2, 11.58), a.pos
    assert W.stats(w).n_forced == 0


def test_trunk_6_asking_the_partner_out_is_listed_with_the_hand_computed_cost() -> None:
    """仕組み 6: (h10) の ②（相手に道を空けてもらって出る）は、土台の幅でも候補として並び、見込みの数が手計算と
    合う（起点の決め 2026-12-23。選ばれる場面は、枝 C の機体で見る）。数は、上の
    test_trunk_6_vehicle_ahead_goes_out_when_it_cannot_reach_beyond_the_spot の場面:
    台 y = 24、相手 y = 20（奥へ摘む）、見込んだ場所 26、横の範囲 0.765、満杯まで 400 s、重み 1、畝 40 m。
    - ② 相手が、手前の枕地へ歩く 20 ÷ 0.79 = 25.316456 s。台が枕地へ出る 24 ÷ 0.5 = 48 s。相手は、台が出て
      来るまで 48 − 25.316456 = 22.683544 s 待ち、25.316456 s で戻る → 失う 73.316456 s。台の道のり = 出る 24 +
      同じ入口から相手の後ろ（20 − 0.765 − 0.05 = 19.185）まで = 43.185 m（86.37 s）。
      見込み = max(400, 86.37) + 73.316456 = 473.316456 s。
    - ① 途中に、頼めない箱の組 → ∞（選ばない）。"""
    from src.sim_rt.traffic.est import wait_place
    inf = float("inf")
    ops = wait_place.ahead_options(24.0, 20.0, 26.0, 1.0, 0.765, 40.0, 0.5, 0.79, 400.0, 1.0,
                                   beyond_others_s=inf, round_m=42.0, far_others_s=inf)
    cost = {(o.name, o.enter_end): o.cost_s for o in ops}     # ②③ は、入り直す入口ごとに並ぶ
    assert [c for (name, _), c in cost.items() if name == wait_place.BEYOND] == [inf]
    assert cost[(wait_place.ASK_PARTNER, 0.0)] == pytest.approx(473.316456, abs=1e-5)
    assert cost[(wait_place.ASK_PARTNER, 40.0)] == inf      # 渡って奥から: 先へ行く道に箱の組


@pytest.mark.parametrize("size,enters", [((0.60, 0.89), False), (TRUNK_BODY, True)])
def test_trunk_7_partner_enters_beside_the_body_only_where_a_body_fits(
        size: tuple[float, float], enters: bool) -> None:
    """仕組み 7: (p1) 向かう相手は、自分へ向かう台には 0.5 m を取らずに近づいてよいが、機体の真横（中心 ± 全長
    ÷ 2）へは、摘む人の体が入る時だけ入れる（畝間 ÷ 2 − 全幅 ÷ 2 ≥ 摘む人の端 0.75）。畝間 2.0 m・1 台。台は
    通路 2 の (4, 10) で止まっている（相手 = 人 0 へ向かう台）。人 0 は (3.2, 7.0) から、次の房 y = 9.8 へ歩く
    （1 tick に 0.395 m）。
    - 幅 0.60 m・全長 0.89 m: 1.0 − 0.30 = 0.70 < 0.75 → 入れない。機体の真横は 10 ± 0.445 = 9.555〜10.445。
      房 9.8 は真横の中。人は、機体の端 9.555 の手前まで: 6 tick 目に 7.0 + 6 × 0.395 = 9.37（7 tick 目の 9.765 は
      入る）。その後は、9.37 以上 9.555 以下にいて、房へは着かない（摘み始めない）。
    - 幅 0.38 m・全長 0.53 m: 1.0 − 0.19 = 0.81 ≥ 0.75 → 入れる。真横は 9.735〜10.265。2.8 m ÷ 0.395 = 7.09 →
      8 tick 目に 9.8 に着いて、摘み始める（7 tick 目は 9.765）。止められない。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=1)
    W.enter(w, 0, (4.0, 10.0))
    r, p = w.robots[0], w.pickers[0]
    r.phase, r.serving = R.TO_PICKUP, 0
    W.walker(w, 0, 3.2, [9.8], 0.49, 0.0, phase=P.MOVING)
    p.pos = (3.2, 7.0)
    for n in range(1, 21):
        W.people_tick(w, phys, [0], n)
        if n <= 6:
            assert W.at(p.pos, 3.2, 7.0 + 0.395 * n), (n, p.pos)
        elif enters:
            assert W.at(p.pos, 3.2, min(7.0 + 0.395 * n, 9.8)), (n, p.pos)
        else:
            assert 9.37 - 1e-6 <= p.pos[1] <= 9.555 + 1e-6 and p.phase is not P.PICKING, (n, p.pos)
    assert (p.phase is P.PICKING) == enters
    assert W.at(r.pos, 4.0, 10.0)


@pytest.mark.parametrize("behind", ["person", "crate"])
def test_trunk_4_pair_with_someone_just_behind_the_centre_is_seen_and_the_one_ahead_is_asked(
        behind: str) -> None:
    """仕組み 1・3・4: 機体の中心より少し後ろで、まだ台の横にいる人（か箱）と、先の人との組を、見込みも見る
    （起点の頼み 2026-12-23。直す前は、見込みの側が、中心より先の人しか組に数えず、頼まずに止まり続けた）。
    幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台は、奥から入って (4, 26.0) にいて、手前へ下る。相手（人 0）
    は (3.2, 6.0)。後ろの物 = 右の面 (4.8, 26.135)（人 1 か、箱。中心より 0.135 m 後ろ = 横の範囲の中）。
    先の人 2 = 左の面 (3.2, 24.95)（1.05 m 先）。縦の差 1.185 ≤ 2 × 0.765 = 1.53 → 通れない組（人 2 人なら
    0.9 + 0.38 + 0.9 = 2.18 > 2.0、人と向かいの箱なら 0.9 + 0.38 + 0.864 = 2.144 > 2.0）。人は 2 人とも、
    今の房に 100 kg（5,142.9 s）。
    引いた文（計画書の文は変えない、と決まった。判断と采配の最適化 2026-12-23）:
    - (h1)「見る相手: 同じ通路にいる、終えていない人…と、地面の箱。見ないのは 3 つだけ」= 中心より手前の人・
      箱を、除いていない。
    - (h9)「道の範囲は、機体の中心が通る範囲 ± 横の範囲」= 中心より 0.135 m 後ろは、道の範囲の中。
    - (h6)「行き先までの道にいる人は、機体の中心より先で…（中心より後ろの人には頼まない）」= 頼む相手を絞る
      文で、見る相手を絞る文ではない。
    3 つの見込み（道のり ÷ 速さ は、近い道の分を除いて書く）:
    - 待つ: 組が解けるのは、人が摘み終える 5,142.9 s 後。そこ（組のうち、先に着く方の横の範囲 = もう中）へ
      着くまで 0 s → 台が失う 5,142.9 s。
    - 道を空けてもらう: 中心より後ろの人には頼まない（(h6)）→ 先の人 2 に。歩く先 = 残る物から 1.53 + 0.05 =
      1.58 m 先 = 24.555（(p4)）。歩く 0.395 ÷ 0.79 = 0.5 s。もう横の範囲の中なので、台の遅れ = 歩き終える
      まで 0.5 s。人が待つのは、台が、残った物の横（26.135 − 0.765 = 25.37）を通り過ぎるまで: 0.63 m ÷ 0.5 =
      1.26 s。戻る 0.5 s → 人が失う 2.26 s。計 0.5 + 2.26 = 2.76 s。
    - 回る: 奥の枕地へ 14 m 戻り、隣の通路（枕地 2 m + 40 m + 2 m）を回って、手前から。近い道より
      (58 + 6) − 20 = 44 m 長い = 88 s。 → 道を空けてもらう。
    世界の動き（人が先に動く）: 1 tick 目、台は 25.75 へ（人 2 の横の範囲 〜25.715 には入らない）。頼む。
    2 tick 目、人 2 が 24.555 へ歩く（組が解ける: 1.58 > 1.53）。台 25.5。3 tick 目、人 2 は立って待つ（台は、
    tick の初め 25.5 > 25.37 で、まだ通り過ぎていない）。台 25.25。4 tick 目、人 2 は 24.95 へ戻る。台は 1 度も
    止まらない（y = 26 − 0.25 n）。後ろの物は動かない。よけた 0 回（幅 0.38 m は、1 人の横を、人が動かなくても
    通れる）。世界が数える「道を空けて失った時間」= 歩く 1 + 待つ 1 + 戻る 1 tick = 1.5 s（見込みは 2.26 s。
    差は、世界では台が 1・2 tick 目も進める分と、刻み）。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    W.enter(w, 0, (4.0, 26.0), far=True)
    W.place(w, 0, (3.2, 6.0))
    if behind == "person":
        W.walker(w, 1, 4.8, [26.135], 100.0, 0.0)
    else:
        w.ground.append(W.crate(0, (4.8, 26.135)))
    W.walker(w, 2, 3.2, [24.95], 100.0, 0.0)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    pids = [1, 2] if behind == "person" else [2]
    for n in range(1, 13):
        assert not W.tick_with(w, phys, pids, n)
        st = W.stats(w)
        assert W.at(r.pos, 4.0, 26.0 - 0.25 * n), n
        assert W.at(b.pos, 3.2, 24.555 if n in (2, 3) else 24.95), n
        if behind == "person":
            assert W.at(a.pos, 4.8, 26.135), n
        assert st.n_step_back == (1 if n >= 2 else 0), n
        assert (st.n_yield, st.n_forced, st.n_forced_crate) == (0, 0, 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n
    assert W.stats(w).make_way_per_picker_s == pytest.approx((1 + 1 + 1) * 0.5 / 8)


def test_trunk_6_early_vehicle_from_outside_waits_at_the_cheaper_entrance() -> None:
    """仕組み 6・3: (h10)「待つ入口は、(h5) と同じ見込みで比べる」（起点の頼み 2026-12-23。摘み終えた側の入口に
    決め打ちする作りなら、外れる組）。見込み = max(相手が満杯になるまでの見込み, 道のり ÷ 速さ + 台が失う時間)
    + 人が失う時間 × 重み（重み 1.0）。幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台。台は拠点 (0, 0)。
    - 相手（人 0）は、通路 2 の左の面を y = 30.0 から 0.5 m おきに奥へ摘み進む（1 房 32 s）。箱の残りは 400 s 分
      （12.5 房）で、13 房めの y = 36.0 の途中で満杯。見込んだ場所は (3.2, 36)。摘み終えた側の入口は、手前。
    - y = 10 の両面に、向かい合って摘む 2 人（人 1・人 2。今の房に 100 kg = 5,142.9 s）。2 人の間は通れない
      （0.9 + 0.38 + 0.9 = 2.18 > 2.0）。
    - 手前の入口から: 走る時間は 400 s より短い（拠点から入口 4 m + 通路 36 m より短い道）。2 人の所は、待つ
      （5,142.9 s）より、1 人に道を空けてもらう方が短い: 台の遅れ 0、人が失う = 歩く 2.0 + 待つ 4.06 + 戻る
      2.0 = 8.06 s（test_trunk_3_waits_when_waiting_costs_least の式）。
      見込み = max(400, ·) + 8.06 = 408.06 s。
    - 奥の入口から: 拠点から、ほかの通路 40 m と枕地 4 m を走って (4, 40) へ 44 m = 88 s。入口から見込んだ場所
      の手前までは 4 m より短い。道に、相手のほかの人・箱はいない。見込み = max(400, 100 s 足らず) = 400 s。
    → 奥の入口（408.06 > 400）。
    期待: 台は、通路 2 へ手前からは入らない（x = 4 で 0 < y < 40 の所にいるのは、奥の入口から入った後だけ =
    700 tick 目までは無い）。44 m = 176 tick。決めるのが 4 tick 遅れても、180 tick 目には (4, 40) にいて、
    700 tick 目（350 s）まで、そこで待つ（入るのは、満杯までの見込みが、入口から見込んだ場所の手前まで走る
    時間〈4 m ÷ 0.5 = 8 s より短い〉以下になった時 = 392 s より後）。だれにも頼まない（道を空けた 0 回）。
    y = 10 の 2 人は動かない。相手は止められない: 1 房 32 s + 歩く（0.5 m は 2 tick = 1.0 s）→ 11 房めは
    330 s から 362 s → 700 tick 目には (3.2, 35.0) で摘んでいる。"""
    phys = W.phys_fix(1, TRUNK_BODY)
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, p = w.robots[0], w.pickers[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.2, [30.0 + 0.5 * i for i in range(19)], 32.0 * W.RATE,
             w.box_kg - 400.0 * W.RATE)
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.walker(w, pid, x, [10.0], 100.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 36.0)
    for n in range(1, 701):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        inside = abs(r.pos[0] - 4.0) <= 1e-6 and 1e-6 < r.pos[1] < 40.0 - 1e-6
        assert not inside, (n, r.pos)
        if n >= 180:
            assert W.at(r.pos, 4.0, 40.0), (n, r.pos)
        assert W.at(w.pickers[1].pos, 3.2, 10.0) and W.at(w.pickers[2].pos, 4.8, 10.0), n
    st = W.stats(w)
    assert W.at(p.pos, 3.2, 35.0) and p.phase is P.PICKING
    assert (st.n_step_back, st.n_forced) == (0, 0)


@pytest.mark.parametrize("y0, put, shift", [(0.3, (3.0, 0.0), 0.3), (0.9, (3.2, 1.266), 0.366)])
def test_trunk_9_crate_goes_to_the_headland_only_when_that_is_nearest(
        y0: float, put: Coordinate, shift: float) -> None:
    """仕組み 9: (p3)「ずらした先が、通路の端を越える時は、その側の枕地も候補に入れ、ほかの候補と同じに、
    いちばん近い所を選ぶ…置く所は…端の点（枕地の線ちょうど。y = 0 か 畝の長さ。x は、その人の畝の真ん中
    〈面 3.2 の人なら 3.0〉）の 1 点」（聞く事 4 の答え。ユーザーの言葉 2026-12-23「枕地に置くことはあります
    よ。…人が通るにあたっても邪魔ならおかない」。当て方は判断と采配の決め）。
    幅 0.38 m（横の範囲 0.765）・畝間 2.0 m・1 台・20 kg の箱（短い辺の半分 e = 0.182）。台は通路 2 の (4, 0.5)
    → ① 置けない区間 = 台の横の範囲 0.5 ± 0.765 = −0.265〜1.265。左の面の人 1 が (3.2, y0) で箱を置く。
    置ける条件（どちらも満たす）: 枕地の幅 = 1 台なので、箱の幅 0.364 + 0.5 + 0.38 + 0.5 + 人の幅 0.6 = 2.344
    ≤ 4.0。入口の幅 = 周りの箱・人は見ずに (e + 0.5) + w + 0.90 = (0.182 + 0.5) + 0.38 + 0.90 = 1.962 ≤ 2.0。
    → 枕地は候補に入る。
    - y0 = 0.3: 通路の中の候補 1.265 + 0.001 = 1.266（0.966 m）・枕地の線 y = 0（0.3 m）→ 枕地 (3.0, 0)。
      ずらした 1 回・0.3 m（面から畝の真ん中までの 0.2 m は入れない）。
    - y0 = 0.9: 通路の中の 1.266（0.366 m）・枕地（0.9 m）→ 今までどおり (3.2, 1.266)。ずらした 1 回・0.366 m。
    どちらも、置ける所が無かった回数 0。"""
    w = M.free_world(W.phys_fix(1, TRUNK_BODY), "vsp_r20", 1)
    W.enter(w, 0, (4.0, 0.5))
    W.place(w, 1, (3.2, y0), phase=P.WAITING)
    traffic.begin_tick(w, 0.5)
    got = traffic.drop_pos(w, 1)
    st = W.stats(w)
    assert got[0] == pytest.approx(put[0]) and put[1] - 1e-6 <= got[1] <= put[1] + 1e-6, got
    assert (st.n_drop_nowhere, st.n_drop_shift) == (0, 1)
    assert shift - 1e-6 <= st.drop_shift_m <= shift + 1e-6, st.drop_shift_m


@pytest.mark.parametrize("form, y0, put_y", [("vehicle", 0.3, 1.446), ("crate", 0.4, 2.891)])
def test_trunk_9_crate_is_not_put_on_the_headland_where_the_entrance_gets_too_narrow(
        form: str, y0: float, put_y: float) -> None:
    """仕組み 9: (p3) の終わり「邪魔になる時は、候補に入れない」のうち、入口の幅（(e + 0.5) + w + 0.90 ≤ 畝間。
    周りの箱・人は見ない。判断と采配の決め 2026-12-23。7d の文）。幅 0.60 m（横の範囲 0.89 ÷ 2 + 0.5 = 0.945）・
    畝間 2.0 m・1 台・20 kg の箱（e = 0.182）: (0.182 + 0.5) + 0.60 + 0.90 = 2.182 > 2.0 → 枕地は候補に入らない
    （枕地の幅は、0.364 + 0.5 + 0.60 + 0.5 + 0.6 = 2.564 ≤ 4.0 で満たすが、両方を満たす時だけ置く）。
    左の面の人 1 が (3.2, y0) で箱を置く。
    - [vehicle]: 台は通路 2 の (4, 0.5)。置けない区間 = 0.5 ± 0.945 = −0.445〜1.445。枕地 y = 0（0.3 m）の方が
      近いが、候補に入らない → 通路の中の 1.445 + 0.001 = 1.446（1.146 m）。
    - [crate]: 台は通路の外（拠点）。向かいの面 (4.8, 1.0) に箱。箱と箱の間は通れない（0.864 + 0.60 + 0.864 =
      2.328 > 2.0）ので、置けない区間 = 1.0 ± 2 × 0.945 = −0.89〜2.89。枕地（0.4 m）は候補に入らない →
      2.89 + 0.001 = 2.891（2.491 m）。
    どちらも、ずらした 1 回・置ける所が無かった回数 0。置く x は面のまま（3.2）。"""
    w = M.free_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", 1)
    if form == "vehicle":
        W.enter(w, 0, (4.0, 0.5))
    else:
        w.ground.append(W.crate(0, (4.8, 1.0)))
    W.place(w, 1, (3.2, y0), phase=P.WAITING)
    traffic.begin_tick(w, 0.5)
    got = traffic.drop_pos(w, 1)
    st = W.stats(w)
    assert got[0] == pytest.approx(3.2) and put_y - 1e-6 <= got[1] <= put_y + 1e-6, got
    assert (st.n_drop_nowhere, st.n_drop_shift) == (0, 1)
    shift = put_y - y0
    assert shift - 1e-6 <= st.drop_shift_m <= shift + 1e-6, st.drop_shift_m


@pytest.mark.parametrize("start", ["beside", "depot"])
def test_trunk_9_vehicle_loads_a_crate_put_on_the_headland(start: str) -> None:
    """仕組み 9: (p3)「枕地の箱は、台が取りに行って積め、通路の幅の組には数えず、見張り・記録は正しく数える」の、
    積める所（聞く事 4。7d の一覧の ④）。幅 0.60 m（横の範囲 0.945）・畝間 2.5 m・1 台・積載 2 箱・20 kg の箱。
    台は通路 2 の (5, 0.5)。左の面の人 1 が (3.95, 0.3) で箱を置く: 台の横の範囲 0.5 ± 0.945 の中 → 通路の中の候補
    1.446（1.146 m）より、枕地の線 y = 0（0.3 m）が近い。置ける条件: 枕地の幅 0.364 + 0.5 + 0.60 + 0.5 + 0.6 =
    2.564 ≤ 4.0、入口の幅 (0.182 + 0.5) + 0.60 + 0.90 = 2.182 ≤ 2.5 → 畝の真ん中・枕地の線 (3.75, 0) に置く。
    台に、その箱を積みに行かせる（配車は通さず、台の欄を直に置く。人は場面から外す）。設定（setup.yaml）:
    積む距離 pickup_radius 2.0 m・1 箱を積む時間 ground_load_time 10 s・速さ 0.5 m/s（1 tick 0.25 m）。
    agents._collect: 箱の手前 2.0 m 以内に着いた時刻に積み始め（箱は地面から消え、荷台の箱が 1 つ増える）、
    その tick の残りの秒から、積む時間を使う。荷台に空きがあるので、積んだ後は AT_PICKUP。
    - [beside]: 台は (5, 0.5) のまま。箱まで 2.0 m 以内（直線 1.346 m・枕地の道 1.75 m）→ 1 tick 目に、動かずに
      積み始める（使った 0 s）。n tick 目の終わりの積む残り = 10 − 0.5 n → 20 tick 目に 0。
    - [depot]: 置いた後に台を拠点 (0, 0) へ移す。枕地を (3.75 − 2.0) = 1.75 m 走る = 7 tick（7 tick 目に (1.75, 0)、
      その tick を走りで使い切る）→ 7 tick 目に積み始め、残り = 10 − 0.5 × (n − 7) → 27 tick 目に 0。
    どちらも、積み終える tick まで: 台は積んだ所から動かない・荷台 1 箱・20 kg・AT_PICKUP・通路の幅の組の数
    （n_forced・n_forced_crate）0。積み終えた後（配車を通さないので、空きのある台は拠点へ向かう）は見ない。"""
    phys = W.phys_fix(2, (0.60, 0.89))
    w = W.lane_world(phys, "vsp_r25", r=1)
    r = w.robots[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (5.0, 0.5))
    W.place(w, 1, (3.95, 0.3), phase=P.WAITING)
    w.pickers[1].crate_kg = 20.0
    traffic.begin_tick(w, 0.5)
    agents.start_drop(w, 1, phys)
    g = w.ground[-1]
    assert g.pos[0] == pytest.approx(3.75) and g.pos[1] == pytest.approx(0.0, abs=1e-9), g.pos
    w.fresh.clear()
    w.pickers[1].phase = P.DONE
    if start == "depot":
        r.pos = (0.0, 0.0)
    here = r.pos
    load = 1 if start == "beside" else 7
    r.target, r.phase, r.serving = g, R.TO_PICKUP, None
    for n in range(1, load + (20 if start == "beside" else 21)):
        traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if start == "depot" and n <= load:
            assert W.at(r.pos, 0.25 * n, 0.0), (n, r.pos)
        elif start == "beside":
            assert W.at(r.pos, *here), (n, r.pos)
        else:
            assert W.at(r.pos, 1.75, 0.0), (n, r.pos)
        if n < load:
            assert g in w.ground and r.bin_count == 0, n
            continue
        assert g not in w.ground and (r.bin_count, r.carrying_kg) == (1, 20.0), n
        assert r.phase is R.AT_PICKUP, (n, r.phase)
        left = max(10.0 - 0.5 * (n - load + (1 if start == "beside" else 0)), 0.0)
        assert r.busy_s == pytest.approx(left, abs=1e-9), (n, r.busy_s)
    st = W.stats(w)
    assert (st.n_forced, st.n_forced_crate) == (0, 0)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_trunk_2_vehicles_reaching_the_depot_at_the_same_second_unload_in_number_order(
        order: tuple[int, int]) -> None:
    """仕組み 2・(d2): 拠点は、着いた時刻の順。ちょうど同じ時刻なら、番号の順（書き手 4e。起点の決め 2026-12-23）。
    世界は test_d2_same_tick_arrivals_do_not_depend_on_the_order_of_moving と同じ（標準 κ3・2 台。20 kg の箱 1 つ
    を積んで、手前の枕地を拠点 (0, 0) へ 0.5 m/s）。2 台とも (1.1, 0) から。降ろす時間は 1 箱 10 s。
    - 2 台とも 1.1 ÷ 0.5 = 2.2 s（5 tick 目の途中）に着く。同じ時刻なので、番号の若い台 0 が先に降ろす:
      5 tick 目の終わりに、届いた量 20 kg・台 0 の荷役の残り 10 − 0.3 = 9.7 s。台 0 は 12.2 s に終える。
    - 台 1 は、2.2 s から 12.2 s まで拠点で待つ: 10.0 s・1 回（5 tick 目の残り 0.3 s + 6〜24 tick 目の 19 × 0.5
      = 9.5 s + 25 tick 目の頭 0.2 s）。12.2 s から降ろす: 25 tick 目の終わりに、届いた量 40 kg・荷役の残り
      9.7 s。22.2 s（45 tick 目の途中）に終える。
    - 1 tick の中で、台 0 → 台 1 の順に動かしても、台 1 → 台 0 の順に動かしても、同じ値。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = M.free_world(phys, "vsp_r25", 2)
    _free(w)
    a, b = w.robots
    a.pos, b.pos = (1.1, 0.0), (1.1, 0.0)
    for r in w.robots:
        r.phase, r.bin_count, r.carrying_kg, r.ready = R.TO_DEPOT, 1, 20.0, False
    w.full_out = 2
    for n in range(1, 46):
        traffic.begin_tick(w, 0.5)
        w.tick_end = 0.5 * n
        for rid in order:
            agents.step_robot(w, rid, phys, 0.5)
        assert w.delivered_kg == pytest.approx(0.0 if n < 5 else 20.0 if n < 25 else 40.0), n
        if 5 <= n < 25:
            assert a.busy_s == pytest.approx(12.2 - 0.5 * n) and b.busy_s == pytest.approx(0.0), n
            assert W.at(a.pos, 0.0, 0.0) and W.at(b.pos, 0.0, 0.0), n
        if 25 <= n < 45:
            assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(22.2 - 0.5 * n), n
    st = W.stats(w)
    assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(0.0)
    assert st.depot_wait_s == pytest.approx(10.0) and st.n_depot_waits == 1
    assert (a.n_tours, b.n_tours) == (1, 1)
