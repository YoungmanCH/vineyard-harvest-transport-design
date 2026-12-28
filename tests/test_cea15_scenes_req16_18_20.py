"""15-4（すれ違いと混雑）の場面のテスト: 要件 16〜18（人が、乗り物の行く手に入ろうとする時。(p5)）と、
要件 20 の「ほかを待たせる時は、枕地へ出て待つ」（場面 20-5）・配車の付け替え（場面 20-1・20-2）。

見える量（台と人の位置・相・秒・記録の 27 列・台の serving）だけで言う。使うのは、土台の関数（agents・engine・
policy・transport_choice）と、差し込み口の begin_tick・drive・stats だけ。`w.traffic` の中は読まない。
元は、4e の場面の表（cea154/scenes.md）の 16〜18-1・20-1・20-2・20-5。見込みの値・道の候補・頼みの覚えは使わず、
結果（待ったか・入ったか・出たか・だれを取ったか）で言い直した。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064 m）、w132 = 1.32 × 2.023 m、w038 = 0.38 × 0.53 m。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。
台 0.5 m/s（1 tick に 0.25 m）、人 0.79 m/s（1 tick に 0.395 m）。摘む速さ RATE = 70 kg/h。
(p5) の「人が待つ時間」（起点の決め 2026-12-23）: その人が、行く先へ歩いて着けるようになるまで = 乗り物が、
その人の入る所を通り過ぎ（機体の中心が、横の範囲だけ先へ出る）、かつ、人と行く先の間（± 横の範囲）から
いなくなる時。要件 16〜18 の 5 件は、この読みでも、通り過ぎるまでだけの読みでも、答えが同じ（09 の確かめ。
fc は検算していない）。
"""
from __future__ import annotations


import pytest

from tests import _world15 as W  # noqa: E402
from src.domain.models.bunch import Bunch  # noqa: E402
from src.domain.ports import PhysicsParams  # noqa: E402
from src.sim_rt import agents, engine, traffic, transport_choice  # noqa: E402
from src.sim_rt.policy import Policy, get_policy  # noqa: E402
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, World  # noqa: E402

REQ = {
    16: ["test_req16_18_person_waits_at_the_entrance_while_the_vehicle_leaves_soon",
         "test_req16_18_person_cannot_reach_a_bunch_beyond_the_vehicle"],
    17: ["test_req16_18_person_enters_and_picks_when_the_vehicle_is_far",
         "test_req16_18_person_enters_beside_a_vehicle_that_is_not_running"],
    18: ["test_req16_18_person_weighs_forming_a_facing_pair"],
    20: ["test_req20_vehicle_waiting_inside_stays_while_it_keeps_nobody_waiting",
         "test_req20_vehicle_waiting_inside_goes_out_for_a_person_it_keeps_waiting",
         "test_req20_vehicle_waiting_inside_stays_when_its_partner_is_nearly_full",
         "test_req20_vehicle_waiting_inside_goes_out_for_a_vehicle_at_the_entrance",
         "test_req20_wide_vehicle_takes_the_waiting_person_it_meets_first",
         "test_req20_facing_people_at_one_place_are_not_swapped",
         "test_req20_vehicle_inside_without_a_partner_takes_the_person_it_can_reach",
         "test_req20_vehicle_inside_takes_the_person_who_fills_on_its_way",
         "test_req20_self_carry_estimate_follows_the_hand_over"],
}
OUT = (0.0, 0.0)                                  # 出る台の行き先（拠点。手前の枕地の端）
W038 = (0.38, 0.53)                               # 実験の機体 w038（寄った人 1 人の横を通れる）


# ===== 要件 16〜18（人が、乗り物の行く手に入ろうとする時。(p5)） =====
def _leaving(training: str, y0: float, x: float) -> tuple[World, PhysicsParams, RobotRT]:
    """標準 κ3 の台 0（相手なし）を、奥の枕地から通路 2（中心 x）の y0 まで走らせて置く（進む向きは手前）。
    人は、使う人のほかは終えた事にする。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, training)
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (x, y0), far=True)
    for q in w.pickers:
        q.phase = P.DONE
    return w, phys, r


def _to_bunch(w: World, pid: int, x: float, start: float, bunch_y: float) -> PickerRT:
    """人 pid を (x, start) に置き、(x, bunch_y) の房（100 kg）へ歩かせる。"""
    W.walker(w, pid, x, [bunch_y], 100.0, 0.0, phase=P.MOVING)
    p = w.pickers[pid]
    p.pos = (x, start)
    return p


def test_req16_18_person_waits_at_the_entrance_while_the_vehicle_leaves_soon() -> None:
    """待つ方が短い場面。標準 κ3・畝間 2.0 m（人 1 人の横も通れない: 0.9 + 1.192 + 0.3 = 2.392 > 2.0）。台は通路 2
    の y = 10 から、手前の枕地へ出る（0.25 m/tick。n tick 目に y = 10 − 0.25 n）。人 1 は、手前の枕地 (3.2, 0)
    から、y = 8 の房（100 kg）へ歩こうとする。1 tick 目は台だけ動かす（行く手 = 今の位置から出口まで）。
    - 人が待つ時間 = 台が枕地へ出るまで = 9.75 ÷ 0.5 = 19.5 s。
    - 入った時に台が失う時間 = 待つ（100 kg ÷ RATE = 5,143 s）・回る（奥へ 30 m 戻り、ほかの通路を 40 m）・
      道を空けてもらう、のいちばん短い物 = 道を空けてもらう。人は、台の先の枕地まで 8 m 歩き（8 ÷ 0.79 =
      10.127 s）、台が出るのを待ち、戻る（10.127 s）。頼むのは、横の範囲の 0.5 m 手前（y = 8 + 1.064 + 0.5 =
      9.564）からで、台が出るまで 9.564 ÷ 0.5 = 19.128 s（人の方が速いので、台は遅れない: 0 s）。
      失う時間 = 0 + 1.0 × (19.128 + 10.127) = 29.255 s。
    - 19.5 × 1.0 ≤ 29.255 → 手前で待つ。台が房の横を過ぎた後は、房へは台の横を通らなければ着けないので、待つ。
    期待: 2〜40 tick 目、人は (3.2, 0) のまま。40 tick 目に台が枕地 (4, 0) へ出て、41 tick 目に人が入る（0.395）。
    手前で待ったのは 39 tick = 19.5 s（回数 1。1 人あたり 19.5 ÷ 8）。台は止まらない。道を空けた人はいない。"""
    w, phys, r = _leaving("vsp_r20", 10.0, 4.0)
    p = _to_bunch(w, 1, 3.2, 0.0, 8.0)
    assert not W.tick(w, target=OUT, step=0.25, stop=0.0) and W.at(r.pos, 4.0, 9.75)
    for n in range(2, 41):
        W.tick_with(w, phys, [1], n, target=OUT, stop=0.0)
        assert p.pos == (3.2, 0.0) and W.at(r.pos, 4.0, 10.0 - 0.25 * n), n
    st = W.stats(w)
    assert p.phase_s[P.YIELD] == pytest.approx(19.5) and p.phase is P.MOVING
    assert st.n_person_blocks == 1 and st.person_block_per_picker_s == pytest.approx(19.5 / 8)
    assert (st.person_wait_s, st.n_person_waits, st.n_step_back) == (0.0, 0, 0)
    assert st.make_way_per_picker_s == 0.0 and st.n_forced == 0
    W.tick_with(w, phys, [1], 41, target=OUT, stop=0.0)
    assert p.pos == pytest.approx((3.2, 0.395)) and W.at(r.pos, 3.75, 0.0)
    assert p.phase_s[P.YIELD] == pytest.approx(19.5) and W.stats(w).n_person_blocks == 1


def test_req16_18_person_enters_and_picks_when_the_vehicle_is_far() -> None:
    """入る方が短い場面。上と同じ形で、台だけ y = 30 から出る（n tick 目に y = 30 − 0.25 n）。
    - 人が待つ時間 = 29.75 ÷ 0.5 = 59.5 s。入った時に台が失う時間は、上と同じ 29.255 s。
    - 59.5 × 1.0 > 29.255 → 入って摘む。
    期待（(p5)）: 人は 2 tick 目から歩き（n tick 目に 0.395 × (n − 1)）、8 ÷ 0.395 = 20.3 → 21 歩で、22 tick 目に
    房 (3.2, 8) に着いて摘む。83 tick 目まで、手前で待った秒・よけた秒は 0。
    その後（(h6)(p4)。入った後は、台の側が決める）: 台は、83 tick 目（頭に y = 9.5。人の横の範囲 9.064 まで
    0.436 m ≤ 0.5 m = 1.0 秒前）に頼む。人は 84〜104 tick 目に、台の先の枕地へ歩き（21 歩）、台が枕地へ出る
    120 tick 目まで待ち、121〜141 tick 目に戻る。道を空けて失ったのは 84〜141 tick 目の 58 tick = 29.0 s
    （回数 1。1 人あたり 29.0 ÷ 8）。台は 1 度も止まらない（120 tick 目に (4, 0)、その後は枕地を拠点へ）。"""
    w, phys, r = _leaving("vsp_r20", 30.0, 4.0)
    p = _to_bunch(w, 1, 3.2, 0.0, 8.0)
    assert not W.tick(w, target=OUT, step=0.25, stop=0.0) and W.at(r.pos, 4.0, 29.75)
    for n in range(2, 84):
        W.tick_with(w, phys, [1], n, target=OUT, stop=0.0)
        assert p.pos == pytest.approx((3.2, min(0.395 * (n - 1), 8.0)), abs=1e-6), n
        assert W.at(r.pos, 4.0, 30.0 - 0.25 * n), n
    assert p.phase is P.PICKING and p.phase_s[P.YIELD] == 0.0
    assert p.pick_left == pytest.approx(100.0 - W.RATE * 0.5 * (83 - 22), abs=1e-2)
    st = W.stats(w)
    assert (st.n_person_blocks, st.person_block_per_picker_s, st.n_step_back) == (0, 0.0, 0)
    for n in range(84, 142):
        W.tick_with(w, phys, [1], n, target=OUT, stop=0.0)
        if n <= 103:
            y = 8.0 - 0.395 * (n - 83)
        elif n <= 120:
            y = 0.0
        else:
            y = min(0.395 * (n - 120), 8.0)
        assert p.pos == pytest.approx((3.2, y), abs=1e-6), n
        if n <= 120:
            assert W.at(r.pos, 4.0, 30.0 - 0.25 * n), n
        else:
            assert W.at(r.pos, max(4.0 - 0.25 * (n - 120), 0.0), 0.0), n
    st = W.stats(w)
    assert st.n_step_back == 1 and st.make_way_per_picker_s == pytest.approx(29.0 / 8)
    assert p.phase_s[P.YIELD] == pytest.approx(29.0)
    assert (st.n_person_blocks, st.person_block_per_picker_s) == (0, 0.0)
    assert (st.person_wait_s, st.n_person_waits, st.n_forced) == (0.0, 0, 0)


def test_req16_18_person_cannot_reach_a_bunch_beyond_the_vehicle() -> None:
    """行く先が、台の向こうにある場面。上と同じ形（台は y = 30 から出る）で、房だけ y = 35（台より奥）。
    房へは、台の横を通らなければ着けない。人 1 人の横も通れない機体なので、入っても進めない → 比べずに待つ。
    期待: 2〜5 tick 目、人は (3.2, 0) のまま。手前で待った 4 tick = 2.0 s（回数 1）。"""
    w, phys, r = _leaving("vsp_r20", 30.0, 4.0)
    p = _to_bunch(w, 1, 3.2, 0.0, 35.0)
    assert not W.tick(w, target=OUT, step=0.25, stop=0.0)
    for n in range(2, 6):
        W.tick_with(w, phys, [1], n, target=OUT, stop=0.0)
        assert p.pos == (3.2, 0.0) and W.at(r.pos, 4.0, 30.0 - 0.25 * n), n
    st = W.stats(w)
    assert p.phase_s[P.YIELD] == pytest.approx(2.0)
    assert st.n_person_blocks == 1 and st.person_block_per_picker_s == pytest.approx(2.0 / 8)


def test_req16_18_person_enters_beside_a_vehicle_that_is_not_running() -> None:
    """止まって用を済ませている台（走ろうとしていない）は、行く手を持たない。標準 κ3・畝間 2.0 m。台は通路 2 の
    y = 10 で、交換の途中（残り 10 s。相手なし）。人 1 は、手前の枕地 (3.2, 0) から y = 5 の房へ歩く（台の横の
    範囲 10 ± 1.064 の外）。比べずに入る: 3 tick で 3 × 0.395 = 1.185。手前で待った秒は 0。"""
    w, phys, r = _leaving("vsp_r20", 10.0, 4.0)
    r.phase, r.busy_s = R.AT_PICKUP, 10.0
    p = _to_bunch(w, 1, 3.2, 0.0, 5.0)
    for n in range(1, 4):
        W.people_tick(w, phys, [1], n)
    assert p.pos == pytest.approx((3.2, 1.185)) and p.phase_s[P.YIELD] == 0.0
    assert W.stats(w).n_person_blocks == 0 and W.at(r.pos, 4.0, 10.0)


@pytest.mark.parametrize("y0,last", [(3.0, 2), (10.0, 4)])
def test_req16_18_person_weighs_forming_a_facing_pair(y0: float, last: int) -> None:
    """寄った人 1 人の横なら通れる機体（標準 κ3・畝間 2.5 m: 寄った 1 人は 0.9 + 1.192 + 0.3 = 2.392 ≤ 2.5、
    寄った 2 人の間は 0.9 + 1.192 + 0.9 = 2.992 > 2.5）。台は通路 2 の y0 から、手前の枕地へ出る。右の面
    (6.05, 3) で人 2 が摘んでいる。人 1 は、左の面 (3.95, 0.79) から、1 歩先 (3.95, 1.185) の房（100 kg）へ歩く。
    1.185 は、人 2 と通れない組になる所（差 1.815 ≤ 横の範囲 × 2 = 2.128。0.79 は差 2.21 で、組にならない）。
    台が人 2 と 1.185 の両方を横の範囲に入れるのは、中心が 1.936〜2.249 の間。1 tick 目は台だけ動かす。
    - 入った時に失う時間（人 1 に、台の進む向きへ、組にならなくなる所 3 − 2.128 − 0.05 = 0.822 まで 0.363 m 歩いて
      もらう。歩く 0.363 ÷ 0.79 = 0.459 s。待つのは、台が、残った人 2 の横を通り過ぎるまで = 中心 3 − 1.064 = 1.936。
      起点の決め 2026-12-23）:
      y0 = 3: 台は 2.75 で、もう人 2 の横にいるので、すぐ頼む。遅れ 0.459 s。通り過ぎるのは 0.459 + 0.814 ÷ 0.5 =
      2.087 s。人が失う 0.459 + (2.087 − 0.459) + 0.459 = 2.546 s。合わせて 3.006 s。
      y0 = 10: 台は 9.75。人 2 の横に着くまで (6.75 − 1.064) ÷ 0.5 = 11.372 s。1.0 秒前までに歩き終えるので遅れ 0 s。
      通り過ぎるのは (6.75 + 1.064) ÷ 0.5 = 15.628 s、歩き終えるのは 10.372 s。人が失う 0.459 + 5.256 + 0.459 = 6.174 s。
    - 人が待つ時間 = 台が枕地へ出るまで: y0 = 3 は 2.75 ÷ 0.5 = 5.5 s > 3.006 s、y0 = 10 は 19.5 s > 6.174 s → どちらも、
      入って摘む: 2 tick 目に (3.95, 1.185)（待った回数 0）。y0 = 3 は、その後すぐ頼まれるので、2 tick 目だけを見る。
    （前の版は、y0 = 3 で、台が組の範囲を全部通り過ぎるまでの 6.901 s と比べて、待つとしていた。2026-12-23 の決めより前の式。）"""
    w, phys, r = _leaving("vsp_r25", y0, 5.0)
    W.place(w, 2, (6.05, 3.0))
    p = _to_bunch(w, 1, 3.95, 0.79, 1.185)
    assert not W.tick(w, target=OUT, step=0.25, stop=0.0) and W.at(r.pos, 5.0, y0 - 0.25)
    for n in range(2, last + 1):
        W.tick_with(w, phys, [1, 2], n, target=OUT, stop=0.0)
        assert p.pos == pytest.approx((3.95, 1.185)), n
        assert W.at(r.pos, 5.0, y0 - 0.25 * n), n
    st = W.stats(w)
    assert p.phase is P.PICKING and p.phase_s[P.YIELD] == 0.0 and st.n_person_blocks == 0
    assert st.n_forced == 0


# ===== 要件 20（中で満杯を待つ間に、ほかを待たせる時は、枕地へ出て待つ。(h10)） =====
def _waiting_inside(secs: float) -> tuple[World, PhysicsParams, RobotRT, PickerRT]:
    """標準 κ3・畝間 2.0 m。台 0 を、手前の枕地から通路 2 の (4, 3.0) まで走らせて置き、満杯前の相手（人 0）を
    待たせる。人 0 は、面 3.2 を奥へ摘み進む人（y = 4.2・4.6 の房は摘み終え、今は y = 5.0 の房〈100 kg〉。次は
    5.4・5.8）で、箱の残りは RATE × secs kg（満杯まで secs 秒）。見込んだ場所も (3.2, 5.0)。
    台は、相手の摘み終えた側（手前）にいて、相手がこれから摘む範囲（y = 5.0）から 2.0 m > 横の範囲 1.064 m
    離れている（今の (h10) の「満杯を待つ場所」に合う置き方）。ほかの人は終えた事にする。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, p = w.robots[0], w.pickers[0]
    r.serving = None
    W.enter(w, 0, (4.0, 3.0))
    for q in w.pickers:
        q.phase = P.DONE
    p.seq = tuple(Bunch(3.2, y, 100.0) for y in (4.2, 4.6, 5.0, 5.4, 5.8))
    p.i, p.pos, p.phase, p.pick_left, p.rate_kg_s = 2, (3.2, 5.0), P.PICKING, 100.0, W.RATE
    p.crate_kg = w.box_kg - W.RATE * secs
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 5.0)
    return w, phys, r, p


def _passer(w: World) -> PickerRT:
    """相手でない人 1: 面 4.8 の y = 4.2（台の横の範囲 3.0 ± 1.064 の外）から、台の向こうの房 (4.8, 1.5)（0.5 kg）
    へ歩く。1 歩（0.395 m）で 3.805 = 台の横の範囲の中（差 0.805 ≤ 1.064）なので、(p1) で、手前で止められる。"""
    W.walker(w, 1, 4.8, [1.5], 0.5, 0.0, phase=P.MOVING)
    q = w.pickers[1]
    q.pos = (4.8, 4.2)
    return q


def _step(w: World, phys: PhysicsParams, pids: list[int], rids: list[int], n: int) -> None:
    """n 番めの tick を engine.step と同じ順で（配車は呼ばない）: 人 pids → 台 rids。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    for rid in rids:
        agents.step_robot(w, rid, phys, 0.5)


def test_req20_vehicle_waiting_inside_stays_while_it_keeps_nobody_waiting() -> None:
    """だれも待たせていなければ、中で満杯を待つ（満杯まで 60 s）。24 tick（12 s）の間、台は通路の中にいて、
    相手がこれから摘む範囲から横の範囲より離れている（0 < y ≤ 5.0 − 1.064 = 3.936）。引き返し・遠回りは 0。
    待った秒は、満杯を待った秒に入る（人・箱で待った秒は 0）。"""
    w, phys, r, _p = _waiting_inside(60.0)
    for n in range(1, 25):
        _step(w, phys, [0], [0], n)
        assert r.pos[0] == pytest.approx(4.0) and 3.0 - 1e-6 <= r.pos[1] <= 3.936 + 1e-6, n
    st = W.stats(w)
    assert r.wait_empty_s > 0.0 and (st.person_wait_s, st.n_retreat, st.n_detour) == (0.0, 0, 0)


def test_req20_vehicle_waiting_inside_goes_out_for_a_person_it_keeps_waiting() -> None:
    """相手でない人が、台の横の範囲のために歩けずにいる → 台は、近い枕地へ出て、入口で待つ（場面 20-5）。
    出るのは、出て入り直しても相手を待たせない見込みの時だけ: 枕地へ出て、見込んだ場所へ戻って来るまで
    (3.0 + 5.0) ÷ 0.5 = 16.0 s（出る道に人はいない: 人が失う見込み 0）。相手が満杯になるまで 60 s > 16.0 s → 出る。
    期待:
    - 1 tick 目、人 1 は (4.8, 4.2) で止められる（0.5 s）。台は、相手の側へは進まない（y は増えない）。
    - 出るのは 3.0 m ÷ 0.25 = 12 tick。決めるのが 1〜2 tick 遅れてもよい事にして、14 tick 目には台は (4, 0)、
      人 1 は、台の後ろを歩いて房 (4.8, 1.5) に着いている（台の中心が 1.5 − 1.064 = 0.436 より手前へ出た後）。
    - その後は入口で待つ（104 tick 目まで (4, 0)。待った秒は、満杯を待った秒: 45.0〜46.0 s）。
    - 入り直すのは、ちょうど着く時: 入口から見込んだ場所の手前まで (5.0 + 0.8 − 2.0) = 3.8 m ÷ 0.5 = 7.6 s。
      n tick 目の人の後、満杯まで 60 − 0.5 n 秒。104 tick 目は 8.0 > 7.6（待つ）、105 tick 目は 7.5 ≤ 7.6（入る:
      (4, 0.25)）。3.8 m は 15.2 tick なので、120 tick 目に (4, 3.8) に着き、相手は 120 tick 目（60 s）に満杯:
      その tick に受け渡しが始まる（荷台 1 箱）。
    - 出たのは、引き返し・遠回りに数えない。台は、人・箱で待たない。0.5 m 取れずに横を通った人は 0。"""
    w, phys, r, p = _waiting_inside(60.0)
    q = _passer(w)
    top = r.pos[1]
    for n in range(1, 121):
        _step(w, phys, [0, 1], [0], n)
        if n == 1:
            assert q.pos == (4.8, 4.2) and q.phase_s[P.YIELD] == 0.5
        if n <= 14:
            assert r.pos[0] == pytest.approx(4.0) and r.pos[1] <= top + 1e-9, (n, r.pos)
            top = r.pos[1]
        if n == 14:
            assert q.pos == pytest.approx((4.8, 1.5)) and q.phase is P.PICKING
        if 14 <= n <= 104:
            assert W.at(r.pos, 4.0, 0.0), (n, r.pos)
        if n == 104:
            assert 45.0 - 1e-9 <= r.wait_empty_s <= 46.0 + 1e-9
        if n == 105:
            assert W.at(r.pos, 4.0, 0.25)
    assert W.at(r.pos, 4.0, 3.8) and r.bin_count == 1 and p.phase is P.EXCHANGING
    st = W.stats(w)
    assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 0, 0)
    assert (st.person_wait_s, st.n_person_waits, st.n_forced) == (0.0, 0, 0)
    assert st.n_person_blocks >= 1


def test_req20_vehicle_waiting_inside_stays_when_its_partner_is_nearly_full() -> None:
    """上と同じ形で、相手が満杯になるまで 10 s ≤ 16.0 s（出て戻ると、相手を待たせる）→ 出ずに、中で待つ。
    期待: 1〜20 tick 目（相手が満杯になる 10 s まで）、台は手前へ動かない（y ≥ 3.0）。人 1 は、少なくとも
    10 tick 目まで (4.8, 4.2) で止められている（5.0 s。台が、受け渡しに寄るために頼むのは、その後）。
    相手は 20 tick 目に満杯になり、30 tick 目（満杯から 5 s）までに受け渡しが始まる（荷台 1 箱）。"""
    w, phys, r, p = _waiting_inside(10.0)
    q = _passer(w)
    for n in range(1, 31):
        _step(w, phys, [0, 1], [0], n)
        assert r.pos[0] == pytest.approx(4.0) and r.pos[1] >= 3.0 - 1e-6, (n, r.pos)
        if n <= 10:
            assert q.pos == (4.8, 4.2) and q.phase_s[P.YIELD] == pytest.approx(0.5 * n), n
        if n == 19:
            assert p.phase is P.PICKING and r.bin_count == 0
    assert r.bin_count == 1 and W.stats(w).n_forced == 0


@pytest.mark.parametrize("secs,leaves", [(30.0, False), (90.0, True)])
def test_req20_vehicle_waiting_inside_goes_out_for_a_vehicle_at_the_entrance(
        secs: float, leaves: bool) -> None:
    """すれ違えないほかの台が、その通路の入口で待っている時（場面 20-5 の後半）。標準 κ3・畝間 2.0 m は、
    すれ違えない（2 × 1.192 + 1.1 = 3.484 > 2.0）。台 1 は入口 (4, 0) にいて、通路 2 の奥 (4.8, 9.0) で満杯で
    待つ人 2 へ向かう（台 0 が中にいるので、入れない）。
    出るのは: 満杯までの見込み > 出て戻って来るまで 16.0 s + 台 1 が入って用を済ませて出て来るまでの見込み。
    台 1 の分 = 入口から行き先の手前までの往復 + 交換 10 s。手前までは、道のり 9.0 + 0.8 − 2.0 = 7.8 m なら
    2 × 7.8 ÷ 0.5 + 10 = 41.2 s（y だけで 9.0 − 2.0 = 7.0 m と測れば 38.0 s）。しきいは 54.0〜57.2 s
    （台 0 が 3.8 まで寄っていれば、さらに + 1.6 s）。
    - 満杯まで 30 s（< 54.0）: 出ない。1〜40 tick 目、台 0 は手前へ動かず（y ≥ 3.0）、台 1 は入口 (4, 0) のまま。
    - 満杯まで 90 s（> 58.8）: 出る。3.0 m は 12 tick。台 1 が待つのを見るのが 1 tick 遅れ、その間に 0.25 m
      奥へ寄っていても、16 tick 目には台 0 は (4, 0) にいて、18 tick 目には台 1 が通路に入っている。台 0 は、
      40 tick 目まで入口で待つ（台 1 が中にいる）。出たのは、引き返し・遠回りに数えない。"""
    w, phys, r, _p = _waiting_inside(secs)
    W.place(w, 2, (4.8, 9.0), phase=P.WAITING)
    w.pickers[2].crate_kg = w.box_kg
    w.requests.append(Request(2, (4.8, 9.0)))
    r1 = w.robots[1]
    r1.pos, r1.serving, r1.phase = (4.0, 0.0), 2, R.TO_PICKUP
    for n in range(1, 41):
        _step(w, phys, [0, 2], [0, 1], n)
        if not leaves:
            assert r.pos[1] >= 3.0 - 1e-6 and W.at(r1.pos, 4.0, 0.0), (n, r.pos, r1.pos)
        elif n >= 16:
            assert W.at(r.pos, 4.0, 0.0), (n, r.pos)
        if leaves and n >= 18:
            assert r1.pos[0] == pytest.approx(4.0) and r1.pos[1] > 0.0, (n, r1.pos)
    st = W.stats(w)
    assert st.n_aisle_waits >= 1 and st.n_forced == 0
    if leaves:
        assert (st.n_retreat, st.n_retreat_served, st.n_detour) == (0, 0, 0)


# ===== 要件 20（配車の付け替え。(h10) の「配車の側」） =====
def _dispatch_world(size: tuple[float, float]) -> tuple[World, PhysicsParams, Policy]:
    """畝間 2.5 m・積載 3 箱・2 台。人はみな終えた事にし、使う人だけ _full・W.place で置く。配車は、満杯前に出す
    予測型（predictive_adaptive。自分で運ぶ見積りの無い方）。"""
    phys = W.phys_fix(3, size)
    w = W.lane_world(phys, "vsp_r25")
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].serving = None
    return w, phys, get_policy("predictive_adaptive")


def _full(w: World, pid: int, pos: tuple[float, float]) -> None:
    """人 pid が、pos で、満杯の箱（20 kg）を持ってロボットを待っている（要求は、呼んだ順 = 満杯になった順）。"""
    W.place(w, pid, pos, phase=P.WAITING)
    w.pickers[pid].crate_kg = w.box_kg
    w.requests.append(Request(pid, pos))


def _heads(w: World, rid: int, pid: int) -> None:
    r = w.robots[rid]
    r.serving, r.phase = pid, R.TO_PICKUP


def _run(w: World, phys: PhysicsParams, pol: Policy, first: int, last: int) -> None:
    """first〜last 番めの tick を、engine.step（人 → 配車 → 台）で回す。"""
    for n in range(first, last + 1):
        engine.step(w, phys, pol, (n - 1) * 0.5, 0.5)


def _serving(w: World) -> tuple[int | None, int | None]:
    return w.robots[0].serving, w.robots[1].serving


@pytest.mark.parametrize("size,swapped", [(W.W132, True), (W038, False)])
def test_req20_wide_vehicle_takes_the_waiting_person_it_meets_first(
        size: tuple[float, float], swapped: bool) -> None:
    """場面 20-1 (a)(f)。畝間 2.5 m・通路 2。満杯で待つ人 0 (3.95, 14) と人 1 (3.95, 10)。台 0 は入口 (5, 0) から
    人 0 へ、台 1 は拠点 (0, 0) から人 1 へ。受け渡しの距離 2.0 m なので、台は、相手の y の 2.0 − 1.05 = 0.95 m
    手前で止まる。台 0 の中心は y = 0 → 13.05 と進み、人 1（y = 10）の横を通り越す。
    - 幅 1.32 m（人 1 人の横も通れない: 0.9 + 1.32 + 0.3 = 2.52 > 2.5）: 人 1 までは、台 0 が 10 − 0.95 = 9.05 m
      （道のり 10 + 1.05 = 11.05）、台 1 が 5 + 10 + 1.05 = 16.05 m。台 0 が近いので、台 0 が人 1 を取り、台 1 は、
      台 0 の前の相手の人 0 へ。付け替えた後は、替えない。台 0 は、9.05 m ÷ 0.25 = 36.2 → 37 tick 目に (5, 9.05)
      に着き、人 1 と受け渡す（荷台 1 箱。配車が 1 tick 遅れても、止まらずに走るので同じ）。だれにも道を空けて
      もらわない（回数 0）。台 1 は、5 m ÷ 0.25 = 20 tick 目に入口 (5, 0) に着き、台 0 が中にいる間、そこで待つ。
      （人 0 を y = 14 に置くのは、付け替えが 1 tick 遅れる実装でも、台 0 の 1 tick 目の道が、土台の道〈まっすぐ
      上へ〉になるようにするため: 回る道は 2.5 + 40 + 2.5 + 25.05 − 13.05 = 57 m = 114 s 余分。）
    - 幅 0.38 m（寄った人 1 人の横を通れる）: 付け替えない（台 0 は人 0、台 1 は人 1 のまま）。"""
    w, phys, pol = _dispatch_world(size)
    _full(w, 0, (3.95, 14.0))
    _full(w, 1, (3.95, 10.0))
    w.robots[0].pos = (5.0, 0.0)
    _heads(w, 0, 0)
    _heads(w, 1, 1)
    _run(w, phys, pol, 1, 2)
    assert _serving(w) == ((1, 0) if swapped else (0, 1))
    _run(w, phys, pol, 3, 36)
    assert _serving(w) == ((1, 0) if swapped else (0, 1))
    _run(w, phys, pol, 37, 37)
    r0, r1 = w.robots[0], w.robots[1]
    assert W.at(r0.pos, 5.0, 9.05 if swapped else 9.25)
    if swapped:
        assert r0.bin_count == 1 and w.pickers[1].phase is P.EXCHANGING
        assert w.pickers[0].phase is P.WAITING and r1.serving == 0 and W.at(r1.pos, 5.0, 0.0)
        assert W.stats(w).n_step_back == 0
    else:
        assert r0.bin_count == 0 and w.pickers[1].phase is P.WAITING
    assert W.stats(w).n_forced == 0


def test_req20_facing_people_at_one_place_are_not_swapped() -> None:
    """場面 20-1 (b)。幅 1.32 m・畝間 2.5 m。同じ所で向かい合う 2 人: 人 0 (3.95, 14) と人 1 (6.05, 14)。台 0
    （入口 (5, 0)）は人 1 へ、台 1（拠点）は人 0 へ。どちらの道でも、中心は y = 13.05 で止まり、もう 1 人
    （y = 14）の横を通り越さないので、付け替えない（6 tick 目まで、台 0 は人 1、台 1 は人 0 のまま）。"""
    w, phys, pol = _dispatch_world(W.W132)
    _full(w, 0, (3.95, 14.0))
    _full(w, 1, (6.05, 14.0))
    w.robots[0].pos = (5.0, 0.0)
    _heads(w, 0, 1)
    _heads(w, 1, 0)
    for n in range(1, 7):
        _run(w, phys, pol, n, n)
        assert _serving(w) == (1, 0), n
    assert W.at(w.robots[0].pos, 5.0, 1.5)


def test_req20_vehicle_inside_without_a_partner_takes_the_person_it_can_reach() -> None:
    """場面 20-1 (c)。幅 1.32 m・畝間 2.5 m。台 0 は通路の中 (5, 20)・相手なし・荷台に 1 箱（積めるのは 3 箱）。
    人 1 は (3.95, 10) で摘んでいる（台の後ろ）。満杯で待つ人 0 は (3.95, 30)。台 0 の中心は y = 20 → 29.05 と
    進み、だれの横も通り越さない。人 0 までは、台 0 が 10 + 1.05 = 11.05 m、人 0 へ向かう外の台 1（入口
    (5, 0)）が 30 + 1.05 = 31.05 m。台 0 が人 0 を取り、台 1 は外れる（2 tick 目の後も、6 tick 目の後も）。
    台 0 は、9.05 m ÷ 0.25 = 36.2 → 配車が 1 tick 遅れても 38 tick 目までに (5, 29.05) で人 0 と受け渡す
    （荷台 2 箱）。"""
    w, phys, pol = _dispatch_world(W.W132)
    W.enter(w, 0, (5.0, 20.0))
    _full(w, 0, (3.95, 30.0))
    W.place(w, 1, (3.95, 10.0))
    r0, r1 = w.robots[0], w.robots[1]
    r0.phase, r0.bin_count, r0.carrying_kg = R.AT_PICKUP, 1, 20.0
    r1.pos = (5.0, 0.0)
    _heads(w, 1, 0)
    _run(w, phys, pol, 1, 2)
    assert _serving(w) == (0, None)
    _run(w, phys, pol, 3, 6)
    assert _serving(w) == (0, None)
    _run(w, phys, pol, 7, 38)
    assert W.at(r0.pos, 5.0, 29.05) and r0.bin_count == 2
    assert w.pickers[0].phase is P.EXCHANGING and W.stats(w).n_forced == 0


def test_req20_vehicle_inside_takes_the_person_who_fills_on_its_way() -> None:
    """場面 20-1 (d)。幅 1.32 m・畝間 2.5 m。台 0 は、奥の枕地から入って通路の中 (5, 35) にいて、満杯で待つ
    人 0 (3.95, 5) へ下る（中心は y = 35 → 5.95）。その間の人 1 (6.05, 30) が満杯で待つ。人 1 へ向かっていた外の
    台 1 は、入口 (5, 0) にいる（人 1 まで 30 + 1.05 m で、台 0 の 5 + 1.05 m より遠い。近くても、台 0 が出るまで
    入れない）。台 0 が人 1 を取り、台 1 は、台 0 の前の相手の人 0 へ（2 tick 目の後も、6 tick 目の後も）。
    台 0 は、35 − 30.95 = 4.05 m ÷ 0.25 = 16.2 → 17 tick 目（配車が 1 tick 遅れ、その間に 0.25 m 動いていても
    20 tick 目まで）に (5, 30.95) で人 1 と受け渡す（荷台 1 箱）。だれにも道を空けてもらわない。"""
    w, phys, pol = _dispatch_world(W.W132)
    W.enter(w, 0, (5.0, 35.0), far=True)
    _full(w, 0, (3.95, 5.0))
    _full(w, 1, (6.05, 30.0))
    r0, r1 = w.robots[0], w.robots[1]
    _heads(w, 0, 0)
    r1.pos = (5.0, 0.0)
    _heads(w, 1, 1)
    _run(w, phys, pol, 1, 2)
    assert _serving(w) == (1, 0)
    _run(w, phys, pol, 3, 6)
    assert _serving(w) == (1, 0)
    _run(w, phys, pol, 7, 20)
    assert W.at(r0.pos, 5.0, 30.95) and r0.bin_count == 1
    assert w.pickers[1].phase is P.EXCHANGING and w.pickers[0].phase is P.WAITING
    st = W.stats(w)
    assert r1.serving == 0 and W.at(r1.pos, 5.0, 0.0) and (st.n_step_back, st.n_forced) == (0, 0)


@pytest.mark.parametrize("size,secs,carries", [(W.W132, 22.1, False), (W038, 116.3, True)])
def test_req20_self_carry_estimate_follows_the_hand_over(
        size: tuple[float, float], secs: float, carries: bool) -> None:
    """場面 20-2。自分で運ぶかの見積り（transport_choice の先読み）は、配車の付け替えと同じ決まりで見込む。
    畝間 2.5 m・通路 2。台 0 は通路の中にいて、満杯で待つ人 0 (3.95, 30) へ上っている（(5, 4.75) から 1 tick
    走らせて (5, 5)）。台 1 は、満載（3 箱）で拠点へ向かっている（当てられる台は無い）。その間の (3.95, 10)
    で、人 1 が満杯になった。走る 0.5 m/s・交換 10 s・受け渡しの距離 2.0 m。
    - 幅 1.32 m: 台 0 の中心は y = 5 → 29.05 と進み、人 1（y = 10）の横を通り越すので、台 0 が人 1 を先に取る。
      人 1 の交換が終わるまで (5 + 1.05) ÷ 0.5 + 10 = 22.1 s。
    - 幅 0.38 m（付け替えない）: 台 0 は、人 0 の交換を済ませてから来る。(25 + 1.05) ÷ 0.5 + 10 = 62.1 s の後、
      人 0 の所から人 1 の所へ (1.05 + 20 + 1.05) ÷ 0.5 = 44.2 s、交換 10 s で、116.3 s。
    - 人 1 が自分で運ぶと、拠点まで 10 + 3.95 = 13.95 m を往復 2 × 13.95 ÷ 0.79 = 35.316 s + 降ろす 10 s =
      45.316 s。22.1 < 45.316 < 116.3 なので、幅 1.32 m では待ち続け、幅 0.38 m では自分で運び始める。"""
    w, phys, _pol = _dispatch_world(size)
    rb = phys.robot
    assert (rb.speed, rb.exchange_time, rb.pickup_radius) == (0.5, 10.0, 2.0)
    W.enter(w, 0, (5.0, 4.75))
    _full(w, 0, (3.95, 30.0))
    r0, r1 = w.robots[0], w.robots[1]
    _heads(w, 0, 0)
    r1.pos, r1.phase, r1.bin_count, r1.carrying_kg = (40.0, 40.0), R.TO_DEPOT, 3, 60.0
    traffic.begin_tick(w, 0.5)
    agents.step_robot(w, 0, phys, 0.5)
    assert W.at(r0.pos, 5.0, 5.0) and r0.serving == 0
    _full(w, 1, (3.95, 10.0))
    assert transport_choice.self_carry_time(w, phys, 1) == pytest.approx(45.316, abs=1e-3)
    assert transport_choice.robot_service_time(w, phys, 1) == pytest.approx(secs)
    transport_choice.apply_reject_gate(w, phys)
    assert (w.pickers[1].phase is not P.WAITING) is carries
    assert w.pickers[0].phase is P.WAITING
