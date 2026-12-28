"""use_wait_est・early を、置いた世界で直に呼ぶ確かめ（書き手 daily-command-list-71）。

期待値は手計算。世界は tests/_world15.py の 60 × 40 m の垣根（畝間 2.5 m。通路 2 は中心 x = 5.0・
面 3.95 と 6.05）。機体 w132（幅 1.32・全長 2.023。横の範囲 1.5115）。摘む速さ 70 kg/h（0.35 kg = 18 s、
0.7 kg = 36 s、0.1 kg = 5.142857 s）。人 0.79 m/s、台 0.5 m/s、交換 10 s、重み 1.0。
回し方: cd R/implB/work2 && PYTHONPATH=. <python> -m pytest -q -p no:cacheprovider tests/test_use_71.py
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from src.sim_rt.state import P, R
from src.sim_rt import traffic
from src.sim_rt.traffic import decide, early, use_wait_est
from src.sim_rt.traffic.est import wait_est


def _world():
    w = W.lane_world(W.phys_fix(3, W.W132), r=1)
    assert w.traffic is not None and w.traffic.rules.regime == 3
    assert w.traffic.rules.band(0) == pytest.approx(1.5115)
    return w


def test_group_wait_person_finishes_or_never_leaves():
    """台は通路 2 の y = 5 にいて、y = 20 へ進む。人 1（面 3.95・y = 10）は、今の房の残り 0.35 kg だけ → 摘み終えた
    時 18 s。房が 10 → 10.5 → 11（各 0.7 kg）と続く人は、道の範囲（5〜20 ± 1.5115 = 3.4885〜21.5115）から出ない → 摘み終えた時
    36 × 3 + 1.0 ÷ 0.79 = 109.265823 s。"""
    w = _world()
    W.enter(w, 0, (5.0, 5.0))
    W.place(w, 1, (3.95, 10.0), kg=0.35)
    tr = w.traffic
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 5.0, 20.0, [1], []) == pytest.approx(18.0)
    W.walker(w, 1, 3.95, [10.0, 10.5, 11.0], 0.7, 0.0)
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 5.0, 20.0, [1], []) \
        == pytest.approx(109.265823, abs=1e-5)


def test_group_wait_person_coming_toward_the_car_is_never_waited_for():
    """③ 台は奥から入って y = 14、手前の y = 5 へ進む。人 1 は 10 → 11 → 12 → 13 と、台へ向かって摘み進む。13 は
    台から 1.0 m ≤ 1.5115 → 待っても解けない（∞）。向かい合う箱 2 つだけの組（0.845 × 2 + 1.32 = 3.01 > 2.5。
    人がいない）も ∞。箱 1 つだけ（0.3 + 1.32 + 0.845 = 2.465 ≤ 2.5）は、通れるので 0 s。
    仮定の人を足した並び: 残り 0.35 kg の人（左）だけなら 18 s。右に、残り 0.7 kg の仮定の人を足しても、
    この機体は 1 人でも通れないので、みな出る 36 s。"""
    w = _world()
    W.enter(w, 0, (5.0, 14.0), far=True)
    W.walker(w, 1, 3.95, [10.0, 11.0, 12.0, 13.0], 0.7, 0.0)
    tr = w.traffic
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 14.0, 5.0, [1], []) == math.inf
    w.ground.append(W.crate(0, (3.95, 9.0)))
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 14.0, 5.0, [], [9.0]) == 0.0
    w.ground.append(W.crate(1, (6.05, 9.0)))
    assert use_wait_est.group_wait_s(w, tr, 0, 2, 14.0, 5.0, [], [9.0]) == math.inf
    a = (wait_est.Person(8.0, "PICKING", W.RATE, 0.35), False)
    b = (wait_est.Person(8.0, "PICKING", W.RATE, 0.7), True)
    assert use_wait_est.group_wait_of(tr, 0, 14.0, 5.0, [a], []) == pytest.approx(18.0)
    assert use_wait_est.group_wait_of(tr, 0, 14.0, 5.0, [a, b], []) == pytest.approx(36.0)


@pytest.mark.parametrize("size,training,xc,face,spot", [
    ((0.60, 0.89), "vsp_r20", 4.0, 3.2, 22.795), (W.W132, "vsp_r25", 5.0, 3.95, 22.2285)])
def test_early_vehicle_waits_clear_of_the_bunch_its_partner_walks_back_to(
        size: tuple[float, float], training: str, xc: float, face: float, spot: float) -> None:
    """(h10) 満杯を待つ場所: 相手がこれから摘む範囲 = 今の位置・次に摘む房・見込んだ場所を、全部含む区間。
    よけてもらった人が次の相手になった形（1 台・幅 0.60 m・全長 0.89 m・畝間 2.0 m。横の範囲 0.89 ÷ 2 + 0.5 =
    0.945 m）。相手は、よけた先 y = 26.0 にいて、次の房 23.79 へ歩いて戻る（奥へ摘む人。房は 23.79・25.1・26.5）。
    配車が見込んだ場所は 25.1。区間は 23.79〜26.0 で、摘み終えた側の端は 23.79。
    - 台の待つ所 = 23.79 − 0.945 − 0.05 = 22.795。台は (4, 21.0) から 0.25 m/tick で、1.795 m = 8 tick 目に着き、
      その後は動かない（次の房から 0.995 m > 0.945 m。横の範囲の外）。
    - 相手は、2.21 m を 0.395 m/tick で歩き、6 tick 目に 23.79 に着いて摘み始める（台に止められない）。
    - 同じ形を、枝の機体 w132（幅 1.32 m・全長 2.023 m・畝間 2.5 m。横の範囲 1.5115 m）でも: 待つ所 = 23.79 −
      1.5115 − 0.05 = 22.2285（1.2285 m = 5 tick 目に着く）。小さい圃場の w132 kg10 vsp_r25 gate 2 8 の
      2,120〜2,200 s で、台が 24.18〜24.43 で待ち、人が 246 s 戻れなかった形。"""
    phys = W.phys_fix(3, size)
    w = W.lane_world(phys, training, r=1)
    W.enter(w, 0, (xc, 21.0))
    W.walker(w, 0, face, [23.79, 25.1, 26.5], 0.7, 0.0, phase=P.MOVING)
    r, p = w.robots[0], w.pickers[0]
    p.pos = (face, 26.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (face, 25.1)
    for n in range(1, 13):
        W.tick_with(w, phys, [0], n, target=p.pos)
        assert W.at(r.pos, xc, min(21.0 + 0.25 * n, spot)), n
        assert W.at(p.pos, face, max(26.0 - 0.395 * n, 23.79)), n
    assert p.phase is P.PICKING and w.traffic.asking.get(0, {}) == {}


def test_early_vehicle_ahead_of_its_partner_asks_the_partner_out():
    """early.job_of（(h10) の ②）: 試行 105 の場面。台 (5, 1.06) は相手 0（0.47 → 1.9。満杯まで 60 s）の先の側で、
    摘む範囲の横にいる。① 先で待つは、待つ所 3.4615 の横の人 1（2.31）が 65.197 s 失うので 125 s より大きい。
    ② 相手に道を空けてもらって手前の枕地へ出るは 62.714937 s → ②。行き先は手前の枕地 (5, 0)、出る道に相手が
    いるので ask_target、出ると決めた覚え early.leaving = (0, 0.0)。次の tick も同じ行き先（原理 3）。"""
    from src.sim_rt.traffic import early
    w = _world()
    W.enter(w, 0, (5.0, 1.06))
    W.walker(w, 0, 3.95, [0.47, 0.9, 1.4, 1.9], 0.7, w.box_kg - 70.0 / 60.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 1.9)
    W.place(w, 1, (6.05, 2.31))
    tr = w.traffic
    for _ in range(2):
        job = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
        assert job.D == pytest.approx((5.0, 0.0)) and job.early and job.ask and job.ask_target
        assert early.leaving(tr, 0) == (0, 0.0)


def test_ask_partner_option_runs_through_tick_by_tick():
    """(h10) の ② を、tick で進めて見る（試行 105 の場面。人 0・1 と台 0 を、engine と同じ順で 0.5 s ずつ）。
    流れだけを見る（tick の数は、動かして出た値に 1 tick の余裕を足した上限）:
    - 1 tick 目: ② を選ぶ。出ると決めた覚え (相手 0, 手前の枕地 0.0)。相手に、枕地 y = 0 まで頼む。
    - 8 tick 目まで: 相手は枕地へ出て（0.47 m。歩く 0.395 m/tick）、台も枕地 (5, 0) へ出る（1.06 m。0.25 m/tick で
      5 tick）。台が出たら、出ると決めた覚えも、頼みも消える。
    - 20 tick 目まで: 相手は元の所 (3.95, 0.47) へ戻って、摘んでいる。
    - その後: 相手の後ろは 0.47 − 1.5615 < 0 で枕地なので、台は入口 (5, 0) で待ち、相手が満杯で待ち始める
      （箱の残り 70 ÷ 60 kg = 60 s + 出て戻った分）まで、通路に入らない。相手でない人 1 は、1 度も動かない。"""
    phys = W.phys_fix(3, W.W132)
    w = W.lane_world(phys, r=1)
    W.enter(w, 0, (5.0, 1.06))
    W.walker(w, 0, 3.95, [0.47, 0.9, 1.4, 1.9], 0.7, w.box_kg - 70.0 / 60.0)
    r, p = w.robots[0], w.pickers[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 1.9)
    W.place(w, 1, (6.05, 2.31))
    tr = w.traffic
    W.tick_with(w, phys, [0, 1], 1, target=p.pos)
    assert early.leaving(tr, 0) == (0, 0.0) and tr.asking.get(0) == {0: 0.0}
    for n in range(2, 9):
        W.tick_with(w, phys, [0, 1], n, target=p.pos)
    assert W.at(r.pos, 5.0, 0.0) and tr.at.get(0) is None
    assert early.leaving(tr, 0) is None and not tr.asking.get(0)
    for n in range(9, 21):
        W.tick_with(w, phys, [0, 1], n, target=p.pos)
    assert W.at(p.pos, 3.95, 0.47) and p.phase is P.PICKING
    n = 20
    while p.phase is not P.WAITING and n < 200:
        n += 1
        W.tick_with(w, phys, [0, 1], n, target=p.pos)
        assert W.at(r.pos, 5.0, 0.0) and tr.at.get(0) is None, n
    assert p.phase is P.WAITING and 120 <= n <= 140
    assert W.at(w.pickers[1].pos, 6.05, 2.31)


def test_early_vehicle_ahead_goes_beyond_the_spot_to_the_far_headland():
    """(h10)「満杯を待つ場所」の ①（見込んだ場所の先で待つ。先が端を越える時は、その側の枕地の入口で待つ）。
    土台の 24 試行の試行 49（幅 0.60 m・畝間 2.0 m・1 台）で出た形: 受け渡しを終えた台 (4, 38.22) の手前に、次の
    相手（今の位置 37.5・次の房 38.0・見込んだ場所 39.26。満杯は先）。範囲 37.5〜39.26 の中 = 台は先の側。
    - ① 見込んだ場所の先 = 39.26 + 0.945 + 0.05 = 40.255 > 40 → 奥の枕地 (4, 40)。道のり 1.78 m。
      ②③ も、満杯までの見込み（房 0.7 kg ÷ 70 kg/h の 4 房と箱 20 kg。走る時間より長い）で頭打ちになり、
      見込みは 3 つとも同じ → (h5) の順（待つ → 回る → 道を空けてもらう）で ①。
    - 台は 0.25 m/tick で、1.78 m = 8 tick 目に (4, 40) に着き、その後は、入口の枕地で満杯を待つ（動かない）。
      出ると決めた覚えは無い（① は、出る候補でない）。
    - 相手は、台が離れる間に次の房 38.0 へ歩き、4 tick 目には摘んでいる。手計算（(p1)。4e 2026-12-23）: 機体の
      真横は 中心 ± 0.445。幅 0.60 m・畝間 2.0 m は、相手も真横へ入れない（1.0 − 0.30 = 0.70 < 0.75）。人が先に
      動く。1 tick 目（台 38.22。真横 37.775〜38.665）は、房 38.0 が真横の中 → 人は、端 37.775 の手前まで。
      台が 38.47 へ進むと、真横は 38.025 から → 2 tick 目から、房へ歩ける。1 tick 目に端まで詰めれば 2 tick 目、
      詰めなければ、37.5 から 0.5 m ÷ 0.395 = 2 tick で、3 tick 目に着く。遅くとも 4 tick 目には摘んでいる。
      人で待った秒 0。"""
    phys = W.phys_fix(3, (0.60, 0.89))
    w = W.lane_world(phys, "vsp_r20", r=1)
    W.enter(w, 0, (4.0, 38.22))
    W.walker(w, 0, 3.2, [38.0, 38.5, 39.0, 39.5], 0.7, 0.0, phase=P.MOVING)
    r, p = w.robots[0], w.pickers[0]
    p.pos = (3.2, 37.5)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 39.26)
    for n in range(1, 41):
        W.tick_with(w, phys, [0], n, target=p.pos)
        assert W.at(r.pos, 4.0, min(38.22 + 0.25 * n, 40.0)), n
        assert early.leaving(w.traffic, 0) is None, n
        if n >= 4:
            assert W.at(p.pos, 3.2, 38.0) and p.phase is P.PICKING, n
    assert W.stats(w).person_wait_s == 0.0


def test_group_wait_two_facing_people_with_a_crate_leave_the_range():
    """(h9)「箱があるから通れない組（人だけなら通れる）は、人が、その箱から 横の範囲 × 2 より離れるまで。人だけで
    通れない組（…向かい合う 2 人）は、人が道の範囲から出るまで」。幅 0.60 m・全長 0.89 m・畝間 2.0 m（横の範囲
    0.945）。人 1 人の横は通れる（0.9 + 0.60 = 1.5 ≤ 2.0）。向かい合う 2 人（0.9 + 0.60 + 0.9 = 2.4）・人と向かいの
    箱（0.9 + 0.60 + 0.864 = 2.364）は通れない。台は y = 5 → 20。道の範囲 4.055〜20.945。
    組: 左の人 A（y = 10、今の房の残り 0.35 kg = 18 s、次の房 12.5・25.0〈各 0.7 kg = 36 s〉）、右の人 B（y = 10.2、
    残り 0.7 kg = 36 s、次の房 30.0）、右の箱 (10.0)。A と B が向かい合うので、人だけで通れない組 → 2 人とも、
    道の範囲から出るまで: A = 18 + 2.5 ÷ 0.79 + 36 + 12.5 ÷ 0.79 = 72.987342 s、B = 36 + 19.8 ÷ 0.79 = 61.063291 s。
    早い順に除く: B を除いても A と向かいの箱で通れない → A も除いて、箱だけ（0.864 + 0.60 = 1.464）で通れる
    → 72.987342 s（A を「箱から離れるまで」= 18 + 2.5 ÷ 0.79 = 21.164557 s で見る作りなら、外れる）。"""
    w = W.lane_world(W.phys_fix(1, (0.60, 0.89)), "vsp_r20", r=1)
    tr = w.traffic
    assert tr.rules.band(0) == pytest.approx(0.945)
    a = (wait_est.Person(10.0, "PICKING", W.RATE, 0.35,
                         (wait_est.Stop(12.5, 0.7), wait_est.Stop(25.0, 0.7))), False)
    b = (wait_est.Person(10.2, "PICKING", W.RATE, 0.7, (wait_est.Stop(30.0, 0.7),)), True)
    assert use_wait_est.group_wait_of(tr, 0, 5.0, 20.0, [a, b], [(10.0, True)]) \
        == pytest.approx(72.987342, abs=1e-5)


def test_stuck_partner_vehicle_goes_out_to_the_cheaper_headland():
    """(h10)「通路の中にいて…相手が乗り物のために歩けずにいる時は、枕地へ出て、入口で待つ」「待つ入口・出る枕地は、
    (h5) と同じ見込みで比べる」。幅 0.38 m（w038。横の範囲 0.765）・畝間 2.0。台 (4, 33)、相手は (3.2, 35) を摘み、
    次は 35.5（奥へ）。満杯まで 100 s。相手は歩けずにいる（止められた tick = 今）。待つ所: 後ろ 35 − 0.765 − 0.05 =
    34.185、先 35.5 + 0.765 + 0.05 = 36.315。
    - 手前の枕地へ出る: 33 + 34.185 = 67.185 m ÷ 0.5 = 134.37 s → max(100, 134.37) = 134.37 s。
    - 奥の枕地へ出る（相手の横は、人 1 人なら通れる: 0.9 + 0.38 ≤ 2.0）: 7 + 3.685 = 10.685 m = 21.37 s →
      max(100, 21.37) = 100 s。→ 奥 (4, 40) へ出る（いつも摘み終えた側へ出る作りなら (4, 0) で外れる）。"""
    w = W.lane_world(W.phys_real("w038", "kg20"), "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 33.0))
    W.walker(w, 0, 3.2, [35.0, 35.5], 6000 * W.RATE, w.box_kg - 100 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 35.5)
    from src.sim_rt import traffic
    traffic.begin_tick(w, 0.5)
    w.traffic.blocked_tick[0] = w.traffic.tick
    assert w.traffic.rules.band(0) == pytest.approx(0.765)
    assert early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0).D == pytest.approx((4.0, 40.0))


def test_k_early_vehicle_outside_counts_the_wait_for_another_vehicle():
    """(h15)「通路に入る前も同じ: 止まる所までの間に、ほかの台のために通れない所があり、着く時にもまだ通れない
    見込みなら、その見込みを (h5) の道の見込みに入れて（台が失う時間との大きい方）…比べる」を、(h10) の待つ入口に。
    標準 κ3・畝間 2.0 m（すれ違えない）。台 0 は手前の枕地 (4, 0)。台 1 は通路 2 の (4, 10) で交換の残り 120 s。
    相手（人 0）は (3.2, 30) を摘み、次は 30.5（奥へ）。満杯まで 40 s。
    - 台 1 が離れるまで = 120 + 横の範囲 × 2 ÷ 速さ（約 4 s）≈ 124 s。手前の入口から: 台 1 の所の手前（約 8 m =
      約 16 s）で止まり、着いた後にまだ ≈ 108 s 待つ → 見込み ≈ 28.9 ÷ 0.5 + 108 ≈ 166 s。
    - 奥の入口から: 2 × 2.0 + 40 = 44 m 渡り、40 → 31.1 は台がいない → (44 + 8.9) ÷ 0.5 ≈ 105.8 s。
    → 奥の入口を選び、そこで入ってよい時を待つ（満杯まで 40 s > 入口から走る約 18 s）= 行き先 (4, 40)。
    （台 1 を見ない作りなら、手前は max(40, 57.8) = 57.8 s で、手前の入口 (4, 0) のまま。）"""
    from src.sim_rt import traffic
    w = W.lane_world(W.phys_fix(3, W.STANDARD3), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    assert w.traffic.rules.one_lane
    W.walker(w, 0, 3.2, [30.0, 30.5], 6000 * W.RATE, w.box_kg - 40 * W.RATE)
    r0, r1 = w.robots[0], w.robots[1]
    r0.pos, r0.serving, r0.phase, r0.goal = (4.0, 0.0), 0, R.TO_PICKUP, (3.2, 30.0)
    W.enter(w, 1, (4.0, 10.0))
    r1.phase, r1.busy_s = R.AT_PICKUP, 120.0
    traffic.begin_tick(w, 0.5)
    assert early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0).D == pytest.approx((4.0, 40.0))


def test_k_early_vehicle_inside_counts_the_wait_for_another_vehicle():
    """(h15) を (h10) の通路の中の待つ場所（①②③）の道にも（台が 2 台以上の時。入口の側と同じ形）。すれ違える世界
    （幅 0.38・横の範囲 0.765・畝間 2.0）で見る（すれ違えない世界では、同じ通路に 2 台が入る事は無い。(l1)）。
    相手（人 0）は (3.2, 10) を摘み、次は 10.5（奥へ）、満杯まで 60 s。台 0 は相手の先の側 (4, 11)（見込んだ場所の先の
    待つ所 10.5 + 0.815 = 11.315 より手前）。台 1 は (4, 12) で、人 3 (4.8, 12) と荷役中（残り 120 s）。
    - ① 先の待つ所へ: 台 1・人 3 の横の範囲の始まり 12 − 0.765 = 11.235 で止まる。そこまで 0.47 s。台 1 が離れるまで
      120 s 以上 → 119.5 s 以上待つ → 見込みは 120 s 以上。奥の枕地へ出る道も、同じ台 1 を越える → 120 s 以上。
    - 手前の枕地へ出て（相手 1 人の横は、寄れば通れる: 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0）、同じ入口から相手の後ろ
      10 − 0.815 = 9.185 へ入り直す: 11 + 9.185 = 20.185 m = 40.4 s、台 1 の所へは行かない → max(60, 40.4) = 60 s。
      → これを選ぶ（台 1 を見ない作りなら、① も 60 s で、同じなら ① が先）。"""
    from src.sim_rt import traffic
    from src.sim_rt.traffic import decide
    w = _n12_two(11.0, 12.0, 120.0, 60.0, 10.0, 10.5, False)
    traffic.begin_tick(w, 0.5)
    early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0)
    assert decide.current(w.traffic, 0, "spot")[:3] == ("go_round", 0.0, 0.0)


def _m4_scene(yr: float, ys: list[float], fill: float, r: int = 1):
    """m4 の場面（READ71 の 2e の置き方から）: w132・通路 2（中心 4.0）・畝の長さ 40 m。台 0 は (4, yr) で、相手
    （人 0、面 3.2）の満杯（fill s 後）を待つ。ほかの人は終わり。"""
    from src.sim_rt.state import P, R
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20", r=r) if r > 1 else W.lane_world(W.phys_fix(1, W.W132), "vsp_r20")
    for q in w.pickers:
        q.phase = P.DONE
    r0 = w.robots[0]
    r0.serving = None
    W.enter(w, 0, (4.0, yr))
    W.walker(w, 0, 3.2, ys, 6000 * W.RATE, w.box_kg - fill * W.RATE)
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, (3.2, ys[-1])
    return w


def test_m4_1_keeps_waiting_compares_both_headlands() -> None:
    """READ71 の 1・5（(h10)「出る枕地は (h5) と同じ見込みで比べる」）。台 17、相手 12 → 12.5（手前）、満杯まで 600 s。
    人 1 (4.8, 15.4) は奥へ歩こうとして、台に止められている（台から 1.6 m ≤ 横の範囲 1.5115 + 1 歩）。
    比べは (h5) と同じ見込み（max(満杯まで, …) + 人 × 重み + (h7) の戻る時間。w132 なので戻る時間が付く）:
    - 奥へ出る道は空: max(600, (23 + 27.5) ÷ 0.5 = 101) = 600 + 戻る 135 s（entry_return_s）→ 735 s。
    - 手前へ出る道は、相手のいる側: 相手に道を空けてもらう。max(600, (17 + 12.5) ÷ 0.5 = 59) + 人が失う 77.213 s
      （相手 = 歩く 12 ÷ 0.79 = 15.190 + 待つ 34 − ((5 − 1.5115) ÷ 0.5 − 1 + 15.190) = 12.833 + 戻る 15.190 = 43.213、
      人 1 = 歩く 19.494 + 待つ 14.506 = 34.0）+ 戻る 25 s（entry_return_s）= 702.21 s → 手前 (0)、通り方 ask。
      （人が失う秒が 110 s を超えない限り、手前。満杯までを 0 とし戻る時間も無い比べでは、59 + 77.213 > 101 で奥。）
    直す前（m4 の前）は、近い枕地（手前）だけを見て、相手を越えられないと見て ∞ → 出ない（None）。"""
    from src.sim_rt.state import P
    from src.sim_rt.traffic import early, core
    w = _m4_scene(17.0, [12.0, 12.5], 600.0)
    W.walker(w, 1, 4.8, [14.0, 18.0], 100.0, 0.0)
    p = w.pickers[1]
    p.i, p.phase, p.pos, p.pick_left = 1, P.MOVING, (4.8, 15.4), 0.0
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 17.0, core.fill_s(w, tr, 0), 2.0) == (0.0, "ask")


@pytest.mark.parametrize("phase", ["SELF_TO_DEPOT", "SELF_RETURN"])
def test_m4_2_keeps_waiting_counts_a_person_carrying_a_crate(phase: str) -> None:
    """READ71 の 2（「台の横の範囲のために歩けずにいる、相手でない人」に、自分で箱を運ぶ人も入る）。台 18、相手 22 →
    22.5（奥）、満杯まで 600 s。人 1 (4.8, 19.6)（台の奥の側）は自分で運ぶ途中で、台に止められている（台から 1.6 m）。手前へ出る道
    は空: (18 + 22.5) ÷ 0.5 = 81 s < 600 → 手前 (0) へ。直す前は MOVING でない人を数えず None。"""
    from src.sim_rt.state import P
    from src.sim_rt.traffic import early
    w = _m4_scene(18.0, [22.0, 22.5], 600.0)
    W.place(w, 1, (4.8, 19.6), phase=getattr(P, phase))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 18.0, 600.0, 2.0) == (0.0, "none")


def test_m4_3_keeps_waiting_counts_a_vehicle_crossing_through_the_aisle() -> None:
    """READ71 の 3（「入口で待つ台…行き先がほかの通路なら、通り抜ける時間」）。台 0 は 18、相手 22 → 22.5、満杯まで
    600 s。台 1 は通路 2 の入口 (4, 0) で待つ（tr.waits）。行き先は、ほかの通路の人 1 (7.2, 38)。
    待たせる台の見込み = 通り抜ける 40 ÷ 0.5 = 80 s。手前へ出て戻る = (18 + 22.5) ÷ 0.5 = 81 s。600 > 81 + 80 → 手前へ。
    直す前は、行き先がこの通路の台だけを数え None。"""
    from src.sim_rt.state import P, R
    from src.sim_rt.traffic import early
    w = _m4_scene(18.0, [22.0, 22.5], 600.0, r=2)
    r1 = w.robots[1]
    W.place(w, 1, (7.2, 38.0), phase=P.WAITING)
    r1.pos, r1.phase, r1.goal, r1.serving = (4.0, 0.0), R.TO_PICKUP, None, 1
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.waits[1] = (tr.at[0], tr.tick, tr.tick)
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 18.0, 600.0, 2.0) == (0.0, "none")


def _t7_stuck_scene(yr: float, py: float, fill: float, car1_y: float | None = None):
    """相手が乗り物のために歩けずにいる時（(h10) の is_stuck の枝）の場面。w132（横の範囲 1.5115・人 1 人の横も
    通れない。(h7) の戻る時間が付く機体）・畝間 2.0・通路 2（中心 4.0）・畝の長さ 40 m・拠点は手前の側（y = 0）。
    台 0 は (4, yr)（相手の後ろ = 摘み終えた側）。相手（人 0）は (3.2, py) を摘み、次は py + 0.5（奥へ）、満杯まで
    fill s、止められた tick = 今。car1_y があれば、台 1 が同じ通路の (4, car1_y) で交換の残り 300 s。"""
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20", r=2 if car1_y is not None else 1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, yr))
    if car1_y is not None:
        r1 = w.robots[1]
        r1.pos, r1.phase, r1.busy_s, r1.serving = (4.0, car1_y), R.AT_PICKUP, 300.0, None
        w.traffic.at[1] = w.traffic.at[0]                  # 台 1 は、同じ通路の中（W.enter は、台のいる通路へ入れない）
    W.walker(w, 0, 3.2, [py, py + 0.5], 6000 * W.RATE, w.box_kg - fill * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, py + 0.5)
    traffic.begin_tick(w, 0.5)
    w.traffic.blocked_tick[0] = w.traffic.tick
    return w


def test_t7_stuck_partner_vehicle_counts_the_wait_for_another_vehicle_on_the_way_out() -> None:
    """(h15)「出る道で台が失う時間は、ほかの台のために待つ見込みとの大きい方」を、(h10) の相手が歩けずにいる時の、
    出る枕地の比べに。台 0 (4, 5)、相手 (3.2, 20) → 20.5、満杯まで 100 s。待つ所: 後ろ 20 − 1.5115 − 0.05 = 18.4385、
    先 20.5 + 1.5615 = 22.0615。
    - 台 1 がいない時: 手前 = (5 + 18.4385) ÷ 0.5 = 46.877 → max(100, 46.877) + 戻る 18.4385 ÷ 0.5 = 36.877 →
      136.877 s。奥は (35 + 17.9385) ÷ 0.5 = 105.877 s に、戻る 17.9385 ÷ 0.5 + 40 ÷ 0.5 = 115.877 s だけで 221.754 s
      を超える → 手前 (4, 0)。
    - 台 1 が (4, 2) で交換の残り 300 s: 離れるまで 300 + 2 × 1.5115 ÷ 0.5 = 306.046 s。手前へ出る道は、台 1 の
      手前 2 + 1.5115 + 全長の半分 1.0115 = 4.523 で止まる。そこまで 0.477 m = 0.954 s → 着いた後に 305.092 s 待つ
      → 手前 = max(100, 46.877 + 305.092) + 36.877 = 388.846 s > 奥（台 1 を越えない）。→ 奥 (4, 40)。
      （ほかの台を待つ見込みを入れない作りなら、手前は 136.877 s のままで (4, 0)。）"""
    w = _t7_stuck_scene(5.0, 20.0, 100.0)
    assert early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0).D == pytest.approx((4.0, 0.0))
    w = _t7_stuck_scene(5.0, 20.0, 100.0, car1_y=2.0)
    assert early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0).D == pytest.approx((4.0, 40.0))


def test_t7_stuck_partner_vehicle_counts_the_way_back_to_the_entrance() -> None:
    """(h7)「入口選びに、戻る時間（用を済ませた所 → その入口。拠点の側でなければ + ほかの通路を 1 本渡る時間）を
    足す」を、(h10) の相手が歩けずにいる時の、出る枕地の比べに。台 0 (4, 22)、相手 (3.2, 35) → 35.5、満杯まで
    100 s。待つ所: 後ろ 35 − 1.5615 = 33.4385、先 35.5 + 1.5615 = 37.0615。人が失う時間の重みは 0.1。
    - 手前（拠点の側）: (22 + 33.4385) ÷ 0.5 = 110.877 s（出る道に人はいない）→ max(100, 110.877) = 110.877、
      + 戻る 33.4385 ÷ 0.5 = 66.877 → 177.754 s。
    - 奥: (18 + 2.9385) ÷ 0.5 = 41.877 s。相手に道を空けてもらう（相手のいる側へ出る道。間に合うように頼むので
      台の遅れ 0）。相手が失う秒 p は、畝の残り 5 m と横の範囲の分を往復するだけ（≈ 20 s。108 s 未満なら何でも）→
      max(100, 41.877) + 0.1 p = 100 + 0.1 p、+ 戻る 2.9385 ÷ 0.5 + 40 ÷ 0.5 = 85.877 → 185.877 + 0.1 p s。
    → 戻る時間を入れると手前 (4, 0)（177.754 < 185.877 + 0.1 p）。入れない作りなら、110.877 > 100 + 0.1 p で
      奥 (4, 40)。"""
    import dataclasses
    w = _t7_stuck_scene(22.0, 35.0, 100.0)
    w.traffic.rules = dataclasses.replace(w.traffic.rules, weight=0.1)
    assert w.traffic.rules.regime == 3
    assert early.job_of(w, w.traffic, 0, w.pickers[0].pos, 2.0).D == pytest.approx((4.0, 0.0))


def _n3_two_ticks(monkeypatch, weight: float):
    """台 (4, 17)、相手 (3.2, 12) → 12.5（手前の側）、満杯まで 600 s、w132、重み weight。決めた tick は、_keeps_waiting を
    (手前 0, "wait") と置く（出ると決める所の比べは、ここでは見ない）。次の tick は、置かずに、_still_out の比べのまま。"""
    import dataclasses
    w = _m4_scene(17.0, [12.0, 12.5], 600.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.rules = dataclasses.replace(tr.rules, weight=weight)
    monkeypatch.setattr(early, "_keeps_waiting", lambda *a: (0.0, "wait"))
    j1 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    monkeypatch.setattr(early, "_keeps_waiting", lambda *a: None)
    traffic.begin_tick(w, 0.5)
    j2 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    return tr, j1, j2


def test_n3_vehicle_going_out_to_wait_does_not_ask_on_the_next_tick(monkeypatch) -> None:
    """(h10)「出ると決めたら、枕地へ出るまで選び直さない」。ほかを待たせるので出ると決めた台の通り方は、頼む前なら毎 tick、
    「満杯までに間に合う」通り方だけを、出る枕地を選ぶ時と同じ見込み（early_way_cost + (h7) の戻る時間）で比べる（一覧 65・82）。
    ここでは「待つ」も満杯までに間に合い、見込みも小さい場面で、決めた「待つ」が、訳なく次の tick に「頼む」へ替わらない事を見る。
    場面: w132・畝間 2.0（通路 2 の中心 4.0）・畝の長さ 40 m。台 0 は (4, 17) で、相手（人 0。面 3.2 の 30.0 → 30.5、
    満杯まで 600 s）を待つ。人 1 は (3.2, 8.0) で、残り 30 s の房を摘み、その後の房は無い（手前 0 へ出る道の上）。
    決めた tick は、_keeps_waiting を (手前 0, "wait") と置く（ほかを待たせるので出ると決めた。slot OTHERS）。
    次の tick の比べ（手前 0 へ出る。道のり 17 + 30.5 = 47.5 m → 95 s。満杯まで 600 s。入口の台は無い）:
    - 待つ: 人 1 は 30 s で摘み終えて離れる。台が人 1 の横の範囲の始まり 8 + 1.5115 = 9.5115 に着くまで
      (17 − 9.5115) ÷ 0.5 = 14.977 s → 台が失う 30 − 14.977 = 15.023 s。間に合う: 600 > max(95 + 15.023, 0)。
      見込み = max(600, 95 + 15.023) = 600 s（+ 戻る時間）。
    - 頼む: 台は失わない、人 1 が失う秒 > 0（枕地へ歩いて出て、戻る）。見込み = max(600, 95) + 人が失う × 1.0 > 600 s
      （+ 同じ戻る時間）。
    → 待つの方が小さい。期待: 決めた tick も、次の tick も、Job は ask = False、覚えの通り方は "wait"。"""
    import dataclasses
    w = W.lane_world(W.phys_fix(1, W.W132), "vsp_r20")
    for q in w.pickers:
        q.phase = P.DONE
    r0 = w.robots[0]
    r0.serving = None
    W.enter(w, 0, (4.0, 17.0))
    W.walker(w, 0, 3.2, [30.0, 30.5], 6000 * W.RATE, w.box_kg - 600 * W.RATE)
    W.place(w, 1, (3.2, 8.0), kg=30 * W.RATE)
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, (3.2, 30.5)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr.rules.weight == pytest.approx(1.0)
    monkeypatch.setattr(early, "_keeps_waiting", lambda *a: (0.0, "wait"))
    j1 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert decide.committed(tr, 0, early.OTHERS) == 0
    monkeypatch.setattr(early, "_keeps_waiting", lambda *a: None)
    seen = []
    real = early._in_time
    monkeypatch.setattr(early, "_in_time", lambda *a: seen.append(a) or real(*a))
    traffic.begin_tick(w, 0.5)
    j2 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert j1.D == j2.D == pytest.approx((4.0, 0.0))
    assert (j1.ask, j1.must_ask) == (j2.ask, j2.must_ask) == (False, False)
    assert decide.committed(tr, 0, early.WAY) == (0.0, 0, "wait", False)
    wait = [a for a in seen if a[3] == 0.0]                 # 待つ: (満杯まで, 走る秒, 台が失う, 人が失う, 入口の台)
    assert len(wait) == 1 and wait[0][:3] == pytest.approx((600.0, 95.0, 15.023)) and wait[0][4] == []
    assert all(real(*a) for a in seen)                      # 待つも頼むも、満杯までに間に合う


def test_n3_going_out_switches_to_ask_when_asking_is_smaller(monkeypatch) -> None:
    """同じ場面で重み 1.0: 頼む = 600 + 43.213 + 25 = 668.213 s < 待つ（6077 s 以上）→ 頼む前なので、次の tick に
    「頼む」へ替わる（一覧 65 の「頼む前なら毎 tick 比べる」）。期待: 決めた tick は ask = False、次の tick は
    ask = must_ask = True、覚えの通り方は "ask"（まだ頼んでいない）。"""
    tr, j1, j2 = _n3_two_ticks(monkeypatch, 1.0)
    assert j1.D == j2.D == pytest.approx((4.0, 0.0))
    assert (j1.ask, j1.must_ask) == (False, False)
    assert (j2.ask, j2.must_ask) == (True, True)
    assert decide.committed(tr, 0, early.WAY) == (0.0, 0, "ask", False)


def _held_scene(size: tuple[float, float]):
    """一覧 73 の場面: 畝間 2.0（通路 2 の中心 4.0・面 3.2 と 4.8）。台 0 は (4, 10) で TO_PICKUP、相手は人 1、道は 40 まで
    （相手を通り越す）。人 1 は (3.2, 11.3) の房を 4 s 摘み、次は台の方の房 10.6（4 s）。人 2 は (4.8, 11.3) で 3000 s 摘む。"""
    w = W.lane_world(W.phys_fix(1, size), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 10.0))
    W.walker(w, 1, 3.2, [11.3, 10.6], 4 * W.RATE, w.box_kg - 30 * W.RATE)
    W.place(w, 2, (4.8, 11.3), kg=3000 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.2, 11.3)
    return w


@pytest.mark.parametrize("size, band, held, stops", [
    ((0.60, 0.80), 0.9, 3000.0, True),          # 体が入らない（2.0 ÷ 2 − 0.30 = 0.70 < 摘む人の端 0.75）
    ((0.38, 0.53), 0.765, 8.886076, False),     # 体が入る（1.0 − 0.19 = 0.81 ≥ 0.75）
])
def test_73_held_estimate_sees_the_partner_as_the_partner(size, band, held, stops) -> None:
    """(h15) cars._held_s の見込みは、組の中の向かう相手を、世界の歩き（core.person_hit: pid == r.serving なら、道が
    相手を通り越すかを見ずに、向かう相手）と同じに見る（loss.leg とも同じ。一覧 73）。
    組 [人 1, 人 2] で止まる（向かい合う 2 人）。組の手前は 11.3 − 横の範囲。
    - w060: 人 1 は 11.3 → 10.905 → 10.6 と歩く。10.6 は、手前 10.4 の台の中心から 0.2 m < 全長 ÷ 2 = 0.4 で、体が入らない
      機体の真横 → 世界で止まる（person_hit が [0]）。人 1 は離れないので、組は人 2 が摘み終えた時 3000 s に解ける。
      （相手を渡さないと、人 1 はほかの人と同じに見られ、台の横へ寄る歩きでも止められないと見て、摘み終えて
      離れる 4 + 0.7 ÷ 0.79 + 4 = 8.886 s になる。）
    - w038: 体が入るので、人 1 は止まらない → 8.886 s（相手を渡しても、渡さなくても同じ）。"""
    from src.sim_rt.traffic import cars
    from src.sim_rt.traffic.core import key_of, person_hit
    w = _held_scene(size)
    tr = w.traffic
    assert tr.rules.band(0) == pytest.approx(band)
    k = key_of(tr.rules, w.lane_pitch, w.pickers[1].pos)
    ys, why, who, gy, _qs, _hy = cars._sweep(w, tr, 0, k, 10.0, 40.0, 40.0, dry=True)
    assert (why, sorted(who), gy) == ("person", [1, 2], [])
    assert cars._held_s(w, tr, 0, k, ys, 40.0, who, gy, frozenset()) == pytest.approx(held, abs=1e-5)
    w.robots[0].pos = (4.0, 11.3 - band)
    assert person_hit(w, tr, 1, (3.2, 11.3), (3.2, 10.905), (3.2, 10.6)) == []
    assert person_hit(w, tr, 1, (3.2, 10.905), (3.2, 10.6), (3.2, 10.6)) == ([0] if stops else [])


def test_n3_stuck_partner_vehicle_asks_the_partner_from_the_first_tick() -> None:
    """(h10)「相手のいる側へ出る道は、② と同じに、相手が道を空けて失う時間を見込みに入れ」「枕地へ出る道では、すぐ
    頼む」。test_t7_…wait_for_another_vehicle_on_the_way_out の 2 つ目の場面（台 0 (4, 5)、相手 20 → 20.5 が歩けない、
    台 1 が (4, 2) で交換の残り 300 s）: 手前 388.846 s > 奥 → 奥 (4, 40) へ、相手の横を道を空けてもらって出る
    （w132 は人 1 人の横も通れない）。期待: 決めた tick の Job から、ask・must_ask・ask_target（相手に頼める）が真。
    次の tick も同じ。（初めの tick に ask_target を立てない作りでは、1 tick 目は相手に頼めない。）"""
    w = _t7_stuck_scene(5.0, 20.0, 100.0, car1_y=2.0)
    tr = w.traffic
    j1 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    traffic.begin_tick(w, 0.5)
    tr.blocked_tick[0] = tr.tick
    j2 = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert j1.D == j2.D == pytest.approx((4.0, 40.0))
    assert (j1.ask, j1.must_ask, j1.ask_target) == (j2.ask, j2.must_ask, j2.ask_target) == (True, True, True)


def _n6_scene(yr: float = 5.9985):
    """READ の e2 の場面（V5r の 7 件の形）: w132（横の範囲 1.5115）・畝間 2.5 m・通路の中心 5.0・畝の長さ 40 m。
    台 0 は (5, yr) にいる（① の「頼んで進む」で、先の待つ所 7.56 − 1.5615 = 5.9985 へ。既定は、着いた所）。相手
    （人 0）は (3.95, 9.0) から y が減る向きに摘み、次は 7.56、満杯まで 100 s。人 1 は (6.05, 7.5) で、次の房 4.0
    へ歩こうとして、台の横の範囲のために歩けない（台 5.9985 から 1.5015 m ≤ 1.5115 + 1 歩）。覚え =
    ("beyond_ask", None, None, 0)。"""
    w = W.lane_world(W.phys_fix(3, W.W132), "vsp_r25", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (5.0, yr))
    W.walker(w, 0, 3.95, [9.0, 7.56], 6000 * W.RATE, 0.0)
    W.walker(w, 1, 6.05, [4.0], 6000 * W.RATE, 0.0)
    a, q, r = w.pickers[0], w.pickers[1], w.robots[0]
    a.pos = (3.95, 9.0)
    q.pos, q.phase = (6.05, 7.5), P.MOVING
    a.crate_kg = w.box_kg - 100.0 * a.rate_kg_s
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 7.56)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    decide.commit(tr, 0, early.SPOT, ("beyond_ask", None, None, 0))
    return w


def test_n6_vehicle_that_asked_its_way_ahead_goes_out_when_it_holds_a_person() -> None:
    """(h10)「中で満杯を待つ間に、ほかを待たせる時は、枕地へ出て、入口で待つ」「出ると決めたら、枕地へ出るまで選び
    直さない」（選び直さないのは、出ると決めた時だけ）。① で頼んで進み、待つ所 5.9985 に着いた台。
    - 待たせる: 人 1（相手でない・MOVING・止められた・台から 1.5015 m・いちばん近い台）。
    - 手前 (5, 0) へ出る: 出る道 5.9985 m に人・箱はいない（人 1 は台の奥の側）→ 通り方 none、人が失う 0。戻って
      来るまで (5.9985 + 7.56) ÷ 0.5 = 27.117 s。奥 (5, 40) へは相手の横を通る（w132 は人 1 人の横も通れない）上に、
      (34 + 32.44) ÷ 0.5 = 132.88 s で大きい → 手前。
    - 満杯まで 100 s > 27.117 s → 出る: 行き先 (5, 0)、覚え (held, 0, none, 0)。
    （① の覚えを「出ると決めた」と同じに扱う作りでは、条件を見ず、行き先は手前に出ない。）"""
    w = _n6_scene()
    tr = w.traffic
    j = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert j.D == pytest.approx((5.0, 0.0))
    assert decide.committed(tr, 0, early.SPOT) == (early.HELD, 0.0, "none", 0)


def test_n6_vehicle_asking_its_way_ahead_does_not_choose_again() -> None:
    """(h5)「頼んだら、そこを通り終えるまで（① では、待つ所に着くまで）替えない」: 上と同じ場面で、台がまだ待つ所に
    着く前（(5, 6.5)。待つ所 5.9985 まで 0.5015 m。その間に人はいない〈人 1 は台の後ろの 7.5〉。だれにも頼んで
    いない）なら、人 1 が歩けなくても（台から 1.0 m）、ほかを待たせる時の条件を見ず、① の覚えのまま、待つ所
    (5, 5.9985) へ進む。（着く前でも条件を見る作りでは、手前へ出て戻る (6.5 + 7.56) ÷ 0.5 = 28.12 s < 100 s で
    (5, 0) へ向きを変える。）"""
    w = _n6_scene(6.5)
    tr = w.traffic
    j = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert j.D == pytest.approx((5.0, 5.9985))
    assert decide.committed(tr, 0, early.SPOT) == ("beyond_ask", None, None, 0)


def _n7_scene(fill: float):
    """w132（横の範囲 1.5115。待つ所は房から 1.5615）・畝間 2.5 m・通路の中心 5.0・畝の長さ 40 m・拠点は手前。相手
    （人 0）は左の面 (3.95, 20.0) から奥へ摘み、先の端は 24.0（見込んだ場所）、満杯まで fill s。① の待つ所 =
    24.0 + 1.5615 = 25.5615。"""
    w = W.lane_world(W.phys_fix(3, W.W132), "vsp_r25", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    return w


def test_n7_vehicle_asking_its_way_ahead_keeps_going_until_it_reaches_the_place() -> None:
    """(h5)「頼んだら、そこを通り終えるまで（① では、待つ所に着くまで）替えない」。台 0 は (5, 22.5) で、① の待つ所
    25.5615 へ「頼んで進む」途中（覚え ("beyond_ask", None, None, 0)）。道を空けた人 1 は、空け終えて (6.05, 27.13)
    に立つ（頼みは空）。人 2 は台の後ろ (6.05, 21.0) で、次の房 22.0 へ歩けない（ほかを待たせる形）。満杯まで 300 s。
    - まだ待つ所に着いていない（22.5 < 25.5615）→ ほかを待たせる時の条件は見ない。① のまま、行き先 (5, 25.5615)。
    （着く前でも、頼みが空なら条件を見る作りでは、手前へ出て戻る (22.5 + 24.0) ÷ 0.5 = 93 s < 300 s で、(5, 0) へ
      向きを変える。）"""
    w = _n7_scene(300.0)
    W.enter(w, 0, (5.0, 22.5))
    W.walker(w, 0, 3.95, [20.0, 24.0], 6000 * W.RATE, 0.0)
    a = w.pickers[0]
    a.crate_kg = w.box_kg - 300.0 * a.rate_kg_s
    W.walker(w, 1, 6.05, [24.0], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 6.05, [22.0], 6000 * W.RATE, 0.0)
    q1, q2, r = w.pickers[1], w.pickers[2], w.robots[0]
    q1.pos = (6.05, 27.13)
    q2.pos, q2.phase = (6.05, 21.0), P.MOVING
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 24.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[2] = tr.tick
    decide.commit(tr, 0, early.SPOT, ("beyond_ask", None, None, 0))
    j = early.job_of(w, tr, 0, a.pos, 2.0)
    assert j.D == pytest.approx((5.0, 25.5615))
    assert decide.committed(tr, 0, early.SPOT) == ("beyond_ask", None, None, 0)


def test_n7_vehicle_coming_in_from_the_far_headland_goes_to_the_place() -> None:
    """(h10)「出た後は…ちょうど着くように入り直す」。「先にいれば、今いる所で待つ」は、受け渡しの後に通路の中に残った
    台の話で、枕地から入って来た台には当てない（判断と采配の決め 2026-12-23）。台 0 は奥の枕地 (5, 40) から、相手
    （満杯まで 100 s）の先の側へ入る。入った後 (5, 39.75) でも、① の待つ所 25.5615 まで進む: ① の見込み =
    max(100, (39.75 − 25.5615) ÷ 0.5 = 28.377) = 100 s（ほかに人はいない）。着いた後は、残った台と同じ。
    期待: 入った tick の行き先 (5, 25.5615)。着いた tick に、入って来た台の覚えが解ける。（当てる作りでは、行き先は今いる所 (5, 39.75)。）"""
    w = _n7_scene(100.0)
    r = w.robots[0]
    W.enter(w, 0, (5.0, 39.75), far=True)
    W.walker(w, 0, 3.95, [20.0, 24.0], 6000 * W.RATE, 0.0)
    a = w.pickers[0]
    a.crate_kg = w.box_kg - 100.0 * a.rate_kg_s
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 24.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    k = tr.at.pop(0)                                       # 入る前（奥の枕地の上）: 枕地から入る台の覚えが付く
    r.pos = (5.0, 40.0)
    early.job_of(w, tr, 0, a.pos, 2.0)
    r.pos = (5.0, 39.75)
    tr.at[0] = k                                           # 入った
    j = early.job_of(w, tr, 0, a.pos, 2.0)
    assert j.D == pytest.approx((5.0, 25.5615))
    r.pos = (5.0, 25.5615)                                 # 着いた: 覚えを解き、後は、残った台と同じ
    early.job_of(w, tr, 0, a.pos, 2.0)
    assert decide.committed(tr, 0, early.CAME) is None


def test_n8_vehicle_coming_in_keeps_going_after_its_partner_changes() -> None:
    """(h10)「ちょうど着くように入り直す」。枕地から入った事の覚えは、相手でなく、入った事そのもの（判断と采配の決め
    2026-12-23。hand_over〈w132〉で、受け渡しの前に通路の中で相手が替わる事が在る）。台 0 は奥の枕地 (5, 40) で、
    人 1（(3.95, 30.0) → 32.0 を摘む）へ向かうと決めて入り、(5, 39.75) で相手が人 0（20.0 → 24.0、満杯まで 100 s）
    に替わる。人 0 の見込んだ場所の先 = 24.0 + 1.5615 = 25.5615 は、台の先（進む向き）の側。
    期待: 替わった後も、入って来た台として ① の待つ所 (5, 25.5615) へ進む（① = max(100, (39.75 − 25.5615) ÷ 0.5 =
    28.377) = 100 s）。（相手と結んで覚える作りでは、残った台と見て、今いる所 (5, 39.75) で待つ。）"""
    w = _n7_scene(100.0)
    r = w.robots[0]
    W.enter(w, 0, (5.0, 39.75), far=True)
    W.walker(w, 0, 3.95, [20.0, 24.0], 6000 * W.RATE, 0.0)
    W.walker(w, 1, 3.95, [30.0, 32.0], 6000 * W.RATE, 0.0)
    a, b = w.pickers[0], w.pickers[1]
    a.crate_kg = w.box_kg - 100.0 * a.rate_kg_s
    b.crate_kg = w.box_kg - 100.0 * b.rate_kg_s
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (3.95, 32.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    k = tr.at.pop(0)                                       # 入る前（奥の枕地の上）
    r.pos = (5.0, 40.0)
    early.job_of(w, tr, 0, b.pos, 2.0)
    r.pos = (5.0, 39.75)
    tr.at[0] = k                                           # 入った
    r.serving, r.goal = 0, (3.95, 24.0)                    # 受け渡しの前に、相手が替わる
    j = early.job_of(w, tr, 0, a.pos, 2.0)
    assert j.D == pytest.approx((5.0, 25.5615))


def test_n8_vehicle_that_reached_the_place_looks_again_while_its_ask_remains() -> None:
    """(h5)「通り終えるまで」は、① では待つ所に着くまで。着いた後は (h10)「ほかを待たせる時は、枕地へ出て、入口で
    待つ」を見る（頼んだ人への頼みが残っていても。① の台は頼んだ人の手前で止まり、通り越さないので、頼みは消えない）。
    w132・畝間 2.5・通路の中心 5.0。相手（人 0）は (3.95, 25.0) から奥へ摘み、先の端 27.0、満杯まで 300 s。① の待つ所
    = 27.0 + 1.5615 = 28.5615（見込みが遠のいて、ここへ着いた）。台 0 はそこに着き、頼み {人 1: 30.12} が残る（人 1 は
    空けて (6.05, 30.12) に立つ）。人 2 は台の後ろ (6.05, 27.2) で、次の房 26.0 へ歩けない（台から 1.3615 m）。
    - 奥 (5, 40) へ出る: 道のり 11.4385 + 13.0 = 24.4385 m = 48.877 s。途中の人 1（もう空けた所に立つ）に、もう一度
      空けてもらう（往復の歩きは、畝の残り 9.88 m と横の範囲の分を超えない）。手前は 55.5615 m = 111.123 s に、相手と
      人 2 を越える分が付くので、奥の方が小さい。どちらでも、満杯まで 300 s の方が大きい → 出る。
    期待: 覚えが (held, …) になり、行き先は枕地（y = 0 か 40）。（頼みが残る間は見ない作りでは、① のまま (5, 28.5615)。）"""
    w = _n7_scene(300.0)
    W.enter(w, 0, (5.0, 28.5615))
    W.walker(w, 0, 3.95, [25.0, 27.0], 6000 * W.RATE, 0.0)
    a = w.pickers[0]
    a.crate_kg = w.box_kg - 300.0 * a.rate_kg_s
    W.walker(w, 1, 6.05, [29.0], 6000 * W.RATE, 0.0)
    W.walker(w, 2, 6.05, [26.0], 6000 * W.RATE, 0.0)
    q1, q2, r = w.pickers[1], w.pickers[2], w.robots[0]
    q1.pos = (6.05, 30.12)
    q2.pos, q2.phase = (6.05, 27.2), P.MOVING
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 27.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[2] = tr.tick
    tr.displaced[1] = (6.05, 29.0)
    tr.asking[0] = {1: 30.12}
    tr.ask[1] = (0, tr.tick, 30.12)
    decide.commit(tr, 0, early.SPOT, ("beyond_ask", None, None, 0))
    j = early.job_of(w, tr, 0, a.pos, 2.0)
    kept = decide.committed(tr, 0, early.SPOT)
    assert kept[0] == early.HELD and j.D[1] in (0.0, 40.0), (kept, j.D)


def test_n9_vehicle_left_in_the_aisle_after_a_handover_goes_back_to_the_spot() -> None:
    """(h10) ①（決め D1 2026-12-23。下書き R/plan/head.md）: 「① の台は、いつも、今の待つ所へ行って待つ。台が先に残って
    いても同じ（奥に残った台は手前へ戻る）」。D1 の前は「先にいれば、今いる所で待つ」で、受け渡しの後に残った台と、枕地から
    入って来た台とで、行く先が分かれた（4e が替えた。前の書き手 71）。枕地から入った事の覚えは、通路の
    外にいる時に、どの用でも、その時の荷台の箱数で付け直す（前の便の覚えを残さない。判断と采配の決め 2026-12-23）。
    w132・畝間 2.5・通路の中心 5.0。前の便の覚えが箱数 1 で残っている台 0（荷台 0 箱）が、奥の枕地 (5, 40) から、
    満杯で待つ人 1（右の面 (6.05, 21.5)）へ入る（満杯の人へ入る道）。受け渡して荷台 1 箱になり、(5, 20.95) にいる
    まま、同じ通路の満杯前の人 0（左の面 10.0 → 12.0 を奥へ摘む、満杯まで 100 s）に替わる。待つ所 = 12.0 + 1.5615 =
    13.5615 は、台の手前の側（台はもう先にいる）。
    期待: 残った台も待つ所 (5, 13.5615) へ戻る。道 20.95 → 13.5615 に人はいない（人 1 は DONE、人 0 は 10.0 で、待つ所の横の
    範囲 12.05 からも外れる）→ ① = max(100, 7.3885 ÷ 0.5 = 14.777) + 0 = 100 s。③（奥の枕地 40 へ出て入り直す）は
    max(100, (19.05 + 26.4385) ÷ 0.5 = 90.98) = 100 s で同じ → (h5)「同じ時間の時」の順（待つ → 回る）で ①。
    （D1 の後は、覚えを付け直すか否かで行く先が分かれないので、この場面は、覚えの直しの見分けにはならない。）"""
    w = _n7_scene(100.0)
    r = w.robots[0]
    W.enter(w, 0, (5.0, 20.95), far=True)
    W.walker(w, 0, 3.95, [10.0, 12.0], 6000 * W.RATE, 0.0)
    a = w.pickers[0]
    a.crate_kg = w.box_kg - 100.0 * a.rate_kg_s
    W.place(w, 1, (6.05, 21.5), phase=P.WAITING)
    w.pickers[1].crate_kg = w.box_kg
    r.serving, r.phase, r.goal, r.bin_count = 1, R.TO_PICKUP, None, 0
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    decide.commit(tr, 0, early.CAME, 1)                    # 前の便の覚え（箱数 1）が残っている
    k = tr.at.pop(0)                                       # 奥の枕地の上: 満杯で待つ人 1 へ入る
    r.pos = (5.0, 40.0)
    early.job_of(w, tr, 0, w.pickers[1].pos, 2.0)
    r.pos = (5.0, 20.95)
    tr.at[0] = k                                           # 入って、人 1 と受け渡した
    r.bin_count = 1
    w.pickers[1].phase = P.DONE
    r.serving, r.goal = 0, (3.95, 12.0)                    # 同じ通路の、満杯前の人 0 に替わる
    j = early.job_of(w, tr, 0, a.pos, 2.0)
    assert j.D == pytest.approx((5.0, 13.5615))


def test_n9_vehicle_asking_its_way_ahead_keeps_going_before_it_reaches_the_place() -> None:
    """(h5)「頼んだら、そこを通り終えるまで（① では、待つ所に着くまで）替えない」: test_n6 の場面で、台 (5, 6.5) は
    待つ所 5.9985 に着く前で、頼みが残っている（人 2 に、(3.95, 1.0) へ空けてもらっている）。人 1 は台の後ろ 7.5 で
    歩けない（台から 1.0 m）。期待: 条件を見ず、① の覚えのまま、待つ所 (5, 5.9985) へ進む。"""
    w = _n6_scene(6.5)
    tr = w.traffic
    W.place(w, 2, (3.95, 3.0))
    tr.asking[0] = {2: 1.0}
    j = early.job_of(w, tr, 0, w.pickers[0].pos, 2.0)
    assert j.D == pytest.approx((5.0, 5.9985))
    assert decide.committed(tr, 0, early.SPOT) == ("beyond_ask", None, None, 0)


def test_n10_vehicle_called_back_while_crossing_goes_to_the_place() -> None:
    """(h10)「ちょうど着くように入り直す」。拠点へ戻る台（2 箱以上積む台）が、枕地から入って通路を渡る途中で、次の相手へ
    呼び戻される流れ。戻る移動は、本当の道（cars.drive_for）を通す（job_of は通らない）。
    w132・畝間 2.5・通路の中心 5.0・畝の長さ 40 m・拠点は手前。荷台 1 箱の台 0 が、奥の枕地 (5, 40) から、手前へ
    0.25 m/tick で通路を渡る。40 tick で (5, 30.0)。そこで、満杯前の人 0（左の面 10.0 → 12.0 を奥へ摘む、満杯まで 100 s）へ
    呼び戻される。待つ所 = 12.0 + 1.5615 = 13.5615 は、台の進む向きの先。
    期待: 入って来た台として、① の待つ所 (5, 13.5615) へ進む（① = max(100, (30.0 − 13.5615) ÷ 0.5 = 32.877) =
    100 s）。（戻る移動で覚えない作りでは、受け渡しの後に残った台と見て、今いる所 (5, 30.0) で待つ。）"""
    w = _n7_scene(100.0)
    r = w.robots[0]
    r.pos, r.serving, r.phase, r.goal, r.bin_count = (5.0, 40.0), None, R.TO_DEPOT, None, 1
    for _ in range(40):
        traffic.begin_tick(w, 0.5)
        r.pos = traffic.drive_for(w, 0, (5.0, 0.0), 0.5, 0.5)[0]
    assert r.pos == pytest.approx((5.0, 30.0)) and w.traffic.at[0] is not None
    W.walker(w, 0, 3.95, [10.0, 12.0], 6000 * W.RATE, 0.0)
    a = w.pickers[0]
    a.crate_kg = w.box_kg - 100.0 * a.rate_kg_s
    traffic.begin_tick(w, 0.5)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.95, 12.0)   # 次の相手へ呼び戻される
    j = early.job_of(w, w.traffic, 0, a.pos, 2.0)
    assert j.D == pytest.approx((5.0, 13.5615))


def _n11_world(c0: float, c1: float, y1: float, g1: float, y2: float, fill: float):
    """66 の 720 通りの置き方（tr4b.py と同じ）: 幅 0.38（w038）・畝間 2.0・通路の中心 4.0・2 台。台 0 は (4, c0) から、
    奥の満杯で待つ人 0（(3.2, 36.0)）へ。台 1 は (4, c1) から、人 1 の満杯を待ちに行く（満杯まで fill s）。人 1 は左の面
    で、y1 から次の房 g1 へ歩く途中（その後 0.5 m ずつ奥へ 14 房）。人 2 は右の面 y2 で、動かずに摘む。
    台に相手を付けるのは、1 tick 目の begin_tick の後（その tick に頼まれて走り出す台。一覧 87）。tick の頭に相手を持ち、
    行く手の無い台は、満杯を待って止まっている台と控えられる（core._note_stood）ので、置く間は、どちらの台も用が無い。"""
    from src.sim_rt import agents
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r0 = w.robots[0]
    r0.serving, r0.phase, r0.goal = None, R.IDLE, None
    W.enter(w, 1, (4.0, c1))
    W.enter(w, 0, (4.0, c0))
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 3.2, [g1 + 0.5 * i for i in range(14)], 10 * W.RATE, w.box_kg - fill * W.RATE)
    w.pickers[1].pos, w.pickers[1].phase = (3.2, y1), P.MOVING
    W.walker(w, 2, 4.8, [y2], 3000 * W.RATE, 0.0)
    def step(n: int) -> None:
        traffic.begin_tick(w, 0.5)
        if n == 1:
            for rid in (0, 1):
                r = w.robots[rid]
                r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
    return w, step


@pytest.mark.parametrize("place", [(10.0, 11.5, 11.0, 11.6, 11.1, 200.0), (13.0, 14.5, 13.8, 14.4, 14.4, 20.0)])
def test_n11_vehicle_keeps_asking_a_person_held_by_a_vehicle_moving_away(place) -> None:
    """(h5)「頼んだ人が、ほかの台の横の手前で止められて歩けない時も、その台が動いている間（その人から離れる向きに
    動いた台）は、頼める間に入れる（頼みを続け、向きを変えない）」。形 A・B: 1 tick 目に台 0 が人 1 に頼む。人 1 は、
    同じ向きに先へ進む台 1 の横の手前で止められる。台 1 は、人 1 から離れる向きに 0.25 m 進む（A: 11.75 → 12.0 で、
    人 1（11.0）との差 0.75 → 1.0。B: 14.75 → 15.0 で、人 1（14.2）との差 0.55 → 0.8）。
    期待: 2 tick 目に、台 0 は下がらない（y が 1 tick 目より小さくならない）、頼みは人 1 のまま。
    （止められた人を、止めている台が動いていても「頼めない」と見る作りでは、2 tick 目に候補が消えて下がる。）"""
    w, step = _n11_world(*place)
    r0 = w.robots[0]
    step(1)
    assert w.traffic.stood == {}
    y1, asked = r0.pos[1], set(w.traffic.asking.get(0, {}))
    assert asked == {1}
    step(2)
    assert r0.pos[1] >= y1 - 1e-9
    assert set(w.traffic.asking.get(0, {})) == {1}


@pytest.mark.parametrize("moving", [True, False])
def test_90_stuck_partner_of_a_vehicle_moving_with_it_is_not_never(moving: bool) -> None:
    """(h15) 一覧 88・90 の決め: 相手の満杯を待っていた台（前の tick の頭から控え tr.stood が在る）は、同じ通路の中で相手に
    付いて動く間も控えを続ける。ただし動いている間は、相手が歩けなくても ∞ にしない（満杯までを足さない）。「歩けない
    相手 → ∞」は、止まっている間だけ。幅 0.38（横の範囲 0.765、1 人なら横を通れる）・畝間 2.0・通路の中心 4.0。
    置き方は _n11_world の形 A と同じ所: 台 0 (4, 10) は、奥の満杯で待つ人 0 (3.2, 36) へ（1 tick 目の begin_tick の後に
    相手を付ける）。台 1 (4, 11.5) は、人 1（満杯まで 200 s）の満杯を待っていた台（置いた時から相手を持ち、行く手が無い）。
    人 1 は (3.2, 11.0) から次の房 11.6 へ歩く途中。人 2 は (4.8, 11.1) で動かずに摘む。
    1 tick 目の頭: 台 1 は控えられ、満杯までの残り 200 + 交換 10 = 210 s、離れるまで 210 + 2 × 0.765 ÷ 0.5 = 213.06 s。
    1 tick 目: 台 0 が人 1 に頼む（行く先 12.68）。人 1 は台 1 の横の手前で止められる。台 1 は人 1 に付いて 11.75 へ動く。
    2 tick 目の頭: 人 1 は歩けない（is_stuck）。
    - moving: 台 1 は前の tick に行く手を書いて動いた（動いている間）→ 満杯までを足さない。台 1 は台 0 から離れる向きなので、
      離れるまで = 荷役の残り 0 + 2 × 0.765 ÷ 0.5 = 3.06 s（∞ でない）。台 0 は頼みをやめて引き返さない（2 tick 目の後も
      y ≥ 10.0、頼みは人 1 のまま）。
    - stopped: 台 1 の行く手を消した（止まっている tick）→ 今までどおり ∞。"""
    from src.sim_rt import agents
    from src.sim_rt.traffic import fleet
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    r0, r1 = w.robots
    r0.serving, r0.phase, r0.goal = None, R.IDLE, None
    W.enter(w, 1, (4.0, 11.5))
    W.enter(w, 0, (4.0, 10.0))
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 3.2, [11.6 + 0.5 * i for i in range(14)], 10 * W.RATE, w.box_kg - 200.0 * W.RATE)
    w.pickers[1].pos, w.pickers[1].phase = (3.2, 11.0), P.MOVING
    W.walker(w, 2, 4.8, [11.1], 3000 * W.RATE, 0.0)
    r1.serving, r1.phase, r1.goal = 1, R.TO_PICKUP, w.pickers[1].pos
    tr = w.traffic

    def steps(n: int) -> None:
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
    traffic.begin_tick(w, 0.5)
    assert tr.stood == {1: (tr.at[1], 1)}
    assert fleet._leave_s(w, tr, 1, 0, 10.0, [1]) == pytest.approx(213.06)
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, w.pickers[0].pos
    steps(1)
    assert set(tr.asking.get(0, {})) == {1} and r1.pos[1] == pytest.approx(11.75) and r0.pos[1] == pytest.approx(10.0)
    if not moving:
        tr.path.pop(1, None)
    traffic.begin_tick(w, 0.5)
    assert tr.stood == {1: (tr.at[1], 1)} and use_wait_est.is_stuck(tr, 1)
    leave = fleet._leave_s(w, tr, 1, 0, r0.pos[1], [1])
    if not moving:
        assert leave == math.inf
        return
    assert leave == pytest.approx(3.06)
    steps(2)
    assert r0.pos[1] >= 10.0 - 1e-9
    assert set(tr.asking.get(0, {})) == {1}


def test_n11_person_held_by_a_vehicle_that_does_not_move_away_cannot_be_asked() -> None:
    """(h5) の後半「その台も止まっている時（離れる向きに動いていない時）は、今までどおり、頼めないと見る」と、
    (p4)「進めなかった tick と、その次の tick は、新しくは頼まない」。core.jammed_for を、形 A の 1 tick 目の後の状態で
    見る: 人 1 は台 1 に止められた（jam・jam_by = (1,)・jam_at = 11.0）。
    - 台 0 が頼んでいて、台 1 が離れた（前の頭 11.75 → 今の頭 12.0）→ 頼める（False）。
    - 台 1 が動いていない（12.0 → 12.0）→ 頼めない（True）。近づいた（12.25 → 12.0）→ 頼めない（True）。
    - 台 0 がまだ頼んでいない（新しく頼む）→ 台 1 が離れていても、頼めない（True）。"""
    from src.sim_rt.traffic import core
    w, _ = _n11_world(10.0, 11.5, 11.0, 11.6, 11.1, 200.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.jam[1], tr.jam_by[1], tr.jam_at[1] = tr.tick, (1,), 11.0
    tr.seen[1] = ((4.0, 12.0),) + tuple(tr.seen[1][1:])
    tr.asking[0] = {1: 12.68}
    for before, held in ((11.75, False), (12.0, True), (12.25, True)):
        tr.went_from[1] = (4.0, before)
        assert core.jammed_for(tr, 0, 1) is held, before
    tr.went_from[1] = (4.0, 11.75)
    tr.asking[0] = {}
    assert core.jammed_for(tr, 0, 1) is True


def _n12_two(y0: float, y1: float | None, busy: float, fill: float, ya: float, goal: float, came: bool):
    """2e の cw2 の置き方: 幅 0.38（横の範囲 0.765）・畝間 2.0・通路の中心 4.0・畝の長さ 40 m・台 2 台。台 0 は (4, y0)、
    相手（人 0）は左の面 ya → goal を奥へ摘み、満杯まで fill s。y1 があれば、台 1 が (4, y1) で、人 3 (4.8, y1) と荷役中
    （残り busy s）。came なら、台 0 は枕地から入って来た所。"""
    w = W.lane_world(W.phys_fix(3, (0.38, 0.53)), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    if y1 is not None:
        w.robots[1].serving = None
        W.enter(w, 1, (4.0, y1), far=y1 > y0)
    r0 = w.robots[0]
    r0.serving = None
    W.enter(w, 0, (4.0, y0), far=(y1 is None or y1 < y0))
    W.walker(w, 0, 3.2, [ya, goal], 6000 * W.RATE, w.box_kg - fill * W.RATE)
    r0.serving, r0.phase, r0.goal = 0, R.TO_PICKUP, (3.2, goal)
    if y1 is not None:
        W.place(w, 3, (4.8, y1), phase=P.EXCHANGING)
        r1 = w.robots[1]
        # 本物の交換の始め（agents.py の交換）と同じ: 相手を外し、見込んだ場所を使い終え、荷台に 1 箱積み、満載（1 箱）なら
        # 拠点へ向かう相にしてから、荷役の秒を入れる
        r1.serving, r1.goal, r1.bin_count, r1.phase, r1.busy_s = None, None, 1, R.TO_DEPOT, busy
        w.pickers[3].busy_s = busy
    if came:
        decide.commit(w.traffic, 0, early.CAME, r0.bin_count)
    else:
        decide.forget(w.traffic, 0, early.CAME)
    return w


def test_n12_keeps_waiting_ties_go_to_the_nearer_headland() -> None:
    """(h10)「待つ入口・出る枕地は、(h5) と同じ見込みで比べる…見込み = max(満杯まで, 道のり ÷ 速さ + 台が失う) + 人が
    失う × 重み（+ (h7) の戻る時間）。同じなら近い枕地」。幅 0.60・畝間 2.0、台 1 台。台 0 (4, 12)、相手 32 → 33、
    満杯まで 200 s。人 1 は (4.8, 13) で、台の横の範囲のために歩けない（出る道は、どちらも空）。
    - 手前: (12 + 33) ÷ 0.5 = 90 → max(200, 90) = 200 s。奥: (28 + 7) ÷ 0.5 = 70 → max(200, 70) = 200 s。
    → 同じ → 近い手前 (0)。（満杯までを 0 として比べる作りでは、70 < 90 で奥 (40)。）"""
    w = W.lane_world(W.phys_fix(1, (0.60, 0.85)), "vsp_r20")
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 12.0))
    W.walker(w, 0, 3.2, [32.0, 33.0], 6000 * W.RATE, w.box_kg - 200 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 33.0)
    W.place(w, 1, (4.8, 13.0), phase=P.MOVING)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 12.0, 200.0, 2.0) == (0.0, "none")


def test_n12_keeps_waiting_counts_the_wait_for_another_vehicle_on_the_way_out() -> None:
    """(h15)「出る道で台が失う時間は、ほかの台のために待つ見込みとの大きい方」を、(h10) の出る枕地の比べと「出てよいか」
    に。幅 0.38・畝間 2.0、台 0 (4, 16)、相手 20 → 21、満杯まで 430 s。台 1 が手前の (4, 8) で荷役の残り 400 s。人 1 は
    (4.8, 15) で歩けない（出る道は、人・箱では、どちらも空）。
    - 台 1 が離れるまで 400 + 2 × 0.765 ÷ 0.5 = 403.06 s。手前へ出る道は 8 + 0.765 = 8.765 で止まる。そこまで
      7.235 m = 14.47 s → 待つ 388.59 s。手前 = max(430, (16 + 21) ÷ 0.5 + 388.59 = 462.59) = 462.59 s。
    - 奥 = max(430, (24 + 19) ÷ 0.5 = 86) = 430 s。→ 奥 (40)。出てよいか: 430 > max(86, 0) → 出る。
    （ほかの台を待つ秒を入れない作りでは、手前 74 s < 奥 86 s で手前 (0)。）"""
    w = _n12_two(16.0, 8.0, 400.0, 430.0, 20.0, 21.0, False)
    W.place(w, 1, (4.8, 15.0), phase=P.MOVING)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 16.0, 430.0, 2.0) == (40.0, "none")


def test_n12_way_back_in_counts_the_wait_for_another_vehicle_at_the_gate() -> None:
    """(h15)「道の途中でほかの台のために待つ見込みとの大きい方」を、_ahead の入り直す道にも。2e の cw の場面: 台 0 (4, 30)、
    相手 29.75 → 30.0（奥へ）、満杯まで 5 s。台 1 が奥の (4, 36) で荷役の残り 400 s。
    手前 (0) へ出て、渡って、奥 (40) から入り直す道（go_round, 0, 40）: 道のり 30 + 44 + 9.185 = 83.185 m = 166.37 s。
    奥の入口から 30.815 へ向かう道は、台 1 の横の範囲の始まり 36.765 で止まる: 着くまで (30 + 44 + 3.235) ÷ 0.5 = 154.47 s
    → 離れるまで 403.06 s − 154.47 = 248.59 s 待つ → 166.37 + 248.59 = 414.96 s。（今は入口の後の待ちが無く 166.37 s。）
    奥へ出て奥から入り直す道（go_round, 40, 40）は、出る道で台 1 を待つ（台 1 は、入る時にはいない。二重に数えない）。
    台 1 は荷役の後に拠点 (0, 0) の側へ向かう（台 0 へ向かって来る）ので、(h15) D4: 離れる見込みの最後の項は、すれ違える
    いちばん手前の所（人 3 の横の範囲を出た所、0.765 m）を走る 1.53 s → 400 + 1.53 = 401.53 s。台 1 の横の範囲の始まり
    35.235 まで 10.47 s → 391.06 s 待つ → 残り 35.235 → 40 の 9.53 s と、入り直して 30.815 まで 18.37 s → 429.43 s。"""
    w = _n12_two(30.0, 36.0, 400.0, 5.0, 29.75, 30.0, False)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    got = {c.key[:3]: c.cost_s for c, _ in early._ahead(w, tr, 0, tr.at[0], 0, 30.0, 29.75, 30.0, 1.0, 5.0)}
    assert got[("go_round", 0.0, 40.0)] == pytest.approx(414.96, abs=0.01)
    assert got[("go_round", 40.0, 40.0)] == pytest.approx(429.43, abs=0.01)


def test_n12_vehicle_coming_in_waits_for_the_vehicle_ahead_instead_of_going_round() -> None:
    """2e の cw3 の場面を走らせる: 台 0 は奥から入って来た所 (4, 38)。台 1 は (4, 20) で荷役の残り 40 s（済めば拠点へ）。
    相手 9.5 → 10（待つ所 10.815）、満杯まで 60 s。
    ① = 台 1 の横の範囲の始まり 20.765 まで 17.235 m = 34.47 s、台 1 が離れるまで 40 + 3.06 = 43.06 s → 8.59 s 待ち、
    残り 9.95 m = 19.9 s → 62.96 s。奥へ出て奥から入り直す道も、入口の後に同じ台 1 を待つので 62.96 s（同じなら ①）。
    期待: 台 0 は通路を出ず、回る候補を選ばない。（入り直す道の待ちを入れない作りでは、回る道 62.37 s < ① で出る。）
    台 1 は本物の置き方（交換を始めた後: 相手なし・拠点へ向かう相・荷役の秒）で、本物の 1 tick（step_robot）で動かす。"""
    from src.sim_rt import agents
    w = _n12_two(38.0, 20.0, 40.0, 60.0, 9.5, 10.0, True)
    ph = W.phys_fix(3, (0.38, 0.53))
    tr, r, p = w.traffic, w.robots[0], w.pickers[0]
    for n in range(1, 400):
        traffic.begin_tick(w, 0.5)
        if p.phase in (P.PICKING, P.MOVING):
            agents.step_picker(w, 0, ph, (n - 1) * 0.5, 0.5)
        if w.robots[1].phase is not R.IDLE:                # 台 1 は本物の 1 tick（荷役の秒を使い切ってから、拠点へ）
            agents.step_robot(w, 1, ph, 0.5)
        agents.step_robot(w, 0, ph, 0.5)
        kept = decide.committed(tr, 0, early.SPOT)
        assert tr.at.get(0) is not None, n
        assert not (isinstance(kept, tuple) and kept[0] == "go_round"), (n, kept)
        if p.phase is P.EXCHANGING:
            break
    assert p.phase is P.EXCHANGING


def test_n12b_keeps_waiting_chooses_among_headlands_it_can_reach_in_time() -> None:
    """「出る枕地は、出てよい（満杯までに間に合う）枕地・通り方の中から、『待つ入口・出る枕地』の式で選ぶ」。幅 0.60・
    畝間 2.0、台 0 (4, 12)、相手 32 → 33、満杯まで 200 s。人 1 (4.8, 13) は台に止められて歩けない。台 1 は、この通路の
    入口で待つと記され（tr.waits）、行き先はこの通路の (3.2, y)。待たせる用 = 入口から行き先の手前までの往復 + 荷役 = 120 s
    になる y を置く（m = |y − 0| + |3.2 − 2.0| − 2 = y − 0.8、2m ÷ 0.5 + 荷役 = 120）。
    - 手前: (12 + 33) ÷ 0.5 = 90 s → 90 + 120 = 210 > 200 → 間に合わない。奥: (28 + 7) ÷ 0.5 = 70 s → 190 < 200 → 間に合う。
    - 式では、どちらも max(200, …) = 200 で同じ。間に合う奥だけを比べる → 奥 (40)。
    （式で近い手前を先に 1 つ選んでから条件を見る作りでは、手前が間に合わず、出ない（None）。）"""
    from src.sim_rt.traffic import early
    w = W.lane_world(W.phys_fix(1, (0.60, 0.85)), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 12.0))
    W.walker(w, 0, 3.2, [32.0, 33.0], 6000 * W.RATE, w.box_kg - 200 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 33.0)
    W.place(w, 1, (4.8, 13.0), phase=P.MOVING)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr.rules.one_lane
    y = 0.8 + (120.0 - tr.rules.exchange_time) * 0.5 / 2.0
    r1 = w.robots[1]
    r1.pos, r1.phase, r1.goal, r1.serving, r1.target = (2.0, 0.0), R.TO_PICKUP, (3.2, y), None, None
    tr.waits[1] = (tr.at[0], tr.tick, tr.tick)
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 12.0, 200.0, 2.0) == (40.0, "none")


@pytest.mark.parametrize("fill, want", [(430.0, (40.0, "none")), (80.0, None)])
def test_n12b_keeps_waiting_does_not_go_out_when_no_headland_is_in_time(fill: float, want) -> None:
    """同じ決まりの、間に合わない側。2e の場面: 幅 0.38・畝間 2.0、台 0 (4, 16)、相手 20 → 21。台 1 が手前の (4, 8) で荷役の
    残り 400 s。人 1 (4.8, 15) は歩けない。手前は 74 + 待つ 388.59 = 462.59 s、奥は (24 + 19) ÷ 0.5 = 86 s。
    - 満杯まで 430 s: 手前は 462.59 > 430 で間に合わない、奥は 86 < 430 → 奥 (40)。
    - 満杯まで 80 s: 奥も 86 > 80 で間に合わない → 出ない（None）。"""
    w = _n12_two(16.0, 8.0, 400.0, fill, 20.0, 21.0, False)
    W.place(w, 1, (4.8, 15.0), phase=P.MOVING)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    tr.blocked_tick[1] = tr.tick
    assert early._keeps_waiting(w, tr, 0, tr.at[0], 0, 16.0, fill, 2.0) == want
