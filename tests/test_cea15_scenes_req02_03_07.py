"""15-4（すれ違いと混雑）の、場面のテスト: 要件 2（同じ時間の時の順）・要件 3（頼んだら、選び直さない）・
要件 7（待っても解けない相手）。見える量（台と人の位置・相・秒・記録の 27 列）だけで言う。

元は、4e の場面の表（cea154/scenes.md）の 2-1・3-1〜3-4・7-1・7-2。見込みの値そのものは読まず、台がどちらへ
進んだか・人が歩いたかで確かめる。
- 見込みを等しくするのは、道どうしの比べ（1e-6 s に丸めて比べる）だけ。「待つ」と「道を空けてもらう」は、0.05 s
  ずらした 2 つの場面で、境目の両側を見る。
- 要件 7 は、待つ見込みを、回る道の余分な時間（道のりの差 ÷ 0.5。手計算）と比べさせる。道を空けてもらう道を
  外すために、設定の「人の時間の重み」を 1000 にする（HEAVY。人が失う 1 秒 = 台の 1000 秒）。
機体: 標準 κ3 = 全幅 1.192・全長 1.128 m（横の範囲 1.064 m）、w038 = 0.38 × 0.53 m（横の範囲 0.765 m）。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。台 0.5 m/s、人 0.79 m/s。
"""
from __future__ import annotations


import math

import pytest

from tests import _world15 as W  # noqa: E402
from src.domain.models.field import Coordinate  # noqa: E402
from src.domain.ports import PhysicsParams  # noqa: E402
from src.sim_rt import agents, traffic  # noqa: E402
from src.sim_rt.state import P, R, World  # noqa: E402
from src.sim_rt.traffic import loss  # noqa: E402

REQ = {
    2: ["test_req02_equal_detour_and_asking_takes_the_detour",
        "test_req02_equal_ways_keep_the_way_taken",
        "test_req02_03_vehicle_that_has_asked_does_not_go_back_to_waiting"],
    3: ["test_req02_03_vehicle_that_has_asked_does_not_go_back_to_waiting",
        "test_req03_early_vehicle_asks_at_once_on_the_way_out",
        "test_req03_early_vehicle_keeps_asking_when_the_fill_estimate_grows",
        "test_req03_vehicle_in_the_way_of_a_person_making_way_backs_off",
        "test_req03_only_the_person_whose_leaving_opens_the_way_is_asked"],
    7: ["test_req07_wait_estimate_by_what_blocks",
        "test_req07_person_waiting_for_a_vehicle_is_waited_for_only_if_it_comes",
        "test_req07_person_picking_toward_a_vehicle_that_cannot_pass_is_not_waited_for",
        "test_req07_person_beside_the_vehicle_is_asked_only_if_walking_to_it"],
}
W038 = (0.38, 0.53)                             # 実験の機体 w038。横の範囲 0.53 ÷ 2 + 0.5 = 0.765
HEAVY = 1000.0                                  # 人の時間の重み（道を空けてもらう道を、比べから外す）


def _heavy(phys: PhysicsParams) -> PhysicsParams:
    """人の時間の重みを HEAVY にした物理（道を空けてもらう見込み = 台の遅れ + 1000 × 人が失う時間）。"""
    params = phys.traffic.model_copy(update={"person_time_weight": HEAVY})
    return phys.model_copy(update={"traffic": params})


def _counts(w: World) -> tuple[int, int, int, int]:
    """（遠回り・途中で引き返した・用を済ませて来た側へ出た・道を空けた）の回数。"""
    st = W.stats(w)
    return st.n_detour, st.n_retreat, st.n_retreat_served, st.n_step_back


# ===== 要件 2（同じ時間の時の順） =====
def _deep_partner_world(fill: float) -> World:
    """幅 0.38 m・畝間 2.0 m。相手は通路 2 の奥 (3.2, 36) で、満杯まで fill 秒。配車が見込んだ場所は (3.2, 34)。
    手前の道の途中 y = 10 の両面に、摘み続ける 2 人（100 kg = 5,143 s。待つ道は、比べに残らない）。台は拠点。
    （前は、ロボットを待って立つ 2 人。待って立つ人は、比べに出す人が失う時間が 0 で（(p4)(h6)）、(h5) の「土台の
    道に失う時間が無ければ、比べずに土台の道を進む」が当たり、同じ秒の比べにならないので、摘む人に替えた。）"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r20")
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].crate_kg = 20.0 - fill * W.RATE
    w.robots[0].goal = (3.2, 34.0)
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.place(w, pid, (x, 10.0))
    return w


@pytest.mark.parametrize("fill,first,detours", [(86.31, (0.0, 0.5), 1), (86.30, (0.5, 0.0), 0)])
def test_req02_equal_detour_and_asking_takes_the_detour(fill: float, first: Coordinate,
                                                        detours: int) -> None:
    """回ると、道を空けてもらうが同じなら、回る（待つ → 回る → 道を空けてもらうの順）。_deep_partner_world。
    - 手前の入口から: (0,0) → (4,0) → (4, 33.185)〈(h10)「満杯を待つ場所」: 見込んだ場所 34 と相手 36 を
      含む区間から、横の範囲 0.765 + 0.05 離れる〉= 37.185 m ÷ 0.5 = 74.37 s。y = 10 の 2 人の間は通れない（0.9 + 0.38 + 0.9 = 2.18 > 2.0）。待つのは 5,143 s。1 人に、もう 1 人
      から 2 × 0.765 + 0.05 = 1.58 m 先へ歩いてもらう: 歩く 1.58 ÷ 0.79 = 2.0 s。台がその間に進む 0.5 × (2.0 +
      1.0) = 1.5 m。人が待つのは、台が残った人の横を通り過ぎるまで（(p4) の戻る時・(h6)。起点の決め
      2026-12-23）: 人が失う max(2.0, (1.5 + 1.53) ÷ 0.5 = 6.06) + 2.0 = 8.06 s。台の遅れ 0 s。
    - 奥の入口から（通路 0 を渡る）: (0,0) → (0,40) → (4,40) → (4, 36.815)〈同じ区間の先の側〉= 47.185 m ÷ 0.5 = 94.37 s。通れない
      人はいない（相手 1 人の横は通れる: 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0）。
    満杯前に出た台の見込み = max(満杯まで, 走る) + 人が失う。
    - 満杯まで 86.31 s: 手前 max(86.31, 74.37) + 8.06 = 94.37、奥 max(86.31, 94.37) = 94.37。同じ → 頼まずに
      回る: 1 tick 目に通路 0 へ (0, 0.5)。遠回り 1 回。
    - 満杯まで 86.30 s: 手前 86.30 + 8.06 = 94.36 < 奥 94.37 → 手前の道:
      1 tick 目に枕地を (0.5, 0)。遠回り 0 回。"""
    w = _deep_partner_world(fill)
    assert not W.tick(w, target=(3.2, 34.0))
    assert W.at(w.robots[0].pos, *first)
    assert _counts(w) == (detours, 0, 0, 0)


@pytest.mark.parametrize("fill", [360.0, 97.6])
def test_req02_people_waiting_for_a_vehicle_cost_nothing_to_ask(fill: float) -> None:
    """ロボットを待って立つ人に道を空けてもらう時、比べに出す「人が失う時間」は 0（(p4):「比べ（(h5)）に出す
    『人が失う時間』だけを、人の種類で直す（(h6): ロボットを待って立つ人は 0…）」）。_deep_partner_world の 2 人を、
    ロボットを待って立つ人（向かう台はいない = 待っても離れない）に替えた場面（書き手 4e。2026-12-23）。
    - 手前の入口から: 走る 73.6 s。y = 10 の 2 人の間は通れない（2.18 > 2.0）。1 人に頼む: 間に合うように頼む
      ので台の遅れ 0 s、人が失う時間 0 s → 土台の道（手前）に失う時間が無い。
    - (h5)「土台の道に失う時間が無ければ、比べずに土台の道を進む」→ 満杯まで 360 s でも 97.6 s でも、手前の
      入口へ: 1 tick 目に枕地を (0.5, 0)。遠回り 0 回。
    （人が失う時間を、摘む人の式の 8.06 s〈前の版は 11.22 s〉で数えると、満杯まで 360 s の組は、手前
    max(360, 73.6) + 8.06 = 368.06 > 奥 max(360, 97.6) = 360 で、奥へ回る事になる。）"""
    w = _deep_partner_world(fill)
    for pid in (1, 2):
        w.pickers[pid].phase = P.WAITING
    assert not W.tick(w, target=(3.2, 34.0))
    assert W.at(w.robots[0].pos, 0.5, 0.0)
    assert _counts(w) == (0, 0, 0, 0)


def test_req02_equal_ways_keep_the_way_taken() -> None:
    """見込みが同じなら、今やっている事を続ける。_deep_partner_world で、満杯まで 360 s。
    - 1 tick 目: 手前から max(360, 73.6) + 8.06 = 368.06 s（人が失う 8.06 s は、上のテストと同じ式）、
      奥から max(360, 97.6) = 360 s → 奥の道。通路 0 を上へ (0, 0.5)。遠回り 1 回。
    - 2 tick 目（通路 0 の y = 0.5）: 「このまま上へ出て、奥から入る」は 39.5 + 4 + 4.8 = 48.3 m = 96.6 s、
      「下へ出て、通路 1（x = 2）を渡って、奥から入る」は 0.5 + 2 + 40 + 2 + 4.8 = 49.3 m = 98.6 s。どちらも
      満杯までの 360 s より短く、見込みは 360 s で同じ → 今の道を続けて、上へ (0, 1.0)。引き返さない。
      遠回りは 1 回のまま。だれにも頼まない。"""
    w = _deep_partner_world(360.0)
    assert not W.tick(w, target=(3.2, 34.0)) and W.at(w.robots[0].pos, 0.0, 0.5)
    assert _counts(w) == (1, 0, 0, 0)
    assert not W.tick(w, target=(3.2, 34.0)) and W.at(w.robots[0].pos, 0.0, 1.0)
    assert _counts(w) == (1, 0, 0, 0)


# ===== 要件 3（頼んだら、選び直さない） =====
@pytest.mark.parametrize("asks", [True, False])
def test_req02_03_vehicle_that_has_asked_does_not_go_back_to_waiting(asks: bool) -> None:
    """標準 κ3・畝間 2.5 m。台は通路 2 の中 (5, 2) から奥の相手 (3.95, 30) へ（0.25 m/tick）。y = 10 の両面に
    2 人（間は通れない: 0.9 + 1.192 + 0.9 = 2.992 > 2.5）。右の人は離れない（100 kg）。左の人（人 1）は、
    最後の 1 房（T × RATE kg）をあと T 秒で摘み終えて、終わる（通れるようになるまで = T − 済んだ秒）。
    「待つ」で台が失う時間 = max(0, 通れるようになるまでの見込み − そこへ着くまでの走る時間)（(h5)。起点の決め
    2026-12-23）。そこ = 2 人の横の範囲の手前 10 − 1.064 = 8.936（台は 0.25 m ずつ進むので、止まるのは 8.75）。
    1 tick 目に着くまでは (8.936 − 2) ÷ 0.5 = 13.872 s（8.75 までなら 13.5 s）。人は台より先に動くので、
    1 tick 目の待つ = (T − 0.5) − 13.872（13.5 で引けば 0.372 s 長い）。
    道を空けてもらう見込み: 1 人に、もう 1 人から 2 × 1.064 + 0.05 = 2.178 m 先へ歩いてもらう。歩く 2.178 ÷
    0.79 = 2.757 s。台がその間に進む 0.5 × (2.757 + 1.0) = 1.878 m。失う = max(2.757, (1.878 + 2.128)
    ÷ 0.5) + 2.757 = 8.013 + 2.757 = 10.770 s（待つ分は、台が残った人の横を通り過ぎるまで。自分の横を通る
    間は、よけた時間で別の勘定。(h6)。起点の決め 2026-12-23。前は 15.126 s）。
    - asks（T = 31.0。1 tick 目の待つ 30.5 − 13.872 = 16.628 s〈13.5 で引けば 17.0〉 > 10.770）: 道を空けて
      もらうを選んで進む。頼んだ後は、選び直さない（人 1 が歩き出すと、摘むのが止まり、待つ見込みは延びるだけ。
      待つ側へ戻って止まる形が出ない事を、台が 1 度も止まらない事で見る）。n tick 目に y = 2 + 0.25 n。
      横の範囲（8.936）まで 1.878 m 以下になる 22 tick 目（初めの y = 7.25）に頼み、番号の若い人 1 が
      23〜28 tick 目に 12.178 へ歩く（5 × 0.395 + 0.203）。台は 28 tick 目に 9.0（右の人がよける）、37 tick 目に
      11.25（人 1 がよける）。人 1 は 38〜47 tick 目はよけて止まり、48〜53 tick 目に戻る。人で待った秒 0。
      道を空けた 1 回。よけた 2 回。
    - asks でない（T = 20.0。1 tick 目の待つ 19.5 − 13.872 = 5.628 s〈6.0〉 < 10.770）: 待つ。だれも歩かない。
      台は 27 tick 目に 8.75 で止まる（次の 9.0 は横の範囲に 2 人が入る）。止まった時の待つは 20 − 13.5 = 6.5 s
      以下で、その場から頼む（台の遅れ 2.757 + 1.0 − 0.186 ÷ 0.5 = 3.385 s + 人が失う 10.770 s = 14.155 s）
      より短いので、待ち続ける。28〜39 tick 目の 12 tick = 6.0 s を待つ（1 回）。39 tick 目
      （19.5 s < 20.0。人 1 が摘み終える前）まで見る。
    前の版（着くまでの走る時間を引かない比べ。T = 15.676・15.576）から、数字を替えた。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys)
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    W.enter(w, 0, (5.0, 2.0))
    W.place(w, 0, (3.95, 30.0))
    W.walker(w, 1, 3.95, [10.0], (31.0 if asks else 20.0) * W.RATE, 0.0)
    W.place(w, 2, (6.05, 10.0))
    for n in range(1, 57 if asks else 40):
        assert not W.tick_with(w, phys, [1, 2], n)
        st = W.stats(w)
        assert W.at(b.pos, 6.05, 10.0), n
        if asks:
            want = (min(10.0 + 0.395 * max(n - 22, 0), 12.178) if n <= 47
                    else max(12.178 - 0.395 * (n - 47), 10.0))
            assert W.at(r.pos, 5.0, 2.0 + 0.25 * n), n
            assert a.pos == pytest.approx((3.95, want), abs=1e-6), n
            assert st.n_step_back == (1 if n >= 23 else 0), n
            assert st.n_yield == (1 if n >= 28 else 0) + (1 if n >= 37 else 0), n
            assert (st.person_wait_s, st.n_person_waits) == (0.0, 0), n
        else:
            stopped = max(n - 27, 0)
            assert W.at(r.pos, 5.0, 2.0 + 0.25 * (n - stopped)), n
            assert W.at(a.pos, 3.95, 10.0) and a.phase is P.PICKING, n
            assert (st.n_step_back, st.n_yield) == (0, 0), n
            assert st.person_wait_s == pytest.approx(0.5 * stopped), n
            assert st.n_person_waits == (1 if n >= 28 else 0), n
    assert _counts(w) == (0, 0, 0, 1 if asks else 0) and W.stats(w).n_forced == 0


def test_req03_early_vehicle_asks_at_once_on_the_way_out() -> None:
    """満杯前に出た台の「まだ頼まない」が掛からない時 ①: 枕地へ出る道では、すぐ頼む。標準 κ3・畝間 2.0 m（人
    1 人の横も、箱 1 つの横も通れない: 2.392・2.356 > 2.0）。台は手前から入って (4, 30)。見込んだ場所は
    (3.2, 14)。相手は通路にいない（奥の枕地。箱は空で、満杯まで 20 ÷ RATE = 1,028.6 s）ので、台は枕地へ出る。
    奥の側 (3.2, 36) に箱（箱だけで通れない。頼む相手がいない）→ 出るのは手前。手前の側 (4.8, 25) に、相手でない人。
    満杯まで 1,028.6 s は、枕地まで走る 30 ÷ 0.5 = 60 s より長いが、頼む（待たずに出る）。
    - 台は止まらず、n tick 目に y = 30 − 0.25 n。120 tick 目に (4, 0)。
    - 頼むのは、台が人の横の範囲（25 + 1.064 = 26.064）に着く 1.0 秒前（0.5 m 手前）: 初めの y が 26.5
      （間 0.436 ≤ 0.5）の 15 tick 目。人は 16 tick 目から、台の前を手前の枕地へ歩く（0.395 m/tick。台より
      速いので、台は追い付かない）: y = 25 − 0.395 × (n − 15)。64 tick 目（25 ÷ 0.395 = 63.3）に y = 0。
    - 道を空けた 1 回。人で待った秒 0（止まらない）。引き返し・遠回りは、ここでは見ない。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, v = w.robots[0], w.pickers[1]
    r.serving = None
    W.enter(w, 0, (4.0, 30.0))
    r.serving, r.goal = 0, (3.2, 14.0)
    W.place(w, 0, (40.0, 40.0))
    w.pickers[0].crate_kg = 0.0
    W.place(w, 1, (4.8, 25.0))
    w.ground.append(W.crate(0, (3.2, 36.0)))
    for n in range(1, 121):
        W.tick_with(w, phys, [1], n, target=(3.2, 14.0))
        st = W.stats(w)
        assert W.at(r.pos, 4.0, 30.0 - 0.25 * n), n
        if n <= 79:
            assert v.pos[1] == pytest.approx(max(25.0 - 0.395 * max(n - 15, 0), 0.0), abs=1e-6), n
        assert st.n_step_back == (1 if n >= 16 else 0), n
        assert (st.person_wait_s, st.n_forced, st.n_forced_crate) == (0.0, 0, 0), n


@pytest.mark.parametrize("asked", [True, False])
def test_req03_early_vehicle_keeps_asking_when_the_fill_estimate_grows(asked: bool) -> None:
    """満杯前に出た台の「まだ頼まない」が掛からない時 ②: もう頼んである時は、見込みが延びても、頼み続ける。
    標準 κ3・畝間 2.0 m。台は (4, 5) から、見込んだ場所 (3.2, 20) へ。相手は奥 (3.2, 30)。待つ所は、(h10)
    「横の範囲 + 0.05 m」離れた 20 − 1.114 = 18.886。そこまで 13.886 m ÷ 0.5 = 27.772 s。道の上 (4.8, 6.5) に、相手でない人
    （間 6.5 − 5 − 1.064 = 0.436 ≤ 0.5 = もう頼む距離）。
    - asked: 相手の箱が 19.6 kg（満杯まで 0.4 ÷ RATE = 20.571 s ≤ 27.772）→ 1 tick 目に頼む。台は (4, 5.25) へ
      （横の範囲の端 6.314 < 6.5）。その後、相手の箱を 19.0 kg に戻す（満杯まで 51.429 s > 27.7。頼む前なら、
      まだ頼まない見込み）。それでも、人は 2 tick 目から止まらずに、止まる所の先 18.886 + 1.064 + 0.05 = 20.0
      へ歩く: y = 6.5 + 0.395 × (n − 1)。36 tick 目に着く（13.5 ÷ 0.395 = 34.18）。台は止まらない:
      y = 5 + 0.25 n。道を空けた 1 回。人で待った秒 0。
    - asked でない: 初めから 19.0 kg。頼まない。台は 1 tick 目に (4, 5.25)、次の 5.5 は横の範囲（6.564）に人が
      入るので、そこで止まる。人は動かない。止まった秒は、満杯を待つ秒で、人で待った秒には入らない（0）。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, v = w.robots[0], w.pickers[1]
    r.serving = None
    W.enter(w, 0, (4.0, 5.0))
    r.serving, r.goal = 0, (3.2, 20.0)
    W.place(w, 0, (3.2, 30.0))
    w.pickers[0].crate_kg = 19.6 if asked else 19.0
    W.place(w, 1, (4.8, 6.5))
    for n in range(1, 41):
        assert not W.tick_with(w, phys, [1], n, target=(3.2, 20.0))
        w.pickers[0].crate_kg = 19.0
        st = W.stats(w)
        if asked:
            assert W.at(r.pos, 4.0, 5.0 + 0.25 * n), n
            assert W.at(v.pos, 4.8, min(6.5 + 0.395 * (n - 1), 20.0)), n
            assert st.n_step_back == (1 if n >= 2 else 0), n
        else:
            assert W.at(r.pos, 4.0, 5.25) and W.at(v.pos, 4.8, 6.5) and st.n_step_back == 0, n
        assert (st.person_wait_s, st.n_forced) == (0.0, 0), n
    assert _counts(w) == (0, 0, 0, 1 if asked else 0)


def test_req03_vehicle_in_the_way_of_a_person_making_way_backs_off() -> None:
    """ほかの台に道を空けに歩く人の行く先を、ふさいでいる台が下がる。幅 0.38 m・畝間 2.0 m（横の範囲 0.765 m。
    2 台はすれ違える: 0.38 × 2 + 0.6 + 0.5 = 1.86 ≤ 2.0。人と向かいの箱の間は通れない: 0.9 + 0.38 + 0.864 =
    2.144 > 2.0）。人（右の面 y = 20.4）、箱（左の面 y = 21.3）。台 1 が下から（y = 17.6。奥の枕地 (4, 40) へ）、
    台 0 が上から（y = 22.15。手前の枕地 (4, 0) へ）来る。どちらも 0.25 m/tick。台 0 が先に動く。
    - 台 1 が人に頼む。歩く先は、箱から 2 × 0.765 + 0.05 = 1.58 m 先の 22.88（歩く 2.48 m = 3.139 s）。頼むのは、
      横の範囲（20.4 − 0.765 = 19.635）まで (3.139 + 1.0) × 0.5 = 2.070 m 以下の時: 初めから 2.035 m → 1 tick 目。
    - 1 tick 目: 台 0 は 21.9、台 1 は 17.85。人は次の tick から歩く。
    - 2 tick 目: 人は 20.795（台 0 の方へ歩いて来る）。台 0 が動かない限り、人は 22.88 まで歩き終えないので、待つ
      見込みは ∞（(h9) ②。「その人が歩き終えて、通れるようになるまで」は、台から離れる向きへ歩く人の話）。箱と
      残る人には頼めない。台 0 は、来た側（上）へ下がると決める（引き返し 1 回）: 22.15、3 tick 目 22.4。人は
      止められずに 21.19 へ。（前の期待は、横で止められてから 3 tick 目に下がる形。道の先は毎 tick 見て比べる
      （(h5)）ので、止められる前に分かる）
    - その後: 人が 22.88 まで歩き、台 1 が通って奥の枕地 (4, 40) へ出る。人は元の (4.8, 20.4) へ戻る。台 0 も
      手前の枕地 (4, 0) へ出る。引き返しは 1 回のまま。道を空けた 1 回。詰まらない。0.5 m 取れずに通った物 0。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r20")
    r0, r1, v = w.robots[0], w.robots[1], w.pickers[1]
    r0.serving = None
    W.enter(w, 0, (4.0, 22.15), far=True)
    W.enter(w, 1, (4.0, 17.6))
    W.place(w, 1, (4.8, 20.4))
    w.ground.append(W.crate(0, (3.2, 21.3)))

    def tick(n: int) -> None:
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        for rid, target in ((0, (4.0, 0.0)), (1, (4.0, 40.0))):
            w.robots[rid].pos, _ = traffic.drive(w, rid, target, 0.25, stop=0.0)

    for n in range(1, 4):
        tick(n)
    assert W.at(r0.pos, 4.0, 22.4) and W.at(r1.pos, 4.0, 18.35) and W.at(v.pos, 4.8, 21.19)
    assert _counts(w) == (0, 1, 0, 1)
    far = 0.0
    for n in range(4, 241):
        tick(n)
        far = max(far, v.pos[1])
    st = W.stats(w)
    assert far == pytest.approx(22.88, abs=1e-6)
    assert W.at(r0.pos, 4.0, 0.0) and W.at(r1.pos, 4.0, 40.0) and W.at(v.pos, 4.8, 20.4)
    assert _counts(w) == (0, 1, 0, 1)
    assert (st.n_forced, st.n_forced_crate, st.stalled) == (0, 0, False)


def test_req03_only_the_person_whose_leaving_opens_the_way_is_asked() -> None:
    """向かい合う 2 人と、片方の側の箱の組では、空ければ通れる 1 人だけに頼む。幅 0.38 m・畝間 2.0 m。人 1
    （左 y = 20.0）と、その足元の箱（左 y = 19.8）、人 2（右 y = 19.6）。人 1 が空けても、人 2 と箱で通れない
    （2.144 > 2.0）。人 2 が空ければ、人 1 と箱は同じ側なので通れる（動かない人 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0。
    よけも要らない）。頼むのは人 2 だけで、歩く先は、残る人 1 からも箱からも 1.58 m 離れる 20.0 + 1.58 = 21.58。
    台は (4, 18.9) から奥の枕地 (4, 40) へ（0.25 m/tick）。
    - 1 tick 目: 次の 19.15 の横の範囲（19.915 まで）に、人 2（19.6）と箱（19.8）が入るので、台は止まる
      （0.5 s・1 回）。人 2 は、もう横の範囲（18.9 + 0.765 = 19.665）の中なので、この tick に頼む。
    - 2 tick 目から: 人 2 は 0.395 m/tick で歩く（2〜6 tick 目に 19.6 + 0.395 × (n − 1)。6 tick 目に 21.575）。
      台は 0.25 m/tick で進む（2 tick 目 19.15: 横の範囲 19.915 に入るのは箱だけ。人 2 は 19.995）。人の方が
      速いので、もう止まらない。86 tick 目（1 + 21.1 ÷ 0.25 = 85.4）に奥の枕地へ出る。
    - 人 2 のいちばん先は、通れない組が解ける 20.0 + 2 × 0.765 = 21.53 より先で、歩く先 21.58 まで（6 tick 目の
      21.575 で組は解けている。そこで頼みが終わって止まるか、残りの 0.005 m も歩くかは、決めない）。
    - 人 1 は動かない。人 2 は、台が通った後、元の (4.8, 19.6) へ戻る。道を空けた 1 回。"""
    phys = W.phys_fix(1, W038)
    w = W.lane_world(phys, "vsp_r20")
    r, a, b = w.robots[0], w.pickers[1], w.pickers[2]
    r.serving = None
    W.enter(w, 0, (4.0, 18.9))
    W.place(w, 1, (3.2, 20.0))
    W.place(w, 2, (4.8, 19.6))
    w.ground.append(W.crate(0, (3.2, 19.8)))
    far = 0.0
    for n in range(1, 121):
        W.tick_with(w, phys, [1, 2], n, target=(4.0, 40.0), stop=0.0)
        far = max(far, b.pos[1])
        st = W.stats(w)
        assert W.at(a.pos, 3.2, 20.0), n
        assert W.at(r.pos, 4.0, min(18.9 + 0.25 * (n - 1), 40.0)), n
        if n <= 6:
            assert W.at(b.pos, 4.8, 19.6 + 0.395 * (n - 1)), n
        assert st.n_step_back == (1 if n >= 2 else 0), n
        assert (st.person_wait_s, st.n_person_waits) == (0.5, 1), n
    assert 21.53 < far <= 21.58 + 1e-6 and W.at(b.pos, 4.8, 19.6)
    assert _counts(w) == (0, 0, 0, 1) and W.stats(w).n_forced == 0


# ===== 要件 7（待っても解けない相手・待つ見込みの範囲） =====
@pytest.mark.parametrize("training,kg,waits", [("vsp_r20", 0.90, False), ("vsp_r20", 0.70, True),
                                               ("vsp_r25", 0.58, True), ("vsp_r25", 0.70, False)])
def test_req07_wait_estimate_by_what_blocks(training: str, kg: float, waits: bool) -> None:
    """離れるまでの見込みは、何が通れなくしているかで範囲を変える。標準 κ3。人の時間の重み 1000（道を空けて
    もらう道は選ばれない）。台は拠点 (0, 0)。相手は通路 2 の y = 20（左の面）。人 1 は、左の面の y = 10 から
    1.5 m おきの 4 房（10・11.5・13・14.5。1 房 kg）を奥へ摘む: 1 房 b = kg ÷ RATE 秒、房の間を歩く 1.5 ÷ 0.79 =
    1.899 s。回る道（通路 0 を渡って、奥の入口から。だれもいない）は、近い道より (40 + 18.8) − 18.8 = 40 m
    長い = 80 s。
    - 畝間 2.0 m（1 人でも通れない: 2.392 > 2.0）: 人が道の範囲（y = 0〜18.8 と横の範囲）から出るまで = 4 房を
      摘み終えるまで = 4 b + 3 × 1.899。この機体は、用を済ませて拠点の側の枕地へ出るまでで比べる（(h7)）:
      戻りは、どちらの入口からも 18.8 m。奥から入った道は、ほかの通路を 1 本渡る 40 ÷ 0.5 = 80 s が乗る →
      回る道の余分は 80 + 80 = 160 s。「待つ」で台が失う時間 = max(0, 離れるまで − 今の所から組の横の範囲の
      始まりまで走る時間)（(h5)。ユーザーの答え 2026-12-23 朝）: 拠点から (4 + 10 − 1.064) ÷ 0.5 = 25.872 s。
      < 160 なら、近い入口で待つ。> 160 なら、回る。
      kg 0.90（b = 46.286）: 185.143 + 5.696 − 25.872 = 164.967 > 160 → 回る（3 房で数えると 138.857 +
      5.696 − 25.872 = 118.681 で、待つ事になる）。
      kg 0.70（b = 36.0）: 144 + 5.696 − 25.872 = 123.824 < 160 → 待つ。
    - 畝間 2.5 m（1 人なら通れ、向かいの箱 (6.05, 11.0) と合わせると通れない: 0.9 + 1.192 + 0.864 = 2.956 >
      2.5）: 人が、箱から 2 × 1.064 = 2.128 m 以内（y = 8.872〜13.128）を出るまで = 3 房（10・11.5・13）を摘んで
      14.5 へ歩き終えるまで = 3 b + 3 × 1.899。(h7) は当たらない。回る道の余分は 80 s。引く走る時間 =
      拠点から人の横の範囲の始まりまで (5 + 8.936) ÷ 0.5 = 27.872 s（箱と組になる所 9.936 までの 29.872 s で
      数えても、下の選びは同じ: 65.31 < 80・83.82 > 80）。
      kg 0.58（b = 29.829）: 89.486 + 5.696 − 27.872 = 67.310 < 80 → 待つ（4 房で数えると 119.314 + 5.696 −
      27.872 = 97.138 で、回る事になる）。
      kg 0.70（b = 36.0）: 108 + 5.696 − 27.872 = 85.824 > 80 → 回る。
    回る: 1 tick 目に通路 0 へ (0, 0.5)。遠回り 1 回。待つ: 0.5 m ずつ入口（中心 x = 4.0 か 5.0）まで枕地を走り、
    着いた後の 2 tick は入口で止まる（人で待った 1.0 s・1 回）。遠回り 0 回。"""
    wide = training == "vsp_r25"
    x, cx = (3.95, 5.0) if wide else (3.2, 4.0)
    w = W.lane_world(_heavy(W.phys_fix(3, W.STANDARD3)), training)
    r = w.robots[0]
    W.place(w, 0, (x, 20.0))
    W.walker(w, 1, x, [10.0, 11.5, 13.0, 14.5], kg, 0.0)
    if wide:
        w.ground.append(W.crate(0, (6.05, 11.0)))
    assert not W.tick(w)
    if not waits:
        assert W.at(r.pos, 0.0, 0.5) and _counts(w) == (1, 0, 0, 0)
        return
    steps = round(cx / 0.5)
    for n in range(2, steps + 3):
        assert not W.tick(w)
        assert W.at(r.pos, min(0.5 * n, cx), 0.0), n
    st = W.stats(w)
    assert (st.person_wait_s, st.n_person_waits) == (1.0, 1) and _counts(w) == (0, 0, 0, 0)


@pytest.mark.parametrize("coming", [True, False])
def test_req07_person_waiting_for_a_vehicle_is_waited_for_only_if_it_comes(coming: bool) -> None:
    """ロボットを待って立つ人は、待っても解けない。向かう台が同じ通路の中にいて、止められていない時だけ、
    その台が着いて交換を終えるまでを見込む。幅 0.38 m・畝間 2.0 m・人の時間の重み 1000。台 0 は拠点から、相手
    （通路 2 の左の面 y = 20）へ。y = 10 の両面に、ロボットを待って立つ 2 人（間は通れない: 2.18 > 2.0）。
    左の人 1 へ、台 1 が向かっている。右の人へ向かう台はいない。
      2 人とも、箱は満杯で、摘む房は残っていない（交換が済めば、終わる）。
    - coming（台 1 が同じ通路の中 (4, 4)）: 人 1 が離れるまで = 土台の道のり (6 + 横 0.8) ÷ 0.5 = 13.6 s（(h9) ①
      「受け渡しの距離 2 m は引かない」）+ 交換 10 s = 23.6 s。「待つ」で失う秒は、組の横の範囲の始まり
      10 − 0.765 = 9.235 へ着くまでを引く（(h5)）: 入口 (4, 0) からなら 18.47 s → 5.13 s。拠点 (0, 0) からなら
      枕地 4 m = 8 s も引く: 26.47 s → 0 s。
    - coming でない（台 1 は拠点 = 通路の外）: ∞。
    - どちらも、頼めば、人が失う秒は 0（(h6)「ロボットを待って立つ人 = 0」。ユーザー判断 2026-12-22。重みが
      1000 でも 0）、間に合うように頼むので、台の遅れも 0 → 土台の道に失う時間が無いのと同じ → 回らずに、近い
      入口へ: 0.5 m ずつ 8 tick で (4, 0)、9 tick 目に通路へ入る。遠回り 0 回。（前は、重みで「頼む」が選ばれ
      ない置き方として、待つか回るかを見ていた。上の判断より前の期待）"""
    w = W.lane_world(_heavy(W.phys_fix(1, W038)), "vsp_r20")
    r0, r1 = w.robots[0], w.robots[1]
    if coming:
        W.enter(w, 1, (4.0, 4.0))
    r1.serving, r1.phase = 1, R.TO_PICKUP
    W.place(w, 0, (3.2, 20.0))
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.place(w, pid, (x, 10.0), kg=0.0, phase=P.WAITING)
        w.pickers[pid].crate_kg = 20.0
    for lead, wait in ((0.0, 5.13), (4.0, 0.0)):
        leg = loss.leg(w, w.traffic, 0, 2, 0.0, 18.8, frozenset({0}), False, lead)
        assert leg.blocked and (leg.delay_s, leg.person_s) == (0.0, 0.0)
        assert leg.wait_s == (pytest.approx(wait) if coming else math.inf), lead
    for n in range(1, 10):
        assert not W.tick(w)
        assert W.at(r0.pos, min(0.5 * n, 4.0), max(0.0, 0.5 * n - 4.0)), n
    st = W.stats(w)
    assert (st.person_wait_s, st.n_person_waits) == (0.0, 0) and _counts(w) == (0, 0, 0, 0)


@pytest.mark.parametrize("y0,down,ys,kg,first,retreats", [
    (13.5, True, [10.0, 11.5, 13.0, 14.5], 0.30, 14.0, 1),      # 台へ向かって来て、止められる → ∞
    (13.5, True, [10.0, 11.5], 0.30, 14.0, 1),                  # 次の房 11.5 も、待つ台の横の範囲 → ∞
    (20.0, True, [10.0, 11.5], 0.20, 19.5, 0),                  # 台が着く前に歩き終える → 22.471 s
    (6.5, False, [10.0, 11.5, 13.0, 14.5], 0.42, 7.0, 0),       # 台から離れる向き → 92.096 s < 114
    (6.5, False, [10.0, 11.5, 13.0, 14.5], 0.70, 6.0, 1),       # 同じ。149.696 s > 114
])
def test_req07_person_picking_toward_a_vehicle_that_cannot_pass_is_not_waited_for(
        y0: float, down: bool, ys: list[float], kg: float, first: float, retreats: int) -> None:
    """人 1 人の横も通れない機体に向かって、摘み進んで来る人は、機体の手前で止められて先へ進めないので、待っても
    解けない（∞。「待つ」を選ばない）。機体から離れる向きの人は、当たらない（もう機体の横の範囲にいる人は、
    次のテスト）。標準 κ3・畝間 2.0 m（横の範囲 1.064 m）・人の時間の重み 1000（道を空けてもらう道は
    選ばれないので、待つか、引き返して隣の通路 x = 2 を渡る道か）。人 1 は、左の面の房 ys（1.5 m おき）を奥へ
    摘む: 1 房 kg ÷ RATE（0.20 kg = 10.286 s、0.30 kg = 15.429 s、0.42 kg = 21.6 s、0.70 kg = 36.0 s）、
    房の間を歩く 1.899 s。台は 1 tick に 0.5 m。
    - 奥から下って来た台（down。拠点 (0, 0) へ）。まっすぐは 13.5 + 4 m。引き返す道は 26.5 + 2 + 40 + 2 m。
      余分 (70.5 − 17.5) ÷ 0.5 = 106 s。台が待つ所は、人の手前 10 + 1.064 = 11.064。向きは、台の今の位置で
      なく、この待つ所から見る（一覧 115）。横の範囲は 12.128 まで。着くのは (13.5 − 11.064) ÷ 0.5 = 4.872 s 後。
      - 4 房: 11.5 へ歩き終えるのは 15.429 + 1.899 = 17.328 s 後で、台はもう 11.064 にいる。11.5 は横の範囲
        の中なので、歩けない → ∞ → 引き返す: (4, 14.0)。引き返し 1 回（当たらないと数えると 4 房 67.410 s < 106 で、
        待つ事になる）。
      - 2 房（10・11.5）: 同じ 1 つめの歩きで止められる → ∞ → 引き返す: (4, 14.0)。引き返し 1 回（当たらないと
        数えると 2 × 15.429 + 1.899 = 32.756 s < 106 で、待つ事になる）。
      - 2 房で、台が遠い（y0 = 20.0）: 11.5 へ歩き終えるのは 10.286 + 1.899 = 12.185 s 後。台はその時
        20 − 6.092 = 13.908 で、横の範囲の端 12.844 は 11.5 より先 → 止められない。摘み終えるのは
        2 × 10.286 + 1.899 = 22.471 s 後。引き返す道の余分は (64 − 24) ÷ 0.5 = 80 s で、それより短い → 待つ:
        そのまま下る (4, 19.5)。引き返し 0 回（着く時刻を見ずに ∞ とすると、引き返して (4, 20.5) になる）。
    - 手前から上って来た台（相手は奥 (3.2, 30)。止まる所 28.8）。人は台から離れる向きに摘むので、4 房を摘み
      終えるまで = 4 b + 3 × 1.899（0.42 kg: 92.096 s。0.70 kg: 149.696 s）。引き返す道は y0 + 2 + 40 + 2 +
      8.8 m（奥から入って 31.2 まで）。用を済ませて拠点の側の枕地へ出るまでで比べる（(h7)）: 戻りは、今の道
      28.8 m = 57.6 s、引き返す道 8.8 m = 17.6 s + ほかの通路を渡る 80 s = 97.6 s（差 40 s）。
      y0 = 6.5: 余分 (59.3 − 22.3) ÷ 0.5 + 40 = 114 s。
      0.42 kg は待つ（人の手前まで進む: (4, 7.0)。横の範囲の端 8.064 < 10）。0.70 kg は引き返す（(4, 6.0)。
      引き返し 1 回）。"""
    w = W.lane_world(_heavy(W.phys_fix(3, W.STANDARD3)), "vsp_r20")
    r = w.robots[0]
    r.serving = None
    W.enter(w, 0, (4.0, y0), far=down)
    W.place(w, 0, (3.2, 30.0))
    W.walker(w, 1, 3.2, ys, kg, 0.0)
    if down:
        assert not W.tick(w, target=(0.0, 0.0), stop=0.0)
    else:
        r.serving = 0
        assert not W.tick(w)
    st = W.stats(w)
    assert W.at(r.pos, 4.0, first)
    assert _counts(w) == (0, retreats, 0, 0) and (st.n_forced, st.person_wait_s) == (0, 0.0)


@pytest.mark.parametrize("toward", [True, False])
def test_req07_person_beside_the_vehicle_is_asked_only_if_walking_to_it(toward: bool) -> None:
    """もう機体の横の範囲にいる人は、次に台の側へ歩く時だけ、待っても解けない（台の側へは歩けない → ∞）。
    離れる向きなら、当たらない。標準 κ3・畝間 2.0 m（横の範囲 1.064 m）・人の時間の重みは設定のまま（1.0）。
    人 1 は、左の面の y = 10 で、10・11.5・13・14.5 の 4 房（0.05 kg ずつ。1 房 2.571 s）を奥へ摘む。
    当たらない時の待つ見込みは 4 × 2.571 + 3 × 1.899 = 10.286 + 5.696 = 15.982 s。台は 0.25 m/tick。
    - toward: 台は奥から下って来て (4, 10.5)（拠点 (0, 0) へ。人は横の範囲 9.436 から の中）。道を空けてもらう
      には、人が、台の前を手前の枕地まで 10 m 歩いて戻る（歩くだけで 2 × 10 ÷ 0.79 = 25.3 s > 15.982）。
      当たらないと数えると、頼まずに待つ事になる。∞ なので、頼む:
      - 1 tick 目: 人は、もう横の範囲の中 → すぐ頼む。台は止まる（次の 10.25 の横の範囲 9.186 から に人）。
      - 人は 2 tick 目から手前へ: y = 10 − 0.395 × (n − 1)。道を空けた 1 回。
      - 台は 1〜3 tick 目に止まり（人で待った 1.5 s・1 回）、4 tick 目（人 8.815 < 9.186）から 0.25 m ずつ下る:
        y = 10.5 − 0.25 × (n − 3)（5 tick 目: 人 8.42 < 10.0 − 1.064 = 8.936。差は 1 tick に 0.145 m 開く）。
    - toward でない: 台は手前から上って来て (4, 9.5)（相手は奥 (3.2, 30)。止まる所 28.8。人は横の範囲 10.564
      まで の中）。人は離れる向きに摘む → 待つ見込み 15.982 s。道を空けてもらうには、人が、止まる所の先
      28.8 + 1.064 + 0.05 = 29.914 まで 19.914 m 歩く（行きだけで 25.2 s > 15.982）→ 頼まずに待つ: 人が
      1 房めを摘み終える（2.571 s = 6 tick 目）前の 5 tick の間、人は動かず、台は (4, 9.5) で止まる（次の 9.75 の
      横の範囲 8.686〜10.814 に人。人で待った 0.5 n 秒・1 回）。道を空けた 0 回。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = W.lane_world(phys, "vsp_r20")
    r, v = w.robots[0], w.pickers[1]
    r.serving = None
    W.enter(w, 0, (4.0, 10.5 if toward else 9.5), far=toward)
    W.place(w, 0, (3.2, 30.0))
    W.walker(w, 1, 3.2, [10.0, 11.5, 13.0, 14.5], 0.05, 0.0)
    if not toward:
        r.serving = 0
    for n in range(1, 13 if toward else 6):
        if toward:
            assert not W.tick_with(w, phys, [1], n, target=(0.0, 0.0), stop=0.0)
        else:
            assert not W.tick_with(w, phys, [1], n)
        st = W.stats(w)
        if toward:
            assert W.at(r.pos, 4.0, 10.5 - 0.25 * max(n - 3, 0)), n
            assert W.at(v.pos, 3.2, 10.0 - 0.395 * (n - 1)), n
            assert st.n_step_back == (1 if n >= 2 else 0), n
            assert st.person_wait_s == pytest.approx(0.5 * min(n, 3)), n
        else:
            assert W.at(r.pos, 4.0, 9.5) and W.at(v.pos, 3.2, 10.0) and st.n_step_back == 0, n
            assert st.person_wait_s == pytest.approx(0.5 * n), n
        assert (st.n_person_waits, st.n_forced) == (1, 0), n
    assert _counts(w) == (0, 0, 0, 1 if toward else 0)
