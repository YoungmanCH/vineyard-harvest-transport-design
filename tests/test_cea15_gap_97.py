"""もう入れた直し 8 件の場面のテスト（番号は、直しの表の並び。8 は取り下げ）: (h1)(h5)(h6)(h10)(w4)(m1)。

期待値は、計画書 §2 の要件の文と寸法からの手計算（docstring の式）。コードを動かして出た値は写していない。
どれも、畝間 2.0 m の通路 2（中心 x = 4.0・面 3.2 と 4.8）・畝の長さ 40 m・台 1 台（0.5 m/s。1 tick 0.25 m）・
人 0.79 m/s（1 tick 0.395 m）・1 tick 0.5 s・交換 10 s。tick の中では、人が先、台が後に動く。
b = 横の範囲 = 全長 ÷ 2 + 0.5: w038（0.38 × 0.53 m）は 0.765 m、w060（0.60 × 0.89 m）は 0.945 m。
どちらの機体も、人 1 人の横は（要れば人が寄って）通れ、向かい合う 2 人（畝に沿って 2b 以内）の間は通れない。
頼まれた人が歩く先 = 残る人から 2b + 0.05 先: w038 は 1.58 m（歩き 1.58 ÷ 0.79 = 2.0 s）、w060 は 1.94 m（2.4557 s）。
頼む時 = 台が組の横の範囲に着くまでの秒 ≤ 歩く秒 + 1.0（(h6)）。道のりで言うと 1.5 m（w038）・1.7278 m（w060）。
人が失う秒 = 歩く + 待つ（歩き終えてから、台が、残る人の横を通り過ぎるまで = 1.0 + 2b ÷ 0.5）+ 戻る:
w038 は 2.0 + 4.06 + 2.0 = 8.06、w060 は 2.4557 + 4.78 + 2.4557 = 9.6914（頼むのが間に合う時。台の遅れは 0）。
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from tests import _world15 as W
from tests import _world15_more as M
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import core, loss, use_ask

BODIES = ("w038", "w060")
SIZE = {"w038": (0.38, 0.53), "w060": (0.60, 0.89)}
LONG = 6000.0 * W.RATE                          # 6000 s 摘み続ける房 [kg]
LOST = {"w038": 2 * 1.58 / 0.79 + 4.06, "w060": 2 * 1.94 / 0.79 + 4.78}      # 上の「人が失う秒」


def _lane(phys: PhysicsParams, y: float | None = None) -> World:
    """人はみな終えた世界。y を渡せば、台 0 を、空の通路 2 の (4, y) へ置く。"""
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    if y is not None:
        W.enter(w, 0, (4.0, y))
    return w


def _full(w: World, y: float) -> None:
    """人 0 が (3.2, y) で満杯で待ち、台 0 がそこへ向かう。"""
    W.place(w, 0, (3.2, y), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, None


def _step(w: World, phys: PhysicsParams, n: int, pids: range = range(4)) -> None:
    """n 番めの tick: 人 pids → 台 0。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


# ===== 1. 見込んだ場所の先にいる台も、①②③ を比べる =====
@pytest.mark.parametrize("body", BODIES)
def test_1_vehicle_already_beyond_goes_back_to_the_spot_instead_of_holding_people(body: str) -> None:
    """(h10)「満杯を待つ場所」の ①②③ は、もう見込んだ場所の先にいる台も比べる（決め D1 2026-12-23 で ① が「待つ所へ
    戻る」に替わり、4e が期待を手で出し直した。前の書き手 71。前の期待は ③ 枕地へ出る）。
    相手（人 0）は 19・20 の 2 房を 5 kg ずつ摘み、箱（20 kg）の中身は 10 kg。満杯は 20 の房で、見込んだ場所は 20。
    満杯まで 10 kg ÷ (70/3600) = 514.29 s（+ 19 → 20 を歩く 1 ÷ 0.79 = 1.27 s で 515.56 s、1032 tick 目）。
    台 (4, 30) の横に、向かい合う人 1 (3.2, 30.3)・人 2 (4.8, 30.3)。人 1 は 0.2 kg（10.3 s）摘んだら 29 へ歩く
    ので、台が 30 にいる間は、台の横（人 2 と台の間）を通れない。
    - ① 待つ所 20 + b + 0.05（w038 20.815・w060 20.995）へ戻る: 道に人はいない（相手の最後の房 20 は、待つ所の横の範囲
      20.05 から外れる。人 1・2 は台の後ろ）。走る (30 − 20.815) ÷ 0.5 = 18.37 s < 514.29 → 514.29 s。だれも失わない。
    - ③ 手前の枕地へ出て、相手の後ろへ入り直す: 走る 88.4 s 以下 < 514.29 → 514.29 s。だれも失わない。
    - 同じ → (h5)「同じ時間の時」の順（何も選んでいない 1 tick 目は、待つ → 回る → 道を空けてもらう）で ①。
    期待: y = 30 − 0.25 n を 36 tick（21.0 まで）、37 tick 目に待つ所、その後は満杯まで動かない。人 1 が歩き始める
    21 tick 目に、台は 24.75（25 より手前）。相手が満杯になるまで、だれも、台のために止まらない。だれにも頼まない。"""
    phys = W.phys_fix(2, SIZE[body])
    w = _lane(phys, 30.0)
    r, tr = w.robots[0], w.traffic
    W.walker(w, 0, 3.2, [19.0, 20.0], 5.0, 10.0)
    W.walker(w, 1, 3.2, [30.3, 29.0, 28.0, 27.0], 0.2, 0.0)
    W.walker(w, 2, 4.8, [30.3], LONG, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 20.0)
    ys, asked = [], False
    for n in range(1, 1201):
        _step(w, phys, n, range(3))
        ys.append(r.pos[1])
        asked = asked or bool(tr.asking.get(0))
        if w.pickers[0].phase in (P.WAITING, P.EXCHANGING):
            break
    assert w.pickers[0].phase in (P.WAITING, P.EXCHANGING)
    assert tr.person_block_s[:3] == pytest.approx([0.0, 0.0, 0.0])
    spot = 20.0 + {"w038": 0.765, "w060": 0.945}[body] + 0.05
    assert ys[:36] == pytest.approx([30.0 - 0.25 * n for n in range(1, 37)], abs=1e-6)
    assert ys[36:] == pytest.approx([spot] * (len(ys) - 36), abs=1e-6)
    assert not asked and W.stats(w).n_step_back == 0


# ===== 2. 枕地で「頼む」と決めた台は、通路に入っても、決めを失わない =====

@pytest.mark.parametrize("body, pick_s, ask, to", [("w038", 29.0, 32, 11.58),
                                                   ("w060", 30.0, 31, 11.94)])
def test_2_choice_to_ask_made_at_the_gate_survives_entering(body: str, pick_s: float, ask: int, to: float) -> None:
    """(h5)「頼んだら、選び直さない」: 入口で「道を空けてもらう」を選んだ台は、通路に入った次の tick に、
    「待つ」へ替えない。相手（人 0）は (3.2, 30) で摘み、満杯まで 50 s ≤ 走る 28.8 ÷ 0.5 = 57.6 s なので、すぐ入る。
    人 2 (4.8, 10) は長く摘む。人 1 は (3.2, 9.5) から、最後の房 (3.2, 10) へ歩く途中（房は pick_s 秒と見込む）。
    1 tick 目の比べ（人は先に 0.395 m 歩いて、残り 0.105 m = 0.133 s）。組の始まり 10 − b まで 18.47 s・18.11 s:
    - 待つ = 0.133 + pick_s − 着くまで = 10.66 s（w038。29 s）・12.02 s（w060。30 s）。
    - 頼む: 人 1 は、歩いて行く先の房にいると見る人（(h9)。元へ戻る人）→ 歩く + 待つ + 戻る = 8.06 s・9.69 s。
    → 頼む。1 tick 目の後に、房の量を 4 s ぶん減らす（見込みより早く摘み終える房だった）。2 tick 目からは、待つ = 6.66・8.02 s が、
    頼む 8.06・9.69 s より小さいが、選び直さない。
    期待: 頼む tick は、台が 10 − b − (歩く + 1.0) × 0.5 = 7.735・7.327 より先にいる初めの tick = tick の初めが
    7.75・7.5 の 32・31 番め。歩く先 10 + 2b + 0.05 = 11.58・11.94。台は 1 度も止まらず y = 0.25 n
    （相手の手前 28.8 に着く前の 115 tick 目 = 28.75 まで見る）。空けたのは 1 回。"""
    phys = W.phys_real(body, "kg20")
    w = _lane(phys)
    r, tr = w.robots[0], w.traffic
    W.walker(w, 0, 3.2, [30.0, 31.0, 32.0], 5000.0 * W.RATE, w.box_kg - 50.0 * W.RATE)
    W.walker(w, 1, 3.2, [10.0], pick_s * W.RATE, 0.0, phase=P.MOVING)
    w.pickers[1].pos = (3.2, 9.5)
    W.walker(w, 2, 4.8, [10.0], LONG, 0.0)
    r.pos, r.serving, r.phase, r.goal = (4.0, 0.0), 0, R.TO_PICKUP, (3.2, 30.0)
    first = None
    for n in range(1, 116):
        _step(w, phys, n, range(3))
        if n == 1:
            w.pickers[1].seq = (replace(w.pickers[1].seq[0], mass=(pick_s - 4.0) * W.RATE),)
        if first is None and tr.asking.get(0):
            first = (n, dict(tr.asking[0]))
        assert W.at(r.pos, 4.0, 0.25 * n), (n, r.pos)
    assert first is not None and first[0] == ask
    assert first[1] == pytest.approx({1: to})
    st = W.stats(w)
    assert (st.n_step_back, st.person_wait_s, st.n_retreat) == (1, 0.0, 0)


# ===== 3. 枕地から頼む見込みに、入口まで走る道のりを入れる =====
def _gate_pair(body: str, pick_s: float) -> tuple[PhysicsParams, World]:
    """台は拠点 (0, 0)。入口 (4, 0) まで 4 m。満杯の相手 (3.2, 30)。人 1・2 が y = 1.0 で向かい合い、pick_s 秒摘む。"""
    phys = W.phys_real(body, "kg20")
    w = _lane(phys)
    _full(w, 30.0)
    W.walker(w, 1, 3.2, [1.0], pick_s * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [1.0], pick_s * W.RATE, 0.0)
    return phys, w


@pytest.mark.parametrize("body", BODIES)
def test_3_estimate_of_asking_from_the_headland_counts_the_run_to_the_gate(body: str) -> None:
    """(h5)「枕地を走って入口へ着くまでの分も、同じに引く。頼む時の台が遅れる時間（(h6)）…と、同じ測り方」。
    組の範囲の始まり 1.0 − b まで、入口から 0.235 m・0.055 m、今の所からは + 4 m = 8.47 s・8.11 s。歩く 2.0・2.4557 s
    + 1.0 s より長いので、間に合う: 台の遅れ 0、人が失う = 8.06・9.6914（ファイルの初めの式）。
    （入口から測ると、0.47 s・0.11 s しか無く、台が 1.53 s・2.35 s 遅れる事になる。）"""
    _, w = _gate_pair(body, 6000.0)
    got = M.ask_cost(w, w.traffic, 0, 2, 0.0, 28.8, frozenset({0}), approach_m=4.0)
    assert got == pytest.approx((0.0, LOST[body]), abs=1e-6)


@pytest.mark.parametrize("body, pick_s, ask", [("w038", 17.3, 12), ("w060", 18.9, 11)])
def test_3_vehicle_on_the_headland_asks_in_time_and_never_stops(body: str, pick_s: float, ask: int) -> None:
    """(h5) 同じ置き方で、人が pick_s 秒で摘み終えて去る時。待つ = (pick_s − 0.5) − 8.47 = 8.33 s（w038）・
    − 8.11 = 10.29 s（w060）> 頼む 8.06・9.69 → 頼む。（入口から測ると、頼む = 台 1.53 + 人 7.06 = 8.59・
    2.35 + 8.69 = 11.04 で、待つを選ぶ。）
    期待: 頼む tick は、組の始まりまでの道のり 4.235・4.055 − 0.25 (n − 1) ≤ 1.5・1.7278 の初め = 12・11。
    だから台は止まらない: 16 tick で入口（x = 0.25 n）、その後 y = 0.25 (n − 16)。空けたのは人 1 の 1 回。"""
    phys, w = _gate_pair(body, pick_s)
    r, tr = w.robots[0], w.traffic
    first = None
    for n in range(1, 41):
        _step(w, phys, n, range(3))
        if first is None and tr.asking.get(0):
            first = (n, sorted(tr.asking[0]))
        assert W.at(r.pos, min(0.25 * n, 4.0), max(0.25 * (n - 16), 0.0)), (n, r.pos)
    assert first == (ask, [1])
    st = W.stats(w)
    assert (st.n_step_back, st.person_wait_s, st.aisle_wait_s) == (1, 0.0, 0.0)


# ===== 4. 歩けずにいる相手のために枕地へ出る時は、すぐ頼む =====
@pytest.mark.parametrize("body, ask, to", [("w038", 4, 15.42), ("w060", 3, 15.06)])
def test_4_vehicle_leaving_for_a_stuck_partner_asks_people_on_the_way_out(body: str, ask: int, to: float) -> None:
    """(h10)「相手が乗り物のために歩けずにいる時は、枕地へ出て、入口で待つ」「枕地へ出る道…では、すぐ頼む」。
    台 (4, 20) は、相手（人 0。(3.2, 22)・見込んだ場所 24・満杯まで長い）の摘み終えた側。相手は、道を空けた後で、
    まだ元の房へ戻れずにいる（毎 tick、そう置く）。出る道の y = 17 に、向かい合って長く摘む人 1・2。先の側の枕地へ
    出る道には、同じ組が 2 つ（y = 28・33。人 3〜6）あり、人が失う時間が大きい → 摘み終えた側へ出る（(h5) の比べ）。
    期待: 台は y = 20 − 0.25 n で、止まらずに枕地へ出る（80 tick 目。その後、どちらの入口で待つかは、(h5) の比べで、
    ここでは見ない）。満杯の見込みを待たずに頼む:
    組の始まり 17 + b まで 2.235・2.055 m − 0.25 (n − 1) ≤ 1.5・1.7278 の初めの tick = 4・3。同じ条件の 2 人では、
    番号の若い人 1 へ。歩く先 17 − 2b − 0.05 = 15.42・15.06。"""
    phys = W.phys_fix(2, SIZE[body])
    w = _lane(phys, 20.0)
    r, tr = w.robots[0], w.traffic
    W.walker(w, 0, 3.2, [22.0, 23.0, 24.0], 5.0, 2.0)
    W.place(w, 1, (3.2, 17.0), kg=LONG)
    W.place(w, 2, (4.8, 17.0), kg=LONG)
    for q, x, y in ((3, 3.2, 28.0), (4, 4.8, 28.0), (5, 3.2, 33.0), (6, 4.8, 33.0)):
        W.place(w, q, (x, y), kg=LONG)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 24.0)
    first = None
    for n in range(1, 81):
        tr.displaced[0] = (3.2, 22.0)
        W.tick_with(w, phys, [1, 2], n, target=r.goal)
        if first is None and tr.asking.get(0):
            first = (n, dict(tr.asking[0]))
        assert W.at(r.pos, 4.0, 20.0 - 0.25 * n), (n, r.pos)
    assert first is not None and first[0] == ask
    assert first[1] == pytest.approx({1: to})
    assert W.stats(w).person_wait_s == 0.0


@pytest.mark.parametrize("body", BODIES)
def test_4_vehicle_leaving_for_a_stuck_partner_takes_the_side_where_nobody_loses(body: str) -> None:
    """(h10)「枕地へ出る。どちらの枕地かは (h5) の見込みで比べる」。上と同じ場面で、先の側に組が無い時。摘み終えた側は、
    向かい合う 2 人に空けてもらう（人が失う）。先の側は、相手 1 人の横を通るだけ（だれも失わない）。満杯までは、どちらも長い。
    期待: 台は y = 20 + 0.25 n で、だれにも頼まずに、先の側へ出る（80 tick 目に 40）。"""
    phys = W.phys_fix(2, SIZE[body])
    w = _lane(phys, 20.0)
    r, tr = w.robots[0], w.traffic
    W.walker(w, 0, 3.2, [22.0, 23.0, 24.0], 5.0, 2.0)
    W.place(w, 1, (3.2, 17.0), kg=LONG)
    W.place(w, 2, (4.8, 17.0), kg=LONG)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 24.0)
    for n in range(1, 81):
        tr.displaced[0] = (3.2, 22.0)
        W.tick_with(w, phys, [1, 2], n, target=r.goal)
        assert not tr.asking.get(0), n
        assert W.at(r.pos, 4.0, 20.0 + 0.25 * n), (n, r.pos)


# ===== 5. もう受け渡した相手は、離れる向きの時、組に数えない =====
@pytest.mark.parametrize("body", BODIES)
def test_5_served_partner_behind_is_not_part_of_a_group(body: str) -> None:
    """(h1)「見ないのは…③受け渡した相手…から離れる向きに動く時の、その人」。
    台 (4, 20) が、後ろの人 1 (3.2, 19.6) に受け渡した後、奥の相手 (3.2, 34) へ向かう。向かいの先に人 2 (4.8, 20.9)
    （人 1 と 1.3 m ≤ 2b = 1.53・1.89。人 1 を数えれば、通れない組）。人 1 を見ないので、人 2 は 1 人 = 横を通れる。
    期待: 見込みは、通れない組が無い・頼む人もいない。台は y = 20 + 0.25 n で 32.8（34 − 1.2。51.2 → 52 tick 目）まで
    止まらず、だれも道を空けない。"""
    phys = W.phys_real(body, "kg20")
    w = _lane(phys, 20.0)
    r, tr = w.robots[0], w.traffic
    W.walker(w, 1, 3.2, [19.6], LONG, 0.0)
    W.walker(w, 2, 4.8, [20.9], LONG, 0.0)
    _full(w, 34.0)
    traffic.handed(w, 0, 1)
    assert not loss.leg(w, tr, 0, 2, 20.0, 32.8, frozenset({0})).blocked
    assert use_ask.plan(w, tr, 0, 2, 20.0, 32.8, frozenset({0})) == []
    for n in range(1, 53):
        _step(w, phys, n, range(3))
        assert not tr.asking.get(0), (n, tr.asking.get(0))
        assert W.at(r.pos, 4.0, min(20.0 + 0.25 * n, 32.8)), (n, r.pos)
    assert (W.at(w.pickers[1].pos, 3.2, 19.6), W.at(w.pickers[2].pos, 4.8, 20.9)) == (True, True)
    assert W.stats(w).n_step_back == 0


# ===== 6. 1 人が空ければ通れる 3 人の組では、その 1 人だけに頼む =====
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("body, ask, to", [("w038", 51, 22.08), ("w060", 50, 22.44)])
def test_6_only_the_one_who_frees_the_group_of_three_is_asked(body: str, ask: int, to: float, left: bool) -> None:
    """(h6)「1 人が空ければ通れる人がいる組…では、その 1 人だけに頼む」。人 1 が片側の y = 20、人 2・3 が向かいの側の
    20.0 と 20.5。人 1 が空ければ、残りは片側だけで通れる（人 2 か 3 が空けても、人 1 と残りの 1 人が向かい合う）。
    期待: 頼むのは人 1 だけ。歩く先は、残る人のうち先にいる人 3 から: 20.5 + 2b + 0.05 = 22.08・22.44。
    頼む tick: 台 y = 5 + 0.25 (n − 1) ≥ 20 − b − 0.5 × (歩く + 1.0)。歩く 2.08 ÷ 0.79 = 2.633・2.44 ÷ 0.79 = 3.089 s
    → 17.418・17.011 → n = 51（17.5）・50（17.25）。台は止まらず y = 5 + 0.25 n。人 2・3 は動かない。
    左右を入れ替えても同じ。"""
    phys = W.phys_real(body, "kg20")
    w = _lane(phys, 5.0)
    r, tr = w.robots[0], w.traffic
    a, c = (3.2, 4.8) if left else (4.8, 3.2)
    for pid, x, y in ((1, a, 20.0), (2, c, 20.0), (3, c, 20.5)):
        W.walker(w, pid, x, [y], LONG, 0.0)
    _full(w, 36.0)
    asked: dict[int, tuple[int, float]] = {}
    for n in range(1, 110):
        _step(w, phys, n)
        for q, y in tr.asking.get(0, {}).items():
            asked.setdefault(q, (n, round(y, 6)))
        assert W.at(r.pos, 4.0, 5.0 + 0.25 * n), (n, r.pos)
        assert W.at(w.pickers[2].pos, c, 20.0) and W.at(w.pickers[3].pos, c, 20.5), n
    assert asked == {1: (ask, to)}
    assert W.stats(w).n_step_back == 1


# ===== 7. これから積む箱と、並ぶ箱を、頼む相手の選びで数えない =====
def _crates(body: str, pick_s: float) -> tuple[PhysicsParams, World]:
    """置き運用。台 (4, 5) が、箱 1 (3.2, 20) を回収しに行く。箱 2 (3.2, 19.4) は並ぶ箱（0.6 m ≤ b）。向かいに人 3
    (4.8, 19.5)。手前の y = 10 に、向かい合う人 1・2（pick_s 秒摘む）。"""
    phys = W.phys_real(body, "kg20")
    w = _lane(phys)
    r = w.robots[0]
    r.serving, r.phase = None, R.IDLE
    W.enter(w, 0, (4.0, 5.0))
    w.ground = [W.crate(1, (3.2, 20.0)), W.crate(2, (3.2, 19.4))]
    W.walker(w, 1, 3.2, [10.0], pick_s * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [10.0], pick_s * W.RATE, 0.0)
    W.walker(w, 3, 4.8, [19.5], LONG, 0.0)
    r.target, r.phase = w.ground[0], R.TO_PICKUP
    return phys, w


@pytest.mark.parametrize("body", BODIES)
def test_7_crates_to_be_loaded_do_not_make_a_group_to_ask(body: str) -> None:
    """(h1)「見ないのは…②回収する箱と、それを積む所に並ぶ箱（その箱から通路に沿って横の範囲以内）」。
    箱 1・2 を見ないので、人 3 は 1 人 = 通れる。頼む組は、人 1・2 だけ: 頼む人は、番号の若い人 1。
    見込み = 台の遅れ 0（範囲の始まりまで 4.235 ÷ 0.5 = 8.47 s・4.055 ÷ 0.5 = 8.11 s > 歩く + 1.0）、人が失う 8.06・9.6914。"""
    _, w = _crates(body, 6000.0)
    items = use_ask.plan(w, w.traffic, 0, 2, 5.0, 18.8)
    assert [i.pid for i in items] == [1]
    assert M.ask_cost(w, w.traffic, 0, 2, 5.0, 18.8) == pytest.approx((0.0, LOST[body]), abs=1e-6)


@pytest.mark.parametrize("body, ask", [("w038", 12), ("w060", 11)])
def test_7_vehicle_going_to_load_asks_the_pair_and_never_stops(body: str, ask: int) -> None:
    """(h5) 同じ置き方で、人 1・2 が 24 s で摘み終えて去る時。待つ = 23.5 − 8.47 = 15.03 s・23.5 − 8.11 = 15.39 s >
    頼む 8.06・9.69 → 頼む。（人 3 も頼む相手に数えると、人の秒が 2 組分になり、待つを選ぶ。）
    期待: 頼む tick は 4.235・4.055 − 0.25 (n − 1) ≤ 1.5・1.7278 の初め = 12・11。頼むのは人 1 だけ。台は止まらず
    y = 5 + 0.25 n（箱の手前 18.8 に着く前の 55 tick 目 = 18.75 まで）。人 3 は動かない。"""
    phys, w = _crates(body, 24.0)
    r, tr = w.robots[0], w.traffic
    asked: dict[int, int] = {}
    for n in range(1, 56):
        _step(w, phys, n)
        for q in tr.asking.get(0, {}):
            asked.setdefault(q, n)
        assert W.at(r.pos, 4.0, 5.0 + 0.25 * n), (n, r.pos)
        assert W.at(w.pickers[3].pos, 4.8, 19.5), n
    assert asked == {1: ask}
    assert W.stats(w).person_wait_s == 0.0


@pytest.mark.parametrize("body", BODIES)
def test_7_crate_left_where_the_vehicle_loaded_does_not_make_a_group_to_ask(body: str) -> None:
    """(h1)「③…積んだ所に残る箱から離れる向きに動く時の、その箱」。台 (4, 20) が、(3.2, 20) の箱を積んだ後、奥へ進む。
    積んだ所の、0.5 m 後ろに残る箱 (3.2, 19.5) は見ないので、向かいの人 3 (4.8, 20.6)（箱と 1.1 m ≤ 2b）は 1 人 =
    通れる。頼む人はいない。"""
    w = _lane(W.phys_real(body, "kg20"), 20.0)
    w.ground = [W.crate(2, (3.2, 19.5))]
    W.walker(w, 3, 4.8, [20.6], LONG, 0.0)
    w.robots[0].serving, w.robots[0].phase = None, R.TO_DEPOT
    core.loaded_at(w, 0, (3.2, 20.0))
    assert use_ask.plan(w, w.traffic, 0, 2, 20.0, 40.0) == []


# ===== 8. 枕地の線の上で受け渡す時の交換の秒を、見込みに入れる =====
@pytest.mark.parametrize("body", BODIES)
def test_9_seconds_spent_driving_to_the_gate_are_not_waiting(body: str) -> None:
    """(m1)(h10) 満杯を待った秒 = 走り終えてから待った秒。台は拠点 (0, 0) から、入口 (4, 0) まで 4 m = 8 s = 16 tick
    走り、相手（(3.2, 20)。満杯まで 18 kg ÷ (70/3600) = 925.7 s）が満杯に近づくまで、入口で待つ。
    期待: 16 tick 目まで 0 s、その後は 1 tick に 0.5 s（30 tick 目で 7.0 s）。"""
    phys = W.phys_fix(2, SIZE[body])
    w = _lane(phys)
    r = w.robots[0]
    W.walker(w, 0, 3.2, [20.0, 21.0, 22.0], 5.0, 2.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 22.0)
    for n in range(1, 31):
        _step(w, phys, n, range(1))
        assert W.at(r.pos, min(0.25 * n, 4.0), 0.0), (n, r.pos)
        assert r.wait_empty_s == pytest.approx(0.5 * max(n - 16, 0), abs=1e-6), n


def test_9_rest_of_the_tick_after_reaching_the_gate_is_waiting() -> None:
    """(m1) 同じ場面を、入口の 0.1 m 手前 (3.9, 0) から: 走る 0.1 ÷ 0.5 = 0.2 s、待つ 0.3 s。"""
    phys = W.phys_fix(2, SIZE["w038"])
    w = _lane(phys)
    r = w.robots[0]
    W.walker(w, 0, 3.2, [20.0, 21.0, 22.0], 5.0, 2.0)
    r.pos, r.serving, r.phase, r.goal = (3.9, 0.0), 0, R.TO_PICKUP, (3.2, 22.0)
    _step(w, phys, 1, range(1))
    assert W.at(r.pos, 4.0, 0.0)
    assert r.wait_empty_s == pytest.approx(0.3, abs=1e-6)


def test_9_rest_of_the_tick_after_reaching_the_waiting_spot_is_waiting() -> None:
    """(m1)(h10) 受け渡しの距離（2 m）の中で、待つ所へ寄る台。w038。相手は 15〜20 を摘み（満杯まで 514 s）、見込んだ
    場所は 20。台 (4, 20.5) は先の側で、待つ所は 20 + b + 0.05 = 20.815。ほかに人はいないので、だれも失わず、①②③ は
    同じ見込み（満杯まで）→ 待つ（①）。
    期待: 1 tick 目 20.75（待ち 0）。2 tick 目 20.815 に着く: 走る 0.065 ÷ 0.5 = 0.13 s、待つ 0.37 s。3 tick 目 + 0.5 s。"""
    phys = W.phys_fix(2, SIZE["w038"])
    w = _lane(phys, 20.5)
    r = w.robots[0]
    W.walker(w, 0, 3.2, [15.0, 16.0, 17.0, 18.0, 19.0, 20.0], 5.0, 10.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 20.0)
    before = r.wait_empty_s
    for n, y, wait in ((1, 20.75, 0.0), (2, 20.815, 0.37), (3, 20.815, 0.87)):
        _step(w, phys, n, range(1))
        assert W.at(r.pos, 4.0, y), (n, r.pos)
        assert r.wait_empty_s - before == pytest.approx(wait, abs=1e-6), n


def test_9_rest_of_the_row_counts_what_is_left_of_the_present_bunch() -> None:
    """(h10)「空いている畝がもう無く、今の畝の残りの房が箱の残りより少ない時は、残りの房を摘み終えるまで」。
    房 2 つ（1 房 2 kg）の 1 つ目。空の箱（残り 20 kg）。摘んでいる人・交換の途中の人（摘みかけの房 0.5 kg）は
    0.5 + 2.0 = 2.5 kg。1 つ目へ歩いている人は 2.0 + 2.0 = 4.0 kg。÷ (70/3600) kg/s。"""
    w = _lane(W.phys_fix(2, SIZE["w038"]))
    w.board.taken[:] = [True] * len(w.board.taken)
    for phase, left, kg in ((P.PICKING, 0.5, 2.5), (P.MOVING, 0.0, 4.0), (P.EXCHANGING, 0.5, 2.5)):
        W.walker(w, 1, 3.2, [20.0, 21.0], 2.0, 0.0, phase=phase)
        w.pickers[1].pick_left = left
        assert core.fill_s(w, w.traffic, 1) == pytest.approx(kg / W.RATE), phase
