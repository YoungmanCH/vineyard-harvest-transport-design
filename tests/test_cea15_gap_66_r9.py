"""(h10) 枕地へ出る途中で、同じ相手が満杯で待ち始めた時の比べ（引き返す・出て入り直す）。文からの手計算（66。2026-12-23）。

畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s（1 tick 0.25 m）・人 0.79 m/s・拠点は y = 0 の側。
相手 0 は (3.2, 20)。受け渡す所は 1.2 m 手前（下からは 18.8、上からは 21.2）。横の範囲 b: 幅 0.38 が 0.765、1.32 が 1.5115。
見込み = 道のり ÷ 速さ + 台が失う + 人が失う × 1.0（+ 1.32 だけ、(h7) の戻る時間）。同じなら、出続ける。

「交換の途中の人」には、交換が終わるまで頼めない。着いてから待つ分だけを数えるので、どの道で行っても、頼める時刻は同じ
（その後に人が失う分も同じ）→ 引き返す = 出て、同じ入口から入り直す（同点）。
選びは、台の向きと、出ると決めた覚え（decide.leaving）の両方で見る。引き返すと決めた後の道は、ふつうの (h5) で毎 tick 比べる
ので、向きだけでは、選びが見えない事がある。
頼める 2 人の組（幅 0.38）に空けてもらうと、少なくとも 1.58 m よけて戻る 3.16 ÷ 0.79 = 4.0 s を人が失う。
"""
from __future__ import annotations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide
from tests import _world15 as W

W038 = (0.38, 0.53)
LONG = 60000.0


def _full(size: tuple[float, float], y: float, out: float, how: str, n: int = 1,
          far: bool = False) -> tuple[World, PhysicsParams]:
    """台 0 は (4, y)。枕地 out へ how で出ると決めた後で、相手 0 (3.2, 20) が、いま満杯で待っている。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=n)
    for q in w.pickers:
        q.phase = P.DONE
    for rb in w.robots:
        rb.serving, rb.goal, rb.phase = None, None, R.IDLE
    W.enter(w, 0, (4.0, y), far=far)
    W.place(w, 0, (3.2, 20.0), phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r, tr = w.robots[0], w.traffic
    assert tr is not None
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 20.0)
    decide.commit(tr, 0, "spot", ("held", out, how, 0))
    return w, phys


def _busy_pair(w: World, y: float, secs: float) -> None:
    """(3.2, y) と (4.8, y) の、交換の途中（あと secs 秒。それまで頼めない）の 2 人。間は、幅 0.38 でも通れない。"""
    for pid, x in ((1, 3.2), (2, 4.8)):
        W.place(w, pid, (x, y), phase=P.EXCHANGING)
        w.pickers[pid].busy_s = secs


def _long_pair(w: World, y: float) -> None:
    """(3.2, y) と (4.8, y) で、長く摘む 2 人（頼める）。"""
    for pid, x in ((3, 3.2), (4, 4.8)):
        W.walker(w, pid, x, [y], LONG * W.RATE, 0.0)


def _check(w: World, leaves: bool, y: float) -> None:
    assert w.traffic is not None
    assert (decide.leaving(w.traffic, 0) is not None) is leaves
    assert W.at(w.robots[0].pos, 4.0, y), w.robots[0].pos


def _step(w: World, phys: PhysicsParams, n: int = 1) -> None:
    traffic.begin_tick(w, 0.5)
    for q, p in enumerate(w.pickers):
        if p.phase is P.PICKING or p.phase is P.MOVING:
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


def test_h10_same_arrival_keeps_leaving() -> None:
    """幅 0.38。(4, 3) で手前へ出る途中。交換の 2 人が y = 10 に、あと 100 s。範囲の始まり 9.235。
    - 引き返す: 着くまで 6.235 ÷ 0.5 = 12.47 s、待つ 87.53 s。走る 15.8 ÷ 0.5 = 31.6 s。計 119.13 s + 頼む分。
    - 出て、同じ入口から: 着くまで 12.235 ÷ 0.5 = 24.47 s、待つ 75.53 s。走る 21.8 ÷ 0.5 = 43.6 s。計 119.13 s + 同じ頼む分。
    - 奥の入口から: 3 + 4 + 40 + 18.8 = 65.8 m = 131.6 s。
    期待: 同じなので、出続ける（2.75）。着くまでの道のりを引かないと、入り直す方が 6 s 長くなる。"""
    w, phys = _full(W038, 3.0, 0.0, "none")
    _busy_pair(w, 10.0, 100.0)
    _step(w, phys)
    _check(w, True, 2.75)


@pytest.mark.parametrize("left_s, leaves", [(LONG, False), (1.0, True)], ids=["long", "short"])
def test_h10_time_lost_on_the_way_out_counts(left_s: float, leaves: bool) -> None:
    """幅 0.38。(4, 3) で手前へ「頼む」で出る途中（まだだれにも頼んでいない）。戻る道は、台 1（y = 10、あと 112.5 s の荷役）が
    空けるまで待つ。(h15) の、台が横の範囲 2 つ分を離れる 1.53 ÷ 0.5 = 3.06 s も足す。
    - 引き返す: 112.5 + 3.06 + (18.8 − 9.235) ÷ 0.5 = 134.69 s。
    - 出て、奥の入口から: 65.8 m = 131.6 s + 出る道の 2 人（y = 1.5）のために失う分。
      long: 2 人とも長く摘む。空けてもらうと、人が失う 4.0 s 以上 → 135.6 s 以上。引き返す（3.25）。
      short: 片方が 1 s で終えて、枕地 0 へ歩く 1.5 ÷ 0.79 = 1.90 s。通れるのは 2.90 s 後まで、着くまで (3 − 2.265) ÷ 0.5 =
      1.47 s なので、待つのは 1.43 s 以下 → 133.03 s 以下。まだ頼んでいないので、待つと頼むの小さい方で比べる（一覧 93）
      → 出続ける。"""
    w, phys = _full(W038, 3.0, 0.0, "ask", n=2)
    _car(w, 10.0, 112.5)
    _long_pair(w, 1.5)
    if left_s != LONG:
        W.walker(w, 4, 4.8, [1.5, 0.0], left_s * W.RATE, 0.0)
    _step(w, phys)
    assert w.traffic is not None and (decide.leaving(w.traffic, 0) is not None) is leaves
    if not leaves:
        _check(w, False, 3.25)


def test_h10_crossing_to_the_other_entrance_counts() -> None:
    """幅 0.38。(4, 39.25) で奥へ出る途中。頼める 2 人が y = 30。
    - 引き返す: 18.05 m = 36.1 s + 頼む分（4.0 s 以上。よけるのは数 m までなので 80 s 未満）。
    - 出て、手前の入口から: 0.75 + 4 + 40 + 18.8 = 63.55 m = 127.1 s。渡る 44 m を忘れると 39.1 s で、引き返すより短い。
    - 出て、同じ入口から: 引き返すより 1.5 m = 3 s 長い。
    期待: 引き返す（39.0。頼んだ人が空くまで待つ所 30.765 は、まだ先）。"""
    w, phys = _full(W038, 39.25, 40.0, "none", far=True)
    _long_pair(w, 30.0)
    _step(w, phys)
    _check(w, False, 39.0)


def test_h7_return_time_counts_for_turning_back() -> None:
    """幅 1.32。(4, 37) で奥へ出る途中。交換の人が (4.8, 30) に、あと 41 s。範囲の始まり 31.5115。
    - 引き返す: 着くまで 5.4885 ÷ 0.5 = 10.977 s、待つ 30.023 s。走る 15.8 ÷ 0.5 = 31.6 s。戻る（奥の枕地へ 18.8 m +
      通路 1 本 40 m）117.6 s。計 179.223 s 以上（交換の後に頼む分が、まだ足される）。
    - 出て、手前の入口から: 3 + 4 + 40 + 18.8 = 65.8 m = 131.6 s。戻る 18.8 ÷ 0.5 = 37.6 s。計 169.2 s。
    期待: 出続ける（37.25）。"""
    w, phys = _full(W.W132, 37.0, 40.0, "none", far=True)
    W.place(w, 1, (4.8, 30.0), phase=P.EXCHANGING)
    w.pickers[1].busy_s = 41.0
    _step(w, phys)
    _check(w, True, 37.25)


def test_h10_other_entrance_is_compared() -> None:
    """幅 1.32。(4, 32) で奥へ出る途中。相手 (3.2, 20)。(4.8, 26) に、長く摘む人（頼める）。
    この機体は、人 1 人の横も通れないので、頼まれた人は枕地まで出る: 近い方でも 14 m、往復 28 ÷ 0.79 = 35.4 s 以上。
    - 引き返す: 10.8 m = 21.6 s + 戻る 117.6 s + 35.4 s 以上 = 174.6 s 以上。
    - 出て、同じ入口から: それより 8 × 2 ÷ 0.5 = 32 s 長い。
    - 出て、手前の入口から: 8 + 4 + 40 + 18.8 = 70.8 m = 141.6 s。戻る 37.6 s。計 179.2 s。
    この差は手計算では決まらないので、相手の先の人をもう 1 人 (3.2, 24) に置く（往復 32 ÷ 0.79 = 40.5 s 以上を足す）:
    引き返す 215.1 s 以上 > 179.2 s。期待: 出続ける（32.25）。"""
    w, phys = _full(W.W132, 32.0, 40.0, "none", far=True)
    W.walker(w, 3, 4.8, [26.0], LONG * W.RATE, 0.0)
    W.walker(w, 4, 3.2, [24.0], LONG * W.RATE, 0.0)
    _step(w, phys)
    _check(w, True, 32.25)


@pytest.mark.parametrize("back", [False, True])
def test_h10_requests_on_the_way_out_end_only_when_turning_back(back: bool) -> None:
    """幅 0.38。(4, 9) で手前へ「頼む」で出る途中、y = 7 の 2 人の片方に、もう頼んでいる（手前へよける）。相手が満杯。
    - 戻る道が空いている: 引き返す 9.8 m = 19.6 s は、出る 27.8 m = 55.6 s より短い → 頼みは、その tick に終わる。
    - 戻る道に、交換の 2 人が y = 14 に、あと 400 s: 出て、奥から（9 + 44 + 18.8 = 71.8 m = 143.6 s + 頼む分）が短い
      → 出続け、頼みも続ける。"""
    w, phys = _full(W038, 11.0, 0.0, "ask")
    tr = w.traffic
    assert tr is not None
    p = w.pickers[0]
    W.walker(w, 0, 3.2, [20.0, 20.5], LONG * W.RATE, 0.0)                    # まだ摘んでいる
    _long_pair(w, 7.0)
    n = 0
    while not tr.asking.get(0):
        n += 1
        _step(w, phys, n)
        assert n < 20 and w.robots[0].pos[1] > 7.765
    asked = next(iter(tr.asking[0]))
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    if not back:
        _busy_pair(w, 14.0, 400.0)
    y = w.robots[0].pos[1]
    _step(w, phys, n + 1)
    if back:
        assert not tr.asking.get(0) and w.robots[0].pos[1] == pytest.approx(y + 0.25)
    else:
        assert set(tr.asking.get(0, {})) == {asked} and w.robots[0].pos[1] <= y


def _car(w: World, y: float, secs: float, people: bool = True) -> None:
    """台 1 が (4, y) で、あと secs 秒の荷役。左の面の人の横なので、幅 0.38 の 2 台は並べない（1.7 + 0.76 = 2.46 > 2.0）。"""
    W.enter(w, 1, (4.0, y))
    w.robots[1].phase, w.robots[1].busy_s = R.AT_PICKUP, secs
    if people:
        W.place(w, 5, (3.2, y), phase=P.EXCHANGING)
        w.pickers[5].busy_s = secs


def test_h15_other_vehicle_on_the_way_back_counts() -> None:
    """幅 0.38。(4, 3)。台 1 が y = 10 で、あと 100 s の荷役。引き返しても、同じ入口から入り直しても、台 1 が空くのを待つ
    （同じ時刻に通れる）→ 同じなので、出続ける（2.75）。奥の入口からは 131.6 s。"""
    w, phys = _full(W038, 3.0, 0.0, "none", n=2)
    _car(w, 10.0, 100.0)
    _step(w, phys)
    _check(w, True, 2.75)


def test_h15_other_vehicle_counts_after_coming_back_in() -> None:
    """上と同じで、出る道に、頼める 2 人（y = 1.5）。入り直した後も台 1 を待つので、出る方は人が失う 4.0 s 以上だけ長い
    → 引き返す（3.25）。"""
    w, phys = _full(W038, 3.0, 0.0, "ask", n=2)
    _car(w, 10.0, 100.0)
    _long_pair(w, 1.5)
    _step(w, phys)
    _check(w, False, 3.25)


def test_h15_other_vehicle_on_the_way_out_counts() -> None:
    """幅 0.38。(4, 6)。戻る道の y = 12 に、交換の 2 人、あと 130 s: 引き返す = 130 + (18.8 − 11.235) ÷ 0.5 =
    145.13 s + 頼む分（数 m よけて戻るだけなので、50 s 未満）。出る道の y = 3 に台 1（あと 110 s の荷役）。
    - 出て、奥から: 6 + 4 + 40 + 18.8 = 68.8 m = 137.6 s。台 1 が離れる 113.06 s まで、
      着く (6 − 3.765) ÷ 0.5 = 4.47 s から待つ 108.59 s を足して 246.19 s。
    - 出て、同じ入口から: 113.06 s に台 1 の所を過ぎ、(3.765 + 11.235) ÷ 0.5 = 30 s 走って、143.06 s に 2 人の所へ着く。130 s
      より遅いので、引き返すより 13.06 s 長い。
    期待: 引き返すを選ぶ。台 1 を数えなければ、奥からが 137.6 s で短い。"""
    w, phys = _full(W038, 6.0, 0.0, "none", n=2)
    _busy_pair(w, 12.0, 130.0)
    _car(w, 3.0, 110.0)
    _step(w, phys)
    assert w.traffic is not None and decide.leaving(w.traffic, 0) is None


def test_h10_old_request_does_not_make_the_way_back_ask() -> None:
    """幅 0.38。(4, 11) で手前へ「頼む」で出る途中、y = 7 の片方にもう頼んでいる。相手が満杯。戻る道の y = 14 の 2 人は、
    片方が 1 s で終えて、手前でない側（y = 26）へ離れて行く: 待つ方が、頼むより安い → 引き返し、戻る道の人には頼まない。
    前の道の頼みが残っていると、「頼んだら、選び直さない」で、比べずに頼む形になる。"""
    w, phys = _full(W038, 11.0, 0.0, "ask")
    tr = w.traffic
    assert tr is not None
    W.walker(w, 0, 3.2, [20.0, 20.5], LONG * W.RATE, 0.0)
    _long_pair(w, 7.0)
    n = 0
    while not tr.asking.get(0):
        n += 1
        _step(w, phys, n)
        assert n < 20
    p = w.pickers[0]
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    W.walker(w, 1, 3.2, [14.0], LONG * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [14.0, 26.0], 1.0 * W.RATE, 0.0)
    for m in range(n + 1, n + 60):
        _step(w, phys, m)
        assert decide.leaving(tr, 0) is None and not tr.asking.get(0), (m, tr.asking)
        if w.robots[0].pos[1] >= 18.0:
            return
    raise AssertionError(w.robots[0].pos)


def test_h10_keeping_on_keeps_the_way_already_asked() -> None:
    """幅 0.38。(4, 11) で手前へ「頼む」で出る途中、y = 7 の片方にもう頼んだ。相手が満杯になり、戻る道には交換の 2 人（y = 14、
    あと 400 s）→ 出て、奥から入る。その tick に、頼んでいない方が、あと 0.5 s で終えて離れる事になっても、「頼んだ後は、待つへ
    替えない」: 出ると決めた通り方は「頼む」のまま。"""
    w, phys = _full(W038, 11.0, 0.0, "ask")
    tr = w.traffic
    assert tr is not None
    W.walker(w, 0, 3.2, [20.0, 20.5], LONG * W.RATE, 0.0)
    _long_pair(w, 7.0)
    n = 0
    while not tr.asking.get(0):
        n += 1
        _step(w, phys, n)
        assert n < 20
    asked = next(iter(tr.asking[0]))
    p = w.pickers[0]
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    _busy_pair(w, 14.0, 400.0)
    other = 7 - asked
    W.walker(w, other, 3.2 if other == 3 else 4.8, [7.0, 0.5], 0.5 * W.RATE, 0.0)
    _step(w, phys, n + 1)
    way = decide.committed(tr, 0, "out_way")
    assert decide.leaving(tr, 0) is not None
    assert isinstance(way, tuple) and way[2:] == ("ask", True), way


def test_h10_turning_back_ends_the_request_to_the_person_on_the_headland() -> None:
    """幅 1.32。人 3 (3.2, 2) は、手前へ出る台のために、枕地 0 へ出て空けている。台が (4, 0.75) まで来た時に、相手が満杯。
    戻る道の人 1 (4.8, 12) は 1 s で終えて奥の y = 26 へ離れて行き、道は空く。
    - 引き返す: 18.05 ÷ 0.5 = 36.1 s。出て、同じ入口から: それより 3 s 長い。奥から: 0.75 + 44 + 18.8 = 63.55 m = 127.1 s。
    期待: 引き返す（1.0）。「前の道で頼んだ人への頼みは、その時に終わる」ので、その tick に、だれにも頼んでいない。"""
    w, phys = _full(W.W132, 7.0, 0.0, "ask")
    tr = w.traffic
    assert tr is not None
    W.walker(w, 0, 3.2, [20.0, 20.5], LONG * W.RATE, 0.0)
    W.walker(w, 3, 3.2, [2.0], LONG * W.RATE, 0.0)
    n = 0
    while w.robots[0].pos[1] > 0.75 + 1e-9:
        n += 1
        _step(w, phys, n)
        assert n < 60
    assert set(tr.asking.get(0, {})) == {3} and W.at(w.pickers[3].pos, 3.2, 0.0)
    p = w.pickers[0]
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    W.walker(w, 1, 4.8, [12.0, 26.0], 1.0 * W.RATE, 0.0)
    _step(w, phys, n + 1)
    _check(w, False, 1.0)
    assert not tr.asking.get(0)
