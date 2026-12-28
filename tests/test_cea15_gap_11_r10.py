"""early.py の、どのテストも試行も通っていなかった行（書き手 11）。期待は計画書の (h10) の文からの手計算。

場面: 畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s。両側に置いた箱の組は、台が通れず、
頼める人もいないので、そこを通る道は「待つ」も「頼む」も選べない（∞）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import decide, early

W038 = (0.38, 0.53)                              # 横の範囲 0.53 / 2 + 0.5 = 0.765
STOP = 2.0                                       # 受け渡しの距離。面まで横に 0.8 なので、縦は 2.0 − 0.8 = 1.2 手前で止まる


def _world(size=W038, y: float | None = 20.0):
    """台 0 が通路 2 の (4, y) にいる（None なら枕地の拠点）。人はみな終わっている。"""
    w = W.lane_world(W.phys_fix(1, size), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].serving = None
    w.robots[1].serving, w.robots[1].phase = None, R.IDLE
    if y is not None:
        W.enter(w, 0, (4.0, y))
    return w, w.traffic


def _full(w, y: float = 24.0) -> None:
    """人 0 が (3.2, y) で、満杯で待つ。台 0 の相手。"""
    W.place(w, 0, (3.2, y), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, None


def _wall(w, *ys: float) -> None:
    """通路 2 の y ごとに、両側へ箱を置く（通れない所）。"""
    for y in ys:
        n = len(w.ground)
        w.ground.extend([W.crate(50 + n, (3.2, y)), W.crate(51 + n, (4.8, y))])


def _going_out(w, end: float) -> None:
    """台 0 は、人 0 のために枕地 end へ出続けると決めた後（満杯の比べも済んだ）。"""
    decide.commit(w.traffic, 0, early.SPOT, (early.HELD, end, "wait", 0))
    decide.commit(w.traffic, 0, early.FULL, 0)


def _job(w):
    return early.job_of(w, w.traffic, 0, w.pickers[0].pos, STOP)


def test_exception_1_both_ways_out_closed_hands_back() -> None:
    """例外 1: 出続けると決めた後に、両方の枕地への道が選べない（箱が 5 と 35）時だけ、引き返して渡す道も入れて選び直す。
    期待: 相手（24）の 1.2 手前 = 22.8 へ、まっすぐ引き返す。前の枕地へ出る道の覚えと、その道の人への頼みは残らない。"""
    w, tr = _world()
    _full(w)
    _wall(w, 5.0, 35.0)
    _going_out(w, 0.0)
    decide.commit(tr, 0, early.WAY, (0.0, 0, "ask", True))
    W.place(w, 1, (3.2, 12.0))
    tr.asking[0] = {1: 11.0}                               # 前の道（枕地 0 へ）で、道を空けてもらっている人
    j = _job(w)
    assert j.D == pytest.approx((4.0, 22.8), abs=1e-5) and j.straight
    assert decide.committed(tr, 0, early.SPOT) == (early.HAND_BACK, None, None, 0)
    assert decide.committed(tr, 0, early.FULL) == 0
    assert decide.committed(tr, 0, early.WAY) is None
    assert not tr.asking.get(0)


def test_exception_1_keeps_going_out_when_nothing_can_be_chosen() -> None:
    """例外 1 の終わり: 出る道（箱が 5 と 35）も、引き返す道（22）も選べない時は、決めた枕地 0 へ出続けるまま待つ。"""
    w, tr = _world()
    _full(w)
    _wall(w, 5.0, 22.0, 35.0)
    _going_out(w, 0.0)
    assert _job(w).D == pytest.approx((4.0, 0.0))
    assert decide.committed(tr, 0, early.SPOT)[:2] == (early.HELD, 0.0)


def test_exception_1_is_not_used_while_one_way_out_is_open() -> None:
    """例外 1 の「両方の」: 決めた枕地 0 への道だけがふさがった（箱が 5）時は、引き返さず、もう一方の枕地 40 へ出る。"""
    w, tr = _world()
    _full(w)
    _wall(w, 5.0)
    _going_out(w, 0.0)
    assert _job(w).D == pytest.approx((4.0, 40.0))
    assert decide.committed(tr, 0, early.SPOT)[:2] == (early.HELD, 40.0)


def test_exception_2_waits_as_hand_back_when_every_way_is_closed() -> None:
    """例外 2 の終わり: 引き返すと決めた後に、戻る道（箱が 22）も、出る道（5 と 35）も選べない時は、引き返すのまま待つ。"""
    w, tr = _world()
    _full(w)
    _wall(w, 5.0, 22.0, 35.0)
    decide.commit(tr, 0, early.SPOT, (early.HAND_BACK, None, None, 0))
    decide.commit(tr, 0, early.FULL, 0)
    j = _job(w)
    assert j.D == pytest.approx((4.0, 22.8), abs=1e-5) and j.straight
    assert decide.committed(tr, 0, early.SPOT) == (early.HAND_BACK, None, None, 0)


def test_keeping_others_waiting_is_remembered_when_the_headland_changes() -> None:
    """ほかを待たせるので枕地 0 へ出ると決めた台が、道をふさがれて（箱が 5）枕地 40 へ替えても、出る訳は同じなので、
    「ほかを待たせるので出る」の覚えは残る（この後も、満杯までに間に合う通り方だけを比べる）。相手はまだ摘んでいる。"""
    w, tr = _world()
    W.walker(w, 0, 3.2, [24.0 + 0.5 * n for n in range(13)], 5.0, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 30.0)
    _wall(w, 5.0)
    decide.commit(tr, 0, early.SPOT, (early.HELD, 0.0, "wait", 0))
    decide.commit(tr, 0, early.OTHERS, 0)
    assert _job(w).D == pytest.approx((4.0, 40.0))
    assert decide.committed(tr, 0, early.OTHERS) == 0


def test_hand_back_ends_when_the_partner_stops_waiting() -> None:
    """引き返すと決めた覚えは、相手が満杯で待つ間だけ。同じ相手が、渡し終えて（ほかの台が受け取って）歩き出したら消す。"""
    w, tr = _world()
    _full(w)
    decide.commit(tr, 0, early.SPOT, (early.HAND_BACK, None, None, 0))
    decide.commit(tr, 0, early.FULL, 0)
    w.pickers[0].phase, w.pickers[0].crate_kg = P.MOVING, 0.0
    early.note_outside(w, tr, 0)
    assert decide.committed(tr, 0, early.SPOT) is None
    assert decide.committed(tr, 0, early.FULL) is None


def test_vehicle_waiting_at_the_gate_for_a_crate_is_counted_with_its_errand() -> None:
    """(h10) 入口で待つ台の用は、行く先（人・箱）で分けない。幅 1.32 の台 1 が入口 (4, 0) で、箱 (3.2, 12) を積みに入るのを
    待つ。入口から手前まで 12 + 0.8 − 2.0 = 10.8 m、往復 21.6 m ÷ 0.5 = 43.2 s + 荷役の時間。"""
    w, tr = _world(W.W132)
    c = W.crate(60, (3.2, 12.0))
    w.ground.append(c)
    o = w.robots[1]
    o.pos, o.target, o.phase, o.goal = (4.0, 0.0), c, R.TO_PICKUP, None
    assert early._queue_jobs(w, tr, 0, 2, STOP) == pytest.approx([43.2 + tr.rules.exchange_time])


@pytest.mark.parametrize("y,to,end", [(30.0, 38.0, 40.0), (3.0, 2.0, 0.0)])
def test_partner_walking_to_another_aisle_leaves_by_the_shorter_headland(y: float, to: float, end: float) -> None:
    """相手の次の房が隣の通路（面 5.2）なら、この通路を出る端まで歩く。30 → 38 は、奥 10 + 2 = 12 < 手前 30 + 38 = 68 で奥。
    3 → 2 は、手前 3 + 2 = 5 < 奥 37 + 38 = 75 で手前。"""
    w, tr = _world(y=None)
    W.walker(w, 0, 3.2, [y], 5.0, 0.0)
    p = w.pickers[0]
    p.seq = (p.seq[0], type(p.seq[0])(5.2, to, 5.0))
    assert early._next_y(w, tr, 0) == end


def test_time_until_the_partner_is_free_is_added_when_choosing_the_headland() -> None:
    """相手の後ろにいる台が、その相手を止めている時に、出る枕地を選ぶ見込みには「どけるまで」も入る。
    台 0 (4, 33)・相手 (3.2, 34) は奥へ摘む。満杯まで 125 s。横の範囲 0.765。37 には、あと 10 s 摘む 2 人が向かい合う。
    手前 0 へ: 相手の歩く区間（34〜34.5）に、台の範囲（〜33.765）は掛かっていないので、どけるまで 0 → 満杯 125 s。
      道のり 33 + (34 − 0.765 − 0.05) = 66.185 m → 132.4 s。見込み max(125, 132.4) = 132.4。
    奥 40 へ: 相手のいる側を通るので、着くまで (40 − 33) ÷ 0.5 = 14 s → 満杯は 139 s 以後。見込み 139 以上。
    期待: 手前 0 へ出る（「どけるまで」を入れなければ、奥が 125 s で小さくなり、奥へ出てしまう）。"""
    w, tr = _world(y=33.0)
    W.walker(w, 0, 3.2, [34.0 + 0.5 * n for n in range(5)], 6000 * W.RATE, w.box_kg - 125 * W.RATE)
    W.place(w, 1, (3.2, 37.0), kg=10 * W.RATE)
    W.place(w, 2, (4.8, 37.0), kg=10 * W.RATE)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    traffic.begin_tick(w, 0.5)
    tr.blocked_tick[0] = tr.tick
    tr.blocked_by[0] = (tr.tick, (0,))
    assert _job(w).D == pytest.approx((4.0, 0.0))


def test_vehicle_that_never_stops_people_goes_in_early_and_waits_at_the_place() -> None:
    """人の横を、いつでも通れる機体（幅 0.38・畝間 2.5 m。通路 2 の中心 x = 5.0・面 3.95）は、入口で待たずに、見込んだ場所
    (3.95, 20) へ入って待つ。面まで横に 1.05 なので、縦は 2.0 − 1.05 = 0.95 手前の 19.05。止まった秒は、満杯を待った秒に数える。
    相手はまだ (3.95, 10) で摘み始めた所（満杯まで長い）。"""
    w = W.lane_world(W.phys_fix(1, W038), "vsp_r25", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.walker(w, 0, 3.95, [10.0 + 0.5 * n for n in range(21)], 5.0, 0.0)
    r = w.robots[0]
    r.pos, r.serving, r.phase, r.goal = (5.0, 0.0), 0, R.TO_PICKUP, (3.95, 20.0)
    j = _job(w)
    assert j.D == pytest.approx((5.0, 19.05), abs=1e-5) and j.early
