"""配車の見込み（early.hand_over・early._line_to）は、見込むだけで、何も書き替えない（一覧 103。書き手 11）。

期待は、hand_over の説明の「何も書き換えない」と、_line_to の「見込むだけ」から: 呼ぶ前と後で、TrafficState の全部の欄と、
台・人の全部の欄が同じ。除くのは、速さのための使い回し（stops_memo。同じ値を 2 度計算しないための物で、答えに効かない）だけ。
hand_over が道を見込むのは、人 1 人の横も通れない幅（1.32）だけなので、ほかの幅は _line_to も直に呼ぶ。
場面: 畝間 2.0 m（通路 2 の中心 x = 4.0・面 3.2 と 4.8）・畝 40 m。台 0 は (4, 10)。人 1 は (3.2, 6) で摘み、台 0 が道を空けて
もらっている（枕地 0 の側の、歩く先 2.0）。人 2 は (3.2, 30) で、満杯で待つ（hand_over が、道の途中の人を見るために要る）。
"""
from __future__ import annotations

import copy
import dataclasses

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import decide, early

SIZES = [(0.38, 0.53), (0.60, 1.00), W.W132]
STOP = 2.0


def _world(size: tuple[float, float], full: bool, py: float, inside: bool = True):
    """台 0 が相手（人 0。(3.2, py)）へ向かう世界。full なら相手は満杯で待つ。でなければ摘んでいて、見込んだ場所は py。"""
    w = W.lane_world(W.phys_fix(2, size), "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[1].serving, w.robots[1].phase = None, R.IDLE
    r = w.robots[0]
    r.serving = None
    if inside:
        W.enter(w, 0, (4.0, 10.0))
    else:
        r.pos = (4.0, 0.0)
    W.place(w, 1, (3.2, 6.0))
    W.place(w, 2, (3.2, 30.0), kg=0.0, phase=P.WAITING)
    w.pickers[2].crate_kg = w.box_kg
    if full:
        W.place(w, 0, (3.2, py), kg=0.0, phase=P.WAITING)
        w.pickers[0].crate_kg = w.box_kg
    else:
        W.walker(w, 0, 3.2, [py + 0.5 * j for j in range(11)], 5.0, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, None if full else (3.2, py)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    if inside:
        tr.asking[0] = {1: 2.0}
        tr.ask[1] = (0, tr.tick, 2.0)
    return w, tr


def _shot(w) -> dict[str, object]:
    """TrafficState の全部の欄（stops_memo を除く）と、台・人の控え。"""
    out = {f.name: copy.deepcopy(getattr(w.traffic, f.name)) for f in dataclasses.fields(w.traffic)
           if f.name not in ("rules", "stops_memo")}
    out["robots"], out["pickers"] = copy.deepcopy(w.robots), copy.deepcopy(w.pickers)
    return out


def _changed(w, call) -> list[str]:
    """call を呼ぶ前と後で、値が替わった欄の名前。"""
    a = _shot(w)
    call()
    b = _shot(w)
    return [n for n in a if a[n] != b[n]]


def _leave(tr, end: float, how: str = "ask") -> None:
    """台 0 が、枕地 end へ出ると決めた覚え（相手は人 0。もう頼んだ）。"""
    decide.commit(tr, 0, early.SPOT, (early.HELD, end, how, 0))
    decide.commit(tr, 0, early.WAY, (end, 0, how, True))


def _both(w, pid: int = 0) -> list[str]:
    return _changed(w, lambda: early.hand_over(w, 2, STOP)) + _changed(w, lambda: early._line_to(w, w.traffic, 0, pid, STOP))


def _chosen(w):
    """見込みの中と同じ選びを、控えの世界で行う: 行き先を決めた後の (SPOT の覚え, 行き先)。"""
    c = copy.deepcopy(w)
    job = early.job_of(c, c.traffic, 0, c.pickers[0].pos, STOP)
    return decide.committed(c.traffic, 0, early.SPOT), job


@pytest.mark.parametrize("size", SIZES)
def test_103_forecast_that_hands_back_changes_nothing(size) -> None:
    """奥 4 m 先（14）の相手が満杯になった。手前の枕地 0 へ出て入り直すより、4 − 受け渡しの手前まで進む方が短い: 引き返す。"""
    w, tr = _world(size, True, 14.0)
    _leave(tr, 0.0)
    assert _chosen(w)[0][0] == early.HAND_BACK
    assert _both(w) == []


@pytest.mark.parametrize("size", SIZES)
def test_103_forecast_that_keeps_going_out_changes_nothing(size) -> None:
    """出続けると、もう決めた後（FULL）の見込み。"""
    w, tr = _world(size, True, 14.0)
    _leave(tr, 0.0)
    decide.commit(tr, 0, early.FULL, 0)
    assert _chosen(w)[0][:2] == (early.HELD, 0.0)
    assert _both(w) == []


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("py", [14.0, 8.0])
def test_103_forecast_of_a_partner_not_yet_full_changes_nothing(size, py: float) -> None:
    """満杯前の相手へ向かう台の (h10) の ①②③ の見込み。相手は奥（14。摘む向きの手前に台）か、手前（8。台は先の側）。"""
    w, _tr = _world(size, False, py)
    assert _both(w) == []


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("full", [True, False])
def test_103_forecast_from_the_headland_changes_nothing(size, full: bool) -> None:
    """通路の外（入口 (4, 0)）から向かう台の見込み。"""
    w, _tr = _world(size, full, 14.0, inside=False)
    assert _both(w) == []


@pytest.mark.parametrize("size", SIZES)
def test_103_forecast_for_another_partner_changes_nothing(size) -> None:
    """今の相手（人 0）と違う人（人 2）への見込み。"""
    w, tr = _world(size, True, 14.0)
    _leave(tr, 0.0)
    assert _both(w, 2) == []


# (幅, 見込んだ場所の y, 向かいに 2 人を置く y, 選ぶ候補)。相手は (3.2, 3) で奥へ摘む: 台 0 (4, 10) は、相手の先の側にいる
AHEAD = [((0.38, 0.53), 16.0, 14.0, "go_round"), ((0.60, 1.00), 12.0, 14.0, "go_round"),
         (W.W132, 12.0, 14.0, "ask_partner"), (W.W132, 30.0, None, "beyond_ask"),
         ((0.38, 0.53), 10.5, None, None), ((0.60, 1.00), 10.5, None, None)]


@pytest.mark.parametrize("size,goal,block,name", AHEAD)
def test_103_forecast_of_where_to_wait_changes_nothing(size, goal: float, block: float | None, name: str | None) -> None:
    """(h10) の ①（先で待つ。頼まない時は、覚えを作らない = None）・②（相手に頼んで出る）・③（枕地へ出る）を選ぶ場面。"""
    w, _tr = _world(size, False, 3.0)
    w.robots[0].goal = (3.2, goal)
    if block is not None:
        W.place(w, 3, (3.2, block))
        W.place(w, 4, (4.8, block))
    kept, _job = _chosen(w)
    assert (None if kept is None else kept[0]) == name     # この場面が、見たい候補を通る事
    assert _both(w) == []
