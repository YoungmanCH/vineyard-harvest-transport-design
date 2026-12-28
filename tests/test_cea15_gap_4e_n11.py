"""(p5)「入口で道を空けてもらっている乗り物」が動き出すまでの秒（cars._start_s。書き手 4e）。

w132（全長 2.023 → 横の範囲 2.023 ÷ 2 + 0.5 = 1.5115）・畝間 2.5（通路 2 の中心 5.0・面 3.95 と 6.05）。台 0 は、
通路 2 の手前の入口 (5.0, 0.0) で、人に道を空けてもらっている。文 (p4): 頼まれた人は、入口の枕地へ出る（出るまで
台は入口で待つ）か、先へ歩く。台が動き出せるのは、枕地へ出る人が枕地に着き、先へ歩く人が台の横の範囲から出た時。
何人もいれば、いちばん遅い人。歩く速さは setup の作業者の歩く速さ v。
- 人 1 (3.95, 1.0) は入口へ出る: 1.0 m。人 2 (6.05, 1.2) は先の 3.5 へ: 範囲の端 1.5115 まで 0.3115 m。→ 1.0 ÷ v。
- 人 2 だけ: 0.3115 ÷ v。
- 人 2 が、もう範囲の外（2.0）: 0。頼みが無い: 0。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import traffic
from src.sim_rt.state import P
from src.sim_rt.traffic import cars


def test_p5_start_seconds_at_the_entrance_are_the_slowest_person() -> None:
    phys = W.phys_fix(1, (1.32, 2.023))
    w = W.lane_world(phys, "vsp_r25", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].pos = (5.0, 0.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    v = phys.picker.walk_speed_mean
    W.place(w, 1, (3.95, 1.0))
    W.place(w, 2, (6.05, 1.2))
    tr.asking[0] = {1: 0.0, 2: 3.5}
    assert cars._start_s(w, tr, 0, 0.0) == pytest.approx(1.0 / v)
    tr.asking[0] = {2: 3.5}
    assert cars._start_s(w, tr, 0, 0.0) == pytest.approx(0.3115 / v)
    W.place(w, 2, (6.05, 2.0))
    assert cars._start_s(w, tr, 0, 0.0) == 0.0
    tr.asking[0] = {}
    assert cars._start_s(w, tr, 0, 0.0) == 0.0


# ===== 場面で 1 度も通らなかった枝を、1 つずつ通す（書き手 4e。枝を消すと外れる） =====
from src.sim_rt.traffic import asks, use_ask
from src.sim_rt.traffic.core import INF, Ahead
from src.sim_rt.traffic.est import cut_in


def _w132():
    phys = W.phys_fix(1, (1.32, 2.023))
    w = W.lane_world(phys, "vsp_r25", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    w.robots[0].pos = (5.0, 0.0)
    traffic.begin_tick(w, 0.5)
    return phys, w


@pytest.mark.parametrize("booked,chosen,asks_now", [
    ({}, False, False),            # ① まだだれにも頼まず、選んだ道が「頼む」でない: 新しく頼まない（(h6)）
    ({}, True, True),              # 選んだ道が「頼む」: 頼む
    ({1: 3.5}, False, False),      # ② もう頼んだ人がいても、選んだ道が「待つ」なら、新しい人には頼まない（決め 2026-12-23）
])
def test_h6_ask_ahead_books_new_people_only_when_asking_was_chosen(monkeypatch, booked, chosen, asks_now) -> None:
    _, w = _w132()
    tr = w.traffic
    tr.asking[0] = dict(booked)
    got: list[int] = []
    new = use_ask.Item(2, 31.5, use_ask.Est(0.0, 0.0, 0.0, 0.0), 0.0, 0.0)
    monkeypatch.setattr(use_ask, "due_items", lambda *a, **k: [new])        # 頼む時が来た、新しい人がいる
    monkeypatch.setattr(asks, "_book", lambda w_, tr_, rid, items: got.extend(i.pid for i in items))
    asks.ask_ahead(w, tr, 0, 2, 0.0, 30.0, chosen=chosen)
    assert got == ([2] if asks_now else [])


def test_h6_vehicle_waits_at_the_entrance_while_a_person_is_still_exchanging(monkeypatch) -> None:
    """③ (h6)「交換の途中の人…まだ通路の外にいる乗り物は、入口で待つ」: 着く頃にまだ頼めない人がいれば、頼みが
    空でも、入口で待つ（True）。いなければ、入口へ出る人も無いので、入る（False）。"""
    _, w = _w132()
    tr = w.traffic
    tr.asking[0] = {}
    monkeypatch.setattr(asks, "ask_ahead", lambda *a, **k: None)
    monkeypatch.setattr(use_ask, "not_yet_s", lambda *a, **k: 3.0)
    assert asks.ask_at_gate(w, tr, 0, 2, 0.0, 30.0) is True
    monkeypatch.setattr(use_ask, "not_yet_s", lambda *a, **k: 0.0)
    assert asks.ask_at_gate(w, tr, 0, 2, 0.0, 30.0) is False


def test_p5_person_enters_when_the_vehicle_way_is_already_impassable(monkeypatch) -> None:
    """④ 台の道の見込みが、人が入る前から ∞（どの候補も通れない）なら、人が入っても台の失う時間は増えない:
    cut_loss = −∞ で、人が待つ時間が 0 でも、人は入る（ENTER）。この枝が無いと、∞ − ∞ を 0 と見て、
    待つ時間 0 × 重み ≤ 0 で、人は待つ（HOLD）。"""
    _, w = _w132()
    tr = w.traffic
    tr.path[0] = Ahead(k=2, y_end=30.0, ends_inside=True, task_s=10.0)
    monkeypatch.setattr(cars.route, "ways", lambda *a, **k: [])
    monkeypatch.setattr(cars, "_forecast", lambda v, ways: INF)
    loss = cars.cut_loss(w, tr, 0, 1, 12.0, True)
    assert loss == -INF
    assert cut_in.cut_in(cut_in.Where.DEST, 0.0, tr.rules.weight, loss) is cut_in.Act.ENTER
    assert cut_in.cut_in(cut_in.Where.DEST, 0.0, tr.rules.weight, 0.0) is cut_in.Act.HOLD
