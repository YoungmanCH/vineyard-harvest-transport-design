"""(h10) 出る枕地を決めた時の頼みの扱い（一覧 78）と、「満杯までに間に合う」通り方だけを比べる事（一覧 82）。書き手 11。
期待は、計画書の文からの手計算。畝間 2.0 m・通路の中心 x = 4.0・畝の長さ 40 m・台 0.5 m/s（1 tick 0.25 m）・人 1 tick 0.395 m。

幅 0.60（全長 0.80）は横の範囲 0.90、幅 0.38（全長 0.53）は 0.765。寄った 2 人の間は通れず、1 人の横なら通れる。
向かい合う 2 人が、通路に沿って 横の範囲 × 2 より離れれば、組でなくなる。

78 の場面: 台 0 は y = 21、相手 0 は手前（10。満杯まで 1000 s、見込んだ場所 12）。奥の y = 26 に、人 2（左）と人 3（右）の組。
人 1 は、前の道で頼まれて 20.5 で立っている（台の横の範囲の中なので、放っておくと頼みが残る）。
- 奥へ出て、12 へ戻る走り = (19 + 28) ÷ 0.5 = 94 s。
- 人 2 は 1 房 3 s（6 tick）で上へ 0.5 m ずつ。1 房進むのに 6 + 2 = 8 tick。28.0 へ歩く初めの tick に 27.895 となり、組が解ける
  （差 1.895 > 1.8）。31 tick ほど。「待つ」は 94 + 16 = 110 s < 1000 s なので、見込み 1000 s。「頼む」は 1000 s + 人 2 が失う
  秒（0 より大きい）→「待つ」。だれにも頼まない。
- 幅 0.60 が出る訳: 台 1 が手前の入口で、入るのを待つ（すれ違えない）。幅 0.38 は台どうしがすれ違えるので、訳は人 4: 右の 20.0 から
  22.5 へ歩く途中で、台の横（20.235 から）に入ると人 1 と向かい合うので入れず、歩けずにいる。台が離れれば歩く。
- 台は 26 − 0.9 = 25.1 で組を待ち、解けたら奥へ: 32 + (40 − 25) ÷ 0.25 = 92 tick。余りを入れて 100 tick までに y = 40。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide

BODIES = [((0.60, 0.80), 0.90), ((0.38, 0.53), 0.765)]


def _tick(w: World, phys, n: int, people: int) -> None:
    traffic.begin_tick(w, 0.5)
    for p in range(people):
        agents.step_picker(w, p, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


def _aisle(size: tuple[float, float], band: float, stay_s: float, blocked_low: bool, queue: bool):
    """78 の場面。stay_s = 人 2 が 1 房を摘む秒。blocked_low = 手前への道を、向かい合う箱 2 つでふさぐ。queue = ほかを
    待たせている（幅 0.60 は、手前の入口で待つ台 1〈動かさない〉。幅 0.38 は、台の横で歩けずにいる人 4）。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 21.0), far=False)
    W.walker(w, 0, 3.2, [10.0], 2000 * W.RATE, w.box_kg - 1000 * W.RATE)
    W.walker(w, 1, 3.2, [20.5], 3000 * W.RATE, 0.0)
    W.walker(w, 2, 3.2, [26.0 + 0.5 * j for j in range(7)], stay_s * W.RATE, 0.0)
    W.walker(w, 3, 4.8, [26.0], 3000 * W.RATE, 0.0)
    if blocked_low:
        w.ground += [W.crate(90, (3.2, 8.0)), W.crate(91, (4.8, 8.0))]
    r, o = w.robots
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 12.0)
    if queue and size[0] < 0.6:
        W.walker(w, 4, 4.8, [22.5], 3000 * W.RATE, 0.0, P.MOVING)
        w.pickers[4].pos = (4.8, 20.0)
    if queue and size[0] >= 0.6:
        o.pos, o.serving, o.phase, o.goal = (4.0, 0.0), 1, R.TO_PICKUP, (3.2, 6.0)
    else:
        o.serving, o.phase = None, R.IDLE
    tr = w.traffic
    assert tr is not None and tr.rules.band(0) == pytest.approx(band)
    tr.plan.get(0, {}).pop("pick", None)
    return phys, w, tr


def _old_ask(w: World, tr, pid: int, to: float) -> None:
    """前の道で、台 0 が人 pid に頼んである（行く先 to）。"""
    tr.asking[0] = {pid: to}
    tr.ask[pid] = (0, tr.tick, to)


@pytest.mark.parametrize("size, band", BODIES)
@pytest.mark.parametrize("first", [True, False], ids=["first", "again"])
def test_78_old_request_does_not_turn_a_new_way_out_into_asking(size, band, first) -> None:
    """前の道の頼みが残っていても、出る枕地を決めた時は「まだ頼んでいない」から始める。「待つ」の方が小さいので、だれにも
    頼まずに奥へ出る。first = ①（頼んで進む）で待つ所に着いた後、入口で待つ台のために、初めて出ると決める時。
    again = 手前へ「頼む」で出ると決めた後に、手前が箱だけで通れなくなり、出る枕地を選び直す時。"""
    phys, w, tr = _aisle(size, band, 3.0, blocked_low=not first, queue=first)
    _old_ask(w, tr, 1, 20.5)
    if first:
        decide.commit(tr, 0, "spot", ("beyond_ask", None, None, 0))
    else:
        decide.commit(tr, 0, "spot", ("held", 0.0, "ask", 0))
        decide.commit(tr, 0, "out_way", (0.0, 0, "ask", True))
    asked: set[int] = set()
    for n in range(1, 101):
        _tick(w, phys, n, 5)
        asked |= set(tr.asking.get(0) or {})
        if w.robots[0].pos[1] >= 40.0 - 1e-9:
            break
    assert asked <= {1} and not (tr.asking.get(0) or {})
    assert w.robots[0].pos[1] == pytest.approx(40.0)


@pytest.mark.parametrize("size, band", BODIES)
def test_78_request_goes_on_when_the_same_person_is_asked_on_the_new_way(size, band) -> None:
    """新しい道でも「頼む」で、頼む相手が同じ人なら、頼みは切れない。人 2 は 26.0 から 26 + 横の範囲 × 2 + 0.05 へ歩く途中
    （2 tick 歩いた 26.79）。人 2・3 は 3000 s 摘むので「待つ」は満杯（1000 s）より長く、手前は箱で通れない →「頼む」。
    人 2 は、上へ歩き切ってから 1 回だけ戻る（向きを替えるのは 1 回）。"""
    phys, w, tr = _aisle(size, band, 3000.0, blocked_low=True, queue=True)
    to = 26.0 + 2.0 * band + 0.05
    p = w.pickers[2]
    p.pos = (3.2, 26.79)
    tr.displaced[2] = (3.2, 26.0)
    _old_ask(w, tr, 2, to)
    decide.commit(tr, 0, "spot", ("beyond_ask", None, None, 0))
    ys = [p.pos[1]]
    for n in range(1, 131):
        _tick(w, phys, n, 5)
        ys.append(p.pos[1])
    moves = [b - a for a, b in zip(ys, ys[1:]) if abs(b - a) > 1e-9]
    assert max(ys) == pytest.approx(to)
    assert sum(1 for a, b in zip(moves, moves[1:]) if a * b < 0.0) == 1
    assert ys[-1] == pytest.approx(26.0)
    assert w.robots[0].pos[1] == pytest.approx(40.0)


def _held(rows: list[tuple[float, float, P]]) -> int:
    """台 0 と相手がそろって動かず、相手が摘んでもいない tick が、いちばん長く続いた数。"""
    still = worst = 0
    for a, b in zip(rows, rows[1:]):
        same = a[:2] == b[:2] and b[2] not in (P.PICKING, P.EXCHANGING, P.DONE)
        still = still + 1 if same else 0
        worst = max(worst, still)
    return worst


def test_82_way_out_that_is_too_late_is_not_picked_on_the_next_ticks() -> None:
    """「頼む」だけが、満杯までに間に合う時は、決めた後の tick も「頼む」のまま出る。
    幅 0.60。台 0 = 8.0、相手 1 = 右 7.0（満杯まで 160 s。1 房で動かない）、人 2 = 左 8.5（120 s 摘んで 9.5 へ去る）。台 1 が手前の
    入口で、人 2 へ入るのを待つ: 入口から (8.5 + 0.8 − 2.0) = 7.3 m の往復 29.2 s + 交換（正の秒）。
    - 手前へ「待つ」: 出て戻る 15 ÷ 0.5 = 30 s + 解けるまで 121 s + 29.2 s = 180 s > 160 s。間に合わない。
    - 手前へ「頼む」: 30 s + 1 s 足らず + 29.2 s + 交換 = 60 s 台 < 160 s。間に合う。
    - 奥へ: (32 + 33) ÷ 0.5 = 130 s + 29.2 s + 交換 10 s > 160 s。間に合わない。
    間に合うかを見ずに見込みだけ比べると、「待つ」= max(160, 151) = 160 s が「頼む」= 160 s + 人の秒 より小さく、替わってしまう。
    頼む行く先 = 8.5 − 0.9 × 2 − 0.05 = 6.65（0.35 m = 1 tick）。台は 32 tick で y 0。余り 6 を入れて 40 tick まで。"""
    phys = W.phys_fix(1, (0.60, 0.80))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 8.0))
    W.walker(w, 1, 4.8, [7.0], 600 * W.RATE, w.box_kg - 160 * W.RATE)
    W.walker(w, 2, 3.2, [8.5, 9.5], 600 * W.RATE, 0.0)
    w.pickers[2].pick_left = 120 * W.RATE
    r, o = w.robots
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.8, 7.0)
    o.pos, o.serving, o.phase, o.goal = (4.0, 0.0), 2, R.TO_PICKUP, (3.2, 8.5)
    tr = w.traffic
    assert tr is not None
    first = None
    for n in range(1, 41):
        _tick(w, phys, n, 3)
        book = dict(tr.asking.get(0) or {})
        if book and first is None:
            first = n
            assert book == {1: pytest.approx(6.65)}
    assert first is not None and first <= 3
    assert r.pos[1] == pytest.approx(0.0)


def test_82_when_nothing_is_in_time_the_smaller_loss_is_picked() -> None:
    """「待つ」で出ると決めた後に、「待つ」が約 600 s に延び、しかも、どの通り方も満杯までに間に合わなくなった時は、失う時間
    （台 + 人）の小さい「頼む」へ替わって出る。台も相手も 200 tick 止まらない。
    幅 0.60。台 0 = 8.0、相手 1 = 右 7.0 から 0.5 m おき・1 房 10 s（満杯まで 150 s）。人 2 = 左 8.5（15 s 摘んで 9.5 へ去る）。人 3 = 左 9.6（5 s
    摘んで 8.85 へ来て、600 s 摘む）。台 1 が手前の入口で待つ。
    - 1 tick 目: 手前へ「待つ」= 30 + 16 + 29.2 + 交換 < 150 s で間に合い、「頼む」は人の秒だけ大きい →「待つ」。
      奥へは 130 + 29.2 s > 150 s で間に合わない。
    - 21 tick 目に、相手が 7.5 へ歩き出して、人 3 との組ができる（人 3 が去るまで約 595 s）。同じ tick の頭に、台 2 が奥の入口に
      来て、人 3 へ入るのを待つ: (40 − 8.85 + 0.8 − 2.0) = 29.95 m の往復 119.8 s。「頼む」も 30 + 29.2 + 119.8 = 179 s > 満杯まで
      （150 − 10 = 140 s）で間に合わない。
    - 失う時間:「待つ」約 595 s、「頼む」数 s（1 m 足らずを往復する歩きと、台が横を通る間）→「頼む」。
    - 頼んで、歩いて、32 tick で y 0。21 + 2 + 3 + 32 + 余り 4 = 62 tick まで。"""
    phys = W.phys_fix(1, (0.60, 0.80))
    w = W.lane_world(phys, "vsp_r20", r=3)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 8.0))
    W.walker(w, 1, 4.8, [7.0 + 0.5 * j for j in range(20)], 10 * W.RATE, w.box_kg - 150 * W.RATE)
    W.walker(w, 2, 3.2, [8.5, 9.5], 600 * W.RATE, 0.0)
    w.pickers[2].pick_left = 15 * W.RATE
    W.walker(w, 3, 3.2, [9.6, 8.85], 600 * W.RATE, 0.0)
    w.pickers[3].pick_left = 5 * W.RATE
    r, o, z = w.robots
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.8, 7.0)
    o.pos, o.serving, o.phase, o.goal = (4.0, 0.0), 2, R.TO_PICKUP, (3.2, 8.5)
    z.pos, z.serving, z.phase = (0.0, 40.0), None, R.IDLE
    tr = w.traffic
    assert tr is not None
    rows, first, out = [], None, None
    for n in range(1, 401):
        if n == 21:
            z.pos, z.serving, z.phase, z.goal = (4.0, 40.0), 3, R.TO_PICKUP, (3.2, 8.85)
        _tick(w, phys, n, 4)
        if tr.asking.get(0) and first is None:
            first = n
        if r.pos[1] <= 1e-9 and out is None:
            out = n
        if n <= 20:
            assert first is None and r.pos[1] == pytest.approx(8.0)
        rows.append((r.pos[1], w.pickers[1].pos[1], w.pickers[1].phase))
    assert first is not None and 21 <= first <= 23
    assert out is not None and out <= 62
    assert _held(rows) < 200
