"""(h10) 出ると決めた道の通り方と、(h9) ② の「向かいの人がいる間は、台の横を抜けないと見る」（書き手 fc。一覧 65・67・65 の決め直し。
場面の元 = 4e の srch.py の 162 番。数は全部、文からの手計算）。

置き方（幅 0.60・全長 0.80 m・畝間 2.0・速さ 0.5 m/s・歩き 0.395 m/tick）: 台 0 = (4, 8.0)、相手 = 人 1（右 4.8、7.0 から上へ
0.5 m おきに 10 房。1 房 10 s。満杯まで 600 s）。台 1 = 入口 (4, 0) で人 2 へ入るのを待つ（すれ違えないので、台 0 が出る訳になる。
動かさない）。向かいの面（左 3.2）の人は、場面ごとに違う。
- 横の範囲 = 0.80 ÷ 2 + 0.5 = 0.90（台の横 = 7.1〜8.9）。寄った 2 人の間 = 0.9 + 0.6 + 0.9 = 2.4 > 2.0 で通れない。1 人なら
  0.9 + 0.6 + 0.3 = 1.8 で通れる。
- 出て、見込んだ場所 7.0 へ戻る走り: y 0 へ (8.0 + 7.0) ÷ 0.5 = 30 s、y 40 へ (32.0 + 33.0) ÷ 0.5 = 130 s。どちらも、入口で待つ台の分
  （6.5 m の往復 26 s + 荷役）を足しても、満杯まで（600 s）より短い。道で失う時間が無ければ、見込みは同じ 600 s で、近い y 0。

場面 A（向かい = 人 2 が 8.5 で 600 s 摘む。初めから、ずっといる）: 1 tick 目の見込み（人が 1 tick 動いた後。満杯まで 599.5 s）
- 下（y 0）へ「待つ」: 組（7.0 と 8.5）が解けるのは、人 1 が台の横を抜けるのでなく、人 2 が離れる時 = 599.5 s。30 + 599.5 = 629.5 s。
- 下へ「頼む」: 599.5 + 人 1 が失う時間（歩く 0.85 ÷ 0.79 = 1.08 s + 待つ + 戻る。0 より大きい）。
- 上（y 40）へ: 台の横より先には人 2 だけ（7.0 は 7.1 より外）なので、そのまま通れる。max(599.5, 130) = 599.5 s。
→ 上へ、だれにも頼まずに、すぐ出る（1 tick 0.25 m。32 ÷ 0.25 = 128 tick で y 40）。相手は止められず、22 tick ごとに 1 房進む。

場面 B（向かいの人が替わる）: 人 2 = 8.5 で 15 s 摘んで 9.5 へ去る。人 3 = 9.6 で 5 s 摘んで 8.85 へ来て 600 s 摘む。
通り方は、頼むまで毎 tick、同じ枕地（y 0）への「待つ」と「頼む」を比べる。物差しは、出る枕地を選ぶ時と同じ
max(満杯まで, 走る 30 s + 台が失う) + 人が失う × 1（台の時間は、満杯までは数えない）。
- 1 tick 目: 人 2 が 9.5 へ歩き終えれば解ける = 15 + 1.0 ÷ 0.79 = 16.3 s（1 tick 後 15.8 s）。30 + 15.8 < 599.5 なので「待つ」= 599.5、
  「頼む」= 599.5 + 人 1 が失う時間（0 より大きい）→ 近い y 0 へ「待つ」。人 3（9.6）は、道の範囲（8.9 まで）の外。
- 人 3 は 10 tick で摘み、0.75 m を 2 tick で歩いて 12 tick 目に 8.85 に着く（人 1 は 7.0 で、台の横の外なので入れる）。人 1 と人 3 は
  8.85 − 7.0 = 1.85 > 0.9 × 2 なので、まだ組でない → 20 tick 目まで「待つ」は人 2 が去るまで、のまま。
- 21 tick 目: 人 1 が 7.5 へ歩き出し、7.395 で台の横（7.1〜）に入る → 人 3 との組ができる（差 1.455 ≤ 1.8）。解けるのは人 3 が去る時 =
  600 − 4.5 = 595.5 s。「待つ」= 30 + 595.5 = 625.5 s、「頼む」= max(590, 30 + 1 足らず) + 数 s（歩く 0.94 + 待つ + 戻る）→ 頼むへ替わる。
  人 1 が台 0 に止められる時（42 tick 目に、7.5 から 8.0 へ）を待たない。
- 頼む相手: 台は下へ行く。人 2・人 3 は機体の中心（8.0）より後ろなので頼まない（(h6)「行き先までの道にいる人」）。残るのは人 1（通路から
  出る道で、通れない組の 1 人である相手には頼む）。行く先 = 人 2・3 の近い方から離れる所 = 8.5 − 0.9 × 2 − 0.05 = 6.65。歩く
  7.395 − 6.65 = 0.745 m = 2 tick。
- その後: 台は 0.25 m ずつ 32 tick で y 0。人 1 を通り過ぎる（6.65 − 0.9 = 5.75 より下）まで 10 tick。人 1 は 7.5 へ 0.85 m = 3 tick で
  歩いて摘む。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R

TURN = 21                                        # 場面 B で、「待つ」が約 600 s に延びる tick（手）
Row = tuple[float, list[float], P, dict[int, float]]   # 台 0 の y・人 1〜3 の y・人 1 の相・台 0 が頼んでいる人と行く先


def _run(n: int, come: bool) -> list[Row]:
    """n tick 回し、tick ごとの行を返す（0 番目 = 1 tick 目の終わり）。come = 向かいの人が替わる場面 B。"""
    phys = W.phys_fix(1, (0.60, 0.80))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 8.0))
    W.walker(w, 1, 4.8, [7.0 + 0.5 * j for j in range(10)], 10 * W.RATE, w.box_kg - 600 * W.RATE)
    W.walker(w, 2, 3.2, [8.5, 9.5] if come else [8.5], 600 * W.RATE, 0.0)
    if come:
        w.pickers[2].pick_left = 15 * W.RATE
        W.walker(w, 3, 3.2, [9.6, 8.85], 600 * W.RATE, 0.0)
        w.pickers[3].pick_left = 5 * W.RATE
    r, o = w.robots[0], w.robots[1]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.8, 7.0)
    o.pos, o.serving, o.phase, o.goal = (4.0, 0.0), 2, R.TO_PICKUP, (3.2, 8.5)
    tr = w.traffic
    assert tr is not None and tr.rules.band(0) == pytest.approx(0.9)
    out: list[Row] = []
    for t in range(1, n + 1):
        traffic.begin_tick(w, 0.5)
        for p in (1, 2, 3):
            agents.step_picker(w, p, phys, (t - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        out.append((r.pos[1], [w.pickers[p].pos[1] for p in (1, 2, 3)], w.pickers[1].phase, dict(tr.asking.get(0) or {})))
    return out


def _held(rows: list[Row]) -> int:
    """台 0 と人 1 がそろって動かず、人 1 が摘んでもいない tick が、いちばん長く続いた数（4e の数え方）。"""
    still = worst = 0
    for a, b in zip(rows, rows[1:]):
        same = a[0] == b[0] and a[1][0] == b[1][0] and b[2] not in (P.PICKING, P.EXCHANGING, P.DONE)
        still = still + 1 if same else 0
        worst = max(worst, still)
    return worst


def test_h9_car_leaves_at_once_by_the_free_side_when_the_person_opposite_stays() -> None:
    """場面 A: 1 tick 目から上へ走り、128 tick 目に y 40。だれにも頼まない。人 1 は止められず、22 tick ごとに 1 房進む。"""
    rows = _run(128, come=False)
    assert [r[0] for r in rows] == [pytest.approx(8.0 + 0.25 * t) for t in range(1, 129)]
    assert not any(r[3] for r in rows)
    assert [rows[22 * k - 1][1][0] for k in range(1, 6)] == [pytest.approx(7.0 + 0.5 * k) for k in range(1, 6)]


def test_h10_car_waits_while_the_wait_ends_before_the_crate_is_full() -> None:
    """場面 B の前置き: 20 tick 目まで、台は 8.0 で待ち、頼まない（人 3 が 12 tick 目に来ても）。21 tick 目に、人 1 が台の横に入る。"""
    rows = _run(TURN, come=True)
    assert all(r[0] == pytest.approx(8.0) and not r[3] for r in rows[:TURN - 1])
    assert rows[11][1][2] == pytest.approx(8.85)
    assert rows[TURN - 2][1][0] == pytest.approx(7.0) and rows[TURN - 1][1][0] == pytest.approx(7.395)


def test_h10_car_turns_to_asking_on_the_same_way_out_when_the_wait_gets_long() -> None:
    """場面 B ①: 「待つ」が延びた 21 tick 目（〜23）に、人 1 だけに 6.65 へ頼む。② 出る枕地は y 0 のまま（上へは動かない）。
    ③ 頼んだら「待つ」へ戻らない: 人 1 が 6.65 に着くまで頼み続け、着いた後は、止まらずに毎 tick 下り、21 + 2 + 2 + 32 + 余り 4
    = 61 tick までに y 0 へ出る。"""
    rows = _run(TURN + 40, come=True)
    first = next((i for i, r in enumerate(rows, 1) if r[3]), None)
    assert first is not None and TURN <= first <= TURN + 2
    assert rows[first - 1][3] == {1: pytest.approx(6.65)}
    ys = [r[0] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(ys, ys[1:]))
    there = next(i for i, r in enumerate(rows, 1) if i > first and r[1][0] == pytest.approx(6.65))
    assert there <= first + 2 and all(set(r[3]) == {1} for r in rows[first - 1:there - 1])
    run = [y for y in ys[there:] if y > 1e-9]                     # 着いた次の tick から、y 0 の手前まで
    assert all(a - b == pytest.approx(0.25) for a, b in zip(run, run[1:])) and len(run) <= 32
    assert ys[-1] == pytest.approx(0.0)


@pytest.mark.parametrize("come", [False, True])
def test_h10_neither_the_car_nor_the_partner_stays_held(come: bool) -> None:
    """④ 600 tick の中で、台と人 1 がそろって止まる tick が 200 続かない（場面 A・B とも）。場面 B の人 1 は、頼まれて 2 tick 歩き、台が
    通り過ぎたら 7.5 へ行って摘む（21 + 2 + 2 + 10 + 3 + 余り 9 = 47 tick まで）。"""
    rows = _run(600, come)
    assert _held(rows) < 200
    if come:
        back = next((i for i, r in enumerate(rows, 1) if i > TURN + 2 and r[2] is P.PICKING and r[1][0] == pytest.approx(7.5)), None)
        assert back is not None and back <= 47
