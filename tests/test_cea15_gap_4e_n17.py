"""(h6)「1 人が空ければ通れる組では、その 1 人だけに頼む」: 台の道が、向かう相手を通り越す時も、組のもう 1 人（向かいの人）に
頼む候補を出す（書き手 4e。置き方は 11 の 320 場面の 269 番。期待は 2e の手計算 R/final/2e/hand269.md）。

w038（横の範囲 0.765）・畝間 2.0・2 台。台 0 = (4, 18)（相手 = 人 0 (3.2, 36) 満杯）、台 1 = (4, 22)（相手 = 人 1）。
人 1 = 左 21.42 から 10 房（1 房 10 s、満杯まで 60 s）、人 2 = 右 20.96（600 s）、人 3 = 右 22.25（60 s）、人 4 = 右 18.99。
45 tick 目の終わり（46 tick 目の頭。台 1 が頼む前）: 台 1 = 22.00、人 1 = 21.921、人 3 = 22.245、台 1 の道の終わり 23.236（人 1 を
通り越す）。台 1 は 46 tick 目に人 3 へ頼むので、その前で測る（頼んだ後は、人 3 が台 1 のために歩く人になり、待つが替わる）。
- 寄った 2 人の間は 0.9 + 0.38 + 0.9 = 2.18 > 2.0 で通れない。1 人なら 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0 で通れる。人 1 は向かう相手で
  頼めないので、頼むのは人 3 だけ。行く先 = 21.921 + 0.765 × 2 + 0.05 = 23.501。
- 台の遅れ = (23.501 − 22.245) ÷ 0.79 = 1.590 s（もう横の範囲の中なので、引く走りは 0）。人が待つ = (21.921 + 0.765 − 22.00)
  ÷ 0.5 = 1.372 s。人が失う = 1.590 + 1.372 + 1.590 = 4.552 s。待つ = 人 3 が 1 房（60 s）を摘み終えるまで = 60 − 45 × 0.5
  = 37.5 s（(h9)「担当の房を摘み終えた人は、摘み終えた時」）。
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import loss, use_ask

PEOPLE = [(3.2, 21.421319567710878, 10, 10, 60), (4.8, 20.962391118973443, 1, 600, 0),
          (4.8, 22.245369348502155, 1, 60, 0), (4.8, 18.985821857878868, 1, 10, 0)]   # (x, y, 房の数, 1 房の秒, 満杯まで)


def _at_46(size=(0.38, 0.53), lane="vsp_r20", people=PEOPLE):
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, lane, r=2)
    for q in w.pickers:
        q.phase = P.DONE
    xc = 4.0 if lane == "vsp_r20" else 5.0
    W.enter(w, 1, (xc, 22.0), far=False)
    W.enter(w, 0, (xc, 18.0))
    W.place(w, 0, (xc - 0.8 if lane == "vsp_r20" else xc - 1.05, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    for i, (x, y, nb, sec, fill) in enumerate(people, 1):
        W.walker(w, i, x, [y + 0.5 * j for j in range(nb)], sec * W.RATE,
                 0.0 if fill == 0 else w.box_kg - fill * W.RATE)
    for rid in (0, 1):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
    for n in range(1, 46):
        traffic.begin_tick(w, 0.5)
        for p in range(5):
            agents.step_picker(w, p, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
    traffic.begin_tick(w, 0.5)
    return w, w.traffic


def test_h6_ask_the_person_opposite_when_the_way_passes_the_partner() -> None:
    """① 頼む候補が在り、行く先 23.501・台の遅れ 1.590・人が失う 4.552（手）。並びに相手（人 1）は入らない。待つ 37.5。まだ頼んでいない。"""
    w, tr = _at_46()
    assert w.robots[1].pos[1] == pytest.approx(22.0) and w.pickers[1].pos[1] == pytest.approx(21.921, abs=1e-3)
    y_end = tr.path[1].y_end
    assert y_end == pytest.approx(23.236, abs=1e-3)
    lg = loss.leg(w, tr, 1, 2, 22.0, y_end, frozenset({1}))
    assert not tr.asking.get(1)
    assert lg.blocked and lg.wait_s == pytest.approx(37.5)
    assert lg.delay_s == pytest.approx(1.590, abs=1e-3) and lg.person_s == pytest.approx(4.552, abs=1e-3)
    items = use_ask.plan(w, tr, 1, 2, 22.0, y_end, frozenset({1}))
    assert [i.pid for i in items] == [3] and items[0].to == pytest.approx(23.501, abs=1e-3)


def test_h6_no_ask_candidate_when_the_other_one_cannot_be_asked_either() -> None:
    """② 組の両方が頼めない（人 3 が、ほかの台〈台 0〉に頼まれている）: 頼む候補は出ず（遅れ ∞）、待つだけ。
    空の並び（遅れ 0）を返さない。（待つは、人 3 がほかの台のために歩く分で短くなる。ここでは見ない。）"""
    w, tr = _at_46()
    tr.ask[3] = (0, tr.tick, 24.0)
    lg = loss.leg(w, tr, 1, 2, 22.0, tr.path[1].y_end, frozenset({1}))
    assert lg.blocked and math.isinf(lg.delay_s) and lg.person_s == 0.0



def test_h6_vehicle_asks_the_person_opposite_and_goes_on_when_waiting_is_long() -> None:
    """① 頼んで動く所（差のはっきりする置き方: 人 3 の残りを 600 s に長くする。ほかは 269 番のまま）。
    1 tick 目の頭（人 1 = 21.421）の手（2e の hand269.md の 1 tick 目の列と同じ式）: 人 3 の行く先 = 21.421 + 0.765 × 2 + 0.05
    = 23.001、台の遅れ 0.957 s、人が失う 2.286 s。待つは、人 3 が摘み終えるまで（600 s 余り）で、頼む（数 s）との差は
    5 s を大きく超える → 頼む（2e に照らしてもらう）。だから、台 1 は人 3 に 23.001 へ頼み（向かう相手の
    人 1 には頼まない）、人 3 が摘み終えるより前（600 s = 1200 tick）に積む。"""
    people = list(PEOPLE)
    people[2] = (4.8, 22.245369348502155, 1, 600, 0)
    phys = W.phys_fix(1, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 1, (4.0, 22.0), far=False)
    W.enter(w, 0, (4.0, 18.0))
    W.place(w, 0, (3.2, 36.0))
    w.pickers[0].phase, w.pickers[0].crate_kg = P.WAITING, w.box_kg
    for i, (x, y, nb, sec, fill) in enumerate(people, 1):
        W.walker(w, i, x, [y + 0.5 * j for j in range(nb)], sec * W.RATE,
                 0.0 if fill == 0 else w.box_kg - fill * W.RATE)
    for rid in (0, 1):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = rid, R.TO_PICKUP, w.pickers[rid].pos
    tr = w.traffic
    asked, partner_asked, loaded = None, False, None
    for n in range(1, 1201):
        traffic.begin_tick(w, 0.5)
        for p in range(5):
            agents.step_picker(w, p, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        book = tr.asking.get(1, {})
        if asked is None and 3 in book:
            asked = book[3]
        partner_asked = partner_asked or 1 in book
        if w.robots[1].bin_count:
            loaded = n
            break
    assert asked == pytest.approx(23.001, abs=1e-3) and not partner_asked
    assert loaded is not None


def _one(size, lane, rpos, people, partner):
    """1 台・止まった人（摘む相。種類は "back"）の世界。台 0 は rpos、相手は partner、begin_tick を 1 度通す。"""
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, lane, r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, rpos)
    for pid, pos in people.items():
        W.place(w, pid, pos)
    r = w.robots[0]
    r.serving, r.phase, r.goal = partner, R.TO_PICKUP, w.pickers[partner].pos
    traffic.begin_tick(w, 0.5)
    return w, w.traffic


def test_h6_wide_vehicle_asks_the_person_ahead_when_the_partner_is_behind() -> None:
    """(7d の 1) 幅 1.32 m（横の範囲 1.5115）・畝間 2.5。台 (5, 20) → 先の枕地 40（通り抜ける道）、相手の人 1 は後ろ
    (3.95, 10)、道の先に人 2 (3.95, 30)。相手は道に無いので、頼むのは人 2 だけ。手（est_solo_through の式。y0 = 20 から）:
    人 2 は先の枕地 40 へ 10 m 歩く = 12.658 s。頼む時刻 = (10 − 1.5115) ÷ 0.5 − 1.0 = 15.977 s、着く 28.635 s。
    台が何も無く枕地に着く 40.0 s、人の横の範囲を抜けて着くのは 28.635 + 1.5115 ÷ 0.5 = 31.658 s → 40.0 s。
    台の遅れ 0、待つ 40.0 − 28.635 = 11.365 s、人が失う 12.658 + 11.365 + 12.658 = 36.681 s。"""
    w, tr = _one(W.W132, "vsp_r25", (5.0, 20.0), {1: (3.95, 10.0), 2: (3.95, 30.0)}, 1)
    lg = loss.leg(w, tr, 0, 2, 20.0, 40.0, frozenset({1}))
    assert lg.blocked and lg.delay_s == pytest.approx(0.0, abs=1e-6)
    assert lg.person_s == pytest.approx(36.681, abs=1e-3)


def test_h6_both_people_opposite_the_partner_are_asked() -> None:
    """(7d の 2) 幅 0.38（横の範囲 0.765）・畝間 2.0（通路 2 の中心 4.0）。台 (4, 20) → 24、相手の人 1 は右 (4.8, 22.0)、
    左に人 2 = B (3.2, 21.4)・人 3 = A (3.2, 22.6)。通れない組は B と相手（差 0.6）・相手と A（差 0.6）の 2 つ（B と A は
    同じ側なので組にならない）。相手は頼めないので、B と A の 2 人に頼む。歩く先は、どちらも残る相手から
    22.0 + 0.765 × 2 + 0.05 = 23.58（そこで向かいの相手との差 1.58 > 1.53 なので組にならない）。手（est_pair の式）:
    - B: 歩く 2.18 m = 2.7595 s。組の横の範囲 21.4 − 0.765 = 20.635 へ着く 1.27 s → 頼む時刻 0、着く 2.7595 s、
      台の遅れ 1.4895 s。待ち終える = 1.4895 + (22.0 + 0.765 − 20) ÷ 0.5 = 7.0195 s → 待つ 4.26 s。失う 9.779 s。
    - A: 歩く 0.98 m = 1.2405 s。組の横の範囲 22.0 − 0.765 = 21.235 へ着く 2.47 s → 頼む時刻 2.47 − 1.2405 − 1.0
      = 0.2295 s、着く 1.47 s。A のための遅れは 0。
    D6'（判断と采配の決め 2026-12-23）: 何人にも頼む時、頼んだ人の「待つ」には、ほかの人のための台の遅れも入れる。
    台が B のために止まるのは、A に頼んだ後（台 20.115 で頼み、B の組の横の範囲 20.635 で止まる）なので、A も待つ。
    台の遅れ = max(1.4895, 0) = 1.4895 s。A の待ち終える = 1.4895 + (22.0 + 0.765 − 20) ÷ 0.5 = 7.0195 s → 待つ 7.0195 − 1.47
    = 5.5495 s、失う 1.2405 + 5.5495 + 1.2405 = 8.0305 s。B は自分の遅れがそのまま台の遅れなので替わらない（9.779 s）。
    台の遅れ 1.4895 s、人が失う = 9.779 + 8.0305 = 17.809 s（前の式では A 6.541・計 16.320。2e が手で照らした）。"""
    w, tr = _one((0.38, 0.53), "vsp_r20", (4.0, 20.0), {1: (4.8, 22.0), 2: (3.2, 21.4), 3: (3.2, 22.6)}, 1)
    items = use_ask.plan(w, tr, 0, 2, 20.0, 24.0, frozenset({1}))
    assert sorted(i.pid for i in items) == [2, 3] and all(i.to == pytest.approx(23.58) for i in items)
    lg = loss.leg(w, tr, 0, 2, 20.0, 24.0, frozenset({1}))
    assert lg.delay_s == pytest.approx(1.4895, abs=1e-3) and lg.person_s == pytest.approx(17.809, abs=1e-3)
