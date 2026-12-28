"""use_record.py のテスト（実装 B。要件 (m1)(p2)）。期待値は手計算（docstring に数字）。

世界と状態は、要る欄だけを置いた見立て（SimpleNamespace）で作る。畝の長さ 100 m、畝間 2.0 m、圃場の幅 10 m。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from src.domain import geometry, vehicle
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import use_record as ur
from src.sim_rt.traffic.core import Rules, TrafficState

H, LP = 100.0, 2.0


def _x(k: int) -> float:
    return geometry.lane_center(k, LP)


def _tr(n_people: int) -> TrafficState:
    # 幅は実験の値（全幅 1.32・寄った人の端 0.40・摘む人の端 0.60）。人 1 人の横も通れない:
    # 0.40 + 0.5 + 1.32 + 0.3 = 2.52 > 2.0
    rules = cast(Rules, SimpleNamespace(height=H, pitch=LP, kind="aisle", regime=1, weight=1.0,
                                        sizes=(vehicle.Size(1.32, 2.0),), side=0.3, gap=0.5,
                                        e_work=0.6, e_yield=0.4, e_crate=0.4,
                                        band=lambda rid: 1.5))   # 横の範囲 1.5 m（全長 2.0 ÷ 2 + 0.5）
    tr = TrafficState(rules=rules)
    tr.person_block_s = [0.0] * n_people
    tr.make_way_s = [0.0] * n_people
    return tr


def _person(phase: P, y: float) -> SimpleNamespace:
    return SimpleNamespace(pos=(_x(2) - 0.5, y), phase=phase, phase_s={P.YIELD: 0.0})


def _world(people: list[SimpleNamespace], robots: list[SimpleNamespace]) -> World:
    return cast(World, SimpleNamespace(pickers=people, robots=robots, lane_pitch=LP, ground=[],
                                       field=SimpleNamespace(W=10.0)))


def _robot(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(pos=(x, y), phase=R.TO_DEPOT, serving=None, target=None, second=False)


def test_person_block_merges_short_walks() -> None:
    """止められる 2 tick → 歩く 1 → 摘む 3 → 歩く 1 → 止められる → 歩く 3 → 止められる（dt 0.5 s）。

    回数: 初め 1。続きの tick は 0。歩けた tick 2（摘む 3 tick は数えない）≤ 2 → 同じ 1 回。
    歩けた tick 3 > 2 → 新しい 1 回。合わせて 2 回。止められた tick は 4 → 4 × 0.5 = 2.0 s。
    """
    p = _person(P.MOVING, 10.0)
    w, tr = _world([p], []), _tr(1)

    def step(blocked: bool, dy: float) -> None:
        tr.tick += 1
        ur.tick(w, tr)
        if blocked:
            ur.person_lost(w, tr, 0, 0.5, False)
        else:
            p.pos = (p.pos[0], p.pos[1] + dy)

    for blocked, dy in [(True, 0.0), (True, 0.0), (False, 0.4), (False, 0.0), (False, 0.0),
                        (False, 0.0), (False, 0.4), (True, 0.0)]:
        step(blocked, dy)
    assert tr.n_person_blocks == 1
    for blocked, dy in [(False, 0.4), (False, 0.4), (False, 0.4), (True, 0.0)]:
        step(blocked, dy)
    assert tr.n_person_blocks == 2
    assert tr.person_block_s[0] == 2.0 and p.phase_s[P.YIELD] == 2.0


def test_waiting_person_make_way() -> None:
    """ロボットを待っている人が道を空けた 0.5 s: 「よける」に 0、列に 0、回数は 1（戻り終える前は 0）。

    摘んでいる人が道を空けた 0.5 s: 「よける」に 0.5、列に 0.5。
    """
    a, b = _person(P.WAITING, 10.0), _person(P.PICKING, 20.0)
    w, tr = _world([a, b], []), _tr(2)
    tr.displaced[0] = a.pos
    assert ur.step_back(w, tr, 0) == 1                      # 元の位置からの、初めの 1 歩
    a.pos = (a.pos[0], a.pos[1] + 0.395)
    assert ur.step_back(w, tr, 0) == 0                      # もう空けて離れている
    ur.person_lost(w, tr, 0, 0.5, True)
    ur.person_lost(w, tr, 1, 0.5, True)
    assert a.phase_s[P.YIELD] == 0.0 and tr.make_way_s == [0.0, 0.5]
    assert b.phase_s[P.YIELD] == 0.5 and tr.n_person_blocks == 0


def test_crossing_on_base_route_is_not_detour() -> None:
    """枕地 (通路 1 の端, y = 0) から、反対の枕地 (通路 3 の端, y = 100) へ。

    土台の道は、近い通路 1 を渡る（道のり 0 + 100 + 4。通路 2・3 も 104 で同じ → 近い通路 1）。
    通路 1 を渡る道: 遠回り 0。次に通路 3 を渡る道を選ぶ: 1。続けて同じ道: 0。
    土台（通路 1）へ戻して、また通路 3: 0（入口ごとに 1 回）。合わせて 1。
    """
    r = _robot(_x(1), 0.0)
    w, tr = _world([], [r]), _tr(0)
    dest = (_x(3), H)
    via1 = [r.pos, (_x(1), H), dest]
    via3 = [r.pos, (_x(3), 0.0), dest]
    ur.route(w, tr, 0, dest, via1)
    assert tr.n_detour == 0
    ur.route(w, tr, 0, dest, via3)
    ur.route(w, tr, 0, dest, via3)
    ur.route(w, tr, 0, dest, via1)
    ur.route(w, tr, 0, dest, via3)
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (1, 0, 0)


def _in_aisle(served_ahead: bool, heading_first: bool) -> tuple[TrafficState, int]:
    """通路 2 の y = 40 にいる台。行き先は、通路 2 の先の枕地 (y = 100)。土台の道は、先へ抜ける。

    heading_first なら、先へ進もうとした tick を 1 つ置く。次の tick に、人で止まって（tr.cause）、
    来た側（y = 0）へ出て、通路 3 を渡る道を選ぶ。
    """
    r = _robot(_x(2), 40.0)
    p = _person(P.WAITING, 45.0)
    w, tr = _world([p], [r]), _tr(1)
    tr.at[0] = 2
    dest = (_x(2), H)
    if served_ahead:
        tr.served[0] = {0}
    if heading_first:
        ur.route(w, tr, 0, dest, [r.pos, dest])
    before = tr.n_detour
    tr.tick = 5
    tr.cause[0] = ("person", 4)
    back = [r.pos, (_x(2), 0.0), (_x(3), 0.0), (_x(3), H), dest]
    ur.route(w, tr, 0, dest, back)
    ur.route(w, tr, 0, dest, back)
    return tr, before


def test_turn_back_counts_retreat_once() -> None:
    """向きを変えて来た側へ出る: 「途中でふさがれて引き返した」に 1。遠回りは 0。次の tick は足さない。"""
    tr, before = _in_aisle(False, True)
    assert before == 0
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 1, 0)


def test_turn_back_after_service() -> None:
    """土台の道の先に、受け渡した相手がいる: 「用を済ませた後、来た側へ出た」に 1。"""
    tr, _ = _in_aisle(True, True)
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 0, 1)


def test_not_turned_is_detour() -> None:
    """前に進もうとした向きが無い台（向きを変えていない）: 引き返しでなく、遠回りに 1。"""
    tr, _ = _in_aisle(False, False)
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (1, 0, 0)


def test_backout_for_car() -> None:
    """ほかの台のために通路を空ける後退（tr.back）: 「途中でふさがれて引き返した」に 1（続く tick は 0）。

    枕地へ出た後に、同じ行き先のまま、通路 3 を渡る道を選んでも、遠回りは 0。
    """
    r = _robot(_x(2), 40.0)
    w, tr = _world([], [r]), _tr(0)
    tr.at[0] = 2
    dest = (_x(2), H)
    ur.route(w, tr, 0, dest, [r.pos, dest])
    tr.back[0] = (2, 0.0)
    out = (_x(2), 0.0)
    ur.route(w, tr, 0, out, [r.pos, out])
    ur.route(w, tr, 0, out, [r.pos, out])
    assert (tr.n_detour, tr.n_retreat) == (0, 1)
    del tr.back[0]
    tr.at[0] = None
    r.pos = out
    ur.route(w, tr, 0, dest, [r.pos, (_x(3), 0.0), (_x(3), H), dest])
    assert (tr.n_detour, tr.n_retreat) == (0, 1)


def test_turn_without_loss_is_detour() -> None:
    """通路 2 の中で向きを変えたが、土台の道の先に失う時間が無い（止まっていない・頼む人がいない）。

    引き返しではない。土台と違う出口を新しく選んだので、遠回りに 1（失う時間の見込みを、本物の
    loss.leg で読む道を通る）。
    """
    r = _robot(_x(2), 40.0)
    w, tr = _world([], [r]), _tr(0)
    tr.at[0] = 2
    dest = (_x(2), H)
    ur.route(w, tr, 0, dest, [r.pos, dest])
    ur.route(w, tr, 0, dest, [r.pos, (_x(2), 0.0), (_x(3), 0.0), (_x(3), H), dest])
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (1, 0, 0)


def test_turn_back_to_target_in_same_aisle() -> None:
    """通路 2 の y = 40 から、同じ通路の中の相手（y = 70）へ向かう途中で、人に止められて引き返す。

    選んだ道: 来た側（y = 0）へ出て、通路 3 を渡り、反対の入口（y = 100）から通路 2 へ入り直す。
    引き返した tick: n_retreat に 1、遠回り 0。枕地へ出た後（同じ道）: 入り直す入口 (2, 1) は、
    もう選んだ物なので 0。通路 3 を渡っている間（y = 10。先の枕地へ出る）: 0。
    通路 2 へ入り直した後: 0。合わせて、引き返し 1・遠回り 0（1 回が 2 列に入らない）。
    """
    r = _robot(_x(2), 40.0)
    p = _person(P.PICKING, 45.0)
    w, tr = _world([p], [r]), _tr(1)
    tr.at[0] = 2
    dest = (_x(2), 70.0)
    ur.route(w, tr, 0, dest, [r.pos, dest])
    tr.tick = 5
    tr.cause[0] = ("person", 4)
    tail = [(_x(3), 0.0), (_x(3), H), (_x(2), H), dest]
    ur.route(w, tr, 0, dest, [r.pos, (_x(2), 0.0)] + tail)
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 1, 0)
    tr.tick = 90
    tr.at[0] = None
    r.pos = (_x(2), 0.0)
    ur.route(w, tr, 0, dest, [r.pos] + tail)
    tr.at[0] = 3
    r.pos = (_x(3), 10.0)
    ur.route(w, tr, 0, dest, [r.pos] + tail[1:])
    tr.at[0] = 2
    r.pos = (_x(2), 90.0)
    ur.route(w, tr, 0, dest, [r.pos, dest])
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 1, 0)


def test_turn_after_service_with_new_destination() -> None:
    """受け渡しの後に、行き先が替わる（向かう相手 0 → 無し）。通路 2 を先へ進んで来て（向き +）、

    受け渡した相手（y = 45。先の側）がいて通れず、来た側（y = 0）へ出る道を選ぶ。向きの覚えは、
    行き先が替わっても残るので、「向きを変えた」になる: 「用を済ませた後、来た側へ出た」に 1。遠回り 0。
    """
    r = _robot(_x(2), 40.0)
    r.phase, r.serving = R.TO_PICKUP, 0
    p = _person(P.WAITING, 45.0)
    w, tr = _world([p], [r]), _tr(1)
    tr.at[0] = 2
    ur.route(w, tr, 0, (_x(2), 43.0), [r.pos, (_x(2), 43.0)])
    r.phase, r.serving = R.TO_DEPOT, None
    tr.served[0] = {0}
    tr.tick = 5
    tr.cause[0] = ("person", 4)
    dest = (_x(2), H)
    ur.route(w, tr, 0, dest, [r.pos, (_x(2), 0.0), (_x(3), 0.0), (_x(3), H), dest])
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 0, 1)


def test_backout_without_heading_memory() -> None:
    """通路 2 に入った次の tick に、ほかの台のために通路を空ける（tr.back）。向きの覚えは、まだ無い。

    向きの覚えが無い後退は、向きを変えたと見る: 「途中でふさがれて引き返した」に 1。遠回り 0。
    """
    r = _robot(_x(2), 0.25)
    w, tr = _world([], [r]), _tr(0)
    tr.at[0] = 2
    tr.back[0] = (2, 0.0)
    out = (_x(2), 0.0)
    ur.route(w, tr, 0, out, [r.pos, out])
    assert (tr.n_detour, tr.n_retreat, tr.n_retreat_served) == (0, 1, 0)
