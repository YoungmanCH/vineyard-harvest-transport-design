"""cea15 F32: 近くに集まった台が人を止め、その人の満杯を待ち続けない（計画書 15-sim-fixes/F32-two-robots-abreast.md）。

世界は tests/_world15 の 60 × 40 m の垣根で、畝間だけ 3.5 m（実際は 60 ÷ 17 = 3.529 m）。通路 2 に、幅 0.60 m・長さ 0.89 m の台 0〜2 が、
本番で詰まった時と同じ間隔（y 13.66・14.95・15.54）でいる。左の面の人 1（箱 19.5 kg）は 15.57 → 15.34 へ、人 2（箱 4.9 kg）は
14.70 → 14.91 へ歩く所。右の面の人 0 は 15.78 で満杯。台 1 の横に要る幅は、台 3 台分 0.6 × 3 と間 0.5 × 2、寄った人 0.4 × 2 で、
人との間を足す前にもう 3.6 m になり、畝間を超える。台が 1 台少なければ 1.1 m 減る。
"""
from dataclasses import replace

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import decide, early, fleet
from tests import _world15 as W

K, SIZE = 2, (0.60, 0.89)


def scene(robots: tuple[int, ...] = (0, 1, 2)):
    phys = W.phys_fix(2, SIZE)
    c = W.cond("vsp_r25", r=3)
    c = replace(c, training=replace(c.training, row_spacing=3.5))
    w = W.runner.build_world(c, phys, u=0.0, seed=0, harvest_mode="adjacent")
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.phase = None, R.IDLE
    pitch = float(w.lane_pitch)
    cx, half = K * pitch, pitch / 2 - w.lane_pitch.wall
    left, right = cx - half, cx + half
    where = {0: (13.66, (right, 15.78)), 1: (14.95, (left, 15.364)), 2: (15.54, (left, 15.126))}
    for q in reversed(robots):
        W.enter(w, q, (cx, where[q][0]))
    W.walker(w, 0, right, [15.78], 0.4875, w.box_kg, P.WAITING)
    W.walker(w, 1, left, [15.34, 15.12], 0.4875, 19.54, P.MOVING)
    W.walker(w, 2, left, [14.91, 15.13], 0.4875, 4.875, P.MOVING)
    w.pickers[1].pos, w.pickers[2].pos = (left, 15.57), (left, 14.70)
    for q in robots:
        w.robots[q].serving, w.robots[q].phase = q, R.TO_PICKUP
        w.robots[q].goal = where[q][1]
    return w, phys


def run(w, phys, seconds: float):
    """engine.step と同じ順（tick の頭 → 人 → 台）。tick ごとの (人 1 の相, 人 2 の相, 台の y 3 つ, 出ると決めた台)。"""
    out = []
    for t in range(int(seconds / 0.5)):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1, 2):
            agents.step_picker(w, pid, phys, t * 0.5, 0.5)
        for q in (0, 1, 2):
            agents.step_robot(w, q, phys, 0.5)
        out.append((w.pickers[1].phase, w.pickers[2].phase, tuple(r.pos[1] for r in w.robots),
                    tuple(q for q in (0, 1, 2) if decide.leaving(w.traffic, q) is not None)))
    return out


@pytest.mark.parametrize("robots", [(1, 2), (0, 1)])
def test_people_pass_when_one_robot_is_missing(robots):
    w, phys = scene(robots)
    assert w.traffic.rules.always_in                       # 1 台なら人を止めない機体
    out = run(w, phys, 5.0)
    assert out[1][:2] == (P.PICKING, P.PICKING) and {o[3] for o in out} == {()}


def test_they_stand_still_without_the_rule(monkeypatch):
    monkeypatch.setattr(fleet, "pinned", lambda *a: False)
    w, phys = scene()
    out = run(w, phys, 300.0)
    assert {o[:2] for o in out} == {(P.MOVING, P.MOVING)}  # 直す前: 300 秒たっても、2 人とも 1 房も進まない
    assert len({o[2] for o in out[4:]}) == 1               # 台も動かない


def test_only_the_robot_that_stops_them_leaves_and_comes_back():
    """要件 (1)〜(3): 出るのは台 1 だけ。人 1・2 は歩いて摘む。台 1 は枕地へ出て、入り直す。"""
    w, phys = scene()
    out = run(w, phys, 240.0)
    assert {q for o in out for q in o[3]} == {1}
    first = next(i for i, o in enumerate(out) if o[3])
    # 2 人は、台 0 に道を頼まれて初めに 5 秒止まる（yield_time）。明けて 1 秒（2 tick）のうちに、2 人とも摘み始める
    assert first == 0 and out[11][:2] == (P.PICKING, P.PICKING)
    back = next(i for i, o in enumerate(out) if i > first and not o[3])
    assert out[back][2][1] <= 0.25 + 1e-6                  # 枕地（y 0）へ着くまで出続ける（1 tick 0.25 m）
    assert max(o[2][1] for o in out[back:]) == pytest.approx(15.34 - 0.445, abs=0.02)   # 人 1 の手前（全長の半分）まで戻る


def stuck_now():
    """直しを外して 10 秒（頼まれた人が止まる 5 秒より長く）進め、止まった形を作った世界。"""
    w, phys = scene()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(early, "_abreast_out", lambda *a: None)
        run(w, phys, 10.0)
    return w, phys


def test_the_robot_that_stops_them_is_the_only_one_to_go():
    w, _ = stuck_now()
    assert [q for q in (0, 1, 2) if fleet.pinned(w, w.traffic, q)] == [1]


@pytest.mark.parametrize("why", ["近くの台が後退の途中", "近くの台が出ると決めた", "相手を止めていない", "別の通路", "離れている"])
def test_the_robot_stays_when_a_link_is_missing(why):
    w, _ = stuck_now()
    tr = w.traffic
    if why == "相手を止めていない":
        tr.blocked_by.pop(1)
        tr.back_by.pop(1, None)
    for o in (0, 2):
        if why == "近くの台が後退の途中":
            tr.back[o] = (K, 0.0)
            tr.car_hold.pop(o, None)                       # 進めている
            tr.stood.pop(o, None)
        elif why == "近くの台が出ると決めた":
            decide.commit(tr, o, early.SPOT, (early.HELD, 0.0, "none", o))
            tr.car_hold.pop(o, None)
            tr.stood.pop(o, None)
        elif why == "別の通路":
            tr.at[o] = K + 1
        elif why == "離れている":
            w.robots[o].pos = (w.robots[o].pos[0], w.robots[1].pos[1] + (3.0 if o else -3.0))
    assert not fleet.pinned(w, tr, 1)


def test_the_robot_stays_when_no_headland_can_be_reached(monkeypatch):
    w, phys = stuck_now()
    monkeypatch.setattr(early, "_legs", lambda *a, **k: [("wait", early.INF, 0.0)])
    assert fleet.pinned(w, w.traffic, 1)
    assert early._abreast_out(w, w.traffic, 1, w.pickup_radius) is None and decide.leaving(w.traffic, 1) is None   # 要件 (4)


def test_a_new_partner_undoes_the_decision():
    """出ると決めた後に相手が替われば、決めた事を解き、人を止めない機体の動き（見込んだ場所へ入って待つ）に戻る。"""
    w, phys = scene()
    run(w, phys, 1.0)
    tr = w.traffic
    assert decide.leaving(tr, 1) == (1, 0.0)
    w.robots[1].serving, w.robots[1].goal = 3, (w.robots[1].goal[0], 30.0)
    w.pickers[3].phase = P.PICKING
    assert early._abreast_out(w, tr, 1, w.pickup_radius) is None and decide.leaving(tr, 1) is None


def test_nobody_leaves_when_a_near_robot_goes_away_by_itself():
    """要件 (3): 台 0 が拠点へ戻る途中なら、台 0 が離れれば人は歩ける。台 1 は出ない。"""
    w, phys = scene()
    w.robots[0].serving, w.robots[0].goal, w.robots[0].phase, w.robots[0].bin_count = None, None, R.TO_DEPOT, 1
    out = run(w, phys, 60.0)
    assert {o[3] for o in out} == {()}
    assert any(o[0] is P.PICKING for o in out) and any(o[1] is P.PICKING for o in out)


def test_two_robots_that_stop_each_others_partner_are_pinned():
    """互い違い: 人 1 を台 2 だけが、人 2 を台 1 だけが止める。どちらかが出るまで解けない。"""
    w, _ = stuck_now()
    tr = w.traffic
    tr.blocked_by[1], tr.blocked_by[2] = (tr.tick, (2,)), (tr.tick, (1,))
    assert fleet.pinned(w, tr, 1) and fleet.pinned(w, tr, 2)


def test_a_robot_held_directly_by_this_one_counts_as_fixed():
    w, _ = stuck_now()
    tr = w.traffic
    w.robots[2].pos = (w.robots[2].pos[0], 30.0)
    tr.car_hold[0] = replace(tr.car_hold[0], by=(1,))
    assert fleet.pinned(w, tr, 1)
    tr.car_hold.pop(0)                                     # 何も待っていない台なら、待つ
    assert not fleet.pinned(w, tr, 1)


def leave(tr, q: int) -> None:
    decide.commit(tr, q, early.SPOT, (early.HELD, 0.0, "none", q))


@pytest.mark.parametrize("back", [False, True])
def test_a_leaving_robot_that_is_held_is_not_free(back):
    """点検の A: 台 0 は出ると決めた（か後退中）が、台 2 に止められて進めない。台 2 は人 2 を待ち、人 2 は台 1 に止められている。"""
    w, _ = stuck_now()
    tr = w.traffic
    tr.car_hold[0] = replace(tr.car_hold[0], by=(2,))
    if back:
        tr.back[0] = (K, 0.0)
    else:
        leave(tr, 0)
    assert fleet.pinned(w, tr, 1)


def test_a_chain_through_a_leaving_robot_is_followed():
    """点検の A2: 台 0 → 台 2 → 台 1 と、台を直接待つ。台 2 は出ると決めたが、台 1 に止められている。"""
    w, _ = stuck_now()
    tr = w.traffic
    h = tr.car_hold[0]
    tr.car_hold[0], tr.car_hold[2] = replace(h, by=(2,)), replace(h, by=(1,))
    leave(tr, 2)
    assert fleet.pinned(w, tr, 1)


def test_two_stuck_robots_with_a_waiter_each():
    """点検の B の形: 台 1・2 は自分の相手を自分で止め、台 0 は台 2 だけを待つ。どちらかが出ないと解けない。"""
    w, _ = stuck_now()
    tr = w.traffic
    tr.car_hold[0] = replace(tr.car_hold[0], by=(2,))
    tr.blocked_by[2] = (tr.tick, (2,))
    assert fleet.pinned(w, tr, 1) and fleet.pinned(w, tr, 2)
