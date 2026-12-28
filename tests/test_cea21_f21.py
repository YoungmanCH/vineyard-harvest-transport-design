"""cea15 F21: 混雑の世界（15-4）・2 台め（F19・F20）と、通れない所（21）を一緒に使う（計画書 F21 §6.5 の手計算）。

混雑の世界: 60 × 40 m の垣根（畝間 2.5 m・樹冠の半分 0.2 m）。通路 k の中心は x = 2.5 k、面は ± 1.05（通路 2: 中心 5.0、
面 3.95・6.05）。点は、試験ごとに、人の値（blocks =「人もロボットも」）か台の値（vblocks =「ロボットだけ」）に置く。
通れない所の無い世界: test_cea21_moves の小さい世界（通路 2 の面 x = 3.3、y = 30・50 に「ロボットだけ」）。
"""
from __future__ import annotations

import math

import pytest

from tests import _world15 as W
from tests import test_cea21_moves as M
from tests import _world15_more as Mm
from src.domain import geometry
from src.domain.models.bunch import Bunch
from src.domain.units import HarvestUnit
from src.sim_rt import agents, kinematics as kin, predict, traffic
from src.sim_rt.state import P, PickerRT, R, RobotRT, UnitBoard
from src.sim_rt.traffic import base, core, early, fleet, route
from src.sim_rt.traffic.base import Job
from src.sim_rt.traffic.fleet_state import CarHold

SIDE = 1e-6
H = 40.0
FACE = 6.05                                       # 通路 2 の右の面


def _w(phys=None, vb=(), pb=(), r=2):
    """lane_world に点を置いた世界（台・人の値は w.lane_pitch から作り直される）。"""
    w = W.lane_world(phys or W.phys_real("w060", "kg10"), "vsp_r25", r)
    lp = w.lane_pitch
    w.lane_pitch = geometry.LanePitch(float(lp), lp.kind, lp.wall, blocks=pb, vblocks=vb, last=24)
    return w


# ===== 6.1.1 小さい物 =====
def test_helpers_with_a_point():
    w = _w(vb=((2, 20.0),))
    assert base.has_blocks(w)
    assert base.ends(w, 2, 10.0) == (0.0,) and base.ends(w, 2, 30.0) == (H,) and base.ends(w, 1, 10.0) == (0.0, H)
    assert base.clip(w, 2, 10.0, 25.0) == pytest.approx(20.0 - SIDE, abs=1e-12)
    assert base.clip(w, 2, 30.0, 15.0) == pytest.approx(20.0 + SIDE, abs=1e-12)
    assert base.clip(w, 2, 10.0, 15.0) == 15.0
    assert [base.section(w, 2, y) for y in (10.0, 20.0, 30.0)] == [0, 0, 1]   # 点と同じ y は下の側
    assert base.section(w, None, 30.0) == 0
    assert not base.free(w, 2) and base.free(w, 1)
    assert base.cut(w, 2, 10.0, 30.0) and not base.cut(w, 2, 10.0, 19.0)
    assert base.round_m(w, 2) == pytest.approx(2 * 2.5 + H)                 # 隣の通路 1・3 を渡る
    assert base.gate_m(w, 0.0, 5.0, 2, 5.0) == pytest.approx(45.0)           # 通路 0 か 1 を渡る: 0 + 40 + 5
    assert base.gate_m(w, 5.0, 40.0, None, 35.0) == pytest.approx(75.0)      # 5 と 40 の間の通路: 35 + 40


def test_helpers_without_points_are_the_old_values():
    w = W.lane_world(W.phys_real("w060", "kg10"), "vsp_r25", 2)
    assert not base.has_blocks(w)
    assert base.ends(w, 2, 10.0) == (0.0, H) and base.clip(w, 2, 10.0, 25.0) == 25.0 and base.section(w, 2, 30.0) == 0
    assert base.free(w, 2) and not base.cut(w, 2, 10.0, 30.0)
    assert base.round_m(w, 2) == pytest.approx(45.0)                         # 2 × 畝間 + H
    assert base.gate_m(w, 0.0, 5.0, 2, 5.0) == pytest.approx(45.0)           # dx + H
    assert base.gate_m(w, 4.0, 5.0, 2, 1.0) == pytest.approx(45.0)           # dx < 畝間: 2 × 畝間 + H


# ===== 6.1.2 道 =====
def _inside(w, rid, pos):
    W.enter(w, rid, pos, far=pos[1] > 20.0)
    traffic.begin_tick(w, 0.5)


def test_a_straight_line_over_the_point_is_not_a_candidate():
    w = _w(vb=((2, 20.0),))
    _inside(w, 0, (5.0, 10.0))
    lines = route._lines(w, w.traffic, 0, Job((5.0, 30.0)))
    assert lines[0] == [(5.0, 10.0), (5.0, 0.0), (2.5, 0.0), (2.5, H), (5.0, H), (5.0, 30.0)]   # 10 + 2.5 + 40 + 2.5 + 10 = 65
    for pts in lines:                                        # 通路 2 の中で 20 を越える足は無い
        for a, b in zip(pts, pts[1:]):
            if abs(a[0] - 5.0) <= 1e-9 and abs(b[0] - 5.0) <= 1e-9:
                assert not (min(a[1], b[1]) < 20.0 < max(a[1], b[1]))
    w0 = W.lane_world(W.phys_real("w060", "kg10"), "vsp_r25", 2)
    _inside(w0, 0, (5.0, 10.0))
    assert route._lines(w0, w0.traffic, 0, Job((5.0, 30.0)))[0] == [(5.0, 10.0), (5.0, 30.0)]


def test_legs_over_the_point_are_infinite():
    w = _w(vb=((2, 20.0),))
    _inside(w, 0, (5.0, 10.0))
    assert early._legs(w, w.traffic, 0, 2, 10.0, 30.0, 0) == [("wait", math.inf, 0.0)]
    assert early._legs(w, w.traffic, 0, 2, 10.0, 0.0, 0) == [("none", 0.0, 0.0)]


# ===== (3) _apart =====
def test_apart_goes_round_the_point_and_to_a_headland_goal():
    w = _w(vb=((2, 20.0),))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert early._apart(w, tr, (5.0, 10.0), (5.0, 30.0)) == pytest.approx(65.0)       # 10 + 45 + 10
    assert early._apart(w, tr, (5.0, 10.0), (40.0, 40.0)) == pytest.approx(85.0)      # 10 + 75 + 0
    w0 = W.lane_world(W.phys_real("w060", "kg10"), "vsp_r25", 2)
    traffic.begin_tick(w0, 0.5)
    assert early._apart(w0, w0.traffic, (5.0, 10.0), (5.0, 30.0)) == pytest.approx(20.0)
    assert early._apart(w0, w0.traffic, (5.0, 10.0), (40.0, 40.0)) == pytest.approx(65.0)   # 30 + 35


# ===== (2) 区間が違えば、別の通路と同じ =====
def _partner(w, y, ys, crate=5.0):
    W.walker(w, 0, FACE, ys, 1.0, crate)
    w.pickers[0].pos = (FACE, y)


def test_car_and_goal_on_both_sides_of_the_point_wait_at_the_reachable_gate():   # (a)
    w = _w(vb=((2, 20.0),))
    _inside(w, 0, (5.0, 10.0))
    _partner(w, 30.0, [30.0, 31.0])
    w.robots[0].goal = (FACE, 32.0)
    assert early._early(w, w.traffic, 0, 2.0).D == (5.0, H)


def test_partner_and_goal_on_both_sides_of_the_point_wait_at_the_reachable_gate():   # (b)
    w = _w(vb=((2, 20.0),))
    traffic.begin_tick(w, 0.5)
    _partner(w, 15.0, [15.0, 16.0])
    w.robots[0].goal = (FACE, 25.0)
    assert early._early(w, w.traffic, 0, 2.0).D == (5.0, H)


@pytest.mark.parametrize("ys", [[25.0, 26.0], [25.0, 24.0]])   # 摘む向き 2 つ
def test_partner_in_an_enclosed_section_is_seen_at_the_handover(ys):   # (b')
    w = _w(vb=((2, 20.0), (2, 30.0)))
    traffic.begin_tick(w, 0.5)
    _partner(w, 25.0, ys)
    w.robots[0].goal = (FACE, 20.0 - SIDE)
    j = early._early(w, w.traffic, 0, 2.0)
    band = w.traffic.rules.band(0)
    assert j.D[0] == 5.0 and j.D[1] <= 20.0 - band - 0.05 + 1e-9          # 出口の側（相手の後ろ）。渡す場所をふさがない


# ===== (1) 入れない区間から箱を運んで来る相手と、待つ台 =====
@pytest.mark.parametrize("body", ["w038", "w060"])
@pytest.mark.parametrize("ys", [[25.0, 26.0], [25.0, 24.0]])
def test_the_partner_reaches_the_handover_and_hands_over(body, ys):
    phys = W.phys_real(body, "kg10")
    w = _w(phys, vb=((2, 20.0), (2, 30.0)))
    p, r = w.pickers[0], w.robots[0]
    W.walker(w, 0, FACE, ys, 1.0, w.box_kg - 0.001)
    p.pos = (FACE, 25.0)
    band = None
    for k in range(4000):
        traffic.begin_tick(w, 0.5)
        band = w.traffic.rules.band(0)
        if r.phase is R.TO_PICKUP and p.phase is not P.WAITING:
            r.goal = predict.forecast(w, phys, 0, W.RATE).place
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
        if r.phase is R.TO_PICKUP:
            agents._pickup(w, 0, phys, 0.5)
        assert not (abs(r.pos[0] - 5.0) <= 1e-9 and r.pos[1] > 20.0 + 1e-9)   # 台は点を越えない
        if p.phase is P.STEP_OUT and abs(r.pos[0] - 5.0) <= 1e-9:
            assert r.pos[1] <= 20.0 - band - 0.05 + 1e-6                     # 運んで来る間、渡す場所の横をふさがない
        if p.n_step_out == 1 and p.phase in (P.EXCHANGING, P.STEP_BACK, P.PICKING) and r.bin_count >= 1:
            break
    assert p.n_step_out == 1 and r.bin_count >= 1                             # 着いて、受け渡した


# ===== 6.2 人 =====
def test_walk_helpers_with_a_point_for_people():
    w = _w(pb=((2, 20.0),))
    ru, lp = w.traffic.rules, w.lane_pitch
    assert core.walk_clip(ru, lp, 2, 10.0, 25.0) == pytest.approx(20.0 - SIDE, abs=1e-12)
    assert core.walk_clip(ru, lp, 2, 10.0, 15.0) == 15.0
    assert core.walk_ends(ru, lp, 2, 30.0) == (H,) and core.walk_ends(ru, lp, 1, 30.0) == (0.0, H)
    assert core.walk_ok(ru, lp, 2, 10.0, 15.0) and not core.walk_ok(ru, lp, 2, 10.0, 25.0)
    w2 = _w(vb=((2, 20.0),))                                                  # ロボットだけの点は、人は越える
    assert core.walk_clip(w2.traffic.rules, w2.lane_pitch, 2, 10.0, 25.0) == 25.0
    assert core.dead_lane(w2, 2) and not core.dead_lane(w2, 1) and not core.dead_lane(w2, None)


def test_step_out_and_step_back_walk_with_the_width_rule():
    phys = W.phys_real("w060", "kg10")
    w = _w(phys, vb=((2, 20.0), (2, 30.0)))
    p = w.pickers[0]
    p.pos, p.phase, p.hand, p.home = (FACE, 25.0), P.STEP_OUT, (FACE, 20.0 - SIDE), (FACE, 25.0)
    assert core._walk_goal(w, 0, phys) == ((FACE, 20.0 - SIDE), kin.carry_speed(phys))
    p.phase = P.STEP_BACK
    assert core._walk_goal(w, 0, phys) == ((FACE, 25.0), phys.picker.walk_speed_mean)


# ===== 6.3 2 台め =====
def test_serving_goal_skips_the_second_robot():
    w = _w(vb=((2, 20.0),))
    r0, r1 = w.robots
    r0.serving, r0.goal, r0.second = 1, (FACE, 30.0), True
    r1.serving, r1.goal, r1.phase = 1, (FACE, 10.0), R.TO_PICKUP
    assert predict.serving_goal(w, 1) == (FACE, 10.0)


def _second(w, goal):
    r1 = w.robots[1]
    r1.serving, r1.phase, r1.goal, r1.second = 0, R.TO_PICKUP, goal, True
    traffic.begin_tick(w, 0.5)
    return early.stand_of(w, w.traffic, 1)


def test_second_robot_waits_at_the_end_that_reaches_its_goal():   # (5)
    w = _w(vb=((2, 10.0),))
    _partner(w, 15.0, [15.0, 16.0])
    ka, e, _ = _second(w, (FACE, 15.0))                     # 近い端 0 は、点 10 の向こう
    assert (ka, e) == (2, H)


def test_second_robot_of_a_partner_in_an_enclosed_section_waits_on_the_handover_side():   # (5)
    w = _w(vb=((2, 20.0), (2, 30.0)))
    _partner(w, 25.0, [25.0, 26.0])
    ka, e, _ = _second(w, None)                             # 人の今の場所は入れない → 渡す場所 20 − 1e-6（下）
    assert (ka, e) == (2, 0.0)


def _step_out_world():
    unit = HarvestUnit((1, 1), (Bunch(M.X, 38.0, 1.0), Bunch(M.X, 42.0, 1.0)), (M.X, 38.0), (M.X, 42.0))
    p = PickerRT(pos=M.HOME, seq=unit.bunches, i=0, crate_kg=10.0, pick_left=0.5, phase=P.STEP_OUT,
                 rate_kg_s=0.01, hand=M.LOW, home=M.HOME)
    w = M._world(p)
    w.board = UnitBoard(units=(unit,), taken=[True])
    return w


def test_after_of_a_picker_carrying_to_the_step():   # (6)
    w, phys = _step_out_world(), M._phys()
    f = predict.forecast(w, phys, 0, 0.01, two=True)
    # 渡す場所まで 8.000001 m ÷ 0.5 = 16.000002 s。戻る 8.000001 s。交換 10 s。今の単位の残り 0.5 × 4 m × 1 kg/m + 0.5 kg
    # = 2.5 kg を 0.01 kg/s で 250 s → 284.000003 s・y = 42（入れない区間）。上の渡す場所 50 + 1e-6 へ 8.000001 m ÷ 0.5
    assert f.dt == pytest.approx(16.000002, abs=1e-9) and f.place == M.LOW
    assert f.after[0] == pytest.approx(300.000005, abs=1e-6)
    assert f.after[1] == pytest.approx((M.X, 50.0 + SIDE), abs=1e-9)
    assert predict.forecast(w, phys, 0, 0.01).after is None                  # two でなければ出さない


# ===== 6.4 行き止まり =====
def test_no_exit_is_the_car_that_cannot_back_out():
    """区間 20〜40（口は y = 40）。台 0 は下る（cy 29.5 < y 30）ので、下がる枕地は奥 H = 40 = 口で、届く。台 1 は
    上る（cy 35.5 > y 35）ので、下がる枕地は手前 0 で、点を越えるので届かない → 外す。点の無い通路では空。"""
    w = _w(W.phys_real("w132", "kg10"), vb=((2, 20.0),), r=2)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    w.robots[0].pos, w.robots[1].pos = (5.0, 30.0), (5.0, 35.0)
    tr.at[0] = tr.at[1] = 2
    tr.car_hold[0] = CarHold(0, 0, (1,), True, 2, 29.5, 0.0, -1)
    tr.car_hold[1] = CarHold(0, 0, (0,), True, 2, 35.5, 0.0, -1)
    assert fleet._no_exit(w, tr, (0, 1)) == {1}
    w.robots[0].pos, w.robots[1].pos = (2.5, 30.0), (2.5, 35.0)               # 点の無い通路
    tr.at[0] = tr.at[1] = 1
    assert fleet._no_exit(w, tr, (0, 1)) == set()


def _ring_world(r: int):
    """(h13) の場面（test_cea15_scenes_more 196）: w038・畝間 2.0 m・60 × 40 m。通路 2（x = 4）の y = 20 に台の点を
    置き、口を y = 0 だけにする。人 A (3.2, 10)・B (3.2, 11.2) は摘み続ける（動かさない）。人 1 人の横に 1 台は
    通れ、2 台は並べない。台はみな手前（y = 0）から入れて置く（奥の枕地からは点を越えるので入れない）。"""
    w = Mm.free_world(W.phys_fix(1, Mm.W038), "vsp_r20", r)
    lp = w.lane_pitch
    w.lane_pitch = geometry.LanePitch(float(lp), lp.kind, lp.wall, blocks=(), vblocks=((2, 20.0),), last=29)   # 60 m ÷ 2.0 m = 30 本
    W.enter(w, 1, (4.0, 12.25))                             # 台 1: 奥。口 (y = 0) へ出る
    W.enter(w, 0, (4.0, 9.0))                               # 台 0: 口に近い。奥 (y = 18) へ入る
    return w


def _ring_run(w, goals, n_max=800):
    """台を tick_all で進める（0.25 m/tick）。返す物: 着いた tick・台ごとの y の並び・tick ごとの tr.back。点を越えない
    事を毎 tick 見る。"""
    done: dict[int, int] = {}
    backs: list[dict] = [{}]
    ys: dict[int, list[float]] = {rid: [w.robots[rid].pos[1]] for rid in goals}
    for n in range(1, n_max + 1):
        got = Mm.tick_all(w, [(rid, g) for rid, g in sorted(goals.items()) if rid not in done], 0.25)
        for rid, arrived in got.items():
            if arrived:
                done[rid] = n
        for rid in goals:
            q = w.robots[rid].pos
            ys[rid].append(q[1])
            assert not (abs(q[0] - 4.0) <= 1e-9 and q[1] > 20.0 + 1e-9), (n, rid, q)   # 点を越えない
        backs.append(dict(w.traffic.back))
        if len(done) == len(goals) or w.traffic.stalled:
            break
    return done, ys, backs


def test_dead_end_ring_the_car_near_the_mouth_backs_out():   # (4a)
    """6 tick 目に台 0（上り）と台 1（下り）が輪になる（(h13) と同じ並び。点は y = 20 なので、1〜6 tick は同じ）。
    今の決まりなら、番号の大きい台 1 が反対の枕地（奥）へ下がるが、奥へは出られない。台 1 は口から遠い（_no_exit）
    ので外れ、口に近い台 0 が口（y = 0）の側へ下がる。台 1 が先に口へ着き、台 0 はその後で奥 (4, 18) へ着く。"""
    w = _ring_world(2)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    done, ys, backs = _ring_run(w, {0: (4.0, 18.0), 1: (4.0, 0.0)})
    assert set(done) == {0, 1} and not w.traffic.stalled
    assert backs[7] == {0: (2, 0.0)}                          # 7 tick 目: 口に近い台 0 が、口（y = 0）へ下がると決める
    assert done[1] < done[0]                                  # 奥の台 1 が先に出る
    assert min(ys[0][6:]) < 10.25 - 1e-6                      # 台 0 が口の側へ下がった
    assert all(b <= a + 1e-9 for a, b in zip(ys[1], ys[1][1:]))   # 台 1 は奥へ下がらない（口へ進むだけ）
    assert W.at(w.robots[0].pos, 4.0, 18.0) and W.at(w.robots[1].pos, 4.0, 0.0)


def test_dead_end_ring_without_no_exit_moves_otherwise(monkeypatch):   # (4a) の比べ
    """_no_exit を空にする（直す前の空ける番）と、7 tick 目に、番号の大きい台 1 が空ける番になり、下がる枕地は奥
    H = 40（点の向こう）。台 1 は、点の向こうへの道を持たない（6.1.2）ので動かず、台 0 も待つ。8 tick 目に、台 1 は
    後退の途中（tr.back に在る）なので空ける番から外れ、台 0 が口へ下がると決める。台 1 の覚えは、元の道（rest_end =
    H − H = 0 の側）が通れるようになった時（clear_now。fleet.py 406）に消える。その後は (4a) と同じ動きを 1 tick
    遅れてするので、着く tick は 2 台とも (4a) の + 1。"""
    w = _ring_world(2)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    done0, _, _ = _ring_run(w, {0: (4.0, 18.0), 1: (4.0, 0.0)})
    monkeypatch.setattr(fleet, "_no_exit", lambda w, tr, ring: set())
    w = _ring_world(2)
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    done, ys, backs = _ring_run(w, {0: (4.0, 18.0), 1: (4.0, 0.0)})
    assert backs[7] == {1: (2, H)} and backs[8] == {1: (2, H), 0: (2, 0.0)}
    assert W.at((4.0, ys[1][7]), 4.0, 11.0) and W.at((4.0, ys[0][7]), 4.0, 10.25)   # 7 tick 目は、2 台とも動かない
    assert done == {0: done0[0] + 1, 1: done0[1] + 1}


def test_dead_end_ring_three_cars():   # (4b)
    """(4a) に、台 0 の後ろから入る台 2 ((4, 3) から奥 (4, 15) へ) と、人 C (3.2, 7) を足す。C の横では 2 台が並べない。
    輪（台 0・台 1）→ 台 0 が口の側へ下がる → 後ろの台 2 に止められる → 台 0 は後退の途中なので、台 2 が空ける
    （口の側へ下がる）→ 台 0 が下がり、台 1 が口へ出る → 台 0・台 2 が奥へ入り直す。3 台とも着く・打ち切り 0。"""
    w = _ring_world(3)
    W.enter(w, 2, (4.0, 3.0))
    W.place(w, 1, (3.2, 10.0))
    W.place(w, 2, (3.2, 11.2))
    W.place(w, 3, (3.2, 7.0))
    done, ys, _ = _ring_run(w, {0: (4.0, 18.0), 1: (4.0, 0.0), 2: (4.0, 15.0)})
    assert set(done) == {0, 1, 2} and not w.traffic.stalled
    assert done[1] < done[0] and done[1] < done[2]            # 奥の台 1 が先に出る
    assert any(b < a - 1e-6 for a, b in zip(ys[2], ys[2][1:]))   # 台 2 が口の側へ下がった
    assert all(b <= a + 1e-9 for a, b in zip(ys[1], ys[1][1:]))


# ===== 6.2 (r13) よけた道のりの記録 =====
def _aside_run(lane_x: float, face: float):
    """通路 lane_x の台 1（y = 5）が、面 face の y = 20 で摘む人 1 に、2 回頼む（core.blocked を直に呼ぶ）。
    1 回め: 4 tick「y = 21 へ」→ 6 tick 頼まない。2 回め: 8 tick「y = 22.5 へ」→ 10 tick 頼まない。
    頼みは、前の tick に頼み直している間だけ生きる（_asked）ので、頼まない初めの 1 tick は、まだ着いた所で待つ。
    返す物: tick ごとの (人の y, aside_m, aside_max_m, n_step_back)。"""
    phys = W.phys_real("w060", "kg10")
    w = _w(phys, vb=((2, 35.0),))                       # 点は通路 2 の y = 35（ロボットだけ。人は越える）
    W.enter(w, 1, (lane_x, 5.0))
    W.place(w, 1, (face, 20.0))
    tr = w.traffic
    out = []
    for to, n in ((21.0, 4), (None, 6), (22.5, 8), (None, 10)):
        for _ in range(n):
            traffic.begin_tick(w, 0.5)
            if to is not None:
                tr.ask[1] = (1, tr.tick, to)
            core.blocked(w, 1, phys, 0.5)
            out.append((w.pickers[1].pos[1], tr.aside_m, tr.aside_max_m, tr.n_step_back))
    return out


def test_aside_counts_only_the_walk_away_in_a_lane_with_a_point():
    """(r13) 点のある通路 2（面 6.05）: 1 歩 = 歩く速さ 0.79 m/s × 0.5 s = 0.395 m。
    1 回め: 0.395 + 0.395 + 0.21 = 1.0 m（3 tick で y = 21）、待って、戻る（20.605・20.21・20.0。戻りは数えない）。
    2 回め: 0.395 × 6 + 0.13 = 2.5 m（7 tick で y = 22.5）、戻る。合計 1.0 + 2.5 = 3.5 m、最大 2.5 m
    （戻り終えた時に 1 回の値を消すので、2 回めは 0 から数える）。よけた回数は 1 回ごとに 1。"""
    out = _aside_run(5.0, FACE)
    ys = [o[0] for o in out]
    assert ys[2] == pytest.approx(21.0) and ys[7] == pytest.approx(20.0)        # 1 回めの行きと戻り
    assert ys[16] == pytest.approx(22.5) and ys[-1] == pytest.approx(20.0)      # 2 回めの行きと戻り
    assert out[2][1:3] == pytest.approx((1.0, 1.0)) and out[9][1:3] == pytest.approx((1.0, 1.0))   # 戻りは足さない
    assert out[11][1:3] == pytest.approx((1.79, 1.0))                           # 2 回めの 2 歩め: 合計は増え、最大は 1.0 のまま
    assert out[-1][1:3] == pytest.approx((3.5, 2.5))
    assert [out[0][3], out[10][3], out[-1][3]] == [1, 2, 2]


def test_aside_is_zero_in_a_lane_without_a_point():
    """(r13) 同じ形を、点の無い通路 1（中心 2.5・面 3.55）で: 人は同じに動き、よけた回数も 2 だが、記録は 0。"""
    out = _aside_run(2.5, 2.5 + 1.05)
    assert out[16][0] == pytest.approx(22.5) and out[-1][0] == pytest.approx(20.0)
    assert out[-1][3] == 2
    assert all(o[1] == 0.0 and o[2] == 0.0 for o in out)
