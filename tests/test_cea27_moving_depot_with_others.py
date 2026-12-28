"""cea15 F27: 拠点の移動（10・11）と終盤の手伝い（12）を、ほかの運び方・配車・割当と一緒に使う（計画書 F27 §6 の手計算）。

小さい世界: 棚の下を横切れる圃場（道のり = |dx| + |dy|）。畝幅 4 m、畝の中心 x = 2・6・10・14、奥行き 40 m。歩く 1 m/s、
ロボット 0.5 m/s、摘む 0.125 kg/s（4 kg の房は 32 s）、箱 10 kg、付く距離 2 m。値は 2 進数でちょうど表せる。
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

import run_cea27_f27 as f27
from src.domain import geometry
from src.domain.condition import DepotSpec
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.sim_rt import agents, depot, handcart, helping, policy, predict, runner
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, PickerRT, R, RobotRT, UnitBoard, World
from src.sim_rt.traffic import early

LP = geometry.LanePitch(4.0, "open")
ROW, SUB = DepotSpec("row_end"), DepotSpec("subblock", 160.0)      # 16 × 40 m なので、160 m² なら 4 帯（畝 1 本ずつ）


def _phys(*, help_on: bool = False, team: int = 1, box: float = 10.0) -> SimpleNamespace:
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=2.0, overrides={}, bin_capacity=2),
        picker=SimpleNamespace(harvest_rate=45.0, walk_speed_mean=1.0, carry_speed_factor=1.0, self_unload_time=10.0,
                               drop_time=10.0, self_carry_crates=1,
                               help=SimpleNamespace(enabled=help_on, min_share_kg=0.5, min_share_vines=1.0,
                                                    min_pick_to_walk=1.0),
                               handcart=SimpleNamespace(enabled=True, team_size=team, crates=2, swap_time=10.0,
                                                        push_speed_mean=1.0, push_speed_cv=0.0)),
        crate=SimpleNamespace(capacity=box), dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _line(x: float, *ys: float, kg: float = 4.0) -> tuple[Bunch, ...]:
    return tuple(Bunch(x, y, kg) for y in ys)


def _picker(pos, seq=(), phase=P.PICKING, i: int = 0, left: float = 0.0, **kw) -> PickerRT:
    return PickerRT(pos=pos, seq=seq, i=i, phase=phase, pick_left=left, rate_kg_s=0.125, **kw)


def _world(*pickers: PickerRT, robots: int = 1, box: float = 10.0, **kw) -> World:
    return World(field=Field(16.0, 40.0), box_kg=box, pickers=pickers, lane_pitch=LP, pickup_radius=2.0,
                 robots=tuple(RobotRT(pos=(0.0, 0.0)) for _ in range(robots)), **kw)


def _unit(row: int, *ys: float, kg: float = 4.0) -> HarvestUnit:
    line = _line(4.0 * row + 2.0, *ys, kg=kg)
    return HarvestUnit((row, 0), line, (line[0].x, line[0].y), (line[-1].x, line[-1].y))


# ===== 要件 1: 拠点を動かしている人の残り =====
def test_what_is_left_of_the_person_who_moves_the_depot():
    q = _picker((6.0, 0.0), _line(2.0, 14.0, 16.0, 18.0), P.DEPOT_PUSH, i=1, left=0.5)
    k = _picker((2.0, 30.0), _line(2.0, 30.0, 28.0), left=4.0)
    w, phys = _world(k, q), _phys(help_on=True)
    w.help_partner = {0: 1, 1: 0}
    w.depot_run = SimpleNamespace(resume=P.PICKING, home=(2.0, 10.0))
    assert helping._remaining(w, q, phys) == (1, (0.5, 4.0))              # 摘んでいる途中で呼ばれた: 今の房の残りから
    assert helping._meet_s(w, 0, phys) == 36.0                            # 4.5 kg ÷ 0.125
    w.depot_run.resume = P.MOVING                                         # 歩いている途中で呼ばれた: 次の房の全量
    assert helping._remaining(w, q, phys) == (1, (4.0, 4.0))
    assert helping._meet_s(w, 0, phys) == 6.0 + 64.0                      # 戻る所 (2, 10) から (2, 16) まで歩く 6 s を足す
    q.phase = P.MOVING                                                    # 押していない人は、今いる所 (6, 0) から 20 m
    assert helping._meet_s(w, 0, phys) == 20.0 + 64.0


# ===== 要件 5: 行き先は、今摘んでいる畝で決める =====
def test_depot_goes_where_people_are_picking_now():
    a = _picker((10.0, 3.0), (*_line(2.0, 1.0, 3.0), *_line(10.0, 3.0, 1.0)), i=2, left=4.0)   # 畝 0 を終えて、畝 2 にいる
    b = _picker((14.0, 1.0), (*_line(14.0, 1.0), *_line(6.0, 1.0)), left=4.0)                  # 畝 3 にいて、次は畝 1
    w = _world(a, b)
    depot.install(w, ROW)
    assert w.depot_run.plan.n_rows == 4
    assert w.field.depot == (10.0, 0.0)                                   # 畝 2・3 の中央（小さい方）。先頭の房で見ると畝 0
    w = _world(a, b)
    depot.install(w, SUB)
    assert w.depot_run.plan.band_x == (2.0, 6.0, 10.0, 14.0)
    assert w.field.depot == (6.0, 0.0)                                    # 残りの房のいちばん小さい畝は、b の次の畝 1
    b.i, b.phase = 1, P.DONE
    assert depot.target_x(w) == 10.0                                      # b が終わった: a の畝 2
    a.i, a.seq = 0, _line(6.0, 5.0, 3.0)
    assert depot.target_x(w) == 6.0                                       # 列が替わったら（手伝い）、作り直す


def test_bands_do_not_count_a_side_twice_when_impassable_spots_split_it():
    for kind in ("", "both"):                                             # 「人もロボットも」は、通路 3 と 7 の面を 2 つに分ける
        cond, phys = f27.setup(f27.Job("t", f27.GATE, depot="sub", kind=kind))
        w = runner.build_world(cond, phys, u=0.1, seed=1, harvest_mode="adjacent")
        assert w.depot_run.plan.band_x == pytest.approx((5.0, 15.0, 25.0), abs=1e-9)
    assert len(w.board.units) == 24 + 4


def test_depot_of_carts_starts_from_the_places_the_crews_took():
    cond, phys = f27.setup(f27.Job("t", f27.CART, depot="row", team=2))
    w = runner.build_world(cond, phys, u=0.1, seed=1, harvest_mode="adjacent")
    assert w.field.depot == (0.0, 0.0)                                    # 2 組は通路 0 と 1。1 人ずつ取らせた面で見ると、通路 1（2.5 m）


def test_the_row_of_a_crew_stays_when_a_whole_face_goes_to_the_helpers():
    w = _cart_world(_phys(team=1, box=2.0), 1, _unit(0, 1.0))
    depot.install(w, ROW)
    c = w.carts[0]
    handcart._enter(c, [_line(6.0, 1.0, 2.0), _line(10.0, 1.0, 2.0)])     # 場所の面は、畝 1 と畝 2
    assert depot._crews(w) == [(1, 1)]
    c.lines[0] = ()                                                       # 手伝う組が、畝 1 の面を丸ごと受け持った
    assert depot._crews(w) == [(1, 1)]


# ===== 要件 3・6: 手押し運搬車 =====
def _cart_world(phys, n: int, *units: HarvestUnit) -> World:
    w = _world(*(_picker((0.0, 0.0)) for _ in range(n)), box=2.0, board=UnitBoard(units=units, taken=[False] * len(units)))
    handcart.install(w, phys, [1.0] * handcart.n_carts(n, phys))
    return w


def test_the_driver_of_a_crew_does_not_move_the_depot():
    for team, who in ((2, 1), (1, 0)):
        w = _cart_world(_phys(team=team, box=2.0), 2, _unit(0, 1.0, 2.0, 3.0), _unit(1, 1.0, 2.0, 3.0))
        depot.install(w, ROW)
        w.pickers[0].pos, w.pickers[1].pos = (2.0, 1.0), (2.0, 9.0)       # 押す役（番号 0）の方が、拠点に近い
        depot._call_pusher(w, w.depot_run, 6.0)
        assert w.depot_run.pusher == who                                  # 2 人組は、もう 1 人。1 人組は、近い方の組の本人
        assert w.pickers[who].phase is P.DEPOT_PUSH


def test_back_from_moving_the_depot_while_the_cart_is_away():
    w = _cart_world(_phys(team=2, box=2.0), 2, _unit(0, 1.0, 2.0, 3.0))
    c, p = w.carts[0], w.pickers[1]
    p.phase = P.PICKING
    handcart.rejoin(w, 1)
    assert p.phase is P.PICKING and c.back == {}                          # 運搬車がいる: そのまま続ける
    p.phase = P.DEPOT_PUSH
    c.kg = 4.0
    handcart._start_trip(w, c, 0, 0.0)
    assert p.phase is P.DEPOT_PUSH and 1 not in c.back                    # 満杯になっても、拠点を動かし終えるまで止めない
    p.phase = P.MOVING                                                    # 動かし終えて、呼ばれた時の相に戻った
    handcart.rejoin(w, 1)
    assert p.phase is P.WAITING and c.back[1] is P.MOVING                 # 運搬車が戻るまで待ち、戻ったら歩き出す


@pytest.mark.parametrize("open_at,used,block,phase,kg", [
    (9.875, 0.375, 0.125, P.SELF_RETURN, 4.0),                            # 9.75 に着き、9.875 に開いて降ろす
    (11.0, 0.5, 0.25, P.SELF_TO_DEPOT, 0.0),                              # この tick のうちには開かない
    (9.0, 0.25, 0.0, P.SELF_RETURN, 4.0)])                                # 開いている
def test_a_cart_waits_for_the_depot_to_open(open_at, used, block, phase, kg):
    phys = _phys(box=2.0)
    w = _cart_world(phys, 1, _unit(0, 1.0, 2.0))
    depot.install(w, ROW)
    p, c = w.pickers[0], w.carts[0]
    p.pos, p.phase, p.home, c.kg, c.away = (2.0, 0.25), P.SELF_TO_DEPOT, (2.0, 1.0), 4.0, True
    w.tick_end, w.depot_run.open_at = 10.0, open_at
    assert handcart._trip(w, 0, phys, 0.5) == used
    assert (p.phase, w.delivered_kg, w.depot_run.picker_block_s) == (phase, kg, block)
    assert p.busy_s == (20.0 if kg else 0.0)                              # 2 箱 × 10 s


# ===== 要件 4・7: 追従の台と、巡回型の台 =====
def _follow_world(pos) -> World:
    w = _world(_picker(pos, _line(10.0, 20.0, 22.0), left=4.0))
    depot.install(w, ROW)
    assert w.robots[0].pos == w.field.depot == (10.0, 0.0)
    return w


@pytest.mark.parametrize("pos,attached", [((0.0, 0.0), False), ((8.0, 0.0), True)])
def test_a_following_robot_starts_from_the_depot(pos, attached):
    w = _follow_world(pos)                                                # 拠点は (10, 0)。相手は、10 m 先と 2 m 先
    get_policy("follow_f1").dispatch(w, _phys(), 0.0)
    r = w.robots[0]
    assert (r.mate, r.attached, r.phase) == (0, attached, R.TO_PICKUP)
    w.pickers[0].pos = (10.0, 20.0)
    r.attached = False
    agents.step_robot(w, 0, _phys(), 0.5)
    assert r.pos == (10.0, 0.25)                                          # 付くまでは、台の速さ（0.5 m/s × 0.5 s）


def test_a_crate_made_before_the_first_robot_comes():
    w = _follow_world((10.0, 20.0))
    p, r = w.pickers[0], w.robots[0]
    p.phase, p.crate_kg = P.WAITING, 10.0
    get_policy("follow_f1").dispatch(w, _phys(), 0.0)
    assert (r.attached, r.load_on_return, r.wait_return, p.phase) == (False, True, True, P.WAITING)   # 台が着いた時に載せる


def test_a_following_robot_stays_while_its_partner_moves_the_depot():
    w, phys = _follow_world((10.0, 20.0)), _phys()
    p, r = w.pickers[0], w.robots[0]
    pol = get_policy("follow_f1")
    pol.dispatch(w, phys, 0.0)
    r.pos, r.attached = (10.0, 18.0), True
    w.depot_run.home, w.depot_run.resume, p.phase, p.pos = (10.0, 20.0), P.PICKING, P.DEPOT_PUSH, (10.0, 5.0)
    assert agents.mate_spot(w, 0) == (10.0, 20.0) and not agents.by_mate(w, 0, phys)
    for _ in range(3):
        pol.dispatch(w, phys, 0.0)
        agents.step_robot(w, 0, phys, 0.5)
        assert r.pos == (10.0, 18.0) and not r.attached
    p.phase, p.pos = P.PICKING, (10.0, 20.0)                              # 戻って来た
    pol.dispatch(w, phys, 0.0)
    agents.step_robot(w, 0, phys, 0.5)
    assert r.pos == (10.0, 18.0) and r.attached


def test_round_robin_visits_the_place_the_pusher_left():
    w, phys = _world(_picker((10.0, 20.0), _line(10.0, 20.0), left=4.0),
                     _picker((14.0, 30.0), _line(14.0, 30.0), left=4.0)), _phys()
    depot.install(w, ROW)
    pol, r, p = get_policy("round_robin"), w.robots[0], w.pickers[0]
    pol.dispatch(w, phys, 0.0)
    assert r.serving == 0
    w.depot_run.home, p.phase, p.pos = (10.0, 20.0), P.DEPOT_PUSH, (4.0, 0.0)
    r.pos = (4.0, 1.0)                                                    # 押している人のそば: 訪ねた事にしない
    pol.dispatch(w, phys, 0.0)
    assert r.serving == 0
    agents.step_robot(w, 0, phys, 0.5)
    assert r.pos == (4.25, 1.0) or r.pos == (4.0, 1.25)                   # 元の場所の方へ 0.25 m
    r.pos = (10.0, 18.0)                                                  # 元の場所から 2 m: 訪ねた。次の人へ
    pol.dispatch(w, phys, 0.0)
    assert r.serving == 1


# ===== 要件 9: 担当の固定 × 手伝い =====
SNAKE = (*_line(2.0, 1.0, 3.0, 5.0), *_line(6.0, 5.0, 3.0, 1.0))          # 畝 0 を上り、畝 1 を下りる


def _static(help_on: bool, **kw) -> tuple[World, SimpleNamespace]:
    done = _picker((6.0, 1.0), _line(14.0, 9.0), i=0, **kw)               # 自分の担当を摘み終えた人
    return _world(_picker((2.0, 1.0), SNAKE, left=4.0), done), _phys(help_on=help_on)


def test_a_fixed_share_is_split_from_its_end():
    w, phys = _static(True)
    assert agents._act(w, 1, phys, 0.5) == 0.0
    q, h = w.pickers
    assert (q.seq, h.seq, h.phase) == (SNAKE[:3], SNAKE[:2:-1], P.MOVING)  # 24 kg を、歩き 0 s で半分ずつ
    assert (w.help_partner, [(e.helper, e.target, e.n) for e in w.help_log]) == ({0: 1, 1: 0}, [(1, 0, 3)])
    assert w.help_dir == {0: 1.0, 1: 1.0}                                 # 分け目の手前（畝 0）は上り。末尾からの畝 1 も上り
    assert early._dp(w, 1, h.pos) == 1.0 and early._dp(w, 0, q.pos) == 1.0


def test_a_fixed_share_without_help_ends_as_before():
    w, phys = _static(False)
    agents._act(w, 1, phys, 0.5)
    assert w.pickers[1].phase is P.DONE and w.help_log == [] and w.pickers[0].seq == SNAKE


def test_the_way_along_the_row_in_a_share_over_rows():
    assert [helping.row_way(SNAKE, i) for i in range(6)] == [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
    assert helping.row_way(_line(2.0, 5.0), 0) == 0.0                     # 1 房だけ: 分からない
    assert helping.row_way((*_line(2.0, 5.0, 5.0), *_line(6.0, 9.0)), 0) == 0.0   # 同じ y の房だけ
    w, _ = _static(True)
    w.help_dir, w.pickers[0].seq = {0: -1.0}, (*_line(2.0, 1.0, 3.0), *_line(6.0, 7.0))
    assert early._dp(w, 0, (2.0, 1.0)) == 1.0                             # 今の畝は上り（控えた −1 を使わない）
    w.pickers[0].i = 2
    assert early._dp(w, 0, (6.0, 7.0)) == -1.0                            # 1 房だけの畝: 控えた向き


def test_the_last_bunch_of_a_fixed_share_is_not_topped_up():
    for help_on in (False, True):
        w, phys = _world(_picker((2.0, 1.0), _line(2.0, 1.0), left=2.0, crate_kg=9.5)), _phys(help_on=help_on)
        while w.pickers[0].phase is P.PICKING:
            agents._act(w, 0, phys, 0.5)
        assert (w.pickers[0].phase, w.pickers[0].crate_kg, w.pickers[0].pick_left) == (P.WAITING, 10.0, 1.5)


# ===== 要件 10: 区域固定の配車 × 手伝い =====
def _zones(free: tuple[int, ...], help_on: bool = True, **kw) -> tuple[World, SimpleNamespace]:
    units = tuple(_unit(r, 1.0, 3.0, 5.0) for r in range(4))
    a = _picker((10.0, 1.0), units[1].bunches, i=2, **kw)                  # 組 0 の人。畝 2（組 1 の区域）のそばにいる
    b = _picker((14.0, 1.0), _line(14.0, 1.0, 3.0, 5.0), left=4.0)
    return _world(a, b, robots=2, groups=(0, 1), board=UnitBoard(
        units=units, taken=[r not in free for r in range(4)], owner=(0, 0, 1, 1))), _phys(help_on=help_on)


def test_a_zone_worker_takes_the_own_zone_first_then_the_others():
    w, phys = _zones(free=(0, 2))
    assert predict._next_unit(w, phys, 0, (10.0, 1.0), 0, set()) == (0, False, 0)
    assert predict._next_unit(w, phys, 0, (10.0, 1.0), 0, {0}) == (2, False, 1)     # 自分の区域が尽きたら、組 1 の畝 2。組も移る
    assert predict._next_unit(w, phys, 0, (10.0, 1.0), 0, {0, 2}) is None
    agents._act(w, 0, phys, 0.5)
    assert (w.pickers[0].seq, w.groups, w.board.taken) == (_line(2.0, 1.0, 3.0, 5.0), (0, 1), [True, True, False, True])
    w.pickers[0].i, w.pickers[0].phase = 2, P.PICKING
    assert agents._unit_left(w, 0, phys) and agents.more_to_pick(w, 0, phys) and not agents._row_done(w, 0, phys)
    agents._act(w, 0, phys, 0.5)
    assert (w.pickers[0].seq[0].x, w.groups) == (10.0, (1, 1))


@pytest.mark.parametrize("help_on,out", [(False, False), (True, True)])
def test_no_help_or_the_last_crate_already_out_stays_in_the_zone(help_on, out):
    w, phys = _zones(free=(2,), help_on=help_on, last_box_out=out)
    assert agents._row_done(w, 0, phys) and predict._next_unit(w, phys, 0, (10.0, 1.0), 0, set()) is None
    agents._act(w, 0, phys, 0.5)
    assert (w.pickers[0].phase, w.groups, w.board.taken[2]) == (P.DONE, (0, 1), False)


def test_helping_someone_in_another_zone_moves_the_group():
    w, phys = _zones(free=())
    agents._act(w, 0, phys, 0.5)
    assert (w.pickers[0].phase, w.groups, len(w.help_log)) == (P.MOVING, (1, 1), 1)


# ===== 要件 11: 人が畝より多い =====
@pytest.mark.parametrize("help_on", [False, True])
def test_people_without_a_row(help_on):
    cond, phys = f27.setup(f27.Job("t", f27.GATE, training="open", n=8, help=help_on))
    w = runner.build_world(cond, phys, u=0.1, seed=1, harvest_mode="adjacent")
    p = w.pickers[7]
    assert p.seq == () and p.phase is (P.MOVING if help_on else P.DONE)    # 畝は 7 本
    agents.step_picker(w, 7, phys, 0.0, 0.5)
    assert p.phase is (P.MOVING if help_on else P.DONE) and bool(p.seq) == help_on == bool(w.help_log)


@pytest.mark.parametrize("help_on", [False, True])
def test_a_crew_without_a_place(help_on):
    phys = _phys(help_on=help_on, box=2.0)
    w = _cart_world(phys, 2, _unit(0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, kg=1.0))
    c, p = w.carts[1], w.pickers[1]
    assert (c.lines, c.final, p.phase) == ([], not help_on, P.PICKING if help_on else P.DONE)
    agents.step_picker(w, 1, phys, 0.0, 0.5)
    if help_on:   # 取られていない 5 kg のうち (5 − 0.125 × 歩く 8 s) ÷ 2 = 2 kg を、末尾から
        assert (c.lines, p.phase, w.carts[0].lines) == ([_line(2.0, 6.0, 5.0, kg=1.0)], P.MOVING,
                                                        [_line(2.0, 1.0, 2.0, 3.0, 4.0, kg=1.0)])
        assert (c.partner, w.carts[0].partner, len(w.help_log)) == (0, 1, 1)
    else:
        assert p.phase is P.DONE and w.help_log == []


# ===== 止めたままの組 =====
def test_what_is_still_refused():
    w = _follow_world((0.0, 0.0))
    for name in policy._POLICIES:
        if name != "haul":
            depot.check_policy(w, get_policy(name))
    with pytest.raises(ValueError, match="haul"):
        depot.check_policy(w, get_policy("haul"))
    with pytest.raises(ValueError, match="記録"):
        depot.check_policy(w, get_policy(f27.GATE), recording=True)
    cond, phys = f27.setup(f27.Job("t", f27.GATE, depot="row"))
    with pytest.raises(ValueError, match="記録"):
        runner.record_condition(cond, phys, get_policy(f27.GATE), 0.5, 10.0, u=0.1, seed=0)
    cond, phys = f27.setup(f27.Job("t", f27.GATE, depot="row", line="aisle", aisle=True, traffic=True))
    with pytest.raises(ValueError, match="横断用の通路"):                  # 混雑 × 拠点の移動は F25-1 で使える。中間通路は F25-2
        runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")


# ===== 通しで動かす（台本の 1 本と同じ見張り） =====
@pytest.mark.parametrize("job", [
    f27.Job("t", f27.F1, depot="row", help=True),
    f27.Job("t", f27.SELF, depot="sub", cap=2, help=True, training="open"),
    f27.Job("t", f27.CART, depot="row", team=2, help=True),
    f27.Job("t", f27.F1, mode="zone", help=True, traffic=True),
    f27.Job("t", "zone_predictive_adaptive", help=True, traffic=True),
    f27.Job("t", f27.GATE, depot="row", kind="robot"),
    f27.Job("t", f27.CART, depot="row", line="aisle", aisle=True, team=1),
    f27.Job("t", f27.CART, team=1, help=True, training="open", n=8),
], ids=["f1", "self2", "cart2", "zone_f1", "zone_policy", "blocks", "aisle_cart", "many_cart"])
def test_small_fields_run_to_the_end_with_nothing_impossible(job):
    row = f27.run_job(job)
    assert (row["n_bad"], row["n_hard"], row["stalled"], row["timeout"]) == (0, 0, 0, 0), row["bad_first"]
    assert (row["depot_moves"] > 0) == (job.depot != "") and (row["n_help"] > 0) == job.help
    assert row["n_no_pick"] == 0


def test_the_script_makes_158_trials():
    assert [len(f27.jobs_of(name)) for name in f27.PARTS] == [64, 82, 12]
    assert len(f27.carriers()) == 16
    assert all(dataclasses.replace(j, dt=0.5) != j for j in f27.dt())
