"""cea18（手押し運搬車）: 設定と掃引、場所のまとめ方、房の取り方、組の動き（満杯・往復・待ち・終わり）、終盤の手伝い、
使えない組み合わせ、記録と集計、動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/18-handcart/plan.md。期待値は計画書 §6.12 の手計算。
"""
from __future__ import annotations

import math
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from run_cea18_handcart import CartCell, CartRun, Level, cells_of, sweeps
from src.analysis.kappa import aggregate
from src.config.loader import load_report, load_setup, load_training_specs, load_yaml, setup_path
from src.config.schema import Cea18Setup, HandcartParams, HandcartReportSpec, HelpReportSpec
from src.domain import geometry
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, tree_setup
from src.experiment.records import check_columns
from src.sim_rt import engine, handcart, helping, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import Handcart, SelfTransport, get_policy
from src.sim_rt.state import CartRT, HelpEvent, P, PickerRT, RobotRT, UnitBoard, World

EXP = "cea18_handcart"
EXP12 = "cea12_help_harvest"
BASE = ["overhead", "vsp"]


# ===== 設定と掃引 =====
def test_setup_is_the_cea12_base_with_six_pickers_and_the_handcart_levels():
    s, s12 = load_setup(EXP), load_setup(EXP12)
    assert isinstance(s, Cea18Setup)
    assert [(c.name, c.width, c.length, c.pickers) for c in s.conditions] == [
        ("S1", 60.0, 40.0, 6), ("M3", 100.0, 100.0, 6)]
    assert [(c.name, c.width, c.length) for c in s.conditions] == [
        (c.name, c.width, c.length) for c in s12.conditions]
    assert s.robot == s12.robot and s.dispatch == s12.dispatch and s.breaks == s12.breaks and s.rt == s12.rt
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.trainings) == (
        s12.u_levels, s12.harvest_modes, s12.robot_speed_levels, BASE)
    assert s.picker.help == replace_help(s12)
    assert s.picker.model_dump(exclude={"help", "handcart"}) == s12.picker.model_dump(exclude={"help", "handcart"})
    assert s.picker.handcart == HandcartParams(swap_time=10.0, push_speed_mean=0.79)
    assert (s.crate.capacity, s.kappa.levels, s.kappa.robots) == (20.0, [1], [])
    assert s.methods == ["handcart", "self_transport", "predictive_adaptive_reject"]
    sw = s.handcart_sweep
    assert [(x.name, x.crate_kg, x.harvest_rate, x.crates) for x in sw.loads] == [
        ("cart_20kg_x2", 20.0, 3.5, 2), ("cart_20kg_x4", 20.0, 3.5, 4), ("cart_10kg_x5", 10.0, 7.0, 5)]
    assert (sw.team_sizes, sw.push_speed_cvs) == ([1, 2, 3], [0.0, 0.23])
    assert [(x.name, x.method, x.crate_kg, x.harvest_rate, x.robots) for x in sw.compare] == [
        ("self_20kg", "self_transport", 20.0, 3.5, [1]), ("self_10kg", "self_transport", 10.0, 7.0, [1]),
        ("robot_20kg", "predictive_adaptive_reject", 20.0, 3.5, [1, 2, 3])]


def replace_help(s12):
    """cea12 の手伝いの値で、入りにしたもの。"""
    return s12.picker.help.model_copy(update={"enabled": True})


def test_trainings_are_the_cea12_base_files():
    a, b = load_training_specs(EXP), load_training_specs(EXP12)
    assert sorted(a) == BASE and all(a[k] == b[k] for k in BASE)


def test_sweeps_give_184_trials():
    """手押し運搬車 3 × 3 × 2 = 18 掃引、比べる相手 3 掃引。試行は 区画 2 × 仕立て 2 × 台数 × 反復 2。"""
    s = load_setup(EXP)
    got = sweeps(s)
    assert len(got) == 21
    per = len(s.conditions) * len(s.trainings) * s.rt.n_reps
    assert per == 8
    assert sum(per * len(x.kappa.robots) for lv, x in got if lv.kind == "handcart") == 144
    assert sum(per * len(x.kappa.robots) for lv, x in got if lv.kind == "compare") == 40
    assert len({lv for lv, _x in got}) == 21


def test_a_handcart_sweep_switches_only_its_values():
    s = load_setup(EXP)
    lv, x = sweeps(s)[-4]                                   # 手押し運搬車の最後: 10 kg × 5 箱・3 人・個人差 0.23
    assert lv == Level("cart_10kg_x5", "handcart", 10.0, 3, 5, 0.23)
    assert x.picker.handcart == HandcartParams(enabled=True, team_size=3, crates=5, swap_time=10.0,
                                               push_speed_mean=0.79, push_speed_cv=0.23)
    assert (x.crate.capacity, x.picker.harvest_rate, x.methods, x.kappa.robots) == (10.0, 7.0, ["handcart"], [1])
    assert x.model_dump(exclude={"picker", "crate", "methods", "kappa"}) == s.model_dump(
        exclude={"picker", "crate", "methods", "kappa"})
    assert x.picker.model_dump(exclude={"handcart", "harvest_rate"}) == s.picker.model_dump(
        exclude={"handcart", "harvest_rate"})


def test_a_compare_sweep_runs_without_the_handcart():
    s = load_setup(EXP)
    lv, x = sweeps(s)[-1]
    assert lv == Level("robot_20kg", "compare", 20.0, 0, 0, 0.0)
    assert not x.picker.handcart.enabled and x.picker.help.enabled
    assert (x.methods, x.kappa.robots, x.kappa.levels) == (["predictive_adaptive_reject"], [1, 2, 3], [1])
    lv, x = sweeps(s)[-2]
    assert (lv.level, x.crate.capacity, x.picker.harvest_rate, x.methods) == ("self_10kg", 10.0, 7.0, ["self_transport"])


@pytest.mark.parametrize("change,word", [
    (lambda d: d["picker"]["handcart"].update(enabled=True), "picker.handcart.enabled"),
    (lambda d: d["kappa"].update(robots=[1]), "kappa.robots"),
    (lambda d: d["kappa"].update(levels=[1, 5]), "kappa.levels"),
    (lambda d: d["handcart_sweep"].update(team_sizes=[4]), "組の人数"),
    (lambda d: d["conditions"][0].update(pickers=5), "組の人数"),
    (lambda d: d["handcart_sweep"]["loads"][2].update(harvest_rate=3.5), "kg/h"),
    (lambda d: d["handcart_sweep"]["compare"][0].update(method="handcart"), "method"),
    (lambda d: d["handcart_sweep"]["compare"][0].update(name="cart_20kg_x2"), "重複"),
    (lambda d: d.update(methods=["self_transport", "predictive_adaptive_reject"]), "handcart"),
    (lambda d: d["handcart_sweep"].update(push_speed_cvs=[0.0, 0.0]), "重複"),
])
def test_setup_values_are_checked(change, word):
    d = load_yaml(setup_path(EXP))
    change(d)
    with pytest.raises(ValueError, match=word):
        Cea18Setup(**d)


def test_report_columns_cover_cea12_and_add_the_level_and_handcart_columns():
    rep, ref = load_report(EXP, HandcartReportSpec).columns, load_report(EXP12, HelpReportSpec).columns
    head = ["level", "kind", "crate_kg", "team_size", "cart_crates_cap", "push_speed_cv"]
    assert rep.runs == head + ref.runs[2:] + [
        "cart_trips", "cart_crates", "cart_trip_wait_s", "cart_sync_wait_s", "cart_gap_max_m"]
    assert rep.cells == head + ref.cells[2:] + [
        "cart_trips", "cart_crates_per_trip", "cart_trip_wait_min", "cart_sync_wait_min", "cart_gap_max_m"]
    check_columns({"runs": (rep.runs, CartRun), "cells": (rep.cells, CartCell)})


# ===== 場所のまとめ方・房の取り方（計画 §6.12.1） =====
def _unit(key: tuple[int, int], bunches: tuple[Bunch, ...]) -> HarvestUnit:
    return HarvestUnit(key, bunches, (bunches[0].x, bunches[0].y), (bunches[-1].x, bunches[-1].y))


def _line(x: float, n: int) -> tuple[Bunch, ...]:
    """x の線の上に、1 kg の房が y = 1 … n。"""
    return tuple(Bunch(x, float(y), 1.0) for y in range(1, n + 1))


def test_alleys_pair_the_two_faces_that_look_at_each_other():
    """垣根 3 畝（面 6 つ）→ 場所 4 つ: 左端の 1 面、向き合う 2 面が 2 組、右端の 1 面。棚 3 畝 → 場所 3 つ。"""
    vsp = [SimpleNamespace(key=(r, f)) for r in range(3) for f in (0, 1)]
    assert handcart.alleys(vsp) == ((0,), (1, 2), (3, 4), (5,))
    assert handcart.alleys([SimpleNamespace(key=(r, 0)) for r in range(3)]) == ((0,), (1,), (2,))


def _cart(members: tuple[int, ...], *lines: tuple[Bunch, ...], reach: float = 0.0) -> CartRT:
    c = CartRT(k=0, members=members, cap_kg=100.0, speed=1.0, reach_m=reach)
    handcart._enter(c, list(lines))
    return c


def test_three_people_take_from_the_side_that_is_behind():
    """片側を続ける長さ 0（房 1 つごとに、遅れている列を取る）。"""
    a, b = _line(2.0, 3), _line(4.0, 3)
    c = _cart((0, 1, 2), a, b)
    assert c.side == {0: 0, 1: 1} and (c.y0, c.n_places) == (1.0, 1)
    got = [handcart._take(c, pid) for pid in (0, 1, 2, 0, 1, 2, 0)]
    assert got == [a[0], b[0], a[1], b[1], b[2], a[2], None]


def test_a_fast_person_crosses_to_the_side_that_is_behind():
    a, b = _line(2.0, 3), _line(4.0, 3)
    c = _cart((0, 1), a, b)
    assert [handcart._take(c, 0) for _ in range(3)] == [a[0], b[0], b[1]]   # 同じ進み具合なら、今いる側
    assert c.side[0] == 1 and c.nxt == [1, 2]


def test_one_person_keeps_a_side_until_it_is_more_than_the_reach_ahead():
    """片側を続ける長さ 2 m。1 人が、a を 3 個（次の a4 は、b1 より 3 m 先 → 渡る）、b を 6 個（a4 より 2 m 先までで、
    列が尽きる）、a の残り 3 個。渡るのは 2 回（計画 §6.12.1）。"""
    a, b = _line(2.0, 6), _line(4.0, 6)
    c = _cart((0,), a, b, reach=2.0)
    assert [handcart._take(c, 0) for _ in range(13)] == [*a[:3], *b, *a[3:], None]


def test_two_people_keep_their_sides_and_the_one_ahead_helps_the_other_side():
    """片側を続ける長さ 2 m。作業者 0 だけが進むと、a2・a3・a4 までは自分の側（a5 は、b2 より 3 m 先 → 渡る）。
    渡った先の b2 を取り、作業者 1 は自分の側の b3 を取る（計画 §6.12.1）。"""
    a, b = _line(2.0, 6), _line(4.0, 6)
    c = _cart((0, 1), a, b, reach=2.0)
    got = [handcart._take(c, pid) for pid in (0, 1, 0, 0, 0, 0, 1)]
    assert got == [a[0], b[0], a[1], a[2], a[3], b[1], b[2]]
    assert c.side == {0: 1, 1: 1} and c.nxt == [4, 3]


def test_one_line_is_shared_in_order():
    a = _line(2.0, 3)
    c = _cart((0, 1), a)
    assert c.side == {0: 0}
    assert [handcart._take(c, pid) for pid in (0, 1, 1, 0)] == [a[0], a[1], a[2], None]


# ===== 手組みの世界（棚の下を横切れる圃場。道のり = |dx| + |dy|。値は 2 進数でちょうど表せる。計画 §6.12.2） =====
LP = geometry.LanePitch(4.0, "open")


def _hp(team: int, crates: int, *, help_on: bool = False):
    """歩く・押す 1 m/s、摘む 0.125 kg/s（1 kg の房は 8 s）、箱 2 kg、拠点で 1 箱 10 s。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=1),
        picker=SimpleNamespace(harvest_rate=4.5, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=10.0, drop_time=10.0,
                               help=SimpleNamespace(enabled=help_on, min_share_kg=0.5, min_share_vines=1.0,
                                                    min_pick_to_walk=1.0),
                               handcart=SimpleNamespace(enabled=True, team_size=team, crates=crates, swap_time=10.0,
                                                        push_speed_mean=1.0, push_speed_cv=0.0)),
        crate=SimpleNamespace(capacity=2.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _hand_world(phys, n: int, *units: HarvestUnit, speeds: list[float] | None = None) -> World:
    """拠点 (0, 0) に n 人。units を台帳に積み、運搬車と組を入れる。"""
    pickers = tuple(PickerRT(pos=(0.0, 0.0), seq=(), rate_kg_s=0.125) for _ in range(n))
    w = World(field=Field(8.0, 40.0), box_kg=2.0, pickers=pickers, robots=(RobotRT(pos=(0.0, 0.0)),),
              lane_pitch=LP, board=UnitBoard(units=units, taken=[False] * len(units)), walk_s_per_kg=1.0,
              vine_kg=2.0)
    handcart.install(w, phys, speeds or [1.0] * handcart.n_carts(n, phys))
    return w


def _steps(w: World, phys, n: int, t0: float = 0.0) -> Clock:
    """時刻 t0 から n tick 進める。"""
    c, pol = Clock(dt=0.5, t=t0), Handcart()
    for _ in range(n):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


def _times(p: PickerRT) -> tuple[float, ...]:
    return tuple(p.phase_s[k] for k in (P.MOVING, P.PICKING, P.WAITING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.DONE))


def test_two_people_fill_the_cart_one_pushes_and_the_other_waits():
    """2 人・箱 2 個（4 kg）。向き合う 2 面に 1 kg の房が 3 個ずつ。21.5 s に満杯になり、作業者 0 が拠点へ往復する
    （行き 5 s・積み降ろし 20 s・帰り 5 s）。作業者 1 は 30 s 待つ。61.0 s に摘み終え、残り 2 kg を作業者 0 が
    拠点へ運んで 76.0 s に終わる。"""
    phys = _hp(2, 2)
    w = _hand_world(phys, 2, _unit((0, 1), _line(2.0, 3)), _unit((1, 0), _line(4.0, 3)))
    c = w.carts[0]
    assert (w.alleys, w.cart_index, c.members, c.cap_kg, w.board.taken) == (((0, 1),), (0, 0), (0, 1), 4.0, [True, True])
    _steps(w, phys, 43)                                                  # 21.5 s
    p0, p1 = w.pickers
    assert (c.kg, c.away, c.n_trips, p1.phase, p0.pos, p0.pick_left, p1.pick_left) == (
        4.0, True, 1, P.WAITING, (2.0, 3.0), 0.9375, 0.0625)
    _steps(w, phys, 60, 21.5)                                            # 51.5 s: 戻った
    assert (c.kg, c.away, c.n_crates, w.delivered_kg, p0.pos, p0.phase, p1.phase) == (
        0.0, False, 2, 4.0, (2.0, 3.0), P.PICKING, P.PICKING)
    clock = _steps(w, phys, 50, 51.5)                                    # 76.5 s
    assert engine.done(w) and clock.t == 76.5
    assert _times(p0) == pytest.approx((5.0, 24.0, 2.0, 10.0, 35.0, 0.5), abs=1e-9)
    assert _times(p1) == pytest.approx((7.0, 24.0, 30.0, 0.0, 0.0, 15.5), abs=1e-9)
    assert (p0.waits, p1.waits) == ([2.0], [30.0])
    assert (p0.crates, p1.crates, p0.carried_kg, p1.carried_kg, p0.crate_kg, p1.crate_kg) == (3, 0, 3.0, 3.0, 0.0, 0.0)
    assert (p0.travel_m, p0.carry_m, p0.return_m, p0.self_kg, p0.self_kg_m, p1.travel_m) == (
        20.0, 10.0, 5.0, 6.0, 30.0, 7.0)
    assert (c.n_trips, c.n_crates, c.n_places, c.trip_wait_s, c.sync_wait_s, c.gap_max_m, c.final) == (
        2, 3, 1, 30.0, 2.0, 3.0, True)
    m = metrics(w, clock, ())
    assert (m.delivered_kg, m.total_crates, m.n_self, m.cart_trips, m.cart_crates) == (6.0, 3, 3, 2, 3)
    assert (m.cart_trip_wait_s, m.cart_sync_wait_s, m.cart_gap_max_m, m.self_kg) == (30.0, 2.0, 3.0, 6.0)
    assert m.wait_s == pytest.approx(32.0, abs=1e-9)


def test_one_person_goes_and_comes_back_alone_and_the_time_is_the_sum():
    """1 人・箱 1 個（2 kg）。左の面に 3 個、右の面に 2 個。歩く 9 s + 摘む 40 s + 往復 20 s + 18 s + 最後の片道 15 s
    = 102 s（計画 §6.12.3）。"""
    phys = _hp(1, 1)
    w = _hand_world(phys, 1, _unit((0, 1), _line(2.0, 3)), _unit((1, 0), _line(4.0, 2)))
    clock = _steps(w, phys, 205)                                         # 102.5 s
    (p,), c = w.pickers, w.carts[0]
    assert engine.done(w)
    assert _times(p) == pytest.approx((9.0, 40.0, 0.0, 14.0, 39.0, 0.5), abs=1e-9)
    assert (p.pos, p.crates, w.delivered_kg, c.n_trips, c.n_crates, c.trip_wait_s, c.sync_wait_s) == (
        (0.0, 0.0), 3, 5.0, 3, 3, 0.0, 0.0)
    assert (p.travel_m, p.carry_m, p.return_m) == (32.0, 14.0, 9.0)
    assert clock.t == 102.5


def _until_done(w: World, phys) -> Clock:
    """終わるまで進める（上限 400 tick）。"""
    c, pol = Clock(dt=0.5), Handcart()
    while not engine.done(w) and c.t < 200.0:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


def test_the_pusher_with_no_bunch_left_still_takes_the_full_cart():
    """2 人・箱 1 個（2 kg）。1 畝に、1 kg の房（y = 1）と 3 kg の房（y = 2.25）。作業者 0 は 11 s に摘み終えて、取る房が
    無く待つ。12.25 s に作業者 1 が満杯にし、待っていた作業者 0 が往復する（行き 3 s・積み降ろし 10 s・帰り 3 s）。
    44.25 s に、また満杯になり（房もちょうど終わる）、同じ往復をして 60.25 s に戻る。運搬車は空なので、最後の往復は
    無く、その場で終わる。作業者 0 の待ちは、1.25 s・16 s と、終わる tick の残り 0.25 s（計画 §6.11.3 の B）。"""
    phys = _hp(2, 1)
    w = _hand_world(phys, 2, _unit((0, 0), (Bunch(2.0, 1.0, 1.0), Bunch(2.0, 2.25, 3.0))))
    clock = _until_done(w, phys)
    c, (p0, p1) = w.carts[0], w.pickers
    assert engine.done(w) and clock.t == 60.5
    assert _times(p0) == pytest.approx((3.0, 8.0, 17.5, 6.0, 26.0, 0.0), abs=1e-9)
    assert _times(p1) == pytest.approx((4.25, 24.0, 32.0, 0.0, 0.0, 0.25), abs=1e-9)
    assert p0.waits == pytest.approx([1.25, 16.0, 0.25], abs=1e-9) and p1.waits == pytest.approx([16.0, 16.0], abs=1e-9)
    assert (c.n_trips, c.n_crates, c.final, c.away, w.delivered_kg, p0.pos, p0.crates) == (
        2, 2, True, False, 4.0, (2.0, 1.0), 2)
    assert (c.trip_wait_s, c.sync_wait_s) == pytest.approx((32.0, 17.5), abs=1e-9)


def test_a_place_with_fewer_bunches_than_people_leaves_the_rest_waiting():
    """2 人・箱 2 個。畝 2 つに、1 kg の房が 1 個ずつ（x = 2 と 6、y = 1）。房は作業者 0 が取り、作業者 1 は拠点で
    待ったまま（初めの場所でも、移った先でも）。作業者 0 は 3 s 歩いて 11 s まで摘み、4 m 歩いて 15〜23 s に摘む。
    残り 2 kg を拠点へ運ぶ（7 s）・降ろす（1 箱 10 s）で、40.0 s に終わる。作業者 1 の待ちは 23 s。"""
    phys = _hp(2, 2)
    w = _hand_world(phys, 2, _unit((0, 0), (Bunch(2.0, 1.0, 1.0),)), _unit((1, 0), (Bunch(6.0, 1.0, 1.0),)))
    assert w.carts[0].idle == {1} and w.pickers[1].phase is P.WAITING
    clock = _until_done(w, phys)
    c, (p0, p1) = w.carts[0], w.pickers
    assert engine.done(w) and clock.t == 40.5
    assert _times(p0) == pytest.approx((7.0, 16.0, 0.0, 7.0, 10.0, 0.5), abs=1e-9)
    assert _times(p1) == pytest.approx((0.0, 0.0, 23.0, 0.0, 0.0, 17.5), abs=1e-9)
    assert (p0.waits, p1.waits, p1.pos, p1.travel_m) == ([], [23.0], (0.0, 0.0), 0.0)
    assert (c.n_trips, c.n_crates, c.n_places, c.trip_wait_s, c.sync_wait_s, w.delivered_kg) == (1, 1, 2, 0.0, 23.0, 2.0)


def test_the_team_moves_to_the_nearest_free_place_with_the_cart():
    """2 人・箱が満杯にならない量。場所 0（x = 2 の 1 面・2 個）を摘み終えると、押す人の場所 (2, 1) からいちばん近い
    場所 1（x = 6。房は y = 5・2 の順）へ、近い端（y = 2 の側。道のり 5 m。y = 5 の側は 8 m）から入る。"""
    phys = _hp(2, 50)
    far = (Bunch(6.0, 5.0, 1.0), Bunch(6.0, 2.0, 1.0))
    w = _hand_world(phys, 2, _unit((0, 0), _line(2.0, 2)), _unit((1, 0), far))
    c = w.carts[0]
    assert w.alleys == ((0,), (1,)) and w.board.taken == [True, False]
    _steps(w, phys, 24)                                                  # 12.0 s: 作業者 1 が y = 2 を摘み終えた（4 s 歩き + 8 s）
    assert c.n_places == 1 and w.pickers[0].phase is P.WAITING           # 作業者 0 は 11.0 s から、組がそろうのを待つ
    _steps(w, phys, 1, 12.0)                                             # 12.5 s
    assert (c.n_places, w.board.taken, c.y0) == (2, [True, True], 2.0)
    assert c.lines == [tuple(reversed(far))]
    assert [p.seq for p in w.pickers] == [(Bunch(6.0, 2.0, 1.0),), (Bunch(6.0, 5.0, 1.0),)]
    assert [p.phase for p in w.pickers] == [P.MOVING, P.MOVING]
    assert w.pickers[0].waits == [1.0] and c.sync_wait_s == 1.0          # 11.0 → 12.0 s


def test_a_team_with_no_place_left_takes_the_tail_of_the_team_with_the_most_left():
    """12 の手計算と同じ形: 相手の残り 17 kg・進む速さ 1/9 kg/s どうし・歩き 23 m → 取り分の目安 7.22 kg → 7 房。"""
    phys = _hp(1, 50, help_on=True)
    row = _line(2.0, 20)
    w = _hand_world(phys, 2, _unit((0, 0), (Bunch(6.0, 1.0, 2.0),)), _unit((1, 0), row))
    owner, helper = w.carts                                              # 運搬車 0 が、拠点に近い畝（x = 2）を取っている
    assert owner.lines == [row] and helper.lines == [(Bunch(6.0, 1.0, 2.0),)]
    w.pickers[1].pos = (6.0, 1.0)                                        # 手伝う組は、自分の房の所にいる
    owner.nxt, helper.nxt = [3], [1]                                     # 相手は y = 1 … 3 を取った。残りは y = 4 … 20
    w.tick_end = 16.5
    lines = handcart._help(w, helper, phys)
    assert lines == [tuple(reversed(row[13:]))] and owner.lines == [row[:13]]
    assert w.help_log == [HelpEvent(t_end=16.5, helper=1, target=0, n=7, kg=7.0, walk_m=23.0, from_owner=True)]
    assert (helper.partner, owner.partner) == (0, 1)
    assert handcart._meet_s(w, 0, phys) == math.inf                       # 手伝う組は、まだ新しい列に入っていない
    handcart._enter(helper, lines)
    assert handcart._meet_s(w, 0, phys) == pytest.approx(63.0, abs=1e-9)  # 7 kg ÷ (1/9 kg/s)
    assert handcart._meet_s(w, 1, phys) == pytest.approx(90.0, abs=1e-9)  # 相手の取られていない 10 kg ÷ (1/9 kg/s)
    left = [b for l in helper.lines for b in l] + [b for l in owner.lines for b in l]
    assert sorted(left, key=lambda b: b.y) == list(row)                  # 房は、2 つの組のどちらか一方にだけある


def test_help_end_to_end_ends_both_teams_and_carries_everything():
    phys = _hp(1, 50, help_on=True)
    w = _hand_world(phys, 2, _unit((0, 0), (Bunch(6.0, 1.0, 2.0),)), _unit((1, 0), _line(2.0, 20)))
    clock = _steps(w, phys, 600)
    assert engine.done(w) and len(w.help_log) >= 1 and w.help_log[0].helper == 1
    assert w.delivered_kg == pytest.approx(22.0, abs=1e-9)
    assert sum(p.carried_kg for p in w.pickers) == pytest.approx(22.0, abs=1e-9)
    assert all(sum(p.phase_s.values()) == pytest.approx(clock.t, abs=1e-9) for p in w.pickers)


# ===== 使えない組み合わせ =====
def test_guards():
    phys = _hp(2, 2)
    w = _hand_world(phys, 2, _unit((0, 0), _line(2.0, 3)))
    handcart.check(w, phys, Handcart())
    with pytest.raises(ValueError, match="handcart だけ"):
        handcart.check(w, phys, SelfTransport())
    with pytest.raises(ValueError, match="記録"):
        handcart.check(w, phys, Handcart(), recording=True)
    with pytest.raises(ValueError, match="固定休憩"):
        handcart.check(w, SimpleNamespace(picker=phys.picker, breaks=SimpleNamespace(enabled=True)), Handcart())
    handcart.check(replace(w, depot_run=object()), phys, Handcart())     # cea15 F27: 拠点を動かす置き方と、一緒に使える
    with pytest.raises(ValueError, match="cart_jam"):                    # cea15 F26-1: 混雑の世界は、build_world が状態を入れる
        handcart.check(replace(w, traffic=SimpleNamespace(carts=None)), phys, Handcart())
    off = SimpleNamespace(picker=SimpleNamespace(handcart=SimpleNamespace(enabled=False)))
    handcart.check(w, off, SelfTransport())
    with pytest.raises(ValueError, match="picker.handcart.enabled"):
        handcart.check(w, off, Handcart())
    with pytest.raises(ValueError, match="割り切れない"):
        handcart.n_carts(3, phys)
    w2 = _hand_world(_hp(1, 2), 2, _unit((0, 0), _line(2.0, 3)))          # cea15 F27: 場所を取れない組は、手伝いなしなら、終わっている
    assert w2.carts[1].final and w2.pickers[1].phase is P.DONE
    with pytest.raises(ValueError, match="adjacent"):
        handcart.install(replace(w, board=None), phys, [1.0])
    assert not handcart.enabled(SimpleNamespace(picker=SimpleNamespace()))
    assert isinstance(get_policy("handcart"), Handcart)


# ===== 記録と集計 =====
def test_cell_aggregate_of_the_handcart_columns():
    def run(rep: int, **kw) -> KappaRun:
        base = {f.name: 0 for f in fields(Metrics)}
        base.update(total_crates=1, makespan_s=3600.0, **kw)
        return KappaRun(KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, "handcart", 1, 6, 1), rep, rep,
                        KappaTheory(0.0, 0.0, 0.0), Metrics(**base))
    (agg,) = aggregate([run(0, cart_trips=2, cart_crates=8, cart_trip_wait_s=600.0, cart_sync_wait_s=60.0,
                            cart_gap_max_m=3.0),
                        run(1, cart_trips=4, cart_crates=8, cart_trip_wait_s=1200.0, cart_sync_wait_s=180.0,
                            cart_gap_max_m=5.0)])
    assert (agg.cart_trips, agg.cart_crates_per_trip, agg.cart_trip_wait_min, agg.cart_sync_wait_min,
            agg.cart_gap_max_m) == (3.0, 3.0, 15.0, 2.0, 5.0)
    (zero,) = aggregate([run(0)])
    assert (zero.cart_trips, zero.cart_crates_per_trip, zero.cart_gap_max_m) == (0.0, 0.0, 0.0)


def test_cells_of_does_not_mix_levels():
    def run(lv: Level, rep: int) -> CartRun:
        base = {f.name: 0 for f in fields(Metrics)}
        base.update(total_crates=1, makespan_s=3600.0 * (lv.team_size + 1))
        return CartRun(lv, KappaRun(KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, "handcart", 1, 6, 1), rep, rep,
                                    KappaTheory(0.0, 0.0, 0.0), Metrics(**base)))
    a, b = Level("x", "handcart", 20.0, 1, 2, 0.0), Level("x", "handcart", 20.0, 2, 2, 0.0)
    cells = cells_of([run(a, 0), run(a, 1), run(b, 0), run(b, 1)])
    assert [(c.lv, c.agg.n_reps, c.agg.makespan_h) for c in cells] == [(a, 2, 2.0), (b, 2, 3.0)]


# ===== 動かして確かめる（計画 §6.13） =====
def _phys(load: str, team: int, cv: float = 0.0, u: float = 0.1):
    s = load_setup(EXP)
    lv, x = next((lv, x) for lv, x in sweeps(s)
                 if (lv.level, lv.team_size, lv.push_speed_cv) == (load, team, cv))
    return tree_setup(x, "adjacent", s.base_speed, u, 1)


def _cond(training: str, width: float, length: float, n: int) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=1,
                     training=load_training_specs(EXP)[training])


def _run(training: str, phys, dt: float, *, width: float = 30.0, length: float = 40.0, n: int = 6, seed: int = 0,
         u: float = 0.1, probe=None):
    w = runner.build_world(_cond(training, width, length, n), phys, u=u, seed=seed, harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy("handcart")
    helping.check(w, phys, pol)
    handcart.check(w, phys, pol)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        before = [(k.kg, k.away) for k in w.carts]
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w, c.t, before)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# 小さな圃場（30 × 40 m）の総量 [kg] と、本番の区画の総量（cea12 の計画 §6.12.4 の手計算と同じ値）
_SMALL = {"overhead": 1747.2, "vsp": 1521.0}
_REAL = {"S1": (60.0, 40.0, {"overhead": 3744.0, "vsp": 3042.0}),
         "M3": (100.0, 100.0, {"overhead": 15840.0, "vsp": 12870.0})}
_LOADS = [("cart_20kg_x2", 40.0, 20.0), ("cart_20kg_x4", 80.0, 20.0), ("cart_10kg_x5", 50.0, 10.0)]


def test_push_speeds_are_drawn_per_cart_from_the_seed():
    """個人差 0 なら全員 0.79 m/s。0.23 なら、種 + 1,000,000 の対数正規（平均 0.79・変動係数 0.23）から、運搬車の数だけ引く。"""
    cond = _cond("overhead", 30.0, 40.0, 6)
    w0 = runner.build_world(cond, _phys("cart_20kg_x2", 2), u=0.1, seed=3, harvest_mode="adjacent")
    assert [c.speed for c in w0.carts] == [0.79] * 3 and [c.members for c in w0.carts] == [(0, 1), (2, 3), (4, 5)]
    assert [c.reach_m for c in w0.carts] == [3.0] * 3                    # 片側を続ける長さ = 棚の株間
    w1 = runner.build_world(cond, _phys("cart_20kg_x2", 2, 0.23), u=0.1, seed=3, harvest_mode="adjacent")
    assert [c.speed for c in w1.carts] == runner._lognormal_rates(3, 0.79, 0.23, 3 + 1_000_000)
    assert len(set(c.speed for c in w1.carts)) == 3
    assert [p.rate_kg_s for p in w1.pickers] == [p.rate_kg_s for p in w0.pickers]   # 摘む速さは、個人差の水準で変わらない
    assert all(c.cap_kg == 40.0 for c in w1.carts)
    wx = runner.build_world(cond, _phys("cart_10kg_x5", 3), u=0.1, seed=3, harvest_mode="adjacent")
    assert [c.cap_kg for c in wx.carts] == [50.0, 50.0] and wx.box_kg == 10.0
    assert [p.rate_kg_s for p in wx.pickers] == pytest.approx([p.rate_kg_s for p in w0.pickers], rel=1e-12)
    no = runner.build_world(cond, tree_setup(sweeps(load_setup(EXP))[-3][1], "adjacent", 0.5, 0.1, 1), u=0.1, seed=3,
                            harvest_mode="adjacent")
    assert (no.carts, no.alleys, no.cart_index) == ((), (), ())


def test_one_person_crosses_the_alley_once_per_vine_on_the_real_layout():
    """垣根（30 × 40 m）。運搬車 1 の場所は、向き合う 2 面（1 面に 26 株・130 房。房の y は 2 面で同じ）。片側を続ける
    長さは株間 1.5 m。1 人が全部の房を取る順で、面を渡るのは 26 回（1 株分ごと。房 1 つごとの決まりなら 130 回。
    計画 §6.12.1）。シミュレーターは回さない（房を取る順だけを見る）。"""
    w = runner.build_world(_cond("vsp", 30.0, 40.0, 6), _phys("cart_20kg_x2", 1), u=0.1, seed=0,
                           harvest_mode="adjacent")
    assert [c.reach_m for c in w.carts] == [1.5] * 6
    c = w.carts[1]
    assert [len(l) for l in c.lines] == [130, 130] and c.nxt == [1, 0] and c.side == {1: 0}
    assert [b.y for b in c.lines[0]] == [b.y for b in c.lines[1]]
    sides = [0]
    while handcart._take(c, 1) is not None:
        sides.append(c.side[1])
    assert len(sides) == 260 and sides.count(0) == 130
    assert sum(1 for x, y in zip(sides, sides[1:]) if x != y) == 26


# --- 1. 足し算との一致: 1 人・1 台・ばらつきなし・棚 1 畝（計画 §6.12.6） ---
def test_one_person_one_row_matches_the_sum():
    """棚・幅 4 m × 長さ 40 m（1 畝・13 株・494 房・249.6 kg）。1 人・20 kg × 2 箱。歩き・摘む・往復を、
    シミュレーターを使わずに足す。満杯は 40 kg ごとに 6 回、最後は 9.6 kg（1 箱）の片道。"""
    phys = _phys("cart_20kg_x2", 1, u=0.0)
    w, m = _run("overhead", phys, 0.5, width=4.0, n=1, u=0.0)
    (unit,), p, v = w.board.units, w.pickers[0], 0.79
    bs = unit.bunches
    total = 1.6 * 4.0 * 3.0 * 13
    assert len(bs) == 13 * 38 and all(b.x == 2.0 for b in bs)
    assert sum(b.mass for b in bs) == pytest.approx(total, abs=1e-9)
    walk = (bs[0].x + bs[0].y) + sum(b.y - a.y for a, b in zip(bs, bs[1:]))   # 拠点 → 最初の房 → 房の間
    stops, cum = [], 0.0                                                  # 満杯になる房の場所から拠点まで [m]
    for b in bs:
        cum += b.mass
        if len(stops) < 6 and cum >= 40.0 * (len(stops) + 1) - 1e-9:
            stops.append(b.x + b.y)
    last = bs[-1].x + bs[-1].y
    assert (m.cart_trips, m.total_crates, m.cart_crates) == (7, 13, 13)
    assert m.delivered_kg == pytest.approx(total, abs=1e-6)
    assert p.phase_s[P.MOVING] == pytest.approx(walk / v, abs=1e-6)
    assert p.phase_s[P.PICKING] == pytest.approx(total / p.rate_kg_s, abs=1e-6)
    assert p.phase_s[P.SELF_TO_DEPOT] == pytest.approx((sum(stops) + last) / v, abs=1e-6)
    assert p.phase_s[P.SELF_RETURN] == pytest.approx(13 * 10.0 + sum(stops) / v, abs=1e-6)
    assert p.phase_s[P.WAITING] == 0.0 and (m.cart_trip_wait_s, m.cart_sync_wait_s) == (0.0, 0.0)
    expect = (walk + 2.0 * sum(stops) + last) / v + total / p.rate_kg_s + 130.0
    assert 0.0 <= m.makespan_s - expect <= 1.0 + 1e-9                    # tick の切り上げと、終わりを見る 1 tick


# --- 2. 刻みの一致（0.5 s と 0.05 s） ---
@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("team", [1, 2, 3])
def test_dt05_matches_dt005(training, team):
    phys = _phys("cart_20kg_x2", team, 0.23)
    _, a = _run(training, phys, 0.5)
    _, b = _run(training, phys, 0.05)
    bunch_s = 0.5 * 3600.0 / 70.0                                        # 1 房（目安 0.5 kg）を摘む時間 ≈ 25.7 s
    assert a.delivered_kg == pytest.approx(b.delivered_kg, abs=1e-6)
    assert abs(a.cart_trips - b.cart_trips) <= 1
    assert abs(a.makespan_s - b.makespan_s) <= max(1e-3 * b.makespan_s, 2.0 * bunch_s)
    assert abs(a.harvest_end_s - b.harvest_end_s) <= max(1e-3 * b.harvest_end_s, 2.0 * bunch_s)
    assert abs(a.cart_trip_wait_s - b.cart_trip_wait_s) <= max(0.02 * b.cart_trip_wait_s, 2.0 * bunch_s * team)


# --- 3. 毎 tick の見張り ---
def _watch(training: str, load: str, team: int, cv: float, *, width: float, length: float, seed: int,
           total_kg: float, cap_kg: float, box_kg: float):
    phys = _phys(load, team, cv)
    bad: list[str] = []

    def probe(w: World, t: float, before) -> None:
        for c, (kg0, away0) in zip(w.carts, before):
            pusher, rest = w.pickers[c.members[0]], [w.pickers[q] for q in c.members[1:]]
            if not -1e-9 <= c.kg <= cap_kg + 1e-9:
                bad.append(f"{t}: 運搬車 {c.k} の中身が容量を超えた {c.kg}")
            if away0 and c.away and c.kg > 1e-9 and abs(c.kg - kg0) > 1e-9:
                bad.append(f"{t}: 運搬車 {c.k} が拠点へ向かう間に、中身が変わった")
            if c.away != (pusher.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN)):
                bad.append(f"{t}: 運搬車 {c.k} の往復の印と、押す人の相が合わない")
            if c.away and any(p.phase not in (P.WAITING, P.DONE) for p in rest):
                bad.append(f"{t}: 運搬車 {c.k} が無い間に、組の人が動いた")
            if any(p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN, P.EXCHANGING, P.DEPOT_PUSH, P.BREAK) for p in rest):
                bad.append(f"{t}: 押す人でない人が、運ぶ相にいる")
            if c.gap_max_m > length + width:
                bad.append(f"{t}: 摘む人と押す人が、圃場の差し渡しより離れた")
        if any(p.crate_kg != 0.0 for p in w.pickers) or w.requests or w.ground:
            bad.append(f"{t}: 作業者が箱を持った・要求を出した・畝に置いた")
        put = sum(p.carried_kg for p in w.pickers)
        if abs(put - w.delivered_kg - sum(c.kg for c in w.carts)) > 1e-6:
            bad.append(f"{t}: 摘んだ量 ≠ 拠点に着いた量 + 運搬車の中身")
        for pid, p in enumerate(w.pickers):
            if abs(sum(p.phase_s.values()) + p.credit_s - t) > 1e-6:
                bad.append(f"{t}: 作業者 {pid} の相の秒の合計が、時刻と合わない")

    w, m = _run(training, phys, 0.5, width=width, length=length, seed=seed, probe=probe)
    assert bad == []
    assert engine.done(w) and all(p.phase is P.DONE for p in w.pickers)
    assert m.delivered_kg == pytest.approx(total_kg, abs=1e-6)
    assert all(not c.lines or all(n == len(l) for n, l in zip(c.nxt, c.lines)) for c in w.carts)
    assert m.wait_s == pytest.approx(m.cart_trip_wait_s + m.cart_sync_wait_s, abs=1e-6)
    assert m.total_crates == m.cart_crates == m.n_self and m.n_exchanges == 0
    assert m.cart_crates >= math.ceil(total_kg / box_kg - 1e-9)          # 箱の数は、総量 ÷ 箱の容量 以上
    assert m.cart_crates <= math.ceil(total_kg / box_kg - 1e-9) + len(w.carts)   # 余分は、組ごとの最後の端数だけ
    assert m.cart_trips >= math.ceil(total_kg / cap_kg - 1e-9)
    assert (m.handed_kg, m.dropped_kg) == (0.0, 0.0) and m.self_kg == pytest.approx(total_kg, abs=1e-6)
    return w, m


@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("load,cap_kg,box_kg", _LOADS)
@pytest.mark.parametrize("team", [1, 2, 3])
def test_no_impossible_moves(training, load, cap_kg, box_kg, team):
    """小さな圃場（30 × 40 m・6 人・種 0・個人差 0.23）。仕立て 2 × 積み方 3 × 組の人数 3。"""
    _watch(training, load, team, 0.23, width=30.0, length=40.0, seed=0, total_kg=_SMALL[training],
           cap_kg=cap_kg, box_kg=box_kg)


@pytest.mark.parametrize("name", list(_REAL))
@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("team", [1, 3])
def test_no_impossible_moves_on_the_real_fields(name, training, team):
    width, length, kg = _REAL[name]
    by = {c.name: c for c in load_setup(EXP).conditions}[name]           # 設定の区画と同じ値であること
    assert (by.width, by.length, by.pickers) == (width, length, 6)
    _, m = _watch(training, "cart_20kg_x4", team, 0.0, width=width, length=length, seed=1, total_kg=kg[training],
                  cap_kg=80.0, box_kg=20.0)
    assert m.cart_trips >= 1


# --- 4. 比べる相手: 自分で運ぶだけ × 手伝いあり が、最後まで回る ---
@pytest.mark.parametrize("training,n", [("overhead", 4), ("vsp", 5)])   # 人数は cea12 の小さな圃場と同じ（手伝いが起きる）
def test_self_transport_runs_with_help(training, n):
    s = load_setup(EXP)
    phys = tree_setup(sweeps(s)[-3][1], "adjacent", s.base_speed, 0.1, 1)   # self_20kg
    w = runner.build_world(_cond(training, 30.0, 40.0, n), phys, u=0.1, seed=0, harvest_mode="adjacent")
    c, pol = Clock(dt=0.5), get_policy("self_transport")
    helping.check(w, phys, pol)
    handcart.check(w, phys, pol)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    m = metrics(w, c, ())
    assert m.delivered_kg == pytest.approx(_SMALL[training], abs=1e-6)
    assert m.n_exchanges == 0 and m.n_help >= 1 and m.cart_trips == 0
