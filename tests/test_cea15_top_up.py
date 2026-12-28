"""cea15 F17（15-8: 最後の房の残りを、満杯の箱に載せる）の確かめ。

計画は CEA/experiments/projects/15-sim-fixes/F17-top-up-last-bunch.md。期待値は計画書 §6.5 の手計算。
世界は test_cea15_early と同じ線の上（x = 0。拠点は (0, 0)。箱 10 kg。歩く 1 m/s）。単位 U は (0, 40) と (0, 60) に
1 kg の房が 1 つずつ。作業者は 0.125 kg/s（1 kg に 8 s）。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.models.field import Field
from src.sim_rt import agents, depot, engine, helping, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import PredictiveAdaptive
from src.sim_rt.state import P, PickerRT, RobotRT, World
from tests.test_cea02_milkrun import _run_real
from tests.test_cea15_early import B, _phys, _unit, _world

U = _unit(0, 40.0, 60.0, kg=1.0)


def _picker(crate: float, left: float, i: int = 1, **kw) -> PickerRT:
    """単位 U の房 i の場所にいる 1 人（i = 1 が最後の房）。箱の中身は crate kg、今の房の残りは left kg。"""
    y = 40.0 if i == 0 else 60.0
    return PickerRT(pos=(0.0, y), seq=U.bunches, i=i, crate_kg=crate, pick_left=left,
                    phase=P.PICKING, rate_kg_s=0.125, **kw)


def _alone(p: PickerRT, robots=(), free: bool = False) -> World:
    """U を受け持つ 1 人の世界。free が真なら、次の単位 B が空いている。"""
    return _world([p], robots, units=(U, B), taken=(True, not free))


def _no_units(p: PickerRT) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=())


def crate_too_heavy(w: World, pid: int) -> bool:
    """箱が容量を超えていて、最後の房の残りを載せた箱（F17）でもないか。毎 tick の見張りが使う。

    超えてよいのは、収穫単位を持つ世界で、最後の房にいて、空いた単位が無く、超えた分が今の房の重さ以下の時だけ。
    """
    p = w.pickers[pid]
    over = p.crate_kg - w.box_kg
    if over <= 1e-9:
        return False
    last = w.board is not None and p.i == len(p.seq) - 1 and not w.board.any_free(w.group_of(pid))
    return not (last and over <= p.seq[p.i].mass + 1e-9)


def _help(monkeypatch) -> None:
    """手伝いありで、手伝う相手がいる世界に見せる（agents が読む helping の 2 つの関数を差し替える）。"""
    monkeypatch.setattr(helping, "enabled", lambda phys: True)
    monkeypatch.setattr(helping, "plan_help", lambda w, pid, phys, pos=None, after_s=0.0: (1, 0))


# ===== 摘む所（agents._pick。計画 §6.5.1） =====
def test_the_rest_of_the_last_bunch_goes_on_the_full_crate():
    p = _picker(9.0, 2.0)
    w = _alone(p)
    assert agents._pick(w, 0, _phys(), 20.0) == pytest.approx(8.0)        # 1 kg で容量に達する。箱は替えない
    assert p.phase is P.PICKING and w.requests == []
    assert (p.crate_kg, p.pick_left, p.box_s) == pytest.approx((10.0, 1.0, 0.0))
    assert p.fills == pytest.approx([8.0])
    assert agents._pick(w, 0, _phys(), 4.0) == pytest.approx(4.0)         # 載せている途中（0.5 kg）
    assert p.phase is P.PICKING and w.requests == []
    assert (p.crate_kg, p.pick_left) == pytest.approx((10.5, 0.5))
    assert agents._pick(w, 0, _phys(), 12.0) == pytest.approx(4.0)        # 載せ終えた。運搬を頼んで待つ
    assert p.phase is P.WAITING and len(w.requests) == 1 and w.full_out == 1
    assert (p.crate_kg, p.pick_left, p.box_s) == pytest.approx((11.0, 0.0, 0.0))
    assert p.fills == pytest.approx([8.0])                                # 載せた秒は、履歴に入らない
    assert p.last_box_out is False and p.end_wait_ids == []               # 満杯の箱。最後の端数の箱ではない


@pytest.mark.parametrize("case", ["bunch", "unit", "help"])
def test_no_top_up_when_more_is_left(case, monkeypatch):
    """この先の房がある・空いた単位がある・手伝う相手がいる: 今までどおり、容量で箱を替える。"""
    p = _picker(9.0, 2.0, i=0 if case == "bunch" else 1)
    w = _alone(p, free=case == "unit")
    if case == "help":
        _help(monkeypatch)
    assert agents._pick(w, 0, _phys(), 20.0) == pytest.approx(8.0)
    assert p.phase is P.WAITING and len(w.requests) == 1
    assert (p.crate_kg, p.pick_left) == pytest.approx((10.0, 1.0))
    assert p.fills == pytest.approx([8.0])


def test_no_top_up_without_harvest_units():
    p = _picker(9.0, 2.0)
    w = _no_units(p)
    assert agents._pick(w, 0, _phys(), 20.0) == pytest.approx(8.0)
    assert p.phase is P.WAITING and (p.crate_kg, p.pick_left) == pytest.approx((10.0, 1.0))


# ===== 摘む物がもう無いか（agents.nothing_left。計画 §6.5.2） =====
@pytest.mark.parametrize("i,left,free,out,expect", [
    (1, 0.0, False, False, True),         # 満杯と最後の房の終わりが重なった（今までは偽）
    (1, 1.0, False, False, False),        # 今の房の残りがある
    (0, 0.0, False, False, False),        # この先の房がある
    (1, 0.0, True, False, False),         # 空いた単位がある
    (2, 0.0, False, True, True)])         # 最後の端数の箱を出した後（今までも真）
def test_nothing_left(i, left, free, out, expect):
    p = _picker(10.0, left, i=i, last_box_out=out)
    assert agents.nothing_left(_alone(p, free=free), 0, _phys()) is expect


def test_nothing_left_sees_someone_to_help(monkeypatch):
    _help(monkeypatch)
    assert agents.nothing_left(_alone(_picker(10.0, 0.0)), 0, _phys()) is False
    done = _picker(1.0, 0.0, i=2, last_box_out=True)                      # 最後の箱を出した人は、相手を探さない
    assert agents.nothing_left(_alone(done), 0, _phys()) is True


def test_nothing_left_is_unchanged_without_harvest_units():
    w = _no_units(_picker(10.0, 0.0))                                     # 今の房の 1 kg も数える（従来）
    assert agents.nothing_left(w, 0, _phys()) is False
    assert agents.nothing_left(_no_units(_picker(10.0, 0.0, i=2)), 0, _phys()) is True


def test_self_carry_estimate_is_one_way_for_the_topped_crate():
    p = _picker(11.0, 0.0)
    p.phase = P.WAITING
    carry = transport_choice.self_carry_time
    assert carry(_alone(p), _phys(), 0) == pytest.approx(60.0)            # 片道 60 m
    assert carry(_alone(p, free=True), _phys(), 0) == pytest.approx(120.0)   # 往復


# ===== 手伝い先へ歩く時の見積り（agents.help_detour_m。計画 §6.5.6） =====
def test_self_carry_estimate_walks_from_the_depot_to_the_helped_row(monkeypatch):
    _help(monkeypatch)                                                    # 手伝う相手は、番号 1 の人
    p = _picker(10.0, 0.0)
    p.phase = P.WAITING
    other = PickerRT(pos=(0.0, 20.0), seq=_unit(3, 20.0, 40.0, kg=1.0).bunches, i=0, pick_left=1.0,
                     phase=P.PICKING, rate_kg_s=0.125)                    # 列の末尾は (0, 40)
    carry = transport_choice.self_carry_time
    w = _world([p, other], units=(U, B), taken=(True, True))
    assert agents.help_detour_m(w, 0, _phys()) == pytest.approx(20.0)     # 拠点から 40 m − 今の場所から 20 m
    assert carry(w, _phys(), 0) == pytest.approx(80.0)                    # 片道 60 s + 遠回り 20 s
    free = _world([p, other], units=(U, B), taken=(True, False))          # 空いた単位があれば、畝へ戻る
    assert agents.help_detour_m(free, 0, _phys()) is None
    assert carry(free, _phys(), 0) == pytest.approx(120.0)


def test_no_detour_without_someone_to_help():
    p = _picker(10.0, 0.0)
    assert agents.help_detour_m(_alone(p), 0, _phys()) is None            # 手伝いなし
    assert agents.help_detour_m(_no_units(p), 0, _phys()) is None         # 収穫単位を持たない世界


def test_the_helper_check_passes_the_place_so_the_pair_partner_is_not_dropped(monkeypatch):
    seen = []                                                             # 計画 §6.4.2 の③
    monkeypatch.setattr(helping, "enabled", lambda phys: True)
    monkeypatch.setattr(helping, "plan_help", lambda w, pid, phys, pos=None: seen.append(pos))
    w = _alone(_picker(10.0, 0.0))
    assert agents.last_bunch(w, 0, _phys()) is True
    assert agents.help_detour_m(w, 0, _phys()) is None
    assert seen == [(0.0, 60.0), (0.0, 60.0)]                             # どちらも、今の場所を渡して調べる


# ===== 載せている途中は、休憩に入らず、拠点を押す役にもならない（計画 §6.5.7） =====
def test_picker_finishes_topping_before_the_break():
    p = _picker(9.0, 2.0)
    w, phys = _alone(p), _phys()
    phys.breaks = SimpleNamespace(enabled=True, work_block=10.0, break_dur=100.0)   # 10 s は、載せている途中
    for k in range(40):
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
    assert p.phase is P.WAITING and p.crate_kg == pytest.approx(11.0)     # 16 s に載せ終えて、待つ
    assert p.cur_wait_s == pytest.approx(4.0) and p.phase_s[P.BREAK] == 0.0


@pytest.mark.parametrize("crate,expect", [(9.0, 0), (10.5, None)])        # 10.5 kg: 載せている途中
def test_depot_pusher_is_not_a_picker_who_is_topping(crate, expect):
    run = SimpleNamespace(pusher=None)
    depot._call_pusher(_alone(_picker(crate, 0.5)), run, 0.0)
    assert run.pusher == expect


# ===== 拠点から畝へ戻るか（agents._stays_at_depot。計画 §6.5.5） =====
def _carry_the_full_crate(w: World, p: PickerRT, until: int) -> None:
    """9 kg の箱に、最後の房の残り 1 kg を摘んで満杯（8 s）。20 s に自分で運び始め、until tick まで進める。"""
    phys = _phys()
    for k in range(40):
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
    assert p.phase is P.WAITING and p.cur_wait_s == pytest.approx(12.0)
    agents.start_self_transport(w, 0)
    for k in range(40, until):
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)


def test_picker_does_not_walk_back_to_an_empty_row_when_someone_needs_help(monkeypatch):
    _help(monkeypatch)                                                    # 見積りでは、手伝う相手がいる
    monkeypatch.setattr(helping, "try_help", lambda w, pid, phys: False)  # 降ろした後には、もういない
    p = _picker(9.0, 1.0)
    w = _alone(p)
    _carry_the_full_crate(w, p, 200)
    assert p.phase is P.DONE and p.pos == pytest.approx((0.0, 0.0))
    assert (p.travel_m, p.return_m) == pytest.approx((60.0, 0.0))
    assert p.crates == 1 and w.delivered_kg == pytest.approx(10.0)


def test_picker_walks_back_when_a_unit_is_free():
    p = _picker(9.0, 1.0)
    w = _alone(p, free=True)
    _carry_the_full_crate(w, p, 280)                                      # 80 s に拠点、140 s に畝
    assert p.return_m == pytest.approx(60.0)


# ===== 足し算（計画 §6.5.3・§6.5.4） =====
def test_picker_carries_the_topped_crate_and_ends_at_the_depot():
    p = _picker(9.0, 2.0)
    w, phys = _alone(p), _phys()
    for k in range(40):                                                   # 0〜20 s。16 s に載せ終えて、待つ
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
    assert p.phase is P.WAITING and p.cur_wait_s == pytest.approx(4.0)
    agents.start_self_transport(w, 0)
    for k in range(40, 200):                                              # 20〜100 s。60 m を 60 s で歩く
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
    assert p.phase is P.DONE and p.pos == pytest.approx((0.0, 0.0))
    assert (p.travel_m, p.return_m, p.self_kg) == pytest.approx((60.0, 0.0, 11.0))
    assert p.crates == 1 and w.delivered_kg == pytest.approx(11.0)


@pytest.mark.parametrize("dt", [0.5, 0.05])
def test_one_robot_takes_the_topped_crate_and_matches_the_sum(dt):
    p = _picker(9.0, 2.0)
    w = _alone(p, [RobotRT(pos=(0.0, 0.0))])
    phys, pol, c = _phys(1, speed=2.0, exchange=10.0), PredictiveAdaptive(), Clock(dt=dt)
    while not engine.done(w) and c.t < 1e4:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    m = metrics(w, c)
    assert p.waits == pytest.approx([14.0], abs=1e-6)                     # 16 s に載せ終え、30 s に着く
    assert p.crates == 1 and p.end_wait_ids == []
    assert (m.wait_end_s, m.n_wait_end) == (0.0, 0)
    assert m.handed_kg == pytest.approx(11.0) and w.delivered_kg == pytest.approx(11.0)


# ===== 毎 tick の見張り: 容量を超えるのは、最後の房の残りを載せた箱だけ =====
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", ["predictive_adaptive", "predictive_adaptive_reject"])
def test_only_the_rest_of_the_last_bunch_goes_over_the_crate(training, method):
    """30 × 40 m・4 人・1 台・積載 3 箱。"""
    def probe(w):
        assert not any(crate_too_heavy(w, pid) for pid in range(len(w.pickers)))
    w, m = _run_real(training, method, 3, 0.5, probe=probe)
    assert all(p.crate_kg == 0.0 for p in w.pickers)
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))   # 拠点に着いた量 = 手放した量
