"""cea15 F18（15-10: 10 kg の箱を、自分で運ぶ時に 2 箱まとめて運ぶ）の確かめ。

計画は CEA/experiments/projects/15-sim-fixes/F18-two-crate-carry.md。期待値は計画書 §6.5 の手計算。
世界は線の上（x = 0。拠点は (0, 0)。箱 10 kg。歩く 1 m/s。拠点で降ろす 1 箱 10 s）。
"""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

import run_cea15_two_crates as run
from src.config.loader import load_setup, load_training_specs
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.sim_rt import agents, engine, helping, runner, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import PredictiveAdaptive, SelfTransport, get_policy
from src.sim_rt.state import P, PickerRT, R, Request, RobotRT, World
from tests.test_cea15_early import _one
from tests.test_cea15_early import _phys as _base
from tests.test_cea15_top_up import _alone, _picker

EXP = "cea15_two_crates"
LINE = (Bunch(0.0, 40.0, 10.0), Bunch(0.0, 50.0, 10.0), Bunch(0.0, 60.0, 5.0))   # 10 kg・10 kg・5 kg の房
PAIR = (Bunch(0.0, 30.0, 10.0), Bunch(0.0, 40.0, 10.0))


def _phys(carry: int = 2, factor: float = 1.0):
    """test_cea15_early の物理に、持つ数・箱を持つ時の速さの係数・降ろす 1 箱 10 s を入れたもの。"""
    ph = _base()
    ph.picker.self_carry_crates = carry
    ph.picker.carry_speed_factor = factor
    ph.picker.self_unload_time = 10.0
    return ph


def _line_world(*robots: RobotRT, **kw) -> World:
    """収穫単位を持たない世界。(0, 40) にいる 1 人が LINE を摘む（0.5 kg/s。10 kg に 20 s）。"""
    p = PickerRT(pos=(0.0, 40.0), seq=LINE, rate_kg_s=0.5, **kw)
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=tuple(robots))


def _full_at_30(*robots: RobotRT, i: int = 0, **kw) -> World:
    """(0, 30) で、PAIR の房 i を摘み終えて箱が満杯になり、運搬を頼んで待っている 1 人。"""
    p = PickerRT(pos=(0.0, 30.0), seq=PAIR, i=i, crate_kg=10.0, pick_left=0.0, phase=P.WAITING,
                 rate_kg_s=0.5, **kw)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=tuple(robots))
    w.requests.append(Request(0, p.pos))
    w.full_out = 1
    return w


def _run(w: World, phys, policy, probe=None):
    c, erec = Clock(dt=0.5), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < 10_000.0:
        engine.step(w, phys, policy, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return metrics(w, c, erec.events), erec.events


def _watch(cap: int):
    """毎 tick の見張り。ありえない動きを bad に積む（計画 §6.4.5）。"""
    bad: list[tuple] = []

    def probe(w: World) -> None:
        for pid, p in enumerate(w.pickers):
            if p.held_n > cap - 1 or p.held_n < 0:
                bad.append(("持ちすぎ", pid, p.held_n))
            if abs(p.held_kg - p.held_n * w.box_kg) > 1e-6:
                bad.append(("手元の重さ", pid, p.held_kg))
            if p.held_n and p.phase in (P.WAITING, P.EXCHANGING, P.SELF_RETURN, P.DONE):
                bad.append(("手元に箱がある相", pid, p.phase))
            if p.phase is P.DONE and p.crate_kg > 1e-9:
                bad.append(("箱を持ったまま終わる", pid, p.crate_kg))
        if any(w.pickers[q.pid].held_n for q in w.requests):
            bad.append(("手元に箱がある人の要求",))
        if any(r.serving is not None and w.pickers[r.serving].held_n for r in w.robots):
            bad.append(("手元に箱がある人へ向かうロボット",))
        if w.full_out < 0:
            bad.append(("拠点に着いていない箱が負", w.full_out))

    return bad, probe


# ===== 1 人の足し算（計画 §6.5.1・§6.5.2） =====
def test_two_crates_in_one_trip_by_hand():
    w = _line_world()
    bad, probe = _watch(2)
    m, ev = _run(w, _phys(2), SelfTransport(), probe)
    p = w.pickers[0]
    assert bad == []
    assert (p.crates, p.self_trips) == (3, 2)
    assert [p.phase_s[x] for x in (P.PICKING, P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.WAITING)] \
        == pytest.approx([50.0, 20.0, 110.0, 80.0, 0.0])
    assert (p.travel_m, p.carry_m, p.return_m) == pytest.approx((180.0, 110.0, 50.0))
    assert (p.self_kg, p.self_kg_m) == pytest.approx((25.0, 1300.0))
    assert p.waits == [] and (p.held_n, p.held_kg, p.crate_kg) == (0, 0.0, 0.0)
    assert (m.total_crates, m.n_self, m.n_self_trips, m.n_exchanges) == (3, 3, 2, 0)
    assert m.delivered_kg == pytest.approx(25.0) and w.full_out == 0
    assert [e.mode for e in ev] == ["self", "self", "self"]
    assert [e.harvest_s for e in ev] == pytest.approx([20.0, 20.0, 10.0])
    assert ev[0].t_done == ev[0].t_full                                    # 手元に置いた箱は、置いた時に閉じる


def test_one_crate_per_trip_is_unchanged_by_hand():
    w = _line_world()
    m, ev = _run(w, _phys(1), SelfTransport())
    p = w.pickers[0]
    assert (p.crates, p.self_trips) == (3, 3)
    assert [p.phase_s[x] for x in (P.PICKING, P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.WAITING)] \
        == pytest.approx([50.0, 20.0, 150.0, 120.0, 0.0])
    assert (p.travel_m, p.carry_m, p.return_m) == pytest.approx((260.0, 150.0, 90.0))
    assert (p.self_kg, p.self_kg_m) == pytest.approx((25.0, 1200.0))
    assert (m.total_crates, m.n_self, m.n_self_trips) == (3, 3, 3)
    assert [e.mode for e in ev] == ["self", "self", "self"]


# ===== 見積り（transport_choice.self_carry_time。計画 §6.5.3） =====
def test_estimate_per_crate():
    carry = transport_choice.self_carry_time
    assert carry(_full_at_30(), _phys(1, 0.5), 0) == pytest.approx(100.0)               # 1 箱: 60 + 30 + 10
    assert carry(_full_at_30(), _phys(2, 0.5), 0) == pytest.approx(55.0)                # 2 箱の 1 箱あたり: (60 + 30 + 20) ÷ 2
    assert carry(_full_at_30(i=2), _phys(2, 0.5), 0) == pytest.approx(70.0)             # 摘む物が無い: 片道 60 + 10
    assert carry(_full_at_30(held_n=1, held_kg=10.0), _phys(2, 0.5), 0) == pytest.approx(100.0)   # 手元に 1 箱: 置けない


# ===== 配車が決めた時（agents.self_carry・History-gate の判定。計画 §6.5.4） =====
def test_gate_holds_when_self_is_faster_and_waits_when_the_robot_is():
    w = _full_at_30()                                                      # ロボットがいない: 自分で運ぶ方が早い
    transport_choice.apply_reject_gate(w, _phys(2, 0.5))
    p = w.pickers[0]
    assert (p.phase, p.held_n, p.held_kg, p.crate_kg, p.resumed) == (P.PICKING, 1, 10.0, 0.0, 1)
    assert w.requests == [] and w.full_out == 1 and p.home is None
    w = _full_at_30(RobotRT(pos=(0.0, 30.0)))                              # ロボットが隣にいる: 0 s。待つ
    transport_choice.apply_reject_gate(w, _phys(2, 0.5))
    p = w.pickers[0]
    assert (p.phase, p.held_n, p.crate_kg) == (P.WAITING, 0, 10.0) and len(w.requests) == 1


def test_self_carry_walks_when_nothing_is_left_or_one_crate():
    for w, ph in ((_full_at_30(i=2), _phys(2)), (_full_at_30(), _phys(1))):
        agents.self_carry(w, 0, ph)
        p = w.pickers[0]
        assert (p.phase, p.held_n, p.crate_kg, p.home) == (P.SELF_TO_DEPOT, 0, 10.0, (0.0, 30.0))
        assert w.requests == []


def test_hold_closes_the_wait_like_self_transport():
    w = _full_at_30(cur_wait_s=7.0, wait_tick_s=0.5)                       # 前の tick から待っていた
    agents.hold_crate(w, 0, _phys(2))
    p = w.pickers[0]
    assert p.waits == [7.0] and (p.wait_self_s, p.n_self_waited, p.cur_wait_s, p.credit_s) == (7.0, 1, 0.0, 0.0)
    w = _full_at_30(cur_wait_s=0.3, wait_tick_s=0.3)                       # 満杯と同じ tick
    w.pickers[0].phase_s[P.WAITING] = 0.3
    agents.hold_crate(w, 0, _phys(2))
    p = w.pickers[0]
    assert p.waits == [] and (p.n_self_waited, p.cur_wait_s) == (0, 0.0)
    assert (p.credit_s, p.phase_s[P.WAITING]) == pytest.approx((0.3, 0.0))


# ===== 2 箱めが満杯・摘む物が無くなった（agents._pick・_claim_or_finish・_self_to_depot。計画 §6.5.5） =====
def test_second_full_crate_starts_the_trip_without_a_request():
    p = PickerRT(pos=(0.0, 50.0), seq=LINE, i=1, crate_kg=9.0, pick_left=2.0, phase=P.PICKING,
                 rate_kg_s=0.5, held_kg=10.0, held_n=1)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=())
    w.full_out = 1
    assert agents._pick(w, 0, _phys(2), 20.0) == pytest.approx(2.0)        # 1 kg を 2 s で摘んで満杯
    assert (p.phase, p.home, p.crate_kg, p.pick_left) == (P.SELF_TO_DEPOT, (0.0, 50.0), 10.0, 1.0)
    assert w.requests == [] and w.full_out == 2 and p.cur_wait_s == 0.0


@pytest.mark.parametrize("crate, n, kg, out0", [(3.0, 2, 13.0, 2), (0.0, 1, 10.0, 1)])
def test_out_of_work_carries_everything(crate, n, kg, out0):
    p = PickerRT(pos=(0.0, 60.0), seq=LINE, i=2, crate_kg=crate, pick_left=0.0, phase=P.PICKING,
                 rate_kg_s=0.5, held_kg=10.0, held_n=1)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=())
    w.full_out = 1
    assert agents._pick(w, 0, _phys(2), 20.0) == 0.0
    assert (p.phase, p.i, w.full_out) == (P.SELF_TO_DEPOT, 3, out0) and w.requests == []
    assert agents._self_to_depot(w, 0, _phys(2), 100.0) == pytest.approx(60.0)
    assert (p.crates, p.self_trips, p.held_n, p.held_kg, p.crate_kg) == (n, 1, 0, 0.0, 0.0)
    assert (p.self_kg, p.carried_kg, w.delivered_kg, p.self_kg_m) == pytest.approx((kg, kg, kg, kg * 60.0))
    assert (w.full_out, p.busy_s, p.phase, p.home) == (0, 10.0 * n, P.SELF_RETURN, None)


def test_out_of_work_with_harvest_units():
    p = _picker(3.0, 0.0, held_kg=10.0, held_n=1)                          # 単位 U の最後の房を摘み終えた。空いた単位は無い
    w = _alone(p)
    assert agents._pick(w, 0, _phys(2), 20.0) == 0.0
    assert (p.phase, p.last_box_out, p.end_wait_ids) == (P.SELF_TO_DEPOT, True, []) and w.requests == []
    assert w.full_out == 1                                                 # 端数の箱を数えた（手元の箱の分は、この世界では入れていない）


# ===== 配車は、手元に箱がある人へロボットを出さない（計画 §6.5.6） =====
def test_no_robot_for_a_picker_holding_a_crate():
    w = _one(10.0 - 0.78125, RobotRT(pos=(0.0, 0.0)))                      # test_cea15_early: 手元に箱が無ければ、出る
    PredictiveAdaptive().dispatch(w, _base(), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase) == (0, R.TO_PICKUP)
    w = _one(10.0 - 0.78125, RobotRT(pos=(0.0, 0.0)))
    w.pickers[0].held_n, w.pickers[0].held_kg = 1, 10.0
    PredictiveAdaptive().dispatch(w, _phys(2), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase) == (None, R.IDLE)


# ===== 設定 =====
def test_setting_default_and_range():
    s = load_setup(EXP)
    assert s.picker.self_carry_crates == 1
    for bad in (0, 3):
        with pytest.raises(ValidationError):
            type(s.picker)(**{**s.picker.model_dump(), "self_carry_crates": bad})
    assert agents.carry_cap(_base()) == 1                                  # 設定を持たない物理は 1


def test_trials_are_84():
    trials = run.n_trials(load_setup(EXP))
    assert trials == {"self_kg20_x1": 8, "self_kg10_x1": 8, "self_kg10_x2": 8, "gate_kg10_x2": 60}
    assert sum(trials.values()) == 84


def test_case_setup_swaps_only_the_listed_values():
    setup = load_setup(EXP)
    s = run.case_setup(setup, setup.two_crates.cases[3])
    assert (s.crate.capacity, s.picker.harvest_rate, s.picker.self_carry_crates) == (10.0, 7.0, 2)
    assert (s.kappa.levels, s.kappa.robots, s.trainings, s.methods) \
        == ([1, 2, 4, 8, 16], [1, 2, 4], ["overhead"], ["predictive_adaptive_reject"])
    assert setup.picker.self_carry_crates == 1 and setup.crate.capacity == 20.0   # 元は変わらない


def test_two_crates_do_not_run_with_handcarts(monkeypatch):
    w = _line_world()
    agents.check_carry(w, _phys(2))                                        # 手伝いなし・隅の拠点・混雑なし: 通る
    w.depot_run = object()                                                 # 拠点を動かす世界
    agents.check_carry(w, _phys(1))                                        # 持つ数 1 は、何も見ない
    agents.check_carry(w, _phys(2))                                        # cea15 F27: 拠点を動かす置き方と、一緒に使える
    w = _line_world()
    w.traffic = object()                                                   # 混雑の世界（同じく None かだけを見る）
    agents.check_carry(w, _phys(1))
    agents.check_carry(w, _phys(2))                                        # cea15 F23: 混雑は、一緒に使える
    w = _line_world()
    w.carts = (object(),)                                                  # 手押し運搬車の世界（空でないかだけを見る）
    agents.check_carry(w, _phys(1))
    with pytest.raises(ValueError, match="手押し運搬車"):
        agents.check_carry(w, _phys(2))
    w = _line_world()
    monkeypatch.setattr(helping, "enabled", lambda phys: True)
    agents.check_carry(w, _phys(1))
    agents.check_carry(w, _phys(2))                                        # cea15 F23: 終盤の手伝いは、一緒に使える


# ===== 小さい圃場（30 × 40 m・4 人）で、毎 tick の見張りと、刻みを細かくした結果 =====
def _real_run(case: str, training: str, dt: float = 0.5, probe=None, seed: int = 0):
    setup = load_setup(EXP)
    c = next(x for x in setup.two_crates.cases if x.name == case)
    s = tree_setup(run.case_setup(setup, c), "adjacent", setup.base_speed, 0.1, 1)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=40.0), N=4, R=1,
                     training=load_training_specs(EXP)[training])
    pol = get_policy(c.method)
    w = runner.build_world(cond, s, u=0.1, seed=seed, harvest_mode="adjacent")
    agents.check_carry(w, s)
    clock, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, clock.t)
    while not engine.done(w) and clock.t < s.rt.max_time:
        engine.step(w, s, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, clock.t)
    return w, metrics(w, clock, erec.events)


@pytest.mark.parametrize("case, training", [("self_kg10_x2", "overhead"), ("self_kg10_x2", "vsp"),
                                            ("gate_kg10_x2", "overhead")])
def test_small_field_has_no_impossible_move(case, training):
    bad, probe = _watch(2)
    w, m = _real_run(case, training, probe=probe)
    assert bad == []
    picked = sum(b.mass for u in w.board.units for b in u.bunches)
    assert m.delivered_kg == pytest.approx(picked)                         # 摘んだ物は、全部拠点に着く
    assert all(p.held_n == 0 and p.crate_kg == 0.0 for p in w.pickers)
    assert m.n_self == sum(p.crates for p in w.pickers) - m.n_exchanges
    assert all(p.self_trips <= p.crates for p in w.pickers)
    if case.startswith("self"):
        assert all(p.self_trips >= math.ceil(p.crates / 2) for p in w.pickers)
        assert m.n_self_trips < m.n_self                                   # 2 箱を運んだ往復が、少なくとも 1 回ある


def test_two_crates_need_fewer_trips_than_one():
    _, one = _real_run("self_kg10_x1", "overhead")
    _, two = _real_run("self_kg10_x2", "overhead")
    assert one.delivered_kg == pytest.approx(two.delivered_kg)
    assert one.n_self_trips == one.n_self and two.n_self_trips < one.n_self_trips


# 刻みの一致: 基準は 0.1%（前の版のまま）。History-gate・2 箱は、6 種のうち 3 種で外れると分かっている（§6.5.7）。
#   外れる種には印（xfail。外れなければ落ちる）を付ける。箱の数・届いた量は、印の外で、全部の種で見る。
_TICK_SWAP = ("刻み 0.5 s と 0.05 s で、配車と自分で運ぶかの分かれ道が入れ替わる（§6.5.7。種 0: 降ろし終えた tick と満杯の "
              "tick の間に配車の tick が入るか。種 1: 2 人の箱が 0.25 s 違いで満杯になる。種 4: 測った値 −0.761%）")
DT_CASES = [("self_kg10_x2", 0)] + [("gate_kg10_x2", seed) for seed in range(6)]
_OFF = {("gate_kg10_x2", 0), ("gate_kg10_x2", 1), ("gate_kg10_x2", 4)}
_PAIRS: dict[tuple[str, int], tuple] = {}


def _dt_pair(case: str, seed: int):
    """刻み 0.5 s と 0.05 s の指標（同じ組は 1 度だけ回す）。"""
    if (case, seed) not in _PAIRS:
        _PAIRS[case, seed] = (_real_run(case, "overhead", 0.5, seed=seed)[1],
                              _real_run(case, "overhead", 0.05, seed=seed)[1])
    return _PAIRS[case, seed]


@pytest.mark.parametrize("case, seed", DT_CASES)
def test_dt_keeps_crates_and_kg(case, seed):
    """刻みに依らないはずの 2 つ（箱の数・届いた量）は、どの種でも合う。"""
    a, b = _dt_pair(case, seed)
    assert a.total_crates == b.total_crates
    assert a.delivered_kg == pytest.approx(b.delivered_kg)


@pytest.mark.parametrize("case, seed", [
    pytest.param(*c, marks=pytest.mark.xfail(strict=True, reason=_TICK_SWAP)) if c in _OFF else c for c in DT_CASES])
def test_dt05_matches_dt005(case, seed):
    """刻みを細かくした結果と、完了時間が 0.1% 以内で合う。"""
    a, b = _dt_pair(case, seed)
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
