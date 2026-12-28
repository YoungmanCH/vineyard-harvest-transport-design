"""cea21: 作業者の動き（渡す場所へ運ぶ・渡す・戻る）・自分で運ぶ見積り・記録の列・一緒に使えない設定（計画 §6.12）。

小さい世界: 垣根の通路 2（x = 3.3 の面。通路の中心は x = 4.0）。畝幅 2 m・樹冠の半分 0.3 m・畝の長さ 100 m・拠点 (0, 0)。
通路 2 の y = 30 と y = 50 に「ロボットだけ通れない所」。箱 10 kg、歩く 1 m/s、箱を持って歩く 0.5 m/s、交換 10 s。
期待値は計画書の手計算。
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import pytest

from src.config.loader import load_training_specs
from src.config.schema import SETUP_SCHEMAS, Cea02Setup, Cea13Setup, KappaSweepParams
from src.domain import geometry, layout
from src.domain.condition import BlocksSpec, Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.training import get_topology
from src.domain.units import HarvestUnit
from src.sim_rt import agents, engine, predict, runner, transport_choice
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics, shut_kg_share
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, PickerRT, R, RobotRT, UnitBoard, World
from tests.test_cea02_milkrun import _real

SIDE = 1e-6
X = 3.3
LANES = geometry.LanePitch(2.0, "aisle", wall=0.3, vblocks=((2, 30.0), (2, 50.0)), last=5)
UNIT = HarvestUnit((1, 1), (Bunch(X, 10.0, 1.0), Bunch(X, 80.0, 3.0)), (X, 10.0), (X, 80.0))
LOW = (X, 30.0 - SIDE)             # 下の渡す場所
HOME = (X, 38.0)                   # 箱ができた場所（入れない区間の中）


def _phys():
    return SimpleNamespace(
        picker=SimpleNamespace(walk_speed_mean=1.0, carry_speed_factor=0.5, self_unload_time=10.0),
        robot=SimpleNamespace(speed=0.5, exchange_time=10.0, pickup_radius=2.0, bin_capacity=5,
                              unload_time=0.0, unload_time_per_crate=10.0),
        dispatch=SimpleNamespace(early="path", gate_estimate="rollout", full_order="fifo"))


def _world(p: PickerRT, robots=()) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=tuple(robots), lane_pitch=LANES,
                 board=UnitBoard(units=(UNIT,), taken=[True]), yield_per_m=1.0, pickup_radius=2.0)


def _picker(pos, **kw) -> PickerRT:
    base = dict(pos=pos, seq=UNIT.bunches, i=1, crate_kg=10.0, pick_left=1.0, phase=P.PICKING, rate_kg_s=0.01)
    return PickerRT(**{**base, **kw})


def _ticks(w: World, phys, n: int) -> None:
    for k in range(n):
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)


# ===== 箱ができた時（_ask） =====
def test_a_crate_made_where_the_robot_can_come_waits_there():
    w = _world(_picker((X, 20.0)))
    agents._ask(w, 0)
    p = w.pickers[0]
    assert p.phase is P.WAITING and p.home is None and p.hand is None
    assert [(q.pid, q.pos) for q in w.requests] == [(0, (X, 20.0))]


def test_a_crate_made_in_an_enclosed_section_is_carried_to_the_near_step():
    w = _world(_picker(HOME))
    agents._ask(w, 0)
    p = w.pickers[0]
    assert p.phase is P.STEP_OUT and p.home == HOME and w.requests == []
    assert p.hand == pytest.approx(LOW, abs=1e-12)          # 下まで 8.000001 m、上まで 12.000001 m


def test_the_crate_goes_to_the_side_the_robot_is_heading_to():
    bot = RobotRT(pos=(0.0, 0.0), phase=R.TO_PICKUP, serving=0, goal=(X, 50.0 + SIDE))
    w = _world(_picker(HOME), [bot])
    agents._ask(w, 0)
    assert w.pickers[0].hand == pytest.approx((X, 50.0 + SIDE), abs=1e-12)


# ===== 渡す場所へ運ぶ（STEP_OUT） =====
def test_carrying_to_the_step_takes_distance_over_carry_speed():
    w, phys = _world(_picker(HOME)), _phys()
    agents._ask(w, 0)
    p = w.pickers[0]
    _ticks(w, phys, 32)                                      # 16 s で 8 m。残り 0.000001 m
    assert p.phase is P.STEP_OUT and p.pos == pytest.approx((X, 30.0), abs=1e-9) and w.requests == []
    _ticks(w, phys, 1)                                       # 0.000002 s で着き、残りは待つ
    assert p.phase is P.WAITING and p.pos == pytest.approx(LOW, abs=1e-12) and p.crate_kg == 10.0
    assert [(q.pid, q.pos) for q in w.requests] == [(0, p.pos)]
    assert p.n_step_out == 1
    assert p.step_out_m == pytest.approx(8.000001, abs=1e-9) and p.travel_m == pytest.approx(8.000001, abs=1e-9)
    assert p.phase_s[P.STEP_OUT] == pytest.approx(16.000002, abs=1e-9)
    assert p.phase_s[P.WAITING] == pytest.approx(0.499998, abs=1e-9)
    assert p.home == HOME and p.step_back_m == 0.0


# ===== 渡す場所で渡す・戻る =====
def _at_step(**kw):
    p = _picker(LOW, phase=P.WAITING, home=HOME, hand=LOW, **kw)
    bot = RobotRT(pos=(4.0, 30.0 - SIDE), phase=R.TO_PICKUP, serving=0)
    w = _world(p, [bot])
    w.requests.append(agents.Request(0, LOW))
    w.full_out = 1
    return w, p, bot


def test_after_the_handover_the_picker_walks_back_and_picks_on():
    (w, p, bot), phys = _at_step(), _phys()
    agents._pickup(w, 0, phys, 0.5)
    assert p.phase is P.EXCHANGING and p.busy_s == 10.0 and p.home == HOME and p.crates == 1 and bot.bin_count == 1
    _ticks(w, phys, 20)                                      # 交換 10 s
    assert p.phase is P.STEP_BACK and p.resumed == 0 and p.hand is None and p.home == HOME
    _ticks(w, phys, 16)                                      # 8 s で 8 m。残り 0.000001 m
    assert p.phase is P.STEP_BACK
    _ticks(w, phys, 1)                                       # 着いて、残りの秒で摘む
    assert p.phase is P.PICKING and p.pos == HOME and p.home is None and p.resumed == 1
    assert p.step_back_m == pytest.approx(8.000001, abs=1e-9)
    assert p.phase_s[P.STEP_BACK] == pytest.approx(8.000001, abs=1e-9)
    assert p.phase_s[P.EXCHANGING] == pytest.approx(10.0, abs=1e-9)
    assert p.crate_kg == pytest.approx(0.01 * (0.5 - 0.000001), abs=1e-9)   # 残りの 0.499999 s 摘んだ


def test_with_nothing_left_the_picker_does_not_walk_back():
    (w, p, bot), phys = _at_step(pick_left=0.0), _phys()     # 最後の房を摘み終えた。空いた単位も無い
    agents._pickup(w, 0, phys, 0.5)
    assert p.phase is P.EXCHANGING and p.home is None        # 交換を始める時に、元の場所を消す
    assert math.isinf(predict.forecast(w, phys, 0, 0.01).dt)   # 交換の間、摘み終えた所を見込みに数えない
    _ticks(w, phys, 20)
    assert p.phase is P.PICKING and p.resumed == 1 and p.hand is None
    assert math.isinf(predict.forecast(w, phys, 0, 0.01).dt)
    _ticks(w, phys, 1)
    assert p.phase is P.DONE and p.pos == pytest.approx(LOW, abs=1e-12) and p.step_back_m == 0.0
    assert P.STEP_BACK not in {ph for ph, s in p.phase_s.items() if s > 0.0}


def test_forecast_still_counts_the_rest_of_the_unit_for_a_picker_with_bunches_left():
    (w, p, bot), phys = _at_step(), _phys()                  # 房が残っている人は、土台の見込みのまま（元の場所から）
    w.yield_per_m = 2.0                                      # 2 kg/m ×（房 2 − 単位 1）÷ 房 2 ＝ 1 kg/m（土台 5b402a1 の見込みの 5）
    agents._pickup(w, 0, phys, 0.5)
    f = predict.forecast(w, phys, 0, 0.01)
    # 交換 10 s ＋ 元の場所へ 8.000001 s ＋ 10 kg を摘む 1000 s（今の房の残り 1 kg の後、9 m 先の y = 47。区間の中）
    #   ＋ 上の渡す場所へ 3.000001 m ÷ 0.5
    assert f.dt == pytest.approx(10.0 + 8.000001 + 1000.0 + 6.000002, abs=1e-6)
    assert f.place == pytest.approx((X, 50.0 + SIDE), abs=1e-9)


# ===== 渡す場所で待ってから、自分で運ぶ =====
def test_self_carry_from_the_step_returns_to_the_place_the_crate_was_made():
    (w, p, bot), phys = _at_step(), _phys()
    agents.start_self_transport(w, 0)
    assert p.phase is P.SELF_TO_DEPOT and p.home == HOME and p.hand is None and w.requests == []
    for k in range(400):
        if p.phase is P.PICKING:
            break
        agents.step_picker(w, 0, phys, 0.5 * k, 0.5)
    assert p.phase is P.PICKING and p.pos == HOME and p.home is None
    assert p.carry_m == pytest.approx(29.999999 + 3.3, abs=1e-9)      # 渡す場所から拠点
    assert p.return_m == pytest.approx(38.0 + 3.3, abs=1e-9)          # 拠点から元の場所


def test_self_carry_estimate_returns_to_the_place_the_crate_was_made():
    (w, p, bot), phys = _at_step(), _phys()
    # 行き 33.299999 m ÷ 0.5 ＋ 帰り 41.3 m ÷ 1.0 ＋ 降ろす 10 s
    assert transport_choice.self_carry_time(w, phys, 0) == pytest.approx(66.599998 + 41.3 + 10.0, abs=1e-9)
    p.home = None                                            # 元の場所を持たない人は、従来どおり、今いる場所へ帰る
    assert transport_choice.self_carry_time(w, phys, 0) == pytest.approx(66.599998 + 33.299999 + 10.0, abs=1e-9)


def test_walking_back_is_added_to_the_robot_side_of_the_estimate(monkeypatch):
    (w, p, bot), phys = _at_step(), _phys()
    assert agents.step_back_s(w, 0, phys) == pytest.approx(8.000001, abs=1e-9)
    monkeypatch.setattr(transport_choice, "robot_service_time", lambda *a, **k: 117.0)
    assert transport_choice.self_carry_beats_robot(w, phys, 0)          # 117.899998 < 117 ＋ 8.000001
    p.pick_left = 0.0                                                   # 戻らない人には足さない
    assert agents.step_back_s(w, 0, phys) == 0.0
    p.pick_left, p.home = 1.0, None                                     # 渡す場所で待っていない人にも足さない
    assert agents.step_back_s(w, 0, phys) == 0.0
    monkeypatch.setattr(transport_choice, "robot_service_time", lambda *a, **k: 109.0)
    assert not transport_choice.self_carry_beats_robot(w, phys, 0)      # 109.899997 は 109 ＋ 0 より長い
    p.home = HOME
    assert not transport_choice.self_carry_beats_robot(w, phys, 0)      # 117.899998 は 109 ＋ 8.000001 より長い


# ===== 記録・一緒に使えない設定・設定の型 =====
def test_share_of_bunches_the_robot_cannot_reach():
    w = _world(_picker(HOME))
    assert shut_kg_share(w) == 0.0                                      # 房は y = 10 と y = 80（どちらも区間の外）
    unit = HarvestUnit((1, 1), (Bunch(X, 10.0, 1.0), Bunch(X, 30.0, 2.0), Bunch(X, 40.0, 3.0), Bunch(X, 50.0, 4.0)),
                       (X, 10.0), (X, 50.0))
    w.board = UnitBoard(units=(unit,), taken=[True])
    assert shut_kg_share(w) == pytest.approx(7.0 / 10.0)                # y = 30 は外（下から着ける）。40 と 50 は中
    w.board = None
    assert shut_kg_share(w) == 0.0


def _args(**kw):
    base = dict(cond=SimpleNamespace(blocks=BlocksSpec("robot", at=((2, 30.0),))),
                w=SimpleNamespace(board=object(), groups=(), depot_run=None, traffic=None, operators=()),
                phys=SimpleNamespace(picker=SimpleNamespace(), dispatch=SimpleNamespace(early="path")),
                policy=get_policy("predictive_adaptive_reject"))
    return {**base, **kw}


def test_settings_that_cannot_go_with_impassable_spots_are_refused():
    runner.check_blocks(**_args())
    runner.check_blocks(**_args(phys=SimpleNamespace(picker=SimpleNamespace(self_carry_crates=1),
                                                     dispatch=SimpleNamespace(early="path"))))   # 1 箱運び（従来）は通る
    runner.check_blocks(**_args(phys=SimpleNamespace(picker=SimpleNamespace(),
                                                     dispatch=SimpleNamespace(early="path", second_robot=False))))   # 2 台めなし（書いた形）は通る
    runner.check_blocks(**_args(w=SimpleNamespace(board=object(), groups=(), depot_run=None, traffic=object(),
                                                  operators=())))                           # cea21 F21: 混雑と一緒に使える
    runner.check_blocks(**_args(phys=SimpleNamespace(picker=SimpleNamespace(),
                                                     dispatch=SimpleNamespace(early="path", second_robot=True))))   # cea21 F21: 2 台め
    good = [dict(w=SimpleNamespace(board=None, groups=(), depot_run=None, traffic=None, operators=())),   # cea15 F24: 担当の固定
            dict(w=SimpleNamespace(board=object(), groups=(0, 0), depot_run=None, traffic=None, operators=())),   # 区域固定の配車
            dict(w=SimpleNamespace(board=object(), groups=(), depot_run=object(), traffic=None, operators=())),   # cea15 F27: 拠点を動かす
            dict(phys=SimpleNamespace(picker=SimpleNamespace(help=SimpleNamespace(enabled=True)),
                                      dispatch=SimpleNamespace(early="path"))),            # 終盤の手伝い
            dict(phys=SimpleNamespace(picker=SimpleNamespace(self_carry_crates=2),
                                      dispatch=SimpleNamespace(early="path"))),            # 2 箱運び（15-10）
            *[dict(policy=get_policy(name)) for name in
              ("fifo", "predictive_adaptive", "ground_oldest", "follow_f1", "self_transport", "zone_predictive_adaptive")]]
    for kw in good:
        runner.check_blocks(**_args(**kw))
    bad = [dict(w=SimpleNamespace(board=object(), groups=(), depot_run=None, traffic=None, operators=(object(),))),   # 1 人 2 台
           dict(phys=SimpleNamespace(picker=SimpleNamespace(handcart=SimpleNamespace(enabled=True)),
                                     dispatch=SimpleNamespace(early="path"))),             # 手押し運搬車
           dict(policy=get_policy("handcart")),
           dict(phys=SimpleNamespace(picker=SimpleNamespace(), dispatch=SimpleNamespace(early="legacy"))),
           dict(phys=SimpleNamespace(picker=SimpleNamespace()))]                             # dispatch が無い = legacy
    for kw in bad:
        with pytest.raises(ValueError):
            runner.check_blocks(**_args(**kw))
        runner.check_blocks(**_args(cond=SimpleNamespace(blocks=None), **kw))   # 通れない所が無ければ、何も見ない


def test_setup_types():
    assert KappaSweepParams(levels=[5], robots=[2]).levels == [5]       # 1 箱を含めなくてよい
    assert KappaSweepParams(levels=[5, 4, 3, 2]).levels == [5, 4, 3, 2]
    for bad in ([0], [2, 2]):
        with pytest.raises(ValueError):
            KappaSweepParams(levels=bad)
    assert SETUP_SCHEMAS["cea21_impassable"] is Cea02Setup and SETUP_SCHEMAS["cea21_slope"] is Cea13Setup
    assert SETUP_SCHEMAS["cea21_shut"] is Cea02Setup


# ===== 通しで動かす（30 × 40 m の垣根・4 人・1 台・積載 5 箱・History-gate。畝幅 2.5 m で 12 畝・通路 0〜12） =====
EXP = "cea19_crop_unevenness"
GATE = "predictive_adaptive_reject"
SHUT = BlocksSpec("robot", at=((3, 8.0), (3, 32.0), (6, 8.0), (6, 32.0)))    # 通路 3 と 6 の y = 8〜32 に、ロボットが入れない
WALL = BlocksSpec("both", at=((3, 20.0), (7, 12.0)))                          # 通路 3 と 7 を、人もロボットも通れない
SPLIT = BlocksSpec("split", at=((3, 20.0), (7, 12.0)))                        # WALL と同じ点で、単位だけを分ける（通れる）


def _cond(spec: BlocksSpec | None) -> Condition:
    return Condition(name="t", scale="t", field=Field(30.0, 40.0), N=4, R=1,
                     training=load_training_specs(EXP)["vsp"], blocks=spec)


def _phys19():
    """19 の設定の物理。2 台め（cea15 F19）だけを外す（21 は 2 台めなし。通れない所と一緒には使えない）。"""
    p = _real(0.1, 5, EXP)
    return p.model_copy(update={"dispatch": p.dispatch.model_copy(update={"second_robot": False})})


def _run(spec: BlocksSpec | None, dt: float = 0.5, probe=None):
    phys = _phys19()
    cond = _cond(spec)
    w = runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")
    pol = get_policy(GATE)
    runner.check_blocks(cond, w, phys, pol)
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        before = ([p.pos for p in w.pickers], [r.pos for r in w.robots])
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w, phys, before, dt)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events), phys


def _total_kg(spec: BlocksSpec | None) -> float:
    cond = _cond(spec)
    planting = layout.build_planting(cond, get_topology("vsp").vine_lines(cond))
    return sum(b.mass for v in planting.vines for b in v.bunches)


class Watch:
    """毎 tick の見張り。ありえない動きを数える（0 回であること）。"""

    def __init__(self):
        self.bad: list[str] = []
        self.step_out_ticks = 0

    def __call__(self, w: World, phys, before, dt: float) -> None:
        H, vp, lp = w.field.H, w.vehicle_pitch, w.lane_pitch
        for r, old in zip(w.robots, before[1]):
            if not geometry.reachable(r.pos, H, vp):
                self.bad.append("ロボットが、入れない区間にいる")
            if geometry.field_distance(old, r.pos, H, vp) > phys.robot.speed * dt * 2 + 1e-6:
                self.bad.append("ロボットが、通れない所を越えた")      # 越えれば、道のりは回り道の長さになる
        for p, old in zip(w.pickers, before[0]):
            if geometry.field_distance(old, p.pos, H, lp) > phys.picker.walk_speed_mean * dt * 3 + 1e-6:
                self.bad.append("作業者が、通れない所を越えた")
            if p.phase is P.WAITING and not geometry.reachable(p.pos, H, vp):
                self.bad.append("作業者が、ロボットの入れない所で待っている")
            if p.phase is P.STEP_OUT:
                self.step_out_ticks += 1
                if p.crate_kg <= 0.0 or p.hand is None or p.home is None:
                    self.bad.append("箱・渡す場所・元の場所を持たずに、渡す場所へ歩いている")
                if geometry.reachable(p.home, H, vp) or not geometry.reachable(p.hand, H, vp):
                    self.bad.append("元の場所が区間の外、または、渡す場所にロボットが入れない")
            if p.phase is P.STEP_BACK and (p.crate_kg > 0.0 or p.home is None):
                self.bad.append("箱を持ったまま、または元の場所を持たずに、戻っている")
            if p.phase in (P.PICKING, P.MOVING, P.DONE) and (p.hand is not None):
                self.bad.append("摘んでいる人が、渡す場所を持っている")


@pytest.fixture(scope="module")
def shut_run():
    watch = Watch()
    w, m, phys = _run(SHUT, probe=watch)
    return w, m, watch


def test_enclosed_sections_run_to_the_end_with_nothing_impossible(shut_run):
    w, m, watch = shut_run
    assert watch.bad == []
    assert all(p.phase is P.DONE for p in w.pickers)
    assert m.delivered_kg == pytest.approx(_total_kg(SHUT), abs=1e-6)       # 全部の房が拠点に着いた
    assert m.n_step_out > 0 and watch.step_out_ticks > 0
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
        assert p.home is None and p.hand is None


def test_enclosed_sections_fill_the_new_columns(shut_run):
    w, m, _ = shut_run
    assert m.step_out_m == pytest.approx(sum(p.step_out_m for p in w.pickers)) and m.step_out_m > 0.0
    assert m.step_back_m <= m.step_out_m + 1e-6                             # 戻りは、行きより長くならない（戻らない箱がある）
    n = len(w.pickers)
    assert m.step_out_per_picker_s == pytest.approx(sum(p.phase_s[P.STEP_OUT] for p in w.pickers) / n)
    speed = 0.79                                                            # 箱を持って歩く速さ（設定の値。倍率 1.0）
    assert m.step_out_per_picker_s * n == pytest.approx(m.step_out_m / speed, abs=1e-6)
    assert m.step_back_per_picker_s * n == pytest.approx(m.step_back_m / speed, abs=1e-6)
    walked = m.picker_walk_free_m + m.picker_walk_carry_m + m.picker_walk_return_m + m.step_out_m + m.step_back_m
    assert walked == pytest.approx(m.picker_travel_m, abs=1e-6) and m.picker_walk_free_m > 0.0
    # 入れない区間の房: 通路 3 と 6 の左右の面（通路の中心から 1.25 m 以内）で、8 < y ≤ 32
    cond = _cond(SHUT)
    planting = layout.build_planting(cond, get_topology("vsp").vine_lines(cond))
    bunches = [b for v in planting.vines for b in v.bunches]
    inside = [b for b in bunches if min(abs(b.x - 7.5), abs(b.x - 15.0)) < 1.25 and 8.0 < b.y <= 32.0]
    assert m.shut_kg_share == pytest.approx(sum(b.mass for b in inside) / sum(b.mass for b in bunches))
    assert 0.0 < m.shut_kg_share < 1.0


def test_spots_nobody_can_pass_split_units_and_run_to_the_end():
    watch = Watch()
    base = runner.build_world(_cond(None), _phys19(), u=0.1, seed=0, harvest_mode="adjacent")
    w, m, _ = _run(WALL, probe=watch)
    assert watch.bad == []
    assert len(w.board.units) == len(base.board.units) + 4                  # 通路 1 本の点が、左右の面を 1 つずつ分ける
    assert [p.rate_kg_s for p in w.pickers] == [p.rate_kg_s for p in base.pickers]   # 摘む手の速さは、通れない所の無い圃場の値
    assert all(p.phase is P.DONE for p in w.pickers)
    assert m.delivered_kg == pytest.approx(_total_kg(WALL), abs=1e-6)
    assert m.n_step_out == 0 and m.step_out_m == 0.0 and m.shut_kg_share == 0.0


def test_split_only_has_the_units_of_wall_and_moves_as_freely_as_no_spots():
    """分けるだけ: 単位は WALL と同じ。道は 0 か所と同じ（人もロボットも通れる）。渡す場所へ運ぶ動きは 0 回。"""
    watch = Watch()
    phys = _phys19()
    wall = runner.build_world(_cond(WALL), phys, u=0.1, seed=0, harvest_mode="adjacent")
    none = runner.build_world(_cond(None), phys, u=0.1, seed=0, harvest_mode="adjacent")
    w, m, _ = _run(SPLIT, probe=watch)
    assert [(u.key, u.bunches) for u in w.board.units] == [(u.key, u.bunches) for u in wall.board.units]
    assert repr(w.lane_pitch) == repr(none.lane_pitch) and repr(w.vehicle_pitch) == repr(none.vehicle_pitch)
    assert watch.bad == [] and watch.step_out_ticks == 0
    assert all(p.phase is P.DONE for p in w.pickers)
    assert m.delivered_kg == pytest.approx(_total_kg(SPLIT), abs=1e-6)
    assert (m.n_step_out, m.step_out_m, m.step_back_m, m.shut_kg_share) == (0, 0.0, 0.0, 0.0)


def test_no_spots_gives_zero_in_the_new_columns():
    w, m, _ = _run(None)
    assert (m.n_step_out, m.step_out_m, m.step_back_m, m.step_out_per_picker_s, m.step_back_per_picker_s,
            m.shut_kg_share) == (0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert m.picker_walk_free_m == pytest.approx(m.picker_travel_m - m.picker_walk_carry_m - m.picker_walk_return_m)


# ===== 休憩・記録の列（壊す確かめで、検出できなかった 2 か所に足したテスト） =====
@pytest.mark.parametrize("phase", [P.STEP_OUT, P.STEP_BACK])
def test_no_break_starts_on_the_way_to_or_from_the_step(phase):
    phys = _phys()
    phys.breaks = SimpleNamespace(enabled=True, work_block=100.0, break_dur=60.0)
    crate = 10.0 if phase is P.STEP_OUT else 0.0
    p = _picker((X, 34.0), phase=phase, home=HOME, hand=LOW, crate_kg=crate, work_since_break_s=100.0)
    w = _world(p)
    _ticks(w, phys, 1)
    assert p.rest_remaining_s == 0.0 and p.phase is phase and p.phase_s[P.BREAK] == 0.0
    assert p.pos != (X, 34.0)                                            # 歩き続けている
    q = _picker((X, 34.0), phase=P.MOVING, crate_kg=0.0, work_since_break_s=100.0)   # 比べる相手: 歩いている人は休む
    w = _world(q)
    _ticks(w, phys, 1)
    assert q.rest_remaining_s == pytest.approx(59.5) and q.pos == (X, 34.0)


def test_step_columns_read_their_own_phase():
    p = _picker(LOW, phase=P.DONE, crate_kg=0.0, pick_left=0.0, i=2)
    p.phase_s[P.STEP_OUT], p.phase_s[P.STEP_BACK], p.phase_s[P.DONE] = 16.0, 3.0, 1.0
    p.n_step_out, p.step_out_m, p.step_back_m, p.travel_m = 2, 8.0, 3.0, 20.0
    w = _world(p)
    c = Clock(dt=0.5)
    c.t = 20.0
    m = metrics(w, c, [])
    assert (m.n_step_out, m.step_out_m, m.step_back_m) == (2, 8.0, 3.0)
    assert (m.step_out_per_picker_s, m.step_back_per_picker_s) == (16.0, 3.0)
    assert m.picker_walk_free_m == pytest.approx(20.0 - 8.0 - 3.0)


# ===== 設定（params/cea21_impassable・params/cea21_slope）。試行数は計画 §3.2 =====
def test_impassable_setup_gives_112_trials():
    from src.config.conditions import build_conditions
    from src.config.loader import load_report, load_setup
    from src.config.schema import KappaReportSpec
    from src.experiment.kappa_sweep import KappaRun, grid_setup
    from src.experiment.records import check_columns
    s = load_setup("cea21_impassable")
    tr = load_training_specs("cea21_impassable")
    conds = {t: build_conditions(grid_setup(s), tr, t) for t in s.trainings}
    assert [len(c) for c in conds.values()] == [28, 28]
    trials = sum(len(c) for c in conds.values()) * len(s.methods) * len(s.kappa.levels) * s.rt.n_reps
    assert trials == 112 and s.rt.dt == 0.5 and s.methods == ["predictive_adaptive_reject"]
    kinds = [(c.blocks.kind, c.blocks.per_ha, c.blocks.seed) if c.blocks else None for c in conds["vsp"].values()]
    assert kinds.count(None) == 1
    assert sorted(k for k in kinds if k) == sorted((k, float(n), sd) for k in ("robot", "both", "split")
                                                   for n in (2, 5, 10) for sd in (1, 2, 3))
    assert all((c.N, c.R, c.field.W, c.field.H) == (5, 2, 100.0, 100.0) for c in conds["vsp"].values())
    report = load_report("cea21_impassable", KappaReportSpec)
    check_columns({"runs": (report.columns.runs, KappaRun)})             # 足した 6 列が、記録に有る
    assert report.columns.runs[-6:] == ["n_step_out", "step_out_m", "step_back_m", "step_out_per_picker_s",
                                        "step_back_per_picker_s", "shut_kg_share"]


def test_shut_setup_gives_6_trials():
    from src.config.conditions import build_conditions
    from src.config.loader import load_report, load_setup
    from src.config.schema import KappaReportSpec
    from src.experiment.kappa_sweep import grid_setup
    s, base = load_setup("cea21_shut"), load_setup("cea21_impassable")
    assert s.trainings == ["vsp"] and list(load_training_specs("cea21_shut")) == ["vsp"]
    conds = build_conditions(grid_setup(s), load_training_specs("cea21_shut"), "vsp")
    trials = len(conds) * len(s.methods) * len(s.kappa.levels) * s.rt.n_reps
    assert trials == 6
    assert [(c.blocks.kind, c.blocks.at) for c in conds.values()] == [
        ("robot", ((20, 50.0 - L / 2), (20, 50.0 + L / 2))) for L in (25.0, 50.0, 75.0)]
    assert all((c.N, c.R, c.field.W, c.field.H) == (5, 2, 100.0, 100.0) for c in conds.values())
    # 物理・割当・反復は cea21_impassable と同じ（違うのは区画と仕立ての並びだけ）
    keep = {"conditions", "trainings"}
    assert {k: v for k, v in s.model_dump().items() if k not in keep} == \
           {k: v for k, v in base.model_dump().items() if k not in keep}
    assert load_report("cea21_shut", KappaReportSpec).columns == load_report("cea21_impassable", KappaReportSpec).columns
    assert load_training_specs("cea21_shut")["vsp"] == load_training_specs("cea21_impassable")["vsp"]


@pytest.mark.parametrize("length", [25.0, 50.0, 75.0])
def test_shut_fields_make_exactly_one_enclosed_section(length):
    """手で置いた区画は、通路 20（x = 50 m）の y = 50 ∓ L/2 の間に、ロボットが入れない区間を 1 つだけ作る。"""
    from src.config.conditions import build_conditions
    from src.config.loader import load_setup
    from src.experiment.kappa_sweep import grid_setup, tree_setup
    s = load_setup("cea21_shut")
    cond = build_conditions(grid_setup(s), load_training_specs("cea21_shut"), "vsp")[f"M3h{int(length)}R2"]
    w = runner.build_world(cond, tree_setup(grid_setup(s), "adjacent", 0.5, 0.10, 5), u=0.1, seed=0,
                           harvest_mode="adjacent")
    bunches = [b for u in w.board.units for b in u.bunches]
    shut = [b for b in bunches if not geometry.reachable((b.x, b.y), w.field.H, w.vehicle_pitch)]
    lo, hi = 50.0 - length / 2, 50.0 + length / 2
    assert shut and {round(b.x, 6) for b in shut} == {round(50.0 - 1.05, 6), round(50.0 + 1.05, 6)}   # 通路 20 の左右の面
    assert all(lo < b.y <= hi for b in shut)
    assert [b for b in bunches if abs(b.x - 50.0) < 1.25 and lo < b.y <= hi] == shut      # 区間の中の房は、全部が入れない
    assert shut_kg_share(w) == pytest.approx(sum(b.mass for b in shut) / sum(b.mass for b in bunches))


def test_slope_setup_gives_32_trials():
    import run_cea13_worker_inputs as r13
    from src.config.loader import load_setup
    s = load_setup("cea21_slope")
    assert isinstance(s, Cea13Setup)
    sweeps = r13.sweeps(s)
    assert [(lv.name, x.picker.walk_speed_mean, x.picker.rate_walk_ref) for lv, x in sweeps] == [
        ("flat", 0.79, 0.79), ("slope15", 0.42, 0.79)]                  # 摘む手の速さは、基準の歩く速さで合わせたまま
    trials = sum(len(x.conditions) * len(x.trainings) * len(x.methods) * len(x.kappa.levels) * len(x.kappa.robots)
                 * x.rt.n_reps for _lv, x in sweeps)
    assert trials == 32 and s.kappa.levels == [5, 4, 3, 2] and s.kappa.robots == [2]
    assert all(c.blocks_kind is None for c in s.conditions)             # 通れない所は置かない


def test_forecast_is_unchanged_in_a_world_without_robot_only_spots():
    """ロボットだけ通れない所の無い世界では、見込みは土台の式のまま（今いる場所から単位の終わりまでを数える）。"""
    p = _picker(LOW, phase=P.EXCHANGING, pick_left=0.0, crate_kg=0.0, busy_s=10.0)
    w = _world(p)
    w.lane_pitch = geometry.LanePitch(2.0, "aisle", wall=0.3)
    f = predict.forecast(w, _phys(), 0, 0.01)
    # 交換の残り 10 s ＋ 10 kg ÷ 0.01 kg/s。場所は 10 kg ÷（1 kg/m ×（房 2 − 単位 1）÷ 房 2）＝ 20 m 先
    #   （y = 29.999999 → 49.999999。土台 5b402a1 の見込みの 5。今の房の残りは 0）
    assert f.dt == pytest.approx(1010.0, abs=1e-6) and f.place == pytest.approx((X, 49.999999), abs=1e-9)


def test_haul_with_impassable_spots_is_refused():                    # cea21 F21 §7: 14 の haul と通れない所は一緒に使えない
    with pytest.raises(ValueError, match="人が運転する乗り物"):
        runner.check_blocks(**_args(policy=get_policy("haul")))
