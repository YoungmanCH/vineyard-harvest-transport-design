"""cea15 F26-1（手押し運搬車を、混雑の世界で使う）: 使えない組、すれ違えるかの判定、拠点の順番、同じ畝間の 2 組の端と道、
待つ・追い越さない、よける、動かして見る 1 本。計画は CEA/experiments/projects/15-sim-fixes/F26-1-handcart-in-traffic.md。

期待値は計画 §6 の手計算。圃場は 30 × 40 m、拠点 (0, 0)。畝間 2.5 m の畝間 k は、中心 x = 2.5k・面 2.5k ± 1.05。
"""
from __future__ import annotations

import pytest

import run_cea26_f261 as f261
from src.domain.models.bunch import Bunch
from src.sim_rt import cart_jam, engine, handcart, runner
from src.sim_rt.clock import Clock
from src.sim_rt.policy import Handcart
from src.sim_rt.state import P

X4, X6 = 8.95, 13.95                                   # 畝間 4・6 の、左の面


def _phys(j: f261.Job, **cart):
    cond, phys = f261.setup(j)
    pk = phys.picker
    return cond, phys.model_copy(update={"picker": pk.model_copy(update={
        "handcart": pk.handcart.model_copy(update=cart)})})


def _world(training: str = "vsp25", n: int = 4, **cart):
    cond, phys = _phys(f261.Job("t", training, n=n), **cart)
    return runner.build_world(cond, phys, u=0.0, seed=0, harvest_mode="adjacent"), phys


def _put(w, k: int, pos, phase: P = P.PICKING, x: float | None = None, face: float | None = None) -> None:
    """運搬車 k（1 人組）を pos に置く。x は受け持つ場所の房の x、face は摘み進む向き。"""
    w.pickers[k].pos, w.pickers[k].phase = pos, phase
    if x is not None:
        w.carts[k].place = (x,)
    if face is not None:
        w.traffic.carts.face[k] = face


def _pair_world():
    """畝間 4 を 0（手前から奥へ）と 1（奥から手前へ）、畝間 6 を 2、畝間 9 を 3 が受け持つ。"""
    w, phys = _world()
    _put(w, 0, (X4, 10.0), x=X4, face=1.0)
    _put(w, 1, (X4, 30.0), x=X4, face=-1.0)
    _put(w, 2, (X6, 5.0), x=X6, face=1.0)
    _put(w, 3, (21.45, 5.0), x=21.45, face=1.0)
    return w, phys


# ===== 使えない組・判定 =====
def test_guards(monkeypatch):
    with pytest.raises(ValueError, match="幅（picker.handcart.width）"):
        _world(width=None)
    with pytest.raises(ValueError, match="入れない"):
        _world(width=2.0)                              # 2.0 + 0.6 > 2.5
    with pytest.raises(ValueError, match="枕地"):
        _world("vsp30", width=1.5)                     # 3.0 + 0.6 + 0.5 = 4.1 > 4.0
    monkeypatch.setitem(f261.TRAINING, "open25", ("cea12_help_harvest", "overhead_r25"))
    with pytest.raises(ValueError, match="棚の下"):
        _world("open25")                               # 畝間 2.5 m の棚: 0.75 × 2 + 0.6 + 0.5 = 2.6 > 2.5
    w, phys = _world()
    with pytest.raises(ValueError, match="拠点を動かす"):
        w.depot_run = object()
        cart_jam.install(w, phys)
    w.depot_run, w.traffic.carts = None, None
    with pytest.raises(ValueError, match="cart_jam"):
        handcart.check(w, phys, Handcart())


@pytest.mark.parametrize("training, narrow, yields", [
    ("vsp20", True, False), ("vsp25", True, False),    # 0.75 × 2 + 0.3 × 2 + 0.5 = 2.6 m が入らない
    ("vsp30", False, True),                            # 2.6 は入る。人 0.75 + 0.5・台 0.75 + 0.5 + 0.75・側 0.3 = 3.55 は入らない
    ("open", False, False)])
def test_width_rules(training, narrow, yields):
    jam = _world(training)[0].traffic.carts
    assert (jam.narrow, jam.yields) == (narrow, yields)


def test_no_traffic_has_no_state():
    cond, phys = f261.setup(f261.Job("t", "vsp25", traffic=False))
    w = runner.build_world(cond, phys, u=0.0, seed=0, harvest_mode="adjacent")
    assert cart_jam.of(w) is None and cart_jam.narrow_of(w) is None


# ===== 拠点の順番 =====
@pytest.mark.parametrize("d0, d1, first, wait", [
    (5.1, 2.3, 1, 17.2),                               # 1 が 2.3 s に着き 22.3 s まで。0 は 5.1 s に着いて 17.2 s 待つ
    (2.4, 2.1, 1, 19.7),                               # 同じ刻みに着く: 番号の大きい 1 が先に着けば、1 が先
    (3.2, 3.2, 0, 20.0)])                              # 同じ時刻: 番号の小さい 0 が先
def test_depot_is_served_one_by_one_in_arrival_order(d0, d1, first, wait):
    w, phys = _world(n=2)
    for k, d in enumerate((d0, d1)):
        c, p = w.carts[k], w.pickers[k]
        p.pos, p.phase, p.home = (d, 0.0), P.SELF_TO_DEPOT, (X4 if k == 0 else X6, 10.0)
        c.kg, c.speed, c.away, c.back[k] = 20.0, 1.0, True, P.PICKING      # 2 箱 = 20 s
        p.carried_kg = 20.0
    clock, order = Clock(dt=0.5), []
    for _ in range(100):
        engine.step(w, phys, Handcart(), clock.t, clock.dt)
        clock.tick()
        busy = [k for k in (0, 1) if w.pickers[k].busy_s > 0.0]
        assert len(busy) <= 1
        order += [k for k in busy if k not in order]
        if len(order) == 2:
            break
    jam = w.traffic.carts
    assert order == [first, 1 - first]
    assert jam.depot_wait_s == pytest.approx(wait, abs=1e-9) and jam.n_depot_waits == 1
    assert jam.frees == [pytest.approx(min(d0, d1) + 40.0, abs=1e-9)]


# ===== 端と道 =====
def test_two_teams_use_their_own_ends():
    w, _phys_ = _pair_world()
    jam = w.traffic.carts
    assert [cart_jam.door(w, jam, c) for c in w.carts] == [0.0, 40.0, None, None]
    way = cart_jam.route(w, jam, w.carts[1], (X4, 30.0), (0.0, 0.0), None)
    assert [q[:2] for q in way] == [(X4, 40.0), (0.0, 40.0), (0.0, 0.0)]                  # 奥へ出て、左の外周で手前へ
    assert cart_jam._length((X4, 30.0), way) == pytest.approx(10.0 + 8.95 + 40.0)
    assert cart_jam._length((X4, 10.0), cart_jam.route(w, jam, w.carts[0], (X4, 10.0), (0.0, 0.0), None)
                            ) == pytest.approx(10.0 + 8.95)
    # 1 から、手前へ摘み進む 2 の末尾（畝間 6 の y = 2）へ: 奥へ出て、空いた畝間 5（x = 12.5）を通り、手前から入る
    jam.face[2] = -1.0
    assert cart_jam.tail_m(w, w.carts[1], w.carts[2], (X4, 30.0), (X6, 2.0)) == pytest.approx(10 + 3.55 + 40 + 1.45 + 2)
    w.pickers[3].pos = (12.5, 20.0)                    # 畝間 5 に 3 がいる: 畝間 3（x = 7.5）を通る
    assert cart_jam.tail_m(w, w.carts[1], w.carts[2], (X4, 30.0), (X6, 2.0)) == pytest.approx(10 + 1.45 + 40 + 6.45 + 2)


def test_third_team_is_not_let_in():
    w, _phys_ = _pair_world()
    a, b, c, d = w.carts
    assert not cart_jam.may_join(w, c, a) and not cart_jam.may_join(w, c, b)              # 2 組のいる畝間 4
    assert cart_jam.may_join(w, b, a) and cart_jam.may_join(w, d, c)                      # 同じ畝間の相手・1 組の畝間
    cart_jam.finish(w, a)
    a.final = True
    assert cart_jam.may_join(w, c, b) and cart_jam.door(w, w.traffic.carts, b) is None    # 1 組が抜ければ、入れる
    assert cart_jam._exits(w, w.traffic.carts, a, (X4, 10.0)) == (0.0,)                   # 抜けた組は、決まっていた端から出る


def test_helper_takes_only_beyond_where_the_target_will_go():
    w, _phys_ = _pair_world()
    a = w.carts[0]
    at = lambda y: Bunch(X4, y, 0.5)                   # noqa: E731
    w.pickers[0].seq, w.pickers[0].i = (at(11.0),), 0
    rem = [(0, 0, at(9.6)), (0, 1, at(10.5)), (0, 2, at(11.5)), (0, 3, at(12.0))]
    assert [e[2].y for e in cart_jam.beyond(w, a, rem)] == [11.5, 12.0]
    w.pickers[0].home = (X4, 11.8)
    assert [e[2].y for e in cart_jam.beyond(w, a, rem)] == [12.0]
    w.traffic.carts.face[0], w.pickers[0].home = -1.0, None
    assert [e[2].y for e in cart_jam.beyond(w, a, rem)] == [10.5, 9.6]                    # 手前へ進む時は、手前の側


# ===== 待つ・追い越さない =====
def test_waits_at_the_mouth_and_behind_another_cart():
    w, _phys_ = _pair_world()
    jam, a = w.traffic.carts, w.carts[0]
    w.pickers[1].pos = (X4, 20.0)
    assert cart_jam._shut(w, jam, a, 4, 0.0, 30.0)     # 間に、出て行くのでない 1 がいる
    assert not cart_jam._shut(w, jam, a, 4, 0.0, 15.0)
    jam.ways[1] = cart_jam.Way((0.0, 0.0), None, [(X4, 0.0, 4)])
    assert cart_jam._shut(w, jam, a, 4, 0.0, 15.0)     # 1 が、こちらへ出て来る
    jam.ways[1] = cart_jam.Way((0.0, 0.0), None, [(X4, 40.0, 4)])
    assert not cart_jam._shut(w, jam, a, 4, 0.0, 30.0)   # 1 は、反対の端へ出て行く
    del jam.ways[1]
    # 0 が y = 10 から 30 へ、1 m/s・30 s: 1（y = 20）の 0.5 m 手前まで 9.5 m 進み、20.5 s 待つ
    assert cart_jam.go(w, 0, (X4, 30.0), 1.0, 30.0) == (False, 30.0, pytest.approx(9.5))
    assert w.pickers[0].pos == (X4, pytest.approx(19.5))
    assert (jam.lane_wait_s, jam.n_lane_waits) == (pytest.approx(20.5), 1)
    cart_jam.go(w, 0, (X4, 30.0), 1.0, 1.0)
    assert (jam.lane_wait_s, jam.n_lane_waits) == (pytest.approx(21.5), 1)                # 続く待ちは 1 回


def test_two_carts_at_the_same_spot_leave_one_after_the_other():
    w, _phys_ = _pair_world()
    jam = w.traffic.carts
    for k in (0, 1):
        cart_jam.finish(w, w.carts[k])
        w.carts[k].final = True
        jam.leave[k] = (4, 0.0)
        w.pickers[k].pos = (X4, 5.0)
    for _ in range(80):
        for k in (0, 1):
            cart_jam.go(w, k, (0.0, 0.0), 1.0, 0.5) if w.pickers[k].pos != (0.0, 0.0) else None
        assert w.pickers[0].pos == (0.0, 0.0) or w.pickers[0].pos != w.pickers[1].pos
    assert w.pickers[0].pos == w.pickers[1].pos == (0.0, 0.0)


def test_passer_does_not_turn_back_into_a_follower():
    w, _phys_ = _pair_world()
    jam = w.traffic.carts
    w.pickers[2].pos, w.pickers[3].pos = (12.5, 20.0), (12.5, 15.0)                       # 2 も 3 も、空いた畝間 5 を奥へ
    jam.ways[3] = cart_jam.Way((X6, 39.0), None, [(12.5, 40.0, 5)])
    assert cart_jam._exits(w, jam, w.carts[2], (12.5, 20.0)) == (40.0,)
    jam.ways[3].pts = [(12.5, 0.0, 5)]                 # 3 が手前へ出て行くなら、どちらへも出られる
    assert cart_jam._exits(w, jam, w.carts[2], (12.5, 20.0)) == (0.0, 40.0)


# ===== よける =====
@pytest.mark.parametrize("training, n", [("vsp30", 1), ("vsp25", 0)])
def test_people_step_aside_only_where_two_carts_can_pass(training, n):
    w, _phys_ = _world(training)
    x = 10.7 if training == "vsp30" else X4            # 畝間 3.0 m の畝間 4 は、中心 12・面 12 ± 1.3
    _put(w, 0, (x, 10.5))
    _put(w, 1, (x, 10.3))
    cart_jam.passed(w, 0, (x, 10.0))
    assert (w.traffic.n_yield[1], w.traffic.hold_s[1]) == (n, 5.0 * n)
    _put(w, 1, (x, 11.0))
    cart_jam.passed(w, 0, (x, 10.0))
    assert w.traffic.n_yield[1] == n                   # まだ横に来ていない


# ===== 動かして見る =====
def test_small_field_with_help_in_narrow_alleys():
    r = f261.run_job(f261.Job("pair", "vsp20", n=12))
    assert (r["n_bad"], r["n_hard"], r["stalled"], r["timeout"]) == (0, 0, 0, 0), r["bad_first"]
    assert r["n_pair"] > 0 and r["max_home"] == 2 and r["depot_wait_s"] > 0.0
