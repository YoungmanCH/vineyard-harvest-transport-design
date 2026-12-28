"""cea15 F24: 通れない所（21）を、手伝い・畝に置く・追従・2 箱運び・自分で運ぶだけ・ほかの配車・担当の固定・中間通路・
横切れない棚と、一緒に使う（計画書 F24 §6 の手計算）。

小さい世界は test_cea21_moves と同じ: 垣根の通路 2（面 x = 3.3・中心 4.0）、畝の長さ 100 m、拠点 (0, 0)、y = 30 と 50 に
「ロボットだけ通れない所」。箱 10 kg、歩く 1 m/s、箱を持って 0.5 m/s、ロボット 0.5 m/s、交換・荷下ろし 10 s、付く距離 2 m。
"""
from __future__ import annotations

import dataclasses
import heapq
import math
import random
from types import SimpleNamespace

import pytest

import run_cea24_f24 as f24
from src.domain import blocks, geometry
from src.domain.condition import BlocksSpec
from src.domain.models.bunch import Bunch
from src.domain.training import lane_pitch_of
from src.domain.units import order_by_parts
from src.sim_rt import agents, engine, predict, runner, traffic, transport_choice
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, RobotRT
from src.sim_rt.traffic import core, early
from tests import _world15 as W
from tests import test_cea21_f21 as F21
from tests import test_cea21_moves as M

SIDE, X, LOW, HOME = M.SIDE, M.X, M.LOW, M.HOME       # LOW = (3.3, 30 − SIDE)、HOME = (3.3, 38)
TOP = (X, 50.0 + SIDE)
FACE = F21.FACE


def _phys(cap: int = 1, bins: int = 2, drop: float = 10.0) -> SimpleNamespace:
    phys = M._phys()
    phys.picker.self_carry_crates, phys.picker.drop_time, phys.robot.bin_capacity = cap, drop, bins
    return phys


# ===== 道: 中間通路と、横切れない棚 =====
def _lp(kind="aisle", **kw) -> geometry.LanePitch:
    wall = 0.2 if kind == "aisle" else 0.0
    return geometry.LanePitch(2.5 if kind == "aisle" else 4.0, kind, wall, **{"last": 5, **kw})


def test_handovers_with_a_cross_aisle():
    lp = _lp(aisles=(20.0,), blocks=((2, 10.0), (2, 15.0), (2, 30.0)), center=True)
    assert geometry.handovers((5.0, 12.0), 40.0, lp) == ((5.0, 10.0 - SIDE), (5.0, 15.0 + SIDE))    # 10 と 15 の間には線が無い
    assert geometry.handovers((5.0, 14.0), 40.0, lp) == ((5.0, 15.0 + SIDE), (5.0, 10.0 - SIDE))    # 近い方が先
    for y in (5.0, 10.0, 18.0, 20.0, 25.0, 35.0):                                                   # 枕地か、中間通路から入れる
        assert geometry.handovers((5.0, y), 40.0, lp) == ((5.0, y),)
    none = _lp(blocks=((2, 10.0), (2, 15.0), (2, 30.0)), center=True)                               # 中間通路が無ければ、21 と同じ
    assert geometry.handovers((5.0, 18.0), 40.0, none) == ((5.0, 10.0 - SIDE), (5.0, 30.0 + SIDE))


def test_ways_with_a_cross_aisle():
    one = _lp(aisles=(20.0,), blocks=((2, 10.0),), center=True)
    # 5 下りる + 隣の通路へ 2.5 + 20 上る + 2.5 戻る + 5 下りる
    assert geometry.field_distance((5.0, 5.0), (5.0, 15.0), 40.0, one) == pytest.approx(35.0)
    # 下の間は通路 1・上の間は通路 3 だけが近くで空いている: 縦 5 + 40 + 5、横 2.5 + 5 + 2.5
    two = _lp(aisles=(20.0,), blocks=((1, 30.0), (2, 10.0), (2, 30.0), (3, 10.0), (4, 5.0), (0, 5.0)), center=True)
    assert geometry.field_distance((5.0, 5.0), (5.0, 35.0), 40.0, two) == pytest.approx(60.0)


def test_ways_in_shelves_that_cannot_be_crossed():
    lp = _lp("row", blocks=((1, 20.0),))                       # 帯 1 は x = 4〜8
    assert geometry.field_distance((6.0, 5.0), (6.0, 35.0), 40.0, lp) == pytest.approx(54.0, abs=1e-6)   # 5 + 2 + 40 + 2 + 5
    shut = _lp("row", blocks=((1, 8.0), (1, 32.0)))
    assert geometry.handovers((6.0, 20.0), 40.0, shut) == ((6.0, 8.0 - SIDE), (6.0, 32.0 + SIDE))
    assert geometry.reachable((2.0, 20.0), 40.0, shut)
    with pytest.raises(ValueError):                             # 点の無い lane が 1 本も無い
        geometry.LanePitch(4.0, "row", blocks=((0, 5.0), (1, 5.0)), last=1)


def _dijkstra(p, q, H: float, lp: geometry.LanePitch) -> float:
    """線と通路の格子の上のいちばん短い道（計画書のコードを使わない比べる相手）。p・q は、通路の中（面か中心）の点。"""
    lines, pitch = [0.0, *lp.aisles, H], float(lp)
    aisle = lp.kind == "aisle"
    mid = [k * pitch if aisle else (k + 0.5) * pitch for k in range(lp.last + 1)]
    half = 0.0 if lp.center else pitch / 2 - max(lp.wall, 2e-9)
    lane = {}
    for k, c in enumerate(mid):
        for x in (c - half, c, c + half) if half else (c,):
            lane[round(x, 9)] = k
    for x, _y in (p, q):
        lane.setdefault(round(x, 9), min(range(len(mid)), key=lambda k: abs(mid[k] - x)))
    xs = sorted(lane)

    def free(k: int, y0: float, y1: float) -> bool:
        return not any(j == k and min(y0, y1) < b < max(y0, y1) for j, b in lp.blocks)

    near: dict = {}

    def join(a, b, d: float) -> None:
        near.setdefault(a, []).append((b, d))
        near.setdefault(b, []).append((a, d))

    for y in lines:
        for a, b in zip(xs, xs[1:]):
            join((a, y), (b, y), b - a)
    for x in xs:
        for y0, y1 in zip(lines, lines[1:]):
            if free(lane[x], y0, y1):
                join((x, y0), (x, y1), y1 - y0)
    for name, (x, y) in (("p", p), ("q", q)):
        up = next(i for i, c in enumerate(lines) if c > y)
        for c in (lines[up - 1], lines[up]):
            if free(lane[round(x, 9)], y, c):
                join(name, (round(x, 9), c), abs(y - c))
    if lane[round(p[0], 9)] == lane[round(q[0], 9)] and free(lane[round(p[0], 9)], p[1], q[1]):
        join("p", "q", abs(p[1] - q[1]) + abs(p[0] - q[0]))
    best, heap = {"p": 0.0}, [(0.0, 0, "p")]
    n = 0
    while heap:
        d, _, a = heapq.heappop(heap)
        if a == "q":
            return d
        if d > best[a]:
            continue
        for b, step in near.get(a, []):
            if d + step < best.get(b, math.inf) - 1e-12:
                best[b] = d + step
                n += 1
                heapq.heappush(heap, (d + step, n, b))
    raise AssertionError("着けない")


@pytest.mark.parametrize("kind,center", [("aisle", True), ("aisle", False), ("row", False)])
def test_ways_are_the_shortest_of_the_grid(kind, center):
    rng = random.Random(24)
    H, seen = 60.0, 0
    for _ in range(300):
        aisles = rng.choice([(), (30.0,), (20.0, 40.0)])
        pts = {(k, round(rng.uniform(1.0, H - 1.0), 3)) for k in rng.sample(range(6), rng.randint(1, 5))
               for _ in range(rng.randint(1, 3 if center or kind == "row" else 1))}
        pts = tuple(sorted(b for b in pts if all(abs(b[1] - c) > 1.0 for c in aisles)))
        if not pts:
            continue
        lp = _lp(kind, aisles=aisles, blocks=pts, center=center)
        pitch = float(lp)
        half = 0.0 if center else pitch / 2 - max(lp.wall, 0.3)
        ends = []
        while len(ends) < 2:
            k, y = rng.randrange(6), round(rng.uniform(1.0, H - 1.0), 3)
            c = k * pitch if kind == "aisle" else (k + 0.5) * pitch
            e = (c + rng.choice((-half, half)), y)
            if all(abs(y - z) > 1e-6 for z in (*aisles, *(b for _k, b in pts))) and geometry.reachable(e, H, lp):
                ends.append(e)
        assert geometry.field_distance(*ends, H, lp) == pytest.approx(_dijkstra(*ends, H, lp), abs=1e-6), (aisles, pts, ends)
        path = geometry.field_path(*ends, H, lp)
        assert path[0] == ends[0] and path[-1] == ends[1] and not geometry._crosses(path, lp)
        seen += 1
    assert seen > 200


def test_direct_way():
    lp = geometry.vehicle_lanes(M.LANES)                       # 台の値（通路 2 の 30・50）
    assert geometry.direct((4.0, 10.0), (X, 29.0), 100.0, lp)
    assert not geometry.direct((4.0, 10.0), (X, 31.0), 100.0, lp)                 # 入れない所
    assert not geometry.direct((4.0, 10.0), TOP, 100.0, lp)                       # 点の向こう。遠回りになる
    assert geometry.direct((4.0, 10.0), (X, 31.0), 100.0, 2.0)                    # 点の無い値


# ===== 通れない所の置き方 =====
def test_spots_keep_out_of_the_cross_aisle_band():
    got = blocks.place(12, 20, 100.0, 3, one_per_lane=False, aisles=(50.0,), aisle_width=30.0)
    assert len(got) == 12 and all(abs(y - 50.0) > 15.0 for _k, y in got)
    free = blocks.place(20, 20, 100.0, 3, one_per_lane=False)
    assert got[:3] == tuple(b for b in free if abs(b[1] - 50.0) > 15.0)[:3]                         # 同じ乱数の並びから、帯の物を飛ばす
    assert blocks.place(5, 20, 100.0, 3, one_per_lane=True, aisles=(), aisle_width=0.0) == blocks.place(
        5, 20, 100.0, 3, one_per_lane=True)
    blocks.checked(((1, 21.5),), 5, 40.0, one_per_lane=False, aisles=(20.0,), aisle_width=2.0)
    with pytest.raises(ValueError, match="横断用の通路の帯"):
        blocks.checked(((1, 21.0),), 5, 40.0, one_per_lane=False, aisles=(20.0,), aisle_width=2.0)   # 帯の端ちょうどは、帯の中


# ===== 担当の固定: 担当の畝を、点で分けて摘む =====
def _bunches(*cols) -> tuple[Bunch, ...]:
    return tuple(Bunch(x, y, 1.0) for x, ys in cols for y in ys)


def test_fixed_share_is_split_at_the_spot():
    seq = _bunches((3.95, (5.0, 15.0, 25.0, 35.0)), (6.05, (35.0, 25.0, 15.0, 5.0)))                # 通路 2 の左の面・右の面
    lp = geometry.LanePitch(2.5, "aisle", 0.2, blocks=((2, 20.0),), last=24)
    got = order_by_parts(seq, (3.95, 5.0), 40.0, lp, lp)
    # 左の下 → 向かいの下（2.1 m）→ 枕地を回って、右の上（50.8 m。左の上は 52.9 m）→ 向かいの上（2.1 m）
    assert [(b.x, b.y) for b in got] == [(3.95, 5.0), (3.95, 15.0), (6.05, 15.0), (6.05, 5.0),
                                         (6.05, 35.0), (6.05, 25.0), (3.95, 25.0), (3.95, 35.0)]
    assert sorted(map(id, got)) == sorted(map(id, seq))


def test_fixed_share_without_a_spot_in_it_is_untouched():
    lp = geometry.LanePitch(2.5, "aisle", 0.2, blocks=((9, 20.0),), last=24)
    seq = _bunches((3.95, (5.0, 35.0)), (6.05, (35.0, 5.0)), (3.95, (10.0, 30.0)))                  # 同じ列へ 2 度来る並びも
    assert order_by_parts(seq, (3.95, 5.0), 40.0, lp, lp) is seq


# ===== 箱ができた時: 配車が決めるまで、歩き出さない =====
def test_the_dispatcher_decides_before_the_picker_walks():
    w, phys = M._world(M._picker(HOME)), _phys()
    w.shut_first = True
    agents._ask(w, 0)
    p = w.pickers[0]
    assert (p.phase, p.undecided, p.home, p.hand, w.requests) == (P.WAITING, True, None, None, [])
    with pytest.raises(RuntimeError, match="決まっていない"):                                       # 決めない配車は、次の刻みで止まる
        agents.step_picker(w, 0, phys, 0.0, 0.5)
    p.cur_wait_s = p.wait_tick_s = p.phase_s[P.WAITING] = 0.3                                       # この刻みの残り 0.3 s
    agents.start_step_out(w, 0, TOP)
    assert (p.phase, p.undecided, p.home, p.hand, p.credit_s) == (P.STEP_OUT, False, HOME, TOP, 0.3)
    q = M._world(M._picker((X, 20.0)))                                                              # 入れる所では、今までどおり
    q.shut_first = True
    agents._ask(q, 0)
    assert q.pickers[0].phase is P.WAITING and not q.pickers[0].undecided and len(q.requests) == 1


# ===== 2 箱運び =====
def _full_in_the_gap(cap: int):
    w, phys = M._world(M._picker(HOME), [RobotRT(pos=(0.0, 0.0))]), _phys(cap)
    w.shut_first = True
    agents._ask(w, 0)
    return w, w.pickers[0], phys


def test_two_crate_estimates():
    w, p, phys = _full_in_the_gap(2)
    # 拠点まで 38 + 3.3 = 41.3 m。（41.3 ÷ 0.5 + 41.3 ÷ 1 + 10 × 2）÷ 2
    assert transport_choice.self_carry_time(w, phys, 0) == pytest.approx(71.95, abs=1e-9)
    w2, q, _bot = M._at_step()                                 # 渡す場所で待つ人は、元の場所へ戻る 8.000001 s を足す
    assert transport_choice.self_carry_time(w2, phys, 0) == pytest.approx(71.95 + 8.000001, abs=1e-9)


@pytest.mark.parametrize("service,phase", [(20.0, P.STEP_OUT), (63.0, P.STEP_OUT), (65.0, P.PICKING)])
def test_carrying_oneself_is_compared_before_going_to_the_step(monkeypatch, service, phase):
    # ロボットに渡す側 = max(歩く 16.000002, ロボットが来る service − 10) + 交換 10 + 戻る 8.000001:
    #   20 → 34.000003、63 → 71.000001（< 71.95）、65 → 73.000001（> 71.95）
    w, p, phys = _full_in_the_gap(2)
    at = []
    monkeypatch.setattr(transport_choice, "robot_service_time", lambda w, ph, pid, view=None: at.append(p.pos) or service)
    transport_choice.apply_reject_gate(w, phys)
    assert at == [LOW] and p.pos == HOME and not p.undecided   # 見積りは渡す場所で。位置は元のまま
    assert p.phase is phase
    if phase is P.PICKING:
        assert (p.held_n, p.crate_kg, p.home, p.hand, p.resumed) == (1, 0.0, None, None, 1)
    else:
        assert (p.held_n, p.crate_kg, p.home, p.hand, p.resumed) == (0, 10.0, HOME, LOW, 0)


def test_holding_a_crate_at_the_step_walks_back_first():
    w, p, _bot = M._at_step()
    phys = _phys(2)
    agents.self_carry(w, 0, phys)
    assert (p.phase, p.held_n, p.crate_kg, p.home, p.hand, p.resumed) == (P.STEP_BACK, 1, 0.0, HOME, None, 0)
    assert w.requests == []
    M._ticks(w, phys, 17)                                      # 8.000001 s
    assert p.phase is P.PICKING and p.pos == HOME and p.home is None and p.resumed == 1 and p.held_n == 1


# ===== 自分で運ぶだけ =====
def test_self_transport_does_not_go_to_the_step():
    w, p, phys = _full_in_the_gap(1)
    get_policy("self_transport").dispatch(w, phys, 0.0)
    assert (p.phase, p.home, p.hand, p.undecided, p.n_step_out) == (P.SELF_TO_DEPOT, HOME, None, False, 0)


# ===== 畝に置く =====
def test_a_crate_is_put_at_the_step_and_the_picker_walks_back():
    w, p, _bot = M._at_step()
    phys = _phys()
    agents.start_drop(w, 0, phys)
    assert [c.pos for c in w.ground] == [LOW] and (p.phase, p.busy_s, p.home) == (P.EXCHANGING, 10.0, HOME)
    M._ticks(w, phys, 20)
    assert p.phase is P.STEP_BACK and p.resumed == 0
    M._ticks(w, phys, 17)
    assert p.phase is P.PICKING and p.pos == HOME and p.resumed == 1
    w, p, _bot = M._at_step(pick_left=0.0)                     # 摘む物が無い人は、戻らない
    agents.start_drop(w, 0, phys)
    assert p.home is None
    M._ticks(w, phys, 21)
    assert p.phase is P.DONE and p.step_back_m == 0.0


def test_a_shifted_crate_stays_on_the_near_side_of_the_step():
    # 台（長さ 0.89）の横の範囲 0.445 + 0.5 = 0.945。台が y = 19.5 → 18.555〜20.445 には置けない
    for vb, want in ((((2, 20.0),), 18.554), (((9, 20.0),), 20.446)):      # 点が無ければ、近い 20.446（0.446 m 先）
        w = F21._w(vb=vb)
        W.enter(w, 0, (5.0, 19.5))
        W.place(w, 0, (FACE, 20.0 - SIDE))
        assert core.drop_pos(w, 0) == pytest.approx((FACE, want), abs=1e-9)


# ===== 追従 =====
def _pair(p, pos, **kw):
    r = RobotRT(pos=pos, **{**dict(phase=R.TO_PICKUP, mate=0, attached=False), **kw})
    return M._world(p, [r]), r


def test_where_the_following_robot_heads():
    for pos, kw, want in (((X, 20.0), {}, (X, 20.0)), ((X, 38.0), {}, LOW), ((X, 44.0), {}, TOP),
                          ((X, 38.0), dict(phase=P.STEP_OUT, hand=TOP, home=HOME), TOP),
                          (LOW, dict(phase=P.STEP_BACK, home=(X, 44.0)), TOP)):
        w, _r = _pair(M._picker(pos, **kw), (4.0, 10.0))
        assert agents.mate_spot(w, 0) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("pos,robot,kw,attached,want", [
    ((X, 29.0), (4.0, 30.0 - SIDE), {}, False, True),          # 0.999999 + 0.7 = 1.7 m
    ((X, 31.0), (4.0, 30.0 - SIDE), {}, True, False),          # 近くても、入れない区間の中
    ((X, 29.0), (4.0, 10.0), {}, True, True),                  # 離れていても、前から付いていて、遠回りせずに行ける
    ((X, 29.0), (4.0, 10.0), {}, False, False),
    (TOP, (4.0, 10.0), dict(phase=P.WAITING), True, False),    # 点の向こうへ出た
    ((X, 29.0), (4.0, 29.0), dict(phase=P.WAITING, crate_kg=0.0), True, False),    # F1 の帰りを待つ人
])
def test_when_the_robot_is_beside_its_partner(pos, robot, kw, attached, want):
    w, r = _pair(M._picker(pos, **kw), robot, attached=attached)
    assert agents.by_mate(w, 0, _phys()) is want
    r.busy_s = 1.0
    assert agents.by_mate(w, 0, _phys()) is False


@pytest.mark.parametrize("method,drop,kw,want", [
    ("follow_f1", 10.0, {}, TOP),                              # 上へ歩く 24.0 s。台は 1.4 s で着く。下は、台が 361 s
    ("follow_f2", 10.0, {}, TOP),                              # 下は、歩く 16.0 + 置く 10 = 26.0 s
    ("follow_f2", 5.0, {}, LOW),                               # 下は 21.0 s
    ("follow_f1", 10.0, dict(phase=R.TO_DEPOT), LOW),          # どちらでも待つ: 近い側
    ("follow_f2", 10.0, dict(bin_count=2), LOW),               # 満載の台は来ない: 26.0 と 34.0
])
def test_the_partner_goes_to_the_side_where_the_crate_leaves_sooner(method, drop, kw, want):
    w, _r = _pair(M._picker(HOME), (4.0, 52.0), **kw)
    got = get_policy(method)._side(w, _phys(drop=drop), 0)
    assert got == pytest.approx(want, abs=1e-12)


def _back_to_the_step(bins: int):
    """F1: 渡す場所で箱を持って 5 s 待った人のもとへ、(4, 20) の台が戻る。道のり 9.999999 + 0.7、付く距離まで 8.699999 m。"""
    p = M._picker(LOW, phase=P.WAITING, home=HOME, hand=LOW, cur_wait_s=5.0)
    w, r = _pair(p, (4.0, 20.0), bin_count=bins, carrying_kg=10.0 * bins)
    w.requests.append(agents.Request(0, LOW))
    return w, p, r


def test_f1_loads_the_crate_held_at_the_step_when_the_robot_arrives():
    w, p, r = _back_to_the_step(0)
    phys, pol = _phys(), get_policy("follow_f1")
    for k in range(34):                                        # 17 s では、まだ着かない（8.5 m）
        engine.step(w, phys, pol, 0.5 * k, 0.5)
    assert (p.phase, p.crate_kg, r.bin_count) == (P.WAITING, 10.0, 0) and r.load_on_return and r.wait_return
    engine.step(w, phys, pol, 17.0, 0.5)                       # 17.399998 s に着いて、載る。空きがあるので、人は戻る
    assert (p.phase, p.crate_kg, r.bin_count, r.attached) == (P.STEP_BACK, 0.0, 1, True)
    assert p.waits == [pytest.approx(5.0 + 17.399998, abs=1e-6)] and w.requests == [] and not r.load_on_return and not r.wait_return


def test_f1_waits_at_the_step_for_the_empty_crates_when_the_robot_leaves_full():
    w, p, r = _back_to_the_step(1)
    phys, pol = _phys(), get_policy("follow_f1")
    for k in range(35):
        engine.step(w, phys, pol, 0.5 * k, 0.5)
    assert (p.phase, p.crate_kg, r.bin_count, r.phase) == (P.WAITING, 0.0, 2, R.TO_DEPOT) and p.home == HOME and p.waits == []
    for k in range(35, 1000):
        if p.phase is not P.WAITING:
            break
        engine.step(w, phys, pol, 0.5 * k, 0.5)
    assert p.phase is P.STEP_BACK and p.home == HOME and r.bin_count == 0 and len(p.waits) == 1


def test_f2_puts_the_crate_at_the_step_when_the_robot_is_away():
    p = M._picker(LOW, phase=P.WAITING, home=HOME, hand=LOW)
    w, _r = _pair(p, (0.0, 0.0), phase=R.TO_DEPOT, bin_count=2, carrying_kg=20.0)
    get_policy("follow_f2").dispatch(w, _phys(), 0.0)
    assert p.phase is P.EXCHANGING and p.home == HOME and [c.pos for c in w.ground] == [LOW]


def test_the_waiting_gate_of_a_following_robot_is_one_it_can_reach():
    w = F21._w(vb=((2, 20.0),))                                # 相手は y = 32 から上へ摘む。摘み終えた側の入口（y = 0）からは、点を越える
    traffic.begin_tick(w, 0.5)
    F21._partner(w, 32.0, [32.0, 33.0])
    w.robots[0].mate, w.robots[0].goal = 0, (FACE, 32.0)
    d = early._early(w, w.traffic, 0, 2.0).D
    assert d[0] == 5.0 and d[1] > 20.0


# ===== 巡回型 =====
@pytest.mark.parametrize("phase,to", [(P.PICKING, 1), (P.STEP_OUT, 0), (P.WAITING, 0)])
def test_round_robin_visits_the_step_of_an_enclosed_picker(phase, to):
    kw = dict(hand=LOW, home=HOME) if phase is P.STEP_OUT else {}
    w = M._world(M._picker(HOME, phase=phase, **kw), [RobotRT(pos=(4.0, 30.0 - SIDE), phase=R.TO_PICKUP, serving=0)])
    w.pickers = (w.pickers[0], M._picker((X, 60.0)))
    pol = get_policy("round_robin")
    pol._order, pol._pos = [0, 1], {0: 0}
    pol.dispatch(w, _phys(), 0.0)
    assert w.robots[0].serving == to


@pytest.mark.parametrize("crowd,others_done,cars,want", [
    # 台 = (y, 前の担当)。人 0 は (3.7, 60)、台は x = 4.0。(担当, 相) を台の順に
    (True, True, ((40.0, 0), (50.0, 0)), ((None, R.RETURNING), (0, R.TO_PICKUP))),        # 近い台が残る
    (True, True, ((40.0, 0), (50.0, None)), ((0, R.TO_PICKUP), (None, R.RETURNING))),     # 前から向かう台が先（遠くても）
    (True, True, ((40.0, 0), (None, None)), ((0, R.TO_PICKUP), (None, R.IDLE))),          # 拠点の台は、拠点で待つ
    (True, True, ((None, None), (None, None)), ((0, R.TO_PICKUP), (None, R.IDLE))),       # 向かう台がいない: 1 台だけ出る
    (True, False, ((40.0, 0), (50.0, 0)), ((0, R.TO_PICKUP), (0, R.TO_PICKUP))),          # 残り 2 人: 今のまま
    (False, True, ((40.0, 0), (50.0, 0)), ((0, R.TO_PICKUP), (0, R.TO_PICKUP))),          # 混雑なし: 今のまま
])
def test_patrol_sends_one_robot_to_the_last_picker(crowd, others_done, cars, want):
    w = M._world(M._picker((X, 60.0)))
    w.pickers = (w.pickers[0], M._picker((X, 90.0), phase=P.DONE if others_done else P.PICKING))
    w.robots = tuple(RobotRT(pos=w.field.depot if y is None else (4.0, y), serving=pid,
                             phase=R.IDLE if pid is None else R.TO_PICKUP) for y, pid in cars)
    w.traffic = SimpleNamespace() if crowd else None
    pol = get_policy("round_robin")
    pol._order, pol._pos = [0, 1], {0: 1, 1: 1}                # 次に回るのは人 0
    pol.dispatch(w, _phys(), 0.0)
    assert tuple((r.serving, r.phase) for r in w.robots) == want


# ===== 担当の固定: 見込み =====
def test_forecasts_without_harvest_units():
    w, p, _bot = M._at_step()
    phys = _phys()
    w.board = None
    agents._pickup(w, 0, phys, 0.5)
    f = predict.forecast(w, phys, 0, 0.01)                     # 交換 10 + 戻る 8.000001 + 10 kg ÷ 0.01 + 渡す場所へ 16.000002
    assert f.dt == pytest.approx(1034.000003, abs=1e-6) and f.place == pytest.approx(LOW, abs=1e-12)
    assert predict._after_from(w, phys, 0, 0.01, 10.0, HOME) is None
    t = W.lane_world(W.phys_real("w060", "kg10"), "vsp_r25", 2)
    F21._partner(t, 32.0, [32.0, 33.0])                        # 箱の空き 5 kg、残りの房 2 kg
    t.board = None
    assert traffic.fill_s(t, t.traffic, 0) == pytest.approx(2.0 / W.RATE)


# ===== 使える組・止める組 =====
def test_which_dispatchers_decide_at_the_enclosed_section():
    two = SimpleNamespace(picker=SimpleNamespace(self_carry_crates=2), dispatch=SimpleNamespace(early="path"))
    for kw, want in ((dict(), False), (dict(phys=two), True), (dict(policy=get_policy("fifo")), False),
                     (dict(policy=get_policy("fifo"), phys=two), False), (dict(policy=get_policy("self_transport")), True),
                     (dict(policy=get_policy("follow_f1")), True), (dict(policy=get_policy("follow_f2")), True),
                     (dict(policy=get_policy("ground_oldest")), False)):
        a = M._args(**kw)
        runner.check_blocks(**a)
        assert a["w"].shut_first is want


# ===== 独立の確かめで、テストが無いと分かった場面 =====
def test_the_second_crate_made_in_the_gap_goes_straight_to_the_depot():
    w = M._world(M._picker(HOME, i=0, crate_kg=9.999, held_n=1, held_kg=10.0))          # 0.1 s 後に、2 箱めが満杯
    w.shut_first = True
    M._ticks(w, _phys(2), 1)
    p = w.pickers[0]
    assert (p.phase, p.undecided, p.home, p.hand, w.requests) == (P.SELF_TO_DEPOT, False, HOME, None, [])


@pytest.mark.parametrize("service,phase", [(71.0, P.WAITING), (73.0, P.STEP_BACK)])
def test_the_gate_can_change_its_mind_at_the_step(monkeypatch, service, phase):
    # 自分 71.95 + 8.000001 = 79.950001。ロボット側 = service + 戻る 8.000001 = 79.000001 と 81.000001
    w, p, bot = M._at_step()
    bot.serving = None
    monkeypatch.setattr(transport_choice, "robot_service_time", lambda *a, **k: service)
    transport_choice.apply_reject_gate(w, _phys(2))
    assert p.phase is phase and p.held_n == (phase is P.STEP_BACK) and p.home == HOME


def test_those_who_filled_first_decide_first(monkeypatch):
    w, _p, phys = _full_in_the_gap(2)
    w.pickers = (w.pickers[0], M._picker((X, 40.0), phase=P.WAITING, undecided=True))
    for p, s in zip(w.pickers, (0.1, 0.4)):
        p.cur_wait_s = p.wait_tick_s = p.phase_s[P.WAITING] = s
    order = []
    monkeypatch.setattr(transport_choice, "robot_service_time", lambda w, ph, pid, view=None: order.append(pid) or 20.0)
    transport_choice.apply_reject_gate(w, phys)
    assert order == [1, 0]


def _helped():
    """渡す場所にいる、摘む物の無い人 0 と、向かいの面（x = 4.7）の y = 60〜90 を摘む人 1。手伝いあり。"""
    p = M._picker(LOW, phase=P.WAITING, home=HOME, hand=LOW, pick_left=0.0)
    w, r = _pair(p, (4.0, 29.0), attached=True)
    seq = tuple(Bunch(4.7, y, 30.0) for y in (60.0, 70.0, 80.0, 90.0))
    w.pickers = (p, M._picker((4.7, 60.0), seq=seq, i=0, crate_kg=0.0, pick_left=30.0))
    phys = _phys()
    phys.picker.help = SimpleNamespace(enabled=True, min_share_kg=0.0, min_share_vines=0.0, min_pick_to_walk=0.0)
    return w, p, phys


def test_after_loading_with_nothing_left_the_picker_helps_from_the_step():
    w, p, phys = _helped()
    agents.start_load(w, 0, 0, phys, wait_for_return=False)
    assert p.home is None and p.phase is P.PICKING
    M._ticks(w, phys, 1)
    assert p.phase is P.MOVING and p.step_back_m == 0.0
    assert [e.walk_m for e in w.help_log] == [pytest.approx(60.000001 + 1.4, abs=1e-9)]      # 渡す場所から、相手の列の末尾へ


def test_forecast_of_help_starts_from_the_step(monkeypatch):
    w, p, phys = _helped()
    p.phase, p.busy_s, p.home, p.hand, p.crate_kg = P.EXCHANGING, 10.0, None, None, 0.0
    asked = []
    monkeypatch.setattr(predict, "_help_hop", lambda w, ph, pid, at, after: asked.append((at, after)) or ((4.7, 90.0), (4.7, 60.0)))
    f = predict.forecast(w, phys, 0, 0.01)                     # 交換 10 + 歩く 60.000001 + 1.4 + 10 kg ÷ 0.01。1 kg/m なので 10 m 先
    assert asked == [(LOW, 10.0)]
    assert f.dt == pytest.approx(1071.400001, abs=1e-6) and f.place == pytest.approx((4.7, 80.0), abs=1e-9)


def test_traffic_forecast_of_help_starts_from_the_step(monkeypatch):
    w = F21._w(vb=((2, 20.0),))
    F21._partner(w, 20.0 - SIDE, [12.0, 10.0])                 # 最後の房は y = 10。人は、渡す場所
    W.walker(w, 1, FACE, [35.0, 30.0], 3.0, 0.0)
    asked = []
    monkeypatch.setattr(core.helping, "plan_help", lambda w, pid, ph, pos, after: asked.append((pos, after)) or (1, 1))
    got = core._help_fill_s(w, W.phys_real("w060", "kg10"), 0, 10.0, 0.0, W.RATE)
    assert asked == [((FACE, 20.0 - SIDE), 0.0)] and got == pytest.approx(10.000001 / W.WALK + 3.0 / W.RATE)


def test_a_robot_left_behind_the_spot_goes_round_at_its_own_speed():
    w, r = _pair(M._picker(TOP, phase=P.WAITING), (4.0, 29.0), attached=True)
    agents._escort(w, 0, _phys(), 0.5)                         # 0.5 m/s × 0.5 s。手前の枕地の方へ下りる
    assert not r.attached and r.pos == pytest.approx((4.0, 28.75), abs=1e-9)


def test_a_spot_between_the_two_in_shelves_does_not_part_them_within_reach():
    # 棚の帯 1（x = 4〜8）の点 y = 20 をはさんで、台 (4.1, 19.9) と人 (4.1, 20.1)。端をよける道は 0.1 + 0.2 + 0.1 = 0.4 m
    w, r = _pair(M._picker((4.1, 20.1)), (4.1, 19.9), attached=True)
    w.lane_pitch = geometry.LanePitch(4.0, "open", blocks=((1, 20.0),), last=6)
    assert geometry.field_distance(r.pos, w.pickers[0].pos, 100.0, w.vehicle_pitch) == pytest.approx(0.4)
    assert not geometry.direct(r.pos, w.pickers[0].pos, 100.0, w.vehicle_pitch)
    assert agents.by_mate(w, 0, _phys())
    agents.step_robot(w, 0, _phys(), 0.5)                      # 前は「離れた → 着いた」を 1 刻みの中で繰り返して落ちた
    assert r.attached and r.pos == (4.1, 19.9)


def test_fixed_share_ties_and_split_only():
    cuts = geometry.LanePitch(2.5, "aisle", 0.2, blocks=((2, 20.0),), last=24)
    free = geometry.LanePitch(2.5, "aisle", 0.2)               # 「分けるだけ」: 道には点が無い
    got = order_by_parts(_bunches((3.95, (5.0, 15.0, 25.0))), (3.95, 10.0), 40.0, cuts, free)
    assert [b.y for b in got] == [5.0, 15.0, 25.0]             # 両端とも 5 m: 前の端から
    got = order_by_parts(_bunches((3.95, (30.0, 10.0))), (3.95, 20.0), 40.0, cuts, free)
    assert [b.y for b in got] == [30.0, 10.0]                  # どちらの区切りも 10 m: 前の区切りから


def test_one_spot_for_people_per_band_in_shelves_that_cannot_be_crossed():
    spec = BlocksSpec("both", at=((1, 10.0), (1, 30.0)))
    row = dataclasses.replace(f24.setup(f24.Job("t", f24.GATE, "both", training="row"))[0], blocks=spec)
    with pytest.raises(ValueError):
        lane_pitch_of(row)
    lane_pitch_of(dataclasses.replace(row, training=dataclasses.replace(row.training, robot_cross_rows=True)))


# ===== 通しで動かす（台本の 1 本と同じ見張り。混雑 × 横切れない棚は、221 本に無いので、ここで見る） =====
@pytest.mark.parametrize("job", [
    f24.Job("t", f24.F1, "robot", help=True),
    f24.Job("t", f24.F2, "robot", traffic=True),
    f24.Job("t", f24.GATE, "both", mode="zone"),
    f24.Job("t", f24.GATE, "robot", training="row", traffic=True),
    f24.Job("t", f24.GROUND, "both", training="row", traffic=True),
    f24.Job("t", f24.GROUND, "robot", aisle=True),
], ids=["f1", "f2_traffic", "zone", "row_traffic", "row_traffic_ground", "aisle"])
def test_small_fields_run_to_the_end_with_nothing_impossible(job):
    row = f24.run_job(job)
    assert (row["n_bad"], row["stalled"], row["timeout"]) == (0, 0, 0), row["bad_first"]
    assert (row["n_out"] > 0) == (job.kind == "robot")


def test_the_script_makes_221_trials():
    assert [len(make()) for make, _n in f24.PARTS.values()] == [n for _m, n in f24.PARTS.values()] == [130, 7, 80, 4, 3]   # 221 ＋ (c6) の 3
    assert len(f24.carriers()) == 13
