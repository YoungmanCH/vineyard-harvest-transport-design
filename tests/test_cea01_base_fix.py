"""cea01 改訂 2（土台の修正）: 刻みの収束、足し算との一致、垣根の通路、保存、収穫速度の意味、待ちの記録。

計画 CEA/experiments/projects/01-crew-size/plan.md §9。
"""
from __future__ import annotations

import math
import random

import pytest

from src.config.loader import load_setup, load_training_specs
from src.config.schema import ExperimentSpec
from src.domain import geometry, layout
from src.domain.condition import Condition
from src.domain.geometry import LanePitch
from src.domain.models.field import Coordinate, Field
from src.domain.training import get_topology
from src.domain.units import build_units
from src.experiment.runner import mode_setup, speed_setup, u_setup
from src.sim_rt import agents, engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, World

EXP = "cea01_crew_size"
GATE, HISTORY, SELF = "predictive_adaptive_reject", "predictive_adaptive", "self_transport"
W_SMALL, H_SMALL = 30.0, 40.0   # m  小さい圃場（テスト用）


def _phys(u: float = 0.0) -> ExperimentSpec:
    setup = load_setup(EXP, variant="A")
    return u_setup(speed_setup(mode_setup(setup, "adjacent"), setup.base_speed), u)


def _cond(training: str, w: float, h: float, n: int, r: int) -> Condition:
    spec = load_training_specs(EXP)[training]
    return Condition(name="t", scale="t", field=Field(W=w, H=h), N=n, R=r, training=spec)


def _run(cond: Condition, phys: ExperimentSpec, method: str, dt: float, *, u: float = 0.0,
         probe=None) -> tuple[World, Metrics]:
    """engine.run と同じ順で 1 試行を回す（毎 tick の後に probe を呼べるように、ここで回す）。"""
    w = runner.build_world(cond, phys, u=u, seed=0, harvest_mode="adjacent")
    clock, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    erec.capture(w, clock.t)
    while not engine.done(w) and clock.t < phys.rt.max_time:
        engine.step(w, phys, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, clock.t)
    return w, metrics(w, clock, erec.events)


# ===== 確かめ 1: 刻みの収束 =====

@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("method", [GATE, HISTORY, SELF])
def test_dt05_matches_dt005(training: str, method: str) -> None:
    u = 0.0 if method == SELF else 0.2
    phys, cond = _phys(u), _cond(training, W_SMALL, H_SMALL, 3, 1)
    _, a = _run(cond, phys, method, 0.5, u=u)
    _, b = _run(cond, phys, method, 0.05, u=u)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.mean_wait_s - b.mean_wait_s) <= 0.5


# ===== 確かめ 2: 足し算との一致（シミュレーターの外の答え） =====

def _manhattan(p: Coordinate, q: Coordinate) -> float:
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def _sum_single_picker(cond: Condition, phys: ExperimentSpec) -> float:
    """作業者 1 人・1 畝・ロボットなしの完了時間 [s] を、tick を使わずに足し算で出す。

    房を順に摘み、箱が満杯になるたびに拠点へ運んで降ろして戻る。最後の箱は拠点で終わる。1 畝だけの圃場なので、
    棚は 1 単位を手前から、垣根は面 0 を手前から・面 1 を奥から（畝の奥の端を回る）摘む。拠点は (0, 0)。
    """
    spec, h = cond.training, cond.field.H
    planting = layout.build_planting(cond, get_topology(spec.topology).vine_lines(cond))
    units = build_units(planting, cond)
    seq = list(units[0].bunches) + (list(reversed(units[1].bunches)) if len(units) > 1 else [])
    cap, vw = phys.crate.capacity, phys.picker.walk_speed_mean
    vc = vw * phys.picker.carry_speed_factor
    walk = sum(abs(a.y - b.y) for un in units for a, b in zip(un.bunches, un.bunches[1:]))
    d = walk / sum(b.mass for un in units for b in un.bunches)           # 房の間の道のり [m/kg]
    rate = cap / (3600.0 / phys.picker.harvest_rate - cap * d / vw)      # 摘んでいる間の速さ [kg/s]
    depot: Coordinate = (0.0, 0.0)
    t, pos, crate = 0.0, depot, 0.0
    for k, b in enumerate(seq):
        here: Coordinate = (b.x, b.y)
        if k > 0 and seq[k - 1].x != b.x:                                # 面を移る: 奥の端を回る
            t += ((h - pos[1]) + abs(b.x - pos[0]) + (h - b.y)) / vw
        else:
            t += _manhattan(pos, here) / vw
        pos, left = here, b.mass
        while left > 1e-12:
            amt = min(left, cap - crate)
            t += amt / rate
            crate, left = crate + amt, left - amt
            last = k == len(seq) - 1 and left <= 1e-12
            if crate >= cap - 1e-9 or last:
                trip = _manhattan(pos, depot)
                t += trip / vc + phys.picker.self_unload_time
                if not last:
                    t += trip / vw                                       # 最後の箱は戻らない
                crate = 0.0
    return t


@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_single_picker_matches_the_sum(training: str) -> None:
    phys = _phys()
    one_row = load_training_specs(EXP)[training].row_spacing             # 幅 = 畝間 → 畝が 1 本
    cond = _cond(training, one_row, H_SMALL, 1, 1)
    w, m = _run(cond, phys, SELF, 0.5)
    exact = _sum_single_picker(cond, phys)
    assert exact - 1e-6 <= m.makespan_s <= exact + 0.5 + 1e-6            # 終わりは tick の終わり（最大 0.5 s）
    assert w.pickers[0].pos == cond.field.depot                          # ③: 最後の箱は拠点で終わる


# ===== 確かめ 3: 垣根で樹冠を通り抜けない =====

@pytest.mark.parametrize("method", [HISTORY, SELF])   # History は全部の箱をロボットが受け取る
def test_nobody_goes_through_the_canopy(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    phys, cond = _phys(), _cond("vsp", W_SMALL, H_SMALL, 4, 2)
    rw = geometry.row_grid(cond.field.W, cond.training.row_spacing)[1]
    h = cond.field.H
    side = lambda x: math.floor(x / rw - 0.5)                            # 樹冠の線 (k+0.5)·rw のどちら側か
    aisle = lambda x: round(x / rw)
    bad: list[str] = []
    prev: list[Coordinate] = []
    handovers = [0]
    orig = agents._pickup

    def pickup(w: World, rid: int, phys_, budget: float) -> float:
        r = w.robots[rid]
        pid, before = r.serving, r.n_served
        used = orig(w, rid, phys_, budget)
        if r.n_served > before:
            handovers[0] += 1
            p = w.pickers[pid]
            if 0 < p.pos[1] < h and aisle(r.pos[0]) != aisle(p.pos[0]):
                bad.append(f"樹冠越しの受け渡し: ロボット {r.pos} 作業者 {p.pos}")
        return used

    monkeypatch.setattr(agents, "_pickup", pickup)

    def probe(w: World) -> None:
        now = [p.pos for p in w.pickers]
        for a, b in zip(prev, now):
            if 0 < a[1] < h and 0 < b[1] < h and side(a[0]) != side(b[0]):
                bad.append(f"人が畝の途中で樹冠を越えた: {a} → {b}")
        prev[:] = now
        for r in w.robots:
            if 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない: {r.pos}")

    _run(cond, phys, method, 0.5, probe=probe)
    assert bad == []
    assert method == SELF or handovers[0] > 0


# ===== 保存 =====

@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_time_and_mass_are_conserved(training: str) -> None:
    phys, cond = _phys(0.2), _cond(training, W_SMALL, H_SMALL, 3, 1)
    w, m = _run(cond, phys, GATE, 0.5, u=0.2)
    assert m.n_crates_eff == m.total_crates                              # 箱の記録の件数 = 箱数
    assert math.isclose(w.delivered_kg, sum(p.carried_kg for p in w.pickers), rel_tol=1e-9)
    for p in w.pickers:
        assert math.isclose(sum(p.phase_s.values()), m.makespan_s, abs_tol=1e-6)
        assert math.isclose(p.phase_s[P.PICKING], p.carried_kg / p.rate_kg_s, rel_tol=1e-6)
        assert p.credit_s == 0.0 and p.cur_wait_s == 0.0                 # 持ち越しと待ちが残らない


# ===== ②: 距離と道 =====

def _old_distance(a: Coordinate, b: Coordinate, h: float, rw: float) -> float:
    """直す前（a07eac1）の field_distance の式。"""
    if round(a[0] / rw - 0.5) == round(b[0] / rw - 0.5):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    return min(a[1] + b[1], (h - a[1]) + (h - b[1])) + abs(a[0] - b[0])


def test_row_lanes_behave_as_before() -> None:
    rng, rw, h = random.Random(0), 4.0, 100.0
    row = LanePitch(rw, "row")
    for _ in range(2000):
        a = (rng.uniform(0.0, 100.0), rng.uniform(0.0, h))
        b = (rng.uniform(0.0, 100.0), rng.uniform(0.0, h))
        assert geometry.field_distance(a, b, h, row) == geometry.field_distance(a, b, h, rw)
        assert geometry.field_distance(a, b, h, row) == _old_distance(a, b, h, rw)
        assert geometry.field_path(a, b, h, row) == geometry.field_path(a, b, h, rw)
    assert geometry.vehicle_lanes(row) is row                            # 棚のロボットは人と同じ道


def test_aisle_lanes_follow_the_aisles() -> None:
    lp, h = LanePitch(2.5, "aisle", wall=0.2), 100.0
    dist = geometry.field_distance
    assert dist((1.45, 10.0), (3.55, 12.0), h, lp) == pytest.approx(4.1)    # 同じ通路
    assert dist((3.55, 10.0), (3.95, 12.0), h, lp) == pytest.approx(22.4)   # 樹冠の表と裏
    assert geometry.in_canopy(3.75, lp) and not geometry.in_canopy(3.55, lp)
    v = geometry.vehicle_lanes(lp)
    assert geometry.field_path((0.0, 0.0), (3.55, 10.0), h, v) == (
        (0.0, 0.0), (2.5, 0.0), (2.5, 10.0), (3.55, 10.0))               # 通路の中心を走り、最後に横に寄る
    assert geometry.field_distance((2.5, 10.0), (3.55, 10.0), h, v) == pytest.approx(1.05)
    assert geometry.field_distance((2.5, 10.0), (3.95, 10.0), h, v) > 2.0   # 樹冠の向こうは受け渡しの距離を超える


# ===== ①: 収穫速度の意味 =====

@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_crate_time_is_3600_over_p_hat(training: str) -> None:
    phys, cond = _phys(), _cond(training, W_SMALL, H_SMALL, 2, 1)
    w = runner.build_world(cond, phys, u=0.0, seed=0, harvest_mode="adjacent")
    planting = layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))
    d = runner._walk_m_per_kg(planting, cond, w.lane_pitch)
    cap, rate = phys.crate.capacity, w.pickers[0].rate_kg_s
    assert d > 0.0
    assert cap / rate + cap * d / phys.picker.walk_speed_mean == pytest.approx(
        3600.0 / phys.picker.harvest_rate)


# ===== ④: 待ちの記録 =====

def test_wait_before_carrying_is_recorded() -> None:
    phys, cond = _phys(), _cond("overhead", W_SMALL, H_SMALL, 2, 1)
    w = runner.build_world(cond, phys, u=0.0, seed=0, harvest_mode="adjacent")
    p = w.pickers[0]
    p.phase, p.cur_wait_s, p.crate_kg = P.WAITING, 30.0, w.box_kg       # 前の tick から 30 s 待っている
    p.phase_s[P.WAITING] = 30.0
    agents.start_self_transport(w, 0)
    assert p.waits == [30.0] and p.cur_wait_s == 0.0 and p.phase is P.SELF_TO_DEPOT
    assert p.credit_s == 0.0                                             # 前からの待ちは持ち越さない


# ===== ⑤: 道の角で位置が道から外れない =====

def test_advance_never_leaves_the_path() -> None:
    """角の直前で歩みが 1e-9 m 以内だけ足りない時、角にぴったり止まり、次の区間の手前側へはみ出さない。"""
    from src.sim_rt import kinematics as kin
    h, rw = 40.0, 30.0 / 7
    start, target = (0.0, 18.5), (rw / 2, 19.25)                         # 拠点の列を上り、角 (0, 19.25) で横へ
    pos, arrived = kin.advance(start, target, h, 0.75 - 5e-10, rw)
    assert not arrived and pos == (0.0, 19.25)                           # 直す前は x が負（約 −5e-10）になった
    rng = random.Random(1)
    for _ in range(2000):
        a = (rng.uniform(0.0, 30.0), rng.uniform(0.0, h))
        b = (rng.uniform(0.0, 30.0), rng.uniform(0.0, h))
        path = geometry.field_path(a, b, h, rw)
        cut = rng.choice([sum(geometry.distance(p, q) for p, q in zip(path[:k], path[1:k + 1]))
                          for k in range(1, len(path))])                 # 角までの道のり
        pos, _ = kin.advance(a, b, h, max(0.0, cut - rng.uniform(0.0, 9e-10)), rw)
        assert any(min(p[0], q[0]) <= pos[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= pos[1] <= max(p[1], q[1])
                   for p, q in zip(path, path[1:]))                      # どれかの区間の上にいる
