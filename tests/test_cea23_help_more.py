"""cea15 F23: 終盤の手伝いを、追従・人が運転する運搬車・2 箱運びと一緒に使う。期待値は、計画書 F23 §6。"""
from __future__ import annotations

import dataclasses

import pytest

from run_cea22_f22 import GATE_PAIRS, GROUND_PAIRS, HARD, BunchProbe
from src.config.loader import load_setup, load_training_specs
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.sim_rt import agents, engine, handcart, haul, helping, runner, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, World
from tests import _world15 as W
from tests import test_cea14_cart_transport as C14
from tests import test_cea15_two_crates as C10
from tests.monitor15 import Monitor, rules_from
from tests.test_cea22_help_traffic import L, RT, _scene, _up

F1, F2 = "follow_f1", "follow_f2"
SMALL = dict(name="t", scale="t", field=Field(W=30.0, H=40.0), N=4)


def with_help(phys):
    """終盤の手伝いあり（12 の下限の値）の物理。"""
    pk = phys.picker
    return phys.model_copy(update={"picker": pk.model_copy(
        update={"help": pk.help.model_copy(update={"enabled": True})})})


def run(phys, training, method: str, r: int, dt: float, probes=()):
    """小さい圃場を終わりまで回す（runner.run_condition_world と同じ確かめを通す）。"""
    w = runner.build_world(Condition(R=r, training=training, **SMALL), phys, u=0.1, seed=0, harvest_mode="adjacent")
    pol = get_policy(method)
    helping.check(w, phys, pol)
    agents.check_carry(w, phys)
    runner.check_traffic_policy(w, pol)
    handcart.check(w, phys, pol)
    haul.check(w, phys, pol)
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < 4e5 and not (w.traffic is not None and w.traffic.stalled):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        for one in probes:
            one(w, c.t)
    erec.finalize(w, c.t)
    assert engine.done(w)
    total = sum(b.mass for u in w.board.units for b in u.bunches)
    assert w.delivered_kg == pytest.approx(total, abs=1e-6)
    return w, metrics(w, c, erec.events)


# ===== 手計算の場面 =====
def _finished(on: bool = True):
    """人 0 は最後の房を摘み終えた所。人 1 は 17 房が残る。"""
    w, phys = _scene((L, ((20.0, 1.0),)), (RT, _up(21, 18)), on)
    w.pickers[0].pick_left = 0.0
    w.pickers[1].i, w.pickers[1].pos = 1, (RT, 22.0)
    return w, phys


def test_a_crate_is_not_the_last_while_someone_can_be_helped() -> None:
    """§6 の 1。"""
    w, phys = _finished()
    assert agents.more_to_pick(w, 0, phys) is True and agents.more_to_pick(w, 0) is False
    w.pickers[0].last_box_out = True
    assert agents.more_to_pick(w, 0, phys) is False
    w, phys = _finished(on=False)
    assert agents.more_to_pick(w, 0, phys) is False


def test_a_picker_moves_to_help_with_the_full_crate_in_hand() -> None:
    """§6 の 2。"""
    w, phys = _finished()
    p = w.pickers[0]
    p.held_n, p.held_kg, p.crate_kg = 1, 10.0, 4.0
    agents._pick(w, 0, phys, 0.5)
    assert (p.phase, p.held_n, p.held_kg, p.crate_kg, len(p.seq)) == (P.MOVING, 1, 10.0, 4.0, 8)


def test_a_helper_counts_as_one_of_the_partners_group() -> None:
    """§6 の 3。"""
    t = C14.one(C14.R.all_trials(load_setup(C14.EXP), load_training_specs(C14.EXP)), "B_base")
    t = dataclasses.replace(t, phys=with_help(t.phys))
    w = runner.build_world(Condition(R=1, training=t.cond.training, **SMALL), t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    w.board.taken[:] = [True] * len(w.board.taken)
    w.pickers[2].phase = w.pickers[3].phase = P.DONE                       # 手伝う相手を、人 1 だけにする
    hs, p, q = w.haul, w.pickers[0], w.pickers[1]
    hs.cur[:] = [0, 1, 1, 1]
    assert haul.team_group(w) == 0
    p.seq, p.i, p.pos, p.phase, p.pick_left, p.crate_kg = (Bunch(L, 20.0, 1.0),), 0, (L, 20.0), P.PICKING, 0.0, 1.0
    q.seq, q.i, q.pos, q.phase, q.pick_left = (Bunch(RT, 21.0, 3.0), Bunch(RT, 22.0, 3.0), Bunch(RT, 23.0, 2.5)), 0, (RT, 21.0), P.PICKING, 3.0
    agents._pick(w, 0, t.phys, 0.5)
    assert w.help_partner[0] == 1 and len(p.seq) == 1
    assert hs.cur == [1, 1, 1, 1] and haul.team_group(w) == 1
    assert (haul._direction(w, 0), haul._direction(w, 1)) == (-1.0, 1.0)


# ===== 小さい圃場 =====
def _two_crates(case: str, training: str, dt: float, probes=()):
    setup = load_setup(C10.EXP)
    c = next(x for x in setup.two_crates.cases if x.name == case)
    s = with_help(C10.tree_setup(C10.run.case_setup(setup, c), "adjacent", setup.base_speed, 0.1, 1))
    return run(s, load_training_specs(C10.EXP)[training], c.method, 1, dt, probes)


@pytest.mark.parametrize("case, training", [("self_kg10_x2", "overhead"), ("self_kg10_x2", "vsp"), ("gate_kg10_x2", "overhead")])
def test_two_crates_with_help(case: str, training: str) -> None:
    """§6 の 4。"""
    bad, watch = C10._watch(2)
    bunch = BunchProbe(bad)
    w, m = _two_crates(case, training, 0.5, (lambda w, t: watch(w), bunch))
    assert bad == [] and m.n_help >= 1
    assert all(p.held_n == 0 and p.crate_kg == 0.0 for p in w.pickers)
    if case.startswith("self"):
        _, fine = _two_crates(case, training, 0.05)
        assert m.makespan_s == pytest.approx(fine.makespan_s, rel=1e-3) and m.n_help == fine.n_help


@pytest.mark.parametrize("method", [F1, F2])
@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_following_with_help(method: str, training: str) -> None:
    """§6 の 5（混雑なし。積載 2 箱）。"""
    exp, bad = "cea09_pair", []
    setup = load_setup(exp)
    s = with_help(C10.tree_setup(setup, "adjacent", setup.base_speed, 0.1, 2))
    _, m = run(s, load_training_specs(exp)[training], method, 4, 0.5, (BunchProbe(bad),))
    assert bad == [] and m.n_help >= 1


@pytest.mark.parametrize("method, body, training", [(F1, *p) for p in GATE_PAIRS[:4]] + [(F2, *p) for p in GROUND_PAIRS[:4]])
def test_following_with_help_in_traffic(method: str, body: str, training: str) -> None:
    """§6 の 5（混雑あり）。"""
    phys = with_help(W.phys_real(body, "kg10"))
    seen: dict = {}
    bad: list = []

    def probe(w: World, t: float) -> None:
        if not seen:
            seen["mon"], seen["bunch"] = Monitor(rules_from(w, phys)), BunchProbe(bad)
        for one in seen.values():
            one(w, t)

    w, m = run(phys, W.cond(training).training, method, 4, 0.5, (probe,))
    got = seen["mon"].summary()
    assert bad == [] and {k: got[k] for k in HARD} == dict.fromkeys(HARD, 0), got["first"]
    assert m.n_help >= 1 and not w.traffic.stalled


@pytest.mark.parametrize("body, training", GATE_PAIRS[:4])
def test_two_crates_in_traffic_with_help(body: str, training: str) -> None:
    """§6 の 6。"""
    phys = with_help(W.phys_real(body, "kg10"))
    phys = phys.model_copy(update={"picker": phys.picker.model_copy(update={"self_carry_crates": 2})})
    seen: dict = {}
    bad, watch = C10._watch(2)

    def probe(w: World, t: float) -> None:
        if not seen:
            seen["mon"], seen["bunch"] = Monitor(rules_from(w, phys)), BunchProbe(bad)
        for one in seen.values():
            one(w, t)
        watch(w)

    w, m = run(phys, W.cond(training).training, "predictive_adaptive_reject", 2, 0.5, (probe,))
    got = seen["mon"].summary()
    assert bad == [] and {k: got[k] for k in HARD} == dict.fromkeys(HARD, 0), got["first"]
    assert m.n_help >= 1 and not w.traffic.stalled and 0 < m.n_self_trips < m.n_self


@pytest.mark.parametrize("level,training,crate,seed", [
    ("A_base", "vsp_r25", "kg20", 0), ("A_base", "vsp_r20", "kg10", 1), ("A_base", "overhead", "kg10", 0),
    ("B_base", "vsp_r25", "kg20", 1), ("B_k10", "vsp_r20", "kg20", 4), ("B_k17", "vsp_r25", "kg10", 2),
    ("B_base", "overhead", "kg20", 0), ("C_base", "vsp_r25", "kg20", 1),
])
def test_the_driven_cart_with_help(level: str, training: str, crate: str, seed: int, monkeypatch) -> None:
    """§6 の 7。"""
    t = C14.one(C14.R.all_trials(load_setup(C14.EXP), load_training_specs(C14.EXP)), level, training, crate)
    t = dataclasses.replace(t, phys=with_help(t.phys))
    worlds: list[World] = []
    build = runner.build_world
    monkeypatch.setattr(runner, "build_world", lambda *a, **k: worlds.append(build(*a, **k)) or worlds[-1])
    got = C14.watch(t, Field(W=30.0, H=30.0), 4, seed)
    assert all(v == 0 for v in got.values()), {k: v for k, v in got.items() if v}
    assert len(worlds[0].help_log) >= 1
