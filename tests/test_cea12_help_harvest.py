"""cea12（終盤の手伝い・畝間）: 設定、相手と分け目の決め方、列の差し替え、使えない組み合わせ、記録と集計、
動かして確かめる 4 つ（手伝いなしが今までと同じ・足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/12-help-harvest/plan.md。期待値は計画書 §6.12 の手計算。
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

import run_cea12_help_harvest as run12
from run_cea12_help_harvest import HelpCell, HelpRun, cells_of, level_setup
from src.analysis.kappa import KappaCellAgg, aggregate
from src.config.loader import load_report, load_setup, load_training_specs, load_yaml, report_path, setup_path
from src.config.schema import Cea12Setup, HelpParams, HelpReportSpec, KappaReportSpec
from src.domain import geometry
from src.domain import helping as rule
from src.domain.condition import Condition, DepotSpec
from src.domain.helping import Candidate
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.experiment.kappa_sweep import KappaCell, KappaRun, KappaTheory, grid_setup, tree_setup
from src.experiment.records import check_columns
from src.sim_rt import agents, engine, helping, policy, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import GroundOldest, get_policy
from src.sim_rt.state import HelpEvent, P, PickerRT, RobotRT, UnitBoard, World
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea12_help_harvest"
EXP08 = "cea08_field_inputs"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"
BASE = ["overhead", "vsp"]
ROWS = {"overhead": 4.0, "vsp": 2.5, "overhead_r25": 2.5, "overhead_r30": 3.0, "overhead_r60": 6.0,
        "vsp_r20": 2.0, "vsp_r30": 3.0, "vsp_r35": 3.5}                 # 仕立て → 畝間 [m]（計画 §3）


# ===== 設定 =====
def test_setup_is_cea08_base_with_help_levels():
    s, s08 = load_setup(EXP), load_setup(EXP08)
    assert isinstance(s, Cea12Setup)
    for name in ("robot", "crate", "dispatch", "breaks", "conditions", "kappa", "methods", "harvest_modes",
                 "base_speed", "robot_speed_levels", "u_levels", "rt", "output_formats"):
        assert getattr(s, name) == getattr(s08, name), name
    assert s.picker.model_dump(exclude={"help"}) == s08.picker.model_dump(exclude={"help"})
    assert s.picker.help == HelpParams(enabled=False, min_share_kg=0.5, min_share_vines=1.0, min_pick_to_walk=1.0)
    assert s08.picker.help == HelpParams() and not s08.picker.help.enabled      # 書かない設定は、手伝いなし
    assert s.trainings == list(ROWS)
    assert [(lv.name, lv.enabled, lv.trainings) for lv in s.help_sweep.levels] == [
        ("off", False, BASE), ("on", True, list(ROWS))]
    per = len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.methods) * s.rt.n_reps
    assert per == 48 and sum(len(lv.trainings) for lv in s.help_sweep.levels) * per == 480   # 試行数（計画 §3）


def test_trainings_differ_from_the_base_only_in_row_spacing():
    tr, tr08 = load_training_specs(EXP), load_training_specs(EXP08)
    assert set(tr) == set(ROWS)
    for name in BASE:
        assert tr[name] == tr08[name]
    for name, spacing in ROWS.items():
        base = tr[name.split("_")[0]]
        assert tr[name] == replace(base, name=name, row_spacing=spacing)


@pytest.mark.parametrize("change,word", [
    (lambda d: d["help_sweep"]["levels"].append(dict(d["help_sweep"]["levels"][0])), "重複"),
    (lambda d: d["help_sweep"]["levels"][0].update(trainings=["overhead", "nashi"]), "trainings に無い"),
    (lambda d: d["help_sweep"]["levels"][0].update(trainings=["vsp", "vsp"]), "重複"),
    (lambda d: d["kappa"].update(robots=[]), "台数"),
    (lambda d: d["picker"]["help"].update(enabled=True), "help_sweep.levels が決める"),
])
def test_setup_values_are_checked(change, word):
    raw = load_yaml(setup_path(EXP))
    Cea12Setup(**raw)                                                    # そのままなら通る
    change(raw)
    with pytest.raises(ValueError, match=word):
        Cea12Setup(**raw)


def test_level_setup_switches_help_and_trainings_only():
    s = load_setup(EXP)
    off, on = (level_setup(s, lv) for lv in s.help_sweep.levels)
    assert (off.picker.help.enabled, off.trainings) == (False, BASE)
    assert (on.picker.help.enabled, on.trainings) == (True, list(ROWS))
    assert s.picker.help.enabled is False and s.trainings == list(ROWS)  # 元は変えない
    for lv in (off, on):
        assert lv.picker.model_dump(exclude={"help"}) == s.picker.model_dump(exclude={"help"})
        assert lv.picker.help.model_dump(exclude={"enabled"}) == s.picker.help.model_dump(exclude={"enabled"})
        assert (lv.robot, lv.kappa, lv.methods, lv.conditions, lv.rt) == (s.robot, s.kappa, s.methods, s.conditions, s.rt)


def test_report_columns_cover_cea08_and_add_the_help_columns():
    report = load_report(EXP, HelpReportSpec)
    runs, cells = report.columns.runs, report.columns.cells
    check_columns({"runs": (runs, HelpRun), "cells": (cells, HelpCell)})
    ref = load_report(EXP08, KappaReportSpec).columns
    assert runs[:2] == ["help", "row_spacing"] and runs[2:2 + len(ref.runs)] == ref.runs
    assert runs[2 + len(ref.runs):] == ["n_help", "help_kg", "help_walk_m"]
    assert {"idle_per_picker_s", "move_per_picker_s", "picker_travel_m"} <= set(ref.runs)   # 歩き・手すきは 08 の列（15-2 の記録）にある
    assert cells[:2] == ["help", "row_spacing"] and cells[2:2 + len(ref.cells)] == ref.cells
    assert cells[2 + len(ref.cells):] == ["n_help", "help_share", "help_walk_m"]
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(runs + cells)   # 式の列は出さない


# ===== 相手と分け目の決め方（純関数。計画 §6.12.1） =====
def _c(masses, rate=0.1, walk=0.0, meet=math.inf, pid=0) -> Candidate:
    return Candidate(pid=pid, masses=tuple(masses), rate_kg_s=rate, walk_s=walk, meet_s=meet)


@pytest.mark.parametrize("cand,helper,expect", [
    (_c([1.0] * 10, walk=10.0), 0.1, 4.5),            # (10 − 0.1 × 10) × 0.1 ÷ 0.2
    (_c([1.0] * 10, walk=10.0), 0.3, 6.75),           # (10 − 1) × 0.3 ÷ 0.4
    (_c([1.0] * 10, walk=20.0), 0.1, 4.0),            # (10 − 2) ÷ 2
    (_c([1.0] * 10, walk=200.0), 0.1, 0.0),           # 歩く間に相手が摘み切る（負 → 0）
])
def test_share_is_the_amount_that_ends_both_at_the_same_time(cand, helper, expect):
    assert rule.share_kg(cand, helper) == pytest.approx(expect, abs=1e-12)
    assert cand.remaining_s == pytest.approx(100.0, abs=1e-9)


@pytest.mark.parametrize("cand,helper,floor,ratio,expect", [
    (_c([1.0] * 10, walk=10.0), 0.1, 0.5, 1.0, 6),                # 目安 4.5 → 末尾から 4 房（4.0 ≤ 4.5 < 5.0）
    (_c([1.0] * 10, walk=20.0), 0.1, 0.5, 1.0, 6),                # 目安 4.0 ちょうど → 4 房を取る
    (_c([1.0] * 10, walk=20.0), 0.1, 4.0, 1.0, 6),                # 下限 4.0 と同じ → 手伝う
    (_c([1.0] * 10, walk=20.0), 0.1, 4.5, 1.0, None),             # 下限 4.5 より小さい
    (_c([1.0] * 10, walk=20.0), 0.1, 0.5, 2.0, 6),                # 摘む 40 s = 歩く 20 s × 2.0 → 手伝う
    (_c([1.0] * 10, walk=20.0), 0.1, 0.5, 2.1, None),             # 摘む 40 s < 歩く 20 s × 2.1
    (_c([1.0] * 10, walk=20.0, meet=60.0), 0.1, 0.5, 1.0, 6),     # 歩く 20 + 摘む 40 = 合流 60 → 手伝う
    (_c([1.0] * 10, walk=20.0, meet=59.9), 0.1, 0.5, 1.0, None),  # 合流の方が早い
    (_c([5.0, 0.4]), 0.1, 0.1, 1.0, 1),                           # 目安 2.7 → 末尾の 0.4 だけ
    (_c([0.4, 5.0]), 0.1, 0.1, 1.0, None),                        # 目安 2.7 < 末尾の 5.0 → 1 房も取れない
    (_c([0.1, 0.1]), 10.0, 0.1, 1.0, 1),                          # 目安 0.198 でも、相手の今の房（先頭）は取らない
    (_c([3.0]), 0.1, 0.1, 1.0, None),                             # 今の房だけ
])
def test_split_takes_whole_bunches_from_the_tail(cand, helper, floor, ratio, expect):
    assert rule.split_index(cand, helper, floor, ratio) == expect


def test_choose_takes_the_longest_remaining_then_the_shortest_walk_then_the_lowest_number():
    long_, short = _c([1.0] * 10, pid=3), _c([1.0] * 6, pid=1)
    assert rule.choose([short, long_], 0.1, 0.5, 1.0) == (3, 5)                    # 残りの長い人。目安 5.0 → 5 房
    near, far = _c([1.0] * 10, walk=5.0, pid=4), _c([1.0] * 10, walk=9.0, pid=2)
    assert rule.choose([far, near], 0.1, 0.5, 1.0) == (4, 6)                       # 同じ残り → 歩く時間の短い人
    assert rule.choose([_c([1.0] * 10, pid=7), _c([1.0] * 10, pid=5)], 0.1, 0.5, 1.0) == (5, 5)   # 同じ → 番号
    blocked = _c([1.0] * 10, walk=20.0, meet=30.0, pid=0)
    assert rule.choose([blocked, short], 0.1, 0.5, 1.0) == (1, 3)                  # 分け目が決まらない人は飛ばす
    assert rule.choose([blocked], 0.1, 0.5, 1.0) is None and rule.choose([], 0.1, 0.5, 1.0) is None


# ===== 手組みの世界（棚の下を横切れる圃場。道のり = |dx| + |dy|。値は 2 進数でちょうど表せる。計画 §6.12.2） =====
LP = geometry.LanePitch(4.0, "open")
KX, HX = 2.0, 6.0                                     # 相手の畝の x・手伝う人の初めの房の x
ROW = tuple(Bunch(KX, float(y), 1.0) for y in range(1, 21))     # 相手の畝: 1 kg の房が y = 1 … 20 に 20 個
OWN = (Bunch(HX, 1.0, 2.0),)                          # 手伝う人が初めに摘む 2 kg の房


def _hp(on: bool = True, kappa: int = 5):
    """歩く 1 m/s・摘む 0.125 kg/s・箱 100 kg（満杯にならない）・置く 10 s。手伝いの下限は設定と同じ値。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=4.5, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=10.0, drop_time=10.0,
                               help=SimpleNamespace(enabled=on, min_share_kg=0.5, min_share_vines=1.0,
                                                    min_pick_to_walk=1.0)),
        crate=SimpleNamespace(capacity=100.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _unit(key: int, bunches: tuple[Bunch, ...]) -> HarvestUnit:
    return HarvestUnit((key, 0), bunches, (bunches[0].x, bunches[0].y), (bunches[-1].x, bunches[-1].y))


def _picking(seq: tuple[Bunch, ...], **kw) -> PickerRT:
    """列の最初の房の所で、その房を摘み始める人。"""
    return PickerRT(pos=(seq[0].x, seq[0].y), seq=seq, pick_left=seq[0].mass, phase=P.PICKING,
                    rate_kg_s=0.125, **kw)


def _hand_world(*pickers: PickerRT, free: tuple[HarvestUnit, ...] = (), vine_kg: float = 2.0) -> World:
    """作業者 0 が手伝う人、1 が相手。房の間の歩きは 1 s/kg（房 1 kg・間隔 1 m・歩く 1 m/s）で、進む速さは 1/9 kg/s。"""
    units = (_unit(0, OWN), _unit(1, ROW), *free)
    return World(field=Field(8.0, 40.0), box_kg=100.0, pickers=pickers, robots=(RobotRT(pos=(0.0, 0.0)),),
                 lane_pitch=LP, board=UnitBoard(units=units, taken=[True, True] + [False] * len(free)),
                 walk_s_per_kg=1.0, vine_kg=vine_kg)


def _steps(w: World, phys, n: int) -> None:
    c, pol = Clock(dt=0.5), GroundOldest()
    for _ in range(n):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()


def _times(p: PickerRT) -> tuple[float, float, float, float, float]:
    return tuple(p.phase_s[k] for k in (P.PICKING, P.MOVING, P.EXCHANGING, P.WAITING, P.DONE))


def test_helper_takes_the_tail_and_both_end_at_the_hand_computed_times():
    """16.0 s に作業者 0 が自分の房を摘み終え、相手（残り 18.125 kg）の末尾へ 23 m 歩いて 7 房を受け持つ。
    作業者 0 は 101.0 s に摘み終えて 111.0 s に終わり、相手は 116.0 s に摘み終えて 126.0 s に終わる。"""
    w = _hand_world(_picking(OWN), _picking(ROW))
    _steps(w, _hp(), 260)                                                # 130.0 s まで
    h, k = w.pickers
    assert w.help_log == [HelpEvent(t_end=16.5, helper=0, target=1, n=7, kg=7.0, walk_m=23.0, from_owner=True)]
    assert w.help_partner == {0: 1, 1: 0}
    assert k.seq == ROW[:13] and h.seq == tuple(reversed(ROW[13:]))      # 相手は y = 1 … 13、手伝う人は y = 20 → 14
    assert (h.phase, h.pos, h.crates, h.carried_kg) == (P.DONE, (KX, 14.0), 1, 9.0)       # 2 kg + 7 kg を 1 箱で
    assert (k.phase, k.pos, k.crates, k.carried_kg) == (P.DONE, (KX, 13.0), 1, 13.0)
    assert _times(h) == pytest.approx((72.0, 29.0, 10.0, 0.0, 19.0), abs=1e-9)   # 摘む 16 + 56・歩く 23 + 6・置く 10
    assert _times(k) == pytest.approx((104.0, 12.0, 10.0, 0.0, 4.0), abs=1e-9)   # 摘む 13 × 8・歩く 12・置く 10
    m = metrics(w, Clock(dt=0.5, t=130.0), ())
    assert (m.n_help, m.help_kg, m.help_walk_m) == (1, 7.0, 23.0)


def test_without_help_each_works_alone():
    """手伝いなし: 作業者 0 は 16.0 s に端数の箱を出して 26.0 s に終わり、相手は 1 人で 179.0 s まで摘んで 189.0 s に終わる。"""
    w = _hand_world(_picking(OWN), _picking(ROW))
    _steps(w, _hp(on=False), 400)                                        # 200.0 s まで
    h, k = w.pickers
    assert w.help_log == [] and w.help_partner == {} and k.seq == ROW and h.seq == OWN
    assert _times(h) == pytest.approx((16.0, 0.0, 10.0, 0.0, 174.0), abs=1e-9)
    assert _times(k) == pytest.approx((160.0, 19.0, 10.0, 0.0, 11.0), abs=1e-9)
    m = metrics(w, Clock(dt=0.5, t=200.0), ())
    assert (m.n_help, m.help_kg, m.help_walk_m) == (0, 0.0, 0.0)


def test_a_free_unit_comes_before_helping():
    """空いた単位があれば、そちらを取る（手伝わない）。"""
    spare = _unit(2, (Bunch(HX, 3.0, 1.0),))
    w = _hand_world(_picking(OWN), _picking(ROW), free=(spare,))
    _steps(w, _hp(), 40)                                                 # 20.0 s まで（16.0 s に摘み終えて、空いた単位へ）
    assert w.help_log == [] and w.board.taken == [True, True, True]
    assert w.pickers[0].seq == spare.bunches and w.pickers[1].seq == ROW


@pytest.mark.parametrize("on,crate,expect", [
    (True, 3.0, (P.MOVING, 3.0, 0, 1)),        # 手伝いあり: 相手の末尾へ歩き出す。箱は持ったまま。運搬の要求は出さない
    (False, 3.0, (P.WAITING, 3.0, 1, 0)),      # 手伝いなし: 端数の箱を出して待つ（従来）
    (False, 0.0, (P.DONE, 0.0, 0, 0)),         # 手伝いなし・箱が空: 終わる（従来）
])
def test_claim_or_finish_branches(on, crate, expect):
    h = PickerRT(pos=(HX, 1.0), seq=OWN, i=1, crate_kg=crate, phase=P.PICKING, rate_kg_s=0.125)
    w = _hand_world(h, _picking(ROW))
    agents._claim_or_finish(w, 0, _hp(on=on))
    assert (h.phase, h.crate_kg, len(w.requests), len(w.help_log)) == expect


@pytest.mark.parametrize("carry", [False, True])
def test_one_who_put_out_the_last_crate_ends_without_looking_again(carry):
    """空いた単位も手伝う相手も無くて最後の箱を出した人は、箱を手放した所で、相手を探さずに終わる（仕様書 W-12）。"""
    h = PickerRT(pos=(HX, 1.0), seq=OWN, i=1, crate_kg=3.0, phase=P.PICKING, rate_kg_s=0.125)
    w = _hand_world(h, _picking(ROW), vine_kg=100.0)                     # 下限 100 kg: 取り分 8 kg では手伝わない
    agents._claim_or_finish(w, 0, _hp())
    assert (h.phase, h.last_box_out, len(w.requests), w.help_log) == (P.WAITING, True, 1, [])
    w.vine_kg = 2.0                                                      # この先は下限 2 kg（印が無ければ手伝う場面）
    if carry:                                                            # 自分で運ぶ: 拠点 (0, 0) に着いて降ろす所まで
        agents.start_self_transport(w, 0)
        h.pos = (0.0, 0.0)
        agents._self_to_depot(w, 0, _hp(), 0.5)
        assert (h.phase, h.home, h.crate_kg, w.delivered_kg) == (P.SELF_RETURN, None, 0.0, 3.0)
    else:                                                                # ロボットに渡した・畝に置いた: その場で手ぶら
        h.crate_kg = 0.0
    h.phase = P.PICKING
    agents._claim_or_finish(w, 0, _hp())
    assert h.phase is P.DONE and w.help_log == [] and h.seq == OWN
    h.last_box_out, h.phase = False, P.PICKING                           # 印を外すと、同じ場面で手伝う
    agents._claim_or_finish(w, 0, _hp())                                 # 目安 (20 − 23/9) ÷ 2 = 8.72、(20 − 22/9) ÷ 2 = 8.78 → 8 房
    assert h.phase is P.MOVING and [(e.n, e.walk_m) for e in w.help_log] == [(8, 22.0 if carry else 23.0)]


@pytest.mark.parametrize("crate,expect", [(3.0, (P.WAITING, 1)), (0.0, (P.DONE, 0))])
def test_nobody_to_help_falls_back_to_the_old_ending(crate, expect):
    """手伝いありでも、相手がいなければ従来と同じ: 箱に実があれば端数の箱を出す。空なら終わる。"""
    h = PickerRT(pos=(HX, 1.0), seq=OWN, i=1, crate_kg=crate, phase=P.PICKING, rate_kg_s=0.125)
    last = PickerRT(pos=(KX, 20.0), seq=ROW, i=19, pick_left=0.5, phase=P.PICKING, rate_kg_s=0.125)   # 残りは今の房だけ
    w = _hand_world(h, last)
    agents._claim_or_finish(w, 0, _hp())
    assert (h.phase, len(w.requests)) == expect and w.help_log == [] and h.seq == OWN


@pytest.mark.parametrize("phase,left,expect", [
    (P.MOVING, 0.0, (1.0, 1.0, 1.0)),          # 今の房へ歩いている: その房の全量
    (P.PICKING, 0.25, (0.25, 1.0, 1.0)),       # 摘んでいる: 今の房の残り
    (P.WAITING, 0.75, (0.75, 1.0, 1.0)),       # 箱が満杯で待っている: 今の房の残り
    (P.EXCHANGING, 0.0, (0.0, 1.0, 1.0)),      # 房の終わりと満杯が重なった: 今の房は 0
    (P.SELF_TO_DEPOT, 0.5, (0.5, 1.0, 1.0)),   # 自分で運んでいる途中: 今の房の残り
])
def test_remaining_masses_by_phase(phase, left, expect):
    q = PickerRT(pos=(KX, 18.0), seq=ROW, i=17, pick_left=left, phase=phase, rate_kg_s=0.125)
    assert helping._masses(q) == expect
    assert helping._masses(replace(q, i=20)) == ()                       # 列を摘み終えた人


def test_candidates_skip_self_done_and_those_with_one_bunch_left():
    h = PickerRT(pos=(HX, 1.0), seq=OWN, i=1, phase=P.PICKING, rate_kg_s=0.125)
    ok = _picking(ROW)
    done = PickerRT(pos=(KX, 5.0), seq=ROW, i=3, phase=P.DONE, rate_kg_s=0.125)
    last = PickerRT(pos=(KX, 20.0), seq=ROW, i=19, pick_left=0.5, phase=P.PICKING, rate_kg_s=0.125)
    slow = PickerRT(pos=(KX, 19.0), seq=ROW, i=18, pick_left=1.0, phase=P.PICKING, rate_kg_s=0.0625)
    w = _hand_world(h, ok, done, last, slow)
    got = helping.candidates(w, 0, _hp())
    assert [c.pid for c in got] == [1, 4]
    assert got[0] == Candidate(pid=1, masses=(1.0,) * 20, rate_kg_s=pytest.approx(1.0 / 9.0), walk_s=23.0)
    assert got[1].masses == (1.0, 1.0) and got[1].rate_kg_s == pytest.approx(1.0 / 17.0)   # 0.0625 ÷ (1 + 0.0625)
    assert got[1].walk_s == 23.0                                         # 末尾は同じ房 (2, 20)
    assert helping._rate(w, ok, _hp()) == policy._fill_rate(w, 0.125)    # 配車の満杯の見込みと同じ式


def _meet_world(partner: PickerRT) -> World:
    """作業者 1（y = 1 … 10 を上へ）と、その末尾へ上から摘んで来る作業者 2（y = 13 → 11）。作業者 0 は (6, 10) にいる。"""
    h = PickerRT(pos=(HX, 10.0), seq=OWN, i=1, phase=P.PICKING, rate_kg_s=0.125)
    return _hand_world(h, _picking(ROW[:10]), partner, vine_kg=1.0)


def test_meeting_time_counts_only_a_mutual_partner_who_still_has_bunches():
    j = _picking(tuple(reversed(ROW[10:13])))
    w, phys = _meet_world(j), _hp()
    assert helping._meet_s(w, 1, phys) == math.inf                       # 組が無い
    w.help_partner[1] = 2
    assert helping._meet_s(w, 1, phys) == math.inf                       # 相手が自分を相手にしていない
    w.help_partner[2] = 1
    assert helping._meet_s(w, 1, phys) == pytest.approx(27.0)            # 相手の残り 3 kg × 9 s/kg
    assert helping._meet_s(w, 2, phys) == pytest.approx(90.0)            # 逆向き: 作業者 1 の残り 10 kg × 9
    j.phase, j.pos = P.MOVING, (KX, 16.0)                                # 相手が、今の房 (2, 13) へ 3 m 歩いている途中
    assert helping._meet_s(w, 1, phys) == pytest.approx(30.0)            # 歩く 3 s + 27 s
    j.phase, j.i = P.PICKING, 3                                          # 相手が自分の分を摘み終えた
    assert helping._meet_s(w, 1, phys) == math.inf
    j.i, j.phase = 0, P.DONE                                             # 相手が終わった
    assert helping._meet_s(w, 1, phys) == math.inf


@pytest.mark.parametrize("paired,earlier,expect", [
    # 組なし: 残りの長い作業者 1 の末尾へ 4 m。目安 (10 − 4/9) ÷ 2 = 4.78 → 4 房（y = 10 → 7）
    (False, False, HelpEvent(0.0, 0, 1, 4, 4.0, 4.0, True)),
    # 組あり: 作業者 1 は、歩く 4 + 摘む 36 = 40 s > 合流 27 s で選べない。次の作業者 2 の末尾 (2, 11) へ 5 m。
    #   目安 (3 − 5/9) ÷ 2 = 1.22 → 1 房。下限 1.0 kg と同じ・摘む 9 s ≥ 歩く 5 s・5 + 9 = 14 s ≤ 合流 90 s
    (True, False, HelpEvent(0.0, 0, 2, 1, 1.0, 5.0, True)),
    # 同じ場面で、作業者 2 が前に手伝った人（手伝いで受け持った範囲を摘んでいる）なら、from_owner は偽
    (True, True, HelpEvent(0.0, 0, 2, 1, 1.0, 5.0, False)),
])
def test_helper_does_not_join_a_spot_another_is_about_to_reach(paired, earlier, expect):
    w, phys = _meet_world(_picking(tuple(reversed(ROW[10:13])))), _hp()
    if paired:
        w.help_partner.update({1: 2, 2: 1})
    old = [HelpEvent(0.0, 2, 1, 3, 3.0, 0.0, True)] if earlier else []
    w.help_log.extend(old)
    assert helping.try_help(w, 0, phys) is True
    h, k, j = w.pickers
    assert w.help_log == old + [expect] and h.phase is P.MOVING and h.i == 0
    if expect.target == 1:
        assert k.seq == ROW[:6] and h.seq == tuple(reversed(ROW[6:10])) and j.seq == tuple(reversed(ROW[10:13]))
        assert w.help_partner == {0: 1, 1: 0}
    else:
        assert k.seq == ROW[:10] and j.seq == (ROW[12], ROW[11]) and h.seq == (ROW[10],)
        assert w.help_partner == {0: 2, 1: 2, 2: 0}
        assert helping._meet_s(w, 1, phys) == math.inf                   # 作業者 1 の末尾へ来る人は、もういない
        assert helping._meet_s(w, 2, phys) == pytest.approx(14.0)        # 作業者 2 の末尾へは、作業者 0 が来る（歩く 5 + 摘む 9）
    m = metrics(w, Clock(dt=0.5, t=1.0), ())
    assert (m.n_help, m.help_kg) == (len(old) + 1, sum(e.kg for e in old + [expect] if e.from_owner))


def test_floor_is_the_larger_of_one_bunch_and_one_vine():
    w, phys = _meet_world(_picking(tuple(reversed(ROW[10:13])))), _hp()
    assert helping._min_share(w, phys) == 1.0                            # max(0.5, 1.0 × 1.0)
    w.vine_kg = 0.25
    assert helping._min_share(w, phys) == 0.5                            # max(0.5, 0.25)
    w.vine_kg = 5.0                                                      # 株 1 本 5 kg: 目安 4.78 kg（4 房）では足りない
    w.help_partner.update({1: 2, 2: 1})
    assert helping.try_help(w, 0, phys) is False and w.help_log == []    # 作業者 2 の 1 房も足りない


# ===== 世界を組む・使えない組み合わせ =====
def _phys(on: bool, u: float = 0.1, kappa: int = 1):
    s = load_setup(EXP)
    lv = next(x for x in s.help_sweep.levels if x.enabled == on)
    return tree_setup(level_setup(s, lv), "adjacent", s.base_speed, u, kappa)


def _cond(training: str, width: float, length: float, n: int, r: int = 1,
          depot: DepotSpec | None = None) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=r,
                     training=load_training_specs(EXP)[training], depot=depot)


@pytest.mark.parametrize("training,vine_kg", [
    ("overhead", 19.2), ("overhead_r25", 12.0), ("overhead_r30", 14.4), ("overhead_r60", 28.8),
    ("vsp", 2.4375), ("vsp_r20", 1.95), ("vsp_r30", 2.925), ("vsp_r35", 3.4125)])
def test_world_carries_one_vine_of_fruit(training, vine_kg):
    w = runner.build_world(_cond(training, 30.0, 40.0, 4), _phys(True), u=0.1, seed=0, harvest_mode="adjacent")
    assert w.vine_kg == pytest.approx(vine_kg, abs=1e-12)                # 反収 × 畝間 × 株間（垣根は ÷ 2）
    assert w.help_partner == {} and w.help_log == []
    assert helping._min_share(w, _phys(True)) == pytest.approx(vine_kg, abs=1e-12)   # どの水準も、株 1 本分が下限


def test_guards():
    on, off = _phys(True), _phys(False)
    ok = runner.build_world(_cond("overhead", 30.0, 40.0, 4), on, u=0.1, seed=0, harvest_mode="adjacent")
    for name in (GATE, GROUND, "predictive_adaptive", "fifo", "zone_predictive_adaptive"):   # cea15 F27: ほかの配車も使える
        helping.check(ok, on, get_policy(name))
        helping.check(ok, off, get_policy(name))                         # 手伝いなしでは何も見ない
    zone = runner.build_world(_cond("overhead", 30.0, 40.0, 4), on, u=0.1, seed=0, harvest_mode="zone")
    helping.check(zone, on, get_policy(GROUND))                          # cea15 F27: 担当の固定
    moving = runner.build_world(_cond("overhead", 30.0, 40.0, 4, depot=DepotSpec("row_end")), on, u=0.1, seed=0,
                                harvest_mode="adjacent")
    helping.check(moving, on, get_policy(GROUND))                        # cea15 F27: 拠点を動かす
    crowded = runner.build_world(_cond("overhead", 8.0, 40.0, 3), on, u=0.1, seed=0, harvest_mode="adjacent")
    helping.check(crowded, on, get_policy(GROUND))                       # cea15 F27: 2 畝に 3 人
    with pytest.raises(ValueError, match="記録"):
        helping.check(ok, on, get_policy(GROUND), recording=True)
    helping.check(ok, off, get_policy(GROUND), recording=True)
    # runner が、回す前に確かめる
    cond = _cond("overhead", 30.0, 40.0, 4)
    with pytest.raises(ValueError, match="記録"):
        runner.run_recorded(cond, on, get_policy(GROUND), 0.5, 100.0, u=0.1, seed=0, harvest_mode="adjacent",
                            series=())
    with pytest.raises(ValueError, match="記録"):
        runner.record_condition(cond, on, get_policy(GROUND), 0.5, 100.0, u=0.1, seed=0)


# ===== 記録と集計 =====
def test_cell_aggregate_of_the_help_columns():
    def run(rep: int, **kw) -> KappaRun:
        vals = {f.name: 0 for f in fields(Metrics)} | {"total_crates": 1} | kw
        return KappaRun(cell=KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, GROUND, 1, 8, 1),
                        rep=rep, seed=rep, design=KappaTheory(0.0, 0.0, 0.0), metrics=Metrics(**vals))

    (agg,) = aggregate([run(0, n_help=2, help_kg=10.0, delivered_kg=100.0, help_walk_m=50.0),
                        run(1, n_help=4, help_kg=60.0, delivered_kg=200.0, help_walk_m=150.0)])
    assert (agg.n_help, agg.help_walk_m) == (3.0, 100.0)
    assert agg.help_share == pytest.approx(0.2, abs=1e-12)               # (10/100 + 60/200) ÷ 2
    (zero,) = aggregate([run(0), run(1)])                                # 届いた量が 0 でも割り算で止まらない
    assert (zero.n_help, zero.help_share, zero.help_walk_m) == (0.0, 0.0, 0.0)


def _fake_sweep(s, _trainings):
    """kappa_sweep.run_sweep と同じ格子の記録を返す偽物。手伝いの回数に、渡された設定の入り切りを埋める。"""
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    out = []
    for c in grid_setup(s).conditions:
        for tr in s.trainings:
            for method in s.methods:
                for kappa in s.kappa.levels:
                    for rep in range(s.rt.n_reps):
                        cell = KappaCell(cond=c.name.rpartition("R")[0], training=tr, mode="adjacent", v=0.5,
                                         u=0.1, method=method, kappa=kappa, N=c.pickers, R=c.robots)
                        m = replace(zero, total_crates=1, delivered_kg=1.0, makespan_s=3600.0 * (rep + 1),
                                    n_help=7 if s.picker.help.enabled else 0)
                        out.append(KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0), m))
    return out


def test_main_writes_the_help_and_row_spacing_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(run12, "HERE", tmp_path)
    monkeypatch.setattr(run12, "run_sweep", _fake_sweep)
    run12.main()
    out = tmp_path / "results" / EXP
    report = load_report(EXP, HelpReportSpec)
    with open(out / "runs.csv", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with open(out / "cells.csv", encoding="utf-8") as f:
        cells = list(csv.DictReader(f))
    assert list(runs[0]) == report.columns.runs and list(cells[0]) == report.columns.cells
    assert (len(runs), len(cells)) == (480, 240)
    assert sum(1 for r in runs if r["help"] == "off") == 96 and sum(1 for r in runs if r["help"] == "on") == 384
    for r in runs:                                       # 水準の列 = その行を回した設定。畝間の列 = その行の仕立ての値
        assert r["help"] in ("off", "on") and int(r["n_help"]) == (7 if r["help"] == "on" else 0)
        assert float(r["row_spacing"]) == ROWS[r["training"]]
        assert r["help"] == "on" or r["training"] in BASE                # 畝間の水準は、手伝いありだけ
    keys = {(r["help"], r["cond"], r["training"], r["method"], r["kappa"], r["R"], r["rep"]) for r in runs}
    assert len(keys) == 480                              # 同じ試行が 2 行無い
    for c in cells:                                      # セルは水準ごと。反復 2 回の平均
        assert int(c["n_reps"]) == 2 and float(c["makespan_h"]) == pytest.approx(1.5, rel=1e-12)
        assert float(c["row_spacing"]) == ROWS[c["training"]]
        assert float(c["n_help"]) == (7.0 if c["help"] == "on" else 0.0)
    for name, src in (("setup.yaml", setup_path(EXP)), ("report.yaml", report_path(EXP))):
        assert (out / name).read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert [lv["name"] for lv in meta["help_sweep"]["levels"]] == ["off", "on"]


def test_cells_of_does_not_mix_levels():
    zero = Metrics(**{f.name: 0 for f in fields(Metrics)})
    cell = KappaCell("S1", "overhead", "adjacent", 0.5, 0.1, GROUND, 1, 8, 1)
    runs = [HelpRun(name, 4.0, KappaRun(cell, rep, rep, KappaTheory(0.0, 0.0, 0.0),
                                        replace(zero, total_crates=1, makespan_s=3600.0 * (k + rep))))
            for k, name in enumerate(("off", "on")) for rep in (0, 1)]
    got = cells_of(runs)
    assert all(isinstance(c.agg, KappaCellAgg) and c.agg.n_reps == 2 for c in got)
    assert [(c.help, c.row_spacing, c.agg.makespan_h) for c in got] == [("off", 4.0, 0.5), ("on", 4.0, 1.5)]


# ===== 動かして確かめる（計画 §6.13） =====
def _run(training: str, method: str, dt: float, phys, *, u: float = 0.1, width: float = 30.0,
         length: float = 40.0, n: int = 4, r: int = 1, seed: int = 0, probe=None):
    """1 試行を回す（積載は phys が持つ）。probe は毎 tick の後に呼ぶ見張り。before は、その tick の頭（engine.step の前）の状態の控え。"""
    w = runner.build_world(_cond(training, width, length, n, r), phys, u=u, seed=seed, harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    helping.check(w, phys, pol)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        before = SimpleNamespace(n_log=len(w.help_log), pickers=[(p.seq, p.i) for p in w.pickers],
                                 pos=[p.pos for p in w.pickers])
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w, c.t, before)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# 小さな圃場（30 × 40 m・種 0）: 仕立て → (人数, 総量 [kg])。総量は計画 §6.12.4 の手計算。
# 人数は、単位の数が人数で割り切れないように選ぶ（割り切れると、全員がほぼ同時に終わって、手伝いが起きないことがある）。
# 単位の数は、順に 7・12・10・5 畝、24・30・20・16 面
_SMALL = {"overhead": (4, 1747.2), "overhead_r25": (5, 1872.0), "overhead_r30": (4, 1872.0),
          "overhead_r60": (4, 1872.0), "vsp": (5, 1521.0), "vsp_r20": (4, 1521.0), "vsp_r30": (3, 1521.0),
          "vsp_r35": (3, 1419.6)}


# --- 1. 手伝いなしは、手伝いの設定を持たない実験（08）と同じ値 ---
@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_help_off_is_the_same_run_as_cea08(training, method):
    s08 = load_setup(EXP08)
    w12, m12 = _run(training, method, 0.5, _phys(False, kappa=5))
    w08, m08 = _run(training, method, 0.5, tree_setup(s08, "adjacent", s08.base_speed, 0.1, 5))
    assert m12 == m08 and (m12.n_help, m12.help_kg, m12.help_walk_m) == (0, 0.0, 0.0)
    assert w12.help_log == [] and w12.help_partner == {}
    assert [p.phase_s for p in w12.pickers] == [p.phase_s for p in w08.pickers]


# --- 2. 足し算との一致（置き運用・ばらつきなし・1 台。作業者はロボットを待たない。計画 §6.12.3） ---
# (仕立て, 幅 [m], 人数, 手伝い) → (収穫の終わり [s], 箱の数, 手伝いの記録)
# 手伝いの記録は (記録の時刻, 手伝う人, 相手, 房の数, kg, 歩く道のり [m], 相手が単位を取った人か)
_SUM = {
    ("overhead", 12.0, 2, False): (25935.899737, 38, []),
    ("overhead", 12.0, 2, True): (19509.529655, 38, [(12964.5, 1, 0, 245, 123.789474, 43.844130, True)]),
    ("vsp", 5.0, 3, False): (6594.214077, 15, []),
    ("vsp", 5.0, 3, True): (4530.801647, 15, [(3291.5, 1, 0, 63, 30.7125, 42.5, True),
                                              (3294.0, 2, 0, 32, 15.6, 21.038462, True),
                                              (4123.0, 2, 1, 15, 7.3125, 9.830769, False),
                                              (4182.5, 0, 1, 6, 2.925, 14.784615, False)]),
}


@pytest.mark.parametrize("key", list(_SUM))
def test_harvest_end_matches_the_sum(key):
    training, width, n, on = key
    end, crates, events = _SUM[key]
    w, m = _run(training, GROUND, 0.5, _phys(on, u=0.0), u=0.0, width=width, n=n)
    assert m.harvest_end_s == pytest.approx(end, abs=1e-3)
    assert (m.total_crates, m.n_ground, m.n_help) == (crates, crates, len(events))
    assert m.wait_s == pytest.approx(0.0, abs=1e-9)
    assert [(e.t_end, e.helper, e.target, e.n, e.from_owner) for e in w.help_log] == [
        (t, a, b, k, own) for t, a, b, k, _kg, _d, own in events]
    for e, (_t, _a, _b, _k, kg, d, _own) in zip(w.help_log, events):
        assert e.kg == pytest.approx(kg, abs=1e-6) and e.walk_m == pytest.approx(d, abs=1e-6)
    assert m.help_kg == pytest.approx(sum(kg for *_x, kg, _d, own in events if own), abs=1e-6)
    assert m.help_walk_m == pytest.approx(sum(d for *_x, d, _own in events), abs=1e-6)


# --- 3. 刻みの一致（手伝いあり。1 台・積載 5 箱。人数は _SMALL） ---
@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_dt05_matches_dt005_with_help(training, method):
    n = _SMALL[training][0]
    _, a = _run(training, method, 0.5, _phys(True, kappa=5), n=n)
    _, b = _run(training, method, 0.05, _phys(True, kappa=5), n=n)
    bunch_s = 0.5 * 3600.0 / 70.0                        # 1 房（目安 0.5 kg）を摘む時間 ≈ 25.7 s（計画 §6.13.3）
    assert a.delivered_kg == pytest.approx(b.delivered_kg, abs=1e-6)
    assert a.n_help >= 1 and b.n_help >= 1
    assert abs(a.harvest_end_s - b.harvest_end_s) <= max(1e-3 * b.harvest_end_s, 2.0 * bunch_s)
    assert abs(a.makespan_s - b.makespan_s) <= max(1e-3 * b.makespan_s, 2.0 * bunch_s)
    if method == GROUND:
        assert a.wait_s == pytest.approx(0.0, abs=1e-9) and b.wait_s == pytest.approx(0.0, abs=1e-9)
    else:                                                # 02・03・08 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# --- 4. 毎 tick の見張り ---
def _watch(training, method, on, *, width, h, n, fleet, kappa, seed, total_kg, u=0.1):
    """1 試行を、毎 tick の見張りつきで回す。total_kg は、手計算の総量（計画 §6.12.4）。"""
    tr = load_training_specs(EXP)[training]
    phys = _phys(on, u=u, kappa=kappa)
    n_rows = math.floor(width / tr.row_spacing)
    rw = width / n_rows
    vsp = tr.topology == "vsp"
    floor_kg = max(0.5, tr.yield_per_vine / (2.0 if vsp else 1.0))       # 取り分の下限を、helping と別の書き方で出す
    walk = phys.picker.walk_speed_mean
    bad: list[str] = []
    st = {"n_taken": -1, "free": 0.0, "seqs": None, "ids": None}
    tails: dict[int, tuple] = {}     # 作業者 → (列, 列の k 番目から後ろの質量の和)
    own: dict[int, float] = {}       # 手伝った事のある人 → 初めて手伝う前に摘んだ量 [kg]

    def left(pid: int, p: PickerRT) -> float:
        """この人の列に残っている質量 [kg]（helping と別の書き方。列が差し替わった時だけ、後ろからの和を作り直す）。"""
        if pid not in tails or tails[pid][0] is not p.seq:
            acc, s = [0.0], 0.0
            for b in reversed(p.seq):
                s += b.mass
                acc.append(s)
            tails[pid] = (p.seq, acc[::-1])
        if p.i >= len(p.seq):
            return 0.0
        head = p.seq[p.i].mass if p.phase is P.MOVING else p.pick_left
        return head + tails[pid][1][p.i + 1]

    def probe(w, t, before):
        now = [p.pos for p in w.pickers]
        # --- 08・10 と同じ見張り（動きすぎ・樹冠を越える・圃場の外・箱と荷台の上限・手放した量） ---
        for a, b in zip(before.pos, now):
            if geometry.distance(a, b) > 0.79 * 1.0 + 1e-6:
                bad.append(f"人が 1 tick に動きすぎた {t} {a} {b}")
            if vsp and 0 < a[1] < h and 0 < b[1] < h and (
                    math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5)):
                bad.append(f"人が畝の途中で樹冠を越えた {t} {a} {b}")
        for x, y in now + [r.pos for r in w.robots]:
            if not (-1e-9 <= x <= width + 1e-9 and -1e-9 <= y <= h + 1e-9):
                bad.append(f"圃場の外に出た {t} {(x, y)}")
        for who in range(len(w.pickers)):
            if crate_too_heavy(w, who):
                bad.append(f"箱が 20 kg を超えた {t} {w.pickers[who].crate_kg}")
        for r in w.robots:
            if r.bin_count > kappa:
                bad.append(f"荷台が積載を超えた {t} {r.bin_count}")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append(f"質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点） {t}")
        # --- 房の見張り: 総量は変わらない。どの房も、摘む人は 1 人だけ。摘み終えた房は戻らない ---
        n_taken = sum(w.board.taken)
        if n_taken != st["n_taken"]:                                     # 単位が取られた tick だけ、空いた単位の量を出し直す
            st["n_taken"] = n_taken
            st["free"] = sum(b.mass for k, unit in enumerate(w.board.units) if not w.board.taken[k]
                             for b in unit.bunches)
        total = st["free"] + sum(left(i, p) + p.crate_kg + p.carried_kg for i, p in enumerate(w.pickers))
        if abs(total - total_kg) > 1e-6:
            bad.append(f"総量が変わった {t} {total}")
        cur = [p.seq for p in w.pickers]
        if st["seqs"] is None or any(a is not b for a, b in zip(cur, st["seqs"])):   # 誰かの列が差し替わった tick
            ids = [id(b) for p in w.pickers for b in p.seq[p.i:]]
            ids += [id(b) for k, unit in enumerate(w.board.units) if not w.board.taken[k] for b in unit.bunches]
            if len(ids) != len(set(ids)):
                bad.append(f"同じ房が 2 人の列にある {t}")
            if st["ids"] is not None and not set(ids) <= st["ids"]:
                bad.append(f"摘み終えた房が、また列に入った {t}")
            st["ids"], st["seqs"] = set(ids), cur
        # --- 手伝いの見張り ---
        new = w.help_log[before.n_log:]                                  # この tick に決めた手伝い
        if new and not on:
            bad.append(f"手伝いなしなのに手伝った {t}")
        if new and w.board.any_free():                                   # 取られた単位は空きに戻らない
            bad.append(f"空いた単位があるのに手伝った {t}")
        for k, e in enumerate(new):
            hp, q = w.pickers[e.helper], w.pickers[e.target]
            seq0, i0 = before.pickers[e.target]
            r_h = hp.rate_kg_s / (1.0 + hp.rate_kg_s * w.walk_s_per_kg)
            if e.helper == e.target or abs(e.t_end - t) > 1e-9 or e.n < 1:
                bad.append(f"手伝いの記録がおかしい {t} {e}")
            if e.kg < floor_kg - 1e-9:
                bad.append(f"下限より小さい取り分で手伝った {t} {e}")
            if e.kg / r_h < e.walk_m / walk - 1e-6:
                bad.append(f"歩く時間より短い取り分で手伝った {t} {e}")
            if q.seq == seq0[:len(q.seq)] and len(q.seq) <= i0:          # 相手が、この tick に列を取り替えていない時
                bad.append(f"相手の今の房まで取った {t} {e}")
            if e.helper not in own:                                      # 初めて手伝う人: それまでに摘んだ量を控える
                back = sum(x.kg for x in new[k + 1:] if x.target == e.helper)   # 同じ tick に、ほかの人が受け持った分
                own[e.helper] = hp.carried_kg + hp.crate_kg - (e.kg - back - left(e.helper, hp))
        spots: dict[tuple, list[float]] = {}
        for p in w.pickers:                                              # 同じ線（垣根は面、棚は畝）で摘んでいる人の y
            if p.phase is P.PICKING and p.i < len(p.seq):
                key = ("f", round(p.pos[0], 6)) if vsp else ("r", math.floor(p.pos[0] / rw))
                spots.setdefault(key, []).append(p.pos[1])
        for ys in spots.values():
            ys.sort()
            if any(c - a <= 1.0 for a, c in zip(ys, ys[2:])):
                bad.append(f"同じ線の 1 m の中で 3 人が摘んでいる {t} {ys}")

    w, m = _run(training, method, 0.5, phys, u=u, width=width, length=h, n=n, r=fleet, seed=seed, probe=probe)
    assert (len(w.robots), len(w.pickers), w.field.W, w.field.H) == (fleet, n, width, h)
    assert bad == []
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量
    assert all(p.phase is P.DONE and p.i >= len(p.seq) for p in w.pickers) and not w.board.any_free()
    assert m.n_crates_eff == m.total_crates
    assert (m.n_ground, m.n_self) == ((m.total_crates, 0) if method == GROUND else (0, m.n_self))
    for p in w.pickers:                                                  # 作業者ごとの相の時間の合計 = 完了時間
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
    assert m.n_help == len(w.help_log) and len(own) == len({e.helper for e in w.help_log})
    # 手伝う人が摘んだ量を、記録と別に数える: 総量 −（手伝った事の無い人が摘んだ量 + 手伝った人が、初めて手伝う前に摘んだ量）
    helped = total_kg - sum(own.get(i, p.carried_kg) for i, p in enumerate(w.pickers))
    assert m.help_kg == pytest.approx(helped, abs=1e-6)
    return w, m


@pytest.mark.parametrize("fleet,kappa", [(1, 5), (3, 1)])               # 1 台・積載 5 箱と、3 台・積載 1 箱（本番は 1〜3 台・1 と 5 箱）
@pytest.mark.parametrize("training", list(ROWS))
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_with_help(fleet, kappa, training, method):
    """小さな圃場（30 × 40 m・種 0）。8 つの仕立て（畝間の水準を全部）× 2 つの運び方 × 台数と積載の 2 組。"""
    n, kg = _SMALL[training]
    _, m = _watch(training, method, True, width=30.0, h=40.0, n=n, fleet=fleet, kappa=kappa, seed=0, total_kg=kg)
    assert m.n_help >= 1


@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_without_help(training, method):
    """同じ見張りを、手伝いなしでも通す（見張りそのものの確かめ）。"""
    n, kg = _SMALL[training]
    _, m = _watch(training, method, False, width=30.0, h=40.0, n=n, fleet=1, kappa=5, seed=0, total_kg=kg)
    assert (m.n_help, m.help_kg) == (0, 0.0)


# 本番の区画そのもの（2 台・種 1。S1 は積載 5 箱、M3 は積載 1 箱）。届く量は計画 §3 の表（§6.12.4 の手計算）
_REAL = {"S1": (60.0, 40.0, 8, 5, {"overhead": 3744.0, "vsp": 3042.0}),
         "M3": (100.0, 100.0, 5, 1, {"overhead": 15840.0, "vsp": 12870.0})}


@pytest.mark.parametrize("name", list(_REAL))
@pytest.mark.parametrize("training", BASE)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_on_the_real_fields(name, training, method):
    width, h, n, kappa, kg = _REAL[name]
    by = {c.name: c for c in load_setup(EXP).conditions}[name]           # 設定の区画と同じ値であること
    assert (by.width, by.length, by.pickers) == (width, h, n)
    _watch(training, method, True, width=width, h=h, n=n, fleet=2, kappa=kappa, seed=1, total_kg=kg[training])
