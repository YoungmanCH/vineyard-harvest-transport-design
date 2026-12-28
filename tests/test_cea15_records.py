"""cea15 の記録を足す直し（15-2）の確かめ。動きは変えず、列を足すだけ。

計画は CEA/experiments/projects/15-sim-fixes/F13-records.md。期待値は計画書の手計算の節。
手組みの世界は x = 0 の 1 本の線の上（距離は y の差。拠点は (0, 0)）。箱は 10 kg。物理は test_cea15_early と同じ。
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from src.domain.models.field import Field
from src.sim_rt import agents
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import PredictiveAdaptive
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, World
from tests.make_cea02_golden import golden_cases, run_case
from tests.test_cea02_milkrun import _run_real
from tests.test_cea09_assignment_follow import PAIR, _run09
from tests.test_cea15_early import _at, _finish, _one, _phys


def _line(pickers, robots=()) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=tuple(pickers), robots=tuple(robots))


# ===== 手で時刻を追える場面 =====
def test_handover_run_fills_the_records():
    """test_cea15_early の足し算と同じ場面（1 人・1 台・積載 2 箱・1 m/s・交換 10 s・新しい決まり）。

    ロボットは 63.5 に着き、64.0 の満杯まで空で 0.5 s 待つ。交換 64〜74 の後、箱を 1 つ積んだまま、138.0 の満杯まで
    64.0 s 待つ。空車 40 m・実車 40 m。2 箱とも荷台に載せる（20 kg）。待ちは 0。巡回は 1 回で、2 箱 = 満載。
    満杯で拠点に着いていない箱は、138.0 に 2 つ（1 箱目は荷台の上）。188.0 に降ろして 0。
    """
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=0.0, pick_left=20.0, phase=P.PICKING, rate_kg_s=0.15625)
    r = RobotRT(pos=(0.0, 0.0))
    w = _line([p], [r])
    c = _finish(w, _phys(2, speed=1.0, exchange=10.0), PredictiveAdaptive())
    m = metrics(w, c)
    assert c.t == 208.0
    assert (m.robot_wait_empty_s, m.robot_wait_loaded_s) == pytest.approx((0.5, 64.0))
    assert (m.robot_travel_empty_m, m.robot_travel_loaded_m) == pytest.approx((40.0, 40.0), abs=1e-9)
    assert (m.handed_kg, m.dropped_kg, m.self_kg, m.self_kg_m, m.self_kg_m_p_max) == (20.0, 0.0, 0.0, 0.0, 0.0)
    assert (m.wait_robot_s, m.wait_self_s, m.n_self_waited) == (0.0, 0.0, 0)
    assert (m.n_tours_3, m.n_tours_4, m.n_tours_5, m.n_tours_6p, m.n_tours_full) == (0, 0, 0, 0, 1)
    assert (m.n_recalled, m.full_out_peak, w.full_out) == (0, 2, 0)
    assert (m.picker_walk_free_m, m.picker_walk_carry_m, m.picker_walk_return_m, m.picker_travel_p_max_m) == (0.0, 0.0, 0.0, 0.0)
    assert (m.carry_out_per_picker_s, m.carry_back_per_picker_s) == (0.0, 0.0)


def test_self_transport_records():
    """(0, 40) で 3 s 待ってから、自分で運ぶに切り替える。箱 10 kg を持って 40 m（1 m/s）歩き、空身で 40 m 戻る。"""
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=10.0, pick_left=5.0, phase=P.WAITING, cur_wait_s=3.0, wait_tick_s=0.5)
    p.phase_s[P.WAITING] = 3.0
    w = _line([p])
    w.requests.append(Request(0, (0.0, 40.0)))
    w.full_out = w.full_out_peak = 1
    phys = _phys()
    agents.start_self_transport(w, 0)
    assert (p.waits, p.wait_self_s, p.n_self_waited, p.phase) == ([3.0], 3.0, 1, P.SELF_TO_DEPOT)
    assert agents._self_to_depot(w, 0, phys, 30.0) == 30.0                 # 30 m 進む（まだ着かない）
    assert p.pos == _at(10.0) and (p.carry_m, p.self_kg_m, p.self_kg, w.full_out) == pytest.approx((30.0, 300.0, 0.0, 1))
    assert agents._self_to_depot(w, 0, phys, 30.0) == pytest.approx(10.0)  # 残り 10 m。着いて降ろす（0 s）
    assert (p.carry_m, p.self_kg_m, p.self_kg, w.full_out, w.delivered_kg) == pytest.approx((40.0, 400.0, 10.0, 0, 10.0))
    assert (p.phase, p.home) == (P.SELF_RETURN, (0.0, 40.0))               # 摘む物が残っているので、戻る
    assert agents._self_return(w, 0, phys, 100.0) == pytest.approx(40.0)
    assert (p.return_m, p.carry_m, p.travel_m) == pytest.approx((40.0, 40.0, 80.0))
    q = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=10.0, phase=P.WAITING, cur_wait_s=0.25, wait_tick_s=0.25)
    q.phase_s[P.WAITING] = 0.25                                            # 満杯になった tick に、すぐ切り替える
    agents.start_self_transport(_line([q]), 0)
    assert (q.waits, q.wait_self_s, q.n_self_waited, q.credit_s) == ([], 0.0, 0, 0.25)


def test_drop_and_load_records():
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=10.0, phase=P.WAITING)
    w = _line([p])
    agents.start_drop(w, 0, _phys())                                       # 置き運用: 畝に置く
    assert (p.dropped_kg, p.handed_kg, p.self_kg, p.carried_kg, len(w.ground)) == (10.0, 0.0, 0.0, 10.0, 1)
    q = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=10.0, pick_left=5.0, phase=P.WAITING, cur_wait_s=2.0)
    r = RobotRT(pos=(0.0, 40.0), phase=R.TO_PICKUP, mate=0, attached=True, ready=False)
    v = _line([q], [r])
    agents.start_load(v, 0, 0, _phys(3), wait_for_return=False)            # 追従: 前の tick から 2 s 待った箱を、荷台に載せる
    assert (q.handed_kg, q.dropped_kg, q.wait_robot_s, q.waits, r.bin_count) == (10.0, 0.0, 2.0, [2.0], 1)


@pytest.mark.parametrize("kappa,n,want", [
    (10, 1, (0, 0, 0, 0, 0)), (10, 2, (0, 0, 0, 0, 0)), (10, 3, (1, 0, 0, 0, 0)), (10, 4, (0, 1, 0, 0, 0)),
    (10, 5, (0, 0, 1, 0, 0)), (10, 6, (0, 0, 0, 1, 0)), (10, 10, (0, 0, 0, 1, 1)),
    (1, 1, (0, 0, 0, 0, 1)), (3, 3, (1, 0, 0, 0, 1)),
])
def test_tour_sizes_are_counted_one_by_one(kappa, n, want):
    """拠点にいる（着いた）ロボットが、n 箱を降ろす。(3 箱, 4 箱, 5 箱, 6 箱以上, 満載) の回数。"""
    r = RobotRT(pos=(0.0, 0.0), phase=R.TO_DEPOT, bin_count=n, carrying_kg=10.0 * n, ready=False)
    w = _line([], [r])
    w.full_out = n
    agents._deliver(w, 0, _phys(kappa), 0.5)
    assert (r.n_tours_3, r.n_tours_4, r.n_tours_5, r.n_tours_6p, r.n_tours_full) == want
    assert (r.n_tours, r.bin_count, w.full_out, w.delivered_kg) == (1, 0, 0, 10.0 * n)


@pytest.mark.parametrize("bins,want", [(0, (0.9, 0.0)), (1, (0.0, 0.9))])
def test_robot_wait_is_split_by_load(bins, want):
    """test_cea15_early の行き先の場面。0.1 s 走って見込んだ場所に着き、その tick の残り 0.4 s と、次の tick の 0.5 s を待つ。
    3 tick 目は、先に待っている相手へ 0.3 s 走ってすぐ交換するので、待ちは増えない。作業者の待ちは 0.3 s。"""
    r = RobotRT(pos=(0.0, 54.0), phase=R.TO_PICKUP, serving=0, goal=(0.0, 55.0), ready=False,
                bin_count=bins, carrying_kg=10.0 * bins)
    w = _one(0.0, r)
    p, phys = w.pickers[0], _phys(3)
    agents._pickup(w, 0, phys, 0.5)
    agents._pickup(w, 0, phys, 0.5)
    assert (r.wait_empty_s, r.wait_loaded_s) == pytest.approx(want)
    p.pos, p.crate_kg, p.phase = (0.0, 52.0), 10.0, P.WAITING
    p.wait_tick_s = p.cur_wait_s = p.phase_s[P.WAITING] = 0.5
    agents._pickup(w, 0, phys, 0.5)
    assert (r.wait_empty_s, r.wait_loaded_s) == pytest.approx(want)
    assert (p.handed_kg, p.wait_robot_s, r.bin_count) == pytest.approx((10.0, 0.3, bins + 1))


# ===== 小さな圃場: 内訳の合計が、今ある合計の列と一致する =====
def _adds_up(w: World, m) -> None:
    assert m.picker_walk_free_m + m.picker_walk_carry_m + m.picker_walk_return_m == pytest.approx(m.picker_travel_m)
    assert min(m.picker_walk_free_m, m.picker_walk_carry_m, m.picker_walk_return_m) >= -1e-9
    assert m.carry_out_per_picker_s + m.carry_back_per_picker_s == pytest.approx(m.carry_per_picker_s)
    assert m.handed_kg + m.dropped_kg + m.self_kg == pytest.approx(m.delivered_kg)
    assert m.wait_robot_s + m.wait_self_s == pytest.approx(sum(x for p in w.pickers for x in p.waits))
    assert m.robot_travel_empty_m + m.robot_travel_loaded_m == pytest.approx(m.robot_travel_m)
    assert m.n_tours_3 + m.n_tours_4 + m.n_tours_5 + m.n_tours_6p == m.n_tours_3p
    assert m.n_tours_full <= m.n_tours and m.n_self_waited <= m.n_self
    assert m.picker_travel_p_max_m == max(p.travel_m for p in w.pickers)
    assert w.full_out == 0 and 1 <= m.full_out_peak <= m.total_crates
    assert m.n_recalled == sum(r.n_recalled for r in w.robots)


@pytest.mark.parametrize("training,method,exp", [("vsp", "predictive_adaptive_reject", "cea02_milkrun"),
                                                  ("overhead", "ground_oldest", "cea07_crate_buffer")])
def test_breakdowns_add_up_in_a_real_run(training, method, exp):
    """30 × 40 m・4 人・1 台・積載 3 箱。History-gate（手渡しと、自分で運ぶ）と、置き運用。"""
    w, m = _run_real(training, method, 3, 0.5, exp=exp)
    _adds_up(w, m)
    if method == "ground_oldest":
        assert m.dropped_kg > 0.0 and (m.handed_kg, m.self_kg, m.robot_wait_empty_s, m.robot_wait_loaded_s) == (0.0, 0.0, 0.0, 0.0)
    else:
        assert m.handed_kg > 0.0 and m.dropped_kg == 0.0


def test_breakdowns_add_up_with_following_robots():
    """30 × 40 m・4 人・4 台・積載 2 箱・追従（F1）。箱は、付いているロボットの荷台に載せる。"""
    w, m, _ = _run09("overhead", "follow_f1", 2, 0.5, n=4, r=4, exp=PAIR)
    _adds_up(w, m)
    assert m.handed_kg > 0.0 and (m.dropped_kg, m.self_kg) == (0.0, 0.0)


def test_meeting_version_gets_the_plain_values():
    """会議版の設定（積載 1 箱・古い決まり）: 巡回はどれも 1 箱 = 満載。呼び戻しは無い。箱を積んだまま待つことも無い。"""
    got = run_case(*golden_cases()[0])
    assert got["n_tours_full"] == got["n_tours"]
    assert (got["n_tours_3"], got["n_tours_4"], got["n_tours_5"], got["n_tours_6p"]) == (0, 0, 0, 0)
    assert (got["n_recalled"], got["robot_wait_loaded_s"], got["dropped_kg"]) == (0, 0.0, 0.0)
    assert got["robot_travel_empty_m"] + got["robot_travel_loaded_m"] == pytest.approx(got["robot_travel_m"])


# ===== 設定: 実験ごとの runs.csv の列の一覧（report.yaml）に、記録の列が入っている =====
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ["cea01_crew_size", "cea02_milkrun", "cea03_milkrun_sweep", "cea03b_cross_aisles", "cea07_crate_buffer",
           "cea08_field_inputs", "cea09_pair", "cea09_zone", "cea10_depot_relocation", "cea13_worker_inputs",
           "cea16_vehicle_handling"]
BLOCK = ["picker_travel_m", "picker_walk_free_m", "picker_walk_carry_m", "picker_walk_return_m", "picker_travel_p_max_m",
         "move_per_picker_s", "carry_per_picker_s", "carry_out_per_picker_s", "carry_back_per_picker_s",
         "idle_per_picker_s", "exchange_per_picker_s",
         "handed_kg", "dropped_kg", "self_kg", "self_kg_m", "self_kg_m_p_max",
         "wait_s", "wait_robot_s", "wait_self_s", "n_self_waited", "wait_end_s", "n_wait_end", "n_exchanges",
         "util", "robot_travel_m", "robot_travel_empty_m", "robot_travel_loaded_m", "robot_wait_empty_s", "robot_wait_loaded_s",
         "n_tours", "n_tours_1", "n_tours_2", "n_tours_3p", "n_tours_3", "n_tours_4", "n_tours_5", "n_tours_6p", "n_tours_full",
         "n_recalled", "full_out_peak"]


@pytest.mark.parametrize("exp", REPORTS)
def test_every_report_writes_the_record_columns(exp):
    runs = yaml.safe_load((ROOT / "params" / exp / "report.yaml").read_text(encoding="utf-8"))["columns"]["runs"]
    assert set(BLOCK) <= set(runs) and len(runs) == len(set(runs))          # 全部あって、重なりが無い
    assert set(BLOCK) <= {f.name for f in fields(Metrics)}
