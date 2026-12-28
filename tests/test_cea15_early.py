"""cea15 の配車の直し（満杯の時刻と場所の見込み・出す時刻・見込んだ場所へ向かう）の確かめ。dispatch.early: path。

見込み（predict.forecast）、配車の前半（policy._early_plan）、ロボットの行き先（agents._pickup）、足し算との一致。
計画は CEA/experiments/projects/15-sim-fixes/F11-recall-partial-load.md。期待値は計画書の手計算の節。
世界は x = 0 の 1 本の線の上に組む（距離は y の差。拠点は (0, 0)）。箱は 10 kg。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.config.loader import load_setup
from src.config.schema import DispatchParams
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.sim_rt import agents, engine, predict
from src.sim_rt.clock import Clock
from src.sim_rt.policy import PredictiveAdaptive, early_mode
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, UnitBoard, World


def _phys(kappa: int = 1, speed: float = 10.0, exchange: float = 0.0, early: str = "path"):
    """降ろす 1 箱 10 s・手前で止まる距離 0・歩く 1 m/s。公称の収穫速度は 56.25 箱/h（10 kg の箱で 0.15625 kg/s）。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=kappa),
        picker=SimpleNamespace(harvest_rate=56.25, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order="fifo", early=early),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _unit(k: int, y0: float, y1: float, n: int = 2, kg: float = 0.0) -> HarvestUnit:
    """(0, y0) から (0, y1) まで、房を n 個、等間隔に並べた収穫単位。房 1 つは kg。"""
    ys = [y0 + (y1 - y0) * j / (n - 1) for j in range(n)]
    b = tuple(Bunch(0.0, y, kg) for y in ys)
    return HarvestUnit((k, 0), b, (0.0, y0), (0.0, y1))


A = _unit(0, 10.0, 20.0)          # 作業者が今いる単位（10 m）
B = _unit(1, 60.0, 70.0)          # 次の単位。A の終わり (0, 20) から近い端 (0, 60) まで 40 m
C = _unit(2, 90.0, 30.0)          # 遠い端 (0, 30) の方が近い単位（逆向きに入る）


def _world(pickers, robots=(), units=(A, B), taken=(True, False), rho: float = 1.0) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=tuple(pickers), robots=tuple(robots),
                 board=UnitBoard(units=tuple(units), taken=list(taken)), yield_per_m=rho)


def _picking(y: float, crate: float, i: int = 1) -> PickerRT:
    """単位 A の中の (0, y) で摘んでいる 1 人。箱の中身は crate kg。"""
    return PickerRT(pos=(0.0, y), seq=A.bunches, i=i, crate_kg=crate, pick_left=1.0, phase=P.PICKING)


def _fc(f: predict.Forecast) -> tuple[float, float, float, bool]:
    return (f.dt, f.place[0], f.place[1], f.last)


def _at(y: float):
    """場所 (0, y)。道の上の内分で出る値なので、近似で比べる。"""
    return pytest.approx((0.0, y), abs=1e-9)


# ===== 見込み（predict.forecast）。摘む速さは 0.5 kg/s、平均の収量は 1 kg/m =====
# cea15 F9: 今の単位でまだ摘める量 = 今の房の残り（_picking は 1 kg）＋ 残りの長さ × 平均の収量 × (B − U) ÷ B。
# どの世界も、単位は房 2 個ずつなので (B − U) ÷ B = 0.5（房の間 10 m が、房 1 個分の 5 kg）。今の単位の中は 0.5 kg/m。
# 次の単位からは、入口から数えて 長さ × 平均の収量（1 kg/m）。入口へ歩いている途中の人も、同じ（1 kg/m）。
def test_forecast_inside_the_unit():
    w = _world([_picking(12.0, 6.0)])
    f = predict.forecast(w, _phys(), 0, 0.5)
    # 空き 4 kg ≤ 摘める量 1 + 8 m × 0.5 = 5 kg。4 ÷ 0.5 = 8 s。場所は、今の房の 1 kg を引いた 3 kg ÷ 0.5 kg/m = 6 m 先
    assert _fc(f) == pytest.approx((8.0, 0.0, 18.0, False))


def test_forecast_walks_to_the_next_unit():
    w = _world([_picking(12.0, 0.0)])
    f = predict.forecast(w, _phys(), 0, 0.5)
    # 今の房 1 kg + 残り 8 m × 0.5 = 5 kg（10 s）。(0, 20) → (0, 60) を 40 s 歩く。残り 5 kg（10 s）で、5 m 先
    assert _fc(f) == pytest.approx((10.0 + 40.0 + 10.0, 0.0, 65.0, False))
    assert w.board.taken == [True, False]                                 # 台帳は変えない


def test_forecast_enters_the_next_unit_from_its_nearer_end():
    w = _world([_picking(12.0, 0.0)], units=(A, C))
    f = predict.forecast(w, _phys(), 0, 0.5)
    # 今の単位で 5 kg（10 s）。(0, 20) からは C の遠い端 (0, 30) が近い（10 m）。残り 5 kg（10 s）で、そこから奥へ 5 m
    assert _fc(f) == pytest.approx((10.0 + 10.0 + 10.0, 0.0, 35.0, False))


def test_forecast_of_the_last_partial_crate():
    w = _world([_picking(12.0, 0.0)], taken=(True, True))
    f = predict.forecast(w, _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((10.0, 0.0, 20.0, True))           # 1 + 8 m × 0.5 = 5 kg を摘んで、摘む物が尽きる
    v = _world([_picking(20.0, 0.0)], taken=(True, True))                  # 単位の終わりにいて、箱は空。房の残りは 1 kg
    # cea15 F16: 房の残りがあるので、要る。cea15 F9: その 1 kg を摘み終える 1 ÷ 0.5 = 2 s 後
    assert _fc(predict.forecast(v, _phys(), 0, 0.5)) == pytest.approx((2.0, 0.0, 20.0, True))
    v.pickers[0].pick_left = 0.0                                          # 房も摘み終えた（房の終わりと満杯が重なった時）
    g = predict.forecast(v, _phys(), 0, 0.5)
    assert math.isinf(g.dt) and g.last                                    # 箱が空のまま終わる。ロボットは要らない


def test_forecast_adds_the_walk_in_and_the_exchange():
    p = PickerRT(pos=(0.0, 0.0), seq=A.bunches, i=0, phase=P.MOVING)      # 拠点から、単位 A の入口へ歩いている
    f = predict.forecast(_world([p]), _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((10.0 + 20.0, 0.0, 20.0, False))   # 10 m 歩く。10 m で 10 kg（20 s）
    q = _picking(12.0, 0.0)
    q.phase, q.busy_s = P.EXCHANGING, 7.0                                 # 交換の残り 7 s
    g = predict.forecast(_world([q]), _phys(), 0, 0.5)
    assert _fc(g) == pytest.approx((7.0 + 60.0, 0.0, 65.0, False))     # 交換の残り 7 s ＋ 上の 60 s。場所は同じ (0, 65)


def test_forecast_falls_back_without_units():
    p = PickerRT(pos=(0.0, 12.0), seq=(), crate_kg=4.0, pick_left=20.0, phase=P.PICKING)
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=())
    f = predict.forecast(w, _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((12.0, 0.0, 12.0, False))          # 従来の見込み（場所は今いる場所）
    assert math.isinf(predict.forecast(w, _phys(), 0, 0.0).dt)


def test_nearest_does_not_claim_and_claim_nearest_takes_the_same_unit():
    """UnitBoard.nearest は台帳を変えない。claim_nearest は、同じ単位を選んで、取った印を付ける。"""
    w = _world([], units=(A, B, C), taken=(True, False, False))
    assert w.board.nearest((0.0, 20.0), w.field, w.lane_pitch) == (2, True)        # C の遠い端 (0, 30) が 10 m で最寄り
    assert w.board.nearest((0.0, 20.0), w.field, w.lane_pitch, skip=frozenset({2})) == (1, False)   # C を除けば B（近い端まで 40 m）
    assert w.board.taken == [True, False, False]
    unit, rev = w.board.claim_nearest((0.0, 20.0), w.field, w.lane_pitch)
    assert unit is C and rev and w.board.taken == [True, False, True]


# ===== 設定（dispatch.early） =====
SETUPS = ["cea02_milkrun", "cea03_milkrun_sweep", "cea03b_cross_aisles", "cea07_crate_buffer", "cea08_field_inputs",
          "cea09_pair", "cea09_zone", "cea10_depot_relocation", "cea13_worker_inputs", "cea16_vehicle_handling"]


@pytest.mark.parametrize("exp", SETUPS)
def test_setups_from_02_on_use_the_path_rule(exp):
    assert load_setup(exp).dispatch.early == "path"


def test_the_meeting_version_and_01_keep_the_old_rule():
    assert load_setup("exp008").dispatch.early == "legacy"
    assert load_setup("cea01_crew_size", variant="A").dispatch.early == "legacy"


def test_path_rule_needs_the_fifo_order():
    with pytest.raises(ValueError, match="full_order: fifo"):
        DispatchParams(wait_aware_dwell_weight=1.0, early="path")           # 配車の順の既定は pid
    assert DispatchParams(wait_aware_dwell_weight=1.0, full_order="fifo", early="path").early == "path"


# ===== 配車（policy._early_plan）。摘む速さの見込みは 0.15625 kg/s（履歴なし）、ロボットは 10 m/s =====
def _one(crate: float, *robots: RobotRT) -> World:
    """単位 A2（(0, 40)〜(0, 60)）の (0, 50) で摘んでいる 1 人と、ロボット。"""
    a2 = _unit(0, 40.0, 60.0)
    p = PickerRT(pos=(0.0, 50.0), seq=a2.bunches, i=1, crate_kg=crate, pick_left=1.0, phase=P.PICKING)
    return _world([p], robots, units=(a2,), taken=(True,))


def test_early_mode_reads_the_setting():
    assert early_mode(_phys()) == "path" and early_mode(_phys(early="legacy")) == "legacy"
    assert early_mode(SimpleNamespace()) == "legacy"


def test_robot_at_the_depot_leaves_at_the_deadline():
    """拠点のロボット: 拠点に寄って行く秒 = 着くまでの秒。空き 0.875 kg なら 5.6 s 後に満杯。今の房の残り 1 kg の中で
    満杯になるので、見込んだ場所は今いる (0, 50)。拠点から 50 m ÷ 10 = 5.0 s。5.6 > 5.0 なので、まだ出ない。
    空き 0.75 kg（4.8 s ≤ 5.0 s。場所は同じ (0, 50)）なら出る。"""
    w = _one(10.0 - 0.875, RobotRT(pos=(0.0, 0.0)))
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase) == (None, R.IDLE)
    w = _one(10.0 - 0.75, RobotRT(pos=(0.0, 0.0)))
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    r = w.robots[0]
    assert (r.serving, r.phase, r.goal) == (0, R.TO_PICKUP, _at(50.0))
    assert w.n_due_now == 1


def test_robot_in_the_field_goes_when_the_depot_detour_is_too_long():
    """畑の中の空のロボット (0, 48)。満杯まで 16 s（空き 2.5 kg。今の房の 1 kg の後、1.5 kg ÷ 0.5 kg/m = 3 m 先の
    (0, 53)）なら、拠点に寄って 4.8 + 5.3 = 10.1 s で間に合う → 拠点へ戻る。満杯まで 8 s（空き 1.25 kg。0.25 ÷ 0.5 =
    0.5 m 先の (0, 50.5)）なら、拠点に寄ると 4.8 + 5.05 = 9.85 s で間に合わない → 今、直接向かう。従来の決まり
    （early: legacy）は、8 s でも出さない（拠点から 5 s の期限が来ていない）。"""
    w = _one(7.5, RobotRT(pos=(0.0, 48.0), phase=R.RETURNING, ready=False))
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase, w.robots[0].goal) == (None, R.RETURNING, None)
    w = _one(8.75, RobotRT(pos=(0.0, 48.0), phase=R.RETURNING, ready=False))
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase, w.robots[0].goal) == (0, R.TO_PICKUP, _at(50.5))
    w = _one(8.75, RobotRT(pos=(0.0, 48.0), phase=R.RETURNING, ready=False))
    PredictiveAdaptive().dispatch(w, _phys(early="legacy"), 0.0)
    assert (w.robots[0].serving, w.robots[0].phase) == (None, R.RETURNING)


def test_loaded_robot_counts_the_unloading_in_the_detour():
    """荷台に 1 箱（積載 3）で (0, 48) にいる: 拠点に寄ると 4.8 ＋ 降ろす 10 ＋ 5.3 = 20.1 s。満杯まで 16 s（見込んだ
    場所は (0, 53)。上のテストと同じ）なら間に合わない → 直接向かう（空のロボットなら、同じ 16 s で拠点へ戻った）。
    拠点へ向かう途中なら、呼び戻しに数える。"""
    r = RobotRT(pos=(0.0, 48.0), phase=R.TO_DEPOT, bin_count=1, carrying_kg=10.0, ready=False)
    w = _one(7.5, r)
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert (r.serving, r.phase, r.goal, r.n_recalled) == (0, R.TO_PICKUP, _at(53.0), 1)
    full = RobotRT(pos=(0.0, 48.0), phase=R.TO_DEPOT, bin_count=3, carrying_kg=30.0, ready=False)
    w = _one(7.5, full)
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert (full.serving, full.phase, full.n_recalled) == (None, R.TO_DEPOT, 0)   # 満載は当てない


def test_the_robot_that_gets_there_first_is_chosen():
    """2 台: (0, 48) で交換の残り 5 s のロボット（着くまで 5 + 0.2 = 5.2 s）と、拠点のロボット（5.0 s）。
    満杯まで 3.2 s（空き 0.5 kg。今の房の残り 1 kg の中で満杯になるので、場所は今いる (0, 50)）。早く着く拠点の
    ロボットが出る。"""
    busy = RobotRT(pos=(0.0, 48.0), phase=R.AT_PICKUP, busy_s=5.0, bin_count=1, carrying_kg=10.0, ready=False)
    home = RobotRT(pos=(0.0, 0.0))
    w = _one(9.5, busy, home)
    PredictiveAdaptive().dispatch(w, _phys(3), 0.0)
    assert (home.serving, home.goal) == (0, _at(50.0)) and (busy.serving, busy.phase) == (None, R.AT_PICKUP)


def test_a_robot_on_its_way_is_kept():
    """満杯前の人へ向かっているロボットは、余裕ができても付け替えない。行き先は、今の見込みに合わせ直す。
    従来の決まりは、期限（拠点から 5 s）が来ていなければ、外して拠点へ戻す。"""
    r = RobotRT(pos=(0.0, 48.0), phase=R.TO_PICKUP, serving=0, goal=(0.0, 55.0), ready=False)
    w = _one(0.0, r)                 # 今の房 1 kg + 10 m × 0.5 = 6 kg（38.4 s）で摘む物が尽きる。場所は単位の終わり (0, 60)
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (r.serving, r.phase, r.goal) == (0, R.TO_PICKUP, _at(60.0)) and w.n_due_now == 1
    r = RobotRT(pos=(0.0, 48.0), phase=R.TO_PICKUP, serving=0, ready=False)
    w = _one(0.0, r)
    PredictiveAdaptive().dispatch(w, _phys(early="legacy"), 0.0)
    assert (r.serving, r.phase) == (None, R.RETURNING)


def _two() -> tuple[World, RobotRT, RobotRT]:
    """満杯前の 2 人（0: 満杯まで 32 s、1: 満杯まで 16 s）へ 1 台ずつ向かっている所へ、3 人目が満杯で待つ。"""
    a2, b2 = _unit(0, 40.0, 60.0), _unit(1, 70.0, 90.0)
    p0 = PickerRT(pos=(0.0, 50.0), seq=a2.bunches, i=1, crate_kg=5.0, pick_left=1.0, phase=P.PICKING)
    p1 = PickerRT(pos=(0.0, 80.0), seq=b2.bunches, i=1, crate_kg=7.5, pick_left=1.0, phase=P.PICKING)
    p2 = PickerRT(pos=(0.0, 30.0), seq=(), crate_kg=10.0, phase=P.WAITING)
    r0 = RobotRT(pos=(0.0, 45.0), phase=R.TO_PICKUP, serving=0, ready=False)
    r1 = RobotRT(pos=(0.0, 75.0), phase=R.TO_PICKUP, serving=1, ready=False)
    w = _world([p0, p1, p2], [r0, r1], units=(a2, b2), taken=(True, True))
    w.requests.append(Request(2, (0.0, 30.0)))
    return w, r0, r1


def test_a_waiting_picker_takes_the_robot_whose_picker_fills_last():
    w, r0, r1 = _two()
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (r0.serving, r0.goal) == (2, None)                             # 相手の満杯が遅い方（32 s）のロボットを回す
    assert (r1.serving, r1.goal) == (1, _at(83.0))      # もう 1 台は向かい続ける（空き 2.5 kg。(2.5 − 1) ÷ 0.5 = 3 m 先）
    w, r0, r1 = _two()
    w.robots = (r0, r1, RobotRT(pos=(0.0, 0.0)))                           # 拠点に空いているロボットがいれば、外さない
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (r0.serving, r1.serving, w.robots[2].serving) == (0, 1, 2)


def test_due_counts_a_picker_no_robot_is_left_for():
    """ロボット 1 台に、満杯前の 2 人。0 は (0, 50) で、空き 0.75 kg・満杯まで 4.8 s（今の房の残り 1 kg の中で満杯に
    なるので、見込んだ場所は今いる (0, 50)。拠点から 5.0 s → 余裕 −0.2）。1 は (0, 80) で満杯まで 6.4 s（空き 1.0 kg =
    今の房の残り。場所は (0, 80)。拠点から 8.0 s → 余裕 −1.6）。余裕の小さい 1 へ出す。0 にはロボットが残らないが、
    拠点から出ても間に合わないので、期限が来た人に数える（2 人）。
    0 の空きが 0.875 kg（5.6 s。拠点から 5.0 s で間に合う）なら、数えない（1 人）。"""
    def world(space0: float) -> World:
        a2, b2 = _unit(0, 40.0, 60.0), _unit(1, 70.0, 90.0)
        p0 = PickerRT(pos=(0.0, 50.0), seq=a2.bunches, i=1, crate_kg=10.0 - space0, pick_left=1.0, phase=P.PICKING)
        p1 = PickerRT(pos=(0.0, 80.0), seq=b2.bunches, i=1, crate_kg=9.0, pick_left=1.0, phase=P.PICKING)
        return _world([p0, p1], [RobotRT(pos=(0.0, 0.0))], units=(a2, b2), taken=(True, True))
    w = world(0.75)
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (w.robots[0].serving, w.robots[0].goal, w.n_due_now) == (1, _at(80.0), 2)
    w = world(0.875)
    PredictiveAdaptive().dispatch(w, _phys(), 0.0)
    assert (w.robots[0].serving, w.n_due_now) == (1, 1)


def test_plan_and_gate_view_in_path_mode():
    home = RobotRT(pos=(0.0, 0.0))
    w = _one(10.0 - 0.78125, home)
    pol = PredictiveAdaptive()
    top, kept, free, fill, due = pol._plan(w, _phys(), 0.0)
    assert (top, kept, [r is home for r in free], fill, due) == ([0], set(), [True], {0: 5.0}, [0])
    assert pol.gate_view(w, _phys(), 0.0) == ([0], {0: 5.0})


# ===== ロボットの行き先（agents._pickup） =====
def test_robot_runs_to_the_forecast_place_and_then_to_the_picker():
    r = RobotRT(pos=(0.0, 54.0), phase=R.TO_PICKUP, serving=0, goal=(0.0, 55.0), ready=False)
    w = _one(0.0, r)
    p, phys = w.pickers[0], _phys()
    assert agents._pickup(w, 0, phys, 0.5) == 0.5 and r.pos == (0.0, 55.0)    # 相手 (0, 50) ではなく、見込んだ場所へ
    assert agents._pickup(w, 0, phys, 0.5) == 0.5 and r.pos == (0.0, 55.0)    # 着いたら、そこで待つ
    p.pos, p.crate_kg, p.phase = (0.0, 52.0), 10.0, P.WAITING            # 見込みより手前で満杯になり、この tick の頭から待っている
    p.wait_tick_s = p.cur_wait_s = p.phase_s[P.WAITING] = 0.5
    used = agents._pickup(w, 0, phys, 0.5)
    assert r.pos == (0.0, 52.0) and (r.serving, r.goal, r.n_served) == (None, None, 1)   # 相手のいる場所で交換
    assert used == pytest.approx(0.3)                                      # 3 m ÷ 10 m/s。残り 0.2 s は交換に回る
    assert p.cur_wait_s == 0.0 and p.waits == pytest.approx([0.3]) and p.credit_s == pytest.approx(0.2)


# ===== 足し算（1 人・1 台・積載 2 箱・1 m/s・交換 10 s） =====
def _finish(w: World, phys, pol) -> Clock:
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
    return c


def test_robot_with_room_waits_by_the_picker_and_matches_the_sum():
    """作業者は (0, 40) で 0.15625 kg/s（64 s に 1 箱）、摘む物は 20 kg（収穫単位を持たない世界。見込みは従来の形）。

    足し算（計画書）: 拠点を 23.5 に出て 63.5 に着く。64.0 に満杯、交換 64〜74（荷台 1 箱。空きが残る）。
    交換を始めた次の配車（64.0）: 次の満杯まで 交換の残り 9.5 ＋ 64 = 73.5 s。拠点に寄ると 交換の残り 10 ＋
    40 ＋ 降ろす 10 ＋ 40 = 100 s で間に合わない → この作業者に当てる。交換が済んでも拠点へ向かわず、その場で
    次の満杯を待つ（呼び戻しは 0 回）。138.0 に満杯、交換 138〜148 で満載。拠点 188.0、2 箱降ろして 208.0。
    """
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=0.0, pick_left=20.0, phase=P.PICKING, rate_kg_s=0.15625)
    r = RobotRT(pos=(0.0, 0.0))
    w = World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=(r,))
    c = _finish(w, _phys(2, speed=1.0, exchange=10.0), PredictiveAdaptive())
    assert c.t == 208.0
    assert (r.n_recalled, r.n_served, r.n_tours, r.n_tours_2, r.bin_count, r.phase) == (0, 2, 1, 1, 0, R.IDLE)
    assert (r.n_next_full, r.n_next_early, r.n_next_depot) == (0, 1, 0)
    assert (r.travel_empty_m, r.travel_loaded_m) == pytest.approx((40.0, 40.0), abs=1e-9)
    assert p.phase is P.DONE and p.waits == [0.0, 0.0]
    assert (p.phase_s[P.PICKING], p.phase_s[P.EXCHANGING], p.phase_s[P.WAITING]) == (128.0, 20.0, 0.0)
    assert (p.crates, p.carried_kg, w.delivered_kg) == (2, 20.0, 20.0)
