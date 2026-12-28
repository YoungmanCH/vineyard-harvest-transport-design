"""個体別パラメータの外部設定（picker request_delay/self_unload・robot exchange/unload）。

設計（11_review_and_plan.md §4.5）: 純エンティティが任意フィールド（既定 None）を持ち、runtime が
None なら config 既定にフォールバック。builder が setup.yaml の overrides マップで個体を上書き。
override 無し＝全エンティティ既定＝byte 一致。
"""
import pytest

from tests._world import SPEC
from tests._physics import ROBOT_SPEED, REQUEST_DELAY, EXCHANGE_TIME, UNLOAD_TIME, SELF_UNLOAD_TIME
from src.config.schema import PickerOverride, RobotOverride
from src.domain.models.picker import Picker
from src.domain.models.robot import Robot
from src.sim.state import PickerRuntime, RobotRuntime
from src.sim.builder import build_state
from tests._world import CONDITIONS
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.analysis.metrics import Metrics


# ---- runtime のフォールバック / 個体値 ----
def test_runtime_falls_back_to_config_default():
    """個体値 None なら runtime プロパティは config 既定を返す。"""
    pr = PickerRuntime(picker=Picker(pid=0, rate=3.5), status="harvesting", x=0.0, y=0.0, physics=SPEC)
    assert pr.request_delay == REQUEST_DELAY and pr.self_unload_time == SELF_UNLOAD_TIME
    rr = RobotRuntime(robot=Robot(rid=0), status="waiting_at_depot", x=0.0, y=0.0, physics=SPEC)
    assert rr.speed == ROBOT_SPEED and rr.exchange_time == EXCHANGE_TIME and rr.unload_time == UNLOAD_TIME


def test_runtime_uses_individual_value():
    """個体値が設定されていれば runtime はそれを返す（config 既定より優先）。"""
    pr = PickerRuntime(picker=Picker(pid=0, rate=3.5, request_delay=5.0, self_unload_time=7.0),
                       status="harvesting", x=0.0, y=0.0, physics=SPEC)
    assert pr.request_delay == 5.0 and pr.self_unload_time == 7.0
    rr = RobotRuntime(robot=Robot(rid=0, speed=0.25, exchange_time=20.0, unload_time=30.0),
                      status="waiting_at_depot", x=0.0, y=0.0, physics=SPEC)
    assert rr.speed == 0.25 and rr.exchange_time == 20.0 and rr.unload_time == 30.0


# ---- builder が overrides マップを反映 ----
def test_builder_applies_picker_overrides(monkeypatch):
    monkeypatch.setattr(SPEC.picker, "overrides", {0: PickerOverride(request_delay=300.0)})
    s = build_state(CONDITIONS["C1"], SPEC)
    assert s.pickers[0].request_delay == 300.0                       # 指定した個体だけ
    assert all(s.pickers[i].request_delay == REQUEST_DELAY for i in range(1, len(s.pickers)))


def test_builder_applies_robot_overrides(monkeypatch):
    monkeypatch.setattr(SPEC.robot, "overrides", {0: RobotOverride(exchange_time=99.0)})
    s = build_state(CONDITIONS["C2"], SPEC)                                # C2 は robots=3
    assert s.robots[0].exchange_time == 99.0
    assert all(s.robots[i].exchange_time == EXCHANGE_TIME for i in range(1, len(s.robots)))


# ---- end-to-end: 個体 override が sim に効く ----
def test_picker_request_delay_override_gates_only_that_picker(monkeypatch):
    """picker 0 だけ request_delay=600 → その人の交換箱は待ち≥600、engine まで伝わる。"""
    monkeypatch.setattr(SPEC.picker, "overrides", {0: PickerOverride(request_delay=600.0)})
    r = Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run()
    w0 = [c.wait for c in r.crates if c.picker_id == 0 and c.exchange > 0.0]
    assert w0 and all(w >= 600.0 - 1e-9 for w in w0)                 # 呼出遅れが厳密に効く


def test_robot_exchange_override_lengthens_exchange(monkeypatch):
    """robot exchange_time を大きくすると、その分 makespan が伸びる（個体値が engine に効く）。"""
    base = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    monkeypatch.setattr(SPEC.robot, "overrides", {0: RobotOverride(exchange_time=120.0)})
    slow = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    assert slow.makespan_h > base.makespan_h


def test_robot_speed_override_changes_distance_time(monkeypatch):
    """robot speed を下げると移動が遅くなり走行時間↑＝makespan が伸びる（速度配線が効く）。"""
    base = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    monkeypatch.setattr(SPEC.robot, "overrides", {0: RobotOverride(speed=ROBOT_SPEED / 2)})  # 低速機
    slow = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    assert slow.makespan_h > base.makespan_h        # 低速で往復が遅い → 全体が伸びる
    assert slow.total_dist == pytest.approx(base.total_dist)   # 距離は同じ（速度だけ違う）


# ---- byte 一致（override 無し＝既定）----
def test_no_overrides_is_byte_identical():
    assert not SPEC.picker.overrides and not SPEC.robot.overrides    # 既定は空
    m = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    assert m.Eff == pytest.approx(0.8754129861568126)
