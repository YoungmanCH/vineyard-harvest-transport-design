"""SimState: 読み取りクエリ（状態フィルタ・予約除外・距離）を単体で検証。"""
from src.sim.state import SimState, PickerRuntime, RobotRuntime
from src.domain.models.field import Field
from src.domain.models.harvest_plot import HarvestPlot, RowSeg
from src.domain.models.picker import Picker
from src.domain.models.robot import Robot
from tests._world import SPEC


def _state() -> SimState:
    field = Field(W=10, H=20)
    plots = [HarvestPlot(segs=(RowSeg(x=i, y0=0.0, y1=20.0),), yield_kg=200.0) for i in range(3)]
    pickers = [PickerRuntime(picker=Picker(pid=i, rate=3.5), status="harvesting", x=0.0, y=0.0, physics=SPEC)
               for i in range(3)]
    robots = [RobotRuntime(robot=Robot(rid=i), status="waiting_at_depot", x=0.0, y=0.0, physics=SPEC)
              for i in range(2)]
    return SimState(field=field, plots=plots, capacity=[10, 10, 10],
                    pickers=pickers, robots=robots, physics=SPEC)


def test_idle_robots_filters_by_status():
    s = _state()
    assert len(s.idle_robots()) == 2
    s.robots[0].status = "moving_to_picker"
    assert [r.rid for r in s.idle_robots()] == [1]


def test_pending_pickers_excludes_reserved_and_not_yet_requested():
    """pending = 満杯(waiting) ∧ 未予約 ∧ 呼出済み(requested)。予約済み・未呼出は除外。"""
    s = _state()
    s.pickers[0].status = "waiting_for_robot"
    s.pickers[1].status = "waiting_for_robot"
    s.pickers[2].status = "waiting_for_robot"
    s.pickers[0].requested = True            # 0,1 は呼出済み（2 は満杯だが未呼出＝request_delay 中）
    s.pickers[1].requested = True
    s.pickers[1].reserved = True             # 1 は予約済み
    assert [p.pid for p in s.pending_pickers()] == [0]   # 2 は未呼出で除外


def test_assignable_excludes_completed_and_reserved():
    s = _state()
    s.pickers[0].status = "completed"
    s.pickers[1].reserved = True
    assert [p.pid for p in s.assignable_pickers()] == [2]


def test_all_pickers_completed():
    s = _state()
    assert not s.all_pickers_completed()
    for p in s.pickers:
        p.status = "completed"
    assert s.all_pickers_completed()


def test_depot_distance_manhattan_from_corner():
    s = _state()
    s.pickers[0].x, s.pickers[0].y = 3.0, 4.0
    assert s.depot_distance(s.pickers[0]) == 7


def test_runtime_delegates_immutable_params_to_pure_entity():
    """PickerRuntime/RobotRuntime は不変パラメータ（pid/rate/v_walk・rid）を純エンティティへ委譲する。"""
    pr = PickerRuntime(picker=Picker(pid=2, rate=4.0, v_walk=0.8), status="harvesting", x=1.0, y=2.0, physics=SPEC)
    assert (pr.pid, pr.rate, pr.v_walk, pr.pos) == (2, 4.0, 0.8, (1.0, 2.0))
    rr = RobotRuntime(robot=Robot(rid=5), status="waiting_at_depot", x=0.0, y=0.0, physics=SPEC)
    assert (rr.rid, rr.pos, rr.dest) == (5, (0.0, 0.0), None)
