"""dispatcher コマンド＝配車方針が sim に対して行う操作（状態を変え、イベントを予約する）。

Engine（シミュレーションの実行＝run/step/終了判定）とは別ドメイン。各関数は eng（Engine）を受け、
eng.state/events/rec/trace と eng の見積り facade（_dist_to / _travel_time / _harvest_frac 等）を使う。
dispatchers/ がフックの中から呼ぶ（assign / start_patrol_leg / service / park / park_until_work /
self_transport）。状態遷移そのものは mechanics.py。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..domain.geometry import distance, field_distance
from ..domain.models.picker import PickerStatus
from ..domain.models.robot import RobotStatus
from . import mechanics
from .events import EventKind
from .state import PickerRuntime, RobotRuntime

if TYPE_CHECKING:
    from .engine import Engine


def assign(
    eng: "Engine",
    robot: RobotRuntime,
    picker: PickerRuntime,
    depart_at: float | None = None
) -> None:
    """ロボをピッカーへ割当て、(depart_at or 即時) に集荷拠点を出発させる。"""
    picker.reserved = True
    robot.dest = picker.pid
    robot.status = RobotStatus.WAITING_FOR_RELEASE
    t_dep = eng.t if depart_at is None else max(eng.t, depart_at)
    if eng.calendar is not None and eng.calendar.in_break(t_dep):
        # 休憩中の出発は作業再開まで遅らせ depot で待機（予測型の先読みも休止）
        t_dep = eng.calendar.next_work_start(t_dep)
    # 反応型サイクルで再び idle になる予測時刻（reject の「最早ロボ到着」見積りに使う）。
    # 反応型サイクル前提。予測型の早着現地待ちでは正しくない＝予測型は reject を使わない前提。
    d = eng._dist_to(picker)
    robot.free_at = t_dep + 2.0 * eng._travel_time(d, robot.speed) \
        + robot.exchange_time + robot.unload_time
    eng.events.push(t_dep, EventKind.DEPART, robot.rid)


def start_patrol_leg(eng: "Engine", robot: RobotRuntime, picker_idx: int) -> None:
    """巡回方式: ロボを picker_idx へ向かわせ、到着時に on_arrive_at_waypoint を呼ぶ。

    距離は**ロボの現在地→目標ピッカー**の Manhattan（depot 起点ではない・圃場端の通路経由）。
    """
    robot.dest = picker_idx
    p = eng.state.pickers[picker_idx]
    robot.status = RobotStatus.PATROLLING
    eng.rec.start_active(robot.rid, eng.t)
    d = field_distance(robot.pos, p.pos, eng.state.field.H)
    eng.rec.travel(robot.rid, d)
    eng.trace.move(
        f"robot:{robot.rid}",
        RobotStatus.PATROLLING.value,
        robot.pos,
        p.pos,
        eng.t
    )
    eng.events.push(
        eng.t + eng._travel_time(d, robot.speed),
        EventKind.ARRIVE_PATROL,
        robot.rid
    )


def service(eng: "Engine", robot: RobotRuntime, picker: PickerRuntime) -> None:
    """その場で回収（巡回方式が到着先で満杯を見つけたとき）＝交換を開始する。"""
    picker.reserved = True
    mechanics.start_exchange(eng, robot, picker, eng.t)


def park(eng: "Engine", robot: RobotRuntime) -> None:
    """ロボを停止（待機化、稼働時間を確定）。"""
    eng.rec.end_active(robot.rid, eng.t)
    robot.status = RobotStatus.WAITING_AT_DEPOT
    eng.trace.dwell(
        f"robot:{robot.rid}",
        RobotStatus.WAITING_AT_DEPOT.value,
        robot.pos,
        eng.t
    )


def park_until_work(eng: "Engine", robot: RobotRuntime) -> None:
    """休憩中のロボを集荷拠点へ戻して待機させ、作業再開時刻に再稼働(WAKE)させる。

    depot にいればその場で待機、depot 以外なら戻りの走行を計上して移動、到着(WAKE)で待機にする。
    """
    depot = eng.state.field.depot
    if robot.pos == depot:
        park(eng, robot)
        eng.events.push(
            eng.calendar.next_work_start(eng.t),
            EventKind.WAKE,
            robot.rid
        )
    else:
        d = distance(robot.pos, depot)                       # 戻りの走行（巡回途中→拠点）
        eng.rec.travel(robot.rid, d)
        robot.status = RobotStatus.MOVING_TO_DEPOT
        eng.trace.move(
            f"robot:{robot.rid}",
            RobotStatus.MOVING_TO_DEPOT.value,
            robot.pos,
            depot,
            eng.t
        )
        eng.events.push(
            eng.t + eng._travel_time(d, robot.speed),
            EventKind.WAKE,
            robot.rid
        )


def self_transport(eng: "Engine", p: PickerRuntime) -> None:
    """作業者 p が満杯箱を自分で運ぶ。満杯 → 自己運搬（収穫停止）を適用し、運搬完了を予約する。

    ロボは関与しない。非生産時間は self_carry のみ（待ち=0・交換=0）として記帳。運搬完了（往復＋
    荷下ろし後）は SELF_CARRY_DONE で処理する＝最終箱の運搬時間も makespan に含まれる。
    """
    t = eng.t
    sc = eng.self_carry_time(p)
    eng.rec.crate_done(
        p.pid,
        wait=0.0,
        exchange=0.0,
        self_carry=sc,
        t_done=t
    )  # 収穫は harvest_done で保留済み
    p.crates_done += 1
    p.x, p.y = eng.state.harvest_pos(p.pid, eng._harvest_frac(p))
    p.reserved = False
    p.requested = False
    p.status = PickerStatus.SELF_TRANSPORTING            # 運搬中（収穫停止・未完了）
    eng.trace.round_trip(
        f"picker:{p.pid}",
        PickerStatus.SELF_TRANSPORTING.value,
        (p.x, p.y),
        eng.state.field.depot,
        t
    )   # depot へ往復する動き
    eng.events.push(t + sc, EventKind.SELF_CARRY_DONE, p.pid)
