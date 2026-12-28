"""DES の状態遷移（FSM メカニクス）＝各イベントを状態遷移として適用する関数群。

Engine（loop＋dispatcher コマンド＋facade）から切り出した。各関数は eng（Engine）を受け、
eng.state/events/rec/trace/dispatcher と eng の facade（_full_pos / _work_time / fill_walltime 等）を使う。
連鎖: crate_full →(要求)→ depart → arrive_service → start_exchange → exchange_done →
      arrive_depot → unload_done →(robot idle 通知)。巡回: start_patrol_leg → arrive_patrol。
予測早着: arrive_service で未満杯 → 現地待機。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..domain import layout
from ..domain.geometry import distance
from ..domain.models.picker import PickerStatus
from ..domain.models.robot import RobotStatus
from . import commands
from . import kinematics as kin
from .events import EventKind
from .state import PickerRuntime, RobotRuntime

if TYPE_CHECKING:
    from .engine import Engine


def emit_harvest(eng: "Engine", p: PickerRuntime, t: float) -> None:
    """次の crate を収穫する区間（蛇行 F(done)→F(done+1)）を emit＝収穫中だけ前進する動き。"""
    if not eng.trace.enabled:
        return
    Yp = eng.state.plot_yield(p.pid)
    box_kg = eng.state.physics.crate.capacity
    f0 = kin.frac_after(Yp, p.crates_done, box_kg)
    f1 = kin.frac_after(Yp, p.crates_done + 1, box_kg)
    eng.trace.path(
        f"picker:{p.pid}",
        PickerStatus.HARVESTING.value,
        t,
        layout.subpath(eng.state.plots[p.pid].segs, f0, f1)
    )


def self_carry_done(eng: "Engine", pid: int, t: float) -> None:
    """自己運搬の完了：担当範囲が未完了なら収穫再開、完了なら終端。"""
    p = eng.state.pickers[pid]
    if p.crates_done >= eng.state.capacity[p.pid]:
        p.status = PickerStatus.COMPLETED
        eng.trace.dwell(
            f"picker:{p.pid}",
            PickerStatus.COMPLETED.value,
            (p.x, p.y),
            t
        )
    else:
        p.status = PickerStatus.HARVESTING
        p.harvest_since = t                              # 戻ってから収穫再開
        eng.events.push(
            eng.fill_walltime(t, p.rate, eng.next_crate_mass_frac(p)),
            EventKind.CRATE_FULL,
            p.pid
        )
        emit_harvest(eng, p, t)


def start_exchange(eng: "Engine", r: RobotRuntime, p: PickerRuntime, t: float) -> None:
    """交換開始: 満杯〜交換までの待ちを記帳し、Picker/Robot を同期して交換中にする。"""
    wait = eng._work_time(
        p.request_time, t)             # 満杯→交換開始の net 待ち（休憩控除・7.A）
    ex = r.exchange_time                                 # 個体別交換時間（無指定は config 既定）
    eng.rec.crate_done(p.pid, wait, ex, t_done=t)        # 箱 1 個分の行を確定
    # Picker / Robot は同期して exchanging
    p.status = PickerStatus.EXCHANGING_CRATE
    r.status = RobotStatus.EXCHANGING_CRATE
    eng.trace.dwell(
        f"picker:{p.pid}",
        PickerStatus.EXCHANGING_CRATE.value,
        eng._full_pos(p),
        t
    )
    eng.trace.dwell(
        f"robot:{r.rid}",
        RobotStatus.EXCHANGING_CRATE.value,
        p.pos,
        t
    )
    eng.events.push(t + ex, EventKind.EXCHANGE_DONE, r.rid, p.pid)


def crate_full(eng: "Engine", pid: int, t: float) -> None:
    """箱が満杯: 純収穫時間を確定し要求状態へ。早着ロボが待機中なら即交換、なければ配車要求。"""
    p = eng.state.pickers[pid]
    # 収穫区間の開始（crate_full のたびに必ず設定済み）
    since = p.harvest_since
    # 純収穫時間（休憩控除・wait と対称・7.A）
    work = eng._work_time(since, t)
    eng.rec.harvest_done(p.pid, work)
    p.observed_fill.append(work)                         # 履歴推定予測型が速度推定に使う
    p.status = PickerStatus.WAITING_FOR_ROBOT
    p.request_time = t
    # 満杯位置 F(k) へ前進＝ロボの会合点
    p.x, p.y = eng._full_pos(p)
    for r in eng.state.robots:                          # 既にロボが待機中なら即交換（予測型の早着）
        if r.status == RobotStatus.WAITING_AT_PICKER and r.dest == p.pid:
            start_exchange(eng, r, p, t)
            return
    # 個体別 call 遅れ（無指定は config 既定）
    rd = p.request_delay
    if rd > 0:
        eng.events.push(t + rd, EventKind.REQUEST, pid)
    else:
        p.requested = True
        eng.dispatcher.on_transport_request(eng, p)
    eng.trace.dwell(
        f"picker:{p.pid}",
        PickerStatus.WAITING_FOR_ROBOT.value,
        eng._full_pos(p),
        t
    )


def request(eng: "Engine", pid: int, t: float) -> None:
    """満杯から request_delay 後の運搬要求発行（call）＝pending 化して配車を起動する。"""
    p = eng.state.pickers[pid]
    p.requested = True
    eng.dispatcher.on_transport_request(eng, p)


def depart(eng: "Engine", rid: int, t: float) -> None:
    """出発: 割当先があればそのピッカーへ移動開始（無ければ depot 待機へ戻す）。"""
    r = eng.state.robots[rid]
    pid = r.dest
    if pid is None:
        r.status = RobotStatus.WAITING_AT_DEPOT
        eng.trace.dwell(
            f"robot:{r.rid}",
            RobotStatus.WAITING_AT_DEPOT.value,
            eng.state.field.depot,
            t
        )
        return
    p = eng.state.pickers[pid]
    r.status = RobotStatus.MOVING_TO_PICKER
    eng.rec.start_active(r.rid, t)
    d = eng._dist_to(p)
    eng.rec.travel(r.rid, d)
    eng.trace.move(
        f"robot:{r.rid}",
        RobotStatus.MOVING_TO_PICKER.value,
        # 会合点＝満杯位置 F(k)
        eng.state.field.depot,
        eng._full_pos(p),
        t
    )
    eng.events.push(
        t + eng._travel_time(d, r.speed),
        EventKind.ARRIVE_SERVICE,
        r.rid
    )


def arrive_service(eng: "Engine", rid: int, t: float) -> None:
    """割当先に到着: 満杯なら交換開始、未満杯なら現地待機（予測型の早着）。"""
    r = eng.state.robots[rid]
    p = eng.state.pickers[r.dest]
    r.x, r.y = eng._full_pos(p)                          # 会合点＝満杯位置 F(k)
    if p.status == PickerStatus.WAITING_FOR_ROBOT:
        start_exchange(eng, r, p, t)
    else:
        r.status = RobotStatus.WAITING_AT_PICKER         # 予測型の早着: 満杯まで待機
        eng.trace.dwell(
            f"robot:{r.rid}",
            RobotStatus.WAITING_AT_PICKER.value,
            eng._full_pos(p),
            t
        )


def exchange_done(eng: "Engine", rid: int, pid: int, t: float) -> None:
    """交換完了: ピッカーは 1 箱進めて完了 or 収穫再開、ロボは満杯箱を持って depot へ。"""
    r = eng.state.robots[rid]
    p = eng.state.pickers[pid]
    # 積荷戻りは交換位置 F(k)（往復対称）から
    d = distance(p.pos, eng.state.field.depot)
    exchange_pos = p.pos                                 # 交換位置 F(k)＝会合点＝復路の起点
    p.crates_done += 1                                   # ピッカー: 1 crate 完了
    cap = eng.state.capacity[p.pid]
    p.x, p.y = eng.state.harvest_pos(p.pid, eng._harvest_frac(p))
    if p.crates_done >= cap:
        p.status = PickerStatus.COMPLETED                # 担当範囲を採り切って完了（方式非依存）
        eng.trace.dwell(
            f"picker:{p.pid}",
            PickerStatus.COMPLETED.value,
            (p.x, p.y),
            t
        )
    else:
        p.status = PickerStatus.HARVESTING
        p.harvest_since = t                              # 次の収穫区間の開始時刻
        eng.events.push(
            eng.fill_walltime(t, p.rate, eng.next_crate_mass_frac(p)),
            EventKind.CRATE_FULL,
            p.pid
        )
        emit_harvest(eng, p, t)                          # 次 crate の収穫区間（前進）を開始
    p.reserved = False
    p.requested = False
    # ロボ: 満杯 crate を集荷拠点へ（d は前進前に確定）
    eng.rec.travel(r.rid, d)
    eng.rec.add_loaded(r.rid, eng._travel_time(d, r.speed))   # 積荷で動いた時間（E_t 用）
    eng.rec.served(r.rid)                                # 運んだ crate 数
    r.status = RobotStatus.MOVING_TO_DEPOT
    eng.trace.move(
        f"robot:{r.rid}",
        RobotStatus.MOVING_TO_DEPOT.value,
        exchange_pos,
        eng.state.field.depot,
        t
    )
    eng.events.push(
        t + eng._travel_time(d, r.speed),
        EventKind.ARRIVE_DEPOT,
        r.rid
    )


def arrive_depot(eng: "Engine", rid: int, t: float) -> None:
    """depot 到着: 荷下ろしを開始する（UNLOAD_DONE を予約）。"""
    r = eng.state.robots[rid]
    r.x, r.y = eng.state.field.depot
    r.status = RobotStatus.UNLOADING
    eng.trace.dwell(
        f"robot:{r.rid}",
        RobotStatus.UNLOADING.value,
        eng.state.field.depot,
        t
    )
    eng.events.push(t + r.unload_time, EventKind.UNLOAD_DONE, r.rid)


def unload_done(eng: "Engine", rid: int, t: float) -> None:
    """荷下ろし完了: 稼働を締めて idle 化し、dispatcher に空きを通知する。"""
    r = eng.state.robots[rid]
    eng.rec.end_active(r.rid, t)
    r.status = RobotStatus.WAITING_AT_DEPOT
    eng.trace.dwell(
        f"robot:{r.rid}",
        RobotStatus.WAITING_AT_DEPOT.value,
        eng.state.field.depot,
        t
    )
    eng.dispatcher.on_robot_idle(eng, r)


def arrive_patrol(eng: "Engine", rid: int, _: float) -> None:   # 第3引数 t は統一シグネチャ上受けるが未使用
    """巡回脚の到着: ロボを目標位置に置き、on_arrive_at_waypoint に委ねる。"""
    r = eng.state.robots[rid]
    p = eng.state.pickers[r.dest]
    r.x, r.y = p.pos
    eng.dispatcher.on_arrive_at_waypoint(eng, r)


def wake(eng: "Engine", rid: int, t: float) -> None:
    """休憩 depot 待機ロボの再稼働判定: まだ休止中なら作業再開時刻へ再予約、明けていれば配車再開。"""
    r = eng.state.robots[rid]
    if r.status == RobotStatus.MOVING_TO_DEPOT:         # 戻りの到着：拠点に置いて待機化
        r.x, r.y = eng.state.field.depot
        commands.park(eng, r)
    if eng.in_break():                                  # まだ休止中：作業再開時刻に再判定
        eng.events.push(eng.calendar.next_work_start(t), EventKind.WAKE, rid)
    else:
        eng.dispatcher.on_robot_idle(eng, r)            # 作業再開：巡回/配車を再開
