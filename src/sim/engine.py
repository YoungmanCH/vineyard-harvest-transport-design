"""シミュレーション・エンジン（DES カーネル）: イベントを回して**シミュレーションを走らせる**。

責務: ① **run（イベントループ）＋ step（1 イベント→遷移を駆動）＋ 終了判定（_is_finished）＝
シミュレーションの実行そのもの**。② mechanics / commands が参照する見積り・座標 facade と reject 見積りを公開。

別ドメインへ分離済み: 状態遷移＝mechanics.py／dispatcher コマンド＝commands.py／reject 経済性＝
transport_choice.py。ここに持たないもの（＝Simulator）: 構築・初期投入・dispatcher 起動・結果集計。
"""
from __future__ import annotations

from typing import Protocol

from . import kinematics as kin
from . import mechanics
from . import transport_choice
from .recorder import Recorder, TraceEmitter
from ..domain.models.robot import RobotStatus
from ..domain.models.field import Coordinate
from .events import EventKind, EventQueue, SERVICE_EVENTS
from .crew import LaborCalendar
from .state import SimState, PickerRuntime, RobotRuntime

# 無限ループ検知の安全弁（研究パラメータではなく内部ガード）。
_MAX_EVENTS = 5_000_000


class DispatcherProtocol(Protocol):
    """Engine がコールバックする配車方式の契約（4 フック）。具体実装は dispatchers/。

    呼び出し主の Engine（下位＝機構）がこの契約を所有し、dispatchers（上位＝方針）が構造的に満たす。
    """

    def setup(self, sim: Engine) -> None: ...
    def on_transport_request(
        self, sim: Engine, picker: PickerRuntime) -> None: ...

    def on_robot_idle(self, sim: Engine, robot: RobotRuntime) -> None: ...
    def on_arrive_at_waypoint(
        self, sim: Engine, robot: RobotRuntime) -> None: ...


class Engine:
    def __init__(
        self,
        state: SimState,
        events: EventQueue,
        rec: Recorder,
        dispatcher: DispatcherProtocol,
        t_cycle: float,
        record_trace: bool = False,
        calendar: LaborCalendar | None = None
    ):
        self.state = state
        self.events = events
        self.rec = rec
        self.dispatcher = dispatcher
        # 2D 可視化トレース発行（無効時 no-op）
        self.trace = TraceEmitter(rec, state.field.H, record_trace)
        self.calendar = calendar           # 固定休憩スケジュール（None=休憩なし）
        self._t_cycle = t_cycle            # s  ロボ 1 サイクルの設計所要（reject の待ち見積りで使う）
        self.t = 0.0

        # イベント種別 → 状態遷移関数（mechanics）。遷移本体は mechanics.py。
        self._handlers = {
            EventKind.CRATE_FULL: mechanics.crate_full,
            EventKind.REQUEST: mechanics.request,
            EventKind.DEPART: mechanics.depart,
            EventKind.ARRIVE_SERVICE: mechanics.arrive_service,
            EventKind.ARRIVE_PATROL: mechanics.arrive_patrol,
            EventKind.EXCHANGE_DONE: mechanics.exchange_done,
            EventKind.ARRIVE_DEPOT: mechanics.arrive_depot,
            EventKind.UNLOAD_DONE: mechanics.unload_done,
            EventKind.SELF_CARRY_DONE: mechanics.self_carry_done,
            EventKind.WAKE: mechanics.wake,
        }

    # ===== シミュレーションの実行（DES カーネル）=====
    def run(self) -> None:
        """シミュレーションを走らせる: イベントが尽きる or 終了条件まで step を回す。"""
        guard = 0
        while self.events:
            guard += 1
            if guard > _MAX_EVENTS:
                raise RuntimeError("event guard tripped (infinite loop?)")
            self.step()
            if self._is_finished():
                break

    def _is_finished(self) -> bool:
        """全 picker 完了 ∧ 全ロボ待機 ∧ 運搬イベント枯渇なら True。"""
        return (
            self.state.all_pickers_completed()
            and all(r.status == RobotStatus.WAITING_AT_DEPOT for r in self.state.robots)
            and not self.events.contains_kind(SERVICE_EVENTS)
        )

    def step(self) -> None:
        """次のイベントを 1 つ取り出し、対応する遷移（mechanics）を適用して時刻を進める。"""
        t, kind, payload = self.events.pop()
        self.t = t
        # 遷移は mechanics の関数（eng=self を渡す）
        self._handlers[kind](self, *payload, t)

    def seed_trace(self) -> None:
        """初期 pose（t=0）: 各 picker は最初の crate 収穫区間、各 robot は depot 待機。"""
        if not self.trace.enabled:
            return
        for p in self.state.pickers:
            mechanics.emit_harvest(self, p, 0.0)
        for r in self.state.robots:
            self.trace.dwell(
                f"robot:{r.rid}",
                RobotStatus.WAITING_AT_DEPOT.value,
                self.state.field.depot,
                0.0
            )

    # ===== 見積り / 座標 facade（mechanics・commands・dispatcher が参照する読み計算）=====
    def travel_time(self, p: PickerRuntime) -> float:
        """集荷拠点→会合点 F(k) の片道移動時間 [s]（dispatcher 見積り用＝fleet 公称速度）。"""
        return kin.travel_time(kin.dist_to(self.state, p), self.state.physics.robot.speed)

    def _dist_to(self, p: PickerRuntime) -> float:
        """集荷拠点→満杯位置 F(k) の距離 [m]（policy 不変の核）。"""
        return kin.dist_to(self.state, p)

    def _full_pos(self, p: PickerRuntime) -> "Coordinate":
        """満杯位置 F(k)＝robot 会合点・待ち/交換の表示位置。"""
        return kin.full_pos(self.state, p)

    def _travel_time(self, d: float, speed: float) -> float:
        """距離 d [m] を speed [m/s]（per-robot 解決済み）で走破する時間 [s]。"""
        return kin.travel_time(d, speed)

    def fill_walltime(self, t_start: float, rate: float, frac: float = 1.0) -> float:
        """rate [crates/h] で 1 箱が満杯になる wall 時刻 [s]（休憩 calendar 考慮）。"""
        return kin.fill_walltime(self.calendar, t_start, rate, frac)

    def _work_time(self, t0: float, t1: float) -> float:
        """[t0,t1] の実作業秒（休憩 calendar があれば休止を除く／無ければ素の経過）。

        収穫も待ちも「休憩は生産でも待ちでもない」ので同じ控除を当てる（7.A）。
        calendar=None（breaks OFF）では t1−t0＝従来どおり（byte 一致）。
        """
        return (t1 - t0) if self.calendar is None else self.calendar.work_between(t0, t1)

    def next_crate_mass_frac(self, p: PickerRuntime) -> float:
        """次に満たす箱が箱容量に占める質量割合 ∈ (0,1]（最後の部分箱のみ <1）。"""
        return kin.crate_mass_frac(
            self.state.capacity[p.pid],
            self.state.plot_yield(p.pid),
            p.crates_done,
            self.state.physics.crate.capacity
        )

    def _harvest_frac(self, p: PickerRuntime) -> float:
        """収穫済み（crates_done 個）時点の進捗（質量割合）∈ [0,1]＝位置算定用。"""
        return kin.frac_after(
            self.state.plot_yield(p.pid),
            p.crates_done,
            self.state.physics.crate.capacity
        )

    def in_break(self) -> bool:
        """いま（self.t）が作業者の休止中か。calendar 無し（breaks OFF）なら常に False＝挙動不変。"""
        return self.calendar is not None and self.calendar.in_break(self.t)

    # ===== reject 経済性（判定本体は transport_choice。ここは公開用の薄い委譲）=====
    def self_carry_time(self, p: PickerRuntime) -> float:
        """作業者 p が満杯箱を自分で運ぶ非生産時間 [s]（transport_choice）。"""
        return transport_choice.self_carry_time(self.state, p)

    def robot_service_time(self, p: PickerRuntime) -> float:
        """いまロボに任せた場合に p が収穫再開できるまでの非生産時間 [s]（transport_choice）。"""
        return transport_choice.robot_service_time(self.state, p, self.t, self._t_cycle)

    def self_carry_beats_robot(self, p: PickerRuntime) -> bool:
        """自分で運ぶ方がロボに任せるより速いか（transport_choice・混雑も織り込む）。"""
        return transport_choice.self_carry_beats_robot(self.state, p, self.t, self._t_cycle)
