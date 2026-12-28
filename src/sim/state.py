"""シミュレーションの実行状態（場・エンティティ + per-entity の実行時状態 + 読み取りクエリ）。

不変パラメータ（pid/rate/v_walk・rid）は純データ `Picker`/`Robot` が持ち、**実行中に変わる状態は
各エンティティの runtime 小オブジェクト**（`PickerRuntime`/`RobotRuntime`）に集約する。これで
「1 エンティティの状態はその runtime に全部ある」＝散らばった並列 dict（予約・宛先・要求時刻…）が消える。

副作用なし・イベントや測定に依存しないため、単体で構築して各クエリを検証できる
（テスト容易性のためエンジンから分離した）。状態を変えるのはエンジン側のコマンド/物理。
"""
from __future__ import annotations
from dataclasses import dataclass, field as _field

from ..domain.ports import PhysicsParams
from ..domain import layout
from ..domain.geometry import dist_from_depot
from ..domain.models.harvest_plot import HarvestPlot
from ..domain.models.field import Coordinate, Field
from ..domain.models.picker import Picker, PickerStatus
from ..domain.models.robot import Robot, RobotStatus


@dataclass
class PickerRuntime:
    """1 ピッカーの実行時状態。不変パラメータは `picker`、可変状態はここ。

    可変（実行中に更新）: status / x / y / crates_done / request_time / harvest_since /
    reserved（ロボ予約済み）/ requested（運搬要求 call 発行済み・gate）/ observed_fill（履歴推定用）。
    """
    picker: Picker
    status: PickerStatus
    x: float
    y: float
    physics: PhysicsParams             # 注入設定（個体 override 無時の既定の源・DI）
    crates_done: int = 0
    request_time: float = 0.0          # s  満杯になった時刻（待ち＝交換開始−request_time の起点）
    harvest_since: float = 0.0         # s  現在の収穫区間の開始時刻（満杯予測と t_ef 算定の唯一の真値）
    reserved: bool = False             # ロボに予約済み（二重割当の防止）
    # 運搬要求(call)を発行済み（request_delay 後に True・=0 は満杯と同時）
    requested: bool = False
    observed_fill: list[float] = _field(
        default_factory=list)  # 過去の「1箱の純収穫秒」（履歴推定予測型が使う）

    @property
    def pid(self) -> int:
        return self.picker.pid

    @property
    def rate(self) -> float:
        return self.picker.rate

    @property
    def v_walk(self) -> float | None:
        return self.picker.v_walk

    @property
    def request_delay(self) -> float:
        """満杯→call の遅れ [s]（個体値、無ければ注入 physics.picker.request_delay）。"""
        return self.picker.request_delay if self.picker.request_delay is not None else self.physics.picker.request_delay

    @property
    def self_unload_time(self) -> float:
        """自己運搬の荷下ろし [s]（個体値、無ければ注入 physics.picker.self_unload_time）。"""
        return self.picker.self_unload_time if self.picker.self_unload_time is not None else self.physics.picker.self_unload_time

    @property
    def pos(self) -> tuple[float, float]:
        """現在位置 (x, y) [m] をタプルで返す。"""
        return (self.x, self.y)


@dataclass
class RobotRuntime:
    """1 ロボの実行時状態。不変パラメータは `robot`、可変状態はここ。

    可変: status / x / y / dest（割当先 pid・None=未割当）/ free_at（現サイクル完了で再 idle になる予測時刻）。
    """
    robot: Robot
    status: RobotStatus
    x: float
    y: float
    physics: PhysicsParams             # 注入設定（個体 override 無時の既定の源・DI）
    dest: int | None = None            # 割当先 picker の pid（None=未割当）
    free_at: float = 0.0               # s  reject の最早ロボ到着見積りに使う再稼働予測時刻

    @property
    def rid(self) -> int:
        return self.robot.rid

    @property
    def speed(self) -> float:
        """走行速度 [m/s]（個体値、無ければ注入 physics.robot.speed）。"""
        return self.robot.speed if self.robot.speed is not None else self.physics.robot.speed

    @property
    def exchange_time(self) -> float:
        """箱交換時間 [s]（個体値、無ければ注入 physics.robot.exchange_time）。"""
        return self.robot.exchange_time if self.robot.exchange_time is not None else self.physics.robot.exchange_time

    @property
    def unload_time(self) -> float:
        """拠点荷下ろし時間 [s]（個体値、無ければ注入 physics.robot.unload_time）。"""
        return self.robot.unload_time if self.robot.unload_time is not None else self.physics.robot.unload_time

    @property
    def pos(self) -> tuple[float, float]:
        """現在位置 (x, y) [m] をタプルで返す。"""
        return (self.x, self.y)


@dataclass
class SimState:
    """1 実行分の場・エンティティ（runtime）。

    構築時に確定: field / plots / capacity（pid index で据置）。
    実行中に更新: pickers / robots の各 runtime（散らばった並列 dict は runtime へ畳んだ）。
    """

    field: Field
    # pid → 担当範囲（収穫位置 position(f) と総収量 yield_kg）
    plots: list[HarvestPlot]
    capacity: list[int]                 # pid → 総 crate 数（= ⌈収量/箱容量⌉）
    pickers: list[PickerRuntime]
    robots: list[RobotRuntime]
    physics: PhysicsParams              # 注入された解決済み設定（physics）。kinematics/engine が参照（DI）

    # ---- 読み取りクエリ（dispatcher の候補選定・終了判定が使う）----
    def idle_robots(self) -> list[RobotRuntime]:
        """割当可能（集荷拠点で待機中）なロボ。"""
        return [r for r in self.robots if r.status == RobotStatus.WAITING_AT_DEPOT]

    def pending_pickers(self) -> list[PickerRuntime]:
        """満杯で未予約・呼出済みの待ち要求。"""
        return [p for p in self.pickers if self.is_pending(p)]

    def assignable_pickers(self) -> list[PickerRuntime]:
        """未完了かつ未予約のピッカー（満杯前も含む。予測型用）。"""
        return [
            p for p in self.pickers
            if p.status != PickerStatus.COMPLETED and not p.reserved
        ]

    def is_pending(self, p: PickerRuntime) -> bool:
        # 満杯かつ未予約かつ**運搬要求を発行済み**（call 済み）。request_delay=0 は満杯と同時に発行済み。
        return (
            p.status == PickerStatus.WAITING_FOR_ROBOT
            and not p.reserved and p.requested
        )

    def all_pickers_completed(self) -> bool:
        return all(p.status == PickerStatus.COMPLETED for p in self.pickers)

    def depot_distance(self, p: PickerRuntime) -> float:
        """集荷拠点から picker までの片道距離 [m]。"""
        return dist_from_depot(self.field, p.pos)

    def harvest_pos(self, pid: int, fraction: float) -> Coordinate:
        """picker pid の収穫進捗 fraction ∈ [0,1] に対応する実位置 (x,y) [m]。"""
        return layout.position(self.plots[pid].segs, fraction)

    def plot_yield(self, pid: int) -> float:
        """picker pid の担当範囲の総収量 [kg]（位置・部分箱計算の真値）。"""
        return self.plots[pid].yield_kg

    def request_time_of(self, p: PickerRuntime) -> float:
        """picker が満杯になり運搬要求を発行した wall 時刻 [s]（待ち＝交換開始−これ の起点）。"""
        return p.request_time

    def harvest_since_of(self, p: PickerRuntime) -> float:
        """picker の現在の収穫区間の開始時刻 [s]（harvesting 中前提）。"""
        return p.harvest_since

    def observed_fill_of(self, p: PickerRuntime) -> list[float]:
        """picker の過去の「1箱の純収穫秒」の観測列（履歴推定予測型が平均レートを推定）。"""
        return p.observed_fill
