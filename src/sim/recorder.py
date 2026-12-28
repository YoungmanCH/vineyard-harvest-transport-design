"""測定値の記録（測定の単一責任）。

run 中に **箱(crate)別・ロボ別の生データ（raw long-format）** を貯める。早すぎる集約をしない
（平均・分布は run 後に metrics.Metrics が導出する）。任意で 2D 可視化用の
時刻つき状態スナップショット（trace）も貯める。収穫区間の真値は PickerRuntime.harvest_since が持つ。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..domain.geometry import field_path
from ..domain.models.field import Coordinate
from .records import CrateRow, MoveSegment, RobotRow, RunRecord


@dataclass
class _RobotAcc:
    """1 ロボの集計途中の可変状態。run 後に凍結された RobotRow へ変換する。

    指標を増やすときは「ここに 1 フィールド追加 → 更新メソッド → result() の変換」の一筋で済む
    """
    busy: float = 0.0                    # s 稼働（移動+交換+荷下ろし）
    loaded: float = 0.0                  # s 積荷で移動した時間（満杯 crate を集荷拠点へ）
    distance: float = 0.0                # m 走行距離
    n_served: int = 0                    # 件 運んだ crate 数
    active_since: float | None = None    # 稼働区間の開始時刻（None=非稼働）


class Recorder:
    """1 実行分の生データを蓄積する。"""

    def __init__(self, n_pickers: int, n_robots: int):
        # 箱別 long-format（1 要素 = 1 CrateRow）
        self.crates: list[CrateRow] = []
        # pid → 直近の収穫区間長（crate_done で確定）
        self._pending_harvest: dict[int, float] = {}
        self._seq: list[int] = [0] * n_pickers         # pid → その人の crate 連番
        self.robot_accs = [_RobotAcc() for _ in range(n_robots)]
        # 2D 可視化用トレース（任意）: エンティティごとの MoveSegment 列。
        self.trace: list[MoveSegment] = []
        # entity → (kind, t0, path)
        self._open: dict[str, tuple[str, float, tuple[Coordinate, ...]]] = {}

    def harvest_done(self, pid: int, dt: float) -> None:
        """箱が満杯になった時点の収穫区間長 dt [s] を保留（crate_done で 1 行に確定）。"""
        self._pending_harvest[pid] = dt

    def crate_done(
        self,
        pid: int,
        wait: float,
        exchange: float,
        self_carry: float = 0.0,
        t_done: float = 0.0
    ) -> None:
        """1 箱分の行（収穫・待ち・交換・自己運搬・完了時刻）を確定する。

        ロボ回収: wait + exchange（self_carry=0）。自己運搬(reject/self_transport): self_carry のみ（wait=exchange=0）。
        t_done = この箱が処理された wall 時刻 [s]（throughput 曲線・待ち散布などの作図に使う）。
        """
        harvest = self._pending_harvest.pop(pid, 0.0)
        seq = self._seq[pid]
        self._seq[pid] += 1
        self.crates.append(
            CrateRow(
                picker_id=pid,
                seq=seq,
                harvest=harvest,
                wait=wait,
                exchange=exchange,
                self_carry=self_carry,
                t_done=t_done,
            )
        )

    def travel(self, rid: int, d: float) -> None:
        """ロボ rid の走行距離 [m] を加算。"""
        self.robot_accs[rid].distance += d

    def add_loaded(self, rid: int, dt: float) -> None:
        """満杯 crate を集荷拠点へ運ぶ（積荷）移動時間 [s] を加算。"""
        self.robot_accs[rid].loaded += dt

    def served(self, rid: int) -> None:
        """ロボ rid が crate を 1 個運び終えた（運搬件数 +1）。"""
        self.robot_accs[rid].n_served += 1

    def start_active(self, rid: int, t: float) -> None:
        """ロボ rid の稼働区間の開始を時刻 t で記録（既に稼働中なら無視）。"""
        acc = self.robot_accs[rid]
        if acc.active_since is None:
            acc.active_since = t

    def end_active(self, rid: int, t: float) -> None:
        """ロボ rid の稼働区間を時刻 t で閉じ、その長さを busy 稼働時間に加算する。"""
        acc = self.robot_accs[rid]
        if acc.active_since is not None:
            acc.busy += t - acc.active_since
            acc.active_since = None

    def pose(self, entity: str, kind: str, t: float, path: tuple[Coordinate, ...]) -> None:
        """entity が時刻 t から状態 kind で path を辿る区間を開始（直前の区間を t で閉じて確定）。

        「close-on-next」方式: 各エンティティの区間長は次の遷移時刻で決まる（移動は到着時刻、停止は
        状態変化時刻）。ゼロ長区間（同一時刻の連続遷移）は捨てる。
        """
        prev = self._open.get(entity)
        if prev is not None:
            k0, t0, p0 = prev
            if t > t0:
                self.trace.append(MoveSegment(entity, k0, t0, t, p0))
        self._open[entity] = (kind, t, path)

    def close_all(self, t: float) -> None:
        """run 終了時、開いている全区間を時刻 t（makespan）で閉じる。"""
        for entity, (k0, t0, p0) in self._open.items():
            if t > t0:
                self.trace.append(MoveSegment(entity, k0, t0, t, p0))
        self._open.clear()

    def result(self, cond, makespan: float, method: str, design: dict) -> RunRecord:
        """run 終了後、貯めた生データを 1 実行ぶんの RunRecord（凍結）に変換して返す。

        ロボ別アキュムレータ（可変）を RobotRow（凍結）に変換し、crate 行・trace と束ねる。
        """
        self.close_all(
            makespan)          # 開いている可視化区間を makespan で閉じる（trace 無効時は no-op）
        robots = [
            RobotRow(
                rid=i,
                busy=a.busy,
                loaded=a.loaded,
                distance=a.distance,
                n_served=a.n_served
            )for i, a in enumerate(self.robot_accs)
        ]
        return RunRecord(
            cond=cond.name,
            training=cond.training.name,
            method=method,
            R=cond.R,
            N=cond.N,
            makespan=makespan,
            crates=list(self.crates), robots=robots, design=design, trace=self.trace,
        )


class TraceEmitter:
    """record_trace 時のみ Recorder に pose を積む発行器（無効時は全メソッド no-op）。

    engine から抽出。engine（FSM）が遷移のたびに move/dwell/path/round_trip を呼ぶだけで、
    record_trace ゲートと経路構築（field_path＝コストと同一経路）をここに閉じる。metrics には無関係。
    """

    def __init__(self, rec: Recorder, field_h: float, enabled: bool):
        self.rec = rec
        self.h = field_h               # 圃場高さ（field_path の端通路経由に使う）
        self.enabled = enabled

    def move(self, entity: str, kind: str, frm: Coordinate, to: Coordinate, t: float) -> None:
        """移動区間（経路＝field_path＝コストと同一。viz は等速で辿る＝速度が sim と一致）。"""
        if self.enabled:
            self.rec.pose(entity, kind, t, field_path(frm, to, self.h))

    def dwell(self, entity: str, kind: str, pos: Coordinate, t: float) -> None:
        """停止区間（path は1点）。"""
        if self.enabled:
            self.rec.pose(entity, kind, t, (pos,))

    def path(self, entity: str, kind: str, t: float, path: tuple[Coordinate, ...]) -> None:
        """既製ポリライン区間（収穫の蛇行 subpath など engine が構築した経路）。"""
        if self.enabled:
            self.rec.pose(entity, kind, t, path)

    def round_trip(self, entity: str, kind: str, frm: Coordinate, to: Coordinate, t: float) -> None:
        """往復区間（frm→to→frm。自己運搬で作業者が拠点へ運んで戻る動き）。"""
        if self.enabled:
            out = field_path(frm, to, self.h)
            self.rec.pose(entity, kind, t, out + tuple(reversed(out))[1:])
