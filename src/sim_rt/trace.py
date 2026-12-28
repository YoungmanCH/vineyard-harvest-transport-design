"""sim_rt viz の入力契約（sim_rt が産み analysis.viz_rt が消費＝順方向依存）。

frame = ある tick の世界の実状態スナップ。DES の sim.records.MoveSegment とは別物：
あちらは「区間＋経路」を viz が等速補間する／こちらは「tick の実位置」をそのまま並べる（補間しない＝実状態投影）。
sim_rt は sim(DES) に依存しないため、自分の契約を自分で持つ（兄弟結合を作らない）。

果房の描画契約（設計 projects/exp008/00・旧 seqs の 3 責務分離）:
  harvest_events = 果房の消費イベント（動的・HarvestRecorder が毎 tick 検出）＝**果房の唯一の格納源**。
                   全果房を各 1 回被覆する（完走=finite・打ち切りは未収穫を t=inf で載せる・§5.2）。
  all_bunches    = 圃場の全果房座標（静的俯瞰）＝harvest_events から**導出**するプロパティ（D13・二重格納しない）。
  残果房(t) = {e ∈ harvest_events : e.t > t}。t=inf の未収穫は常に残存＝打ち切り run でも全果房を被覆。
"""
from __future__ import annotations
from dataclasses import dataclass

from ..domain.models.field import Coordinate
from .state import P, R


@dataclass(frozen=True)
class HarvestPoint:
    """1 果房の消費イベント（実状態投影）。CrateEvent の果房版。

    順序契約: harvest_events 内で t は非減少（capture が tick 順に emit・finalize の inf は末尾）
    ＝viz_rt が searchsorted の接尾辞で残果房を O(log B) で引ける前提（設計00 D4/D7）。
    pid=-1 は「打ち切り時点で未割当（UnitBoard の未取得単位）」の残果房（t=inf のみ・診断図の pid 集計から自然に外れる）。
    """
    x: float
    y: float
    t: float           # この果房を摘み終えた時刻 [s]。未収穫（打ち切り）は math.inf
    pid: int           # 摘んだ（or 担当中の）作業者。未割当は -1


@dataclass(frozen=True)
class PickerSnap:
    """ある tick の 1 picker の実状態（座標・FSM 相・収穫進捗・在荷・休憩中か）。

    resting は rest_remaining_s>0 の写し（相は休憩で変えない sim 設計＝doc06/02 §12 を尊重し、
    描画が休憩を知るための派生フラグ。metrics は frames を読まない＝byte 一致・設計00 §7）。
    """
    pos: Coordinate
    phase: P
    i: int            # 消費済み果房数（= 現 seq 先頭からの収穫済み本数。残果房判定には使わない）
    crate_kg: float
    resting: bool = False


@dataclass(frozen=True)
class RobotSnap:
    """ある tick の 1 robot の実状態（座標・FSM 相・積荷・充填待ちか）。

    waiting_at_picker は「TO_PICKUP で担当手前 pickup_radius に到着済み・担当が未満杯」＝予測型の
    早着待ち（現地静止）。移動中の TO_PICKUP と色で区別するための派生フラグ（設計00 §7・設計06 keep モード）。
    """
    pos: Coordinate
    phase: R
    carrying_kg: float
    waiting_at_picker: bool = False
    attached: bool = False   # cea09: 追従で、相手のそばに付いている（相は TO_PICKUP のまま。追従でない方式では偽）


@dataclass(frozen=True)
class Frame:
    """ある tick の世界の実状態（時刻＋全 picker/robot のスナップ）。"""
    t: float
    pickers: tuple[PickerSnap, ...]
    robots: tuple[RobotSnap, ...]
    ground: tuple[Coordinate, ...] = ()   # cea09: 畝に置かれて、まだ積まれていない箱の位置（置かれた順。箱を置かない方式では空）


@dataclass(frozen=True)
class RtTrace:
    """1 実行ぶんの可視化入力：静的レイアウト（実座標）＋毎 tick のフレーム列＋果房消費イベント。

    描画は「このトレースだけ」で決まる（cond からの再導出をしない＝sim が見た世界をそのまま投影）。
    旧 seqs（picker 別 build 時 seq＝3 責務兼務）は撤去（設計00 §3）。all_bunches は harvest_events からの派生。
    """
    field_W: float
    field_H: float
    depot: Coordinate
    frames: tuple[Frame, ...]
    makespan: float
    harvest_events: tuple[HarvestPoint, ...] = ()                # 果房の**唯一の**格納源（消費イベント・t 非減少・全果房を各1回被覆）
    lane_pitch: float = 0.0                    # 畝幅 rw（World 由来）。軌跡図が frame 間を実走行経路へ復元する単一ソース（0=畝非依存）
    robot_cross_rows: bool = False             # 棚の下を横切れる圃場か（World 由来・cea02）。lane の並び方を持たない古い記録で、軌跡図のロボットの道を描き直す時に使う
    picker_tracks: tuple[tuple[Coordinate, ...], ...] = ()       # 作業者の実走行ポリライン（軸並行・厳密記録／空=未記録＝frame 復元にフォールバック）
    robot_tracks: tuple[tuple[tuple[Coordinate, R], ...], ...] = ()   # ロボの実走行ポリライン（頂点＋相＝空車/実車の色分け用）

    @property
    def all_bunches(self) -> tuple[Coordinate, ...]:
        """圃場の全果房座標（静的俯瞰 field_layout 用）＝harvest_events から**導出**（設計00 D13）。

        harvest_events は全果房を各 1 回被覆（完走=finite・打ち切り=inf 込み）なので、時刻を落とせば全果房集合。
        「静的な field 図」の API を保ちつつ、格納は harvest_events 1 本に単一化（座標の二重格納を断つ）。
        """
        return tuple((e.x, e.y) for e in self.harvest_events)

    @property
    def n_pickers(self) -> int:
        """作業者数（gantt・軌跡 fallback の行数）。旧 len(seqs) の代替（設計00 D3）。"""
        if self.picker_tracks:
            return len(self.picker_tracks)
        return len(self.frames[0].pickers) if self.frames else 0
