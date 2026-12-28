"""毎 tick の世界状態を「そのまま」フレームに写し取る記録器（補間・推定・経路再構成をしない＝実状態投影）。

engine.run が tick ごとに capture(w, t) を呼ぶ。stride で時間方向に間引く（各フレームは実 tick の状態）。
metrics 経路は recorder=None（既定）で本記録器を一切呼ばない＝結果は従来と byte 一致（[10] §9 の不変条件）。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..domain import geometry
from .kinematics import EPS
from .state import P, R, RobotRT, World
from .trace import Frame, HarvestPoint, PickerSnap, RobotSnap


@dataclass(frozen=True)
class SeriesSpec:
    """1 フレーム系列 = (stride, window)。frozen＝hashable（dict キー・値等価）。

    detail と viz full/win は「stride/window が違うだけの同じ走り」＝系列で表す（設計04 §3.1）。
    stride/window は本記録器（FrameRecorder）の語彙なので sim_rt 層に置く（experiment から輸入する）。
    """
    stride: int
    window: tuple[float, float] | None = None


def _robot_waiting(w: World, r: RobotRT) -> bool:
    """「早着して充填待ち（現地静止）」か＝TO_PICKUP・担当手前 pickup_radius 到着済み・担当が未満杯。

    _pickup（agents.py）の到着判定と同じ field_distance/radius を読む（判定基準の単一ソース＝World 側の値）。
    描画専用の派生（sim の遷移には使わない＝byte 一致・設計00 §7）。
    """
    if r.phase is not R.TO_PICKUP or r.serving is None:
        return False
    p = w.pickers[r.serving]
    near = geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch) <= w.pickup_radius + EPS
    return near and p.phase is not P.WAITING


def _snap(w: World, t: float) -> Frame:
    """その時刻の World を値コピーする。sim が積分した座標 pos をそのまま使う（viz 側で推定しない）。

    resting / waiting_at_picker は World の実状態からの純導出（読み取りのみ＝副作用なし・設計00 §4）。
    """
    return Frame(
        t=t,
        pickers=tuple(
            PickerSnap(p.pos, p.phase, p.i, p.crate_kg, p.rest_remaining_s > 0.0) for p in w.pickers
        ),
        robots=tuple(
            RobotSnap(r.pos, r.phase, r.carrying_kg, _robot_waiting(w, r), r.attached)   # cea09: 付いているか
            for r in w.robots
        ),
        ground=tuple(c.pos for c in w.ground),   # cea09: 畝にある箱の位置（World.ground の写し。置かれた順）
    )


class FrameRecorder:
    """capture(w, t) を貯める。stride=間引き幅（1=全 tick）・window=記録する時間窓 [t0,t1]（None=全行程）。

    間引きは「表示フレームを実 tick から選ぶ」だけ＝各フレームは必ず実状態（捏造しない）。
    大規模条件（C3 等）でフレーム数・メモリが膨らむのを stride / window で抑える。
    """

    def __init__(self, stride: int = 1, window: tuple[float, float] | None = None) -> None:
        self.stride = max(1, stride)
        self.window = window
        self.frames: list[Frame] = []
        self._k = 0

    def capture(self, w: World, t: float) -> None:
        if self.window is not None and not (self.window[0] <= t <= self.window[1]):
            return
        if self._k % self.stride == 0:
            self.frames.append(_snap(w, t))
        self._k += 1

    def finalize(self, w: World, t: float) -> None:
        """終端（done 時）の実状態を必ず 1 枚入れる。

        stride で最終 tick を取り零すと gif が完了直前で止まる（最大 stride·Δt 早い）。終端を補い、
        gif が「全果房収穫済み」の実状態で終わるようにする（重複時刻は追加しない）。
        """
        if not self.frames or self.frames[-1].t != t:
            self.frames.append(_snap(w, t))


class CompositeRecorder:
    """複数 recorder へ capture/finalize を配る（engine の recorder 口は 1 つ。frames と crate events を同時取得する）。"""

    def __init__(self, recorders: list) -> None:
        self._recs = list(recorders)

    def capture(self, w: World, t: float) -> None:
        for r in self._recs:
            r.capture(w, t)

    def finalize(self, w: World, t: float) -> None:
        for r in self._recs:
            fin = getattr(r, "finalize", None)
            if fin is not None:
                fin(w, t)


class HarvestRecorder:
    """毎 tick、各 picker の (seq, i) 差分から「摘み終えた果房」を HarvestPoint に起票する（実状態投影）。

    - 消費は 1 tick 1 果房以下（_pick は pick_left<=EPS で i を 1 進めて return・agents.py:96-108）。
    - adjacent の単位跨ぎ（_claim_or_finish が p.seq を差し替え p.i=0・agents.py:85）は、前 tick の seq
      **実体**を保持して旧単位の末尾を確定する＝取りこぼし・重複なし（設計00 §3 D2/T9）。
    - finalize は摘み残し（打ち切り時の seq[i:] と UnitBoard 未取得単位）を t=inf で載せる＝
      「残果房(t) = {e : e.t > t}」が打ち切り run でも全果房を被覆する（D2）。
    - events の t は非減少（tick 順 emit＋inf 末尾）＝viz の searchsorted 前提（D4/D7）。
    """

    def __init__(self) -> None:
        self.events: list[HarvestPoint] = []
        self._prev_seq: list[tuple] = []
        self._prev_i: list[int] = []
        self._ready = False

    def _emit(self, seq: tuple, lo: int, hi: int, t: float, pid: int) -> None:
        for k in range(lo, hi):
            b = seq[k]
            self.events.append(HarvestPoint(b.x, b.y, t, pid))

    def capture(self, w: World, t: float) -> None:
        if not self._ready:
            self._prev_seq = [p.seq for p in w.pickers]
            self._prev_i = [p.i for p in w.pickers]
            self._ready = True
            return
        for pid, p in enumerate(w.pickers):
            if p.seq is self._prev_seq[pid]:                     # 同一単位＝新規消費は seq[prev_i:i]
                self._emit(p.seq, self._prev_i[pid], p.i, t, pid)
            else:                                                # 単位差し替え＝旧単位の末尾を確定し新単位へ
                self._emit(self._prev_seq[pid], self._prev_i[pid], len(self._prev_seq[pid]), t, pid)
                self._emit(p.seq, 0, p.i, t, pid)                # 新単位で既に摘んだぶん（通常 0）
                self._prev_seq[pid] = p.seq
            self._prev_i[pid] = p.i

    def finalize(self, w: World, t: float) -> None:
        """摘み残しを t=inf で起票（打ち切り run の未収穫果房も描き続けるため・完走なら no-op）。"""
        if not self._ready:
            return
        inf = float("inf")
        for pid, p in enumerate(w.pickers):
            self._emit(p.seq, p.i, len(p.seq), inf, pid)         # 現担当の残り
        if w.board is not None:                                  # adjacent: 誰も取っていない単位の全果房
            for k, unit in enumerate(w.board.units):
                if not w.board.taken[k]:
                    self._emit(unit.bunches, 0, len(unit.bunches), inf, -1)
