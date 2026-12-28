"""エージェントが実際に辿った走行経路（軸並行ポリライン）を厳密に記録する記録器。

frame 記録器は「tick の点」を間引いて並べる（点群＝stride で角が斜めに化ける）。本記録器は毎 tick の
前進を見て、向きが変わる頂点だけを貯める（直線連続は圧縮）。tick で角をまたいだ場合は sim と同じ
`field_path`（単一ソース）で角に展開するので、斜めセグメントは出ない。stride に依らず厳密で、ロボの
追跡（TO_PICKUP は移動中の picker が目標）のような移動目標も階段として正しく残る。

metrics 経路は recorder=None（既定）で本記録器を一切呼ばない＝結果は従来と byte 一致（読むだけ）。
"""
from __future__ import annotations

from ..domain import geometry
from ..domain.models.field import Coordinate
from .state import World


class _Track:
    """1 エージェントの実走行ポリライン（頂点列 (pos, phase)）。同軸・同相の直進は末端を伸ばして圧縮する。"""

    def __init__(self) -> None:
        self.verts: list[tuple[Coordinate, object]] = []
        self._axis: int | None = None                     # 直近セグメントの可動軸（0=x, 1=y。頂点 1 個以下は None）

    def push(self, pos: Coordinate, phase: object, height: float, lane_pitch: float, *,
             cross_rows: bool = False) -> None:
        """この tick の実位置を取り込む。直進は圧縮し、角またぎは field_path で角に展開する。

        道は lane_pitch（並び方つき）で決まる。cross_rows は古い記録の描き直し用で、sim の記録では渡さない。
        """
        if not self.verts:
            self.verts.append((pos, phase))
            return
        last = self.verts[-1][0]
        if pos == last:
            return                                         # 静止（待ち・荷下ろし等）は頂点を増やさない
        if last[0] == pos[0] or last[1] == pos[1]:         # 単一の軸並行セグメント
            self._push_vertex(pos, phase)
        else:                                              # 1 tick で角をまたいだ＝実経路の角を field_path で復元
            for v in geometry.field_path(last, pos, height, lane_pitch, cross_rows=cross_rows)[1:]:
                self._push_vertex(v, phase)

    def _push_vertex(self, pos: Coordinate, phase: object) -> None:
        """軸並行な 1 点を足す。同軸・同相の延長は末端を置換（頂点を増やさない）、それ以外は新頂点。"""
        last, lph = self.verts[-1]
        if pos == last:
            return
        axis = 0 if pos[1] == last[1] else 1               # 動いた軸（軸並行が前提＝片方は不変）
        if axis == self._axis and phase == lph:            # 同軸・同相の直進＝末端を伸ばす
            self.verts[-1] = (pos, phase)
        else:                                              # 向き変化 or 相変化＝頂点を割る（色境界を保つ）
            self.verts.append((pos, phase))
            self._axis = axis


class PathRecorder:
    """capture(w, t) で全 picker/robot の実走行経路を貯める（frame と独立・stride 非依存で厳密）。

    engine の recorder 口（capture/finalize）に適合。CompositeRecorder で frame/event 記録器と併用する。
    window は扱わない（空間図は全行程＝window=None で呼ばれる。窓つき gif は別経路の FrameRecorder）。
    """

    def __init__(self) -> None:
        self._pickers: list[_Track] | None = None
        self._robots: list[_Track] | None = None

    def capture(self, w: World, t: float) -> None:
        if self._pickers is None:                          # 初回に台数ぶん用意（World が単一ソース）
            self._pickers = [_Track() for _ in w.pickers]
            self._robots = [_Track() for _ in w.robots]
        h, lp = w.field.H, w.lane_pitch
        for tr, p in zip(self._pickers, w.pickers):
            tr.push(p.pos, p.phase, h, lp)
        for tr, r in zip(self._robots, w.robots):
            tr.push(r.pos, r.phase, h, w.vehicle_pitch)   # 改訂 2 ②

    def finalize(self, w: World, t: float) -> None:
        self.capture(w, t)                                 # 終端の実位置を必ず取り込む（末端頂点を最新へ）

    def picker_tracks(self) -> tuple[tuple[Coordinate, ...], ...]:
        """作業者ごとの実走行ポリライン（軸並行・相なし＝人別の実線で描く）。"""
        return tuple(tuple(pos for pos, _ in tr.verts) for tr in (self._pickers or []))

    def robot_tracks(self) -> tuple[tuple[tuple[Coordinate, object], ...], ...]:
        """ロボごとの実走行ポリライン（頂点＋相＝空車/実車の色分けに使う）。"""
        return tuple(tuple((pos, ph) for pos, ph in tr.verts) for tr in (self._robots or []))
