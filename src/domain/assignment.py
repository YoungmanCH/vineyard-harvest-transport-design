"""作業者割当（**トポロジ別の純関数**）＝物理世界 planting を作業者へ割り当てる。

VSP と overhead は構造が違う（VSP=両面・1通路を向かい合う2人で片側ずつも可／overhead=片面）ので **別関数**に
し（混ぜない）、`assign` が topology で振り分ける。任意配置は `from_explicit`（conditions[].assignments）。
**単一責務**: 当 module は「どの樹を誰が（分割）」を決め、**収穫順（畝沿い serpentine）は `layout.harvest_order`
に委譲**する（順序の意味論は layout に一元化）。割当は世界を変えない（planting は不変）。
"""
from __future__ import annotations
from dataclasses import dataclass

from . import layout
from .condition import Condition
from .models.field import Coordinate
from .models.planting import Planting
from .models.vine import Vine


@dataclass(frozen=True)
class PickerAssignment:
    """1 作業者の割当: 担当する樹（収穫順）と開始位置。"""

    vines: tuple[Vine, ...]
    start: Coordinate


def _plan(vines: tuple[Vine, ...], depot: Coordinate) -> PickerAssignment:
    """担当樹を収穫順（畝沿い serpentine）に並べ、開始位置＝先頭樹（無ければ depot）で PickerAssignment にする。

    順序の意味論は layout.harvest_order が単一ソース（列＝同一 x ごと・列内 y・隣列で反転）。
    """
    ordered: tuple[Vine, ...] = layout.harvest_order(vines)
    start: Coordinate = (ordered[0].x, ordered[0].y) if ordered else depot
    return PickerAssignment(ordered, start)


def _block_sizes(m: int, n: int) -> list[int]:
    """m 個を n ブロックへ均等分割した各サイズ（余りは先頭から1つずつ）。"""
    return [m // n + (1 if i < m % n else 0) for i in range(n)]


def _by_lane(planting: Planting) -> tuple[list[float], dict[int, list[Vine]]]:
    """樹を最寄り畝（lane）でまとめる。返り値＝(昇順 lanes, lane index→樹)。"""
    lanes: list[float] = sorted(planting.lane_xs)
    grouped: dict[int, list[Vine]] = {}
    for v in planting.vines:
        r: int = min(range(len(lanes)), key=lambda i: abs(lanes[i] - v.x))
        grouped.setdefault(r, []).append(v)
    return lanes, grouped


def _contiguous_lanes(
    rows: list[int],
    by_lane: dict[int, list[Vine]],
    n: int,
    depot: Coordinate
) -> tuple[PickerAssignment, ...]:
    """N≤畝数: 畝を連続ブロックで n 人へ均等配分（1人＝連続畝・その畝の全樹）。両 topology 共通の土台。"""
    out: list[PickerAssignment] = []
    start: int = 0
    for cnt in _block_sizes(len(rows), n):
        vs: tuple[Vine, ...] = tuple(
            v for r in rows[start:start + cnt] for v in by_lane[r])
        out.append(_plan(vs, depot))
        start += cnt
    return tuple(out)


def partition_overhead(planting: Planting, cond: Condition) -> tuple[PickerAssignment, ...]:
    """overhead（片面）: N≤畝数→連続畝ブロック／N>畝数→畝内 y で分担。"""
    n: int = cond.N
    depot: Coordinate = cond.field.depot
    _lanes, by_lane = _by_lane(planting)
    rows: list[int] = sorted(by_lane)
    m: int = len(rows)
    if n <= m:
        return _contiguous_lanes(rows, by_lane, n, depot)

    out: list[PickerAssignment] = []
    for idx, r in enumerate(rows):                       # N>畝数: 畝を y で分担
        col: tuple[Vine, ...] = tuple(sorted(by_lane[r], key=lambda v: v.y))
        k: int = n // m + (1 if idx < n % m else 0)
        for s in range(k):
            out.append(
                _plan(col[s * len(col) // k:(s + 1) * len(col) // k], depot))
    return tuple(out)


def partition_vsp(planting: Planting, cond: Condition) -> tuple[PickerAssignment, ...]:
    """VSP（両面）: N≤畝数→1人で両面／畝数<N≤面数→向かい合う2人で片側ずつ／N>面数→片側×y。"""
    n: int = cond.N
    depot: Coordinate = cond.field.depot
    _lanes, by_lane = _by_lane(planting)
    rows: list[int] = sorted(by_lane)
    m: int = len(rows)
    if n <= m:
        return _contiguous_lanes(rows, by_lane, n, depot)            # 両面まとめ

    out: list[PickerAssignment] = []
    for idx, r in enumerate(rows):                       # N>畝数: 通路ごとに人数 k を面へ
        faces: list[float] = sorted(
            {v.x for v in by_lane[r]})       # VSP は2面（中心±δ）
        k: int = n // m + (1 if idx < n % m else 0)
        if k <= len(faces):                              # 面を k 人で分担（向かい合い）
            fstart: int = 0
            for fcnt in _block_sizes(len(faces), k):
                grp = set(faces[fstart:fstart + fcnt])
                out.append(
                    _plan(tuple(v for v in by_lane[r] if v.x in grp), depot))
                fstart += fcnt
        else:                                            # k>面数: 各面を y で分割
            per_face: list[int] = _block_sizes(k, len(faces))
            for f, fx in enumerate(faces):
                col: tuple[Vine, ...] = tuple(
                    sorted(
                        (v for v in by_lane[r] if v.x == fx), key=lambda v: v.y)
                )
                kf: int = per_face[f]
                for s in range(kf):
                    out.append(
                        _plan(
                            col[s * len(col) // kf:(s + 1) * len(col) // kf],
                            depot
                        )
                    )
    return tuple(out)


def from_explicit(planting: Planting, cond: Condition) -> tuple[PickerAssignment, ...]:
    """conditions[].assignments（畝 row×面 face×縦 y）を解釈し、該当する樹を作業者ごとに選ぶ。"""
    h: float = cond.field.H
    depot: Coordinate = cond.field.depot
    lanes: list[float] = sorted(planting.lane_xs)

    def lane_idx(x: float) -> int:
        return min(range(len(lanes)), key=lambda i: abs(lanes[i] - x))

    out: list[PickerAssignment] = []
    for picker_segs in (cond.assignments or ()):
        vs: list[Vine] = []
        for seg in picker_segs:
            xc: float = lanes[seg.row]
            y0, y1 = seg.y_lo * h, seg.y_hi * h
            for v in planting.vines:
                if lane_idx(v.x) != seg.row:
                    continue
                side: int = 0 if v.x <= xc + 1e-9 else 1     # 0=畝中心-δ側 / 1=+δ側（overhead は0）
                if side != seg.face:
                    continue
                if y0 - 1e-9 <= v.y <= y1 + 1e-9:
                    vs.append(v)
        out.append(_plan(tuple(vs), depot))
    return tuple(out)


_DEFAULT = {"overhead": partition_overhead, "vsp": partition_vsp}


def assign(planting: Planting, cond: Condition) -> tuple[PickerAssignment, ...]:
    """既定はトポロジ別関数。cond.assignments があれば yaml 指定（from_explicit）で上書き。"""
    if cond.assignments:
        return from_explicit(planting, cond)
    return _DEFAULT[cond.training.topology](planting, cond)


def picker_groups(n_pickers: int, n_robots: int) -> tuple[int, ...]:
    """作業者 pid → 組の番号（cea09。区域固定）。番号が連続した作業者を、ロボットの台数と同じ数の組に分ける。

    組の人数は 1 人差以内にそろえる（余りは番号の若い組から 1 人ずつ。_block_sizes）。組 g をロボット g が受け持つ。
    例: 8 人・3 台 → (0, 0, 0, 1, 1, 1, 2, 2)。台数が人数より多ければ、後ろの組は 0 人になる。
    """
    return tuple(g for g, cnt in enumerate(_block_sizes(n_pickers, n_robots)) for _ in range(cnt))


def unit_groups(n_units: int, groups: tuple[int, ...]) -> tuple[int, ...]:
    """収穫単位（畝の順）→ その単位を受け持つ組の番号（cea09。区域固定）。groups は picker_groups の値。

    単位を作業者の人数で連続に等分し（余りは番号の若い人から 1 つずつ。_block_sizes）、各単位に、その分け前の
    作業者の組を付ける。組の区域は、その組の作業者の分け前を合わせた、連続した単位になる。
    例: 15 単位・8 人が (0, 0, 0, 0, 1, 1, 1, 1) → 分け前は 2, 2, 2, 2, 2, 2, 2, 1 → 組 0 が 8 単位、組 1 が 7 単位。
    単位が人数より少なければ、後ろの作業者の分け前は 0（その人が 1 人だけの組は、単位を持たない）。
    """
    return tuple(groups[pid] for pid, cnt in enumerate(_block_sizes(n_units, len(groups))) for _ in range(cnt))
