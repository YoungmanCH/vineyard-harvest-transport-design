"""すれ違いと混雑（cea15。作り直し B）: (p5) cut_in の、台の側の値を、世界と状態から作る所。

人の側（core.cut_hit）が読む、台の行く手（core.Ahead）を作る（ahead_of）。状態は読むだけ。cars._go が、
進んだ後に呼び、tr.path[rid] に書く（None なら消す）。要件は (p5)。書き手 daily-command-list-3c（2026-12-22）。
"""
from __future__ import annotations

from collections.abc import Sequence

from ...domain import geometry
from ...domain.models.field import Coordinate
from ..state import R, World
from .core import EPS, Ahead, TrafficState, mate


def span_of(pts: Sequence[Coordinate], pos: Coordinate, height: float
            ) -> tuple[float, float, float] | None:
    """道 pts（折れ線）の上の pos から先で、初めに畝に沿って走る通路の、これから通る範囲。

    返すのは (通路の中心の x, その通路での道の終わりの y, そこを走り始めるまでの枕地の道のり [m])。
    pos が通路の中なら、道のりは 0。枕地の上なら、入口までの道のり（入口にいれば 0）。
    pos が道の上に無い・先に、畝に沿って走る辺（x が同じで、y が違う辺）が無い時は None。
    """
    lead, on = 0.0, False
    for a, b in zip(pts, pts[1:]):
        along = abs(a[0] - b[0]) <= EPS and abs(a[1] - b[1]) > EPS      # 畝に沿った辺
        if not on:
            if along:
                on = (abs(pos[0] - a[0]) <= EPS
                      and min(a[1], b[1]) - EPS <= pos[1] <= max(a[1], b[1]) + EPS)
            else:
                on = (abs(pos[1] - a[1]) <= EPS
                      and min(a[0], b[0]) - EPS <= pos[0] <= max(a[0], b[0]) + EPS)
            if not on:
                continue
            a = pos
        if along:
            if abs(b[1] - a[1]) > EPS:
                return (a[0], min(max(b[1], 0.0), height), lead)
        else:
            lead += abs(b[0] - a[0]) + abs(b[1] - a[1])
    return None


def ahead_of(w: World, tr: TrafficState, rid: int, pts: Sequence[Coordinate], pos: Coordinate,
             cause: str | None, start_s: float = 0.0) -> Ahead | None:
    """台 rid の行く手（(p5)）。cars._go が、この tick の動きの後に呼ぶ（返り値を tr.path[rid] に書く。
    None なら消す）。

    pts は、この tick に進んだ道（route.way の折れ線）、pos は進んだ後の位置、cause は止まった訳
    （None・"aisle"・"person"・"crate"・"car"）。
    ・通路の中にいる台（tr.at が通路）: 今の位置から、その通路での道の終わりまで。人・箱・台に止められて
      いても、走ろうとしているので、行く手を持つ。道の終わりに着いた台（待つ所に着いた・用を始める）は None。
    ・枕地を走って入口へ向かっている台（cause が None）: 入る通路の、これから通る範囲。Ahead.start_s は、
      入口までの枕地の道のり ÷ 速さ（起点の決め 2026-12-22）。
    ・入口で、人に道を空けてもらっている台（cause が "person" で、頼んでいる人がいる）: 入る通路の、これから
      通る範囲（asked = True）。Ahead.start_s は、引数 start_s（動き出すまでの秒。出すのは cars.py）。
    ・入口で、人・台が離れるのを待っている台（ほかの cause）: None（走ろうとしていないので、行く手を持たない）。
    用の時間は、通路の中で終わる道だけ: 人へ向かう台は交換の時間、箱を積みに行く台は 1 箱積む時間、ほかは 0。
    """
    ru = tr.rules
    end = span_of(pts, pos, ru.height)
    if end is None:
        return None
    x, y_end, lead = end
    k = geometry.lane_index(x, w.lane_pitch)
    outside = tr.at.get(rid) is None
    asked = outside and cause == "person" and bool(tr.asking.get(rid))
    if outside and cause is not None and not asked:
        return None
    inside = EPS < y_end < ru.height - EPS
    r = w.robots[rid]
    task = 0.0
    if inside and r.phase is R.TO_PICKUP:
        if mate(r) is not None:
            task = ru.exchange_time
        elif r.target is not None:
            task = ru.load_time
    start = start_s if asked else lead / ru.speeds[rid] if outside else 0.0
    return Ahead(k, y_end, inside, task, False, asked, start, tr.tick)
