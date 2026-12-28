"""すれ違いと混雑（cea15。作り直し B）: gates の (h7) の戻る時間を、世界と状態から呼ぶ所。

World と TrafficState から値を集め、est/gates.py の純関数を呼ぶ。状態は読むだけ。呼ぶのは route.py（ways）。
入口・渡る通路の選びは、ここには無い（道の候補 route.ways を、選ぶ所 decide が選ぶ）。
"""
from __future__ import annotations

from ..state import World
from .core import EPS, TrafficState
from .est import gates


def _end(tr: TrafficState, y: float) -> float:
    """y に近い枕地の y（0 か、畝の長さ）。"""
    return 0.0 if y <= tr.rules.height / 2.0 else tr.rules.height


def entry_return_s(w: World, tr: TrafficState, rid: int, y_done: float, e: float) -> float:
    """(h7) 入口選びで、枕地 e から入る道の見込みに足す、戻る時間 [s]。

    人 1 人の横も通れない機体（rules.regime == 3）だけ。ほかの機体は 0。
    用を済ませた所 y_done から e へ戻る時間 |y_done − e| ÷ 速さ。e が拠点の側の枕地でなければ、
    + ほかの通路を 1 本渡る時間（畝の長さ ÷ 速さ）。
    """
    ru = tr.rules
    if ru.regime != 3:
        return 0.0
    depot_side = abs(e - _end(tr, w.field.depot[1])) <= EPS
    return gates.return_s(y_done, e, ru.speeds[rid], depot_side, ru.height)
