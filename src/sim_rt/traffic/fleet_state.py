"""すれ違いと混雑（cea15。作り直し B）: 台どうしの決まり（fleet.py）が持つ覚えの型。

core.py の TrafficState が欄の型に使うので、ここは core.py を読まない（dataclass だけ）。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CarHold:
    """ほかの台のために止まった台の覚え（(h13)(h15)）。

    since = 止まり始めた tick、seen = 最後に止まっていた tick（1 tick 止まらなければ、使わない）、
    by = 自分を止めている台の番号、in_aisle = 通路の中で止まったか（入口で待つ台は False。輪に入らない）、
    k・cy = 進めば幅が取れなくなる所（通路と、機体の中心の y）、
    est = 止まった時に出した、通れるようになるまでの見込み [s]（(h15)）、
    back_tick = 通路を空けると決めた tick（決めていなければ −1。(h13) の「同じ tick に、先に決めた台」）。
    """
    since: int
    seen: int
    by: tuple[int, ...]
    in_aisle: bool
    k: int
    cy: float
    est: float = 0.0
    back_tick: int = -1
