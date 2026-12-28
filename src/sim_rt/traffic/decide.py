"""仕組み 3・5 の、世界の側の口: 選ぶ所（est/pick.py の pick）を呼ぶのは、ここだけ。

台ごとの「今やっている候補」「続けると決めた候補」の覚えを持つのも、ここだけ（tr.plan[台]["pick"]）。
候補の作り手（route.py・early.py など）は、候補を並べて decide に渡し、返った候補のとおりに動く。自分で
見込みを比べない・覚えを持たない。

slot は、選ぶ事の名前（1 つの台が同時に持つ、別々の選び。例: "way" = 行き先への道、"spot" = 満杯前の
止まる所、"gate" = 満杯を待つ入口、"cross" = 渡る通路）。行き先が変わった時は、作り手が forget を呼ぶ。
書き手 daily-command-list-2e（2026-12-23）。
"""
from __future__ import annotations

from typing import Hashable, Sequence

from .core import TrafficState
from .est.pick import Cand, pick

_CUR, _KEEP = "cur", "keep"


def _memo(tr: TrafficState, rid: int, slot: str, make: bool = False) -> dict[str, Hashable]:
    plan = tr.plan.setdefault(rid, {}) if make else tr.plan.get(rid, {})
    book = plan.setdefault("pick", {}) if make else plan.get("pick", {})
    return book.setdefault(slot, {}) if make else book.get(slot, {})     # type: ignore[union-attr]


def decide(tr: TrafficState, rid: int, slot: str, cands: Sequence[Cand], dry: bool = False) -> Cand:
    """台 rid の slot の候補から 1 つ選び、今やっている候補として覚える。dry が真なら、覚えを書き換えない
    （見込みを出すだけの時。(p5) の「人が立つ前と後の差」など）。"""
    m = _memo(tr, rid, slot)
    c = pick(cands, m.get(_CUR), m.get(_KEEP))
    if not dry:
        _memo(tr, rid, slot, make=True)[_CUR] = c.key
    return c


def commit(tr: TrafficState, rid: int, slot: str, key: Hashable) -> None:
    """続けると決める（頼んだ・出ると決めた）。release か forget まで、その候補が選べる間は選び直さない。"""
    m = _memo(tr, rid, slot, make=True)
    m[_CUR], m[_KEEP] = key, key


def release(tr: TrafficState, rid: int, slot: str) -> None:
    """続けると決めた事を解く（通り終えた・出た）。今やっている候補の覚えは残す。"""
    _memo(tr, rid, slot).pop(_KEEP, None)


def leaving(tr: TrafficState, rid: int) -> tuple[int, float] | None:
    """台 rid が、出ると決めた (相手, 出る枕地の y)。決めていなければ None（読むだけ）。出ると決めた覚えは、
    slot "spot" に続けると決めた 4 つ組 (名前, 出る枕地, 入り直す入口, 相手) で、出る枕地が None でない物。"""
    key = committed(tr, rid, "spot")
    if isinstance(key, tuple) and len(key) == 4 and key[1] is not None:
        return key[3], key[1]
    return None


def forget(tr: TrafficState, rid: int, slot: str | None = None) -> None:
    """覚えを消す（行き先が変わった・用が済んだ）。slot が None なら、その台の全部。"""
    book = tr.plan.get(rid, {}).get("pick")
    if isinstance(book, dict):
        if slot is None:
            book.clear()
        else:
            book.pop(slot, None)


def rekey(tr: TrafficState, rid: int, slot: str, f) -> None:
    """覚えている key を、f(key) に付け替える（f が None を返せば、その覚えを消す）。台が進んで、候補の名前が
    変わる時（道の初めの足を通り終えた、など）に、作り手が、選ぶ前に呼ぶ。選びは変えない。"""
    m = _memo(tr, rid, slot)
    for name in (_CUR, _KEEP):
        if name in m:
            new = f(m[name])
            if new is None:
                del m[name]
            else:
                m[name] = new


def current(tr: TrafficState, rid: int, slot: str) -> Hashable | None:
    """今やっている候補の key（無ければ None）。読むだけ。"""
    return _memo(tr, rid, slot).get(_CUR)


def committed(tr: TrafficState, rid: int, slot: str) -> Hashable | None:
    """続けると決めた候補の key（無ければ None）。読むだけ。"""
    return _memo(tr, rid, slot).get(_KEEP)
