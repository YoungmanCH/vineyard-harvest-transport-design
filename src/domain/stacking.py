"""段積み（cea20）: 機体・箱・房の下の空き・人が積む高さ・現場で積む段の上限から、積む段と箱の数を決める（純粋な計算）。

計画は CEA/experiments/projects/20-stack-height/plan.md §2・§6。長さは 0.1 mm、重さは 1 g の整数にして比べる
（境目ちょうどの値を、小数の誤差でまたがない）。
"""
from __future__ import annotations

from dataclasses import dataclass

_PER_M = 10_000                          # 1 m = 10,000 × 0.1 mm
_PER_KG = 1_000                          # 1 kg = 1,000 g
LIMITS = ("fruit", "lift", "weight", "cap")   # 上限を決める物: 房の下の空き・人が積む高さ・最大積載・現場で積む段の上限
STACKS = ("flat", "max")                 # 積み方: 平積み（1 段）・上限まで


@dataclass(frozen=True)
class Body:
    """機体。荷台の面の地上高・全高 [m]、最大積載 [kg]、荷台に平らに並ぶ箱の数（1 段分）。"""
    deck_height: float
    height: float
    payload: float
    flat: int


@dataclass(frozen=True)
class Crate:
    """箱。1 箱に入れる量・箱だけの重さ [kg]、積み重ねた時の 1 段の高さ [m]。"""
    capacity: float
    tare: float
    height: float


@dataclass(frozen=True)
class Load:
    """機体 × 箱 × 積み方の、積める数。"""
    flat: int            # 1 段に並ぶ箱の数
    by_fruit: int        # 房の下の空きで積める段
    by_lift: int         # 人が積む高さで積める段
    by_weight: int       # 機体の最大積載で積める段
    by_cap: int          # 現場で積む段の上限（設定の max_levels）
    limit: str           # 上限を決める物（LIMITS の名前。同じ段で並んだ時は + でつなぐ。平積みの行にも書く）
    levels: int          # 積む段
    kappa: int           # 積む箱の数 = flat × levels
    top: float           # 積んだ荷の上端の地上高 [m]


def _len(x: float) -> int:
    return round(x * _PER_M)


def _mass(x: float) -> int:
    return round(x * _PER_KG)


def levels_below(ceiling: float, deck: float, step: float) -> int:
    """荷台の面 deck に、1 段 step の箱を積んで、上端が ceiling より低く収まる段の数（ちょうどは当たるので数えない）。"""
    return max(0, (_len(ceiling) - _len(deck) - 1) // _len(step))


def levels_up_to(limit: float, deck: float, step: float) -> int:
    """同じく、上端が limit 以下に収まる段の数（ちょうどは数える）。"""
    return max(0, (_len(limit) - _len(deck)) // _len(step))


def levels_by_weight(payload: float, flat: int, crate: Crate) -> int:
    """1 段に flat 箱ずつ積んで、箱と中身の重さの合計が payload 以下に収まる段の数。"""
    return _mass(payload) // (flat * (_mass(crate.capacity) + _mass(crate.tare)))


def load(body: Body, crate: Crate, fruit_clearance: float, lift_height: float, max_levels: int,
         stack: str) -> Load:
    """機体 body に箱 crate を、積み方 stack で積む時の数。回せない組は ValueError（回す前の検査）。

    検査は 2 つ: 機体の全高が房の下の空きより低いこと、房・肩・重さのどれでも 1 段は積めること。
    その前に、値を見る（平積みの数と段の上限が 1 以上、箱の高さが 0.1 mm 以上、箱と中身が 1 g 以上）。
    上限までの段は、房・肩・重さで積める段と、現場で積む段の上限 max_levels の、いちばん少ない物。
    """
    if stack not in STACKS:
        raise ValueError(f"積み方は {STACKS} のどれか: {stack!r}")
    if (body.flat < 1 or max_levels < 1 or _len(crate.height) < 1
            or _mass(crate.capacity) + _mass(crate.tare) < 1):
        raise ValueError("平積みの数と段の上限は 1 以上、箱の高さは 0.1 mm 以上、箱と中身の重さは 1 g 以上")
    if _len(body.height) >= _len(fruit_clearance):
        raise ValueError(f"機体の全高 {body.height} m が、房の下の空き {fruit_clearance} m 以上（房に当たる）")
    by = (levels_below(fruit_clearance, body.deck_height, crate.height),
          levels_up_to(lift_height, body.deck_height, crate.height),
          levels_by_weight(body.payload, body.flat, crate),
          max_levels)
    most = min(by)
    if most < 1:
        short = [name for name, n in zip(LIMITS, by) if n < 1]
        raise ValueError(f"1 段も積めない（足りない決まり: {short}）")
    levels = 1 if stack == "flat" else most
    return Load(flat=body.flat, by_fruit=by[0], by_lift=by[1], by_weight=by[2], by_cap=by[3],
                limit="+".join(name for name, n in zip(LIMITS, by) if n == most),
                levels=levels, kappa=body.flat * levels,
                top=(_len(body.deck_height) + levels * _len(crate.height)) / _PER_M)
