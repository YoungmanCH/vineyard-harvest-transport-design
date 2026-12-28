"""cea21: 通れない所を置く（乱数か、手で書いた点）。計画は CEA/experiments/projects/21-slope-impassable/plan.md §2.1 (c)・(c2)。

置き方の種ごとに、点 (lane の番号, y) の並びを 1 本引く。数が n の時は、その並びの頭から n 個を使う
（数を増やすと、前の点に足されていく）。シミュレーターを知らない純粋な関数。
"""
from __future__ import annotations

import random

from .condition import BlocksSpec
from .geometry import Block

_EDGE = 1e-3   # m  枕地からこれより近い y は使わない（枕地には置かない）


def _on_band(y: float, height: float, aisles: tuple[float, ...], aisle_width: float) -> bool:
    """y が、枕地か、横断用の通路の帯（中心から幅の半分以内。cea15 F24）か。ここには点を置かない。"""
    if not _EDGE < y < height - _EDGE:
        return True
    return any(abs(y - c) <= max(_EDGE, aisle_width / 2.0) for c in aisles)


def place(n: int, last: int, height: float, seed: int, *, one_per_lane: bool,
          aisles: tuple[float, ...] = (), aisle_width: float = 0.0) -> tuple[Block, ...]:
    """通れない所を n 個置く。

    n: 置く数。last: lane の番号の最大（lane は 0〜last）。height: 畝の長さ H [m]。seed: 置き方の種。
    one_per_lane: True（垣根・横切れない棚の「人もロボットも」）なら、すでに点がある lane に入る点は飛ばして次の点を使う。
    aisles・aisle_width（cea15 F24）: 横断用の通路の中心の y と幅。その帯に入る点も、枕地と同じに飛ばす。
    lane は 0〜last から等しい確率、y は 0〜H から一様。点の無い lane を 1 本以上残す（回り道のため）。
    """
    if n < 0 or n > last:
        raise ValueError(f"通れない所の数は 0〜{last}（lane の数 − 1）: {n}")
    rng = random.Random(seed)
    out: list[Block] = []
    used: set[int] = set()
    while len(out) < n:
        k, y = rng.randrange(last + 1), rng.uniform(0.0, height)       # 飛ばす点も、同じ順に 2 つの乱数を使う
        if _on_band(y, height, aisles, aisle_width):
            continue
        if one_per_lane and k in used:
            continue
        if k not in used and len(used) == last:
            continue                                                   # 最後の空いた lane は残す
        used.add(k)
        out.append((k, y))
    return tuple(out)


def count(per_ha: float, width: float, height: float) -> int:
    """1 ha あたりの数から、区画に置く数（四捨五入）。"""
    return round(per_ha * width * height / 10000.0)


def checked(at: tuple[tuple[int, float], ...], last: int, height: float, *, one_per_lane: bool,
            aisles: tuple[float, ...] = (), aisle_width: float = 0.0) -> tuple[Block, ...]:
    """手で書いた点を確かめて返す（§2.1 (c2)）。決まりを破る点は、飛ばさずにエラーにする。

    決まりは乱数の時（place）と同じ: lane の番号は 0〜last、y は枕地から _EDGE より離す、one_per_lane なら
    1 つの lane に 1 つまで、点の無い lane を 1 本以上残す。同じ点を 2 回書くのもエラー。
    """
    pts = tuple((int(k), float(y)) for k, y in at)
    for (k, y), (k0, _y0) in zip(pts, at):
        if k != k0 or not 0 <= k <= last:
            raise ValueError(f"通れない所の lane の番号は 0〜{last} の整数: {k0!r}")
        if not _EDGE < y < height - _EDGE:
            raise ValueError(f"通れない所の y は、枕地から {_EDGE} m より離す（0〜{height} の内側）: {y!r}")
        if _on_band(y, height, aisles, aisle_width):                   # cea15 F24
            raise ValueError(f"通れない所は、横断用の通路の帯（中心 {aisles}・幅 {aisle_width} m）に置けない: {y!r}")
    if len(set(pts)) != len(pts):
        raise ValueError(f"同じ点を 2 回書いている: {at!r}")
    lanes = [k for k, _y in pts]
    if one_per_lane and len(set(lanes)) != len(lanes):
        raise ValueError("垣根の「人もロボットも」は、1 つの畝間に 1 つまで（挟まれた区間に人が入れない）")
    if len(set(lanes)) > last:
        raise ValueError("通れない所が無い lane を 1 本以上残す（回り道に要る）")
    return pts


def lane_args(spec: BlocksSpec | None, last: int, width: float, height: float, *, aisle: bool,
              aisles: tuple[float, ...] = (), aisle_width: float = 0.0) -> dict[str, object]:
    """条件の通れない所を、geometry.LanePitch に渡す引数にする。条件に無ければ空（LanePitch は従来のまま）。

    last: lane の番号の最大（垣根 = 畝の数、棚 = 畝の数 − 1）。aisle: 横断線からしか入れない lane か（垣根と、cea15 F24 で
    横切れない棚）。aisles・aisle_width: 横断用の通路の中心の y と幅（cea15 F24）。
    「人もロボットも」は blocks、「ロボットだけ」は vblocks に入れる。aisle の「人もロボットも」だけ、1 つの lane に 1 つまで。
    「分けるだけ」（split）は、道に点を入れない（空。基準と同じ道）。単位を分ける点は training.unit_pitch_of が作る。
    """
    if spec is None or spec.kind == "split":
        return {}
    one = aisle and spec.kind == "both"
    if spec.at:
        pts = checked(spec.at, last, height, one_per_lane=one,
                      aisles=aisles, aisle_width=aisle_width)
    else:
        pts = place(count(spec.per_ha, width, height), last, height, spec.seed, one_per_lane=one,
                    aisles=aisles, aisle_width=aisle_width)
    return {"blocks" if spec.kind == "both" else "vblocks": pts, "last": last}
