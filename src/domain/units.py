"""収穫単位（harvest unit）の純関数分割: planting を「畝」または「面」の単位へ束ねる（動的割当の候補）。

exp007 の動的モデルは作業者が「1単位を収穫し終えたら最も近い空き単位へ移動」する。1単位の定義は topology で決まる:
  overhead（片面）: 1単位 = 1畝（畝中心 x の全樹）。
  vsp（両面）: 1単位 = 1面（畝中心±δ の片側の全樹）＝片面だけ空いていればそこへ行ける。
純関数（planting を読むだけ・可変状態を持たない）。収穫順は layout.harvest_order に委譲（順序の意味論は単一ソース）。
runtime の空き管理・最近傍取得は sim_rt.UnitBoard が担う（分割＝domain／割当の runtime＝sim_rt の責務分離）。
"""
from __future__ import annotations
from dataclasses import dataclass

from . import geometry                                       # cea21: 通れない所で単位を分ける
from . import layout
from .condition import Condition
from .models.bunch import Bunch
from .models.field import Coordinate
from .models.planting import Planting
from .models.vine import Vine

_EPS = 1e-9


@dataclass(frozen=True)
class HarvestUnit:
    """1 収穫単位（畝 or 面）。key=(畝index, face)・収穫順 bunches（蛇行 near→far）・両端 near/far。

    両端を持つのは「近い端から入って逆向きに収穫（蛇行）」＝ゾーン(静的)と同じ効率で戻り歩行を避けるため。
    UnitBoard.claim_nearest が近い端を選び、遠端入場なら bunches を反転して seq にする（向きは sim 側で決める）。
    """

    key: tuple[int, int]
    bunches: tuple[Bunch, ...]
    near: Coordinate                   # bunches[0] 位置（蛇行の起点＝畝の手前端）
    far: Coordinate                    # bunches[-1] 位置（畝の奥端）


def _by_lane(planting: Planting) -> tuple[list[float], dict[int, list[Vine]]]:
    """樹を最寄り畝でまとめる（assignment._by_lane と同契約・純）。返り値＝(昇順 lanes, 畝index→樹)。"""
    lanes: list[float] = sorted(planting.lane_xs)
    grouped: dict[int, list[Vine]] = {}
    for v in planting.vines:
        r: int = min(range(len(lanes)), key=lambda i: abs(lanes[i] - v.x))
        grouped.setdefault(r, []).append(v)
    return lanes, grouped


def _make_unit(key: tuple[int, int], vines: tuple[Vine, ...]) -> HarvestUnit:
    """担当樹を収穫順（蛇行）に並べ、両端（先頭/末尾果房位置）を near/far にして HarvestUnit を作る。"""
    ordered: tuple[Vine, ...] = layout.harvest_order(vines)         # 蛇行順＝単一ソース
    bunches: tuple[Bunch, ...] = tuple(b for v in ordered for b in v.bunches)
    if not bunches:
        return HarvestUnit(key, bunches, (0.0, 0.0), (0.0, 0.0))
    near: Coordinate = (bunches[0].x, bunches[0].y)                 # 蛇行の起点（手前端）
    far: Coordinate = (bunches[-1].x, bunches[-1].y)               # 奥端
    return HarvestUnit(key, bunches, near, far)


def _split(unit: HarvestUnit, lane_pitch: float | None) -> list[HarvestUnit]:
    """収穫単位を、人が越えられない点の所で分ける（cea21。計画 §2.1 (f2)）。

    同じ単位の房のうち、geometry.blocks_below（その房の下の側にある点の数）が同じ房どうしを 1 つの単位にする
    （点とちょうど同じ y の房は、下の単位）。房の順は元の単位のまま、単位の並びは下の側から。key は元のまま。
    lane_pitch を受けない時・点が無い時・点がこの単位の房を分けない時は、元の単位 1 つをそのまま返す。
    """
    if lane_pitch is None or not unit.bunches:
        return [unit]
    groups: dict[int, list[Bunch]] = {}
    for b in unit.bunches:
        groups.setdefault(geometry.blocks_below((b.x, b.y), lane_pitch), []).append(b)
    if len(groups) == 1:
        return [unit]
    return [HarvestUnit(unit.key, tuple(bs), (bs[0].x, bs[0].y), (bs[-1].x, bs[-1].y))
            for _n, bs in sorted(groups.items())]


def order_by_parts(bunches: tuple[Bunch, ...], start: Coordinate, height: float, cuts: float,
                   lane_pitch: float) -> tuple[Bunch, ...]:
    """担当を固定した人の房の並びを、人が越えられない点の所で分けて、摘む順を決め直す（cea15 F24。純関数）。

    続いた房のうち、同じ x の列で、点より下の側にある点の数（blocks_below。点の値は cuts）が同じ物を 1 区切りにする。
    点がどの列も分けなければ、並びは元のまま。分ける時は、今の場所（始めは start）からの道のり（道の値は lane_pitch）が
    いちばん近い端のある区切りを取り、その端から摘む。摘み終えた所から、次も同じに選ぶ（空いた単位の選び方
    UnitBoard.nearest と同じ。同じ道のりなら、元の並びで前の区切り・前の端）。
    """
    parts: list[list[Bunch]] = []
    last: tuple[float, int] | None = None
    n_rows = 0                                                     # 点を見ない時の区切り（同じ x の続き）の数
    for b in bunches:
        key = (b.x, geometry.blocks_below((b.x, b.y), cuts))
        n_rows += last is None or b.x != last[0]
        if key != last:
            parts.append([])
            last = key
        parts[-1].append(b)
    if len(parts) == n_rows:
        return bunches
    out: list[Bunch] = []
    at = start
    while parts:
        best: tuple[float, int, bool] | None = None                # (道のり, 区切りの番号, 後ろの端から摘むか)
        for j, part in enumerate(parts):
            for rev, end in ((False, part[0]), (True, part[-1])):
                d = geometry.field_distance(at, (end.x, end.y), height, lane_pitch)
                if best is None or d < best[0] - _EPS:
                    best = (d, j, rev)
        assert best is not None
        part = parts.pop(best[1])
        out.extend(reversed(part) if best[2] else part)
        at = (out[-1].x, out[-1].y)
    return tuple(out)


def build_units(planting: Planting, cond: Condition, lane_pitch: float | None = None) -> tuple[HarvestUnit, ...]:
    """topology 別に収穫単位を列挙（overhead=畝／vsp=面）。純関数・空き状態は持たない（それは UnitBoard）。

    cea21: 人の道の値 lane_pitch を受けた時は、人が越えられない点の所で単位を分ける（_split）。受けなければ従来のまま。
    """
    lanes, by_lane = _by_lane(planting)
    if cond.training.topology != "vsp":                            # overhead: 1畝=1単位（face=0）
        return tuple(u for r in sorted(by_lane)
                     for u in _split(_make_unit((r, 0), tuple(by_lane[r])), lane_pitch))

    units: list[HarvestUnit] = []                                  # vsp: 1面=1単位（畝中心±δ を x で分ける）
    for r in sorted(by_lane):
        xc = lanes[r]
        for face in (0, 1):                                        # 0=中心-δ側 / 1=中心+δ側（from_explicit と同規約）
            side = tuple(v for v in by_lane[r] if (v.x <= xc + _EPS) == (face == 0))
            if side:
                units.extend(_split(_make_unit((r, face), side), lane_pitch))
    return tuple(units)
