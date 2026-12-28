"""空間計算層: 距離メトリック・畝株数。

距離メトリック（Manhattan / Euclidean）の選択は sim・ρ 設計・分割に波及する全体設計の
決定事項のため、ここに一元化する（field.py には置かない）。v1 は列内走行のため Manhattan。
根拠: proposals_v1/03_field_model.md §3.5。設計: docs/field_model.md。
"""
from __future__ import annotations

import math
from typing import Literal

from .models.field import Coordinate, Field

LaneKind = Literal["row", "aisle", "open"]   # 改訂 2: 自由に動ける帯（lane）の並び方。open は cea02
Block = tuple[int, float]                    # cea21: 通れない所（lane の番号 k, 畝に沿った位置 y [m]）


class LanePitch(float):
    """畝幅 rw [m]（float として使える）に、lane の並び方を持たせた値（改訂 2）。

    lane は「中では x を自由に動けて、別の lane へは横断線（枕地 y = 0・y = H。cea03b からは横断用の通路も）へ
    出て渡る帯」。並び方は仕立てが決める（domain.training の lane_pitch）。
      row   : lane の中心 = 畝の中心 (k+0.5)·rw。棚の下を横切れない棚。従来の定義。
      open  : 壁が無い（棚の下を人もロボットも横切れる・cea02）。どの 2 点も、縦と横の折れ線で直行する。
      aisle : lane の中心 = 通路（畝間）の中心 k·rw。垣根（樹冠・針金は横切れない）。同じ通路で向き合う
              2 面は直接行き来でき、同じ畝の表と裏は枕地を回る。
    wall（aisle だけ）: 樹冠の半分の厚み [m]（垣根の face_offset δ）。樹冠の線 (r+0.5)·rw から wall より
    内側（線の上を含む）は樹冠の中で、どの通路にも入らない。面 (r+0.5)·rw ± δ は通路の端なので通路に入る。
    center（aisle だけ）: 乗り物（ロボット）の道。通路の中では通路の中心の線 k·rw を走り、受け渡しの相手
    （面にいる人）へは最後に横に寄る（_center_path）。人の道（center=False）は面の x のまま。乗り物の値は
    vehicle_lanes(lane_pitch) で作る。
    aisles（cea03b）: 畝を途中で区切る横断用の通路の y [m]（昇順。枕地 0・H は含めない）。この線の上では、
    枕地と同じく、別の lane へ渡れる（垣根では樹冠の線を越えられる）。open では使わない（もともと直行）。
    blocks（cea21）: この道を使う者が越えられない点 (k, y)。lane k を畝に沿って進む時に、y を越えられない
    （点とちょうど同じ y の場所は、点の下の側にあるものとする）。垣根の点は通路の幅いっぱい。横切れる棚の点は畝の帯
    （k·rw 〜 (k+1)·rw）の内側で、帯の境の線の上は点の端をよけて通れる。人の値には「人もロボットも通れない所」を、乗り物の値
    には通れない所の全部を入れる。
    vblocks（cea21）: 乗り物だけが越えられない点。人の値に持たせ、vehicle_lanes が乗り物の値の blocks に移す。
    last（cea21）: lane の番号の最大（垣根は畝の数 M、横切れる棚は M − 1）。通れない所がある時だけ使う。
    cea15 F24: 通れない所は、どの並び方でも、横断用の通路とも、一緒に使える。blocks と vblocks は混ぜない。
    素の float（旧エンジン・既存のテスト・古い記録の値）は row・横断用の通路なしとして扱う＝従来と同じ。
    """

    kind: LaneKind
    wall: float
    center: bool
    aisles: tuple[float, ...]
    blocks: tuple[Block, ...]
    vblocks: tuple[Block, ...]
    last: int

    def __new__(cls, pitch: float, kind: LaneKind, wall: float = 0.0,
                center: bool = False, aisles: tuple[float, ...] = (),
                blocks: tuple[Block, ...] = (), vblocks: tuple[Block, ...] = (),
                last: int = -1) -> "LanePitch":
        if kind not in ("row", "aisle", "open"):
            raise ValueError(f"lane の並び方は row・aisle・open: {kind!r}")
        if not 0.0 <= wall < pitch / 2:
            raise ValueError(f"樹冠の半分の厚みは 0 以上・畝幅の半分未満: {wall!r}")
        if center and kind != "aisle":
            raise ValueError("通路の中心を走る道（center）は aisle だけ")
        aisles = tuple(aisles)
        if any(c <= 0.0 for c in aisles) or any(b <= a for a, b in zip(aisles, aisles[1:])):
            raise ValueError(f"横断用の通路の y は 0 より大きく、昇順・重複なし: {aisles!r}")
        blocks = tuple(sorted((int(k), float(y)) for k, y in blocks))      # cea21
        vblocks = tuple(sorted((int(k), float(y)) for k, y in vblocks))    # cea21
        if blocks or vblocks:
            if blocks and vblocks:
                raise ValueError("「人もロボットも」（blocks）と「ロボットだけ」（vblocks）は混ぜない")
            if any(not 0 <= k <= last or y <= 2 * _STEP_SIDE for k, y in blocks + vblocks):
                raise ValueError(f"通れない所の lane は 0〜{last}、y は 0 より大きい: {blocks + vblocks!r}")
            lanes = [k for k, _y in blocks + vblocks]
            if kind != "open" and len(set(lanes)) > last:       # cea15 F24: 横切れない棚（row）も同じ
                raise ValueError("通れない所が無い通路が 1 本も無い（枕地から反対の枕地へ抜けられない）")
            if kind == "aisle" and not center and len({k for k, _y in blocks}) != len(blocks):
                raise ValueError("垣根の「人もロボットも」は、1 つの通路に 1 つまで（挟まれた区間に人が入れない）")
        obj = super().__new__(cls, pitch)
        obj.kind = kind
        obj.wall = wall
        obj.center = center
        obj.aisles = aisles                             # cea03b
        obj.blocks = blocks                             # cea21
        obj.vblocks = vblocks                           # cea21
        obj.last = last                                 # cea21
        return obj

    def __reduce__(self) -> tuple[type["LanePitch"], tuple[object, ...]]:
        # 記録（pickle）に並び方・横断用の通路・通れない所を残す。それを持たない古い記録（4 つ組・5 つ組）も、既定の値で読める
        return (LanePitch, (float(self), self.kind, self.wall, self.center, self.aisles,
                            self.blocks, self.vblocks, self.last))

    def __repr__(self) -> str:
        return (f"LanePitch({float(self)!r}, {self.kind!r}, {self.wall!r}, center={self.center!r}, "
                f"aisles={self.aisles!r}, blocks={self.blocks!r}, vblocks={self.vblocks!r}, last={self.last!r})")


def vehicle_lanes(lane_pitch: float) -> float:
    """乗り物の道に使う畝幅（改訂 2）。垣根（aisle）は通路の中心を走る値（center=True）、それ以外はそのまま
    （棚は人と同じ道、素の float は従来）。同じ値は 1 度だけ作って使い回す。
    cea21: 乗り物の値の blocks は、人の値の blocks（人もロボットも）と vblocks（ロボットだけ）を合わせたもの。
    横切れる棚は、vblocks がある時だけ乗り物の値を別に作る（無ければ、人と同じ値のまま）。"""
    if not isinstance(lane_pitch, LanePitch) or lane_pitch.center:
        return lane_pitch
    if lane_pitch.kind != "aisle" and not lane_pitch.vblocks:
        return lane_pitch
    v = lane_pitch.__dict__.get("_vehicle")
    if v is None:
        v = LanePitch(float(lane_pitch), lane_pitch.kind, lane_pitch.wall, center=lane_pitch.kind == "aisle",
                      aisles=lane_pitch.aisles,            # cea03b: 乗り物も同じ横断用の通路で渡る
                      blocks=lane_pitch.blocks + lane_pitch.vblocks, last=lane_pitch.last)   # cea21
        lane_pitch.__dict__["_vehicle"] = v
    return v


def _centered(lane_pitch: float) -> bool:
    return isinstance(lane_pitch, LanePitch) and lane_pitch.center


def lane_kind(lane_pitch: float) -> LaneKind:
    """lane の並び方（改訂 2）。素の float は row（従来）。"""
    return lane_pitch.kind if isinstance(lane_pitch, LanePitch) else "row"


def _lane_offset(lane_pitch: float) -> float:
    """lane の中心の位置（rw を単位に）。aisle は 0（通路の中心 k·rw）、row は 0.5（畝の中心）。"""
    return 0.0 if lane_kind(lane_pitch) == "aisle" else 0.5


_WALL_TOL = 1e-9   # m  面（樹冠の線 ± δ）の x の丸め誤差。面は通路に入れる
_STEP_SIDE = 1e-6  # m  cea21: 渡す場所は、通れない所のこれだけ外側（乗り物が来る側）。点の真上に乗り物を止めない


def in_canopy(x: float, lane_pitch: float) -> bool:
    """x が垣根の樹冠の中（線 (r+0.5)·rw から wall より内側。線の上を含む）か（改訂 2）。

    aisle 以外は常に False。樹冠の中の点はどの通路（畝間）にも入らないので、そこから・そこへの移動は横断線
    （枕地・横断用の通路）の上で行う。
    """
    if not isinstance(lane_pitch, LanePitch) or lane_pitch.kind != "aisle":
        return False
    d = abs(x - (math.floor(x / lane_pitch) + 0.5) * lane_pitch)   # 最寄りの樹冠の線までの距離
    return d < max(lane_pitch.wall - _WALL_TOL, _WALL_TOL)


def lane_index(x: float, lane_pitch: float) -> int:
    """x が入る lane の番号 k（改訂 2）。lane k の中心は (k + offset)·rw。lane_pitch > 0 が前提。"""
    return round(x / lane_pitch - _lane_offset(lane_pitch))


def lane_center(k: int, lane_pitch: float) -> float:
    """lane k の中心の x [m]（改訂 2）。垣根は通路の中心 k·rw、棚は畝の中心 (k+0.5)·rw。"""
    return (k + _lane_offset(lane_pitch)) * lane_pitch


def aisle_positions(height: float, spacing: float | None) -> tuple[float, ...]:
    """畝の長さ height を、間隔 spacing に近い長さで等分した時の境目の y（横断用の通路。cea03b）。

    区画の数は max(1, round(height / spacing))。境目は height·k / 区画の数（k = 1 … 区画の数 − 1）。
    spacing が None、または区画が 1 つ（畝が短い）なら横断用の通路なし（空）。例: 100 m を 50 m ごと → (50.0,)。
    """
    if spacing is None:
        return ()
    n = max(1, round(height / spacing))
    return tuple(height * k / n for k in range(1, n))


def _aisles(lane_pitch: float) -> tuple[float, ...]:
    """lane_pitch が持つ横断用の通路の y（cea03b）。素の float は空（横断用の通路なし）。"""
    return lane_pitch.aisles if isinstance(lane_pitch, LanePitch) else ()


def _crossing(y1: float, y2: float, height: float, lane_pitch: float) -> tuple[float, float]:
    """別の lane へ渡る時に使う横断線の y と、そこを通る時の畝に沿う道のり（cea03b）。

    横断線は、手前の枕地（y = 0）・横断用の通路・奥の枕地（y = H）。畝に沿う道のり |y1 − c| + |y2 − c| が
    いちばん短い線を選ぶ。同じ長さなら y の小さい線（y の小さい順に見て、短くなった時だけ替える）。
    横断用の通路が無ければ、従来の式（y1 + y2 と (H − y1) + (H − y2) の小さい方。同じなら y = 0）と同じ値・同じ線になる。
    """
    best_c, best = 0.0, y1 + y2
    for c in _aisles(lane_pitch):
        cost = abs(y1 - c) + abs(y2 - c)
        if cost < best:
            best_c, best = c, cost
    cost = (height - y1) + (height - y2)
    if cost < best:
        best_c, best = height, cost
    return best_c, best


def distance(p1: Coordinate, p2: Coordinate) -> float:
    """2 点 p1, p2 間の実走行距離 [m]。列内走行のため Manhattan = |x1-x2| + |y1-y2|（対角移動不可）。"""
    (x1, y1), (x2, y2) = p1, p2
    return abs(x1 - x2) + abs(y1 - y2)


def dist_from_depot(field: Field, p: Coordinate) -> float:
    """集荷拠点から点 p までの実走行距離 [m]。"""
    return distance(field.depot, p)


def _same_lane(x1: float, x2: float, lane_pitch: float) -> bool:
    """2 点が同じ lane（間に横切れない壁が無い帯）に属すか。lane_pitch=畝幅 rw（LanePitch なら並び方つき）。

    改訂 2: lane の並び方を LanePitch.kind で決める。row（素の float も）は畝の中心 (r+0.5)·rw の帯で従来と
    同じ。aisle（垣根）は通路の中心 k·rw の帯で、樹冠の中の点はどの通路とも同じ lane にならない。
    lane_pitch<=0 は「畝情報なし」＝厳密一致のみ（従来動作）。
    """
    if lane_pitch <= 0.0:
        return x1 == x2
    if lane_kind(lane_pitch) == "open":                 # cea02: 棚の下は壁が無い
        return True
    if in_canopy(x1, lane_pitch) or in_canopy(x2, lane_pitch):   # 改訂 2: 樹冠の中はどの通路でもない
        return False
    return lane_index(x1, lane_pitch) == lane_index(x2, lane_pitch)   # 改訂 2


def field_distance(
    p1: Coordinate,
    p2: Coordinate,
    height: float,
    lane_pitch: float = 0.0,
    *,
    cross_rows: bool = False,   # cea02: True＝lane によらず直行（描画・解析の呼び出し用。sim は lane の open を使う）
) -> float:
    """圃場端の通路だけで列をまたげる制約下での、2 点間の最短走行距離 [m]。

    p1, p2: 走行の始点・終点。x=列方向, y=列内（縦）方向。
    height: 圃場の y 方向長さ H [m]（上端の通路 y=H の位置）。
    lane_pitch: 畝幅 rw（LanePitch なら lane の並び方つき）。同じ lane の中は端を経由せず直行 Manhattan。

    別の lane だけ途中で横断できず、近い方の端（y=0 / y=H）へ出てから渡る:
    `min(y1+y2, (H-y1)+(H-y2)) + |x1-x2|`。同じ lane の中は `|x1-x2|+|y1-y2|`。
    cea03b: lane_pitch が横断用の通路を持てば、その線も渡る所の候補になる（_crossing。無ければ上の式と同じ値）。
    lane_pitch=0.0（既定）は従来動作（x 一致のみ直行）＝旧エンジンなど畝非依存の呼び出し用。
    改訂 2: 乗り物の値（center）は通路の中心を走る道の長さ。垣根で端点が樹冠の中にあるときは field_path と
    同じ道の長さ。どの場合も field_path の長さと一致する。
    """
    (x1, y1), (x2, y2) = p1, p2
    if _has_blocks(lane_pitch) and not cross_rows:      # cea21
        a, b = handover(p1, height, lane_pitch), handover(p2, height, lane_pitch)
        if a != p1 or b != p2 or _crosses(_plain_path(p1, p2, height, lane_pitch), lane_pitch):
            # 入れない区間の中の端点は、渡す場所までの残り（畝に沿った距離）を足す。間は、渡す場所どうしの道
            return abs(y1 - a[1]) + _length(field_path(a, p2, height, lane_pitch)) + abs(y2 - b[1])
        # 通れない所が関わらない移動は、下のもとの式のまま（値を変えない）
    if _centered(lane_pitch) and not cross_rows:        # 改訂 2: 乗り物は通路の中心の線を走る
        return _length(_center_path(p1, p2, height, lane_pitch))
    if cross_rows or _same_lane(x1, x2, lane_pitch):    # 同じ lane の中（または直行）は端を経由しない
        return abs(x1 - x2) + abs(y1 - y2)
    if in_canopy(x1, lane_pitch) or in_canopy(x2, lane_pitch):   # 改訂 2: 樹冠の中の端点
        return _length(_canopy_route(p1, p2, height, lane_pitch))
    _c, via = _crossing(y1, y2, height, lane_pitch)     # 別の lane は、近い横断線（枕地・横断用の通路）へ出て渡る（cea03b）
    return via + abs(x1 - x2)


def _length(path: tuple[Coordinate, ...]) -> float:
    return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(path, path[1:]))


def _dedupe(pts: list[Coordinate]) -> tuple[Coordinate, ...]:
    return tuple(q for i, q in enumerate(pts) if i == 0 or q != pts[i - 1])


def _exit_canopy(x: float, toward: float, lane_pitch: LanePitch) -> float:
    """樹冠の中の x から、toward の側の面（樹冠の外の端）の x（改訂 2）。"""
    c = (math.floor(x / lane_pitch) + 0.5) * lane_pitch
    w = max(lane_pitch.wall, 2 * _WALL_TOL)
    return c + w if toward >= c else c - w


def _canopy_route(p1: Coordinate, p2: Coordinate, height: float,
                  lane_pitch: LanePitch) -> tuple[Coordinate, ...]:
    """端点が垣根の樹冠の中（横断線の上を歩いていて、樹冠の線 ± δ の x にいる）ときの人の道（改訂 2）。

    畝に沿う区間は樹冠の外（行き先の側の面）の x で歩く。樹冠の中の端点は、端点の y（横断線）で面まで横に
    出てから畝に沿う。横断線（手前の枕地・横断用の通路・奥の枕地）を y の小さい順に試し、いちばん短い道を取る
    （同じ長さなら先に試した線。横断用の通路が無ければ従来どおり y=0・y=H の 2 つ・cea03b）。
    """
    (x1, y1), (x2, y2) = p1, p2
    best: tuple[Coordinate, ...] = ()
    if in_canopy(x1, lane_pitch) and not in_canopy(x2, lane_pitch):   # 面へ出れば同じ通路
        a = _exit_canopy(x1, x2, lane_pitch)
        if _same_lane(a, x2, lane_pitch):
            best = _dedupe([p1, (a, y1), (a, y2), (x2, y2)])
    for h in (0.0, *lane_pitch.aisles, height):                        # cea03b: 横断用の通路の線も枕地と同じに試す
        a = _exit_canopy(x1, x2, lane_pitch) if in_canopy(x1, lane_pitch) and y1 != h else x1
        b = _exit_canopy(x2, a, lane_pitch) if in_canopy(x2, lane_pitch) and y2 != h else x2
        path = _dedupe([p1, (a, y1), (a, h), (b, h), (b, y2), (x2, y2)])
        if not best or _length(path) < _length(best) - _WALL_TOL:
            best = path
    return best


def _on_line(y: float, height: float, lane_pitch: float) -> bool:
    """y が横断線（枕地 y = 0・y = H、または横断用の通路）の上か（cea03b。横断用の通路が無ければ従来の枕地の判定と同じ）。"""
    if y <= _WALL_TOL or y >= height - _WALL_TOL:
        return True
    return any(abs(y - c) <= _WALL_TOL for c in _aisles(lane_pitch))


def _anchor(q: Coordinate, height: float, lane_pitch: LanePitch) -> Coordinate:
    """乗り物が走る線の上の、q に対応する点（改訂 2）: 横断線（枕地・横断用の通路）の上ならそのまま、通路（畝間）の
    中なら通路の中心の x。"""
    if _on_line(q[1], height, lane_pitch):
        return q
    return (lane_center(lane_index(q[0], lane_pitch), lane_pitch), q[1])


def _center_path(p1: Coordinate, p2: Coordinate, height: float,
                 lane_pitch: LanePitch) -> tuple[Coordinate, ...]:
    """垣根の乗り物の道（改訂 2）。

    通路（畝間）の中では通路の中心の線、横断線（枕地 y = 0・y = H と、横断用の通路・cea03b）の上ではその線の上を
    走る。端点が通路の中（面にいる人）なら、最初と最後に通路の中心との間を横に動く（受け渡しの時だけ人に寄る）。
    別の通路へは近い横断線（人と同じ決め方・_crossing）を回る。横断線の上どうしで y が違えば、始点に近い通路の
    中心を通る。
    """
    a, b = _anchor(p1, height, lane_pitch), _anchor(p2, height, lane_pitch)
    ha, hb = _on_line(a[1], height, lane_pitch), _on_line(b[1], height, lane_pitch)
    pts: list[Coordinate] = [p1, a]
    if not ha and not hb:
        if a[0] == b[0] and abs(p1[1] - p2[1]) <= _WALL_TOL:
            return (p1, p2)                                       # 同じ通路の同じ y（横に寄る途中）は直接
        if a[0] == b[0]:
            pts.append(b)                                         # 同じ通路の中
        else:
            h = _crossing(a[1], b[1], height, lane_pitch)[0]      # cea03b: 近い横断線（枕地・横断用の通路）
            pts += [(a[0], h), (b[0], h), b]
    elif ha and not hb:
        pts += [(b[0], a[1]), b]                                  # 横断線の上から相手の通路へ
    elif not ha and hb:
        pts += [(a[0], b[1]), b]                                  # 今の通路から相手の横断線へ
    elif abs(a[1] - b[1]) <= _WALL_TOL:
        pts.append(b)                                             # 同じ横断線の上
    else:
        vx = lane_center(lane_index(a[0], lane_pitch), lane_pitch)
        pts += [(vx, a[1]), (vx, b[1]), b]
    pts.append(p2)
    return _dedupe(pts)


def _has_blocks(lane_pitch: float) -> bool:
    """この道を使う者に、通れない所があるか（cea21）。"""
    return isinstance(lane_pitch, LanePitch) and bool(lane_pitch.blocks)


def _lane_blocks(lane_pitch: LanePitch, k: int) -> tuple[float, ...]:
    """lane k にある通れない所の y（昇順。cea21）。lane ごとの表は 1 度だけ作る。"""
    table = lane_pitch.__dict__.get("_by_lane")
    if table is None:
        table = {}
        for lane, y in lane_pitch.blocks:               # blocks は (k, y) の昇順
            table[lane] = (*table.get(lane, ()), y)
        lane_pitch.__dict__["_by_lane"] = table
    return table.get(k, ())


def _block_lane(x: float, lane_pitch: LanePitch) -> int | None:
    """通れない所を見る時の、x のある lane（cea21）。垣根は通路の番号、横切れない棚は畝の帯の番号（cea15 F24）。
    横切れる棚は畝の帯の内側だけで、帯の境の線（k·rw）の上は、どの帯でもない（None。点の端をよけて通れる）。"""
    if lane_pitch.kind != "open":
        return lane_index(x, lane_pitch)
    k = math.floor(x / lane_pitch)
    if x - k * lane_pitch <= _WALL_TOL or (k + 1) * lane_pitch - x <= _WALL_TOL:
        return None
    return k


def _above(y: float, block: float) -> bool:
    """y が、点 block の上の側にあるか（cea21）。点とちょうど同じ y（差が _WALL_TOL 以内）は、下の側。

    どの場所も、点ごとに側が 1 つに決まる。縦に進めるのは、両端が全部の点について同じ側にある時だけなので、
    点とちょうど同じ y の場所を経由しても、何歩かけても、点の反対側へは出られない。
    """
    return y > block + _WALL_TOL


def _cut(x: float, ya: float, yb: float, lane_pitch: LanePitch) -> bool:
    """x の線を ya から yb へ畝に沿って進むと、通れない所を越えるか（cea21）。
    越える = ya と yb が、その lane のどれかの点について、別の側にある（_above）。"""
    k = _block_lane(x, lane_pitch)
    if k is None:
        return False
    return any(_above(ya, y) != _above(yb, y) for y in _lane_blocks(lane_pitch, k))


def _crosses(path: tuple[Coordinate, ...], lane_pitch: LanePitch) -> bool:
    """道のどこかの縦の区間（x が同じで y が違う）が、通れない所を越えるか（cea21）。"""
    return any(a[0] == b[0] and a[1] != b[1] and _cut(a[0], a[1], b[1], lane_pitch)
               for a, b in zip(path, path[1:]))


def handovers(p: Coordinate, height: float, lane_pitch: float) -> tuple[Coordinate, ...]:
    """p に着こうとする者が、通れない所を越えずに行ける場所の候補（cea21。渡す場所）。近い順。

    p に入れるなら (p,) だけ。入れないのは、垣根と横切れない棚で、p のある区間（その lane の点で分かれた区間。_above）に、
    横断線（枕地・横断用の通路）が 1 本も無い時だけ。その時の候補は 2 つ: 下の側と上の側の、横断線のあるいちばん近い
    区間の、こちら側の端（点の _STEP_SIDE だけ外側）。横断用の通路が無ければ、いちばん下の点のすぐ下と、いちばん上の
    点のすぐ上になる。p に近い方が先。同じ距離なら y の小さい方が先。x は p のまま。
    横切れる棚は、どの y でも横に動けるので、入れない所は無い。横断線の上の点も (p,)。
    """
    if (not _has_blocks(lane_pitch) or lane_pitch.kind == "open"
            or _on_line(p[1], height, lane_pitch)):
        return (p,)
    ys = _lane_blocks(lane_pitch, lane_index(p[0], lane_pitch))
    if not ys or not _above(p[1], ys[0]) or _above(p[1], ys[-1]):
        return (p,)                                     # 下か上の枕地から、点を越えずに着ける
    lo, hi = 0, len(ys)                                 # 枕地のある区間の番号（区間は下から 0〜点の数）
    if lane_pitch.aisles:                               # cea15 F24: 横断用の通路のある区間からも入れる
        at = sum(1 for b in ys if _above(p[1], b))
        doors = {sum(1 for b in ys if _above(c, b)) for c in lane_pitch.aisles}
        if at in doors:
            return (p,)
        lo = max((n for n in doors if n < at), default=lo)
        hi = min((n for n in doors if n > at), default=hi)
    below, above = (p[0], ys[lo] - _STEP_SIDE), (p[0], ys[hi - 1] + _STEP_SIDE)
    if p[1] - below[1] <= above[1] - p[1] + _WALL_TOL:  # 同じ距離は y の小さい方
        return (below, above)
    return (above, below)


def handover(p: Coordinate, height: float, lane_pitch: float) -> Coordinate:
    """p に着こうとする者が、通れない所を越えずに行ける、p にいちばん近い場所（cea21）。入れるなら p そのもの。"""
    return handovers(p, height, lane_pitch)[0]


def handover_toward(p: Coordinate, height: float, lane_pitch: float,
                    prefer: Coordinate | None) -> Coordinate:
    """渡す場所。迎えに来る乗り物の行き先 prefer が、遠い方の候補の側にあれば、遠い方（cea21）。

    候補が 2 つ（p が入れない区間の中）で、prefer が、同じ通路の、遠い方の候補と同じ y（差が _WALL_TOL 以内）の時だけ
    遠い方を返す。それ以外（prefer が無い・別の通路・近い方の側・p に入れる）は、handover と同じ。
    """
    cands = handovers(p, height, lane_pitch)
    if (len(cands) == 2 and prefer is not None
            and lane_index(prefer[0], lane_pitch) == lane_index(p[0], lane_pitch)
            and abs(prefer[1] - cands[1][1]) <= _WALL_TOL):
        return cands[1]
    return cands[0]


def direct(p1: Coordinate, p2: Coordinate, height: float, lane_pitch: float) -> bool:
    """p1 から p2 へ、通れない所のために遠回りせずに行けるか（cea15 F24）。通れない所の無い値では、いつも真。

    p2 に入れない時は偽。道の長さが、通れない所を無視した道と同じなら真（両端は入れる場所）。
    """
    if not _has_blocks(lane_pitch):
        return True
    if not reachable(p1, height, lane_pitch) or not reachable(p2, height, lane_pitch):
        return False
    plain = _length(_plain_path(p1, p2, height, lane_pitch))
    return field_distance(p1, p2, height, lane_pitch) <= plain + _WALL_TOL


def blocks_below(p: Coordinate, lane_pitch: float) -> int:
    """p のある lane で、p より下の側にある通れない所の数（cea21。_above と同じ決め方）。

    同じ lane の 2 つの場所は、この数が同じなら、間に通れない所が無い（縦に直接行き来できる）。収穫の単位を
    点の所で分けるのに使う。通れない所が無い値・横切れる棚の帯の境の線の上は 0。
    """
    if not _has_blocks(lane_pitch):
        return 0
    k = _block_lane(p[0], lane_pitch)
    if k is None:
        return 0
    return sum(1 for y in _lane_blocks(lane_pitch, k) if _above(p[1], y))


def reachable(p: Coordinate, height: float, lane_pitch: float) -> bool:
    """p に、通れない所を越えずに入れるか（cea21）。"""
    return handover(p, height, lane_pitch) == p


def _exits(p: Coordinate, height: float, lane_pitch: LanePitch) -> dict[float, tuple[Coordinate, ...]]:
    """垣根で、p から点を越えずに着ける枕地（y = 0・y = H）ごとの、p から枕地の上までの道（cea21）。

    枕地の上の p は、その枕地だけ（道は p の 1 点）。通路の中の p は、畝に沿って進む x（乗り物は通路の中心、
    人は今の x）で、上下それぞれ、間に点が無ければ出られる。
    """
    if _on_line(p[1], height, lane_pitch):
        return {(0.0 if p[1] <= _WALL_TOL else height): (p,)}
    a = _anchor(p, height, lane_pitch) if lane_pitch.center else p
    return {h: _dedupe([p, a, (a[0], h)]) for h in (0.0, height) if not _cut(a[0], a[1], h, lane_pitch)}


def _transit(xa: float, xb: float, lane_pitch: LanePitch) -> float:
    """枕地から反対の枕地へ抜ける時に、畝に沿って進む x（cea21）。点が 1 つも無い通路の中から選ぶ。

    通路の中で進む x は、乗り物は通路の中心。人は、その通路の中（樹冠の外）で xa にいちばん近い x（xa が
    通路の中ならそのまま、外なら手前の面）。横の動き |xa − x| + |x − xb| がいちばん短い通路を取る。同じなら
    xa に近い通路、それも同じなら番号の小さい通路。点の無い通路は必ず 1 本ある（LanePitch が検査する）。
    """
    half = lane_pitch / 2 - max(lane_pitch.wall, 2 * _WALL_TOL)       # 通路の中心から面まで
    best: tuple[float, float, float] | None = None                     # (横の動き, xa からの距離, x)
    for j in range(lane_pitch.last + 1):
        if _lane_blocks(lane_pitch, j):
            continue
        c = lane_center(j, lane_pitch)
        x = c if lane_pitch.center else min(max(xa, c - half), c + half)
        cost, near = abs(xa - x) + abs(x - xb), abs(xa - x)
        if (best is None or cost < best[0] - _WALL_TOL
                or (cost <= best[0] + _WALL_TOL and near < best[1] - _WALL_TOL)):
            best = (cost, near, x)
    assert best is not None
    return best[2]


def _line_exits(p: Coordinate, height: float,
                lane_pitch: LanePitch) -> dict[int, tuple[Coordinate, ...]]:
    """横断用の通路のある圃場で、p から点を越えずに出られる隣の横断線の番号 → p からその線の上までの道（cea15 F24）。

    番号は (0, *aisles, H) の並び。線の上の p は、その線だけ（道は p の 1 点）。通路の中の p は、すぐ下とすぐ上の線の
    うち、間に点の無い方。畝に沿って進む x は _exits と同じ（乗り物は通路の中心、人は今の x）。
    """
    lines = (0.0, *lane_pitch.aisles, height)
    if _on_line(p[1], height, lane_pitch):
        return {min(range(len(lines)), key=lambda i: abs(lines[i] - p[1])): (p,)}
    a = _anchor(p, height, lane_pitch) if lane_pitch.center else p
    up = next(i for i, c in enumerate(lines) if c > a[1])            # すぐ上の線（枕地の内側なので、必ずある）
    return {i: _dedupe([p, a, (a[0], lines[i])]) for i in (up - 1, up)
            if not _cut(a[0], a[1], lines[i], lane_pitch)}


def _line_transits(xa: float, xb: float, gaps: list[tuple[float, float]],
                   lane_pitch: LanePitch) -> list[float]:
    """横断線の上の xa から、線と線の間 gaps を順に抜けて、最後の線の上の xb へ着く時の、間ごとに進む x（cea15 F24）。

    横断線の上は横に自由に動ける。間ごとに、点の無い通路を 1 本通る。横の動きの合計がいちばん短い組を選ぶ。x の候補は、
    乗り物は通路の中心、人は通路の両端の面と、xa・xb にいちばん近い x（合計は x の折れ線なので、いちばん短い組は、
    この候補の中に必ずある）。前から順に「その x に着くまでの横の動き」を出す（候補は x の順に、左右から 1 度ずつ見る）。
    同じ長さなら、左から見た方・先に見た方。点の無い通路は、どの間にも必ず 1 本ある（LanePitch が検査する）。
    """
    half = 0.0 if lane_pitch.center else lane_pitch / 2 - max(lane_pitch.wall, 2 * _WALL_TOL)
    # 今の線の上の x → (そこまでの横の動き, 間ごとに通った x)
    best: dict[float, tuple[float, tuple[float, ...]]] = {xa: (0.0, ())}
    for y0, y1 in gaps:
        xs: set[float] = set()
        for j in range(lane_pitch.last + 1):
            c = lane_center(j, lane_pitch)
            if not _cut(c, y0, y1, lane_pitch):
                xs |= {min(max(x, c - half), c + half) for x in (c - half, c + half, xa, xb)}
        found: dict[float, tuple[float, tuple[float, ...]]] = {}
        order = sorted(xs | set(best))
        for side in (order, order[::-1]):                            # 左から・右から
            run: tuple[float, tuple[float, ...]] | None = None       # いちばん短い元の値（今見ている x まで運んだ物）
            last = side[0]
            for x in side:
                if run is not None:
                    run = (run[0] + abs(x - last), run[1])
                last = x
                if x in best and (run is None or best[x][0] < run[0] - _WALL_TOL):
                    run = best[x]
                if x in xs and run is not None:
                    if x not in found or run[0] < found[x][0] - _WALL_TOL:
                        found[x] = run
        best = {x: (cost, (*way, x)) for x, (cost, way) in found.items()}
    end = min(sorted(best), key=lambda x: (round(best[x][0] + abs(x - xb), 9), abs(x - xa)))
    return list(best[end][1])


def _line_ways(p1: Coordinate, p2: Coordinate, height: float,
               lane_pitch: LanePitch) -> list[tuple[Coordinate, ...]]:
    """横断用の通路のある圃場の回り道の候補（cea15 F24）: p1 から出られる線と、p2 へ入れる線の組ごとに、線を順に越えて
    行くいちばん短い道（線の番号の小さい組が先）。行き過ぎて戻る道は、線の上で横に動けるので、これより短くならない。"""
    lines = (0.0, *lane_pitch.aisles, height)
    e1, e2 = _line_exits(p1, height, lane_pitch), _line_exits(p2, height, lane_pitch)
    out: list[tuple[Coordinate, ...]] = []
    for i in sorted(e1):
        for j in sorted(e2):
            step = 1 if j > i else -1
            gaps = [(lines[n], lines[n + step]) for n in range(i, j, step)]
            xs = _line_transits(e1[i][-1][0], e2[j][-1][0], gaps, lane_pitch) if gaps else []
            mid = [q for x, (y0, y1) in zip(xs, gaps) for q in ((x, y0), (x, y1))]
            out.append(_dedupe([*e1[i], *mid, *reversed(e2[j])]))
    return out


def _shortest(cands: list[tuple[Coordinate, ...]]) -> tuple[Coordinate, ...]:
    """いちばん短い道。同じ長さ（差が _WALL_TOL 以内）なら、先に並べた方（cea21）。"""
    best = cands[0]
    for path in cands[1:]:
        if _length(path) < _length(best) - _WALL_TOL:
            best = path
    return best


def _detour(p1: Coordinate, p2: Coordinate, height: float, lane_pitch: LanePitch) -> tuple[Coordinate, ...]:
    """今の道が通れない所を越える時の回り道（cea21）。p1・p2 は、どちらも入れる場所。

    垣根: ①両方から出られる枕地へ出て、横に動いて、相手の通路へ入る（y = 0、y = H の順）。②自分の出られる
    枕地へ出て、点の無い通路を通って反対の枕地へ抜け、相手の通路へ入る（0 → H、H → 0 の順）。いちばん短い道。
    横切れる棚: 今の道は、今いる x の線を縦に進む。その線が点を越えるのは、今いる畝の帯の中に点がある時
    なので、帯の左か右の境の線まで横に動き、境の線の上を縦に進み、横に動いて行き先へ着く。左と右の短い方
    （同じなら左）。境の線の上は、どの点も越えない（_block_lane）ので、これがいちばん短い道になる。
    横切れない棚（row）は、垣根と同じ①②（cea15 F24）。横断用の通路のある圃場は、線を順に越える道（_line_ways）。
    """
    (x1, y1), (x2, y2) = p1, p2
    cands: list[tuple[Coordinate, ...]] = []
    if lane_pitch.kind == "open":
        k = math.floor(x1 / lane_pitch)
        for edge in (k * lane_pitch, (k + 1) * lane_pitch):
            cands.append(_dedupe([p1, (edge, y1), (edge, y2), p2]))
    elif lane_pitch.aisles:                                 # cea15 F24
        cands = _line_ways(p1, p2, height, lane_pitch)
    else:
        e1, e2 = _exits(p1, height, lane_pitch), _exits(p2, height, lane_pitch)
        for h in (0.0, height):
            if h in e1 and h in e2:
                cands.append(_dedupe([*e1[h], *reversed(e2[h])]))
        for h1, h2 in ((0.0, height), (height, 0.0)):
            if h1 in e1 and h2 in e2:
                xt = _transit(e1[h1][-1][0], e2[h2][-1][0], lane_pitch)
                cands.append(_dedupe([*e1[h1], (xt, h1), (xt, h2), *reversed(e2[h2])]))
    if not cands:
        raise ValueError(f"通れない所を越えずに行ける道が無い: {p1} → {p2}")
    return _shortest(cands)


def field_path(
    p1: Coordinate,
    p2: Coordinate,
    height: float,
    lane_pitch: float = 0.0,
    *,
    cross_rows: bool = False,   # cea02: field_distance と同じ意味
) -> tuple[Coordinate, ...]:
    """cea21: 通れない所がある時の道。無い時・cross_rows の時は、今の道（_plain_path）そのまま。

    行き先 p2 が入れない区間の中なら、道は渡す場所（handover）で終わる。出発の p1 が入れない区間の中に
    あることは無い（乗り物は入れない区間に入らない）ので、道を求められたらエラーにする（距離だけなら
    field_distance が、渡す場所までの残りを足して返す）。今の道が点を越えなければ今の道のまま、越える時だけ
    回り道（_detour）。
    """
    if cross_rows or not _has_blocks(lane_pitch):
        return _plain_path(p1, p2, height, lane_pitch, cross_rows=cross_rows)
    if not reachable(p1, height, lane_pitch):
        raise ValueError(f"入れない区間の中から出発している: {p1}")
    end = handover(p2, height, lane_pitch)
    base = _plain_path(p1, end, height, lane_pitch)
    return base if not _crosses(base, lane_pitch) else _detour(p1, end, height, lane_pitch)


def _plain_path(
    p1: Coordinate,
    p2: Coordinate,
    height: float,
    lane_pitch: float = 0.0,
    *,
    cross_rows: bool = False,   # cea02: field_distance と同じ意味
) -> tuple[Coordinate, ...]:
    """`field_distance` が測る最短走行経路そのもの（ポリライン）。len(経路) == field_distance。

    sim（コスト）と viz（描画）が同じ経路を見るための単一ソース。同列は直進、同じ lane の中は
    畝沿い(y)→側方(x) の L、別の lane だけ近い横断線（端 y=0 / y=H。cea03b からは横断用の通路も）へ出て横断する L/U 字。各セグメントは
    軸並行（advance の等速前進と整合）。lane_pitch=0.0（既定）は従来動作（x 一致のみ直進）。
    改訂 2: 乗り物の値（center）は通路の中心を走る（_center_path）。垣根で端点が樹冠の中なら、畝に沿う
    区間を樹冠の外の面で歩く（_canopy_route）。
    """
    (x1, y1), (x2, y2) = p1, p2
    if _centered(lane_pitch) and not cross_rows:        # 改訂 2
        return _center_path(p1, p2, height, lane_pitch)
    if cross_rows or _same_lane(x1, x2, lane_pitch):
        if x1 == x2:
            return ((x1, y1), (x2, y2))                 # 同列＝直進
        return ((x1, y1), (x1, y2), (x2, y2))           # 同じ lane＝畝沿い→側方（端を経由しない）
    if in_canopy(x1, lane_pitch) or in_canopy(x2, lane_pitch):   # 改訂 2
        return _canopy_route(p1, p2, height, lane_pitch)
    h = _crossing(y1, y2, height, lane_pitch)[0]        # 近い横断線（枕地・横断用の通路。cea03b）
    return ((x1, y1), (x1, h), (x2, h), (x2, y2))


def avg_dist_from_depot(field: Field) -> float:
    """集荷拠点からの平均片道距離 d̄ [m]。Manhattan・隅集荷・一様分布で W/2 + H/2。

    個別経路ではなく ρ 設計用の代表値（ロボット往復時間の期待値に使う）。数式記号は d̄。
    """
    return field.W / 2 + field.H / 2


def avg_hop_distance(field: Field, *, cross_rows: bool = False) -> float:
    """作業者から作業者への寄り道の平均距離 [m]（矩形の中の一様な 2 点。cea02）。設計式 T_tour だけに使う（sim は実位置）。

    横切れる（棚・cross_rows=True）: 縦と横の距離の期待値 = W/3 + H/3。
    回る（垣根と、横切れない棚。既定）: 別の通路へは近い枕地へ出て渡るので |x1−x2| + min(y1+y2, 2H−y1−y2) の期待値 = W/3 + 2H/3。
    横断用の通路（cea03b）は数えない（field.aisles を読まない。cea03b はこの式の値を出力しない）。
    """
    if cross_rows:
        return field.W / 3 + field.H / 3
    return field.W / 3 + 2 * field.H / 3


def row_grid(width: float, row_spacing: float) -> tuple[int, float]:
    """畝の本数 M=⌊W/畝間⌋（最低1）と畝幅 rw=W/M を返す。圃場幅と畝間から決まる単一の幾何。

    layout（分割）も viz（描画）もこの単一定義を参照し、畝位置の不整合（片方だけ式が変わる）を防ぐ。
    """
    m_rows = max(1, math.floor(width / row_spacing))
    return m_rows, width / m_rows


def vines_per_row(height: float, vine_spacing: float) -> int:
    """1 畝（長さ height [m]）に植わる株数 = ⌊height / 株間⌋。

    ★端数規則 = floor（切り捨て）★：半端な間隔には次の株を植えられない（畑からはみ出す）。
    例）長さ200m・株間3m → ⌊200/3⌋ = 66 株（66×3=198m まで。67 株は 201m で畑外）。
    sim も viz もこの単一定義を参照し、「描く株」と「収穫する株」を一致させる。
    """
    return math.floor(height / vine_spacing)
