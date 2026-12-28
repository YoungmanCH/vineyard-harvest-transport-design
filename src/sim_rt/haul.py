"""cea14: 人が運転する乗り物（運搬車・畝内ビン）で運ぶ。計画は CEA/experiments/projects/14-cart-transport/plan.md §2。

乗り物は 1 台（World.robots[0]）、運転する人は 1 人。部分は 3 つ（§1）:
  A: 運搬車を置き場で待たせ、作業者が置き場まで運んで載せる（運転する人も手伝う）。
  B: 乗り物を組のそばに止め、作業者が直接載せる。乗り物が組のそばにいない間は、置き場に置く。
  C: 海外の垣根の畝内ビン。B と同じ仕組み（値だけが違う）。
部分ごとの違いは、設定の値（part・reposition_m・積載・時間）と、下の 3 つの分かれ道（A の二人で載せる・手伝う、
A は通路に入らない、B・C は止める位置）だけ。

作業者の運ぶ動きは、自分で運ぶ相（SELF_TO_DEPOT・SELF_RETURN）を使い、行き先だけを替える（§2.7）: agents._act が、
haul の世界では、この 2 つの相を act に任せる。乗り物の動きは act_vehicle（agents._robot_act が任せる）。
拠点で降ろす（agents._deliver）・置き場の箱を積む（agents._collect）は、土台の関数をそのまま使う。
混雑の決まり（15-4）は、乗り物の走り（traffic.drive_for）と、人の歩き（traffic.blocked）に、そのまま当たる。
14 で混雑の本体に足すのは 3 つだけ: 載せに来た人の免除（loading_to）、人の行き先（walk_goal）、止まった乗り物の
向こうへ行く人が枕地を回るか（detour）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import kinematics as kin
from .kinematics import EPS
from .state import GroundCrate, P, R, World

STAND_GAP = 0.5                     # m  止める位置を、人の横の範囲の端から、さらに離す長さ（境目で人を止めない。仮定値）
BASE = object()                     # walk_goal が「土台の行き先のまま」を返す印
TO_VEH, TO_SPOT = "veh", "spot"     # 作業者の行き先の種類（乗り物・置き場）


# ===== 状態 =====
@dataclass
class Trip:
    """作業者 1 人の、満杯の箱 1 つを運ぶ用（§2.7・§2.8）。"""
    kind: str                                   # TO_VEH・TO_SPOT
    cross: bool = False                         # 垣根 1 枚越しに渡す（§2.7 の 5）
    way: list[Coordinate] = field(default_factory=list)   # 歩く点（最後が行き先）
    start: Coordinate = (0.0, 0.0)              # 歩き出した所（1 箱ごとの道のりの記録）
    walked_m: float = 0.0
    walked_s: float = 0.0
    loading: bool = False                       # 載せる・置く・渡すの途中（busy_s を使っている）
    waiting: bool = False                       # 止める位置に着いて、乗り物を待っている（§2.8 の 4）
    spot: Coordinate | None = None              # §2.4 の 5: 運び始めた時に決めた置き場（決め直しても替えない）
    spot_end: float = 0.0                       # その置き場の端の y（垣根。§2.7 の 1 の 2 の「置き場の側の端」）


@dataclass
class HaulState:
    """haul の世界の状態（World.haul）。sim_rt.haul だけが書く。"""
    part: str                                   # "A"・"B"・"C"
    reposition_m: float
    cross_time: float
    aisle: bool                                 # 垣根か（棚は偽）
    groups: tuple[tuple[int, ...], ...]         # 畝群 → 収穫の単位の番号（x の順）
    lines: tuple[int, ...]                      # 畝群 → 真ん中の線の番号 k（x = k·P）
    unit_group: tuple[int, ...]                 # 単位 → 畝群
    last_line: int                              # 最後の線（垣根は最後の通路）の番号
    cur: list[int]                              # 作業者 → 今の単位の畝群
    spot: Coordinate = (0.0, 0.0)               # 置き場（A の運搬車が待つ点も同じ）
    spot_end: float = 0.0                       # 垣根の置き場の端の y（0 か H）
    spot_line: int = -1                         # 置き場を決めた線
    stand: Coordinate | None = None             # B・C の止める位置（None なら入口で待つ）。棚は置き場と同じ
    trips: dict[int, Trip] = field(default_factory=dict)
    via: dict[int, list[Coordinate]] = field(default_factory=dict)   # 止まった乗り物を回る人の点（§2.7 の 8）
    cid: int = 0                                # 直接載せた箱の通し番号（-1, -2, … と負で記録に書く）
    busy_kind: str = ""                         # 乗り物の busy_s の種類（load・unload）
    tick_kind: str = ""                         # この tick の乗り物の用（記録）
    # 記録（§2.11・§4。動きは読まない）
    driver_s: dict[str, float] = field(default_factory=lambda: {
        "run": 0.0, "load": 0.0, "unload": 0.0, "stand": 0.0, "depot": 0.0, "jam": 0.0})
    n_two: int = 0                              # A: 二人で載せた箱
    n_help: int = 0                             # A: 作業者が手伝って積んだ箱
    n_direct: int = 0                           # 乗り物へ直接載せた箱
    n_spot: int = 0                             # 置き場に置いた箱
    n_cross: int = 0                            # 垣根越しに渡した箱
    n_detour: int = 0                           # 止まった乗り物のために枕地を回った回数
    max_pile: int = 0                           # 置き場に同時にあった箱の最大
    walk_m: list[float] = field(default_factory=list)   # 1 箱ごとに、乗り物の端・置き場まで歩いた道のり
    walk_s: list[float] = field(default_factory=list)   # 同じく、秒
    entrance_s: float = 0.0                     # 乗り物が入口で待った秒（§2.5 の 3）
    collecting: bool = False                    # B・C: 拠点で降ろし終えて、置き場の箱を積んでいる間（§2.6）
    still: bool = False                         # 乗り物が、組のそばで止まっている（待つ所に着いた・横の人で動き出せない）
    hold: tuple | None = None                   # §2.5 の 6: 載せる人に止められて止まった所と、止めた人（(点, frozenset)）
    left: float | None = None                   # §2.11 の 1: この tick に、人の側で乗り物の用が始まった時刻からの残り [s]
    leave: list | None = None                   # §2.5 の 7: 越えられない人を越えずに回る間の [真ん中の通路, 通路を出たか]
    n_leave: int = 0                            # §2.5 の 7: 回ると決めた回数（見張りが読む。結果の列には出さない）
    room: int = 0                               # cea15 F34 (4): 荷台の空き（走る前に書く。道の選びが読む）
    out: set = field(default_factory=set)       # §2.7 の 4: 乗り物へ載せ終えて、まだ横の範囲の中にいる人
    finish_s: dict[int, float] = field(default_factory=dict)   # 作業者 → 担当を終えた時刻（worker_h）


# ===== 入り切り・読む時の検査 =====
def enabled(phys: PhysicsParams) -> bool:
    """haul で運ぶか（設定に haul: があるか）。"""
    return getattr(phys, "haul", None) is not None


def check(w: World, phys: PhysicsParams, policy: object, *, recording: bool = False) -> None:
    """haul と一緒に使えない組を止める（§2.12）。haul でなければ、Haul の配車だけを止める。"""
    name = type(policy).__name__
    if not enabled(phys):
        if name == "Haul":
            raise ValueError("配車 haul は、設定の haul: と一緒に使う")
        return
    from . import handcart, policy as pol, remote   # noqa: F401（循環を避けて、ここで読む）
    from . import agents
    if name != "Haul":
        raise ValueError(f"haul の世界で使える配車は haul だけ: {name}")
    if recording:
        raise ValueError("haul の実行は、記録（record_condition）に対応していない")
    if len(w.robots) != 1:
        raise ValueError(f"haul の乗り物は 1 台だけ: {len(w.robots)} 台")
    if w.traffic is None:
        raise ValueError("haul は、混雑の世界（traffic:）と一緒に使う")
    if w.board is None or w.groups:
        raise ValueError("haul は、最寄りの単位を取り続ける割当（adjacent。区域を分けない）だけ")
    if handcart.enabled(phys):
        raise ValueError("haul と、手押し運搬車は、一緒に使えない")
    if agents.carry_cap(phys) > 1:
        raise ValueError("haul と、2 箱運び（picker.self_carry_crates = 2）は、一緒に使えない")
    if pol.second_on(phys):
        raise ValueError("haul と、2 台め（dispatch.second_robot）は、一緒に使えない")
    if w.operators:
        raise ValueError("haul と、1 人 2 台の遠隔操作は、一緒に使えない")
    b = getattr(phys, "breaks", None)
    if b is not None and b.enabled:
        raise ValueError("haul と、休憩は、一緒に使えない")
    h = phys.haul
    if not w.traffic.rules.people and (h.stack_height is None or h.stack_height > h.clearance + EPS):   # §2.10 棚の下の高さ
        raise ValueError(f"棚の下で、箱を積んだ高さ {h.stack_height} m が（無いのは、荷台の高さが無い機体）、房の下の空き {h.clearance} m を超える")


# ===== 組む =====
def _unit_aisle(w: World, unit) -> int:
    """単位の通路（垣根）・畝（棚）の番号。垣根の面 (r, f) は通路 r + f、棚の畝 r は r。"""
    r, f = unit.key
    return r + f if w.traffic.rules.people else r


def install(w: World, phys: PhysicsParams) -> None:
    """haul の状態を組む（runner.build_world が、混雑の状態の後に呼ぶ）。§2.2・§2.3。

    畝群は、単位を x の順（台帳の順）に、人数ずつに分ける。初めの単位は、土台の着席（拠点から最寄りの単位を pid 順）で
    決まり、それが最初の畝群と同じ単位である事を確かめる（拠点は x = 0 の隅なので、最寄りの順は x の順）。"""
    h = phys.haul
    n = len(w.pickers)
    units = w.board.units
    groups = tuple(tuple(range(i, min(i + n, len(units)))) for i in range(0, len(units), n))
    unit_group = tuple(g for g, us in enumerate(groups) for _ in us)
    aisle = w.traffic.rules.people
    lines = []
    for us in groups:
        ks = sorted(_unit_aisle(w, units[u]) for u in us)
        if aisle:
            lines.append(ks[(len(ks) - 1) // 2])          # §2.3 垣根: 面の通路の番号の、下側の中央値
        else:
            lines.append((ks[0] + ks[-1] + 1) // 2)       # §2.3 棚: 両端の畝の線の真ん中
    last = max(_unit_aisle(w, u) for u in units) + (0 if aisle else 1)
    first = set(groups[0])
    cur = []
    for p in w.pickers:
        if not p.seq:
            cur.append(0)
            continue
        u = next(k for k, un in enumerate(units) if un.bunches[0] in p.seq or un.bunches[-1] in p.seq)
        if u not in first:
            raise ValueError(f"haul: 初めの単位 {u} が、最初の畝群にない（拠点から最寄りの順が x の順でない）")
        cur.append(0)
    w.haul = HaulState(part=h.part, reposition_m=h.reposition_m, cross_time=h.cross_time, aisle=aisle,
                       groups=groups, lines=tuple(lines), unit_group=unit_group, last_line=last, cur=cur)
    _update_spot(w, force=True)


# ===== 組の畝群・真ん中の線・置き場（§2.2〜§2.4） =====
def group_for(w: World) -> int | None:
    """単位を取る時の畝群（agents._claim_or_finish が読む）: 空いた単位のある、いちばん手前の畝群（§2.2 の 2）。"""
    hs = w.haul
    for g, us in enumerate(hs.groups):
        if any(not w.board.taken[u] for u in us):
            return g
    return None


def claim(w: World, pid: int):
    """作業者 pid の次の単位（§2.2 の 2）。空いた単位のある、いちばん手前の畝群の中で、最寄りの単位。"""
    hs = w.haul
    g = group_for(w)
    if g is None:
        return None
    skip = frozenset(u for u in range(len(w.board.units)) if hs.unit_group[u] != g)
    found = w.board.nearest(w.pickers[pid].pos, w.field, w.lane_pitch, skip=skip)
    if found is None:
        return None
    u, rev = found
    w.board.taken[u] = True
    hs.cur[pid] = g
    return w.board.units[u], rev


def team_group(w: World) -> int:
    """組の畝群（§2.2 の 3）: 終えていない人がいる、いちばん手前の畝群。全員が終えたら、最後の畝群。"""
    hs = w.haul
    live = [hs.cur[pid] for pid, p in enumerate(w.pickers) if p.phase is not P.DONE]
    return min(live) if live else len(hs.groups) - 1


def team_y(w: World) -> float:
    """組の y（§2.4 の 4）: 組の畝群にいる人の、摘んでいる所の y の平均（運んでいる人は戻る先、歩いている人は次に摘む房）。"""
    hs = w.haul
    g = team_group(w)
    ys = []
    for pid, p in enumerate(w.pickers):
        if p.phase is P.DONE or hs.cur[pid] != g:
            continue
        if p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN) and p.home is not None:
            ys.append(p.home[1])
        elif p.phase is P.MOVING and p.i < len(p.seq):
            ys.append(p.seq[p.i].y)
        else:
            ys.append(p.pos[1])
    return sum(ys) / len(ys) if ys else w.haul.spot[1]


def _update_spot(w: World, force: bool = False) -> None:
    """置き場を、今の組に合わせる（§2.4 の 2〜4）。前の置き場の箱は、元の場所に残る（§2.4 の 5）。"""
    hs = w.haul
    P_ = float(w.lane_pitch)
    H = w.field.H
    k = hs.lines[team_group(w)]
    y = team_y(w)
    changed = force or k != hs.spot_line
    if hs.aisle:                                           # 垣根: 枕地の、拠点から遠い側の隣の畝の端の前
        x = k * P_ + (P_ / 2.0 if k < hs.last_line else -P_ / 2.0)
        end = hs.spot_end
        if changed:
            end = 0.0 if y <= H / 2.0 else H
        elif abs(y - (H - end)) + hs.reposition_m < abs(y - end):   # 反対の端の方が reposition_m より近い
            end = H - end
        hs.spot, hs.spot_end, hs.spot_line = (x, end), end, k
    else:                                                  # 棚: 棚の下の、線の上で、y は組の y
        if changed or abs(y - hs.spot[1]) > hs.reposition_m:
            hs.spot, hs.spot_line = (k * P_, y), k


# ===== B・C の止める位置（§2.5） =====
def _direction(w: World, pid: int) -> float:
    """作業者の、今の単位を摘み進む向き（+1 は y が増える向き）。cea15 F23: 手伝いで列を分けた人は、分けた時に控えた向き。"""
    if pid in w.help_dir:
        return w.help_dir[pid]
    p = w.pickers[pid]
    if len(p.seq) >= 2:
        return 1.0 if p.seq[-1].y >= p.seq[0].y else -1.0
    return 1.0


def _center_people(w: World, k: int, carriers: bool = True, homes: bool = True) -> list[tuple[float, float]]:
    """真ん中の通路 k で摘む人の（y, 向き）。摘んでいる・待っている人は今の所、歩いている人は次に摘む房、道を空けて
    いる摘む人・待つ人は戻る先と今いる所の両方で見る。頼みは止める位置を変えないので、歩いている人は、道を空けている
    間も次に摘む房で見る（§2.5 の 1）
    （通路の端の房を摘む人は、枕地の線の上にいても数える。運んでいる・戻る人は戻る先で見る。次の房が別の通路なら数えない。
    carriers が偽なら、運んでいる・戻る人は数えない〈§2.5 の 7 の「挟まれた」: 戻る先にまだいない人は、出る道をふさがない〉。
    homes が偽なら、道を空けている人は今いる所だけで見る〈同じ: 出る道をふさぐのは、今そこにいる人〉）。"""
    out = []
    shifted = w.traffic.displaced                          # 道を空けている摘む人・待つ人は、戻る先（15-4 の (p4)）と今いる所で見る
    for pid, p in enumerate(w.pickers):
        if pid in shifted and p.phase in (P.PICKING, P.WAITING):
            x, y = shifted[pid] if homes else p.pos        # 戻る先と、今いる所の両方（乗り物が、その間に止まらない）
            if geometry.lane_index(p.pos[0], w.lane_pitch) == k:
                out.append((p.pos[1], _direction(w, pid)))
        elif p.phase in (P.PICKING, P.WAITING):
            x, y = p.pos
        elif p.phase is P.MOVING and p.i < len(p.seq):
            x, y = p.seq[p.i].x, p.seq[p.i].y
        elif carriers and p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN) and p.home is not None:
            x, y = p.home                                  # §2.5 の 1（R3）: 運ぶ人・戻る人は、戻る先で見る
            if p.i < len(p.seq) and geometry.lane_index(p.seq[p.i].x, w.lane_pitch) != geometry.lane_index(x, w.lane_pitch):
                continue                                   # 次に摘む房が別の通路: 戻った後は、ここで摘まない
        else:
            continue
        if geometry.lane_index(x, w.lane_pitch) == k:
            out.append((y, _direction(w, pid)))
    return out


def _in_front(w: World, pos: Coordinate) -> bool:
    """止まっている位置 pos が、真ん中の通路で摘む人の、前（摘み進む先）か横の範囲の中にある（そこに居続けない）。"""
    hs = w.haul
    k = hs.lines[team_group(w)]
    if geometry.lane_index(pos[0], w.lane_pitch) != k or pos[1] <= EPS or pos[1] >= w.field.H - EPS:
        return False
    band = w.traffic.rules.band(0)
    for y, d in _center_people(w, k):
        if (d > 0 and pos[1] > y - band + EPS) or (d < 0 and pos[1] < y + band - EPS):
            return True
    return False


def stand_of(w: World) -> Coordinate | None:
    """B・C の止める位置。None なら入口で待つ（§2.5 の 3）。棚は置き場と同じ所（§2.5 の 5）。"""
    hs = w.haul
    if not hs.aisle:
        return hs.spot
    tr = w.traffic
    k = hs.lines[team_group(w)]
    rid = 0
    L = tr.rules.sizes[rid].length
    band = tr.rules.band(rid) + STAND_GAP
    H = w.field.H
    lo, hi = L / 2.0, H - L / 2.0                          # 機体が通路に収まる中心の範囲
    here = _center_people(w, k)
    if not here:
        return None                                        # 真ん中の通路に人がいない
    for y, d in here:
        if d > 0:
            hi = min(hi, y - band)                         # 後ろ（y の小さい側）で、横の範囲の外
        else:
            lo = max(lo, y + band)
    if lo > hi + EPS:
        return None                                        # 逆向きの 2 人の、どちらの後ろでもある所が無い・収まらない
    ups = [d for _, d in here if d > 0]
    y = hi if ups else lo                                  # いちばん後ろの人の、すぐ後ろ
    if ups and len(ups) < len(here):                       # 逆向きが混じる: 2 人の間は、どちらの入口からも人を越えないと
        r = w.robots[rid]                                  # 入れない。もう間にいる時だけ、今の位置にいちばん近い所
        inside = key_of_vehicle(w) == k and lo - EPS <= r.pos[1] <= hi + EPS
        if not inside:
            return None
        y = min(max(r.pos[1], lo), hi)
    return (k * float(w.lane_pitch), y)


def key_of_vehicle(w: World) -> int | None:
    """乗り物がいる通路（枕地・棚なら None）。"""
    return _veh_aisle(w)


def entrance(w: World) -> Coordinate:
    """真ん中の通路の入口（組の摘み終えた側の枕地。決まらなければ置き場の端）。"""
    hs = w.haul
    k = hs.lines[team_group(w)]
    ds = {d for _, d in _center_people(w, k)}
    end = hs.spot_end if len(ds) != 1 else (0.0 if ds == {1.0} else w.field.H)
    return (k * float(w.lane_pitch), end)


def post(w: World) -> Coordinate:
    """乗り物が組のそばで待つ所: A は置き場、B・C は止める位置（無ければ入口）。"""
    hs = w.haul
    if hs.part == "A":
        return hs.spot
    if hs.hold is not None:
        return hs.hold[0]                                   # §2.5 の 6: 載せる人の手前で止まった所
    s = hs.stand
    return s if s is not None else entrance(w)


def near(w: World) -> bool:
    """乗り物が組のそばにいるか（§2.6）: 組のそばで待つ用で、待つ所までの道のりが reposition_m 以内。"""
    r = w.robots[0]
    if r.phase is not R.TO_PICKUP or r.target is not None:
        return False
    d = geometry.field_distance(r.pos, post(w), w.field.H, w.vehicle_pitch)
    return d <= w.haul.reposition_m + EPS


def stopped(w: World) -> bool:
    """乗り物が止まっているか（§2.7 の 8 の「止まっている」）: 組のそばで待つ用で、前の tick に走らなかった
    （待つ所に着いている・横の範囲に人がいて動き出せない）。"""
    r = w.robots[0]
    return r.phase is R.TO_PICKUP and r.target is None and w.haul.still


# ===== 作業者の行き先と道（§2.7） =====
def _ends(w: World) -> tuple[float, float]:
    """乗り物の、y の小さい側の端と大きい側の端の y。"""
    r = w.robots[0]
    half = w.traffic.rules.sizes[0].length / 2.0
    return r.pos[1] - half, r.pos[1] + half


def _veh_aisle(w: World) -> int | None:
    from .traffic.core import key_of
    return key_of(w.traffic.rules, w.lane_pitch, w.robots[0].pos)


def _my_aisle(w: World, pid: int) -> int | None:
    from .traffic.core import key_of
    return key_of(w.traffic.rules, w.lane_pitch, w.pickers[pid].pos)


def _veh_point(w: World, pid: int) -> Coordinate:
    """載せに行く点: 乗り物の、作業者の側の端（§2.7 の 4）。乗り物が通路の外（入口・棚）なら、乗り物の位置。"""
    r = w.robots[0]
    if not w.haul.aisle or _veh_aisle(w) is None:
        return r.pos
    lo, hi = _ends(w)
    p = w.pickers[pid]
    y = lo if p.pos[1] <= r.pos[1] else hi
    return (r.pos[0], y)


def _round_s(w: World, phys: PhysicsParams, a: Coordinate, b: Coordinate) -> float:
    """a から b へ満杯で行き、空身で戻る秒（§2.7 の 7）。"""
    d = geometry.field_distance(a, b, w.field.H, w.lane_pitch)
    return d / kin.carry_speed(phys) + d / phys.picker.walk_speed_mean


def want_vehicle(w: World, pid: int) -> bool:
    """§2.7 の 1: 運ぶ人 pid が、乗り物へ載せに行くか（乗り物が組のそばにいる〈near〉か、R2 の出会い）。行き先を決める
    所（_plan）と、決め直す所（_carry）が、この 1 つの式を使う。"""
    return near(w) or _meet(w, pid)


def _meet(w: World, pid: int) -> bool:
    """§2.7 の 1 の 2（R2）: 人 1 人の横も通れない乗り物が、組のそばへ行く用（TO_PICKUP・箱へ向かわない）で、運ぶ人 pid と
    同じ通路にいて、その人の置き場への道（置き場の側の端へ）の上にいる。荷台の空きは _plan が見る（向かう人の分を引く）。"""
    hs = w.haul
    tr = w.traffic
    r = w.robots[0]
    if hs.part == "A" or not hs.aisle or tr is None or not tr.rules.people or tr.rules.regime != 3:
        return False
    if r.phase is not R.TO_PICKUP or r.target is not None or w.pickers[pid].phase is not P.SELF_TO_DEPOT:
        return False
    k = _veh_aisle(w)
    if k is None or _my_aisle(w, pid) != k:
        return False
    y = w.pickers[pid].pos[1]
    t = hs.trips.get(pid)
    end = t.spot_end if t is not None and t.spot is not None else hs.spot_end   # 運び始めた時に決めた置き場の端
    return (r.pos[1] - y) * (end - y) > EPS                 # 乗り物が、その人と置き場の側の端の間


def _plan(w: World, pid: int, phys: PhysicsParams, old: Trip | None = None) -> Trip:
    """作業者 pid の、今の所からの行き先と道（§2.7 の 1〜7）。置き場は、運び始めた時に決めた所（old があれば old の所。§2.4 の 5）。"""
    hs = w.haul
    spot, end = (old.spot, old.spot_end) if old is not None and old.spot is not None else (hs.spot, hs.spot_end)
    t = _plan_to(w, pid, phys, spot)
    t.spot, t.spot_end = spot, end
    return t


def _plan_to(w: World, pid: int, phys: PhysicsParams, spot_pt: Coordinate) -> Trip:
    """_plan の中身。spot_pt はこの箱の置き場。"""
    hs = w.haul
    p = w.pickers[pid]
    t_load = phys.robot.ground_load_time
    to_spot = Trip(TO_SPOT, way=[spot_pt], start=p.pos)
    if hs.part == "A" or not want_vehicle(w, pid):
        return to_spot                                      # A はいつも置き場。B・C で乗り物がそばにいなければ置き場（R2 は除く）
    coming = sum(1 for q, t in hs.trips.items() if q != pid and t.kind == TO_VEH and not t.loading)
    if _room(w, phys) - coming <= 0:
        return to_spot                                      # 荷台の空きは、向かっている人の分で埋まる
    if not hs.aisle:
        return Trip(TO_VEH, way=[w.robots[0].pos], start=p.pos)   # 棚: 棚の下を直行（§2.7 の 2）
    kv, kp = _veh_aisle(w), _my_aisle(w, pid)
    end = _veh_point(w, pid)
    if kp == kv or (kv is None and kp == geometry.lane_index(w.robots[0].pos[0], w.lane_pitch)):
        return Trip(TO_VEH, way=[end], start=p.pos)         # 同じ通路・乗り物がその通路の入口: 端まで歩く（§2.7 の 4・4b）
    around = _round_s(w, phys, p.pos, end) + t_load         # 枕地を回って乗り物へ
    if kv is None:                                          # §2.7 の 4b: 入口の乗り物へ回るか、置き場か
        spot = _round_s(w, phys, p.pos, spot_pt) + phys.picker.drop_time
        return Trip(TO_VEH, way=[end], start=p.pos) if around <= spot + EPS else to_spot
    if kp is not None and abs(kp - kv) == 1:                # 隣の通路: 垣根 1 枚越しか、枕地を回るか（§2.7 の 5）
        lo, hi = _ends(w)
        y = min(max(p.pos[1], lo), hi)                      # 乗り物の端に近い所まで直行
        hand = (p.pos[0], y)
        over = _round_s(w, phys, p.pos, hand) + t_load + hs.cross_time
        if over <= around + EPS:
            return Trip(TO_VEH, cross=True, way=[hand], start=p.pos)
        return Trip(TO_VEH, way=[end], start=p.pos)
    spot = _round_s(w, phys, p.pos, spot_pt) + phys.picker.drop_time   # 2 本以上: 枕地を回るか、置き場か（§2.7 の 6）
    return Trip(TO_VEH, way=[end], start=p.pos) if around <= spot + EPS else to_spot


def begin(w: World, pid: int, phys: PhysicsParams) -> None:
    """満杯で待つ作業者が運び出す（配車 Haul が、agents.start_self_transport の後に呼ぶ）。"""
    w.haul.trips[pid] = _plan(w, pid, phys)


def loading_to(w: World, pid: int, rid: int) -> bool:
    """作業者 pid が、乗り物 rid へ載せに来た人か（§2.7 の 4 の免除。traffic.core.person_hit が読む）。"""
    hs = w.haul
    t = hs.trips.get(pid) if hs is not None else None
    return t is not None and t.kind == TO_VEH and not t.cross and rid == 0 \
        and w.pickers[pid].phase is P.SELF_TO_DEPOT


def drop_lapsed(w: World, tr, rid: int) -> None:
    """§2.9 の 8 の 1: 前の tick に頼み直さなかった頼み（人の側の頼みの tick が、今の tick − 1 より古い・ほかの台の
    頼み）を、帳面から消す。15-4 の `core._asked`（頼みは、台が前の tick に頼み直している間だけ生きる）を、帳面の側にも
    当てる。乗り物の動作の頭で呼ぶ（その tick の道の決め〈job_of・route.way・use_ask〉が帳面を読むより前）。"""
    book = tr.asking.get(rid)
    if not book:
        return
    for pid in list(book):
        a = tr.ask.get(pid)
        if a is None or a[0] != rid or a[1] < tr.tick - 1:
            del book[pid]


def prune_asks(w: World, tr, rid: int, y_end: float | None) -> None:
    """§2.9 の 8 の 2: 乗り物の頼みは、今の道に要る間だけ生きる。頼んである人ごとに、戻る先（道を空ける前の位置）と
    今いる所の y の、どちらも今の道（今の y から道の終わり y_end まで ± 横の範囲 + CLEAR）に掛からなければ、帳面から
    消す（15-4 の頼み直し `_reask` の頭で呼ぶ。人の側の頼みは、頼み直されない tick の次に切れる）。"""
    book = tr.asking.get(rid)
    if not book:
        return
    from .traffic.base import CLEAR
    yr = w.robots[rid].pos[1]
    ye = yr if y_end is None else y_end
    band = tr.rules.band(rid)
    lo, hi = min(yr, ye) - band - CLEAR - EPS, max(yr, ye) + band + CLEAR + EPS
    for pid in list(book):
        here = w.pickers[pid].pos[1]
        home = tr.displaced.get(pid, w.pickers[pid].pos)[1]
        if not (lo <= home <= hi or lo <= here <= hi):
            del book[pid]


def _asked(tr, pid: int):
    from .traffic.core import _asked as asked
    return asked(tr, pid)


def _lost_side(w: World, pid: int, phys: PhysicsParams) -> bool:
    """cea15 F34: 垣根越しに渡すつもりで歩いている人の、隣でない通路に乗り物が止まっていたら、その場から決め直す。決め直したら True。"""
    hs = w.haul
    t = hs.trips.get(pid)
    if t is None or not t.cross or t.loading or t.waiting or not near(w) or not r0_stopped(w):
        return False
    kv, kp = _veh_aisle(w), _my_aisle(w, pid)
    if kv is None or kp is None or abs(kp - kv) == 1:
        return False
    hs.via.pop(pid, None)
    hs.trips[pid] = _replan(w, pid, phys, t)
    return True


def walk_goal(w: World, pid: int, phys: PhysicsParams):
    """この tick に作業者が歩く行き先と速さ（traffic.core._walk_goal が読む）。haul の行き先が無ければ BASE。"""
    hs = w.haul
    p = w.pickers[pid]
    if p.phase is P.SELF_TO_DEPOT:
        _lost_side(w, pid, phys)
    if pid in hs.via:
        v = phys.picker.walk_speed_mean if p.phase is not P.SELF_TO_DEPOT else kin.carry_speed(phys)
        return hs.via[pid][0], v
    if p.phase is P.SELF_TO_DEPOT:
        t = hs.trips.get(pid)
        if t is None or t.loading:
            return None
        if t.waiting and w.traffic is not None and _asked(w.traffic, pid) is None:
            t.way = [p.pos]                                 # §2.8 の 4: 待つ人は今いる所で待つ（道を空けた先で。元へ戻らない）
        if (hs.part != "A" and t.kind == TO_VEH and not t.cross and not t.waiting and len(t.way) == 1
                and hs.aisle and _veh_aisle(w) is not None and r0_stopped(w)):
            t.way[-1] = _veh_point(w, pid)                  # §2.5 の 4: 止まった乗り物の、今の端へ（_carry と同じ。混雑の
        return t.way[0], kin.carry_speed(phys)              # 判定が、前の端の見込みで人を止めないように）
    return BASE


def detour(w: World, pid: int, by: list[int]) -> bool:
    """止まった乗り物に道をふさがれた人が、枕地を回るか（§2.7 の 8）。回ると決めたら、回る点を書いて True。

    回るのは、止まっている乗り物（stopped）に止められた、載せに来た人でない人だけ。決めるのは 1 回（回る点を持つ間は、
    もう決めない）。回る道: 今の通路の近い端へ出て、隣の通路を通って遠い端へ、そこから行き先へ（垣根を越えない）。"""
    hs = w.haul
    if 0 not in by or not stopped(w) or pid in hs.via or loading_to(w, pid, 0):
        return False
    p = w.pickers[pid]
    k = _my_aisle(w, pid)
    if k is None:
        return False
    H, P_ = w.field.H, float(w.lane_pitch)
    near_end = 0.0 if p.pos[1] <= w.robots[0].pos[1] else H
    far_end = H - near_end
    side = k + 1 if k < hs.last_line else k - 1           # 隣の通路
    hs.via[pid] = [(side * P_, near_end), (side * P_, far_end)]
    hs.n_detour += 1
    return True


# ===== 作業者の 1 tick（agents._act が SELF_TO_DEPOT・SELF_RETURN と、回る人を任せる） =====
def act(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """今の相の動作を最大 budget 秒進め、使った秒を返す。"""
    hs = w.haul
    p = w.pickers[pid]
    if p.phase is P.SELF_TO_DEPOT:
        _lost_side(w, pid, phys)
    if pid in hs.via:
        return _walk_via(w, pid, phys, budget)
    if p.phase is P.SELF_TO_DEPOT:
        return _carry(w, pid, phys, budget)
    return _back(w, pid, phys, budget)


def _walk(w: World, pid: int, target: Coordinate, speed: float, budget: float) -> tuple[bool, float, float]:
    """作業者 pid が target へ、最大 budget 秒歩く。（着いたか, 使った秒, 歩いた道のり）。"""
    p = w.pickers[pid]
    old = p.pos
    p.pos, arrived, used = kin.move_for(p.pos, target, w.field.H, speed, budget, w.lane_pitch)
    moved = geometry.field_distance(old, p.pos, w.field.H, w.lane_pitch)
    p.travel_m += moved
    return arrived, used, moved


def _walk_via(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    hs = w.haul
    p = w.pickers[pid]
    v = kin.carry_speed(phys) if p.phase is P.SELF_TO_DEPOT else phys.picker.walk_speed_mean
    arrived, used, moved = _walk(w, pid, hs.via[pid][0], v, budget)
    t = hs.trips.get(pid)
    if t is not None and p.phase is P.SELF_TO_DEPOT:
        t.walked_m += moved
        t.walked_s += used
    if arrived:
        hs.via[pid].pop(0)
        if not hs.via[pid]:
            del hs.via[pid]
    return used


def _carry(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    hs = w.haul
    p = w.pickers[pid]
    t = hs.trips[pid]
    if t.waiting:                                           # 止める位置で、乗り物を待っている（§2.8 の 4）
        if _at_vehicle(w, pid, phys) and _room(w, phys) > 0:
            t.waiting = False
            _arrive(w, pid, phys)
            return 0.0
        if not want_vehicle(w, pid):                        # 乗り物が来なくなった: 決め直す
            t.waiting = False
            hs.trips[pid] = _replan(w, pid, phys, t)
            return 0.0
        if r0_stopped(w):                                   # 乗り物が止まった所が、待っていた所と違う: その場から決め直す
            t.waiting = False                               # （同じ通路は端へ、隣の通路は渡す点か枕地を回る道。§2.7 の 4・5）
            hs.trips[pid] = _replan(w, pid, phys, t)
            return 0.0
        return budget
    if t.loading:                                           # 載せる・置く・渡すの途中
        used = min(p.busy_s, budget)
        p.busy_s = 0.0 if p.busy_s - used <= EPS else p.busy_s - used
        if p.busy_s <= EPS:
            if t.kind == TO_VEH:
                hs.out.add(pid)                             # §2.7 の 4: 横の範囲から出るまで、乗り物は動き出さない
                if w.robots[0].busy_s <= EPS:
                    _mark(w, budget - used)                 # §2.11 の 1: 載せ終えた時刻から、乗り物は動ける（自分の荷役中は除く）
            _done_trip(w, pid)
        return used
    if hs.part != "A":                                      # §2.7 の 1: 組のそばにいるかが変わったら、決め直す
        if (t.kind == TO_VEH) != want_vehicle(w, pid):
            hs.trips[pid] = t = _replan(w, pid, phys, t)
        elif t.kind == TO_VEH and not t.cross and hs.aisle and _veh_aisle(w) is not None:
            if not r0_stopped(w) and _my_aisle(w, pid) == _veh_aisle(w):
                _wait_here(w, pid, t)                       # 同じ通路で乗り物が動いている間は、その場で待つ（横に止められない）
                return budget
            t.way[-1] = _veh_point(w, pid)                  # 乗り物の端（止まっている間は変わらない）
    arrived, used, moved = _walk(w, pid, t.way[0], kin.carry_speed(phys), budget)
    t.walked_m += moved
    t.walked_s += used
    if not arrived:
        return used
    t.way.pop(0)
    if t.way:
        return used
    busy0 = w.robots[0].busy_s
    _arrive(w, pid, phys)
    if busy0 <= EPS < w.robots[0].busy_s:
        _mark(w, budget - used)                             # §2.11 の 1: A の二人で載せるのは、人が着いた時刻から
    return used


def _mark(w: World, left: float) -> None:
    """§2.11 の 1: この tick に、人の側で乗り物の用が始まった（残り left 秒の時刻）。乗り物の予算を、そこからに切る。"""
    hs = w.haul
    hs.left = left if hs.left is None else min(hs.left, left)


def cap(w: World, rid: int, budget: float) -> float:
    """乗り物のこの tick の予算（agents.step_robot が呼ぶ）。人の側で用が始まった tick は、その時刻からの残り。"""
    hs = w.haul
    left, hs.left = hs.left, None
    return budget if left is None else max(0.0, min(budget, left))


def _replan(w: World, pid: int, phys: PhysicsParams, old: Trip) -> Trip:
    t = _plan(w, pid, phys, old)
    t.start, t.walked_m, t.walked_s = old.start, old.walked_m, old.walked_s
    return t


def _room(w: World, phys: PhysicsParams) -> int:
    r = w.robots[0]
    return int(phys.robot.bin_capacity) - r.bin_count


def _at_vehicle(w: World, pid: int, phys: PhysicsParams) -> bool:
    """乗り物がそばに止まっているか（§2.8 の 1: 乗り物の、自分の側の端から pickup_radius 以内）。"""
    r = w.robots[0]
    if w.haul.part == "A":                                  # A: 置き場で待っている・置き場の箱を積んでいる運搬車（§2.8 の 1・2）
        rad = phys.robot.pickup_radius + EPS
        mine = w.haul.trips[pid].spot                       # その人の置き場（運び始めた時に決めた所。§2.4 の 5）
        here = (r.phase in (R.TO_PICKUP, R.AT_PICKUP) and geometry.distance(r.pos, w.haul.spot) <= rad)   # 今の置き場
        there = (r.phase is R.AT_PICKUP and mine is not None and geometry.distance(r.pos, mine) <= rad)   # その人の置き場で積む
        return r.target is None and (here or there) and geometry.distance(w.pickers[pid].pos, r.pos) <= rad
    if not near(w) or not r0_stopped(w):                    # B・C: 待つ所に止まった乗り物にだけ載せる（動いている間は載せない）
        return False
    p = w.pickers[pid]
    t = w.haul.trips[pid]
    if t.cross:
        lo, hi = _ends(w)
        kv, kp = _veh_aisle(w), _my_aisle(w, pid)
        return (kv is not None and kp is not None and abs(kp - kv) == 1
                and lo - EPS <= p.pos[1] <= hi + EPS)
    return geometry.distance(p.pos, _veh_point(w, pid)) <= phys.robot.pickup_radius + EPS


def _arrive(w: World, pid: int, phys: PhysicsParams) -> None:
    """行き先に着いた（§2.8）。"""
    hs = w.haul
    p = w.pickers[pid]
    t = hs.trips[pid]
    r = w.robots[0]
    t_load = phys.robot.ground_load_time
    hs.walk_m.append(t.walked_m)
    hs.walk_s.append(t.walked_s)
    if _at_vehicle(w, pid, phys) and _room(w, phys) > 0:   # 1: 直接載せる
        _to_vehicle(w, pid)
        busy = t_load + (hs.cross_time if t.cross else 0.0)
        if t.cross:
            hs.n_cross += 1
        if hs.part == "A":                                  # 2: A の二人で載せる・手伝う
            if r.busy_s <= EPS:
                busy = t_load / 2.0
                r.busy_s, hs.busy_kind = t_load / 2.0, "load"
                hs.n_two += 1
            else:
                busy += t_load * _help(w, phys)
        p.busy_s = busy
    elif t.kind == TO_VEH:                                  # 乗り物が来ていない・空きが無い
        hs.walk_m.pop()                                     # まだ載せていない（1 箱の道のりは、載せた・置いた時に数える）
        hs.walk_s.pop()
        if want_vehicle(w, pid) and _room(w, phys) > 0:
            return _wait_here(w, pid, t)                    # 4: 止める位置で、乗り物を待つ（R2: 出会った所で待つ）
        hs.trips[pid] = _replan(w, pid, phys, t)            # 乗り物がそばにいない・空きが無い: 置き場へ（決め直す）
        if hs.trips[pid].kind == TO_VEH:                    # 決め直しても乗り物（空きが無い）: 置き場へ
            hs.trips[pid].kind, hs.trips[pid].cross, hs.trips[pid].way = TO_SPOT, False, [hs.trips[pid].spot]
        return
    else:                                                   # 5: 置き場に置く
        c = GroundCrate(cid=w.n_dropped, pid=pid, pos=t.spot, kg=p.crate_kg, t_put=w.tick_end)   # §2.4 の 5: 着いた所
        w.ground.append(c)
        w.n_dropped += 1
        w.fresh[c.cid] = 0.0
        p.crates += 1
        p.carried_kg += p.crate_kg
        p.dropped_kg += p.crate_kg
        p.crate_kg = 0.0
        hs.n_spot += 1
        pile = sum(1 for g in w.ground if g.pos == t.spot)
        hs.max_pile = max(hs.max_pile, pile)
        p.busy_s = phys.picker.drop_time
    t.loading = True


def r0_stopped(w: World) -> bool:
    """乗り物が、待つ所（post）に着いて止まっている。"""
    return geometry.distance(w.robots[0].pos, post(w)) <= EPS


def _wait_here(w: World, pid: int, t: Trip) -> None:
    """止める位置に着いて、乗り物がまだ来ていない（§2.8 の 4）: その場で待つ（tick ごとに、着いたかを見る）。"""
    t.way, t.waiting = [w.pickers[pid].pos], True


def _to_vehicle(w: World, pid: int) -> None:
    """作業者 pid の箱を、乗り物の荷台へ（載せ始めた時に移す。箱の記録は、置いて同時に積まれた箱。§2.11 の 3）。"""
    hs = w.haul
    p, r = w.pickers[pid], w.robots[0]
    hs.cid += 1
    r.bin_log.append((-hs.cid, w.tick_end, w.tick_end))
    r.carrying_kg += p.crate_kg
    r.bin_count += 1
    r.n_served += 1
    p.crates += 1
    p.carried_kg += p.crate_kg
    p.handed_kg += p.crate_kg
    p.crate_kg = 0.0
    hs.n_direct += 1


def _help(w: World, phys: PhysicsParams) -> int:
    """A で、運転する人が置き場の箱を積んでいる時: 作業者が、残っている箱の半分（空きの分まで）を積む（§2.8 の 2）。
    積む箱は、すぐ荷台へ移し、作業者の手を止める箱の数を返す。"""
    hs = w.haul
    r = w.robots[0]
    left = [g for g in w.ground if geometry.distance(g.pos, r.pos) <= phys.robot.pickup_radius + EPS
            and g is not r.target]                          # §2.8 の 2: 運搬車が今いる所（箱の pickup_radius 手前で積む）の箱だけ
    n = min(len(left) // 2, _room(w, phys))
    for g in left[:n]:
        w.ground.remove(g)
        r.bin_log.append((g.cid, g.t_put, w.tick_end))
        r.carrying_kg += g.kg
        r.bin_count += 1
        r.n_served += 1
    hs.n_help += n
    return n


def _done_trip(w: World, pid: int) -> None:
    """載せる・置くを終えた。戻る（§2.8 の 6）: その単位の最後の箱なら、戻らずに次の単位へ（戻り先を消す）。"""
    hs = w.haul
    p = w.pickers[pid]
    del hs.trips[pid]
    if p.last_box_out or p.i >= len(p.seq):
        p.home = None
    p.phase = P.SELF_RETURN


def _back(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """摘んでいた所へ空身で戻る。戻り先が無ければ、その場で摘む相に戻る（_pick が次の単位・終わりを決める）。"""
    p = w.pickers[pid]
    if p.home is None:
        p.phase = P.PICKING
        p.resumed += 1
        return 0.0
    arrived, used, moved = _walk(w, pid, p.home, phys.picker.walk_speed_mean, budget)
    p.return_m += moved
    if arrived:
        p.home, p.phase = None, P.PICKING
        p.resumed += 1
    return used


# ===== 乗り物（§2.6）: 配車（毎 tick、人の後・乗り物の前）と 1 tick =====
def dispatch(w: World, phys: PhysicsParams, t: float) -> None:
    """配車 Haul の中身。(1) 満杯で待つ人を運び出させる。(2) 置き場・止める位置を今の組に合わせる。(3) 乗り物の用。"""
    from . import agents
    hs = w.haul
    w.fresh.clear()
    full = [pid for pid, p in enumerate(w.pickers) if p.phase is P.WAITING]
    for pid in sorted(full, key=lambda i: -w.pickers[i].wait_tick_s):   # 満杯になった順
        agents.start_self_transport(w, pid)
        begin(w, pid, phys)
    for pid, p in enumerate(w.pickers):
        if p.phase is P.DONE and pid not in hs.finish_s:
            hs.finish_s[pid] = w.tick_end                  # この tick のうちに終えた（tick の終わりの時刻で数える）
    _update_spot(w)
    if hs.part != "A":
        _update_stand(w)
    _vehicle_job(w, phys)


def _heading(w: World) -> bool:
    """載せに来る人が乗り物へ向かっている・載せている（§2.5 の 4: その間は動かない。§2.8 の 3）。"""
    return any(t.kind == TO_VEH and w.pickers[pid].phase is P.SELF_TO_DEPOT for pid, t in w.haul.trips.items())


def _update_stand(w: World) -> None:
    """B・C の止める位置（§2.5 の 4）: 今の位置との差が reposition_m を超えた時だけ付いて行く。載せに来る人が向かって
    いる間は動かない。組のそばにいない間（来る途中）は、いつも今の止める位置。ただし、乗り物が摘む人の前・横の範囲に
    いれば、いつでもすぐに動く。"""
    hs = w.haul
    if hs.hold is not None:                                 # §2.5 の 6: 止めた人がみな載せ終えて横から出るまで、そのまま
        if (any(i in hs.trips and hs.trips[i].kind == TO_VEH for i in hs.hold[1]) or _someone_beside(w)
                or _loading_now(w)):
            return
        hs.hold = None
    if hs.still and (_someone_beside(w) or _loading_now(w)):
        return                                              # §2.5 の 4: 横の範囲に載せる人がいる間は、止める位置を替えない
    new = stand_of(w)
    if _in_front(w, w.robots[0].pos):                       # 人の前・横に入ったら、離れていなくても、向かう人がいても下がる
        hs.stand = new                                      # （向かう人は、止まるまでその場で待つ。§2.7 の 4。無ければ入口へ）
        return
    if hs.stand is None or new is None or not near(w):
        if not _heading(w):
            hs.stand = new
        return
    if _heading(w):
        return
    d = geometry.field_distance(w.robots[0].pos, new, w.field.H, w.vehicle_pitch)
    if d > hs.reposition_m + EPS:
        hs.stand = new


def _loading_now(w: World) -> bool:
    """§2.8 の 3: 乗り物へ載せている途中の人（同じ通路の端・隣の通路から垣根越し）がいる。"""
    return any(t.loading and t.kind == TO_VEH for t in w.haul.trips.values())


def _all_done(w: World) -> bool:
    """もう箱が出ない: 全員が終えて、運んでいる人もいない。"""
    return all(p.phase is P.DONE for p in w.pickers) and not w.haul.trips


def _someone_beside(w: World) -> bool:
    """載せる人（行き先が乗り物の人・載せ終えて戻る途中の人）が、まだ乗り物の横の範囲の中にいる（§2.7 の 4: いる間は
    出発しない・動き出さない）。摘む人は数えない（数えると、摘む人の前に入った乗り物と、互いに待つ）。"""
    tr = w.traffic
    if not tr.rules.people:
        return False
    k = _veh_aisle(w)
    if k is None:
        w.haul.out.clear()
        return False
    from .traffic.core import key_of
    r = w.robots[0]
    band = tr.rules.band(0)
    hs = w.haul
    inside = {i for i, p in enumerate(w.pickers)          # 終えた人（DONE）は数えない（もう動かない。前の版と同じ）
              if p.phase is not P.DONE and key_of(tr.rules, w.lane_pitch, p.pos) == k and abs(p.pos[1] - r.pos[1]) <= band + EPS}
    hs.out &= {i for i in inside if w.pickers[i].phase in (P.SELF_RETURN, P.MOVING)}   # 出た人・摘み始めた人は、もう数えない
    return any(i in hs.out or (i in hs.trips and hs.trips[i].kind == TO_VEH) for i in inside)


def _vehicle_job(w: World, phys: PhysicsParams) -> None:
    """乗り物の用を決める（§2.6）。拠点へ向かう間・積み降ろしの間・箱へ向かう間は、そのまま続ける。"""
    hs = w.haul
    r = w.robots[0]
    if r.phase is R.TO_DEPOT or r.target is not None or r.busy_s > EPS:
        return
    busy_loader = any(t.loading and t.kind == TO_VEH for t in hs.trips.values())
    if busy_loader or _someone_beside(w):
        return                                              # §2.8 の 3・§2.7 の 4: 載せ終わる・横から出るのを待つ
    full = r.bin_count >= int(phys.robot.bin_capacity)
    crates = [g for g in w.ground]                          # 置き場の箱（置かれた順）
    if full:
        r.phase, r.serving = R.TO_DEPOT, None
        return
    if hs.part != "A" and r.phase is R.IDLE:                # B・C: 拠点で降ろし終えた（初めの拠点も同じ）
        hs.collecting = True
    if not crates:
        hs.collecting = False
    if crates and (hs.part == "A" or hs.collecting or _all_done(w)):
        r.target, r.phase = crates[0], R.TO_PICKUP          # 古い順に積みに行く（B・C は、戻った時と全員が終えた時だけ）
        return
    if _all_done(w):
        if r.carrying_kg > EPS:
            r.phase = R.TO_DEPOT                            # 残りを拠点へ
        elif geometry.distance(r.pos, w.field.depot) > EPS:
            r.phase = R.RETURNING
        else:
            r.phase = R.IDLE
        return
    r.phase = R.TO_PICKUP                                   # 組のそばへ（A は置き場、B・C は止める位置か入口）


def act_vehicle(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """乗り物の、今の相の動作（agents._robot_act が任せる）。"""
    from . import agents
    hs = w.haul
    r = w.robots[rid]
    if w.traffic is not None:
        drop_lapsed(w, w.traffic, rid)                      # §2.9 の 8 の 1: 頼み直さなかった頼みは、帳面からも消す
    if r.phase is R.TO_PICKUP and r.target is None:
        _vehicle_job(w, phys)                               # §2.11 の 1: この tick に荷役を終えた残りで、次の用へ（配車は tick の頭だけ）
    if r.phase is not R.TO_PICKUP or r.target is not None:
        hs.still, hs.hold, hs.leave = False, None, None     # 拠点・戻る・置き場の箱へ: 止まっていない（§2.5 の 6・7 も解く）
    if r.phase is R.TO_DEPOT:
        hs.busy_kind = "unload"
        return agents._deliver(w, rid, phys, budget)
    if r.phase is R.RETURNING:
        return agents._return_home(w, rid, phys, budget)
    if r.target is not None:
        hs.busy_kind = "load"
        return agents._collect(w, rid, phys, budget)
    if r.phase is R.AT_PICKUP:                              # 置き場の箱を積み終えた: 次の用は次の配車が決める
        r.phase = R.TO_PICKUP
        return budget
    goal = post(w)
    if geometry.distance(r.pos, goal) <= EPS:
        hs.still, hs.leave = True, None
        return budget                                       # 着いて、止まって待つ
    if hs.still and _someone_beside(w):
        return budget                                       # §2.7 の 4: 止まっている間に横の範囲に人がいれば、動き出さない
    if _loading_now(w):
        return budget                                       # §2.8 の 3: 載せている途中の人（垣根越しも）がいる間は、動き出さない
    hs.still = False
    if (hs.part != "A" and hs.aisle and hs.stand is not None and _veh_aisle(w) != hs.lines[team_group(w)]
            and geometry.lane_index(hs.stand[0], w.lane_pitch) == hs.lines[team_group(w)]):   # cea15 F31: 前の線の止める位置へは、入口を通らない
        door = entrance(w)                                  # §2.5 の 1: 真ん中の通路へは、組の摘み終えた側の入口から入る
        if geometry.distance(r.pos, door) > EPS:
            goal = door
    _leave_check(w, goal)                                   # §2.5 の 7: 越えられない人を越えずに回るか
    goal = _hold_for_loaders_ahead(w, phys, goal)           # R2: 行く手に、載せに来る人がいれば、そこで止まる
    old = r.pos
    hs.room = _room(w, phys)
    r.pos, arrived, used = agents._run_to(w, rid, goal, kin.value_or(r.speed, phys.robot.speed), budget)
    if not arrived and hs.part != "A" and geometry.distance(old, r.pos) <= EPS:
        _hold_if_loaders(w, phys)                     # §2.5 の 6: この tick に 1 歩も進めなかった
    moved = geometry.field_distance(old, r.pos, w.field.H, w.vehicle_pitch)
    if r.bin_count > 0:
        r.travel_loaded_m += moved
    else:
        r.travel_empty_m += moved
    return used if arrived else budget


def _between(w: World, k: int, y0: float, y1: float, carriers: bool = True, homes: bool = True) -> bool:
    """真ん中の通路 k の人（_center_people の見方）が、y0 から y1 へ進む乗り物の行く手（y0 より先、y1 + 横の範囲まで）にいるか。"""
    s = 1.0 if y1 >= y0 else -1.0
    band = w.traffic.rules.band(0)
    return any(s * (y - y0) > EPS and s * (y - y1) < band - EPS for y, _ in _center_people(w, k, carriers, homes))


def _leave_check(w: World, goal: Coordinate) -> None:
    """§2.5 の 7（R1）: 組のそばへ行く乗り物が、真ん中の通路の中で、待つ所との間に越えられない人がいれば、越えずに回る
    （今いる側の端へ出て、摘み終えた側の入口から入る）。回る道は route._lines が keep_ways で選ぶ。決めたら、入り直す・
    待つ所に着く・用が替わる・線が替わる・6 で止めるまで替えない（覚え hs.leave を書くだけ）。"""
    hs = w.haul
    tr = w.traffic
    k = hs.lines[team_group(w)]
    ka = _veh_aisle(w)
    if hs.leave is not None:
        if hs.hold is not None or hs.leave[0] != k or (hs.leave[1] and ka == k):
            hs.leave = None                                 # 6 で止めた・線が替わった・通路を出て、入り直した
            return
        if ka != k:
            hs.leave[1] = True                              # 通路を出た
            return
        return
    if (hs.part == "A" or not hs.aisle or tr is None or not tr.rules.people or tr.rules.regime != 3
            or hs.hold is not None or ka != k or ka is None):
        return
    if geometry.lane_index(goal[0], w.lane_pitch) != k:
        return                                              # 待つ所が、この通路の中か、この通路の端の入口でない
    r = w.robots[0]
    yr, yg = r.pos[1], goal[1]
    if abs(yg - yr) <= EPS or not _between(w, k, yr, yg, carriers=False):   # 運ぶ人・戻る人は、越える相手に数えない
        return
    from .traffic.base import ends
    e = 0.0 if yg > yr else w.field.H                      # 今いる側の端
    if e not in ends(w, k, yr) or _between(w, k, yr, e, carriers=False, homes=False):
        return                                              # 出られない・出る道にも人（挟まれた）: 15-4 の頼みのまま
    hs.leave, hs.n_leave = [k, False], hs.n_leave + 1


def _hold_for_loaders_ahead(w: World, phys: PhysicsParams, goal: Coordinate) -> Coordinate:
    """§2.7 の 1 の 2（R2）・§2.5 の 6: 人 1 人の横も通れない乗り物が、組のそばへ行く用で通路の中を走る時、走る向きの先
    （行き先 + 横の範囲まで。§2.5 の 7 で回る間は、今いる側の端まで）の、横の範囲 + 1 刻みの走りの中か、前の tick に
    この乗り物が道を空けてと頼んだ所に、この乗り物へ載せに来る人（向かう・待つ）がいるか、§2.5 の 7 で回って出る時に、
    後ろのすぐそば（横の範囲 + 1 刻み）に載せに来る人がいて、荷台に空きがあれば、6 と同じに今の所で止まる（人を頼みで歩かせない。
    遠い人へは、そのまま近づく）。返す物: 走る行き先。"""
    hs = w.haul
    tr = w.traffic
    r = w.robots[0]
    k = _veh_aisle(w)
    if (hs.part == "A" or not hs.aisle or tr is None or not tr.rules.people or tr.rules.regime != 3
            or hs.hold is not None or k is None or _room(w, phys) <= 0):
        return goal
    yr = r.pos[1]
    leaving = hs.leave is not None
    ah = tr.path.get(0)                                     # 前の tick に走った、この通路の道の終わり（15-4 の道の選びの結果）
    if ah is not None and ah.k == k and abs(ah.y_end - yr) > EPS:
        yt = ah.y_end
    elif hs.leave is not None:
        yt = 0.0 if post(w)[1] > yr else w.field.H         # 回る間は、今いる側の端へ出る
    elif geometry.lane_index(goal[0], w.lane_pitch) == k:
        yt = goal[1]
    else:
        yt = _end_toward(w, goal)                           # 通路を出て行く: 出る端まで
    if abs(yt - yr) <= EPS:
        return goal
    s = 1.0 if yt > yr else -1.0
    band = tr.rules.band(0)
    reach = band + kin.value_or(r.speed, phys.robot.speed) * tr.dt + EPS   # 6 と同じ: 横の範囲 + 1 刻みの走り
    who = [i for i, t in hs.trips.items() if t.kind == TO_VEH and not t.cross and w.pickers[i].phase is P.SELF_TO_DEPOT
           and _my_aisle(w, i) == k
           and ((s * (w.pickers[i].pos[1] - yr) > -EPS and s * (w.pickers[i].pos[1] - yt) < band - EPS
                 and (s * (w.pickers[i].pos[1] - yr) <= reach or _asked_by(tr, i, 0)))   # 行く手で、すぐそば・頼んだ人
                or (leaving and abs(w.pickers[i].pos[1] - yr) <= reach))]                # 回って出る時は、後ろのすぐそばも
    if not who:
        return goal
    hs.hold, hs.leave = (r.pos, frozenset(who)), None
    return r.pos


def _asked_by(tr, pid: int, rid: int) -> bool:
    """人 pid が、前の tick に台 rid から道を空けてと頼まれている（15-4 の core._asked と同じ生き方）。"""
    a = tr.ask.get(pid)
    return a is not None and a[0] == rid and a[1] >= tr.tick - 1


def _end_toward(w: World, goal: Coordinate) -> float:
    """乗り物が今の通路から goal へ出る端の y（土台の道: 近い方の枕地。goal が枕地なら、その y）。"""
    H = w.field.H
    y = w.robots[0].pos[1]
    if goal[1] <= EPS or goal[1] >= H - EPS:
        return goal[1]
    return 0.0 if y + goal[1] <= H else H


def _veh_aisle_of(w: World, pos: Coordinate) -> int | None:
    from .traffic.core import key_of
    return key_of(w.traffic.rules, w.lane_pitch, pos)


def _toward_loader(w: World, lines: list) -> list:
    """cea15 F34 (4): いちばん短い道の、今いる通路の足の先に、載せに来る人がいれば、その向きの道だけを残す。"""
    hs, tr, r = w.haul, w.traffic, w.robots[0]
    k = _veh_aisle(w)
    if (hs.part == "A" or not hs.aisle or not tr.rules.people or tr.rules.regime != 3 or hs.hold is not None or k is None
            or r.phase is not R.TO_PICKUP or r.target is not None or hs.room <= 0 or len(lines) < 2 or len(lines[0]) < 2):
        return lines
    y, end = r.pos[1], lines[0][1][1]
    if abs(end - y) <= EPS:
        return lines
    s, band = (1.0 if end > y else -1.0), tr.rules.band(0)
    if not any(t.kind == TO_VEH and not t.cross and w.pickers[i].phase is P.SELF_TO_DEPOT and _my_aisle(w, i) == k
               and s * (w.pickers[i].pos[1] - y) > -EPS and s * (w.pickers[i].pos[1] - end) < band - EPS for i, t in hs.trips.items()):
        return lines
    return [p for p in lines if len(p) > 1 and s * (p[1][1] - y) > EPS]


def keep_ways(w: World, rid: int, lines: list) -> list:
    """§2.5 の 7: 回ると決めた間は、真ん中の通路の足が、そこの人（_center_people）を越える折れ線を外す（route._lines が読む）。
    みな外れる時は、外さない。"""
    hs = w.haul
    if rid != 0 or hs is None:
        return lines
    if hs.leave is None:
        return _toward_loader(w, lines)
    k = hs.leave[0]
    ys = [y for y, _ in _center_people(w, k, carriers=False)]   # 戻る先にまだいない人は、道を外す訳にしない
    def ok(pts) -> bool:
        for a, b in zip(pts, pts[1:]):
            if abs(a[0] - b[0]) <= EPS and abs(a[1] - b[1]) > EPS \
                    and _veh_aisle_of(w, (a[0], (a[1] + b[1]) / 2.0)) == k:
                lo, hi = min(a[1], b[1]), max(a[1], b[1])
                if any(lo + EPS < y < hi - EPS for y in ys):
                    return False
        return True
    kept = [p for p in lines if ok(p)]
    return kept or lines


def _hold_if_loaders(w: World, phys: PhysicsParams) -> None:
    """§2.5 の 6（1 つの式）: 組のそばへ走る乗り物が、通路の中で、この tick に 1 歩も進めず、横の範囲（+ 1 刻みの走り）
    に、この乗り物へ載せに来て待つ人が 1 人以上いて、荷台に空きがあれば、そこで止まる。向きも行き先も見ない（中心の
    後ろで待つ人も入る）。控えるのは、待つ載せる人だけ。"""
    hs = w.haul
    r = w.robots[0]
    tr = w.traffic
    k = _veh_aisle(w)
    if k is None or not tr.rules.people or _room(w, phys) <= 0:
        return
    from .traffic.core import key_of
    reach = tr.rules.band(0) + kin.value_or(r.speed, phys.robot.speed) * tr.dt + EPS
    who = [i for i, p in enumerate(w.pickers) if p.phase is not P.DONE
           and i in hs.trips and hs.trips[i].kind == TO_VEH and hs.trips[i].waiting
           and key_of(tr.rules, w.lane_pitch, p.pos) == k
           and abs(p.pos[1] - r.pos[1]) <= reach]
    if who:
        hs.hold = (r.pos, frozenset(who))


def note_tick(w: World, rid: int, dt: float, before: tuple) -> None:
    """乗り物の、この tick の用を 1 つに数える（§2.11 の 2）。順: 混雑で待つ → 拠点で待つ → 走る → 積む → 降ろす → 止まって待つ。"""
    hs = w.haul
    tr = w.traffic
    r = w.robots[rid]
    pos0, travel0, jam0, depot0, busy0 = before
    jam = (tr.aisle_wait_s[rid] + tr.person_wait_s[rid] + tr.vehicle_wait_s[rid]) - jam0
    dep = tr.depot_wait_s[rid] - depot0
    if jam > EPS:
        kind = "jam"
    elif dep > EPS:
        kind = "depot"
    elif r.travel_m - travel0 > EPS:
        kind = "run"
    elif busy0 > EPS or r.busy_s > EPS:
        kind = "unload" if hs.busy_kind == "unload" else "load"
    else:
        kind = "stand"
    hs.driver_s[kind] += dt
    if kind == "stand" and hs.part != "A" and hs.stand is None and hs.hold is None and near(w):   # §2.5 の 6 の間は入れない
        hs.entrance_s += dt


def before_tick(w: World, rid: int) -> tuple:
    tr = w.traffic
    r = w.robots[rid]
    return (r.pos, r.travel_m, tr.aisle_wait_s[rid] + tr.person_wait_s[rid] + tr.vehicle_wait_s[rid],
            tr.depot_wait_s[rid], r.busy_s)


# ===== 記録（§2.11 の 4・5、§4） =====
def stats(w: World, makespan_s: float) -> dict[str, float]:
    """haul の世界の列（14 のスクリプトが runs.csv に足す。土台の Metrics には足さない）。"""
    hs = w.haul
    n = len(hs.walk_m)
    fin = [hs.finish_s.get(pid, makespan_s) for pid in range(len(w.pickers))]
    out = {f"driver_{k}_s": v for k, v in hs.driver_s.items()}
    out.update(worker_h=sum(fin) / 3600.0, driver_h=makespan_s / 3600.0,
               n_two=hs.n_two, n_help_load=hs.n_help, n_direct=hs.n_direct, n_spot=hs.n_spot, n_cross=hs.n_cross,
               n_round=hs.n_detour, max_pile=hs.max_pile, entrance_wait_s=hs.entrance_s,
               walk_m_mean=(sum(hs.walk_m) / n if n else 0.0), walk_s_mean=(sum(hs.walk_s) / n if n else 0.0),
               driver_sum_s=sum(hs.driver_s.values()))
    return out
