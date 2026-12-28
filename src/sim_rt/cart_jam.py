"""手押し運搬車の混雑（cea15 F26-1）。計画は CEA/experiments/projects/15-sim-fixes/F26-1-handcart-in-traffic.md。

混雑の世界（World.traffic）の手押し運搬車だけが使う。見るのは 2 つ:
1. 拠点の順番: 同時に積み替えられるのは depot_spots 台。着いた順に待つ。
2. 垣根の同じ畝間に、終盤の手伝いで 2 組が入る時。運搬車 2 台がすれ違えない畝間（narrow）では、1 つの畝間を受け持つのは
   2 組まで。2 組は、互いに外側の端（door）だけを使って出入りし、受け持つ房も分かれているので、順番が入れ替わらない。
   すれ違える畝間では今までの道を通り、横を通られる人が、混雑の本体と同じ秒だけ手を止めてよける。
運搬車のいる所は、押す人（組の先頭）のいる所とする。棚は 1 だけ（混雑の本体と同じく、畝の間は扱わない）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..domain import geometry, vehicle
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from .state import CartRT, P, World

EPS = 1e-9
Point = tuple[float, float, int | None]          # 次に向かう点 (x, y) と、そこまでに通る畝間（枕地・外周は None）


@dataclass
class Way:
    """1 人の、今の行き先までの道（残りの点）。door は、道を決めた時の、受け持つ畝間で使う端。"""
    dest: Coordinate
    door: float | None
    pts: list[Point]


@dataclass
class CartJam:
    narrow: bool                                 # 運搬車 2 台がすれ違えない畝間（垣根だけ）
    yields: bool                                 # すれ違えるが、摘んでいる人によけてもらう畝間（垣根だけ）
    frees: list[float]                           # 拠点の置き場ごとの、空く時刻 [s]
    face: list[float]                            # 運搬車 → 今の畝間を摘み進む向き（y の +1 か −1）
    leave: dict[int, tuple[int, float | None]] = field(default_factory=dict)   # 運搬車 → 離れた畝間と、出る端
    ways: dict[int, Way] = field(default_factory=dict)                         # 作業者 → 今の道
    arrive: dict[int, float] = field(default_factory=dict)                     # 運搬車 → 拠点に着いた時刻（積み替えを始めたら消す）
    held: set[int] = field(default_factory=set)                                # 畝間の前・中で待っている作業者（続く待ちを 1 回と数える）
    # 記録
    depot_wait_s: float = 0.0
    n_depot_waits: int = 0
    lane_wait_s: float = 0.0
    n_lane_waits: int = 0


def of(w: World) -> CartJam | None:
    """手押し運搬車の混雑の状態。混雑なしの世界は None。"""
    return None if w.traffic is None else w.traffic.carts


def narrow_of(w: World) -> CartJam | None:
    """運搬車 2 台がすれ違えない畝間の時だけ、状態を返す。"""
    jam = of(w)
    return jam if jam is not None and jam.narrow else None


def install(w: World, phys: PhysicsParams) -> None:
    """混雑の世界に、手押し運搬車の状態を入れる（runner.build_world が呼ぶ）。使えない組は、ここで止める。"""
    tr, h = w.traffic, phys.picker.handcart
    if w.depot_run is not None:
        raise ValueError("手押し運搬車は、混雑（traffic）と、拠点を動かす置き方の両方とは、一緒に使えない（確かめていない）")
    if getattr(w.lane_pitch, "blocks", ()) or getattr(w.lane_pitch, "vblocks", ()):
        raise ValueError("手押し運搬車は、混雑（traffic）と、通れない所の両方とは、一緒に使えない（確かめていない）")
    if h.width is None:
        raise ValueError("混雑の世界の手押し運搬車には、幅（picker.handcart.width）を書く")
    ru, aisle = tr.rules, tr.rules.kind == "aisle"
    if not vehicle.fits(h.width, ru.pitch, ru.side):
        raise ValueError(f"幅 {h.width} m の手押し運搬車は、畝間 {ru.pitch:.2f} m に入れない")
    if not vehicle.can_pass(h.width, h.width, phys.traffic.headland_width, ru.side, ru.pass_gap):
        raise ValueError(f"枕地（幅 {phys.traffic.headland_width} m）で 2 台がすれ違えない手押し運搬車は扱わない")
    two = vehicle.can_pass(h.width, h.width, ru.pitch, ru.side, ru.pass_gap)
    if not aisle and not (two and vehicle.passes(h.width, ru.e_work, ru.e_work, ru.pitch, ru.side, ru.gap)):
        raise ValueError("棚の下で 2 台がすれ違えない・人の横を動かずに通れない手押し運搬車は扱わない")
    # 摘んでいる人・その運搬車・通る運搬車が並んでも入るなら、よけなくてよい（混雑の本体の、並ぶ台の式と同じ）
    three = vehicle.passes(h.width, ru.e_work, None, ru.pitch, ru.side, ru.gap, h.width + ru.pass_gap)
    tr.carts = CartJam(narrow=aisle and not two, yields=aisle and two and not three, frees=[0.0] * ru.depot_spots,
                       face=[_facing(w, c.lines) for c in w.carts])


# ===== どこにいるか =====
def on_line(w: World, pos: Coordinate) -> bool:
    """枕地の上か。"""
    return pos[1] <= EPS or pos[1] >= w.field.H - EPS


def lane_at(w: World, pos: Coordinate) -> int | None:
    """pos のある畝間の番号。枕地と、圃場の左右の端の線（外周。外側に畝が無いので、空いているとみなす）は None。"""
    if on_line(w, pos) or pos[0] <= EPS or pos[0] >= w.field.W - EPS:
        return None
    return geometry.lane_index(pos[0], w.lane_pitch)


def home_lane(w: World, c: CartRT) -> int | None:
    """組が受け持っている畝間。仕事を終えた組・まだ場所を取っていない組は None。"""
    return None if c.final or not c.place else geometry.lane_index(c.place[0], w.lane_pitch)


def _cars(w: World, k: int, but: int) -> list[CartRT]:
    """畝間 k の中にいる、but のほかの運搬車（仕事を終えて帰った組は除く）。"""
    out = []
    for g in w.carts:
        p = w.pickers[g.members[0]]
        if g.k != but and p.phase is not P.DONE and lane_at(w, p.pos) == k:
            out.append(g)
    return out


def _heading(w: World, jam: CartJam, g: CartRT) -> float | None:
    """畝間の中の運搬車が、出ようとしている端の y。出る途中でなければ None。"""
    way = jam.ways.get(g.members[0])
    if way is not None and way.pts and way.pts[0][2] is not None and on_line(w, (0.0, way.pts[0][1])):
        return way.pts[0][1]
    k, end = jam.leave.get(g.k, (None, None))    # 離れると決めて、まだ歩き出していない
    return end if k is not None and k != home_lane(w, g) and k == lane_at(w, w.pickers[g.members[0]].pos) else None


# ===== 受け持つ畝間 =====
def _facing(w: World, lines: list) -> float:
    """房の列（摘む順）を摘み進む向き。どの列も 1 房だけなら、近い枕地から離れる向き。"""
    for line in lines:
        if line[-1].y != line[0].y:
            return 1.0 if line[-1].y > line[0].y else -1.0
    return 1.0 if not lines or lines[0][0].y < w.field.H / 2.0 else -1.0


def door(w: World, jam: CartJam, c: CartRT) -> float | None:
    """組 c が、受け持つ畝間で使う端の y: ほかの組も受け持っていれば、摘み進む向きと反対の端。1 組だけなら None（どちらでも）。"""
    k = home_lane(w, c)
    if k is None or not any(g.k != c.k and home_lane(w, g) == k for g in w.carts):
        return None
    return 0.0 if jam.face[c.k] > 0.0 else w.field.H


def behind(w: World, o: CartRT) -> float:
    """相手 o の残りの末尾へ入る端（o が摘み進む向きの、先の端）。"""
    jam = narrow_of(w)
    assert jam is not None
    return w.field.H if jam.face[o.k] > 0.0 else 0.0


def may_join(w: World, c: CartRT, o: CartRT) -> bool:
    """組 c が、組 o の畝間へ手伝いに入れるか。同じ畝間をもう受け持っている組は、入れる。ほかの組は、受け持つ組が 1 つの時
    だけ（2 組いれば、残りは 2 組の間にあるので、満杯の運搬車を出せない）。"""
    k = home_lane(w, o)
    return home_lane(w, c) == k or sum(home_lane(w, g) == k for g in w.carts) == 1


def beyond(w: World, o: CartRT, rem: list) -> list:
    """相手 o の残り rem の (列, 添字, 房) のうち、手伝う組が受け持てる物を、o が摘み進む順に返す: o の人がこれから行く所
    （今の房・往復の後に戻る所）より先の房だけ。これで、2 組の行き先が、分け目の両側に分かれる。"""
    jam, k = narrow_of(w), home_lane(w, o)
    assert jam is not None
    s = jam.face[o.k]
    spots = [(b.x, b.y) for q in o.members for b in w.pickers[q].seq[w.pickers[q].i:]]
    home = w.pickers[o.members[0]].home
    front = max((s * p[1] for p in [*spots, *([home] if home is not None else [])] if lane_at(w, p) == k),
                default=-float("inf"))
    return sorted((e for e in rem if s * e[2].y >= front - EPS), key=lambda e: (s * e[2].y, e[0], e[1]))


def _leave(w: World, jam: CartJam, c: CartRT) -> None:
    k = home_lane(w, c)
    if k is not None:
        jam.leave[c.k] = (k, door(w, jam, c))    # 出る端は、離れる前の決まりのまま


def move_in(w: World, c: CartRT, lines: list) -> None:
    """組 c が、空いた場所（房の列 lines）を取った。場所を替える（handcart._enter）直前に呼ぶ。"""
    jam = narrow_of(w)
    if jam is not None:
        _leave(w, jam, c)
        jam.face[c.k] = _facing(w, lines)


def join(w: World, c: CartRT, o: CartRT) -> None:
    """組 c が、組 o の残りの末尾を受け持つ（向かい合って摘む）。場所を替える直前に呼ぶ。"""
    jam = narrow_of(w)
    if jam is not None:
        if home_lane(w, c) != home_lane(w, o):
            _leave(w, jam, c)
        jam.face[c.k] = -jam.face[o.k]


def finish(w: World, c: CartRT) -> None:
    """組 c の仕事が終わった（c.final を立てる直前に呼ぶ）。"""
    jam = narrow_of(w)
    if jam is not None:
        _leave(w, jam, c)


# ===== 道 =====
def _exits(w: World, jam: CartJam, c: CartRT, pos: Coordinate) -> tuple[float, ...]:
    """pos から出てよい端。受け持つ畝間（離れる途中の畝間も）は、決まった端だけ。どちらでもよい時は、向かって来る・止まって
    いる運搬車のある側を外す。"""
    H = w.field.H
    if on_line(w, pos):
        return (pos[1],)
    k = lane_at(w, pos)
    if k is None:
        return (0.0, H)
    if k == home_lane(w, c):
        end = door(w, jam, c)
    else:
        was, end = jam.leave.get(c.k, (None, None))
        end = end if was == k else None
    if end is not None:
        return (end,)
    cars = [(w.pickers[g.members[0]].pos[1], _heading(w, jam, g)) for g in _cars(w, k, c.k)]
    ok = tuple(e for e in (0.0, H) if not any((y - pos[1]) * (e - pos[1]) > EPS and to != e for y, to in cars))
    return ok or (0.0, H)


def _taken(w: World, c: CartRT) -> set[int | None]:
    """ほかの組が受け持っている畝間。"""
    return {home_lane(w, g) for g in w.carts if g.k != c.k}


def _keyed(w: World, path) -> list[Point]:
    return [(b[0], b[1], lane_at(w, ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))) for a, b in zip(path, path[1:]) if a != b]


def _length(pos: Coordinate, pts: list[Point]) -> float:
    total, cur = 0.0, pos
    for x, y, _k in pts:
        total, cur = total + abs(x - cur[0]) + abs(y - cur[1]), (x, y)
    return total


def route(w: World, jam: CartJam, c: CartRT, pos: Coordinate, dest: Coordinate, end: float | None) -> list[Point]:
    """pos から dest までの、いちばん短い道。end は、dest の畝間へ入る端（None = どちらでも）。

    出る端と入る端が違う時は、圃場の左右の外周か、だれも受け持たず中に運搬車もいない畝間を通って、反対の枕地へ渡る
    （同じ長さなら、左の外周、右の外周、番号の小さい畝間の順）。"""
    H, W = w.field.H, w.field.W
    here, there = lane_at(w, pos), lane_at(w, dest)
    if here is not None and here == there:
        return _keyed(w, geometry.field_path(pos, dest, H, w.lane_pitch))
    ins = (dest[1],) if there is None else (0.0, H) if end is None else (end,)
    shut = _taken(w, c) | {home_lane(w, c)}
    free = [geometry.lane_center(k, w.lane_pitch) for k in range(1, round(W / w.lane_pitch))
            if k not in shut and not _cars(w, k, c.k)]
    best: tuple[float, list[Point]] | None = None
    for e in _exits(w, jam, c, pos):
        for d in ins:
            for x in ((pos[0],) if e == d else (0.0, W, *free)):
                pts = _keyed(w, (pos, (pos[0], e), (x, e), (x, d), (dest[0], d), dest))
                n = _length(pos, pts)
                if best is None or n < best[0] - EPS:
                    best = (n, pts)
    assert best is not None
    return best[1]


def tail_m(w: World, c: CartRT, o: CartRT, pos: Coordinate, tail: Coordinate) -> float:
    """組 c が pos から、相手 o の残りの末尾 tail まで行く道のり [m]（末尾の側の端から入る）。"""
    jam = narrow_of(w)
    assert jam is not None
    return _length(pos, route(w, jam, c, pos, tail, behind(w, o)))


# ===== 動く =====
def _shut(w: World, jam: CartJam, c: CartRT, k: int, h: float, y: float) -> bool:
    """端 h から畝間 k の y まで入ろうとする組 c が、入口で待つか: h へ出て来る運搬車がいる・h と y の間に、反対の端へ
    出て行くのでない運搬車がいる。"""
    far = w.field.H if h <= EPS else 0.0
    for g in _cars(w, k, c.k):
        to, yg = _heading(w, jam, g), w.pickers[g.members[0]].pos[1]
        if to == h or (to != far and (yg - h) * (y - yg) > EPS):
            return True
    return False


def _limit(w: World, jam: CartJam, c: CartRT, k: int, y0: float, y: float, gap: float) -> float:
    """畝間 k の中を y0 から y へ進む時に、行ける所まで。間にいる運搬車の gap 手前で止まる（追い越さない）。同じ所から同じ端へ
    出る 2 台は、番号の小さい方が先。"""
    d = 1.0 if y > y0 else -1.0
    go_m = (y - y0) * d
    for g in _cars(w, k, c.k):
        ahead = (w.pickers[g.members[0]].pos[1] - y0) * d
        if (EPS < ahead and (y - y0) * d - ahead > EPS) or (
                abs(ahead) <= EPS and g.k < c.k and _heading(w, jam, g) == y):
            go_m = min(go_m, max(ahead - gap, 0.0))
    return y if go_m == (y - y0) * d else y0 + d * go_m


def _held(jam: CartJam, pid: int, s: float) -> None:
    jam.lane_wait_s += s
    if pid not in jam.held:
        jam.held.add(pid)
        jam.n_lane_waits += 1


def _stale(w: World, jam: CartJam, c: CartRT, way: Way | None, pos: Coordinate, dest: Coordinate) -> bool:
    """道を決め直すか: 行き先が替わった・畝間の外にいる間に、使う端が替わったか、通り抜ける畝間をほかの組が受け持った。"""
    if way is None or way.dest != dest:
        return True
    if lane_at(w, pos) is not None:
        return False
    there, taken = lane_at(w, dest), _taken(w, c)
    return way.door != door(w, jam, c) or any(k is not None and k != there and k in taken for _x, _y, k in way.pts)


def go(w: World, pid: int, dest: Coordinate, speed: float, budget: float) -> tuple[bool, float, float]:
    """narrow の畝間の世界で、組の人 pid を dest へ最大 budget 秒進める。(着いたか, 使った秒, 進んだ道のり)。
    畝間の前と中で待つ秒も、使った秒に入れる。"""
    jam = narrow_of(w)
    assert jam is not None
    p, c = w.pickers[pid], w.carts[w.cart_index[pid]]
    if c.k in jam.leave and all(lane_at(w, w.pickers[q].pos) != jam.leave[c.k][0] for q in c.members):
        del jam.leave[c.k]                       # 組の全員が、離れた畝間から出た
    way = jam.ways.get(pid)
    if way is None or _stale(w, jam, c, way, p.pos, dest):
        mine = door(w, jam, c)
        there = lane_at(w, dest)
        end = mine if there is not None and there == home_lane(w, c) else None
        jam.ways.pop(pid, None)
        way = Way(dest, mine, route(w, jam, c, p.pos, dest, end))
        jam.ways[pid] = way
    left, moved = budget, 0.0
    while way.pts:
        x, y, k = way.pts[0]
        to = y
        if k is not None and y != p.pos[1]:
            if on_line(w, p.pos) and _shut(w, jam, c, k, p.pos[1], y):
                _held(jam, pid, left)
                return False, budget, moved
            to = _limit(w, jam, c, k, p.pos[1], y, w.traffic.rules.pass_gap)
        seg = abs(x - p.pos[0]) + abs(to - p.pos[1])
        if seg > speed * left + EPS:             # この tick では着かない
            f = speed * left / seg
            p.pos = (p.pos[0] + (x - p.pos[0]) * f, p.pos[1] + (to - p.pos[1]) * f)
            jam.held.discard(pid)
            return False, budget, moved + speed * left
        p.pos = (x, to)
        moved += seg
        left = max(0.0, left - seg / speed)
        if to != y:                              # 前の運搬車の後ろで待つ
            _held(jam, pid, left)
            return False, budget, moved
        jam.held.discard(pid)
        way.pts.pop(0)
    del jam.ways[pid]
    p.pos = dest
    return True, budget - left, moved


def passed(w: World, pid: int, old: Coordinate) -> None:
    """よけてもらう畝間（yields）で、押す人 pid が old から今の位置へ動いた時、横を通られた、ほかの組の摘んでいる人・房へ
    歩いている人の手を止める（混雑の本体の、よけて手を止める時間）。"""
    jam, tr = of(w), w.traffic
    if jam is None or not jam.yields:
        return
    p, c = w.pickers[pid], w.carts[w.cart_index[pid]]
    if pid != c.members[0] or p.pos[1] == old[1]:
        return
    k = lane_at(w, p.pos)
    k = lane_at(w, old) if k is None else k
    for q, o in enumerate(w.pickers):
        if k is None or q in c.members or o.phase not in (P.PICKING, P.MOVING) or lane_at(w, o.pos) != k:
            continue
        if (o.pos[1] - old[1]) * (p.pos[1] - o.pos[1]) > 0.0 or o.pos[1] == p.pos[1]:
            tr.hold_s[q] = tr.rules.yield_time
            tr.n_yield[q] += 1


# ===== 拠点 =====
def _before(a: tuple[float, int], b: tuple[float, int]) -> bool:
    """(着いた時刻, 番号) の順。丸めの差（EPS 以内）は、同じ時刻とみなす。"""
    return a[0] < b[0] - EPS or (a[0] <= b[0] + EPS and a[1] < b[1])


def depot_wait(w: World, c: CartRT, left: float, need_s: float) -> float | None:
    """拠点に着いた運搬車 c が、積み替え（need_s 秒）を始めるまでに待つ秒（この tick の残りは left）。この tick に始められ
    なければ None。着いた時刻の順（同じなら番号の順）。この tick に、先に着く運搬車がまだ動いていなければ、待つ。"""
    jam = of(w)
    assert jam is not None
    now = w.tick_end - left
    new = c.k not in jam.arrive
    mine = (jam.arrive.setdefault(c.k, now), c.k)
    ahead = any(_before((t, k), mine) for k, t in jam.arrive.items() if k != c.k)
    for g in w.carts[c.k + 1:]:                  # この tick に、まだ動いていない組
        p = w.pickers[g.members[0]]
        if p.phase is P.SELF_TO_DEPOT and g.k not in jam.arrive:
            way = jam.ways.get(g.members[0])
            d = (_length(p.pos, way.pts) if way is not None and way.dest == w.field.depot
                 else geometry.field_distance(p.pos, w.field.depot, w.field.H, w.lane_pitch))
            ahead = ahead or _before((w.tick_start - p.credit_s + d / g.speed, g.k), mine)
    i = min(range(len(jam.frees)), key=lambda j: jam.frees[j])
    start = max(now, jam.frees[i])
    if ahead or start >= w.tick_end - EPS:
        jam.depot_wait_s += left
        jam.n_depot_waits += new
        return None
    del jam.arrive[c.k]
    jam.frees[i] = start + need_s
    jam.depot_wait_s += start - now
    jam.n_depot_waits += new and start - now > EPS
    return start - now
