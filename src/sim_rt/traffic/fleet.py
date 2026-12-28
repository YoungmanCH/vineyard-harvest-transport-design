"""すれ違いと混雑（cea15。作り直し B）: 台どうしの決まり。

入口の順番と並ぶ所（(l1)〜(l4)）、並ぶ台（(h11)(h14)）、後から来た台が待つ（(h12)）、輪（(h13)）、
待つか回るか（(h15)）。人・箱に対する台の動きは cars.py。
純関数は est/car_wait.py（(h13)(h15)）と est/gates.py（(l3)）。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ...domain import geometry, vehicle
from ...domain.models.field import Coordinate
from ..state import P, R, World
from .core import (EPS, HARD_PERSON, INF, Key, TrafficState, fill_s, judge, key_of, mate, occ,
                   people_in)
from . import decide, use_wait_est
from .est import car_wait, gates
from .base import ends, has_blocks
from .fleet_state import CarHold

Car = tuple[int, float, float]                  # (台の番号, 通路に沿った位置 y, 並ぶと数える中心の差)


# ===== 入口（(l1)〜(l4)） =====
def _fresh(tr: TrafficState, v: tuple[Key, int, int]) -> bool:
    """入口で待つ覚えが、まだ使えるか（待つのをやめた台は、1 tick で順から外れる。(l2)）。"""
    return v[2] >= tr.tick - 1


def _join(tr: TrafficState, rid: int, k: Key) -> tuple[int, int]:
    """台 rid を、通路 k の待つ順に入れる（もういれば、入った tick はそのまま）。返すのは (入った tick, 番号)。"""
    old = tr.waits.get(rid)
    first = old[1] if old is not None and old[0] == k and _fresh(tr, old) else tr.tick
    tr.waits[rid] = (k, first, tr.tick)
    return first, rid


def _others0(tr: TrafficState, rid: int, k: Key) -> bool:
    """tick の頭に、通路 k に、rid でない台がいたか（(l4) は別の台どうしの文なので、自分は数えない）。"""
    return any(q != rid for q in tr.occ0.get(k, ()))


def gate_ok(w: World, tr: TrafficState, rid: int, k: Key) -> bool:
    """すれ違えない世界で、通路 k に今入ってよいか（(l1)(l2)(l4)）: tick の頭にも今も、ほかの台がいず、待つ順の先頭。
    呼ぶたびに、台 rid を、通路 k の入口で待つ順に入れる（入れた台は、cars.py が入った時に外す）。"""
    if not tr.rules.one_lane:
        return True
    mine = _join(tr, rid, k)
    if occ(tr, k) or _others0(tr, rid, k):
        return False
    return all((v[1], q) >= mine for q, v in tr.waits.items() if v[0] == k and _fresh(tr, v))


def gate_clear(w: World, tr: TrafficState, rid: int, k: Key) -> bool:
    """gate_ok と同じ事を、待つ順に入れずに見る（見るだけ）: 通路 k に、ほかの台も、先に待つ台もいないか。"""
    if not tr.rules.one_lane:
        return True
    old = tr.waits.get(rid)
    mine = (old[1] if old is not None and old[0] == k and _fresh(tr, old) else tr.tick, rid)
    return not (occ(tr, k) or _others0(tr, rid, k)) and all(
        (v[1], q) >= mine for q, v in tr.waits.items() if v[0] == k and _fresh(tr, v))


def queue_spot(w: World, tr: TrafficState, rid: int, k: Key, entrance: Coordinate
               ) -> Coordinate | None:
    """(l3) すれ違えない世界で、枕地の上の台 rid が、通路 k の入口 entrance（枕地の上の点）へ向かう時に、
    止まって待つ所。None なら、並ばない（そのまま入口へ進み、入る時に gate_ok で見る）。

    通路に入れない（中に台がいる・先に待つ台がいる）台は、入口の手前（台数 ×〈全長 + 台の間〉以内）まで
    来た時から、待つ順に入り、先の台の後ろ（全長 + 台の間 ずつ。来た枕地の道の上）で止まる。順番は、同じ
    入口（同じ枕地の側）で待つ台の中の、来た順。先頭の台の止まる所は、入口の点。"""
    ru = tr.rules
    r = w.robots[rid]
    if not ru.one_lane or tr.at.get(rid) is not None or abs(r.pos[1] - entrance[1]) > EPS:
        return None
    size = ru.sizes[rid]
    dist = abs(r.pos[0] - entrance[0])
    if not gates.queue_joins(dist, len(w.robots), size.length, ru.pass_gap):
        return None
    old = tr.waits.get(rid)
    waiting = old is not None and old[0] == k and _fresh(tr, old)
    others = [(v[1], q) for q, v in tr.waits.items() if q != rid and v[0] == k and _fresh(tr, v)]
    if not waiting and not others and not occ(tr, k) and not _others0(tr, rid, k):
        return None                                        # 入れる: 並ばない
    mine = _join(tr, rid, k)
    here = [o for o in others if tr.at.get(o[1]) is None
            and abs(w.robots[o[1]].pos[1] - entrance[1]) <= EPS]   # 同じ入口で待つ台
    index = sum(1 for o in here if o < mine)
    x = gates.queue_spot(entrance[0], r.pos[0], index, size.length, ru.pass_gap)
    return (x, entrance[1])


# ===== 並ぶ台（(h11)(h12)(h14)(w7)） =====
def cars_in(w: World, tr: TrafficState, rid: int, k: Key) -> list[Car]:
    """通路 k の中にいる、ほかの台（番号順）。3 つめは、台 rid と並ぶと数える中心の差（(h14): (L₁ + L₂) ÷ 2 + 0.5）。"""
    ru = tr.rules
    mine = ru.sizes[rid].length
    return [(q, w.robots[q].pos[1], (mine + ru.sizes[q].length) / 2.0 + ru.pass_gap)
            for q in occ(tr, k) if q != rid]


def abreast(tr: TrafficState, rid: int, cars: Sequence[Car], cy: float) -> list[int]:
    """(h14) 台 rid の中心が cy にある時に、通路に沿った同じ点で、自分と同時に重なる台。

    台ごとの範囲は、中心 ± (全長 ÷ 2 + 台の間 ÷ 2)（前後に 0.25 m）。自分の範囲の中の点ごとに、その点に
    重なる台の (全幅 + 台の間) を足し、いちばん大きい点の台を返す（前と後ろで別々に重なる 2 台は、同じ点に
    無いので、一緒には数えない）。同じ大きさなら、通路の y の小さい方の点。"""
    ru = tr.rules

    def half(q: int) -> float:
        return ru.sizes[q].length / 2.0 + ru.pass_gap / 2.0
    lo, hi = cy - half(rid), cy + half(rid)
    spans = [(q, max(yq - half(q), lo), min(yq + half(q), hi)) for q, yq, _ in cars]
    spans = [(q, a, b) for q, a, b in spans if a <= b + EPS]
    best: list[int] = []
    for _, at, _ in sorted(spans, key=lambda t: t[1]):
        here = [q for q, a, b in spans if a - EPS <= at <= b + EPS]
        if extra_width(tr, here) > extra_width(tr, best) + EPS:
            best = here
    return sorted(best)


def beside(tr: TrafficState, cars: list[Car], cy: float, ys: list[float], rid: int = 0
           ) -> list[int]:
    """台 rid の中心が cy にある時に、横の組（人・箱の位置 ys）と一緒に幅を取る台。

    (h11) 組の人・箱のどれかが、その台の横の範囲にも入っている台を数える（2 台の横の範囲が、その人・箱の
    所で重なっている）。(h14) 同じ点で自分と重なる台（abreast）は、人・箱を入れない式
    （0.3 + w + Σ + 0.3 ≤ P）で別に見て、収まらない時だけ足す（足すと、組の幅が取れずに、台のために
    止まる）。収まる時は、足さない: 人 P を先に横に入れた台は、P を横に入れていない台が近くにいても、
    待たずに進む（(h12)）。"""
    ru = tr.rules
    shared = [q for q, yq, _ in cars if any(abs(y - yq) <= ru.band(q) + EPS for y in ys)]
    near = abreast(tr, rid, cars, cy)
    if near and not vehicle.passes(ru.sizes[rid].width, None, None, ru.pitch, ru.side, ru.gap,
                                   extra_width(tr, near)):
        return sorted(set(shared) | set(near))
    return shared


def extra_width(tr: TrafficState, qs: Sequence[int]) -> float:
    """(w7) 並ぶ台の分: Σ（全幅 + 台の間）。"""
    ru = tr.rules
    return sum(ru.sizes[q].width + ru.pass_gap for q in qs)


def _members(w: World, tr: TrafficState, k: Key, cy: float, band: float
             ) -> tuple[list[float], list[bool], list[bool]]:
    """通路 k で、中心 cy の横の範囲 band にいる、人・箱みな（見ない相手も入れる）: (位置 y, 人の側, 箱の側)。"""
    ru = tr.rules
    c = geometry.lane_center(k, w.lane_pitch)
    ppl = [w.pickers[pid].pos for pid in people_in(w, tr, k)]
    crs = [g.pos for g in w.ground if key_of(ru, w.lane_pitch, g.pos) == k]
    gp = [p for p in ppl if abs(p[1] - cy) <= band + EPS]
    gc = [p for p in crs if abs(p[1] - cy) <= band + EPS]
    return [p[1] for p in gp + gc], [p[0] > c for p in gp], [p[0] > c for p in gc]


def crowded(w: World, tr: TrafficState, rid: int, k: Key, cy: float) -> list[int]:
    """(h11)(h12) 台 rid の中心が cy に来ると、並ぶ台のために幅が取れなくなる台（無ければ空）。

    1. 自分: 自分の横の人・箱（見ない相手も入れる）のどれかが、ほかの台の横の範囲にも入っている時、
       その台の分を足して、自分の幅が取れない（1 台なら近づいてよい相手・箱でも、先に台がいれば足りない）。
    2. 先にいる台: 自分が並ぶ（その台の横の人・箱のどれかが、自分の横の範囲にも入る）と、その台が、今いる
       所で幅を取れなくなる。
    返すのは、その時に並ぶ台。cars.py は、空でなければ、台のために止まる（後から来た台が、手前で待つ）。"""
    ru = tr.rules
    others = [q for q in occ(tr, k) if q != rid]
    if not others:
        return []
    out: set[int] = set()
    ys, sp, sc = _members(w, tr, k, cy, ru.band(rid))
    lined = [q for q in others
             if any(abs(y - w.robots[q].pos[1]) <= ru.band(q) + EPS for y in ys)]
    if lined and judge(tr, rid, sp, sc, extra_width(tr, lined)) >= HARD_PERSON:
        out.update(lined)
    for q in others:
        yq = w.robots[q].pos[1]
        qy, qp, qc = _members(w, tr, k, yq, ru.band(q))
        if not any(abs(y - cy) <= ru.band(rid) + EPS for y in qy):
            continue
        more = [o for o in others if o != q
                and any(abs(y - w.robots[o].pos[1]) <= ru.band(o) + EPS for y in qy)]
        if judge(tr, q, qp, qc, extra_width(tr, [rid, *more])) >= HARD_PERSON:
            out.add(q)
    return sorted(out)


# ===== ほかの台のために止まった台（(h13)(h15)） =====
def _edges(tr: TrafficState, sp: Sequence[bool], sc: Sequence[bool]
           ) -> tuple[float | None, float | None]:
    """横の組（人の側 sp・箱の側 sc。True = 右）の、外側の端 (左, 右)。人は寄った端。無い側は None。"""
    ru = tr.rules

    def edge(right: bool) -> float | None:
        es = [ru.e_yield for s in sp if s == right] + [ru.e_crate for s in sc if s == right]
        return max(es) if es else None
    return edge(False), edge(True)


def _fill_wait_s(w: World, tr: TrafficState, q: int) -> float | None:
    """(h15) 通路の中で、相手の満杯を待って止まっている台 q の、満杯までの残り + 交換の残り（そうでなければ None）。
    止まっている = 前の tick から、今の相手のために、その所に居る（tick の頭の控え tr.stood。相手に付いて動く間も続く）。
    この tick に頼まれたばかりの台は入らない。相手が、乗り物のために歩けずにいる間は、満杯が来ないので ∞（(h9) ② と
    同じ見方。判断と采配の決め 2026-12-23）。∞ は、台 q が止まっている間だけ: 相手に付いて動いている間は、None。"""
    r = w.robots[q]
    s = mate(r)                                            # cea15 F20: 2 台めの役は、相手なし（止まって満杯を待つ台でない）
    if s is None or r.phase is not R.TO_PICKUP or r.busy_s > EPS or tr.stood.get(q) != (tr.at.get(q), s):
        return None
    if w.pickers[s].phase is P.WAITING:
        return None
    path = tr.path.get(q)
    if path is not None and path.tick == tr.tick and path.k == tr.at[q] and not path.ends_inside:
        return None                                        # この tick に、この通路を出始めた（控えは、次の tick の頭に消える）
    if use_wait_est.is_stuck(tr, s):                       # 歩けない・道を空けている・戻る途中
        return INF if path is None or path.tick < tr.tick - 1 else None   # 動いている間は、止まっている台でない（一覧 90）
    return fill_s(w, tr, s) + tr.rules.exchange_time


def _heading(w: World, tr: TrafficState, q: int, k: Key) -> float:
    """(h15) 通路 k の台 q の、これから進む向き（y の +1・−1。決まっていなければ 0）: 出ると決めた枕地・走ろうとしている
    道（tr.path）・拠点へ戻ると決まっている台（荷役の途中も）は拠点の側。"""
    r = w.robots[q]
    out = decide.leaving(tr, q)
    path = tr.path.get(q)
    if q in tr.back:
        to = tr.back[q][1]
    elif out is not None:
        to = out[1]
    elif path is not None and path.k == k and path.tick >= tr.tick - 1:
        to = path.y_end
    elif r.phase is R.TO_DEPOT:
        to = w.field.depot[1]
    else:
        return 0.0
    return 0.0 if abs(to - r.pos[1]) <= EPS else 1.0 if to > r.pos[1] else -1.0


def _toward_m(w: World, tr: TrafficState, q: int, rid: int, y_me: float, by: Sequence[int]) -> float | None:
    """(h15) 台 q が、待つ台 rid のいる側（y_me）へ走って来る時の、すれ違えるいちばん手前の所（q の横の範囲の
    人・箱と、そこで q と並ぶ〈(h14) の重なり〉、rid を止めているほかの台 by の分も入れて、(w7) の幅が取れる所。通路の中に無ければ、その側の枕地）までの
    道のり。来ないなら None。"""
    k = tr.at.get(q)
    if k is None:
        return None
    ru = tr.rules
    yq = w.robots[q].pos[1]
    e = _heading(w, tr, q, k)
    if e * (y_me - yq) <= EPS:
        return None
    end = ru.height if e > 0.0 else 0.0
    band = ru.band(q)
    others = [(o, w.robots[o].pos[1], (ru.sizes[q].length + ru.sizes[o].length) / 2.0 + ru.pass_gap)
              for o in by if o not in (q, rid) and tr.at.get(o) == k]
    ys = _members(w, tr, k, yq, ru.height)[0]
    for m in sorted({0.0, *(e * (y - yq) + band for y in ys), *(e * (yo - yq) + near for _, yo, near in others)}):
        if -EPS <= m < abs(end - yq) and not ru.one_lane:
            cy = yq + e * (m + 1e-6)
            _at, sp, sc = _members(w, tr, k, cy, band)
            more = extra_width(tr, [q, *(o for o, yo, near in others if abs(yo - cy) <= near + EPS)])
            left, right = _edges(tr, sp, sc)
            if vehicle.passes(ru.sizes[rid].width, left, right, ru.pitch, ru.side, ru.gap, more):
                return m
    return abs(end - yq)


def _meet_m(w: World, tr: TrafficState, rid: int, by: Sequence[int], y_me: float, d: float, reach_m: float) -> float:
    """(h15) 台 rid が、y_me から向き d へ、止められる所まで走る長さ reach_m。止めている台 by が向かって来る時は、その台と
    すれ違える所（_toward_m。枕地なら入口）が行く手に在れば、そこまで（後ろなら、止められる所まで）。"""
    for q in by:
        m = _toward_m(w, tr, q, rid, y_me, by)
        if m is None:
            continue
        ahead = d * (w.robots[q].pos[1] - y_me) - m        # すれ違える所が、行く手に在る時だけ（後ろなら、今までどおり）
        if ahead >= -EPS:
            reach_m = min(reach_m, max(0.0, ahead))
    return reach_m


def _out_m(w: World, tr: TrafficState, q: int, k: Key) -> float:
    """(h15)(l1) すれ違えない世界で、通路 k の中の台 q が、通路を出るまでに走る道のり。出る枕地は、分かっている進む向き
    （_heading と同じ: 後退中・出ると決めた枕地、走ろうとしている道の終わりが枕地ならそこ）の側。道の終わりが通路の
    中なら、まだ中で用をするので、そこまで行ってから拠点の側へ。そのほか（拠点へ戻る・決まっていない）は、拠点の側。"""
    H, yq = tr.rules.height, w.robots[q].pos[1]
    home = 0.0 if w.field.depot[1] <= H / 2.0 else H
    if has_blocks(w) and home not in ends(w, k, yq):       # cea21 F21 (r1): 拠点の側へ出られなければ、出られる側
        home = ends(w, k, yq)[0]
    out, path = decide.leaving(tr, q), tr.path.get(q)
    if q in tr.back:
        return abs(tr.back[q][1] - yq)
    if out is not None:
        return abs(out[1] - yq)
    if path is not None and path.k == k and path.tick >= tr.tick - 1:
        to = path.y_end
        return abs(to - yq) + (0.0 if to <= EPS or to >= H - EPS else abs(home - to))
    return abs(home - yq)


def _leave_s(w: World, tr: TrafficState, q: int, rid: int, y_me: float, by: Sequence[int],
             out_m: float | None = None) -> float:
    """(h15) 台 q が離れるまでの見込み: 荷役の残り + （通路の中で止まっているなら、止まった時に出した
    見込み。満杯を待って止まっている台は、満杯までの残り + 交換〈_fill_wait_s〉。出ると決めた台は、どれでも
    0）+ 横の範囲 × 2 を走る時間（待つ台 rid のいる側 y_me へ走って来る台は、_toward_m を走る時間）。止まった時の見込みは、台のために止まった台は
    car_stopped が控えた値、人・箱のために止まった台は cars.py が tr.wait_est に置いた値（(h9)）。
    out_m を渡すと、最後の項は、通路を出るまで（_out_m）を走る時間。"""
    ru = tr.rules

    def fresh(seen: int) -> bool:
        # 見ている台 rid より番号の小さい台は、この tick にもう動いた: この tick の覚えだけを使う
        return seen == tr.tick or (q > rid and seen == tr.tick - 1)
    h = tr.car_hold.get(q)
    we = tr.wait_est.get(q)
    held = 0.0
    if h is not None and h.in_aisle and fresh(h.seen):
        held = h.est
    elif we is not None and tr.at.get(q) is not None and fresh(we[1]):
        held = we[0]
    else:
        held = _fill_wait_s(w, tr, q) or 0.0
    leaving = q in tr.back or decide.leaving(tr, q) is not None
    busy = max(w.robots[q].busy_s, 0.0)
    return car_wait.leave_time(busy, held, leaving, ru.band(q), ru.speeds[q],
                               _toward_m(w, tr, q, rid, y_me, by) if out_m is None else out_m)


def _lined(w: World, tr: TrafficState, k: Key, ys: Sequence[float], skip: Sequence[int]
           ) -> list[int]:
    """通路 k の中の台のうち、人・箱（位置 ys）のどれかを、横の範囲に入れている台（skip は除く）。"""
    ru = tr.rules
    return [o for o in occ(tr, k) if o not in skip
            and any(abs(y - w.robots[o].pos[1]) <= ru.band(o) + EPS for y in ys)]


def _clear_s(w: World, tr: TrafficState, rid: int, k: Key, cy: float, by: Sequence[int],
             y_me: float) -> float:
    """(h15) 台 rid が、止められた所（中心 cy）へ進めるようになるまでの秒。止めている台 by が、離れる
    見込みの早い順にいなくなるとして、(w7) の式が成り立つ時。見る幅は 2 つで、遅い方:
    自分の横の組（cy の横の人・箱みな。見ない相手も入れる）と、by の台 q のうち、自分が並ぶ事で、今いる
    所の幅が取れなくなる台の横の組（q が離れるか、q の横のほかの台が離れて、自分を入れても収まる時）。
    y_me は、待つ所の y（通路の中なら今の所、入る前なら入口）。"""
    ru = tr.rules
    width = ru.sizes[rid].width
    _ys, sp, sc = _members(w, tr, k, cy, ru.band(rid))
    left, right = _edges(tr, sp, sc)
    mine = [(_leave_s(w, tr, q, rid, y_me, by), ru.sizes[q].width) for q in by]
    t = car_wait.clear_time(width, mine, left, right, ru.pitch, ru.side, ru.gap, ru.pass_gap)
    for q in by:
        qy, qp, qc = _members(w, tr, k, w.robots[q].pos[1], ru.band(q))
        if not any(abs(y - cy) <= ru.band(rid) + EPS for y in qy):
            continue
        ql, qr = _edges(tr, qp, qc)
        rest = [(_leave_s(w, tr, o, rid, y_me, by), ru.sizes[o].width)
                for o in _lined(w, tr, k, qy, (q, rid))]
        rest.append((INF, width))
        tq = car_wait.clear_time(ru.sizes[q].width, rest, ql, qr, ru.pitch, ru.side, ru.gap,
                                 ru.pass_gap)
        t = max(t, min(_leave_s(w, tr, q, rid, y_me, by), tq))
    return t


def car_stopped(w: World, tr: TrafficState, rid: int, k: Key, cy: float, by: Sequence[int]) -> None:
    """台 rid が、この tick に、通路 k の中心 cy へ進めず、台 by のために止まった事を控える（(h13) の止まり
    始めた tick と、止めている台。(h15) の、止まった時に出した見込み。止まり続ける間は、その値のまま）。"""
    old = tr.car_hold.get(rid)
    going = old is not None and old.seen >= tr.tick - 1
    since = old.since if old is not None and going else tr.tick
    others = tuple(q for q in by if q != rid)
    est = old.est if old is not None and going else _clear_s(w, tr, rid, k, cy, others, w.robots[rid].pos[1])
    back_tick = old.back_tick if old is not None else -1
    inside = tr.at.get(rid) is not None
    tr.car_hold[rid] = CarHold(since, tr.tick, others, inside, k, cy, est, back_tick)


def _still_by(w: World, tr: TrafficState, rid: int, k: Key, cy: float, by: Sequence[int]
              ) -> tuple[int, ...]:
    """(h13)(h15) 台 rid を中心 cy で止めた台 by のうち、今の位置でも、まだ止めている台。止めた時（cars._sweep）と
    同じ見方: 台どうしの並びと人・箱との並び（beside・crowded）。止めた後に離れた台は、待つ相手に入れない。"""
    ys, sp, sc = _members(w, tr, k, cy, tr.rules.band(rid))
    now = set(crowded(w, tr, rid, k, cy))
    qs = beside(tr, cars_in(w, tr, rid, k), cy, ys, rid)
    if qs and judge(tr, rid, sp, sc, extra_width(tr, qs)) >= HARD_PERSON:
        now.update(qs)
    return tuple(q for q in by if q in now)


def _stoppers(tr: TrafficState, pid: int) -> list[int]:
    """cea15 F30: 人 pid を、この tick に歩けなくしている台。人は台より先に動くので、この tick の覚えだけを見る。"""
    return [q for book in (tr.blocked_by, tr.back_by) if pid in book and book[pid][0] == tr.tick for q in book[pid][1]]


def _starves(w: World, tr: TrafficState, rid: int, still: Sequence[int]) -> bool:
    """cea15 F30 (h13): 人を通した輪か。台 rid が（ほかの台を通してでも）どくのを待っている台 o が、相手の満杯を待って止まって
    いて、その相手が、台 rid のために歩けない（満杯が来ない → o がどかない → rid もどかない）。still は、今も rid を止めている台。
    後退の途中の台・枕地へ出ると決めた台は、いなくなるので、たどらない。"""
    seen: set[int] = {rid}
    todo = list(still)
    while todo:
        o = todo.pop()
        if o in seen or o in tr.back or decide.leaving(tr, o) is not None:
            continue
        seen.add(o)
        h = tr.car_hold.get(o)
        if h is not None and h.in_aisle and (h.seen == tr.tick or (o > rid and h.seen == tr.tick - 1)):   # rid より小さい番号の台は、もう動いた
            todo += h.by
        elif _fill_wait_s(w, tr, o) == INF:
            by = _stoppers(tr, mate(w.robots[o]))
            if rid in by:
                return True
            todo += by                                     # 相手を止めている、ほかの台へも進む
        else:                                              # (7) 人のために止まっている台: その人がみな、台のせいで歩けない時
            at, who = tr.held_by.get(o, (-9, ()))
            by_all = [_stoppers(tr, p) for p in who]
            if (at == tr.tick or (o > rid and at == tr.tick - 1)) and by_all and all(by_all):
                if any(rid in by for by in by_all):
                    return True
                todo += [q for by in by_all for q in by]
    return False


def locked(w: World, tr: TrafficState, rid: int) -> bool:
    """cea15 F30 (6): 相手の満杯を待って止まっている台 rid の相手を止めている台が、人を通して rid を待っているか
    （rid かその台が出るまで、満杯は来ない）。"""
    if _fill_wait_s(w, tr, rid) != INF:
        return False
    return _starves(w, tr, rid, [q for q in _stoppers(tr, mate(w.robots[rid])) if q != rid])


def pinned(w: World, tr: TrafficState, rid: int) -> bool:
    """cea15 F32: 相手の満杯を待って止まっている台 rid の相手が、rid（か、人を通して rid を待つ台）のために歩けず、近くの台が
    どれも、rid がどくまで動けないか。人が通れるかは近くの台の幅も足して見る（(h11)）ので、台が集まると、この形になる。
    近くの台から、それを止めている台を最後までたどり、いま動ける台が 1 台でもいれば、待つ（出ると決めた・後退中の台も、
    いま止められていれば、動けない台と見る）。"""
    if _fill_wait_s(w, tr, rid) != INF:
        return False
    by = _stoppers(tr, mate(w.robots[rid]))
    if rid not in by and not locked(w, tr, rid):
        return False
    y, k, ru = w.robots[rid].pos[1], tr.at[rid], tr.rules
    near = [q for q, kq in tr.at.items()
            if q != rid and kq == k and abs(w.robots[q].pos[1] - y) <= ru.band(rid) + ru.band(q) + EPS]
    seen, todo = {rid}, near + by
    while todo:
        o = todo.pop()
        if o in seen:
            continue
        seen.add(o)
        held = tr.car_hold.get(o)
        at, who = tr.held_by.get(o, (-9, ()))
        old = tr.tick - (o > rid)                          # rid より小さい番号の台は、この tick にもう動いた（_starves と同じ）
        if held is not None and held.in_aisle and held.seen >= old:
            by = list(held.by)
        elif _fill_wait_s(w, tr, o) == INF:
            by = _stoppers(tr, mate(w.robots[o]))
        elif at >= old and who and all(_stoppers(tr, p) for p in who):
            by = [q for p in who for q in _stoppers(tr, p)]
        else:
            return False                                   # いま動ける台
        if not by:
            return False
        todo += by
    return bool(near)


def retreat(w: World, tr: TrafficState, rid: int, heading_up: bool | None, extra_s: float = INF,
            clear_now: bool = False, now: tuple[float, Sequence[int]] | None = None
            ) -> float | None:
    """(h13)(h15) ほかの台のために通路の中で止まった台 rid が、進む向きと反対の枕地へ出るか。
    返すのは、出る枕地の y（出ないなら None）。行き先を決めた後に、毎 tick 呼ぶ。

    止めた台は、今の位置でもまだ止めている台だけを見る。now は、この tick の 1 歩を止める所の中心と台（cars._ring が
    _sweep で見る。渡さなければ、前の tick に止めた台を _still_by で見直す。輪の、ほかの台を止めた台も _still_by）。1 台も
    残らなければ、出ない。輪（止めている台を、台のために止まっている台だけたどって、自分に戻る）: 後退の途中でない台のうち、
    いちばん後から止まった台（同じ tick なら番号の大きい台）が出る。同じ tick に、輪のほかの台が先に
    出ると決めていれば、待つ。輪でない: 止めている台が離れるまでの見込みが、回る時に余分にかかる時間
    extra_s（cars.py が (h5) の見込みで出す。渡さなければ ∞ = 待つ）より長ければ出る。出ると決めたら、
    枕地へ出るまで替えない。ただし、元の道が今の位置で通れるようになった時（clear_now。cars.py が見る）は、
    後退をやめる。後退の途中の台は、新しく後退を始めない。
    heading_up は、今の道が y の大きい方へ進むか（道が無ければ None）。"""
    k = tr.at.get(rid)
    b = tr.back.get(rid)
    if b is not None:
        if k != b[0] or clear_now:
            del tr.back[rid]
            return None
        return b[1]
    mine = tr.car_hold.get(rid)
    if (k is None or heading_up is None or mine is None or mine.seen != tr.tick - 1
            or not mine.in_aisle):
        return None
    cy, still = now or (mine.cy, _still_by(w, tr, rid, k, mine.cy, mine.by))
    if not still:                                          # 待つ相手の台が、もういない・もう止めていない
        return None
    holds = {q: car_wait.Hold(h.since, h.seen, h.by, h.in_aisle, q in tr.back)
             for q, h in tr.car_hold.items()}
    live = car_wait.live_holds(rid, tr.tick, holds)
    live[rid] = holds[rid]                                 # 自分は、まだ動いていない（前の tick の覚え）
    ring = car_wait.find_ring(rid, {q: still if q == rid else _still_by(
        w, tr, q, tr.car_hold[q].k, tr.car_hold[q].cy, h.by) for q, h in live.items()})
    decided = [q for q in ring if tr.car_hold[q].back_tick == tr.tick]
    out_of = {q for q in ring if q in tr.back} | _no_exit(w, tr, ring)   # cea21 F21 (r9): 反対の枕地へ出られない台も外す
    i_yield = bool(ring) and car_wait.yields_now(
        rid, ring, {q: live[q].since for q in ring}, out_of, decided)
    if not ring and _starves(w, tr, rid, still) and not _no_exit(w, tr, (rid,)):   # cea15 F30: 人を通した輪は、rid が出る
        ring, i_yield = (rid,), True
    # 横の範囲の始まりまで走る時間を引く（car_wait_s と同じ測り方）
    clear_s = car_wait.late_on_arrival(_clear_s(w, tr, rid, k, cy, still, w.robots[rid].pos[1]),
                                       _meet_m(w, tr, rid, still, w.robots[rid].pos[1], 1.0 if heading_up else -1.0,
                                               abs(cy - w.robots[rid].pos[1])), tr.rules.speeds[rid])
    if car_wait.blocked_action(False, bool(ring), i_yield, clear_s, extra_s) == "wait":
        return None
    tr.back[rid] = (k, 0.0 if heading_up else tr.rules.height)
    tr.car_hold[rid] = replace(mine, back_tick=tr.tick)
    tr.plan.pop(rid, None)
    return tr.back[rid][1]


def _no_exit(w: World, tr: TrafficState, ring: Sequence[int]) -> set[int]:
    """cea21 F21 (r9): 輪の台のうち、進む向きと反対の枕地へ、台の点を越えずに出られない台（行き止まりの中で口へ
    向かう台）。進む向きは、止まった所の覚え（car_hold の cy = 進めなかった中心の y）と今の y で見る（輪の台はみな、
    この tick の前の tick に止まった覚えを持つ。live_holds）。輪のどの台から見ても同じ並びになる。点が無ければ
    空集合（今と同じ）。"""
    if not has_blocks(w):
        return set()
    out: set[int] = set()
    for q in ring:
        k, h = tr.at.get(q), tr.car_hold.get(q)
        if k is None or h is None:
            continue
        y = w.robots[q].pos[1]
        back = 0.0 if h.cy > y else tr.rules.height        # 上る台は手前（0）へ、下る台は奥（H）へ下がる
        if back not in ends(w, k, y):
            out.add(q)
    return out


def car_wait_s(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
               lead_m: float = 0.0, cross: bool = False) -> float:
    """(h15) 通路に入る前: 通路 k を y0 から y1 へ進む道で、ほかの台のために通れない初めの所に、着く時にも
    まだ通れない見込み [s]（通れるようになるまでの見込み − その所の横の範囲の始まり〈機体の中心が
    入る所。刻みで手前に止まる所ではない〉まで走る時間。負なら 0。retreat も同じ測り方）。lead_m は、
    今の位置から y0（入口）までに走る道のり [m]。cars.py が、(h5)(h8) の道の
    見込みに入れる（枕地から入る通路では、台が失う時間との大きい方）。
    すれ違えない世界の枕地から入る道は、中の台が走る範囲の外にいても入れない（(l1)）: 中の台がみな通路を出るまで −
    入口に着くまで走る時間（負なら 0）。cross（端から端まで渡る足。(h8) の「1 回通り抜ける時間」を呼ぶ側が足す）は除く。"""
    ru = tr.rules
    d = 1.0 if y1 >= y0 else -1.0
    band, width = ru.band(rid), ru.sizes[rid].width
    cars = cars_in(w, tr, rid, k)
    if ru.one_lane and cars and not cross and (y0 <= EPS or y0 >= ru.height - EPS):
        by_all = [q for q, _yq, _near in cars]
        gone = max(_leave_s(w, tr, q, rid, y0, by_all, _out_m(w, tr, q, k)) for q in by_all)
        return car_wait.late_on_arrival(gone, lead_m, ru.speeds[rid])
    marks: set[float] = set()
    for q, yq, reach in cars:
        marks.add(yq - d * reach)
        marks.update(y - d * band for y in _members(w, tr, k, yq, ru.band(q))[0])
    lo, hi = min(y0, y1), max(y0, y1)
    stops = {min(max(m, lo), hi) for m in marks if d * (m - y1) <= EPS}
    for cy in sorted(stops, key=lambda c: d * c):
        at = cy + d * 1e-6
        near = abreast(tr, rid, cars, at)
        by: set[int] = set(crowded(w, tr, rid, k, at))
        if near and not vehicle.passes(width, None, None, ru.pitch, ru.side, ru.gap,
                                       extra_width(tr, near)):
            by.update(near)
        if by:
            reach_m = lead_m + _meet_m(w, tr, rid, sorted(by), y0, d, abs(cy - y0))   # 通れない所の、横の範囲の始まりまで
            return car_wait.late_on_arrival(_clear_s(w, tr, rid, k, at, sorted(by), y0), reach_m,
                                            ru.speeds[rid])
    return 0.0


__all__ = ["Car", "abreast", "beside", "car_stopped", "car_wait_s", "cars_in", "crowded",
           "extra_width", "gate_ok", "queue_spot", "retreat"]
