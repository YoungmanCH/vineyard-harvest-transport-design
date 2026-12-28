"""すれ違いと混雑（cea15。作り直し B）: 道の候補（(h5)）。持つ人 2e。

ways(w, tr, rid, job) が、今の位置から行き先までの道の候補を、平らに並べる: 折れ線（まっすぐ・どちらの枕地へ
出るか × どちらの枕地から入るか × 渡る通路）ごとに、通れない組のある通路の足を「待つ」「道を空けてもらう」に
開いた物。候補ごとの見込み = 道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み（est/way_cost.way_cost）。
ここでは比べない・覚えない。選ぶのは decide.decide（est/pick.pick）の 1 か所。way() が、候補を渡して、選ばれた
道を返す。cars._go が way() のとおりに進む。
足 1 本の「待つ」「道を空けてもらう」の秒は loss.leg。枝の項（今の式のまま載せる）: ほかの台を待つ見込み
fleet.car_wait_s（(h15)）・すれ違えない台が今いる通路 _busy_s（(h8)）・戻る時間 use_gates.entry_return_s（(h7)）。
"""
from __future__ import annotations

import copy

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

from ...domain import geometry
from ...domain.models.field import Coordinate
from ..state import World
from . import decide, fleet, loss, use_gates
from .base import Job, _clip, _end, _xc, cut, ends, free, has_blocks
from .core import EPS, INF, Key, TrafficState, key_of, mate, occ
from .est import way_cost
from .est.pick import Cand
from .loss import NO_SKIP

SLOT = "way"


@dataclass(frozen=True)
class Opt:
    """道の候補 1 つ。cand は、選ぶ所へ渡す物（key = (行き先の印, 残りの通路の足の並び, 頼む通路)）。
    line は行き先までの折れ線、pts は、この tick に進む折れ線（入口で待つ時は、入口の点で切った物）。
    hold は、入口で待つ訳（待たなければ None）。asks は、次に通る時に、道を空けてもらう通路。
    ahead_s は、失う時間（人の分は重みをかける）のうち、今いる通路の残りの分を除いた物（(h15) の、今の道の見込み）。
    car_s は、台が失う時間（着くまでの見込みは、道のり ÷ 速さ + これ。(h10) ④）。"""
    cand: Cand
    line: tuple[Coordinate, ...]
    pts: tuple[Coordinate, ...]
    hold: str | None = None
    asks: frozenset[Key] = frozenset()
    ahead_s: float = 0.0
    car_s: float = 0.0


def _busy_s(tr: TrafficState, rid: int, k: Key) -> float:
    """枝 (h8): すれ違えない台（自分のほか）が今いる通路なら、1 回通り抜ける時間（畝の長さ ÷ 速さ）。"""
    ru = tr.rules
    if ru.one_lane and any(q != rid for q in occ(tr, k)):
        return ru.height / ru.speeds[rid]
    return 0.0


def _length(pts: list[Coordinate]) -> float:
    return sum(geometry.distance(a, b) for a, b in zip(pts, pts[1:]))


def _clean(pts: list[Coordinate]) -> list[Coordinate]:
    return [q for i, q in enumerate(pts) if i == 0 or geometry.distance(q, pts[i - 1]) > EPS]


def _cross_keys(w: World, tr: TrafficState, skip: set[Key | None]) -> list[Key]:
    """渡る通路の候補（圃場の幅の中の通路。skip を除く。cea21 F21: 台の点のある通路は渡らない）。"""
    n = int(round(w.field.W / tr.rules.pitch))
    return [k for k in range(0, n + 1)
            if k not in skip and -EPS <= _xc(w, k) <= w.field.W + EPS and free(w, k)]


def _dest(tr: TrafficState, job: Job, d: float) -> Coordinate:
    """行き先の点。人・箱のそばへ寄る行き先（job.near）は、進む向き d の手前で止まる。"""
    if job.near is None:
        return job.D
    ty, gap = job.near
    return (job.D[0], _clip(tr, ty - d * gap))


def rest_end(w: World, tr: TrafficState, job: Job, k: Key, y: float, back: float) -> float:
    """(h13) 後退の途中の台（通路 k の y。枕地 back へ戻っている）の、元の道の、この通路での終わりの y:
    行き先がこの通路なら、行き先。でなければ、back と反対の端。"""
    if _kd(w, tr, job) != k:
        return tr.rules.height - back
    ty = job.D[1] if job.near is None else job.near[0]
    return _dest(tr, job, 1.0 if y <= ty else -1.0)[1]


def _kd(w: World, tr: TrafficState, job: Job) -> Key | None:
    """行き先の通路（枕地が行き先なら None）。寄る行き先は、寄る相手のいる通路（止まる所が枕地の上でも）。"""
    if job.near is not None:
        return key_of(tr.rules, w.lane_pitch, (job.D[0], job.near[0]))
    return key_of(tr.rules, w.lane_pitch, job.D)


def _mark(w: World, tr: TrafficState, rid: int, job: Job) -> tuple:
    """行き先の印。変わったら、道の覚えを消す。入る枕地（job.e_in）は入れない: 通路へ入ると無くなるので、入れると、
    「頼んだら、選び直さない」の覚えが、入った次の tick に消える（入口が替わった時は、足の並びが合わずに消える）。"""
    r = w.robots[rid]
    return (r.phase, mate(r), r.target.cid if r.target is not None else None,
            _kd(w, tr, job))


def _lines(w: World, tr: TrafficState, rid: int, job: Job) -> list[list[Coordinate]]:
    """今の位置から行き先までの折れ線の候補（(h5)）。短い順（同じなら、渡る通路が今いる所に近い順・番号の若い順）。
    初めの物が、土台の道。"""
    ru = tr.rules
    H = ru.height
    pos = w.robots[rid].pos
    ka, kd = tr.at.get(rid), _kd(w, tr, job)
    if kd is None:
        tails = [([job.D], _end(tr, job.D[1]))]            # (入口からの折れ線, 入る側の枕地)
    else:
        xd = _xc(w, kd)
        ends_ = (job.e_in,) if job.e_in is not None else (0.0, H)
        if has_blocks(w):                                  # cea21 F21 (r1): 行き先へ届く枕地からだけ入る
            dy = job.D[1] if job.near is None else job.near[0]
            ends_ = tuple(e for e in ends_ if e in ends(w, kd, dy))
        tails = [([(xd, e), _dest(tr, job, 1.0 if e <= EPS else -1.0)], e) for e in ends_]

    def tail_from(tail: list[Coordinate], need: float, px: float) -> list[Coordinate]:
        """止まる距離は、道に沿って測る: 寄る相手が入口のそばで、止まる所が枕地の上になる時は、入口の手前
        （枕地の上。来た側）で止まる。"""
        if job.near is None or kd is None:
            return tail
        over = job.near[1] - abs(job.near[0] - need)       # 入口を越えて、枕地の上に残る分
        if over <= EPS or abs(tail[0][0] - px) <= EPS:
            return tail
        side = 1.0 if tail[0][0] >= px else -1.0
        return [(tail[0][0] - side * min(over, abs(tail[0][0] - px)), need)]
    out: list[tuple[tuple, list[Coordinate]]] = []

    def add(pts: list[Coordinate], c: Key | None, x: float) -> None:
        pts = _clean(pts)
        near = (0.0, -1) if c is None else (abs(_xc(w, c) - x), c)
        out.append(((round(_length(pts), 6), *near, len(out)), pts))

    if ka is not None and ka == kd:                        # 同じ通路の中: まっすぐ
        ty = job.D[1] if job.near is None else job.near[0]
        if not cut(w, ka, pos[1], ty):                     # cea21 F21 (r1): 点を越えるまっすぐの道は出さない
            add([pos, _dest(tr, job, 1.0 if pos[1] <= ty else -1.0)], None, pos[0])
            if job.early or job.straight:                  # 満杯を待つ所へは、通路の中を寄るだけ（出る候補は early が渡す）。
                return [out[0][1]]                         # 引き返して渡す台も、まっすぐ戻る道だけ（(h10)。一覧 91）
    if ka is None:
        heads = [([pos], _end(tr, pos[1]), pos[0])]        # (枕地へ出るまで, 出た枕地, その x)
    else:
        heads = [([pos, (_xc(w, ka), e)], e, _xc(w, ka)) for e in ends(w, ka, pos[1])]   # cea21 F21 (r1): 出られる端だけ
    for head, h, x in heads:
        for tail, need in tails:
            if abs(h - need) <= EPS:
                if ka is None or ka != kd:                 # 出た所から入り直す道は、まっすぐの道と同じ
                    add([*head, *tail_from(tail, need, head[-1][0])], None, x)
                continue
            for c in _cross_keys(w, tr, {ka, kd} | set(job.avoid)):   # cea15 F20: その人の通路は渡らない
                cx = _xc(w, c)
                add([*head, (cx, h), (cx, need), *tail_from(tail, need, cx)], c, x)
    lines = [pts for _, pts in sorted(out, key=lambda q: q[0])]
    if w.haul is not None:                                 # cea14 §2.5 の 7: 越えられない人を越えずに回る間は、越える道を外す
        from .. import haul
        lines = haul.keep_ways(w, rid, lines)
    return lines


def _used(w: World, tr: TrafficState, rid: int) -> set[Key | None]:
    """人・箱・ほかの台のいる通路。"""
    ru, lp = tr.rules, w.lane_pitch
    used = {key_of(ru, lp, p.pos) for p in w.pickers}
    used |= {key_of(ru, lp, g.pos) for g in w.ground}
    used |= {q for r, q in tr.at.items() if q is not None and r != rid}
    return used


def _names(tr: TrafficState, w: World, pts: list[Coordinate], kd: Key | None) -> tuple:
    """折れ線の、通路の足の名前の並び（ways の中の名前と同じ決まり）。"""
    out = []
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        if abs(a[0] - b[0]) > EPS or geometry.distance(a, b) <= EPS:
            continue
        k = key_of(tr.rules, w.lane_pitch, (a[0], (a[1] + b[1]) / 2.0))
        if k is None:
            continue
        last = i == len(pts) - 2 and kd is not None
        out.append((k, ("in", 1.0 if b[1] >= a[1] else -1.0) if last else b[1]))
    return tuple(out)


def ways(w: World, tr: TrafficState, rid: int, job: Job, ghost: loss.Ghost | None = None,
         only: Callable[[list[Coordinate]], bool] | None = None) -> list[Opt]:
    """道の候補（(h5)）。折れ線ごとに、通れない組のある通路の足を、待つ・道を空けてもらうに開く。
    土台の道（いちばん短い折れ線）の候補は base。比べない。only を渡すと、それが真の折れ線だけを
    並べる（(h15) の余分。満杯を待つ台も、通路から出る道を並べる）。"""
    ru = tr.rules
    r = w.robots[rid]
    v, H = ru.speeds[rid], ru.height
    here = tr.at.get(rid)
    kd = _kd(w, tr, job)
    skip = frozenset({mate(r)}) if mate(r) is not None and not job.ask_target else NO_SKIP
    mark = _mark(w, tr, rid, job)
    used = _used(w, tr, rid)
    seen: dict[tuple, loss.Leg] = {}
    groups: dict[tuple, tuple] = {}                        # 同じ足の組の見方は、1 度だけ（速さだけ）
    out: list[Opt] = []
    # 速さだけ（答えは同じ）: 道のり ÷ 速さ が、もう並べた候補のいちばん小さい見込みより大きい折れ線は、選ばれない
    # （見込み ≥ 道のり ÷ 速さ）ので、足の見込みを出さずに飛ばす。続けると決めた物（頼んだ・渡る通路）が有る時は、
    # 飛ばさない。今やっている物の覚えが付け替わる先（足の並びが、覚えの並びの後ろの部分）の折れ線も、飛ばさない。
    prune = (ghost is None and decide.committed(tr, rid, SLOT) is None
             and decide.committed(tr, rid, CROSS) is None)
    cur = decide.current(tr, rid, SLOT)
    tail = cur[1] if isinstance(cur, tuple) and len(cur) == 3 and cur[0] == mark else None
    bound = INF
    lines = _lines(w, tr, rid, job if only is None else replace(job, early=False))
    if only is not None:
        lines = [p for p in lines if only(p)]
    for n, pts in enumerate(lines):
        if prune and n > 0 and bound != INF and _length(pts) / v > bound + 1e-3:
            if tail is None:
                continue
            nm = _names(tr, w, pts, kd)
            if not (len(nm) <= len(tail) and tail[len(tail) - len(nm):] == nm):
                continue
        legs: list[tuple] = []                             # (足の始まりの番号, 通路, 足の名前, 選び方の並び)
        lead = 0.0
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            seg = geometry.distance(a, b)
            k = key_of(ru, w.lane_pitch, (a[0], (a[1] + b[1]) / 2.0)) if abs(a[0] - b[0]) <= EPS else None
            if k is not None and seg > EPS:
                last = i == len(pts) - 2 and kd is not None
                name = (k, ("in", 1.0 if b[1] >= a[1] else -1.0) if last else b[1])
                other = busy = 0.0
                L = loss.Leg(False, 0.0, 0.0, 0.0)
                if k in used or ghost is not None:
                    if k != here or i > 0:                 # 枝 (h15): ほかの台のために待つ見込み
                        other = fleet.car_wait_s(w, tr, rid, k, a[1], b[1], lead, cross=abs(seg - H) <= EPS)
                    if abs(seg - H) <= EPS:
                        busy = _busy_s(tr, rid, k)
                    at = (k, round(a[1], 9), round(b[1], 9), round(lead, 9))
                    if at not in seen:
                        seen[at] = loss.leg(w, tr, rid, k, a[1], b[1], skip, job.ask_target, lead,
                                            ghost, groups)
                    L = seen[at]
                hows = [(False, (max(L.wait_s, other) if L.blocked else other) + busy, 0.0)]
                if L.blocked and job.ask and L.delay_s != INF:
                    hows.append((True, max(L.delay_s, other) + busy, L.person_s))
                    if job.must_ask:                       # 通り方は、もう選んである: 「待つ」を並べない
                        del hows[0]
                legs.append((i, k, name, hows, L.blocked and L.wait_s > EPS, "crate" if L.crate else "person"))
            lead += seg
        length = lead
        back = 0.0
        if kd is not None and len(pts) > 1 and abs(pts[-1][1] - pts[-2][1]) > EPS:   # 枝 (h7): 戻る時間
            came = 0.0 if pts[-1][1] > pts[-2][1] else H                   # 入った側（今の足の後ろの枕地）
            back = use_gates.entry_return_s(w, tr, rid, pts[-1][1], came)
        names = tuple(g[2] for g in legs)
        for pickd in product(*[g[3] for g in legs]):
            asked = frozenset(g[2] for g, h in zip(legs, pickd) if h[0])   # 頼む足（名前）
            first: dict[Key, bool] = {}
            for g, h in zip(legs, pickd):                  # 通路ごとに、初めに通る足で頼むか
                first.setdefault(g[1], h[0])
            asks = frozenset(k for k, yes in first.items() if yes)
            car = sum(h[1] for h in pickd)
            person = sum(h[2] for h in pickd)
            ahead = sum(h[1] + h[2] * ru.weight for g, h in zip(legs, pickd)
                        if g[0] > 0 or g[1] != here)
            cost = way_cost.way_cost(length, v, car, person, ru.weight, back)
            bound = min(bound, cost)
            kind = way_cost.ASK if asked else (way_cost.WAIT if n == 0 else way_cost.DETOUR)
            cand = Cand((mark, names, asked), kind, cost, car + person * ru.weight, n == 0)
            cut, hold = pts, None
            for i, k, _, _, late, why in legs:             # 入口で待つ: 初めに入る通路で「待つ」。組の横の範囲の始まりへ
                if k != here:                              #   着く頃には通れる見込み（待つ秒 0）なら、待たずに入る
                    if late and k not in asks:
                        cut, hold = pts[:i + 1], why
                    break
            out.append(Opt(cand, tuple(pts), tuple(cut), hold, asks, ahead, car))
    return out


def _carry(tr: TrafficState, rid: int, cands: list[Cand]) -> None:
    """台が進む・人がどく、で名前の変わった候補へ、覚え（今やっている物・続けると決めた物）を付け替える。
    選びは変えない: 印が同じで、足の並びが、覚えの並びの後ろの部分（通り終えた足が落ちた物）の候補のうち、
    いちばん長い物。頼む通路は、覚えの物から、もう頼む所の無い通路を除く。無ければ、覚えを消す。"""
    keys = {c.key for c in cands}

    def f(old):
        if old in keys:
            return old
        if not (isinstance(old, tuple) and len(old) == 3):
            return None
        mark, legs, asks = old
        best = None
        for c in cands:
            m, l, _ = c.key
            if m == mark and len(l) <= len(legs) and legs[len(legs) - len(l):] == l:
                if best is None or len(l) > len(best):
                    best = l
        if best is None:
            return None
        can = frozenset().union(*[c.key[2] for c in cands if c.key[0] == mark and c.key[1] == best])
        return (mark, best, asks & can)

    decide.rekey(tr, rid, SLOT, f)
    keep = decide.committed(tr, rid, SLOT)
    if keep is not None and not keep[2]:                   # 頼む所を通り終えた: 続ける決めを解く
        decide.release(tr, rid, SLOT)
        keep = None
    cur = decide.current(tr, rid, SLOT)
    if keep is None and isinstance(cur, tuple):            # (h5) 同じ時間の時: 同じ道なら、通り方が替わっても、今の道
        same = [c for c in cands if c.key[:2] == cur[:2]]
        if same:
            key = min(same, key=lambda c: (round(c.cost_s, 6), c.key != cur)).key
            decide.rekey(tr, rid, SLOT, lambda _old: key)


CROSS = "cross"


def _held_cross(tr: TrafficState, rid: int, opts: list[Opt]) -> list[Opt]:
    """枝 (h8): 行き先が同じ間は、選んだ渡る通路が、通れて空いている間は変えない。前に選んだ渡る足を通る候補
    だけを、選ぶ所へ渡す（その足を通る候補が無い・みな ∞・すれ違えない台が今その中にいる時は、覚えを消して、
    全部を渡す）。変えないのは「どの通路を渡るか」だけ: どの通路も渡らない候補は、渡り始める前は、外さない
    （渡るか渡らないかは、(h5) で毎 tick 比べる）。渡っている途中（その通路の中）は、渡り終えるまで替えない。
    覚えは decide の slot "cross"（(印, 通路, 向かう枕地)）。"""
    held = decide.committed(tr, rid, CROSS)
    if held is None:
        return opts
    mark, k, e = held                                      # type: ignore[misc]
    here = tr.at.get(rid)
    H = tr.rules.height

    def crosses(o: Opt) -> bool:                           # ほかの通路を、端から端まで渡る足を持つか
        return any(abs(a[0] - b[0]) <= EPS and abs(abs(a[1] - b[1]) - H) <= EPS
                   for a, b in zip(o.line, o.line[1:]))

    keep = [o for o in opts if o.cand.key[0] == mark and (k, e) in o.cand.key[1]]
    busy = tr.rules.one_lane and any(q != rid for q in occ(tr, k))
    if not keep or busy or all(o.cand.cost_s == INF for o in keep):
        decide.forget(tr, rid, CROSS)
        return opts
    if here != k:                                          # 渡り始める前: 渡らない道とは、(h5) で比べる
        keep = [o for o in opts if o in keep or not crosses(o)]
    return keep                                            # 枝の先


def _hold_cross(w: World, tr: TrafficState, rid: int, opt: Opt) -> None:
    """枝 (h8): 選んだ道が、ほかの通路を端から端まで渡るなら、その足を覚える。"""
    if decide.committed(tr, rid, CROSS) is not None:
        return
    H = tr.rules.height
    for a, b in zip(opt.line, opt.line[1:]):
        if abs(a[0] - b[0]) <= EPS and abs(abs(a[1] - b[1]) - H) <= EPS:
            k = key_of(tr.rules, w.lane_pitch, (a[0], H / 2.0))
            decide.commit(tr, rid, CROSS, (opt.cand.key[0], k, b[1]))
            return


def way(w: World, tr: TrafficState, rid: int, job: Job, dry: bool = False,
        ghost: loss.Ghost | None = None, opts: list[Opt] | None = None) -> Opt:
    """行き先 job への道を、選ぶ所（decide）で選んで返す。dry は、見込みを出すだけ（覚えを書き換えない）。
    opts は、同じ tick・同じ台・同じ job で、もう並べた候補（ways の返り値。同じ候補を 2 度作らないため）。"""
    if opts is None:
        opts = ways(w, tr, rid, job, ghost)
    plan = copy.deepcopy(tr.plan.get(rid)) if dry else None   # 見込みも、進む時と同じ覚え・同じ絞りで選ぶ
    opts = _held_cross(tr, rid, opts)
    cands = [o.cand for o in opts]
    _carry(tr, rid, cands)
    c = decide.decide(tr, rid, SLOT, cands, dry)
    opt = next(o for o in opts if o.cand.key == c.key)
    if not dry:
        _hold_cross(w, tr, rid, opt)
    elif plan is None:
        tr.plan.pop(rid, None)
    else:
        tr.plan[rid] = plan
    return opt


def entered(tr: TrafficState, rid: int, opt: Opt, at0: Key | None, moved: bool) -> None:
    """(h5) 頼んだら、選び直さない: 「道を空けてもらう」を選んだ通路へ入った台（通路の中では、進み始めた台か、
    もう人に頼みを出した台）は、通り終えるまで続ける。at0 は tick の頭にいた通路（枕地なら None）、moved は、
    この tick に位置が変わったか。頼むを選んだが、まだ頼みを出さず、進みも 0 の tick は、続けると決めない。"""
    k = tr.at.get(rid)
    if k in opt.asks and (k != at0 or moved or bool(tr.asking.get(rid))):
        decide.commit(tr, rid, SLOT, opt.cand.key)
