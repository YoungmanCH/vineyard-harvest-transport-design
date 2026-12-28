"""すれ違いと混雑（cea15。作り直し B）: 通路 1 本で失う時間の見込み（(h5)）。候補ごとの口は leg。持つ人 04。

道を比べる所（route.py）・満杯を待つ場所（early.py）・通路の中で止まった時（cars.py）・記録（use_record.py）
が、みな、この 1 つの口を使う。中身は、待つ見込み（use_wait_est。(h9)）と、道を空けてもらう見込み
（use_ask.plan。(h6)）。比べるのは、選ぶ所（est/pick）。世界も状態も変えない。
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from ...domain import geometry
from ..state import P, R, World
from . import use_ask
from .core import EPS, HARD_CRATE, HARD_PERSON, INF, Key, TrafficState, mate, judge, key_of, people_in
from .use_wait_est import Crate, Member, group_wait_of, members, seen_at

NO_SKIP: frozenset[int] = frozenset()
Ghost = tuple[int, float, bool, Key]             # 仮定の人（人の番号, 立つ y, 通路の左の面か, 立つ通路）


def _with_ghost(w: World, tr: TrafficState, k: Key, ghost: Ghost) -> World:
    """人 ghost[0] が、通路 k の y・面に立って摘んでいるとした世界の写し（元の世界は変えない。
    人 1 人だけ写す）。"""
    pid, y, left, _ = ghost
    c = geometry.lane_center(k, w.lane_pitch)
    p = copy.copy(w.pickers[pid])
    x = p.pos[0]
    on_side = (x <= c) == left and key_of(tr.rules, w.lane_pitch, p.pos) == k
    if not on_side:
        x = c + (-0.4 if left else 0.4) * tr.rules.pitch
    p.pos = (x, y)
    if p.phase is P.DEPOT_PUSH:                        # cea15 F25-1: 拠点を動かしている人は、戻って、呼ばれた時の続きをすると数える
        p.phase = w.depot_run.resume
    if p.phase is P.MOVING and p.i < len(p.seq):       # 歩いて来る人は、そこで房を摘み始めたと数える
        p.phase, p.pick_left = P.PICKING, p.seq[p.i].mass
    elif p.phase in (P.SELF_RETURN, P.STEP_BACK):      # 運んで戻る人・渡して戻る人（cea21 F21）は、着いて、今の房の残りを摘むと数える
        p.phase, p.busy_s = P.PICKING, 0.0
    w2 = copy.copy(w)
    w2.pickers = type(w.pickers)(p if i == pid else q for i, q in enumerate(w.pickers))
    return w2


@dataclass(frozen=True)
class Leg:
    """通路の足 1 本の、選ぶ前の秒。blocked = 人・箱のために通れない組が有る。wait_s = 「待つ」で台が失う秒
    （解けるまで − そこへ着くまで。0 より小さくしない。待っても解けなければ ∞）。delay_s・person_s = 「道を
    空けてもらう」の、台が遅れる秒・人が失う秒（頼めなければ delay_s = ∞）。"""
    blocked: bool
    wait_s: float
    delay_s: float
    person_s: float
    crate: bool = False                              # 箱だけで通れない組が有る（入口で待つ訳に使う）


def leg(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
        skip: frozenset[int] = NO_SKIP, ask_target: bool = False, lead_m: float = 0.0,
        ghost: Ghost | None = None, memo: dict | None = None, _new: int | None = None) -> Leg:
    """(h5) 台 rid が、通路 k を y0 から y1 へ進む足の、「待つ」の秒と「道を空けてもらう」の秒（比べない。
    比べるのは est/pick の 1 か所）。lead_m は、今の位置から y0 までに走る道のり。

    進む先（中心より先、y1 + 横の範囲まで）にいる人・箱を、同時に横に入る組（通路に沿って、横の範囲 × 2
    以内）ごとに幅の式（core.judge）で見る。通れない組があれば、「待つ」= 組が、人が自分の仕事で動いて解けるまで
    （組ごとの見込みのいちばん大きい物。箱だけで通れない組は ∞）と、「道を空けてもらう」= use_ask.plan
    （台が遅れる秒・人が失う秒）。
    見ないのは、回収する箱と、skip の人・向かう相手（道が、その人の手前か真横で終わる時だけ。道がその人を
    通り越す時は、ほかの人と同じに見る。(h1) ①。相手には頼めないが、組のほかの人には頼める）。ask_target が
    真なら、向かう相手も見て、頼める（(h10) の「満杯を待つ場所」の ②）。
    ghost（人の番号, y, 左の面か, 通路）を渡すと、その人が、そこに立っているとして見込みを出す（(p5)。
    待つ見込みも、道を空けてもらう見込みも、その位置で出す。世界は変えない）。この時だけ、中心より
    手前で、まだ台の横にいる人も、仮定の人が入る組なら数える（core.cut_hit の「通れなくする所」と同じ範囲）。
    memo は、同じ tick の、同じ足の組の見方の覚え（速さだけ）。
    """
    if ghost is not None and ghost[3] == k:            # ほかの通路の足では、仮定の人は見えない
        return leg(_with_ghost(w, tr, k, ghost), tr, rid, k, y0, y1, skip, ask_target, lead_m, _new=ghost[0])
    ru = tr.rules
    r = w.robots[rid]
    band = ru.band(rid)
    d = 1.0 if y1 >= y0 else -1.0
    reach = abs(y1 - y0) + band
    spot = {pid: seen_at(w, tr, rid, k, pid, y0, y1, lead_m) for pid in people_in(w, tr, k)}   # (h9) 組のどこにいると見るか
    at = (k, y0, y1, skip, ask_target, lead_m, tuple(spot.items()))   # 道のり（lead_m）は、台が組の手前に着く時刻に効く
    got = memo.get(at) if memo is not None and _new is None else None
    if got is None:
        got = _groups(w, tr, rid, k, y0, y1, skip, ask_target, _new, band, d, reach, spot, lead_m)
        if memo is not None and _new is None:
            memo[at] = got
    hard, boxed, found, aside = got

    def late(groups: list[tuple[float, float]]) -> float:
        """組ごとの、解けるまでの秒から、そこ（組の横の範囲の始まり）へ着くまでの走る時間を引いた物の、いちばん大きい秒。"""
        return max([0.0, *(t - (lead_m + max(0.0, first - band)) / ru.speeds[rid] for t, first in groups)])
    net = INF if boxed else late(found)                # 「待つ」（(h5)。枕地から入る台も同じ）
    if not hard:
        return Leg(False, 0.0, 0.0, 0.0)
    if boxed:
        delay, lost = INF, 0.0
    else:
        items = use_ask.plan(w, tr, rid, k, y0, y1, skip, ask_target, approach_m=lead_m)
        delay, lost = INF, 0.0
        if items is not None and (items or not aside):  # 頼める組が 1 つも無い時は、「道を空けてもらう」を並べない
            asked = {i.pid for i in items}
            still = [(still_s(asked), first) for still_s, first in aside]     # 頼んだ人を除いて、なお解けない組だけ待つ
            delay = max([late(still), *(i.est.delay_s for i in items)])   # (h9) ② ほかの台のために歩く人の組は、待つ
            lost = sum(i.est.lost_s for i in items) if delay < INF else 0.0
    return Leg(True, net, delay, lost, boxed)


def _groups(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float, skip: frozenset[int],
            ask_target: bool, _new: int | None, band: float, d: float, reach: float,
            spot: dict[int, float | None], lead_m: float
            ) -> tuple[bool, bool, list[tuple[float, float]], list[tuple[Callable[[set[int]], float], float]]]:
    """leg の、組を見る所（通れない組が有るか・箱だけで通れない組が有るか・
    人で通れない組ごとの (解けるまでの秒, 組の近い端までの道のり)・そのうち、ほかの台の
    ために歩いている人と、残る人の組（(h9) ②）の、（頼んだ人を渡すと、その人を除いた残りが解けるまでの秒を返す式, 道のり））。spot は、人を
    組のどこにいると見るか（use_wait_est.seen_at。None は数えない人）。解けるまでの秒は、今の位置から数える。"""
    ru = tr.rules
    r = w.robots[rid]
    mine = mate(r) if r.phase is R.TO_PICKUP and not ask_target else None
    tcid = r.target.cid if r.target is not None else None
    c = geometry.lane_center(k, w.lane_pitch)
    back = -band - EPS                                 # 中心より手前で、まだ台の横にいる人も、組に数える（世界と同じ）
    gone = {pid for pid in tr.served.get(rid, ()) if d * (w.pickers[pid].pos[1] - y0) <= EPS}   # (h1) ③ 離れる向き
    ahead = [pid for pid, y in spot.items() if y is not None and pid not in gone and back <= d * (y - y0) <= reach + EPS]
    over = [pid for pid in ahead if (pid in skip or pid == mine)   # 道が通り越す、向かう相手
            and d * (y1 - spot[pid]) > EPS]
    who = [pid for pid in ahead if (pid not in skip and pid != mine) or pid in over]
    mem = list(zip([spot[pid] for pid in who], members(w, tr, rid, k, who, y0 if ru.regime == 3 else None)))
    if _new is not None:                               # (p5) 仮定の人は、もう着いて立つ: 戻る途中・手前で待つ、
        mem = [(y, (replace(m, stuck=False, aside=None) if pid == _new else m, s))   # 今の姿では見ない
               for pid, (y, (m, s)) in zip(who, mem)]
    spots = [r.target.pos[1]] if r.target is not None and key_of(ru, w.lane_pitch, r.target.pos) == k else []
    ld = tr.loaded.get(rid)                            # (h1) 回収する箱と並ぶ箱・積んだ所から離れる向きは、見ない
    if ld is not None and ld[0] == k and d * (ld[1] - y0) <= EPS:
        spots.append(ld[1])
    crs: list[Crate] = [(g.pos[1], g.pos[0] > c) for g in w.ground
                        if g.cid != tcid and key_of(ru, w.lane_pitch, g.pos) == k
                        and back <= d * (g.pos[1] - y0) <= reach + EPS
                        and not any(abs(g.pos[1] - y) <= band + EPS for y in spots)]
    hard, boxed = False, False
    beyond = [(y, m[1], True) for y, m in mem] + [(y, s, False) for y, s in crs]
    found: list[tuple[float, float]] = []
    aside: list[tuple[Callable[[set[int]], float], float]] = []
    num = {id(m): pid for pid, (_, (m, _)) in zip(who, mem)}
    to = mate(r) if r.phase is R.TO_PICKUP else None
    target = next((m for pid, (_, (m, _)) in zip(who, mem) if pid == to), None)   # 組の中の、向かう相手

    def rest_s(rest: list[Member], gc: list[Crate], asked: set[int]) -> float:
        left = [q for q in rest if num[id(q[0])] not in asked]
        if judge(tr, rid, [s for _, s in left], [s for _, s in gc]) < HARD_PERSON:
            return 0.0                                 # 頼んだ人がどけば通れる: 歩く人を待たない
        return group_wait_of(tr, rid, y0, y1, left, gc, beyond, target, lead_m)
    for start in sorted([y for y, _ in mem] + [y for y, _ in crs]):
        near = [q for q in mem if start - EPS <= q[0] <= start + 2.0 * band + EPS]
        gp: list[Member] = [m for _, m in near]
        gc = [q for q in crs if start - EPS <= q[0] <= start + 2.0 * band + EPS]
        if all(d * (q[0] - y0) <= EPS for q in gc) and all(d * (y - y0) <= EPS for y, _ in near) and (_new is None or not any(
                abs(y - w.pickers[_new].pos[1]) <= EPS for y, _ in near)):
            continue                                   # 台の横に残っているだけの組（後ろだけ。離れる向きなので進む）
        level = judge(tr, rid, [s for _, s in gp], [s for _, s in gc])
        if level == HARD_CRATE:
            hard, boxed = True, True
        elif level >= HARD_PERSON:
            hard = True
            t = group_wait_of(tr, rid, y0, y1, gp, gc, beyond, target, lead_m)
            first = min(d * (y - y0) for y in [q[0] for q in near] + [q[0] for q in gc])
            found.append((t, first))
            for m, side in gp:                         # (h9) ② 歩いている人と、残る向かいの人の組は、頼まずに待つ
                if m.aside is None:
                    continue
                others = [] if ru.regime == 3 else [q for q in gp if q[0].aside is None and q[1] != side]
                rest = [(m, side), *others]
                if judge(tr, rid, [s for _, s in rest], [s for _, s in gc]) >= HARD_PERSON:
                    aside.append((partial(rest_s, rest, gc), first))
    return hard, boxed, found, aside
