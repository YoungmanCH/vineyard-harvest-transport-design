"""wait_est（(h9) 待つ見込み）を、世界と状態から呼ぶ所（書き手 daily-command-list-71。cars.py・loss.py・early.py が呼ぶ）。

状態は読むだけ。純関数は est/wait_est.py。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from ...domain import geometry
from .. import depot as depot_mod                 # cea15 F25-1
from ..state import P, R, World
from .core import EPS, HARD_PERSON, Key, TrafficState, mate, _still_passing, judge, key_of, making_way, walk_ends
from .est import wait_est

_PICKS = (P.PICKING, P.EXCHANGING, P.WAITING, P.STEP_OUT, P.STEP_BACK)   # cea21 F21: STEP_* の今の房は seq[i]


def is_stuck(tr: TrafficState, pid: int) -> bool:
    """② 乗り物のために歩けずにいる・道を空けている・空けた後で元の位置へ戻る途中の人か。"""
    a = tr.ask.get(pid)
    return ((a is not None and a[1] >= tr.tick - 1) or pid in tr.displaced
            or tr.blocked_tick.get(pid, -9) >= tr.tick - 1)


def _stops_of(ru, lp: float, seq, first: int, k: Key, y: float, x: float) -> tuple[wait_est.Stop, ...]:
    """人が、これから摘む房の並び（通路 k の中の房と、初めてほかの通路へ出る房まで）。"""
    stops: list[wait_est.Stop] = []
    for b in seq[first:]:
        if key_of(ru, lp, (b.x, b.y)) == k:
            stops.append(wait_est.Stop(b.y, b.mass))
            continue
        here = stops[-1].y if stops else y                   # ほかの通路の房: 近い枕地から出て、歩く
        e = min(walk_ends(ru, lp, k, here), key=lambda e: (abs(here - e) + abs(b.y - e), e))   # cea21 F21 (r2)
        walk = abs(here - e) + abs(b.x - x) + abs(b.y - e)
        stops.append(wait_est.Stop(b.y, b.mass, elsewhere=True, walk_m=walk, exit_y=e))
        break
    return tuple(stops)


def person_of(w: World, tr: TrafficState, pid: int, rid: int, k: Key,
              y_car: float | None = None) -> wait_est.Person:
    """通路 k にいる人 pid を、台 rid から見た wait_est.Person にする。y_car（台の中心）を渡すと、歩く向きの
    分からない運ぶ人・戻る人は、台へ向かうと数える（待っても解けない側に倒す）。"""
    ru = tr.rules
    p = w.pickers[pid]
    lp = w.lane_pitch
    y = p.pos[1]
    first = p.i + 1 if p.phase in _PICKS else p.i            # 今の房は pick_left。歩く人は、次の房が seq[i]
    at = (pid, first, k, y, p.pos[0])                        # 同じ人・同じ房の位置・同じ通路・同じ位置なら、同じ並び
    hit = tr.stops_memo.get(at)
    if hit is not None and hit[0] is p.seq:
        stops = hit[1]
    else:
        stops = _stops_of(ru, lp, p.seq, first, k, y, p.pos[0])
        if len(tr.stops_memo) > 4096:
            tr.stops_memo.clear()
        tr.stops_memo[at] = (p.seq, stops)
    run: float | None = None
    if p.phase is P.WAITING:                                 # ① 向かう台が同じ通路にいて、止められていない
        for q, r in enumerate(w.robots):
            if (q != rid and mate(r) == pid and r.phase is R.TO_PICKUP and tr.at.get(q) == k
                    and tr.cause.get(q, ("", -9))[1] < tr.tick - 1):
                run = geometry.field_distance(r.pos, (p.pos[0], y), ru.height, w.vehicle_pitch) / ru.speeds[q]
    heading = 0.0
    to = None
    if p.phase is P.SELF_TO_DEPOT:
        to = w.field.depot
    elif p.phase is P.SELF_RETURN:
        to = p.home
    elif p.phase is P.STEP_OUT:                            # cea21 F21 (r4)
        to = p.hand
    elif p.phase is P.STEP_BACK:                           # cea21 F21 (r4)
        to = p.home
    phase = p.phase.name
    if p.phase is P.DEPOT_PUSH:                            # cea15 F25-1: 拠点へ歩く人・元の場所へ戻る人は、運ぶ人・戻る人と同じに見る
        to = depot_mod.walk_goal(w, pid)
        phase = P.SELF_RETURN.name if w.depot_run.stage == "back" else P.SELF_TO_DEPOT.name
    if to is not None:
        same = key_of(ru, lp, to) == k
        ty = to[1] if same else (0.0 if to[1] <= ru.height / 2.0 else ru.height)
        if not same:                                       # cea21 F21 (r2): 出られる枕地だけ
            out = walk_ends(ru, lp, k, y)
            ty = ty if ty in out else out[0]
        heading = 1.0 if ty > y + EPS else -1.0 if ty < y - EPS else 0.0
    if p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK, P.DEPOT_PUSH) and heading == 0.0 and y_car is not None:
        heading = 1.0 if y_car >= y else -1.0
    rate = p.rate_kg_s if p.rate_kg_s > 0.0 else ru.pick_rate
    return wait_est.Person(y, phase, rate, p.pick_left, stops,
                           p.busy_s if p.phase is P.EXCHANGING else 0.0, is_stuck(tr, pid), run,
                           heading, making_way(w, tr, rid, pid))


def _walk_to(w: World, tr: TrafficState, pid: int, k: Key) -> float | None:
    """通路 k の中を歩いている人 pid が、歩いて行く先の y（ほかの通路・拠点へ行く人は、この通路を出る枕地の y）。
    道を空けた後で元の所へ戻る途中の人は、元の所（一覧 116）。歩いていない人・乗り物のために歩けない人・道を空けている人は None。"""
    ru, p = tr.rules, w.pickers[pid]
    a = tr.ask.get(pid)
    if p.rest_remaining_s > 0.0 or (a is not None and a[1] >= tr.tick - 1):
        return None
    if pid in tr.displaced and p.phase not in (P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK, P.DEPOT_PUSH):
        # 戻る歩きは、止められなくても blocked_tick が進む（core.blocked の _lost）。止められた tick は back_by。待って立つ人は、
        # 止められた時だけ blocked_tick が進み、頼んだ台が通り過ぎるまでは戻らずに立つ（(p4)）。交換の途中・摘み終えた人は、戻らない
        if p.phase in (P.EXCHANGING, P.DONE) or tr.back_by.get(pid, (-9, ()))[0] >= tr.tick - 1:
            return None
        if p.phase is P.WAITING and (tr.blocked_tick.get(pid, -9) >= tr.tick - 1 or _still_passing(w, tr, pid)):
            return None
        goal = tr.displaced[pid]
    elif is_stuck(tr, pid):
        return None
    elif p.phase is P.MOVING and p.i < len(p.seq):
        goal = (p.seq[p.i].x, p.seq[p.i].y)
    elif p.phase is P.SELF_TO_DEPOT:
        goal = w.field.depot
    elif p.phase is P.SELF_RETURN and p.busy_s <= EPS and p.home is not None:
        goal = p.home
    elif p.phase is P.STEP_OUT and p.hand is not None:     # cea21 F21 (r4)
        goal = p.hand
    elif p.phase is P.STEP_BACK and p.home is not None:    # cea21 F21 (r4)
        goal = p.home
    elif depot_mod.walk_goal(w, pid) is not None:          # cea15 F25-1
        goal = depot_mod.walk_goal(w, pid)
    else:
        return None
    if key_of(ru, w.lane_pitch, goal) == k:
        return goal[1]
    y = p.pos[1]
    return min(walk_ends(ru, w.lane_pitch, k, y), key=lambda e: (abs(y - e) + abs(goal[1] - e), e))   # cea21 F21 (r2)


def seen_at(w: World, tr: TrafficState, rid: int, k: Key, pid: int, y0: float, y1: float,
            lead_m: float) -> float | None:
    """(h9) 台 rid が通路 k を y0 から y1 へ進む時に、人 pid を、組のどこにいる人として見るか（y）。None は、組に
    数えない人。台より先を、台と同じ向きへ歩いている人で、歩き終えるまでに台の横の範囲の先の端が届かない（ちょうどは
    届く）人は、歩いて行く先の所にいると見て、行く先が範囲の外なら数えない。ほかの人は、今の位置。
    lead_m は、台が今の所から y0 まで走る道のり。台は止まらずに走り、行き先に着いたら、そこにいるとして見る。"""
    ru = tr.rules
    y = w.pickers[pid].pos[1]
    to = _walk_to(w, tr, pid, k)
    d = 1.0 if y1 >= y0 else -1.0
    s = d * (y - y0)
    if to is None or s <= EPS or d * (to - y) <= EPS:
        return y
    band, v, end = ru.band(rid), ru.speeds[rid], abs(y1 - y0)
    done = abs(to - y) / ru.walk                             # 歩き終える時刻（この通路を出る人は、出る時刻）
    t0 = max(0.0, lead_m) / v                                # 台が y0 に着く時刻。それまでは、だれにも届かない
    for t in (t0, t0 + end / v, done):                       # 差は折れ線なので、折れ目と終わりだけ見る
        if t0 <= t <= done and s + ru.walk * t <= min(v * (t - t0), end) + band + EPS:
            return y                                         # 歩く間に追いつく: 今の位置で数える
    if key_of(ru, w.lane_pitch, (w.pickers[pid].pos[0], to)) != k or d * (to - y0) > end + band + EPS:
        return None
    return to


Member = tuple[wait_est.Person, bool]              # 組の人（wait_est.Person, 通路の右側か）
Crate = tuple[float, bool]                         # 組の箱（y, 通路の右側か）
Near = tuple[float, bool, bool]                    # 道の先の人・箱（y, 通路の右側か, 人か）


def members(w: World, tr: TrafficState, rid: int, k: Key, who: list[int],
            y_car: float | None = None) -> list[Member]:
    """人 who を、(Person, 右側か) の並びにする。仮定の人を足す時は、この並びに足して group_wait_of へ渡す。"""
    c = geometry.lane_center(k, w.lane_pitch)
    return [(person_of(w, tr, pid, rid, k, y_car), w.pickers[pid].pos[0] > c) for pid in who]


def crates_at(w: World, tr: TrafficState, k: Key, crate_ys: list[float]) -> list[Crate]:
    c = geometry.lane_center(k, w.lane_pitch)
    return [(g.pos[1], g.pos[0] > c) for g in w.ground
            if key_of(tr.rules, w.lane_pitch, g.pos) == k
            and any(abs(g.pos[1] - y) <= 1e-6 for y in crate_ys)]


def _barred(tr: TrafficState, rid: int, y0: float, y_end: float, per: wait_est.Person, side: bool,
            around: Sequence[Near]) -> bool:
    """(h9) ② ほかの台のために歩いている人 per が、台 rid（1 人なら横を通れる機体）の横の手前で止められるか。すれ違い
    始める時から終わる時（歩き終えるのが先なら、そこ）までに台の中心がいる範囲 ± 横の範囲に、向かいの人・箱
    （around）がいれば、止められる。台は、止まらずに走る時と、先の通れない組の手前で止まっている時の、両方を見る。"""
    assert per.aside is not None
    ru, (to, left) = tr.rules, per.aside
    band, v = ru.band(rid), ru.speeds[rid]
    d, d0 = 1.0 if y_end >= y0 else -1.0, 1.0 if per.y >= y0 else -1.0
    far = abs(per.y - y0)
    start = max(0.0, max(0.0, far - band) / (ru.walk + v) - tr.dt)   # 世界は 1 tick ずつ動く: 1 tick 早く会う分
    comes = d0 * (to - per.y) < 0.0                          # 台の方へ歩いて来る
    if (start > left + EPS) if comes else (d0 * (to - y0) > band + EPS):
        return False                                         # 台の横に届く前に歩き終える・台から離れて行く
    end = min(left, (far + band) / (ru.walk + v))

    def hard(c: float) -> bool:
        at = [o for o in around if abs(o[0] - c) <= band + EPS]
        men, boxes = [s for _, s, p in at if p], [s for _, s, p in at if not p]
        return judge(tr, rid, men, boxes) >= HARD_PERSON
    edges = sorted({max(0.0, d * (y - y0) - band) for y, _, _ in around if d * (y - y0) > EPS})
    run = [abs(y_end - y0), next((e for e in edges if hard(y0 + d * (e + 1e-6))), math.inf)]
    for most in run:                                         # 台が進める長さ: 道の終わりまで・先の組の手前まで
        a, b = sorted((y0 + d * min(v * start, most), y0 + d * min(v * end, most)))
        if any(s != side and a - band - EPS <= y <= b + band + EPS for y, s, _ in around):
            return True
    return False


def _shut(tr: TrafficState, rid: int, y: float, around: Sequence[Near],
          also: Sequence[bool] = ()) -> bool:
    """台 rid の中心が y にある時、横の範囲の人・箱 around（と、そこへ来る人の側 also）で、幅の式が破れるか。"""
    at = [o for o in around if abs(o[0] - y) <= tr.rules.band(rid) + EPS]
    men, boxes = [s for _, s, p in at if p], [s for _, s, p in at if not p]
    return judge(tr, rid, [*also, *men], boxes) >= HARD_PERSON


def _stand(tr: TrafficState, rid: int, y0: float, y_end: float, around: Sequence[Near]) -> float:
    """台 rid が y0 から y_end へ走り、組 around のために止まる所（中心の y）。もう通れない所にいれば、y0。"""
    band, d = tr.rules.band(rid), 1.0 if y_end >= y0 else -1.0
    if _shut(tr, rid, y0, around):
        return y0
    edges = sorted({d * (y - y0) - band for y, _, _ in around if d * (y - y0) > band})
    run = next((e for e in edges if _shut(tr, rid, y0 + d * (e + 1e-6), around)), abs(y_end - y0))
    return y0 + d * max(0.0, min(run - 1e-6, abs(y_end - y0)))   # 横の範囲は「以内」なので、入る直前


def _stopped(tr: TrafficState, rid: int, per: wait_est.Person, side: bool, target: bool,
             y_s: float, t_s: float, around: Sequence[Near],
             outside: Callable[[float], bool]) -> bool:
    """(h9) ③ 1 人なら横を通れる機体でも、人 per が、組の手前（y_s。着くのは t_s 秒後）で待つ台に止められるか。
    世界の歩きの式（core.person_hit）と同じ: 向かいの人・箱が台の横の範囲にいて、幅の式が破れる間は、台の横へ
    入る・台の側へ寄る歩きができない。向かう相手（target）は、台を越えない歩きでは、向かいの人を見ず、体が入らない
    機体の真横（中心 ± 全長 ÷ 2）へ入る歩きだけができない。outside は、そこまで歩けば離れたと見る所。"""
    ru = tr.rules
    band, size = ru.band(rid), ru.sizes[rid]
    shut = _shut(tr, rid, y_s, around, (side,))
    tight = target and ru.pitch / 2.0 - size.width / 2.0 < ru.e_work - EPS
    if per.phase in ("SELF_TO_DEPOT", "SELF_RETURN", "STEP_OUT", "STEP_BACK"):   # cea21 F21 (r4)
        return shut and per.heading * (y_s - per.y) > EPS
    t, pos = per.busy_s if per.phase == "EXCHANGING" else per.robot_run_s or 0.0, per.y
    if per.phase != "MOVING":
        t += per.pick_left / per.rate
    for s in per.stops:
        to = s.exit_y if s.elsewhere and s.exit_y is not None else s.y
        t += abs(to - pos) / ru.walk
        over = (to - y_s) * (pos - y_s) < -EPS
        near = abs(to - y_s) <= band + EPS and abs(to - y_s) < abs(pos - y_s) - EPS
        if t > t_s + EPS:                                    # 台が着く前に歩き終える歩きは、止められない
            if (over or near) and shut and (over or not target):
                return True
            if tight and not over and near and abs(to - y_s) < size.length / 2.0 - EPS:
                return True
        if s.elsewhere or outside(to):
            return False
        t, pos = t + s.kg / per.rate, to
    return False


def group_wait_of(tr: TrafficState, rid: int, y0: float, y_end: float, people: list[Member],
                  crates: list[Crate], beyond: Sequence[Near] = (),
                  target: wait_est.Person | None = None, lead_m: float = 0.0) -> float:
    """台 rid（中心が y0 から y_end へ通る）を止めている組（人の並び people・箱 crates）が、人が自分の仕事で
    動いて解けるまでの見込み [s]。待っても解けなければ ∞。人の並びを値で受ける（世界にいない、仮定の人も足せる）。

    人ごとの離れる見込み: その人 1 人なら通れて、向かいの箱と並ぶから通れない人は、その箱から横の範囲 × 2 より
    離れるまで。ほかの人は、道の範囲（中心が通る範囲 ± 横の範囲）から出るまで（その人 1 人の横も通れない
    機体では、機体へ向かって来る人は ∞）。組は、人を、離れる見込みの早い順に除き、残りが幅の式で通れる組に
    なった時。beyond は、道の先の人・箱みな（組の外も）で、(h9) ② のすれ違いを見る時だけ使う。
    1 人なら横を通れる機体でも、この組の手前で待つ台に止められる人は ∞（_stopped）。組は、向かいの人が先に離れれば
    解ける。target は組の中の向かう相手、lead_m は今の所から y0 までに走る道のり（台が着く時刻に使う）。
    """
    ru = tr.rules
    band = ru.band(rid)
    lo, hi = min(y0, y_end), max(y0, y_end)
    cside = [s for _, s in crates]
    sides = [side for _, side in people]
    times: list[float] = []
    people_only = judge(tr, rid, sides, []) >= HARD_PERSON     # 人だけで通れない組（向かい合う 2 人など）
    mates = [(q.y, s, True) for q, s in people] + [(y, s, False) for y, s in crates]
    y_s = _stand(tr, rid, y0, y_end, mates)
    t_s = (max(0.0, lead_m) + abs(y_s - y0)) / ru.speeds[rid]
    d_car, v_car, lead = (1.0 if y_end >= y0 else -1.0), ru.speeds[rid], max(0.0, lead_m)

    def car_at(t: float, u: float) -> float:
        """一覧 115: 今から t 秒後の台の中心。lead の分は遅れて y0 から走り出し、y_s で止まる。人 u の手前で必ず止まる
        ので、u から横の範囲より近くへは来ない。まだ y0（入口）に着いていない間は、通路にいない（だれも止めない）。"""
        if v_car * t < lead - EPS:
            return y0 - d_car * 1e9
        go = min(max(0.0, v_car * t - lead), abs(y_s - y0), max(0.0, d_car * (u - y0) - band))
        return y0 + d_car * go
    for i, (per, side) in enumerate(people):
        others = mates[:i] + mates[i + 1:]
        opp = [y for y, s in crates if s != side]
        alone = judge(tr, rid, [side], []) < HARD_PERSON
        if per.aside is not None:                            # (h9) ② ほかの台のために、もう空けに歩いている人:
            to, left = per.aside                             # 歩き終えて、通れるようになるまで（なお通れない所なら ∞）
            near = opp + [q.y for q, s in people if q is not per and s != side]
            exits = to <= EPS or to >= ru.height - EPS       # 枕地へ出る人: 通路の外なので、着けば通れる
            clear = exits or (all(abs(to - y) > 2.0 * band for y in near) if alone else not lo - band <= to <= hi + band)
            if exits and abs(to - y0) <= EPS:                # 台もその枕地にいる: 通路の中で会わない
                meets = False
            elif alone:
                rest = [(q.y, s, True) for q, s in people if q is not per]
                rest += [(y, s, False) for y, s in crates] + [o for o in beyond if o[0] != per.y]
                meets = _barred(tr, rid, y0, y_end, per, side, rest)
            else:                                            # 横を通れない機体: 歩く先が台の横の範囲にかかる人
                meets = (1.0 if per.y >= y0 else -1.0) * (to - y0) <= band + EPS
            times.append(left if clear and not meets else math.inf)   # 止められる人は、台が動かない限り歩き終えない
        elif alone and not people_only and opp and judge(tr, rid, [side], [not side]) >= HARD_PERSON:
            far = [y for y in opp if _stopped(tr, rid, per, side, per is target, y_s, t_s, others,
                                              lambda v, y=y: abs(v - y) > 2.0 * band + EPS)]
            times.append(math.inf if far else max(
                wait_est.leave_crate_s(per, y, band, ru.walk, ru.exchange_time) for y in opp))
        elif alone and _stopped(tr, rid, per, side, per is target, y_s, t_s, others,
                                lambda v: v < lo - band - EPS or v > hi + band + EPS):
            times.append(math.inf)
        else:
            times.append(wait_est.leave_range_s(per, lo, hi, band, ru.walk, ru.exchange_time,
                                                y_car=None if alone else y_s,
                                                car_at=None if alone else car_at))   # 一覧 115: 台が組の手前で待つ所から見る

    def passable(left: frozenset[int]) -> bool:
        return judge(tr, rid, [sides[i] for i in sorted(left)], cside) < HARD_PERSON

    return wait_est.dissolve_s(times, passable)


def group_wait_s(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y_end: float,
                 who: list[int], crate_ys: list[float], beyond: Sequence[Near] = (), to: int | None = None) -> float:
    """group_wait_of を、世界の人 who・箱の y crate_ys（cars._sweep の返す物）で呼ぶ。beyond は、道の先の、組の外も
    入れた人・箱（(h9) ② のすれ違いを見る時だけ使う）。to は台の向かう相手（組の中にいれば、group_wait_of の target。
    loss.leg と同じ。道が相手を通り越す時も、世界の歩き（core.person_hit）は、向かう相手として見る。一覧 73）。"""
    y_car = y0 if tr.rules.regime == 3 else None
    mem = members(w, tr, rid, k, who, y_car)
    target = next((m for pid, (m, _) in zip(who, mem) if pid == to), None)
    return group_wait_of(tr, rid, y0, y_end, mem, crates_at(w, tr, k, crate_ys), beyond, target)
