"""すれ違いと混雑（cea15。作り直し B）: 道を空けてもらう（(h6)(p4)）を、世界と状態から呼ぶ所。

est/ask.py の純関数に渡す値を、World と TrafficState から集める。状態は読むだけ（書かない）。
書き手 daily-command-list-cc（2026-12-23）。使う側は asks.py（頼む）と loss.py（頼む時の秒）。

口は 2 つ。どちらも「台 rid が、通路 k の中を、y0 から y1 へ進む」道について答える。
y0 は、台が通路 k の中にいれば今の y、外にいれば入る枕地の y（0 か height）。
y1 は、道がその通路の中で終わる所（止まる所か、出る枕地の y）。
  plan(…)      -> 頼む人と、歩く先・見込み（Item の並び）
  due_items(…) -> この tick に頼み始める人（もう頼んである人は、歩く先が先へ延びた時だけ）
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ...domain import geometry
from ..state import P, R, World
from .core import (EPS, HARD_PERSON, INF, Key, TrafficState, mate, _asked, jammed_for, judge, key_of, making_way, people_in,
                   walk_clip, walk_ends, walk_ok)
from .est import ask
from .est.ask import Est, Kind
from .use_wait_est import seen_at

CLEAR = 0.05                                    # (p4) 横の範囲の外へ、余分に歩く長さ [m]
LEAD_S = 1.0                                    # (h6) 頼む時の、先回りの秒（仮定値）
_WALKS = (P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK)   # cea21 F21: STEP_*


@dataclass(frozen=True)
class Item:
    """頼む 1 人。to は歩く先の y。run_m は、頼む時を決める「横の範囲に着くまで」の、通路の中の長さ
    （y0 から）。walk_m は歩く長さ。exit_ は、入口の枕地へ出てもらう人。"""
    pid: int
    to: float
    est: Est
    run_m: float
    walk_m: float
    exit_: bool = False
    group: tuple[int, ...] = ()                 # 通れない組の人（自分も入れる）
    crate_ys: tuple[float, ...] = ()            # その組の箱の y
    y: float = 0.0                              # 組のどこにいると見たか（(h9)）
    span: tuple[float, float, float] = (0.0, 0.0, 0.0)   # 台の今の所からの道のり: (頼む所, この人の歩き終えを待って止まる所, 待ち終える所)


def _planned_s(w: World, tr: TrafficState, pid: int, y_to: float,
               y_seen: float) -> tuple[Kind, float]:
    """人の種類（ask.for_kind）と、もともと歩くはずだった秒（歩く先 y_to への歩きと重なる分）。y_seen は、組の
    どこにいると見たか（(h9)）。この通路の中の、歩いて行く先（次の房・運んだ後に戻る所）で見た人は、着いた後の人なので、
    元の位置へ戻る人として数える（(h6)）。今の位置で見る人・行く先がほかの通路や拠点の人は、歩いて行く先のある人。"""
    ru = tr.rules
    p = w.pickers[pid]
    if p.phase is P.WAITING:
        return "waiting", 0.0
    goal = None
    if p.phase is P.MOVING and p.i < len(p.seq):
        goal = (p.seq[p.i].x, p.seq[p.i].y)
    elif p.phase is P.SELF_TO_DEPOT:
        goal = w.field.depot
    elif p.phase is P.SELF_RETURN and p.busy_s <= EPS and p.home is not None:
        goal = p.home
    elif p.phase is P.STEP_OUT and p.hand is not None:     # cea21 F21 (r4)
        goal = p.hand
    elif p.phase is P.STEP_BACK and p.home is not None:    # cea21 F21 (r4)
        goal = p.home
    if goal is None or p.phase not in _WALKS:
        return "back", 0.0
    y = y_seen
    if key_of(ru, w.lane_pitch, goal) == key_of(ru, w.lane_pitch, p.pos):
        gy = goal[1]
        if abs(y - gy) <= EPS:
            return "back", 0.0
    else:                                       # ほかの通路・拠点へ: 近い道の枕地へ出る（cea21 F21: 出られる枕地だけ）
        kp = key_of(ru, w.lane_pitch, p.pos)
        out = (0.0, ru.height) if kp is None else walk_ends(ru, w.lane_pitch, kp, y)
        gy = min(out, key=lambda e: (abs(y - e) + abs(goal[1] - e), e))
    same = (gy - y) * (y_to - y) > 0.0
    return "onward", (min(abs(gy - y), abs(y_to - y)) / ru.walk if same else 0.0)


def _can_ask(w: World, tr: TrafficState, rid: int, pid: int, ask_target: bool) -> bool:
    """(h6) 頼める人か（交換の途中・休憩中の人は、ここでは真。頼む時は due_items が見る）。"""
    if w.pickers[pid].phase is P.DEPOT_PUSH:             # cea15 F25-1: 拠点を動かしている人には、頼まない
        return False
    r = w.robots[rid]
    a = _asked(tr, pid)                                  # 終わった頼みは、数えない（making_way と同じ見方）
    target = mate(r) == pid and r.phase is R.TO_PICKUP
    other = a is not None and a[0] != rid
    jam = jammed_for(tr, rid, pid)                       # 止めている台が動いている間は、頼み続けられる（(h5)）
    return ask.can_ask(target, ask_target, other, jam)


def _fix(w: World, tr: TrafficState, pid: int, est: Est, to: float, run_m: float,
         v: float, y_seen: float) -> Est:
    """人の種類で失う秒を直し、交換の途中・休憩中の人は、その残りを台の遅れに足す（run_m は、台がそこへ
    走って着くまでの道のり = 入口まで枕地を走る分 + 通路の中）。"""
    p = w.pickers[pid]
    kind, planned = _planned_s(w, tr, pid, to, y_seen)
    out = ask.for_kind(est, kind, planned)
    rest = p.busy_s if p.phase is P.EXCHANGING else p.rest_remaining_s      # 休憩中の人も同じ（(h6) 頼まない相手）
    if rest > 0.0:
        out = out._replace(delay_s=out.delay_s + ask.exchange_delay(rest, run_m, v))
    return out


def _with_others(w: World, tr: TrafficState, items: list[Item]) -> list[Item]:
    """(h6) 何人にも頼む時、人ごとの「待つ」に、ほかの人のために台が止まる遅れも入れる: その人に頼んだ後、その人の組を
    通り過ぎる前に台が止まる分のうち、いちばん大きい遅れ（自分の分は、もう入っている）。人の種類の直しも合わせる。"""
    if len(items) < 2 or all(i.est.delay_s <= EPS for i in items):
        return items
    out: list[Item] = []
    for i in items:
        late = max((j.est.delay_s for j in items if j is not i
                    and i.span[0] <= j.span[1] + EPS and j.span[1] < i.span[2] - EPS), default=0.0)
        kind, planned = _planned_s(w, tr, i.pid, i.to, i.y)
        if late <= i.est.delay_s + EPS or kind == "waiting":
            out.append(i)
            continue
        e = i.est._replace(wait_s=i.est.wait_s + late - i.est.delay_s)
        if kind == "onward":
            e = e._replace(back_s=-min(planned, e.walk_s + e.wait_s))
        out.append(replace(i, est=e))
    return out


def plan(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
         skip: frozenset[int] = frozenset(), ask_target: bool = False,
         service_s: float | None = None, strict: bool = True,
         allow_exit: bool = True, approach_m: float = 0.0,
         lead_m: float | None = None) -> list[Item] | None:
    """台 rid が、通路 k を y0 から y1 へ進む時に、道を空けてもらう人の並び。

    頼めない人・箱が道をふさいでいる時は None（strict が偽なら、その人・組を飛ばして、頼める人だけ
    返す）。ほかの台のために歩いている人の組は、strict でも飛ばす（(h9) ②。ほかに
    頼める組が無ければ None）。頼む人がいなければ []。skip の人は、見ない（向かう相手だけは、道が通り越す時、
    頼めない組の 1 人として見る。(h1) ①）。allow_exit が偽なら、入口の枕地へ出て
    もらう方（(p4)）を比べない（既定は比べる。台は、その人が出るまで入口で待つ: asks.ask_at_gate）。
    ask_target は、向かう相手にも頼む時（(h10) の「満杯を待つ場所」の ②）。service_s は、通路の中で
    止まる道の、用の時間（None なら交換の時間。通り抜ける道は 0）。lead_m は、先を歩く人の見方（(h9)。
    use_wait_est.seen_at）に使う、今の所から y0 までの道のり（None なら approach_m）。
    """
    ru = tr.rules
    if ru.regime == 1:
        return []
    r = w.robots[rid]
    band, v = ru.band(rid), ru.speeds[rid]
    d = 1.0 if y1 >= y0 else -1.0
    s_end = abs(y1 - y0)
    through = y1 <= EPS or y1 >= ru.height - EPS
    svc = 0.0 if through else (ru.exchange_time if service_s is None else service_s)
    target = mate(r) if (r.phase is R.TO_PICKUP and not ask_target) else None
    lead = approach_m if lead_m is None else lead_m
    spot = {pid: seen_at(w, tr, rid, k, pid, y0, y1, lead) for pid in people_in(w, tr, k)
            if (pid == target or pid not in skip)
            and not (pid in tr.served.get(rid, ()) and d * (w.pickers[pid].pos[1] - y0) <= EPS)}   # (h1) ③ 離れる向き
    # 道が通り越す、向かう相手（(h1) ①。loss の over と同じ範囲: 台の横の範囲より後ろの相手は、道にいない）は、組の 1 人に
    # 数える（頼まない: _can_ask）。通り越さなければ、見ない
    past = (target is not None and spot.get(target) is not None and d * (y1 - spot[target]) > EPS
            and d * (spot[target] - y0) >= -band - EPS)
    if past and ru.regime == 3 and strict:
        return None                                      # 1 人の横も通れない機体は、頼めない相手を通り越せない
    ppl = [(pid, d * (y - y0)) for pid, y in spot.items()
           if y is not None and (pid != target or (past and ru.regime != 3))]
    if ru.regime != 3:                                   # 向かい合う 2 人: 中心より手前で、まだ台の横にいる人も、組の相手
        ppl = [(pid, s) for pid, s in ppl if ask.on_path(s, s_end, band) or -band - EPS <= s < 0.0]
    else:
        ppl = [(pid, s) for pid, s in ppl if ask.on_path(s, s_end, band)]
    if ru.regime == 3:
        return _plan_solo(w, tr, rid, k, y0, y1, d, s_end, through, svc, ppl, ask_target,
                          strict, allow_exit, approach_m)
    return _plan_pair(w, tr, rid, k, y0, d, s_end, svc, ppl, ask_target, strict, approach_m)


def _plan_solo(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float, d: float,
               s_end: float, through: bool, svc: float, ppl: list[tuple[int, float]],
               ask_target: bool, strict: bool, allow_exit: bool,
               approach: float) -> list[Item] | None:
    """人 1 人の横も通れない機体: 道にいる人みな。歩く先は、進む先か、（台が入口にいる時だけ）入口。"""
    ru = tr.rules
    band, v = ru.band(rid), ru.speeds[rid]
    outside = allow_exit and tr.at.get(rid) != k
    to = ask.dest_solo(y1, d, band, CLEAR, ru.height, through)
    s_to = d * (to - y0)
    held = False
    out: list[Item] = []
    for pid, s in ppl:
        if not _can_ask(w, tr, rid, pid, ask_target):
            if making_way(w, tr, rid, pid) is not None:   # (h9) ② ほかの台のために歩く人は、待つ（loss が数える）
                held = True
            elif strict:
                return None
            continue
        to_p = walk_clip(ru, w.lane_pitch, k, y0 + d * s, to)    # cea21 F21 (r2)。点が無ければ to
        s_to = d * (to_p - y0)
        run = ask.to_band(s, band)
        short = to_p != to and d * (to_p - y1) < band - EPS      # cea15 F29 (3): 行き止まりで、台が用を済ませられるだけ下がれない
        can_out = outside and walk_ok(ru, w.lane_pitch, k, y0 + d * s, ask.dest_exit(d, ru.height))   # cea21 F21 (r2)
        if short and not can_out:                                # 奥へは頼まない。入口へも出てもらえない
            if strict:
                return None
            continue
        if through:
            e = ask.est_solo_through(s, s_end, band, v, ru.walk, LEAD_S, approach)
        else:
            e = ask.est_solo_stop(s, s_to, s_end, band, v, ru.walk, LEAD_S, svc, approach)
        item = Item(pid, to_p, _fix(w, tr, pid, e, to_p, run + approach, v, y0 + d * s), run,
                    max(0.0, s_to - s), False, (pid,), (), y0 + d * s,
                    (max(0.0, run + approach - v * LEAD_S), run + approach, INF))
        if can_out:
            back = ask.dest_exit(d, ru.height)
            raw = ask.est_exit(s, s_end, through, band, v, ru.walk, svc)
            x = _fix(w, tr, pid, raw, back, approach, v, y0 + d * s)
            # 歩く先の選びは、人の種類で直す前の秒で比べる（起点の決め 2026-12-23。計画書 §6.9.1 の (p4)）
            if short or ask.exit_better(True, e, raw, ru.weight):   # cea15 F29 (4): 奥へ頼めない時は、入口へ
                item = Item(pid, back, x, 0.0, s, True, (pid,), (), y0 + d * s, (approach, approach, approach + band))
        out.append(item)
    return None if strict and held and not out else _with_others(w, tr, out)    # 頼める人が 1 人もいない


def _plan_pair(w: World, tr: TrafficState, rid: int, k: Key, y0: float, d: float, s_end: float,
               svc: float, ppl: list[tuple[int, float]], ask_target: bool,
               strict: bool, approach: float) -> list[Item] | None:
    """向かい合う 2 つの間だけ通れない機体: 通れない組ごとに、1 人。"""
    ru = tr.rules
    r = w.robots[rid]
    band, v = ru.band(rid), ru.speeds[rid]
    c = geometry.lane_center(k, w.lane_pitch)
    tcid = r.target.cid if r.target is not None else None
    side = {pid: w.pickers[pid].pos[0] <= c for pid, _ in ppl}           # 左の側か
    sp = dict(ppl)
    spots = [r.target.pos[1]] if r.target is not None and key_of(ru, w.lane_pitch, r.target.pos) == k else []
    ld = tr.loaded.get(rid)                              # (h1) 回収する箱と並ぶ箱・積んだ所から離れる向きは、見ない
    if ld is not None and ld[0] == k and d * (ld[1] - y0) <= EPS:
        spots.append(ld[1])
    crs = [(d * (g.pos[1] - y0), g.pos[0] <= c) for g in w.ground
           if key_of(ru, w.lane_pitch, g.pos) == k and g.cid != tcid
           and not any(abs(g.pos[1] - y) <= band + EPS for y in spots)]
    crs = [(s, left) for s, left in crs if ask.on_path(s, s_end, band) or -band - EPS <= s < 0.0]
    # 人を、3 つに 1 度だけ分ける: ほかの台のために歩いている（(h9) ②。着く所が在る）・頼める・頼めない（ほかの台に頼まれて
    # 着いた・止められて進めない・中心より後ろ・頼まない向かう相手）
    walks = {q: d * (m[0] - y0) for q, _ in ppl if (m := making_way(w, tr, rid, q)) is not None}
    can = {q for q, sq in ppl if q not in walks and _can_ask(w, tr, rid, q, ask_target) and sq >= -EPS}
    booked = can & set(tr.asking.get(rid, {}))           # (h5) もう頼んだ人。頼めなくなった人は入れず、比べ直す
    after = {**sp, **walks}                              # 歩いている人が着いた後の所
    both = 2.0 * band + EPS                              # 同時に台の横に並びうる差

    def shut(group: list[int], at: dict[int, float], boxes: list[tuple[float, bool]]) -> bool:
        """人 group が at に、箱 boxes と並ぶ時、同時に台の横に入る組（長さ 横の範囲 × 2 の窓。loss._groups と同じ見方・
        同じ幅の式）のどれかで、人が寄っても通れないか。"""
        for s0 in [at[q] for q in group] + [sc for sc, _ in boxes]:
            if judge(tr, rid, [not side[q] for q in group if -EPS <= at[q] - s0 <= both],
                     [not left for sc, left in boxes if -EPS <= sc - s0 <= both]) >= HARD_PERSON:
                return True
        return False

    def item(q: int, group: list[int], boxes: list[tuple[float, bool]], whole: list[int]) -> Item:
        """組 group・boxes の q に頼む時の、歩く先と見込み。"""
        s_other = max([after[x] for x in group if side[x] != side[q]] + [sc for sc, left in boxes if left != side[q]])
        block = [y0 + d * after[x] for x, _ in ppl if x not in group and side[x] != side[q]]
        block += [y0 + d * sc for sc, left in crs if left != side[q]]
        to = ask.dest_pair(y0 + d * s_other, d, band, CLEAR, ru.height, block)
        to = walk_clip(ru, w.lane_pitch, k, y0 + d * sp[q], to)            # cea21 F21 (r2)
        s_to = d * (to - y0)
        walk_m = max(0.0, s_to - sp[q])
        run = ask.to_band(min(after[x] for x in group), band)            # 決め 2: 組の人のうち、先に着く方（箱は入れない）
        # 道のりは、台の今の所から測る（枕地にいる台は、入口まで走る分 approach も。(h5)(h6)）
        e = ask.est_pair(run + approach, walk_m, s_other + approach, s_to + approach, s_end + approach,
                         band, v, ru.walk, LEAD_S, svc)
        e = _fix(w, tr, q, e, to, run + approach, v, y0 + d * sp[q])
        return Item(q, to, e, run, walk_m, False, tuple(whole), tuple(y0 + d * sc for sc, _ in boxes), y0 + d * sp[q],
                    (max(0.0, run + approach - v * (walk_m / ru.walk + LEAD_S)), run + approach,
                     s_other + band + approach if abs(s_to - s_end) > EPS and s_end >= s_other + band - EPS else INF))

    def opens(q: int, group: list[int], boxes: list[tuple[float, bool]]) -> bool:
        return q in can and not shut([x for x in group if x != q], after, boxes)

    out: list[Item] = []
    gone: set[int] = set()                               # もう頼む事にした人（その人がどけた後の組を、また見る）
    held = False
    order = sorted(sp, key=lambda q: (sp[q], q))
    for s0 in sorted([sq for _, sq in ppl] + [sc for sc, _ in crs]):
        boxes = [(sc, left) for sc, left in crs if -EPS <= sc - s0 <= both]
        while True:
            # ① 今、同時に台の横に入る人・箱の組。もう頼む事にした人は除く
            whole = [q for q in order if q not in gone and -EPS <= sp[q] - s0 <= both]
            if all(x <= EPS for x in [sp[q] for q in whole] + [sc for sc, _ in boxes]) or not shut(whole, sp, boxes):
                break                                                    # 人も箱も後ろだけの組（離れる向きなので進む。loss._groups と同じ）・通れる組
            # ② 歩いている人は、着く所に置く（残る人の向かいに、まだ並びうる人だけ、組に残る）。それで通れるなら、頼まずに待つ
            stay = [q for q in whole if q not in walks]
            group = stay + [q for q in whole if q in walks
                            and any(side[x] != side[q] and abs(sp[x] - after[q]) <= both for x in stay)]
            if not shut(group, after, boxes):
                held = True                                              # (h9) ② 残る人への「道を空けてもらう」は、候補に出さない
                break
            # ③ なお通れない。(h5) もう頼んだ人が頼める間は、その人。(h6)「1 人が空ければ通れる人がいる組では、その 1 人だけに
            # 頼む」: みなの組で、1 人で足りる人。いなければ（両側に 2 人ずつなど）、近い向かいの人との 2 人の組（向かいが箱だけなら
            # 1 人）で。残りは、その人を除いて、また見る
            pairs = [[q] + sorted((x for x in group if side[x] != side[q]), key=lambda x: (abs(after[x] - after[q]), x))[:1]
                     for q in group]
            mine = [(p[0], p) for p in pairs if p[0] in booked and shut(p, after, boxes) and opens(p[0], p, boxes)]
            tries = [mine] if mine else [[(q, group) for q in group if opens(q, group, boxes)]] + [
                [(q, p) for q in p if opens(q, p, boxes)] for p in pairs if shut(p, after, boxes)]
            found = next((t for t in tries if t), [])
            if not found:
                if strict:
                    return None                                          # 頼めない人・箱が、道をふさいでいる
                break
            items = {q: item(q, g, boxes, whole) for q, g in found}
            best = ask.pick_one([(q, sp[q], i.est.delay_s, i.est.lost_s) for q, i in items.items()], ru.weight)
            out.append(items[best])
            gone.add(best)                                               # 外すのは頼んだ人だけ（残る人は、別の通れない組になりうる）
    return None if strict and held and not out else _with_others(w, tr, out)    # 頼める組が 1 つも無い


def due_items(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
              skip: frozenset[int] = frozenset(), ask_target: bool = False,
              service_s: float | None = None, force: frozenset[int] = frozenset(),
              allow_exit: bool = True, arrived: bool = False) -> list[Item]:
    """この tick に頼む人の並び（(h6) いつ頼むか）。頼めない人は飛ばす（頼める人には頼む）。

    新しく頼む人: 人 1 人の横も通れない機体は、その人の横の範囲に着く 1.0 秒前。向かい合う 2 人の
    1 人は、歩き終えて 1.0 秒後に着くように。入口の枕地へ出てもらう人は、台が入口に着いた時。
    交換の途中・休憩中の人は、終わってから。台が通路の外にいる間は、入口までの枕地の道のりを、
    着くまでの長さに足す。force は、台を今止めている人: その人のいる組だけ、
    時を見ない。arrived は、この tick の途中で入口に着いた台（入口の枕地へ出てもらう人に、着いた tick に頼む）。
    もう台 rid が頼んでいる人: 道の終わりが先へ動いて、歩く先が、進む向きに先へ延びた時だけ、
    新しい歩く先で返す（前の歩く先のままだと、新しい止まる所の横に立って、台を止めるため）。
    """
    ru = tr.rules
    r = w.robots[rid]
    gate = 0.0
    if tr.at.get(rid) != k:
        gate = geometry.distance(r.pos, (geometry.lane_center(k, w.lane_pitch), y0))
    items = plan(w, tr, rid, k, y0, y1, skip, ask_target, service_s, strict=False,
                 allow_exit=allow_exit, approach_m=gate)
    if not items:
        return []
    v = ru.speeds[rid]
    d = 1.0 if y1 >= y0 else -1.0
    booked = tr.asking.get(rid, {})
    out: list[Item] = []
    for i in items:
        p = w.pickers[i.pid]
        old = booked.get(i.pid)
        if old is not None:
            if not i.exit_ and d * (i.to - old) > EPS:
                out.append(i)
            continue
        if p.phase is P.EXCHANGING or p.rest_remaining_s > 0.0:
            continue
        if not force.isdisjoint((i.pid, *i.group)):
            now = True
        elif i.exit_:
            now = arrived or ask.ask_exit(gate)
        elif ru.regime == 3:
            now = ask.ask_solo(gate + i.run_m, v, LEAD_S)
        else:
            now = ask.ask_pair(gate + i.run_m, v, i.walk_m, ru.walk, LEAD_S)
        if now:
            out.append(i)
    return out


def not_yet_s(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float, ask_target: bool) -> float:
    """入口 y0 にいる台が頼む人のうち、台がその人の横に着く頃にも、まだ休憩・交換の途中の人のために、台が入口で待つ秒
    （残り − 着くまでの走る時間。入口の枕地へ出てもらう人は、残り + 枕地へ歩く時間。何人もいれば、いちばん長い人。
    いなければ 0。(h5)「着く頃に通れない間は、入口で待つ」）。"""
    out = 0.0
    items = plan(w, tr, rid, k, y0, y1, frozenset(), ask_target, strict=False) or []
    for i in items:
        p = w.pickers[i.pid]
        rest = p.busy_s if p.phase is P.EXCHANGING else p.rest_remaining_s
        if rest > 0.0:
            out = max(out, rest + i.walk_m / tr.rules.walk if i.exit_
                      else ask.exchange_delay(rest, i.run_m, tr.rules.speeds[rid]))
    return out


__all__ = ["Item", "due_items", "not_yet_s", "plan"]
