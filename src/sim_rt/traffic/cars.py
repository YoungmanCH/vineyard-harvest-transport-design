"""すれ違いと混雑（cea15。作り直し B）: 台の動き。

毎 tick、台ごとに「行き先の点 D（通路の中心の線の上か、枕地の上）」を 1 つ決め（early.job_of）、D への道（route.way）を
進む（_go）。進む時は、通路の中の足ごとに、横の範囲へ新しく入る人・箱・台の組を幅の式で見て、通れなければ
手前で止まる（_sweep。仕組み 1）。止まった訳が人なら、道を空けてもらう（asks.ask_ahead・ask_now。仕組み 5: 決めたら続ける）。
満杯前に出た台の D は、相手がこれから摘む範囲から、横の範囲より離れた所（仕組み 6。early._early）。
"""
from __future__ import annotations

from dataclasses import replace

from ...domain import geometry
from ...domain.models.field import Coordinate
from .. import kinematics as kin

from . import decide, fleet, use_ask, use_cut_in, use_record, use_wait_est
from .asks import _reask, ask_ahead, ask_at_gate, ask_now
from .core import mate, moved
from .base import CLEAR, Job, _settle, _xc
from .est import car_wait
from . import early
from .early import hand_over, job_of, note_outside
from . import route
from ..state import P, R, World
from .core import (Ahead, EPS, FREE, HARD_CAR, HARD_CRATE, HARD_PERSON, INF, YIELD, _STOPS, Key, TrafficState,
                   fill_s, judge, key_of, occ, people_in)

# ===== 通路の中を進む（仕組み 1） =====
def _exempt(w: World, tr: TrafficState, rid: int, k: Key, y0: float, d: float, y_end: float
            ) -> tuple[set[int], set[int]]:
    """(h1) 見ない相手: 向かう相手／受け渡した相手から離れる向き／回収する箱と並ぶ箱・積んだ所から離れる向き。"""
    r = w.robots[rid]
    ru = tr.rules
    band = ru.band(rid)
    ppl = {pid for pid in tr.served.get(rid, set()) if d * (w.pickers[pid].pos[1] - y0) <= EPS}
    if mate(r) is not None and r.phase is R.TO_PICKUP:
        py = w.pickers[r.serving].pos
        over = key_of(ru, w.lane_pitch, py) == k and d * (py[1] - y0) >= -band - EPS and d * (y_end - py[1]) > EPS
        if not over:                                       # 道が相手を通り越す時は、横を離れるまで、ほかの人と同じに見る
            ppl.add(r.serving)
    spots = []
    if r.target is not None and key_of(ru, w.lane_pitch, r.target.pos) == k:
        spots.append(r.target.pos[1])
    ld = tr.loaded.get(rid)
    if ld is not None and ld[0] == k and d * (ld[1] - y0) <= EPS:
        spots.append(ld[1])
    crs = {g.cid for g in w.ground if key_of(ru, w.lane_pitch, g.pos) == k
           and any(abs(g.pos[1] - y) <= band + EPS for y in spots)}
    return ppl, crs


def _sweep(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float, y_end: float | None = None,
           dry: bool = False
           ) -> tuple[float, str | None, list[int], list[float], list[int], float]:
    """通路 k の中を、中心が y0 から y1 へ進む時に、進める所の y・止まる訳（person・crate・car）・止めている組の
    人・その組の箱の y・止めた組の台・通れないと見た中心の y。横の範囲に新しく入る人・箱・台ごとに、その時に横にいる組を幅の式で見る。初めから横に
    いる組が通れない時は、先に組の人・箱・台がいれば進まない（後ろだけなら、離れる向きなので進む）。"""
    ru = tr.rules
    r = w.robots[rid]
    band, size = ru.band(rid), ru.sizes[rid]
    d = 1.0 if y1 >= y0 else -1.0
    c = _xc(w, k)
    pex, cex = _exempt(w, tr, rid, k, y0, d, y1 if y_end is None else y_end)
    ppl = [(pid, w.pickers[pid].pos[1], w.pickers[pid].pos[0] > c)
           for pid in people_in(w, tr, k) if pid not in pex]
    crs = [(g.pos[1], g.pos[0] > c) for g in w.ground
           if key_of(ru, w.lane_pitch, g.pos) == k and g.cid not in cex]
    cars = fleet.cars_in(w, tr, rid, k)
    limit = y1

    def group(cy: float) -> tuple[int, list[int], list[float], list[int]]:
        gp = [(pid, s) for pid, y, s in ppl if abs(y - cy) <= band + EPS]
        gc = [(y, s) for y, s in crs if abs(y - cy) <= band + EPS]
        ys = [w.pickers[pid].pos[1] for pid, _ in gp] + [y for y, _ in gc]
        qs = fleet.beside(tr, cars, cy, ys, rid)           # (h11)(h14) 並ぶ台
        extra = fleet.extra_width(tr, qs)
        j = judge(tr, rid, [s for _, s in gp], [s for _, s in gc], extra)
        if qs and j >= HARD_PERSON and judge(tr, rid, [s for _, s in gp], [s for _, s in gc]) < HARD_PERSON:
            j = HARD_CAR
        sq = fleet.crowded(w, tr, rid, k, cy)              # (h11)(h12) 並ぶ台のために幅が取れなくなる
        if sq and judge(tr, rid, [s for _, s in gp], [s for _, s in gc]) < HARD_PERSON:
            j, qs = HARD_CAR, sorted(set(qs) | set(sq))
        return j, [pid for pid, _ in gp], [y for y, _ in gc], qs

    def out(y: float, j: int, who: list[int], gy: list[float], qs: list[int], ed: float
            ) -> tuple[float, str, list[int], list[float], list[int], float]:
        return y, "car" if j == HARD_CAR else "crate" if j == HARD_CRATE else "person", who, gy, qs, ed

    def aside(who: list[int]) -> None:
        """(h3) 寄れば通れる組の人は、みなよける（1 台が横を通る間に 1 回。覚えは、台が横を離れるまで: core）。"""
        for pid in who:
            seen = tr.contacts.setdefault(rid, set())
            if pid not in seen:
                seen.add(pid)
                tr.n_yield[pid] += 1
                if w.pickers[pid].phase in _STOPS:
                    tr.hold_s[pid] = ru.yield_time

    by: list[int] = []                                     # この tick に進めた時に、よける人（止まる tick は、よけない）
    j, who, gy, qs = group(y0)
    if (j == YIELD and not dry and abs(y1 - y0) > EPS
            and any(d * (y - y0) > EPS for pid, y, _ in ppl if pid in who)):
        by += who                                          # (h3) 動き出す時に、もう横の範囲にいて、先の側に人のいる組
    if j >= HARD_PERSON:
        front = ([y for pid, y, _ in ppl if pid in who and d * (y - y0) > EPS]
                 + [y for y in gy if d * (y - y0) > EPS]
                 + [yq for q, yq, _ in cars if q in qs and d * (yq - y0) > EPS])
        if front:
            return out(y0, j, who, gy, qs, y0)
    events = sorted({d * (y - d * band) for _, y, _ in ppl} | {d * (y - d * band) for y, _ in crs}
                    | {d * (yq - d * reach) for _, yq, reach in cars})
    if cars:                                               # (h11) 並ぶ台がいれば、見ない相手（(h1) の 3 つ）の横に入る所でも見る
        seen = [w.pickers[q].pos[1] for q in pex if q in people_in(w, tr, k)]
        seen += [g.pos[1] for g in w.ground if g.cid in cex and key_of(ru, w.lane_pitch, g.pos) == k]
        events = sorted({*events, *(d * (y - d * band) for y in seen)})
    for e in events:
        cy = d * e
        if d * (cy - y0) <= EPS or d * (cy - limit) > EPS:
            continue
        j, who, gy, qs = group(cy + d * 1e-6)
        if j >= HARD_PERSON:
            return out(y0, j, who, gy, qs, cy + d * 1e-6)     # (h5) この tick に進む範囲に通れない組: その場で止まる
        if j == YIELD and not dry:                           # dry: 見るだけ（よけた数えを書かない）
            by += who
    aside(by)
    return limit, None, [], [], [], limit


# ===== 進む =====
def _first_aisle(w: World, tr: TrafficState, rid: int, pts: list[Coordinate]) -> tuple[Key, float, float] | None:
    """枕地にいる台が、道 pts で、今の枕地から初めに入る通路と、その中の (入る y, 進む先の y)。無ければ None。"""
    if tr.at.get(rid) is not None:
        return None
    for a, b in zip(pts, pts[1:]):
        if abs(a[1] - b[1]) > EPS:
            k = key_of(tr.rules, w.lane_pitch, ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))
            return None if k is None else (k, a[1], b[1])
    return None


def _held_s(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y_end: float, who: list[int],
            crate_ys: list[float], booked: frozenset[int]) -> float:
    """(h15) 人 who・箱のために止まった台が、止まっている時間の見込み: 止まった時に選んだ方（道を空けてもらうなら、
    頼んだ人が歩き終えるまで。待つなら (h9)）。止まり続ける間は、止まった時の値のまま（1 tick 止まらなければ、
    出し直す）。途中で新しく頼んだ tick は、選んだ方が替わったので、出し直す。booked は、tick の頭に頼んであった人。"""
    asked = {q: to for q, to in tr.asking.get(rid, {}).items() if q in who}
    old = tr.wait_est.get(rid)
    if old is not None and old[1] == tr.tick - 1 and booked.issuperset(asked):
        return old[0]
    if asked:
        return max(abs(to - w.pickers[q].pos[1]) for q, to in asked.items()) / tr.rules.walk
    d, c, band = (1.0 if y_end >= y0 else -1.0), _xc(w, k), tr.rules.band(rid)
    pex, cex = _exempt(w, tr, rid, k, y0, d, y_end)   # (h9) ② 道の先の人・箱みな（見ない相手は _sweep と同じ）
    seen = [(use_wait_est.seen_at(w, tr, rid, k, q, y0, y_end, 0.0), w.pickers[q].pos[0] > c, True)
            for q in people_in(w, tr, k) if q not in pex]
    seen += [(g.pos[1], g.pos[0] > c, False) for g in w.ground
             if g.cid not in cex and key_of(tr.rules, w.lane_pitch, g.pos) == k]
    beyond = [(y, s, man) for y, s, man in seen
              if y is not None and -band - EPS <= d * (y - y0) <= abs(y_end - y0) + band + EPS]
    r = w.robots[rid]
    to = mate(r) if r.phase is R.TO_PICKUP else None   # 組の中の向かう相手（loss.leg と同じ。一覧 73）
    return use_wait_est.group_wait_s(w, tr, rid, k, y0, y_end, who, crate_ys, beyond, to)


def _leg_end(pos: Coordinate, line: Sequence[Coordinate]) -> float:
    """(p4) 今いる通路の中で、今の足が終わる y: 道の折れ線 line を、今の位置 pos の x のまま進む所まで。回って同じ
    通路へ入り直す道なら、出る枕地（入り直した後の行き先ではない）。"""
    end = pos[1]
    for q in line[1:]:
        if abs(q[0] - pos[0]) > EPS:
            break
        end = q[1]
    return end


def _go(w: World, tr: TrafficState, rid: int, job: Job, step: float, secs: float,
        opts: list[route.Opt] | None = None, spare: float = 0.0) -> tuple[Coordinate, Coordinate]:
    """道に沿って step だけ進む（secs は使える秒。うち spare は、残りの道が短くて、走りに使い切れない秒）。止まった訳ごとに、待った秒と回数を数える（(m1)）。返すのは (進んだ後の位置,
    選んだ道の行き先の点)。"""
    ru = tr.rules
    r = w.robots[rid]
    lp = w.lane_pitch
    v = ru.speeds[rid]
    booked = frozenset(tr.asking.get(rid, {}))             # tick の頭に、もう頼んである人
    at0, pos0 = tr.at.get(rid), r.pos                      # tick の頭にいた通路と位置（(h5) 進み始めたか）
    opt = route.way(w, tr, rid, job, opts=opts)            # 道は、選ぶ所（decide）で選ぶ
    pts = list(opt.pts)
    D = opt.line[-1]
    use_record.route(w, tr, rid, D if job.near is None else (D[0], job.near[0]), pts)   # 寄る相手のいる通路で数える
    kd = key_of(ru, lp, D)
    # 枕地にいる台が、この道で初めに入る通路。入口で待つ道（opt.hold）では pts が入口で切れているので、切る前の道
    # （opt.line）で見る: 入口で待つ間も、その通路へ入る道のまま（(p4)「その人が出るまで、乗り物は入口で待つ」・入口の
    # 枕地へ出た人は、台が入口を通り過ぎるまで枕地で待つ。一覧 64）
    gate = _first_aisle(w, tr, rid, list(opt.line)) if job.ask else None
    if gate is not None:
        _reask(w, tr, rid, gate[2], gate[0])
        if fleet.gate_clear(w, tr, rid, gate[0]):          # (h6) 枕地を走る間も、頼む時が来た人に頼む
            ask_ahead(w, tr, rid, *gate, job.ask_target, gate[0] in opt.asks)
    else:
        _reask(w, tr, rid, _leg_end(r.pos, opt.line) if kd is not None and kd == tr.at.get(rid) else
               (pts[1][1] if len(pts) > 1 and tr.at.get(rid) is not None else None))
    route_pts = pts
    spot: Coordinate | None = None                         # (l3) 入口の手前で並ぶ所
    if tr.at.get(rid) is None:
        for a, b in zip(opt.line, opt.line[1:]):           # 入口で人を待つ台も、並ぶ（(l2)）ので、切る前の道で見る
            kb = key_of(ru, lp, ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)) if abs(a[0] - b[0]) <= EPS else None
            if kb is not None:
                spot = fleet.queue_spot(w, tr, rid, kb, a)
                if spot is not None and geometry.distance(spot, a) <= EPS:
                    spot = None                            # 先頭: 今までどおり、入口で gate_ok
                break
            if abs(a[1] - b[1]) > EPS:
                break
    if spot is not None:
        pts = [r.pos, spot]
    pos, remain, cause = r.pos, step, None
    late_s = 0.0                                           # (p5) 入口で、まだ頼めない人（休憩・交換）を待つ秒
    stopped_by: list[int] = []
    stop_at: tuple[Key, float] | None = None              # 進めなかった (通路, 中心の y)
    for nxt in pts[1:]:
        if remain <= EPS:
            break
        seg = geometry.distance(pos, nxt)
        if seg <= EPS:
            continue
        mid = ((pos[0] + nxt[0]) / 2.0, (pos[1] + nxt[1]) / 2.0)
        k = key_of(ru, lp, mid) if abs(pos[0] - nxt[0]) <= EPS else None
        if k is None:                                      # 枕地の上
            if tr.at.get(rid) is not None:
                _settle(tr, rid, None)
            f = min(1.0, remain / seg)
            pos = nxt if f >= 1.0 else (pos[0] + (nxt[0] - pos[0]) * f, pos[1] + (nxt[1] - pos[1]) * f)
            remain -= min(remain, seg)
            continue
        if tr.at.get(rid) != k:
            if not fleet.gate_ok(w, tr, rid, k):
                cause = "aisle"
                break
            if job.ask and ask_at_gate(w, tr, rid, k, pos[1], nxt[1], job.ask_target, k in opt.asks):
                cause = "person"                           # (p4) 入口の枕地へ出てもらう人が出るまで、入口で待つ
                late_s = use_ask.not_yet_s(w, tr, rid, k, pos[1], nxt[1], job.ask_target)   # 休憩・交換の途中の人
                break
        d = 1.0 if nxt[1] >= pos[1] else -1.0
        y1 = pos[1] + d * min(remain, seg)
        if job.ask:                                        # (h6) 頼む時が来た人に、道を空けてもらう
            ask_ahead(w, tr, rid, k, pos[1], nxt[1], job.ask_target, k in opt.asks)
        ys, why, who, gy, stopped_by, hit_y = _sweep(w, tr, rid, k, pos[1], y1, nxt[1])
        if tr.at.get(rid) != k and (why is None or abs(ys - pos[1]) > EPS):
            _settle(tr, rid, k)                            # 入口の点で止められた台は、入らない（待つ順も残る。(l2)）
        remain -= abs(ys - pos[1])
        pos = (pos[0], ys)
        if why is not None:
            cause = why
            stop_at = (k, hit_y)
            if why == "person" and job.ask and (k in opt.asks or any(q in tr.asking.get(rid, {}) for q in who)):
                ask_now(w, tr, rid, k, pos[1], nxt[1], job.ask_target, frozenset(who), k in opt.asks)
            if why != "car":                               # (h15) 止めている台の見込みに、fleet が足す（頼んだ後に出す）
                tr.wait_est[rid] = (_held_s(w, tr, rid, k, pos[1], nxt[1], who, gy, booked), tr.tick)
                tr.held_by[rid] = (tr.tick, tuple(who) if why == "person" else ())   # cea15 F30 (7): 箱だけで通れない時は、人がどいても通れない
            break
        if abs(ys - nxt[1]) <= EPS:
            pos = nxt
            if key_of(ru, lp, nxt) is None:
                _settle(tr, rid, None)
                decide.release(tr, rid, "spot")
    if key_of(ru, lp, pos) is None and tr.at.get(rid) is not None and pos[1] in (0.0, ru.height):
        _settle(tr, rid, None)
    if (cause is None and spot is None and opt.hold is not None and remain > EPS
            and geometry.distance(pos, pts[-1]) <= EPS):
        cause = opt.hold                                   # (h5) 入口で待つ（着いた tick は数えない）
        gate_k = _first_aisle(w, tr, rid, list(opt.line))
        if gate_k is not None:
            fleet.gate_ok(w, tr, rid, gate_k[0])           # (l2) 人を待つ間も、待つ順に入る
    route.entered(tr, rid, opt, at0, geometry.distance(pos0, pos) > EPS)
    if spot is not None and cause is None and geometry.distance(pos, spot) <= EPS:
        cause = "aisle"                                    # 並ぶ所で待つ秒は、入口の待ちに数える
    if opt.hold is not None and spot is None and tr.asking.get(rid):
        # 入口で待つ道を選んだ間も、頼んだ人がいれば、入口で道を空けてもらっている台（(p5)「入口で道を空けてもらって
        # いる台は、行く手を持つ」）: 行く手は、切る前の道で見る（切った道では、行く手が無くなり、頼みが 1 tick で
        # 切れて、枕地へ出た人が戻る。一覧 64）
        route_pts = list(opt.line)
    ah = use_cut_in.ahead_of(w, tr, rid, route_pts, pos, cause, max(late_s, _start_s(w, tr, rid, pos[1])))   # (p5) 行く手
    tr.plan.setdefault(rid, {})["job"] = job               # (p5) 人の側が、失う時間を出す時に読む（cut_loss）
    if ah is None:
        tr.path.pop(rid, None)
    else:
        tr.path[rid] = ah
    lost = spare + (secs - spare) * remain / step if (cause is not None and step > EPS) else 0.0
    arrived = geometry.distance(pos, D) <= 1e-6
    if job.early and (cause in (None, "person") or arrived):
        tr.early[rid] = secs * remain / step if step > EPS else 0.0      # 満杯を待つ秒（混雑の待ちに入れない）
        if cause == "person":
            tr.cause[rid] = ("person", tr.tick)
        moved(w, tr, rid, w.robots[rid].pos, pos)            # (m2) 動いた道の横を、今の位置で数える
        return pos, D
    if cause is not None:
        first = tr.cause.get(rid, ("", -9)) != (cause, tr.tick - 1)
        memo0 = tr.plan.get(rid, {}).get("person_wait")
        tr.lost_now[rid] = (tr.tick, cause, lost, first, tr.cause.get(rid), memo0)   # 一覧 112: 受け渡しに回したら外す
        if cause == "aisle":
            tr.aisle_wait_s[rid] += lost
            if w.robots[rid].was_second:                 # cea15 F20 (11b): 2 台めから 1 台めになった台の入口の待ち
                w.robots[rid].aisle_wait_after_second_s += lost
            tr.n_aisle_waits += int(first)
        elif cause == "car":
            if stop_at is not None:
                fleet.car_stopped(w, tr, rid, stop_at[0], stop_at[1], stopped_by)
            tr.vehicle_wait_s[rid] += lost
            tr.n_vehicle_waits += int(first)
        else:
            tr.person_wait_s[rid] += lost
            memo = tr.plan.setdefault(rid, {})               # (m1) 続けて止まった 1 回は、秒を足した tick の続きで見る
            tr.n_person_waits += int(memo.get("person_wait") != tr.tick - 1)
            memo["person_wait"] = tr.tick
        tr.cause[rid] = (cause, tr.tick)
    moved(w, tr, rid, w.robots[rid].pos, pos)
    return pos, D


def cut_loss(w: World, tr: TrafficState, rid: int, pid: int, y_person: float, left: bool) -> float:
    """(p5) 人 pid が、台 rid の行く手の y_person（左の面なら left）に立つと、台が失う時間 [s] =
    (h5) で選ぶ道の見込みの、人が入る前と後の差。どちらも、台の今の行き先への道の候補（待つ・回る・道を空けてもらう）の
    いちばん小さい見込み。入る前から ∞ なら −∞（失う時間は増えないので、人は入る。(p5)）。"""
    ru = tr.rules
    ah = tr.path.get(rid)
    if ah is None or ru.regime == 1:
        return 0.0
    job = tr.plan.get(rid, {}).get("job")                  # 台が、前の tick に走っていた行き先
    if not isinstance(job, Job):
        job = Job((_xc(w, ah.k), ah.y_end))
    before = _forecast(ru.speeds[rid], route.ways(w, tr, rid, job))
    if before == INF:
        return -INF
    return max(0.0, _forecast(ru.speeds[rid], route.ways(w, tr, rid, job, (pid, y_person, left, ah.k))) - before)


def _forecast(v: float, ways: list[route.Opt]) -> float:
    """選ぶ道（見込みのいちばん小さい候補）の、(h5) の見込み = 道のり ÷ 速さ + 失う時間。(h7) の「足す」戻る時間は
    入れない（人が待つ時間の側も、台が用の後に戻る分は数えないので）。"""
    o = min(ways, key=lambda q: q.cand.cost_s)
    if o.cand.cost_s == INF:
        return INF
    return sum(geometry.distance(p, q) for p, q in zip(o.line, o.line[1:])) / v + o.cand.loss_s


def _start_s(w: World, tr: TrafficState, rid: int, y0: float) -> float:
    """(p5) 入口 y0 で道を空けてもらっている台が、動き出すまでの秒: 頼んだ人が、入口の枕地へ出るか（(p4)）、先へ
    歩いて台の横の範囲から出るまで。何人もいれば、いちばん遅い人。"""
    ru = tr.rules
    band = ru.band(rid)
    left = [abs(w.pickers[q].pos[1] - to) if abs(to - y0) <= EPS else band - abs(w.pickers[q].pos[1] - y0)
            for q, to in tr.asking.get(rid, {}).items()]
    return max([0.0, *left]) / ru.walk


def _reverse_extra(w: World, tr: TrafficState, rid: int, job: Job, line: Sequence[Coordinate],
                   up: bool) -> float:
    """(h15) 通路の中で、ほかの台のために止まった台が、進む向きと反対の枕地へ出て、別の道で行く時に、
    余分にかかる時間 [s]（car_wait.detour_extra: 候補の見込みの最小 − 今の道の見込み）。

    候補も、今の道（line。行き先までの全部。入口で切らない）も、道の選び（(h5)(h8)）と同じ物を使う（route.ways に、
    並べる折れ線を渡す）。今の道の見込みには、今いる通路の残りで失う時間だけを入れない（Opt.ahead_s）。(h7) の
    戻る時間は、どちらにも入れない。"""
    v, back = tr.rules.speeds[rid], 0.0 if up else tr.rules.height
    free = replace(job, ask=True, must_ask=False,          # 今の道で選んだ通り方は、見込みに効かせない（(h5) 小さい方）
                   straight=False)                         # 余分を出す時だけ、全部の道を並べる（引き返す台も。一覧 101）

    def current(p: list[Coordinate]) -> bool:
        return len(p) == len(line) and all(geometry.distance(a, b) <= EPS for a, b in zip(p, line))
    best = min([_forecast(v, [o]) for o in route.ways(
        w, tr, rid, free, only=lambda p: len(p) > 1 and abs(p[1][1] - back) <= EPS)], default=INF)
    if best == INF:                                        # 別の道が無い（今の道の先も ∞ の時に、∞ − ∞ にしない）
        return INF
    ahead = min(o.ahead_s for o in route.ways(w, tr, rid, free, only=current))
    now = sum(geometry.distance(a, b) for a, b in zip(line, line[1:])) / v + ahead
    return car_wait.detour_extra([best], now)


def _ring(w: World, tr: TrafficState, rid: int, job: Job, step: float,
          opts: list[route.Opt] | None = None) -> Job:
    """(h13) 輪を解くために通路を空ける台は、その枕地が行き先になる（決めるのは fleet.retreat）。step は、この tick に
    進む道のり。その 1 歩（_go と同じ範囲）が、今、台のために止まる時だけ、空けるかを見る。"""
    if rid not in tr.back:                                 # 台のために止まっていない台は、輪を見ない（fleet.retreat が
        mine = tr.car_hold.get(rid)                        # None を返す条件と同じ。見込みを作らずに抜ける。速さだけ）
        if mine is None or mine.seen != tr.tick - 1 or not mine.in_aisle:
            return job
    k = tr.at.get(rid)
    up: bool | None = None
    extra, clear_now = INF, False
    now: tuple[float, list[int]] | None = None
    if k is not None:
        y = w.robots[rid].pos[1]
        if rid not in tr.back:
            opt = route.way(w, tr, rid, job, dry=True, opts=opts)
            pts = list(opt.pts)
            up = len(pts) > 1 and pts[1][1] > y
            y1 = next((p[1] for p in pts[1:] if abs(p[1] - y) > EPS), y)
            hit = _sweep(w, tr, rid, k, y, y + max(-step, min(step, y1 - y)), y1, True)
            if hit[1] != "car":                            # 台はもう止めていない（通れる・人や箱のために止まる）
                return job
            now = (hit[5], hit[4])
            extra = _reverse_extra(w, tr, rid, job, opt.line, up)
        else:
            # (h13) 後退の途中: 元の道（今いる通路の残り全部。行き先がこの通路なら行き先まで、でなければ、後退と
            # 反対の端まで）が、今の位置から、人・箱でも台でも止まらずに通れるなら、後退をやめる
            y_end = route.rest_end(w, tr, job, k, y, tr.back[rid][1])
            clear_now = _sweep(w, tr, rid, k, y, y_end, None, True)[1] is None
    if job.straight and now is not None:
        # (h10)(h15) 引き返して渡すと決めた台（一覧 101）: 輪の後退は、今のまま（余分を見ない比べ）。輪でなく、(h15) の比べで
        # 回る方が短ければ、出る道を選び、「出続ける」と決めた事にする（1 回の受け渡しで 1 回まで。early.go_around）
        e = fleet.retreat(w, tr, rid, up, INF, clear_now, now)
        if e is None and not early.went_around(tr, rid):
            e = fleet.retreat(w, tr, rid, up, extra, clear_now, now)
            if e is not None:
                early.go_around(w, tr, rid, tr.at.get(rid), e)
    else:
        e = fleet.retreat(w, tr, rid, up, extra, clear_now, now)
    k = tr.at.get(rid)
    if e is None or k is None:
        return job
    return Job((_xc(w, k), e), None, False, True)       # (h5) 引き返す途中も、待つ・回る・道を空けてもらうを同じに比べる


def drive(w: World, rid: int, target: Coordinate, step: float, stop: float = 0.0,
          secs: float | None = None, spare: float = 0.0) -> tuple[Coordinate, bool]:
    """kin.advance の代わり（棚は kin.advance そのもの。traffic の無い世界では呼ばれない）。"""
    tr = w.traffic
    assert tr is not None                                  # traffic の無い世界は、agents の側で先に分かれる
    r = w.robots[rid]
    if not tr.rules.people:                                # (x4) 棚: 乗り物の移動は土台のまま
        return kin.advance(r.pos, target, w.field.H, step, w.vehicle_pitch)
    job0 = job_of(w, tr, rid, target, stop)
    opts = route.ways(w, tr, rid, job0)                    # 候補は 1 度だけ並べる（輪の確かめと、進む時で同じ物）
    job = _ring(w, tr, rid, job0, step, opts)
    pos, D = _go(w, tr, rid, job, step, (tr.dt if secs is None else secs) + spare,
                 opts if job is job0 else None, spare=spare)
    return pos, job is job0 and geometry.distance(pos, D) <= 1e-6


def drive_for(w: World, rid: int, target: Coordinate, speed: float, budget: float
              ) -> tuple[Coordinate, bool, float]:
    """kin.move_for の代わり。着かなければ budget を全部使う。"""
    tr = w.traffic
    assert tr is not None
    r = w.robots[rid]
    if not tr.rules.people:                                # (x4) 棚: 乗り物の移動は土台のまま
        return kin.move_for(r.pos, target, w.field.H, speed, budget, w.vehicle_pitch)
    note_outside(w, tr, rid)                               # (h10) 戻る途中で呼び戻された時、枕地から入った台と分かるように
    job0 = Job(target)
    opts = route.ways(w, tr, rid, job0)
    job = _ring(w, tr, rid, job0, speed * budget, opts)
    if job is not job0:
        opts = route.ways(w, tr, rid, job)
    line = route.way(w, tr, rid, job, dry=True, opts=opts).line
    full = sum(geometry.distance(a, b) for a, b in zip(line, line[1:]))
    pos = _go(w, tr, rid, job, speed * budget, budget, opts)[0]
    if geometry.distance(pos, target) <= EPS and geometry.distance(job.D, target) <= 1e-6:   # 一覧 111: 着くのは、
        return target, True, min(budget, full / speed)     # 走れる道のりの中で行き先に届いた時だけ（kin.advance と同じ 1e-9）
    return pos, False, budget


def must_leave(w: World, rid: int, target: Coordinate) -> bool:
    """台 rid の行き先（job_of）が、今の位置と違うか（agents._pickup が、止まる距離の中でも動かすために読む）。"""
    tr = w.traffic
    assert tr is not None
    r = w.robots[rid]
    if not tr.rules.people:                                # (x4) 棚
        return False
    job = job_of(w, tr, rid, target, w.pickup_radius)
    return geometry.distance(r.pos, job.D) > 1e-6


__all__ = ["Job", "cut_loss", "drive", "drive_for", "hand_over", "job_of", "must_leave", "FREE"]
