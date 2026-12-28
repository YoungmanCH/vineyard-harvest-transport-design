"""記録 27 列の数え方（単位 est/record.py）を、世界と状態から呼ぶ所（実装 B。要件 (m1)(m2)(p2)）。

core.py・cars.py・fleet.py が、ここの関数を 1 行で呼ぶ。
覚え（歩けた tick の数・前に選んだ入口など）は、TrafficState に `use_record` の名前で 1 つだけ載せる（vars(tr)）。書き手 daily-command-list-00（2026-12-22）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ...domain import geometry
from ...domain.models.field import Coordinate
from ..state import P, R, World
from .est import record

if TYPE_CHECKING:
    from .core import TrafficState

EPS = 1e-9
MERGE_TICKS = 2                 # (m1) 歩けた tick が 2 以下で、また止められた時は、同じ 1 回
RECENT = 1                      # 「前の tick に止まった」と見る tick の差
Dest = tuple[str, int | None, int | None]        # 行き先（台の相・向かう相手・回収する箱）


@dataclass
class RouteMemo:
    """台 1 台の、行き先が同じ間の覚え（遠回り・引き返しの数え分け）。"""
    dest: Dest
    outs: set[record.Gate] = field(default_factory=set)    # もう選んだ、通路を出る枕地（通路, 端）
    intos: set[record.Gate] = field(default_factory=set)   # もう選んだ入口・渡る通路（通路, 端）
    retreats: dict[int, record.Cause] = field(default_factory=dict)   # 引き返し・後退を数えた通路 → 原因


@dataclass
class Memo:
    walked: dict[int, int] = field(default_factory=dict)        # 人 → 止められた後、歩けた tick の数
    pos: dict[int, Coordinate] = field(default_factory=dict)    # 人 → 前の tick の頭の位置
    routes: dict[int, RouteMemo] = field(default_factory=dict)  # 台 → 道の覚え
    served: dict[int, set[int]] = field(default_factory=dict)
    # ↑ 台 → 受け渡した相手（通路を出るか、次の用に替わるまで。tr.served は、横の範囲を離れると消える）
    heading: dict[int, tuple[int, int]] = field(default_factory=dict)
    # ↑ 台 → (通路, 向き +1・−1)。その通路で前に進もうとした向き。台の動きの事実なので、行き先が
    #   変わっても消さない（受け渡しの後に来た側へ出る時、「向きを変えた」と分かるように）


def memo(tr: TrafficState) -> Memo:
    m = vars(tr).get("use_record")
    if not isinstance(m, Memo):
        m = Memo()
        vars(tr)["use_record"] = m
    return m


# ===== 人の側（(p2)。core._lost の代わり） =====
def person_lost(w: World, tr: TrafficState, pid: int, dt: float, way: bool) -> None:
    """人 pid が、乗り物のために失った dt 秒を数える（相は進めない）。way = 道を空けた（歩く・待つ・戻る）秒。

    ロボットを待っている人は、相を「待ち」のまま（「よける」に足さない）、道を空けた秒も列に足さない。
    手前で待った回数は、歩けた tick が 2 以下でまた止められた時は、同じ 1 回。
    """
    p = w.pickers[pid]
    waiting = p.phase is P.WAITING
    if record.lost_phase(waiting) == "yield":
        p.phase_s[P.YIELD] += dt
    if way:
        tr.make_way_s[pid] += record.make_way_seconds(dt, waiting)
    else:
        m = memo(tr)
        tr.n_person_blocks += record.block_count(m.walked.get(pid), MERGE_TICKS)
        tr.person_block_s[pid] += dt
        nxt = record.walked_next(m.walked.get(pid), True, False)
        assert nxt is not None
        m.walked[pid] = nxt
        m.pos[pid] = p.pos                       # 歩いて着いた残りの秒で止められた tick は、「歩けた tick」に数えない
    tr.blocked_tick[pid] = tr.tick


def step_back(w: World, tr: TrafficState, pid: int) -> int:
    """道を空けた回数に足す数: 頼まれて、元の位置から初めの 1 歩を動く時に 1（元の位置へ戻り終えるまでは 0）。

    core.blocked の、その 1 歩で位置を替える前に呼ぶ。動けなかった tick は呼ばない。ロボットを待っている人も数える。
    """
    return record.make_way_count(True, geometry.distance(w.pickers[pid].pos, tr.displaced[pid]) > EPS)


def handed(tr: TrafficState, rid: int, pid: int) -> None:
    """台 rid が人 pid と受け渡した（core.handed が呼ぶ）。引き返しの列を分ける時に読む。"""
    memo(tr).served.setdefault(rid, set()).add(pid)


def tick(w: World, tr: TrafficState) -> None:
    """毎 tick 1 回（core.begin_tick の終わり）: 人ごとに、歩けた tick の数を進める。受け渡した相手の覚えは、
    台が通路を出たか、次の用（相手・箱）に替わったら消す（積んだ所の覚え tr.loaded と同じ）。

    前の tick の頭から位置が変わった人だけ 1 足す。摘んでいた人（位置が同じ）は、そのまま。
    止められた tick は、person_lost が 0 に戻している（止められた人は位置が変わらない）。
    """
    from .core import mate
    m = memo(tr)
    for rid in list(m.served):
        r = w.robots[rid]
        if tr.at.get(rid) is None or mate(r) is not None or r.target is not None:
            del m.served[rid]
    for pid, p in enumerate(w.pickers):
        old = m.pos.get(pid)
        m.pos[pid] = p.pos
        if old is None or pid not in m.walked:
            continue
        moved = geometry.distance(old, p.pos) > EPS
        nxt = record.walked_next(m.walked[pid], False, moved)
        assert nxt is not None
        m.walked[pid] = nxt


# ===== 台の側（(m1) 遠回り・引き返しの数え分け。cars._go が、道を出した後に呼ぶ） =====
def _end_i(tr: TrafficState, y: float) -> int:
    return 0 if y <= tr.rules.height / 2.0 else 1


def _base_end(tr: TrafficState, y0: float, y_to: float) -> int:
    """土台の道（いちばん近い道）で、通路の中の y_to へ入る枕地（同じなら y = 0 の側）。"""
    h = tr.rules.height
    return 0 if y0 + y_to <= (h - y0) + (h - y_to) + EPS else 1


def _base_cross(w: World, tr: TrafficState, x0: float, x1: float) -> int:
    """土台の道で、枕地から反対の枕地へ渡る通路（道のりの短い通路。同じなら近い通路、番号の若い通路）。"""
    lp = w.lane_pitch
    n = int(round(w.field.W / tr.rules.pitch))
    best: tuple[float, float, int] | None = None
    for k in range(0, n + 1):
        x = geometry.lane_center(k, lp)
        if not -EPS <= x <= w.field.W + EPS:
            continue
        key = (round(abs(x0 - x) + abs(x - x1), 6), round(abs(x - x0), 6), k)
        if best is None or key < best:
            best = key
    assert best is not None
    return best[2]


def _lost_ahead(w: World, tr: TrafficState, rid: int, k: int, y0: float, y1: float
                ) -> record.Cause | None:
    """通路 k の残り（y0 → y1）に、人・箱のために失う時間があるか（無ければ None）。

    前の tick に人・箱で止まった台か、その道で通路で失う時間の見込み（loss.leg）に、通れない組がある時。
    箱だけで通れない組が有れば "crate"（(h5) の後退。人は、その組を解けない）、そのほかは "person"。
    """
    from . import loss                           # loss は core を読むので、ここで読む
    from .core import key_of
    why, at = tr.cause.get(rid, ("", -9))
    recent = why if at >= tr.tick - RECENT else ""
    if recent == "crate":
        return "crate"
    if recent == "person" and not any(key_of(tr.rules, w.lane_pitch, g.pos) == k for g in w.ground):
        return "person"                          # 箱の無い通路（箱だけの組は無い。見込みを作らずに決まる）
    leg = loss.leg(w, tr, rid, k, y0, y1)
    if leg.crate:
        return "crate"
    return "person" if leg.blocked or recent == "person" else None


def _served_ahead(w: World, tr: TrafficState, rid: int, k: int, y0: float, d: int) -> bool:
    """土台の道の先（向き d）で道を止めている組に、用を済ませた相手（受け渡した人・積んだ所に残る箱）がいるか。
    組は、同時に台の横の範囲に入る人・箱（通路に沿って、横の範囲 × 2 以内）で、幅の式で通れない物。"""
    from .core import HARD_PERSON, judge, key_of, people_in
    lp = w.lane_pitch
    c = geometry.lane_center(k, lp)
    band = tr.rules.band(rid)
    served = tr.served.get(rid, set()) | memo(tr).served.get(rid, set())
    ld = tr.loaded.get(rid)
    here = [w.pickers[q].pos for q in people_in(w, tr, k)]
    ppl = [(q[1], q[0] > c) for q in here if d * (q[1] - y0) > EPS]
    crs = [(g.pos[1], g.pos[0] > c) for g in w.ground
           if key_of(tr.rules, lp, g.pos) == k and d * (g.pos[1] - y0) > EPS]
    mine = [w.pickers[q].pos[1] for q in people_in(w, tr, k) if q in served]
    if ld is not None and ld[0] == k:            # 残る箱が無ければ、積んだ所は数えない
        mine += [y for y, _ in crs if abs(y - ld[1]) <= band + EPS]
    mine = [y for y in mine if d * (y - y0) > EPS]
    for start in {y for y, _ in ppl + crs}:
        end = start + 2.0 * band
        if any(start - EPS <= y <= end + EPS for y in mine) and judge(
                tr, rid, [s for y, s in ppl if start - EPS <= y <= end + EPS],
                [s for y, s in crs if start - EPS <= y <= end + EPS]) >= HARD_PERSON:
            return True
    return False


def _early_goal(w: World, tr: TrafficState, rid: int) -> tuple[int, float] | None:
    """満杯前の相手へ出た台の、本当の行き先（見込んだ場所の通路と y）。枕地で待つ間も、行き先はここである
    （(m1)「満杯前に出た台の入口選びも数える」）。そのほかの台は None。"""
    from .core import key_of, mate
    r = w.robots[rid]
    if (r.phase is not R.TO_PICKUP or mate(r) is None
            or w.pickers[r.serving].phase is P.WAITING or r.goal is None):
        return None
    k = key_of(tr.rules, w.lane_pitch, r.goal)
    return None if k is None else (k, r.goal[1])


def route(w: World, tr: TrafficState, rid: int, dest_xy: Coordinate, pts: list[Coordinate]) -> None:
    """台 rid が、この tick に進む道 pts（今の位置から行き先 dest_xy までの折れ線）を見て、遠回り・引き返しを数える。

    遠回り: 行き先が同じ間に、土台の道と違う入口（行き先が枕地なら、違う出口・渡る通路）を新しく選んだ時。
    入口ごとに 1 回（土台の道へ戻した後に、同じ入口をまた選んでも数えない）。
    引き返し: 通路の中で、土台の道の先に人・箱のために失う時間があり、向きを変えて反対へ出る時と、
    ほかの台のために通路を空ける後退（tr.back）。行き先が同じ間、通路ごとに 1 回。向きを変えていない台は
    遠回りの方で数える。後退で通路を空けた後は、同じ行き先の間、遠回りに数えない。
    満杯前に出た台が枕地で待つ間は、行き先を、見込んだ場所として見る: 待つ入口が、見込んだ場所へのいちばん
    近い道の入口と違えば、遠回り。相手のいる通路から、満杯を待つために出る動き（(h10) の「満杯を待つ場所」の ②③ と、
    ほかを待たせる時）は、遠回りにも引き返しにも数えない（(m1)）。
    どの列かは、record.route_column の中で決まる（ここは、事実を集めて渡すだけ）。
    """
    from .core import key_of, mate
    ru = tr.rules
    lp = w.lane_pitch
    r = w.robots[rid]
    dest: Dest = (r.phase.name, mate(r), r.target.cid if r.target is not None else None)
    m = memo(tr)
    rm = m.routes.get(rid)
    if rm is None or rm.dest != dest:
        rm = RouteMemo(dest)
        m.routes[rid] = rm
    ka = tr.at.get(rid)
    kd = key_of(ru, lp, dest_xy)
    y0 = r.pos[1]
    backing = rid in tr.back
    early = _early_goal(w, tr, rid) if kd is None and not backing else None
    goes_out = None                              # 相手の通路から、出ると決めた台の (名前, 出る枕地, 入り直す入口, 相手)
    if early is not None and ka is not None:
        from . import decide                     # decide は core を読むので、ここで読む
        if decide.leaving(tr, rid) is not None:
            goes_out = decide.committed(tr, rid, "spot")
        if goes_out is None and early[0] == ka:
            early = None                         # 相手がいないので出る台は、入口を選んでいない
    if early is not None:
        kd = early[0]
    y_to = dest_xy[1] if early is None else early[1]
    d = 0
    if ka is not None and len(pts) > 1 and abs(pts[1][1] - y0) > EPS:
        d = 1 if pts[1][1] > y0 else -1
    out: record.Gate | None = None
    base_out: record.Gate | None = None
    into: record.Gate | None = None
    base_into: record.Gate | None = None
    leaves = ((len(pts) > 2 or goes_out is not None)
              and (pts[1][1] <= EPS or pts[1][1] >= ru.height - EPS))
    base_y: float | None = None                  # 土台の道が、今の通路の中で終わる時の y
    if ka is not None and (kd != ka or backing or leaves) and d != 0:
        out = (ka, 1 if d > 0 else 0)
        if backing:
            base_out = (ka, 1 - out[1])
        elif kd == ka:                           # 行き先は今の通路の中。土台の道は、中を進むだけ
            base_out = (ka, 1 if y_to > y0 else 0)
            base_y = y_to
            if goes_out is not None:
                base_out = out                   # (h10) ほかを待たせる・相手が歩けないので、枕地で満杯を待つ: 遠回り・引き返しでない
        elif kd is None or goes_out is not None:   # 相手が別の通路へ移っても、決めた枕地へ出る動きは、数えない（(m1)）
            base_out = (ka, _end_i(tr, dest_xy[1]))
        else:
            base_out = (ka, _base_end(tr, y0, y_to))
    if kd is not None and kd == ka and out is not None and leaves and not backing:
        back_in = pts[-2][1] if not isinstance(goes_out, tuple) else goes_out[2]
        if isinstance(back_in, tuple):           # (入口, "ask"): 入り直した後の道で頼む候補の書き方（early）
            back_in = back_in[0]
        if not isinstance(back_in, (int, float)):   # ほかを待たせるので出る台: 入り直す入口は、まだ選んでいない
            back_in = pts[1][1]
        into = (kd, _end_i(tr, back_in))         # 出て、入り直す入口。数えるのは出る側（out）で
        base_into = into
    elif kd is not None and kd != ka and (len(pts) > 1 or early is not None) and not backing and goes_out is None:
        into = (kd, _end_i(tr, pts[-2][1] if early is None else dest_xy[1]))
        base_into = (kd, _base_end(tr, y0, y_to))
    elif kd is None and ka is None and not backing:
        for a, b in zip(pts, pts[1:]):
            if abs(a[0] - b[0]) <= EPS and abs(abs(a[1] - b[1]) - ru.height) <= 1e-6:
                into = (geometry.lane_index(a[0], lp), _end_i(tr, b[1]))
                base_into = (_base_cross(w, tr, r.pos[0], dest_xy[0]), into[1])
                break
    head = m.heading.get(rid)
    turned = ka is not None and d != 0 and head is not None and head[0] == ka and head[1] != d
    if backing and (head is None or head[0] != ka):
        turned = True                            # 向きの覚えが無い後退は、向きを変えたと見る
    cause: record.Cause | None = None
    served = False
    if ka is not None and out is not None and base_out is not None and out != base_out:
        base_d = 1 if base_out[1] == 1 else -1
        if base_y is None:
            base_y = ru.height if base_out[1] == 1 else 0.0
        if backing:
            cause = "vehicle"
        else:
            cause = _lost_ahead(w, tr, rid, ka, y0, base_y)
            served = cause is not None and _served_ahead(w, tr, rid, ka, y0, base_d)
    cols: list[record.RouteColumn | None] = []
    if out is not None and base_out is not None:
        cols.append(record.route_column(base_out, out, rm.outs, ka, cause, turned, served,
                                        rm.retreats))
    retreat = any(c in ("n_retreat", "n_retreat_served") for c in cols)
    if retreat and ka is not None and cause is not None:
        rm.retreats[ka] = cause
    if into is not None and base_into is not None and not retreat:
        cols.append(record.route_column(base_into, into, rm.intos, ka, None, False, False,
                                        rm.retreats))
    if "n_retreat" in cols:
        tr.n_retreat += 1
    elif "n_retreat_served" in cols:
        tr.n_retreat_served += 1
    elif "n_detour" in cols:
        tr.n_detour += 1
    if out is not None:
        rm.outs.add(out)
    if into is not None:
        rm.intos.add(into)
    for a, b in zip(pts, pts[1:]):               # 選んだ道の先の出口・入口も、もう選んだ物に入れる
        if abs(a[0] - b[0]) > EPS or abs(a[1] - b[1]) <= EPS:   # （同じ道を進む間に、また数えない）
            continue
        k = geometry.lane_index(a[0], lp)
        a_end = a[1] <= EPS or a[1] >= ru.height - EPS
        b_end = b[1] <= EPS or b[1] >= ru.height - EPS
        if b_end:
            rm.outs.add((k, _end_i(tr, b[1])))
        if a_end:
            rm.intos.add((k, _end_i(tr, b[1]) if b_end else _end_i(tr, a[1])))
    if ka is None:
        m.heading.pop(rid, None)
    elif d != 0:
        m.heading[rid] = (ka, d)
