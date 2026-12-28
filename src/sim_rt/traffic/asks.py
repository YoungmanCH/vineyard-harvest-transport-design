"""すれ違いと混雑（cea15。作り直し B）: 道を空けてもらう（(h6)(p4) の台の側）。持つ人 cc。

cars._go が呼ぶ: _reask（毎 tick。頼み続ける・頼みを終える）、ask_at_gate（入口で、枕地へ出てもらう人を待つ）、
ask_ahead（足の頭。頼む時が来た人に頼む）、ask_now（止められて、頼むと決めた時）。だれに・いつ・歩く先は
use_ask（est/ask の呼び手）、待つか頼むかの比べは decide（候補の失う時間は loss.leg）。
"""
from __future__ import annotations

from ...domain import geometry
from ..state import P, R, World
from . import decide, use_ask
from .base import CLEAR
from .core import EPS, Key, TrafficState, mate, _asked, jammed_for, people_in


def _askable(w: World, tr: TrafficState, rid: int, pid: int) -> bool:
    p = w.pickers[pid]
    a = _asked(tr, pid)                                       # 終わった頼みは、数えない（見込みの側 use_ask._can_ask と同じ見方）
    return (p.phase not in (P.EXCHANGING, P.DONE, P.DEPOT_PUSH) and p.rest_remaining_s <= 0.0
            and not (a is not None and a[0] != rid)
            and not jammed_for(tr, rid, pid))                 # 止めている台が動いている間は、頼み続けられる（(h5)）


def _still_pair(w: World, tr: TrafficState, rid: int, k: Key | None, y0: float, y1: float, mine: int | None) -> bool:
    """台の道 y0 → y1（通路 k。枕地にいる台は、これから入る通路）に、頼んだ人の入る、通れない組が残っているか
    （読むだけ）。頼んだ人ごとに、その人と、向かいの近い人だけを見る（向かいの人が、ほかの人とも組の時も、
    見落とさない）。"""
    if k is None:
        return False
    mate = _mate(w, rid, mine is None)
    ppl = people_in(w, tr, k)
    xc = geometry.lane_center(k, w.lane_pitch)
    for q in tr.asking[rid]:
        x, y = w.pickers[q].pos
        far = [o for o in ppl if o != q and ((w.pickers[o].pos[0] <= xc) == (x <= xc)
                                             or abs(w.pickers[o].pos[1] - y) > 2.0 * tr.rules.band(rid) + EPS)]
        items = use_ask.plan(w, tr, rid, k, y0, y1, mate | frozenset(far), mine is None, strict=False)
        if any(q in i.group for i in items or []):
            return True
    return False


def _reask(w: World, tr: TrafficState, rid: int, y_end: float | None, enter: Key | None = None) -> None:
    """頼んだ人には、台がその人の元の位置の横を離れるまで、頼み続ける（仕組み 5。(p4) の戻る時）。enter は、枕地に
    いる台が、選んだ道でこれから入る通路（入口で待つ・ほかの所へ行くなら None）。"""
    book = tr.asking.get(rid)
    if book and w.haul is not None:                          # cea14 §2.9 の 8 の 2: 今の道に掛からない頼みは終わる
        from .. import haul
        haul.prune_asks(w, tr, rid, y_end)
    if not book:
        return
    k = tr.at.get(rid)
    yr = w.robots[rid].pos[1]
    band = tr.rules.band(rid)
    ye = yr if y_end is None else y_end
    lo, hi = min(yr, ye) - band - CLEAR, max(yr, ye) + band + CLEAR
    r = w.robots[rid]
    mine = mate(r) if (r.phase is R.TO_PICKUP and decide.leaving(tr, rid) is None) else None
    done = (tr.rules.regime == 2 and all(abs(w.pickers[q].pos[1] - to) <= EPS for q, to in book.items() if q != mine)
            and not _still_pair(w, tr, rid, enter if k is None else k, yr, ye, mine))      # 頼んだ人が、みな歩き終えて、組も無くなった
    for pid in list(book):
        if pid == mine or w.pickers[pid].phase is P.DEPOT_PUSH:   # 向かう相手には頼まない（(h6)。前の用事で頼んだ分も切る）。
            # cea15 F25-1 (7): 頼んだ後に、拠点を動かしに行った人にも、頼み直さない
            del book[pid]
            continue
        a = _asked(tr, pid)
        if a is not None and a[0] != rid:                    # 自分の頼みが終わった後に、ほかの台が頼んだ人: 2 台で頼まない
            del book[pid]
            continue
        if jammed_for(tr, rid, pid):                         # (h5) 動かないほかの台に止められて、頼めなくなった人: その人への頼みだけを
            del book[pid]                                    # 消して、比べ直す（止めた台が離れて行く間は、頼み続ける。ほかの人の頼みは残す）
            continue
        home = tr.displaced.get(pid, w.pickers[pid].pos)
        kh = geometry.lane_index(home[0], w.lane_pitch)
        here = w.pickers[pid].pos[1]                         # 元の位置か、今いる所が、台の道の横にある間
        if tr.rules.regime == 2 and abs(here - book[pid]) <= EPS:
            # (p4) の戻る時: 向かい合う 2 人の間だけ通れない機体では、頼まれた人が歩き終えて、道に通れない
            # 組が無くなった時に、頼みは終わる（その後に待つのは、人の側の「行く手の手前で待つ」）。何人に頼んで
            # いても、みな歩き終えて組が無くなった時に、みな終わる（台が出て来る枕地へ空けた人は、台が出るまで）。まだ歩いている人か、頼んだ人の組があって頼み
            # 続けている間は、その人が台の後ろになり、差が横の範囲を超えるまで
            d = 1.0 if ye >= yr else -1.0
            out = book[pid] in (0.0, tr.rules.height) and abs(ye - book[pid]) <= EPS   # 台が出て来る枕地で、待っている人
            if (done and not out) or d * (yr - here) > band + EPS:
                del book[pid]
                continue
        to = book[pid]
        end = to in (0.0, tr.rules.height)
        if k is None and end and w.pickers[pid].phase is not P.DONE:
            # 入口の枕地へ出てもらう人（(p4)）: 台が、その通路の入口に立っている間は、頼み続ける
            if (kh == enter and abs(yr - to) <= EPS
                    and abs(r.pos[0] - geometry.lane_center(kh, w.lane_pitch)) <= EPS):
                tr.ask[pid] = (rid, tr.tick, to)
            else:
                del book[pid]
            continue
        if k is None and enter is not None and kh == enter and w.pickers[pid].phase is not P.DONE:
            tr.ask[pid] = (rid, tr.tick, to)                 # (h5) 枕地から頼んだ人: その通路へ入る道のままの間
            continue
        away = (ye - yr) * (to - yr) < -EPS                  # 台が、その枕地から離れる向きに進んでいる
        if k is not None and kh == k and end and away and w.pickers[pid].phase is not P.DONE:
            # 入口の枕地へ出た人の戻る時（(p4)）: 機体の中心が、入口から横の範囲だけ先へ出た時（その後は、
            # 台の後ろを歩いて戻る。台が入った側へ戻って来る時は、もう 1 度頼む）
            if abs(yr - to) <= band + EPS:
                tr.ask[pid] = (rid, tr.tick, to)
            else:
                del book[pid]
            continue
        if (tr.rules.regime == 3 and k is not None and kh == k and (ye - yr) * (here - yr) < -EPS
                and abs(yr - here) > band + EPS):
            # (p4) の戻る時: 人 1 人の横も通れない機体では、台が用を済ませて（向きを変えて）、その人から離れて出て行く時に、
            # 頼みは終わる（人の種類で分けない。その後は、台の後ろを歩いて戻る）。台の行く道の先にいる人は、頼みのまま
            del book[pid]
            continue
        if (k is None or kh != k or w.pickers[pid].phase is P.DONE
                or not (lo <= home[1] <= hi or lo <= here <= hi)):
            del book[pid]
        else:
            tr.ask[pid] = (rid, tr.tick, book[pid])


def _mate(w: World, rid: int, ask_target: bool) -> frozenset[int]:
    """見ない人: 向かう相手（道を比べる時と同じ。相手にも頼む時は、空）。"""
    mate_ = mate(w.robots[rid])
    return frozenset({mate_}) if mate_ is not None and not ask_target else frozenset()


def _allowed(tr: TrafficState, rid: int, items: list[use_ask.Item], chosen: bool) -> list[use_ask.Item]:
    """(h5) 選んだ道が、この通路で「待つ」の時（chosen が偽）は、もう頼んだ人だけ（歩く先を延ばすだけ。新しい人には頼まない）。"""
    return items if chosen else [i for i in items if i.pid in tr.asking.get(rid, {})]


def _book(w: World, tr: TrafficState, rid: int, items: list[use_ask.Item]) -> None:
    for i in items:
        if _askable(w, tr, rid, i.pid):
            tr.asking.setdefault(rid, {})[i.pid] = i.to
            tr.ask[i.pid] = (rid, tr.tick, i.to)


def ask_ahead(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
              ask_target: bool = False, chosen: bool = False, arrived: bool = False) -> None:
    """(h6) 台 rid が、通路 k を y0 から y1 へ進む足の頭で呼ぶ: 頼む時が来た人（1.0 秒前など。use_ask）に、
    道を空けてもらう。新しく頼むのは、選んだ道が、この通路で「道を空けてもらう」の時だけ（chosen。選ぶのは
    decide の 1 か所）。もう頼んである人は、歩く先が先へ延びた時に、歩く先を直す。出ると決めた台（decide.leaving）は、
    向かう相手にも頼む（(h10)）。"""
    mine = ask_target or decide.leaving(tr, rid) is not None
    skip = _mate(w, rid, mine)
    items = use_ask.due_items(w, tr, rid, k, y0, y1, skip, mine, arrived=arrived)
    _book(w, tr, rid, _allowed(tr, rid, items, chosen))


def ask_now(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
            ask_target: bool = False, who: frozenset[int] = frozenset(), chosen: bool = False) -> None:
    """(h6) 台 rid が、人 who に止められた時に呼ぶ: who のいる組には、時を見ずに頼む（その先の人には、頼む時が来てから。
    (h6) の「いつ頼むか」）。新しく頼むのは、chosen（ask_ahead と同じ）の時だけ。"""
    mine = ask_target or decide.leaving(tr, rid) is not None
    items = use_ask.due_items(w, tr, rid, k, y0, y1, _mate(w, rid, mine), mine, force=who)
    _book(w, tr, rid, _allowed(tr, rid, items, chosen))


def ask_at_gate(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float,
                ask_target: bool = False, chosen: bool = False) -> bool:
    """(h6)(p4) 台 rid が、通路 k の入口（y0）に着いて、入る前に呼ぶ: 入口の枕地へ出てもらう人に頼み、
    その人が枕地へ出るまでは True（台は入口で待つ）。頼むか待つかの比べ・歩く先は、ask_ahead と同じ。"""
    ask_ahead(w, tr, rid, k, y0, y1, ask_target, chosen, True)
    if use_ask.not_yet_s(w, tr, rid, k, y0, y1, ask_target) > EPS:
        return True                                          # 休憩・交換が終わらず、着く頃にまだ頼めない人がいる
    book = tr.asking.get(rid, {})
    return any(abs(to - y0) <= EPS and abs(w.pickers[pid].pos[1] - to) > EPS
               for pid, to in book.items())
