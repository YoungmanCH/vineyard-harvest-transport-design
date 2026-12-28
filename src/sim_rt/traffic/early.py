"""すれ違いと混雑（cea15。作り直し B）: 満杯前に出た台の行き先（仕組み 6・(h10) の土台）と、配車の側 hand_over。
持つ人 71。

cars が呼ぶ: job_of(w, tr, rid, target, stop) -> Job。agents が traffic 経由で呼ぶ: hand_over。
ここでは、見込みを比べない・覚えを持たない。止まる所の候補は decide（slot "spot"）が選び、入口と道は
route.way が選ぶ。
"""
from __future__ import annotations

import copy
from dataclasses import replace

from ...domain.models.field import Coordinate
from ...domain import geometry
from .. import depot as depot_mod                       # cea15 F25-1
from .. import helping                                  # cea15 F27
from ..state import P, R, World
from . import decide, fleet, use_ask
from .base import Job, _clip, _end, _xc, clip, cut, ends, gate_m, has_blocks, round_m, section
from .core import (EPS, HARD_PERSON, INF, Key, TrafficState, dead_lane, fill_s, home_pos, judge, key_of, mate, people_in,
                   walk_ends)
from .est import wait_place
from .est.pick import ASK, DETOUR, WAIT, Cand
from .est.way_cost import early_way_cost
from .loss import leg
from .use_gates import entry_return_s
from .use_wait_est import is_stuck


SPOT = "spot"
HELD = "held"                                    # slot "spot" の、ほかを待たせるので出ると決めた覚えの名前
CAME = "came"                                    # decide の slot: 枕地から入って来て、まだ ① の待つ所に着いていない（入った時の荷台の箱数）
FULL = "full"                                    # decide の slot: 出ると決めた後に相手が満杯になり、引き返すか出続けるかを比べた（相手）
HAND_BACK = "hand_back"                          # slot "spot" の、引き返して渡すと決めた覚えの名前（出る枕地は None）
WAY = "out_way"                                  # decide の slot: 枕地へ出る道の、今の通り方（枕地, 相手, 通り方, もう頼んだか）
BACK = "back"                                    # decide の slot: 人を戻すために下がって待つ（相手, 待つ所の y, 戻る人, 控えた tick）
OTHERS = "others"                                # decide の slot: ほかを待たせるので出ると決めた（_keeps_waiting。相手）
GATE = "gate"                                    # decide の slot: 満杯を待つ場所の選び
GAVE = "gave"                                    # cea15 F22: 追従の台が、ほかを待たせるので出た（相手）。相手が満杯になるか、通路を移るまで
LET_WALK = "let_walk"                            # cea15 F29 (2): 最後の 1 人の歩きを止めたので、枕地へ出て待つ（相手）
SHUT = "shut"                                    # cea15 F29 (4): 行き止まりで人をどかせず進めないので、枕地へ出る（通路, 枕地, その時の用）
AROUND = "around"                                # decide の slot: 引き返すと決めた後に、(h15) の比べで回ると決めた（相手。1 回の受け渡しで 1 回まで）


def _dp(w: World, pid: int, home: Coordinate) -> float:
    """人 pid の摘み進む向き（y の +1 か −1）。cea15 F22: 手伝いで列を分けた人は、分けた時に控えた向き（列が 1 房だけ
    でも、手伝い先へ歩いている途中でも、向きが決まる）。cea15 F27: 担当を固定した世界で列を分けた人は、列が複数の畝に
    またがるので、今の房の畝の向き（その畝の房が 1 つだけなら、控えた向き）。cea15 F25-1: 列を分けていない人も、担当を固定した
    世界では、今の房の畝の向き（列の最後の房は、別の畝にある）。"""
    p = w.pickers[pid]
    if pid in w.help_dir:
        way = helping.row_way(p.seq, min(p.i, len(p.seq) - 1)) if w.board is None and p.seq else 0.0
        return way or w.help_dir[pid]
    seq = p.seq
    if not seq:
        return 1.0
    way = helping.row_way(seq, min(p.i, len(seq) - 1)) if w.board is None else 0.0   # cea15 F25-1
    if way:
        return way
    s = seq[-1].y - home[1]
    if abs(s) <= EPS:
        s = seq[-1].y - seq[0].y
    return 1.0 if s >= 0.0 else -1.0


def _early(w: World, tr: TrafficState, rid: int, stop: float) -> Job:
    """満杯前の相手へ出た台の行き先（仕組み 6・(h10) の土台）。条件で行き先を 1 つ決めるだけで、見込みを
    比べない（入口と道は、route.way が選ぶ）。
    - 相手がその通路にいない・見込んだ場所が別の通路: 入口の枕地で待つ。
    - 通路の外: 満杯までの見込み ≤ 入口から見込んだ場所の手前まで走る時間 になったら、摘み終えた側の待つ所へ
      入る。それまでは、摘み終えた側の入口の枕地で待つ（相手が歩けずにいる間は入らない）。
    - 通路の中・相手の摘み終えた側: 相手がこれから摘む範囲（今の位置・次に摘む房・見込んだ場所を、全部含む
      区間）の後ろの端から、横の範囲 + 0.05 m 離れた所で待ち、相手が進めば付いて行く（端を越えれば、枕地）。
    - 通路の中・相手の先の側: まだ摘む範囲の横にいれば、①②③（_ahead）を選ぶ所（decide の slot "spot"）へ
      渡す。出る候補が選ばれたら、出るまで続ける（decide.commit）。もう先にいれば、①の待つ所は、今いる所。
    - ① の待つ所が端を越える時は、その側の入口の枕地で、満杯を待つ。
    相手が満杯で待ち始めたら、job_of が _near（受け渡しの距離まで寄る）へ回す。"""
    ru = tr.rules
    r = w.robots[rid]
    pid = r.serving
    assert pid is not None and r.goal is not None
    p = w.pickers[pid]
    lp = w.lane_pitch
    home = tr.displaced.get(pid, p.pos)
    home0 = home                                           # cea21 F21: 摘む向き（_dp）に使う、置き換える前の home
    k = key_of(ru, lp, home)
    kg = key_of(ru, lp, r.goal)
    py = p.pos[1]                                          # 範囲に入れる相手の今の y
    if has_blocks(w) and k is not None and k == kg and not geometry.reachable(home, ru.height, w.vehicle_pitch):
        home, py = r.goal, r.goal[1]                       # cea21 F21 (b'): 入れない区間の相手は、渡す場所にいると見る
    here, kept0 = tr.at.get(rid), decide.committed(tr, rid, SPOT)
    sg = section(w, kg, r.goal[1])
    apart = has_blocks(w) and (                            # cea21 F21: 同じ通路でも、区間が違えば別の通路と同じ
        (k is not None and section(w, k, home[1]) != sg) or (here == kg and section(w, here, r.pos[1]) != sg))
    apart = apart or p.phase is P.DEPOT_PUSH               # cea15 F25-1: 拠点を動かしに行った相手は、戻るまで、通路にいないのと同じ
    if (here is not None and (here != k or (kg is not None and kg != here) or apart) and isinstance(kept0, tuple)
            and len(kept0) == 4 and kept0[3] == pid and kept0[1] is not None and kept0[0] in _LEAVE):
        # (h10)「出ると決めたら、枕地へ出るまで選び直さない」: 同じ相手か、見込んだ場所が別の通路へ移っても、決めた枕地へ出続ける
        kept0 = _still_out(w, tr, rid, here, kept0, stop)
        return _out_job(_xc(w, here), kept0[1], _out_how(tr, rid, kept0), r.pos[1], p.pos[1])
    if k is None or (kg is not None and kg != k) or apart:   # 相手が枕地の上・見込んだ場所が別の通路・別の区間: その入口で待つ
        decide.forget(tr, rid, GAVE)                       # cea15 F22: 相手が通路を移った
        if kg is None:
            return Job((r.goal[0], _end(tr, r.goal[1])), None, True)
        e0 = _end(tr, r.pos[1])
        if has_blocks(w):                                  # cea21 F21 (r1): 見込んだ場所へ届く入口（近い方から）
            near = ends(w, kg, _reach(w, pid, r.goal)[1])  # 入れない場所なら、渡す場所で見る（空にしない。6.3.3）
            e0 = e0 if e0 in near else near[0]
        return Job((_xc(w, kg), e0), None, True)   # (h10)「相手がその通路にいない間は、入らずに、入口（枕地の上）で待つ」。どちらの入口かは
        # 文に無い（文に無い所の、今の形: 今いる所に近い枕地。比べない）
    xc = _xc(w, k)
    band, v, H = ru.band(rid), ru.speeds[rid], ru.height
    dp = _dp(w, pid, home0)                                # cea21 F21: 置き換える前の home
    if home is not home0:                                  # cea21 F21 (b'): 相手は点の側から渡す場所へ出て来る。
        dp = 1.0 if home0[1] > r.goal[1] else -1.0         # 摘み進む向きを点の側と見て、台は出口の側（相手の後ろ）で待つ
    ys = [r.goal[1], home[1], py]                    # 範囲: 今の位置・次に摘む房・見込んだ場所を、全部含む区間
    nxt = p.i if p.phase is P.MOVING else p.i + 1          # 歩く人の次の房は seq[i]。摘む人は、その次
    if (nxt < len(p.seq) and key_of(ru, lp, (p.seq[nxt].x, p.seq[nxt].y)) == k
            and section(w, k, p.seq[nxt].y) == sg):         # cea21 F21: 別の区間の房は入れない
        ys.append(p.seq[nxt].y)                            # よけた先から戻って摘む房も入れる
    rear = min(ys) if dp > 0 else max(ys)                  # 摘み終えた側の端
    y_b = clip(w, k, r.goal[1], wait_place.behind_spot(rear, dp, band, H).y)   # 摘み終えた側の待つ所（端を越えれば、枕地。cea21 F21: 届く区間の中）
    done_end = 0.0 if dp > 0 else H
    far_end = H - done_end
    gy = max(ys) if dp > 0 else min(ys)                    # 先の端
    y_a = clip(w, k, r.goal[1], wait_place.beyond_spot(gy, dp, band, H).y)     # 先の側の待つ所（端を越えれば、枕地。cea21 F21: 同じ）
    fill = fill_s(w, tr, pid)
    if tr.at.get(rid) == k:
        decide.forget(tr, rid, GATE)
        yr = r.pos[1]
        kept = decide.committed(tr, rid, SPOT)
        if isinstance(kept, tuple) and len(kept) == 4 and kept[3] != pid:
            decide.forget(tr, rid, SPOT)                   # 相手が替わった: 出ると決めた事を解き、新しい相手で選び直す
            kept = None
        if isinstance(kept, tuple) and len(kept) == 4 and kept[0] in _LEAVE and kept[1] is not None:
            kept = _still_out(w, tr, rid, k, kept, stop)   # 出ると決めた: 枕地へ出るまで続ける
            return _out_job(xc, kept[1], _out_how(tr, rid, kept), yr, p.pos[1])
        # (h10) の「選び直さない」は、出ると決めた時だけ。覚えが ①（頼んで進む。出る枕地 = None）でも、今だれにも
        # 頼んでいなければ、ほかを待たせる時の条件を見る（頼んで進んでいる間は、(h5) の、頼んだら選び直さない）
        # ① の待つ所に着いた（その所か、その先にいる）。枕地から入って来て、まだ見込んだ場所の先まで進んでいない台は、
        # 着いていない（下の _coming_in）。(h5)「そこを通り終えるまで（① では、待つ所に着くまで）替えない」。着く前は、
        # 頼みが空でも選び直さない
        arrived = dp * (yr - y_a) >= -EPS and not _coming_in(tr, rid, r.bin_count, yr, y_a, dp)
        # 着いた後は、頼んだ人への頼みが残っていても、(h10) を見る（① の台は頼んだ人の手前で止まり、通り越さない）
        ahead_only = isinstance(kept, tuple) and len(kept) == 4 and kept[1] is None and arrived
        if kept is None or ahead_only:
            go = _keeps_waiting(w, tr, rid, k, pid, yr, fill, stop)
            if go is not None:
                decide.commit(tr, rid, SPOT, (HELD, go[0], go[1], pid))   # 選んだ通り方も覚える（続く tick も同じ Job）
                _start_out(w, tr, rid, k, go[0], go[1], pid)
                decide.commit(tr, rid, OTHERS, pid)        # 通り方を見直す時も「間に合う」を見る（_still_out）
                if r.mate is not None:
                    decide.commit(tr, rid, GAVE, pid)      # cea15 F22 (b5): 満杯に間に合うように入り直す
                return _out_job(xc, go[0], go[1], yr, p.pos[1])
        if wait_place.car_is_behind(yr, rear, dp) and kept is None and not is_stuck(tr, pid):
            y_free = _back_off(w, tr, rid, k, pid, yr, dp, fill)
            if y_free is not None:
                return Job((xc, y_free), None, True, False)
        if wait_place.car_is_behind(yr, rear, dp) and kept is None and is_stuck(tr, pid):
            # (h10)「通路の中にいて…相手が乗り物のために歩けずにいる時は、枕地へ出て、入口で待つ」（摘み終えた側の台）
            # 出る枕地は (h5) と同じ見込みで比べる: max(満杯まで, (出る道 + 入り直して待つ所まで) ÷ 速さ + 台が失う)
            # + 人が失う × 重み。摘み終えた側 = 戻って y_b、先の側 = 相手を越えて y_a（相手も、ほかの人と同じに見る）
            rows = []
            ys = {done_end: y_b, far_end: y_a}
            if has_blocks(w):                              # cea21 F21 (r1): 台が出られる枕地だけ
                ys = {e2: s2 for e2, s2 in ys.items() if e2 in ends(w, k, yr)}
            ms = {end: abs(yr - end) + abs(end - spot2) for end, spot2 in ys.items()}
            short = min(ms, key=lambda e2: (ms[e2], e2 != done_end))   # 土台の道 = いちばん短い道（同じなら摘み終えた側）
            for end, m in ms.items():
                # (h15) 台が 2 台以上の時: 出る道で台が失う時間は、ほかの台のために待つ見込みとの大きい方（_ahead の cw と同じ）
                other = fleet.car_wait_s(w, tr, rid, k, yr, end, 0.0) if len(w.robots) > 1 and abs(end - yr) > EPS else 0.0
                back = entry_return_s(w, tr, rid, ys[end], end)   # (h7) 入り直す入口へ戻る時間（_gates と同じ。w132 だけ）
                for how, car, per in _legs(w, tr, rid, k, yr, end, pid, partner=end == far_end):
                    car = max(car, other)
                    # D2: 相手を止めている間は、満杯 = どけるまで（先の側 = 相手を越えて枕地へ出るまで）+ 道で待つ秒 + 残り
                    full = fill + (wait_place.unblock_s(yr, w.pickers[pid].pos[1], _next_y(w, tr, pid), end, band, v,
                                                        True) + car
                                   if _stops_partner(tr, rid, pid) else 0.0)
                    rows.append((Cand((HELD, end, how, pid), ASK if how == ASK else WAIT if end == done_end else DETOUR,
                                      early_way_cost(full, m, v, car, per, ru.weight) + back, car + per * ru.weight,
                                      end == short), end, how))
            c = decide.decide(tr, rid, SPOT, [q for q, _e, _h in rows])
            decide.commit(tr, rid, SPOT, c.key)
            _start_out(w, tr, rid, k, c.key[1], c.key[2], pid)
            return _out_job(xc, c.key[1], c.key[2], yr, p.pos[1])   # 枕地へ出る道では、すぐ頼む
        if wait_place.car_is_behind(yr, rear, dp) and kept is None:
            # (h10)「着いた後に相手が満杯になる見込みの間は、まだ道を空けてもらわない」「満杯の見込みが、
            # 相手の後ろまで詰める時間以下になったら、頼んでよい」（条件。比べない）
            # 「もう頼んである時は、見込みが延びても、頼み続ける」（頼んである = tr.asking に、この台の頼みが有る）
            return Job((xc, y_b), None, True, bool(tr.asking.get(rid)) or fill <= abs(y_b - yr) / v + EPS)
        cands = _ahead(w, tr, rid, k, pid, yr, rear, gy, dp, fill)   # 先の側・摘む範囲の横: ①②③ を選ぶ所へ
        c = decide.decide(tr, rid, SPOT, [q for q, _ in cands])
        out = c.key[0] in _LEAVE and c.key[1] is not None  # 出ると決めたら、① の覚えが在っても、覚え直す
        if c.kind != WAIT and (kept is None or out):
            decide.commit(tr, rid, SPOT, c.key)            # 出ると決めたら、枕地へ出るまで選び直さない
            if out:
                _start_out(w, tr, rid, k, c.key[1], _first_how(c.key), pid)
        return next(j for q, j in cands if q.key == c.key)
    decide.forget(tr, rid, SPOT)                           # 通路の外に出た: 出ると決めた事を解く
    decide.forget(tr, rid, BACK)
    gates = ((done_end, y_b), (far_end, y_a))
    if has_blocks(w):                                      # cea21 F21 (r1): 待つ所へ届く入口だけ
        gates = tuple(g for g in gates if not cut(w, k, g[0], g[1]))
    if r.mate is not None:                                 # cea15 F22 (b2): 追従の台は、摘み終えた側の入口だけ
        # cea15 F24: 摘み終えた側の入口から届かなければ、先の側の入口
        gates = tuple(g for g in gates if g[0] == done_end) or gates
    cands = _gates(w, tr, rid, k, pid, gates, fill)        # 待つ入口を、選ぶ所へ
    cur = decide.current(tr, rid, GATE)
    if tr.asking.get(rid) and isinstance(cur, tuple) and cur[3] == pid:   # (h5) 頼んだら、頼める間は入口を替えない
        same = [g for g in cands if g[0].key[1] == cur[1] and g[0].cost_s != INF]
        cands = same or cands                              # 頼み続けられる候補が無ければ、また比べる
    if isinstance(cur, tuple) and cur[3] == pid:
        # (h10)「同じ見込みなら、今の入口を続ける」: 今の入口のいちばん小さい見込みが、全部の中のいちばん小さい
        # 見込みと同じ（どれも ∞ の時も）なら、通り方だけを選ぶ
        here = [g for g in cands if g[0].key[1] == cur[1]]
        if here and min(round(g[0].cost_s, 6) for g in here) <= min(round(g[0].cost_s, 6) for g in cands):
            cands = here
    c = decide.decide(tr, rid, GATE, [q for q, _ in cands])
    e, spot, ask, must = next(g for q, g in cands if q.key == c.key)
    run = max(0.0, abs(r.goal[1] - e) + abs(r.goal[0] - xc) - stop) / v
    # cea15 F22 (b2)(b5): 追従の台は、満杯を待たずに入る。ほかのために出た台だけは、満杯に間に合うように入り直す
    fill_in = 0.0 if r.mate is not None and decide.committed(tr, rid, GAVE) != pid else fill
    if abs(spot - e) <= EPS or not wait_place.may_enter(fill_in, run, True, is_stuck(tr, pid)):
        return Job((xc, e), None, True)                    # 入口で、入ってよい時を待つ（待つ所が端を越える時も）
    return Job((xc, spot), e, True, ask, must_ask=must)    # 頼むを選んだら、道の側は比べ直さない


def _gates(w: World, tr: TrafficState, rid: int, k: Key, pid: int,
           gates: tuple[tuple[float, float], ...], fill: float) -> list[tuple[Cand, tuple[float, float, bool, bool]]]:
    """(h10)「待つ入口・出る枕地は、(h5) と同じ見込みで比べる」の、待つ入口の候補（通路の外にいる台）。
    gates は (入口, そこから入った時の待つ所): 摘み終えた側の入口と相手の後ろ、先の側の入口と見込んだ場所の先。
    見込み = max(満杯まで, 道のり ÷ 速さ + 台が失う) + 人が失う × 重み（way_cost.early_way_cost）。道のりは、
    今の位置から入口まで + 入口から待つ所まで。入口までは、同じ枕地なら横の距離、反対の枕地なら、ほかの通路を
    1 本渡る（横の距離が畝間より小さい時は、隣の通路まで往復 = 畝間 × 2）。渡る通路で失う時間は数えない。
    入口から待つ所までの道は、通り方（待つ・道を空けてもらう）ごとに別の候補。ここでは比べない。
    key = ("gate", 入口, 通り方, 相手)。今いる枕地の入口 = 待つ、反対の枕地 = 回る、頼む物 = 道を空けてもらう。
    候補ごとに返す組は (入口, 待つ所, 今 頼んでよいか, 頼むと決まっているか)。(h10)「着いた後に相手が満杯に
    なる見込みの間は、まだ道を空けてもらわない」: 満杯までの見込みが、待つ所まで走る時間より長い間は、どの
    候補の行き先も、頼まない（条件。見込みは、間に合うように後で頼む物として、そのまま。止まった秒は、
    満杯を待った秒）。いちばん短い道の入口の候補には、土台の道の印と、失う時間（台 + 人 × 重み）を付ける（(h5)「土台の道に
    失う時間が無ければ、比べずに土台の道を進む」は、選ぶ所が見る）。"""
    ru = tr.rules
    r = w.robots[rid]
    v, H = ru.speeds[rid], ru.height
    dx = abs(r.pos[0] - _xc(w, k))
    here = _end(tr, r.pos[1])
    rows = []
    for e, spot in gates:
        same = abs(here - e) <= EPS
        if tr.at.get(rid) is not None:                     # ほかの通路の中: その通路を端まで + 枕地
            k2 = tr.at[rid]
            if cut(w, k2, r.pos[1], e):                    # cea21 F21: e へ出られない: 出られる端へ出て、点の無い通路を渡る
                m = min((abs(r.pos[1] - e2) + gate_m(w, _xc(w, k2), _xc(w, k), k, dx) for e2 in ends(w, k2, r.pos[1])),
                        default=INF)
            else:
                m = abs(r.pos[1] - e) + dx
        elif same:
            m = dx
        else:
            m = gate_m(w, r.pos[0], _xc(w, k), k, dx)      # cea21 F21: 点の無い通路を渡る（点が無ければ今の式）
        hows = [("none", 0.0, 0.0)] if abs(spot - e) <= EPS else _legs(w, tr, rid, k, e, spot, pid)
        if abs(spot - e) > EPS and len(w.robots) > 1:     # (h15) 通路に入る前: ほかの台のために待つ見込みとの大きい方
            other = fleet.car_wait_s(w, tr, rid, k, e, spot, m)
            hows = [(how, max(car, other), per) for how, car, per in hows]
        rows.append((m + abs(spot - e), e, spot, same, hows))
    short = min(g[0] for g in rows)                        # 土台の道 = いちばん短い道（同じなら、並びの先）
    base = next(g[1] for g in rows if g[0] <= short + EPS)
    out: list[tuple[Cand, tuple[float, float, bool, bool]]] = []
    for length, e, spot, same, hows in rows:
        now = bool(tr.asking.get(rid)) or fill <= length / v + EPS   # 頼んでよい時。もう頼んであれば、続ける
        back = entry_return_s(w, tr, rid, spot, e)         # 用を済ませる所 = 待つ所として、入った側の枕地へ戻る
        for how, car, per in hows:
            cost = early_way_cost(fill, length, v, car, per, ru.weight) + back   # (h7) 戻る時間（w132 だけ。ほかは 0）
            kind = ASK if how == ASK else (WAIT if same else DETOUR)
            out.append((Cand((GATE, e, how, pid), kind, cost, car + per * ru.weight, e == base),
                        (e, spot, how != "wait" and now, how == ASK and now)))
    return out


def _out_job(xc: float, end: float, how: str, yr: float, py: float) -> Job:
    """(h10) 枕地 end へ出ると決めた台の Job（決めた tick も、続く tick も、この 1 つの式）。how は選んだ通り方:
    "wait" なら、だれにも頼まない。そのほか（none・ask）は、止まれば頼む（ask なら、すぐ頼む）。相手のいる側へ
    出る道（相手の y が、今の y から end の側にある）では、相手にも頼める（(h10)「相手のいる側へ出る道は、② と
    同じに、相手が道を空けて失う時間を見込みに入れ」）。"""
    ask = how != "wait"
    past = (end - yr) * (py - yr) > 0.0
    return Job((xc, end), None, True, ask, ask_target=past and ask, must_ask=how == ASK)


def _coming_in(tr: TrafficState, rid: int, bins: int, yr: float, y_spot: float, dp: float) -> bool:
    """(h10)「出た後は…ちょうど着くように入り直す」: 枕地から入って来た台が、まだ今の相手の見込んだ場所の先 y_spot
    まで進んでいない（その先の側にいる）。覚え（CAME）は、入った事そのもの（相手が替わっても残す）。解くのは、
    待つ所に着いた時・受け渡しをした時（荷台の箱数 bins が、入った時と替わった）・待つ所が台の後ろの側になった時
    （進む向きが逆。今までの選び方のまま）。枕地へ出れば、外で付け直す。解いた後は、受け渡しの後に残った台と同じ
    （「もう先にいれば、今いる所で待つ」）。"""
    came = decide.committed(tr, rid, CAME)
    if came is None:
        return False
    if came == bins and dp * (yr - y_spot) > EPS:
        return True
    decide.forget(tr, rid, CAME)
    return False


def _queue_jobs(w: World, tr: TrafficState, rid: int, k: Key, stop: float) -> list[float]:
    """この通路 k の入口で待つ、すれ違えないほかの台ごとの、入って用を済ませて出て来るまでの秒。"""
    ru, H = tr.rules, tr.rules.height
    cars = []
    xc = _xc(w, k)
    for j, o in enumerate(w.robots):
        if j == rid or tr.at.get(j) is not None or not ru.one_lane:   # すれ違えないほかの台だけ
            continue
        if o.target is not None:
            to = o.target.pos                              # 箱を積みに行く台
        elif o.goal is not None:
            to = o.goal
        else:
            to = w.pickers[mate(o)].pos if mate(o) is not None else None
        at_gate = abs(o.pos[0] - xc) <= EPS and min(o.pos[1], H - o.pos[1]) <= EPS
        waits_here = tr.waits.get(j, (None,))[0] == k      # この通路の入口で待つと記された台
        if not (at_gate or waits_here):
            continue
        # (h10)「すれ違えないほかの台が、その通路の入口で待っている事」: 行く先（人・箱・拠点）で分けない。この通路に
        # 用のある台は、入って用を済ませて出て来るまで。そのほか（拠点へ帰る台・ほかの通路へ渡る台）で、ここで待つと
        # 記された台は、通り抜ける時間
        if to is not None and key_of(ru, w.lane_pitch, to) == k and (o.phase is R.TO_PICKUP or o.target is not None):
            m = max(0.0, abs(to[1] - o.pos[1]) + abs(to[0] - o.pos[0]) - stop)   # 入口から行き先の手前まで
            cars.append(wait_place.queued_job_s(m, ru.speeds[j], ru.exchange_time))
        elif waits_here:                                   # この通路を通り抜ける台（入口で待つと記された台）
            cars.append(wait_place.queued_job_s(0.0, ru.speeds[j], 0.0, True, H))
    return cars


def _in_time(full: float, run_s: float, car: float, per: float, cars: list[float]) -> bool:
    """(h10) ほかを待たせるので出てよいか: 満杯まで > max(出て、戻って来るまで + 台が失う, 人が失う) + 入口の台の用。"""
    return full > max(run_s + car, per) + sum(cars) + EPS


def _held_back(tr: TrafficState, rid: int, q: int, p) -> bool:
    """一覧 113: 人 q が、道を空けた後で元の位置へ戻る途中で、前の tick 以後に、台 rid のために戻れずにいるか
    （core.blocked の戻る枝が控える back_by）。摘む相のまま戻る人も入る。ロボットを待って立つ人・休憩の人・
    交換の人・摘み終えた人は除く。"""
    if q not in tr.displaced or p.phase in (P.WAITING, P.EXCHANGING, P.DONE) or p.rest_remaining_s > 0.0:
        return False
    tick, by = tr.back_by.get(q, (-9, ()))
    return tick >= tr.tick - 1 and rid in by


def _shut_in(w: World, tr: TrafficState, rid: int, k: Key, pid: int, yr: float, out: float) -> dict[int, float]:
    """(h10)「待つ場所が、ほかの人の邪魔になってはいけない」: この台 rid が今いる所のために、行きたい所へ行けずにいる、
    相手でない人 → 行きたい所の y。見るのは、台から見て相手の側（out と反対の側。out は、台が下がる向き。+1・-1）に
    いて、行きたい所が台の側にある人だけ（台が下がれば行ける人）。行きたい所 = 道を空けた人は、元の所（_held_back）。
    次の房へ歩けずにいる人は、その房（ほかの通路なら、この通路を出る端）。頼んでいる途中の人は入れない。"""
    got: dict[int, float] = {}
    for q in people_in(w, tr, k):
        p = w.pickers[q]
        if q == pid or q in tr.asking.get(rid, {}) or out * (p.pos[1] - yr) > EPS:
            continue
        if _held_back(tr, rid, q, p):
            y = tr.displaced[q][1]
        elif p.phase is P.MOVING and _stops_partner(tr, rid, q):
            y = _next_y(w, tr, q)
        elif p.phase in (P.STEP_OUT, P.STEP_BACK) and _stops_partner(tr, rid, q):   # cea21 F21 (r4)(r11)
            to = p.hand if p.phase is P.STEP_OUT else p.home
            if to is None or key_of(tr.rules, w.lane_pitch, to) != k:
                continue
            y = to[1]
        else:
            continue
        if out * (y - p.pos[1]) > EPS:
            got[q] = y
    return got


def _back_off(w: World, tr: TrafficState, rid: int, k: Key, pid: int, yr: float, dp: float, fill: float) -> float | None:
    """(h10)「待つ場所が、ほかの人の邪魔になってはいけない」: 相手の後ろで満杯を待つ台が、下がって待つ所の y（下がらないなら None）。
    呼ぶのは、枕地へ出るのでは間に合わない時（_keeps_waiting が None）。下がり始めるのは、前の tick に動かなかった台
    だけ（待つ所で満杯を待つ台と、人にふさがれて止まった台。動いている台は、そのまま進む）で、台のために行きたい所へ行けずにいる人（_shut_in）がいて、その人が止まったままの秒
    （満杯まで）が、下がって戻る秒 + 後でまた道を空けてもらって歩く往復の秒より長く、下がってから相手の所へ行っても間に合う時。待つ所は、その人の行きたい所の手前
    （横の範囲より離れた所）。そこが通路の外の時と、そこまでの道に、ほかの人か台がいる時は、下がらない。下がり始めたら、そこに着いて、道を空けた人がみな元の所へ戻るまで続ける（相手の所へ行くのが間に合わなくなれば、やめる）。だれにも頼まない。"""
    ru = tr.rules
    v = ru.speeds[rid]
    goal = w.robots[rid].goal
    assert goal is not None
    kept = decide.committed(tr, rid, BACK)
    if isinstance(kept, tuple) and kept[0] == pid and kept[3] >= tr.tick - 1:       # 間が空いた覚え（相手が替わった）は使わない
        gone = abs(yr - kept[1]) <= EPS and not any(q in tr.displaced for q in kept[2])
        if not gone and fill > (abs(yr - kept[1]) + abs(kept[1] - goal[1])) / v:      # 残りを下がって、相手の所へ行っても間に合う
            decide.commit(tr, rid, BACK, (*kept[:3], tr.tick))
            return kept[1]
    decide.forget(tr, rid, BACK)
    if tr.asking.get(rid) or rid in tr.busy0 or geometry.distance(tr.went_from.get(rid, (-1.0, -1.0)), w.robots[rid].pos) > EPS:
        return None                                        # 頼んでいる・荷役の途中・前の tick に動いた
    shut = _shut_in(w, tr, rid, k, pid, yr, -dp)
    if not shut:
        return None
    y_far = min(shut.values()) if dp > 0 else max(shut.values())
    spot = wait_place.behind_spot(y_far, dp, ru.band(rid), ru.height)
    y = spot.y
    others = [w.pickers[q].pos[1] for q in people_in(w, tr, k) if q != pid and q not in shut]
    others += [w.robots[q].pos[1] for q, kk in tr.at.items() if kk == k and q != rid]
    if spot.on_headland or any(dp * (yr - s) > 0.0 and dp * (s - y) > -ru.band(rid) for s in others):
        return None                                        # 待つ所が通路の外・下がる道に、ほかの人か台がいる
    if dp * (yr - y) <= EPS or fill <= max(2.0 * abs(yr - y) / v + 2.0 * abs(y_far - goal[1]) / ru.walk,
                                           (abs(yr - y) + abs(y - goal[1])) / v):
        return None
    decide.commit(tr, rid, BACK, (pid, y, tuple(shut), tr.tick))
    return y


def _keeps_waiting(w: World, tr: TrafficState, rid: int, k: Key, pid: int, yr: float, fill: float,
                   stop: float) -> tuple[float, str] | None:
    """(h10)「中で満杯を待つ間に、ほかを待たせる時は、枕地へ出て、入口で待つ」の条件。(出る枕地の y, 通り方) か None。
    待たせる = この台の横の範囲のために歩けずにいる、相手でない人（歩こうとしている人〈MOVING・SELF_TO_DEPOT・
    SELF_RETURN・STEP_OUT・STEP_BACK（cea21 F21）・DEPOT_PUSH（cea15 F25-1）〉で、止められた tick が前の tick 以後、この台から横の範囲 + 1 歩以内で、通路 k の台のうち、この台が
    いちばん近い人。ロボットを待って立つ人・この台が道を空けてもらっている人・空けた後で戻る途中の人は除く。ただし
    この台が、この相手の満杯を待って止まっている間〈tr.stood で、行く手 tr.path が前の tick 以後に無い〉は、空けた後で戻る途中の人のうち、この台から横の範囲 + 1 歩以内で、
    前の tick 以後にこの台のために戻れずにいる人は数える〈一覧 113。_held_back。走る途中・道をふさがれて止まる台は、満杯を待っていない〉）がいる、
    か、すれ違えないほかの台が、この通路の入口で待っている。出る枕地・通り方は (h5) と同じ見込みで比べる（両方の
    枕地 × 通り方。相手のいる側へ出る道は、相手も、ほかの人と同じに見る〈② と同じ〉）。出るのは、相手が満杯になる
    までの見込み > max(選んだ道で、出て、見込んだ場所へ戻って来るまで + 台が失う, 選んだ道で人が失う) + 入口で
    待つ台ごとの、入って用を済ませて出て来るまで（行き先がほかの通路なら、通り抜ける時間）、の時だけ。"""
    ru = tr.rules
    r = w.robots[rid]
    v, H = ru.speeds[rid], ru.height
    mine = [j for j in range(len(w.robots)) if tr.at.get(j) == k]
    reach = ru.band(rid) + ru.walk * tr.dt                 # 台の横の範囲 + 1 歩
    path = tr.path.get(rid)                                # 一覧 113: この相手の満杯を待って止まっていて、前の tick 以後に走ろうとしていない台
    standing = tr.stood.get(rid) == (k, pid) and (path is None or path.tick < tr.tick - 1)
    held = 0
    for q in people_in(w, tr, k):
        p = w.pickers[q]
        if q != pid and q not in tr.asking.get(rid, {}) and _held_back(tr, rid, q, p) \
                and standing and abs(p.pos[1] - yr) <= reach + EPS:
            held += 1                                      # 一覧 113: 空けた後、この台のために元の所へ戻れずにいる人
            continue
        if q == pid or p.phase not in (P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK, P.DEPOT_PUSH) \
                or q in tr.asking.get(rid, {}) \
                or q in tr.displaced or tr.blocked_tick.get(q, -9) < tr.tick - 1 \
                or abs(p.pos[1] - yr) > reach + EPS:
            continue
        near = min(mine, key=lambda j: abs(w.robots[j].pos[1] - p.pos[1]), default=None)
        held += near == rid
    cars = _queue_jobs(w, tr, rid, k, stop)
    if not wait_place.keeps_others_waiting(held, len(cars)):
        return None
    py = w.pickers[pid].pos[1]
    best = None
    never = fleet.locked(w, tr, rid)                       # cea15 F30 (6): 人を通した輪の中: 出るまで、満杯は来ない
    for out in (0.0, H):
        m = abs(yr - out) + abs(r.goal[1] - out)
        side = (out - yr) * (py - yr) > 0.0                # 相手のいる側へ出る道
        back = entry_return_s(w, tr, rid, r.goal[1], out)  # (h7) 入り直す入口へ戻る時間（is_stuck の枝と同じ。w132 だけ）
        # (h15) 台が 2 台以上の時: 出る道で台が失う時間は、ほかの台のために待つ見込みとの大きい方（is_stuck の枝と同じ）。
        # 「出てよいか」の条件にも、この値を使う
        other = fleet.car_wait_s(w, tr, rid, k, yr, out, 0.0) if len(w.robots) > 1 and abs(out - yr) > EPS else 0.0
        for how, car, per in _legs(w, tr, rid, k, yr, out, pid, partner=side):
            car = max(car, other)
            if car == INF:
                continue
            # 「出る枕地は、出てよい（満杯までに間に合う）枕地・通り方の中から、『待つ入口・出る枕地』の式で選ぶ」:
            # 候補ごとに先に間に合うかを見て、通った物だけを比べる
            # 止めている間は、満杯は進まない。D2: どけるまで（相手の次の歩きを止めなくなるまで。wait_place.unblock_s）
            # + 道でほかの台を待つ秒（出る道は、枕地に着けば止めなくなる。相手のいる側へ出る道は、枕地に着くまで: unblock_s）
            full = fill + (wait_place.unblock_s(yr, w.pickers[pid].pos[1], _next_y(w, tr, pid), out, ru.band(rid), v,
                                                True) + car if _stops_partner(tr, rid, pid) else 0.0)
            if not _in_time(INF if never else full, m / v, car, per, cars):   # cea15 F30 (6)
                continue
            # (h10)「待つ入口・出る枕地は、(h5) と同じ見込みで比べる」: max(満杯まで, 道のり ÷ 速さ + 台が失う) +
            # 人が失う × 重み（+ (h7) の戻る時間）。同じなら近い枕地
            row = (round(early_way_cost(full, m, v, car, per, ru.weight) + back, 6),
                   out != (0.0 if yr <= H - yr else H), out, how)
            best = row if best is None or row[:2] < best[:2] else best
    return None if best is None else (best[2], best[3])     # 1 つも間に合わなければ、出ない


def _held(w: World, tr: TrafficState, rid: int, k: Key, pid: int, spot: float, run_s: float,
          fill: float) -> float:
    """待つ所 spot に台が止まると、台と通れない組になる、相手でない人が、台が待つ間に失う時間の合計。
    組 = 待つ所から、通路に沿って横の範囲以内にいる人（相手を除く）と箱。幅の式（core.judge）で、人が寄っても
    通れない時だけ数える（動かずに・寄れば通れる人は、失わない）。待って立っている人は、組には入れるが、
    失う時間は 0。待つ所が枕地の上なら 0（枕地で待つ台は、通路の人を止めない）。"""
    ru = tr.rules
    if spot <= EPS or spot >= ru.height - EPS:
        return 0.0
    band, xc = ru.band(rid), _xc(w, k)
    near = [q for q in people_in(w, tr, k) if q != pid and abs(w.pickers[q].pos[1] - spot) <= band + EPS]
    crates = [c.pos[0] > xc for c in w.ground
              if key_of(ru, w.lane_pitch, c.pos) == k and abs(c.pos[1] - spot) <= band + EPS]
    if judge(tr, rid, [w.pickers[q].pos[0] > xc for q in near], crates) < HARD_PERSON:
        return 0.0
    return sum(wait_place.held_beside_spot_s(fill, run_s, ru.exchange_time, spot, w.pickers[q].pos[1], band)
               for q in near if w.pickers[q].phase is not P.WAITING)


def _next_y(w: World, tr: TrafficState, pid: int) -> float:
    """D2 の「相手の歩き」の終わりの y: 次の房（歩く人は seq[i]、摘む人はその次。無ければ今の所）。次の房が別の
    通路なら、この通路を出る端（次の房までの歩きが短い方の枕地）。"""
    p = w.pickers[pid]
    ru = tr.rules
    to = depot_mod.walk_goal(w, pid)                       # cea15 F25-1: 拠点へ歩く人は、この通路を出る端。戻る人は、元の場所
    if to is not None:
        k = key_of(ru, w.lane_pitch, p.pos)
        if k is None or key_of(ru, w.lane_pitch, to) == k:
            return to[1]
        return min(walk_ends(ru, w.lane_pitch, k, p.pos[1]), key=lambda e: abs(p.pos[1] - e) + abs(e - to[1]))
    nxt = p.i if p.phase is P.MOVING else p.i + 1
    if nxt >= len(p.seq):
        return p.pos[1]
    q = p.seq[nxt]
    k = key_of(ru, w.lane_pitch, p.pos)
    if k is None or key_of(ru, w.lane_pitch, (q.x, q.y)) == k:
        return q.y
    return min(walk_ends(ru, w.lane_pitch, k, p.pos[1]), key=lambda e: abs(p.pos[1] - e) + abs(e - q.y))   # cea21 F21 (r2)


def _stops_partner(tr: TrafficState, rid: int, pid: int) -> bool:
    """相手 pid が、向かうこの台 rid に止められて歩けずにいるか（(h10)。ユーザー判断 2026-12-23）。次の房へ歩けずにいる（前の tick 以後）。
    この間は摘めないので、満杯までの見込みは減らない。"""
    tick, by = tr.blocked_by.get(pid, (-9, ()))            # blocked_tick は、道を空ける・戻る歩きでも進むので、使わない
    return tick >= tr.tick - 1 and rid in by


def _legs(w: World, tr: TrafficState, rid: int, k: Key, y0: float, y1: float, pid: int,
          partner: bool = False, lead_m: float = 0.0) -> list[tuple[str, float, float]]:
    """通路 k を y0 → y1 へ進む道の、通り方ごとの (通り方, 台が失う秒, 人が失う秒)。比べない（loss.leg の
    秒を並べるだけ。選ぶのは decide）。通れない組が無ければ ("none", 0, 0) の 1 つ。有れば、「待つ」
    ("wait", 解けるまで, 0) と「道を空けてもらう」("ask", 台が遅れる秒, 人が失う秒) の、できる物。どちらも
    できなければ ("wait", ∞, 0)。partner が真なら、相手も、ほかの人と同じに見て、頼める（② の見込み）。
    lead_m は、今の所から y0 まで走る道のり（入り直す道なら、出る道 + 渡る分。(h5) の「待つ」は、そこへ着くまでの
    走る時間を引く。loss.leg の lead_m）。cea21 F21: 台の点を越える足は ("wait", ∞, 0) の 1 つ。"""
    if cut(w, k, y0, y1):                                  # cea21 F21: 点を越える足は、通れない（∞）
        return [("wait", INF, 0.0)]
    g = leg(w, tr, rid, k, y0, y1, frozenset() if partner else frozenset({pid}), partner, lead_m=lead_m)
    if not g.blocked:
        return [("none", 0.0, 0.0)]
    out = []
    if g.wait_s != INF:
        out.append(("wait", g.wait_s, 0.0))
    if g.delay_s != INF:
        out.append((ASK, g.delay_s, g.person_s))
    return out or [("wait", INF, 0.0)]


def _ahead(w: World, tr: TrafficState, rid: int, k: Key, pid: int, yr: float, rear: float, gy: float,
           dp: float, fill: float) -> list[tuple[Cand, Job]]:
    """(h10)「満杯を待つ場所」の、台が相手の先の側にいる時の候補: ① 見込んだ場所の先で待つ・② 相手に道を
    空けてもらって、摘み終えた側の枕地へ出る・③ 枕地へ出る（先の側の枕地と、相手に頼まずに出る、摘み終えた
    側の枕地）。道ごとに、通り方（待つ・道を空けてもらう）を別の候補にし、②③ は、入り直す入口ごとにも別の
    候補にする（ここでは比べない）。見込みは est/wait_place.ahead_options（max(満杯まで, 道のり ÷ 速さ + 台が
    失う) + 人が失う × 重み）。選ぶのは decide（slot "spot"）。
    key = (名前, 出る枕地, 入り直す入口, 相手)。名前: beyond（① 待って進む）・beyond_ask（① 頼んで進む）・
    ask_partner（② 相手のいる側へ、頼んで出る）・go_round（③ 頼まずに出る）・go_round_ask（③ 先の側へ、
    ほかの人に頼んで出る）。入り直した後の道で頼む見込みの物は、入り直す入口を (入口, "ask") と書く。"""
    ru = tr.rules
    band, v, H = ru.band(rid), ru.speeds[rid], ru.height
    xc = _xc(w, k)
    done_end = 0.0 if dp > 0 else H
    far_end = H - done_end
    by = clip(w, k, yr, wait_place.beyond_spot(gy, dp, band, H).y)                    # cea21 F21
    came = _coming_in(tr, rid, w.robots[rid].bin_count, yr, by, dp)   # 入って来た台は、見込んだ場所の先まで進む（(h5)）
    go = came or dp * (yr - by) <= EPS                     # 待つ所の手前（まだ着いていない）台は、今までどおり待つ所へ
    if not go:
        # D1（決め 2026-12-23）: 入って来た台でない、待つ所より先にいる ① の台（受け渡しの後に残った台）は、
        # 今の待つ所へ行って待つ。ただし、そこへの道に待つ・頼むが要る（失う時間が 0 でない）間は、動かずに今いる
        # 所で待つ（① の道では頼まない）。毎 tick 見直す。止まって待つ間の、台の横の人が失う時間（_held）は、今いる所で
        other = fleet.car_wait_s(w, tr, rid, k, yr, by, 0.0) if len(w.robots) > 1 else 0.0
        go = other <= EPS and any(c <= EPS and p <= EPS for _h, c, p in _legs(w, tr, rid, k, yr, by, pid))
    y_a = by if go else yr
    y_b = clip(w, k, yr, wait_place.behind_spot(rear, dp, band, H).y)   # 相手の後ろの待つ所（ahead_options と同じ所。cea21 F21）
    halted = _stops_partner(tr, rid, pid)                  # この台がどけるまで、相手の満杯は進まない
    y_nx = _next_y(w, tr, pid)                             # D2: 相手の歩きの終わり
    py0 = w.pickers[pid].pos[1]

    def on_end(y: float) -> bool:
        """y が通路の端（枕地）か（49: ① の待つ所が端を越えて枕地になる時も、着けば止めなくなる）。"""
        return y <= EPS or y >= H - EPS

    def held_at(end: float | None, spot: float, run_m: float) -> float:
        """待つ所 spot（その候補で台が実際に待つ所。① は y_a、入り直す候補は入り直して待つ所）の横の人が失う時間
        （_held。run_m は、そこへ着くまでの道のり）。end は、その候補の出る枕地（None は ①）。① の満杯までの
        見込みは「どけるまで」も足す（どこでも同じ）。道でほかの台を待つ秒は、ここでは足さない。"""
        if end is not None:                                # 入り直す候補は、ちょうど着くように入る: 交換の時間だけ
            return _held(w, tr, rid, k, pid, spot, 0.0, 0.0)
        un = 0.0 if not halted else wait_place.unblock_s(yr, py0, y_nx, y_a, band, v, on_end(y_a))
        return _held(w, tr, rid, k, pid, spot, run_m / v, fill + un)
    held = held_at(None, y_a, abs(y_a - yr))
    kept = decide.committed(tr, rid, SPOT)
    if not (isinstance(kept, tuple) and len(kept) == 4):
        kept = None
    out: dict[tuple, tuple[Cand, Job]] = {}
    round_m_ = round_m(w, k)                               # cea21 F21: 点の無い通路を渡る（点が無ければ 2 × 畝間 + H）
    y_in0 = clip(w, k, yr, wait_place.beyond_spot(gy, dp, band, H).y)   # 45: 入り直す候補が待つ所（下の y_in と同じ。cea21 F21）
    held_o = held_at(done_end, y_in0, abs(yr - done_end) + round_m_ + abs(y_in0 - far_end))   # ② 渡って
    held_f = held_at(far_end, y_in0, abs(yr - far_end) + abs(y_in0 - far_end))               # ③ 同じ入口から

    def free_s(end: float | None, car: float) -> float:
        """D2: 相手を止めている間の「どけるまで」（wait_place.unblock_s）+ 道でほかの台を待つ秒 car。end は出る枕地
        （None は ① の待つ所 y_a へ）。③ は、枕地に着けば止めなくなる（早い方）。② は、相手のいる側を通るので、枕地に
        着くまで（unblock_s が、相手の今の所で分ける）。"""
        if not halted:
            return 0.0
        to = y_a if end is None else end
        return wait_place.unblock_s(yr, w.pickers[pid].pos[1], y_nx, to, band, v, end is not None or on_end(to)) + car

    def entering(e: float, y1: float, lead: float, waited: float) -> list[tuple[float, float]]:
        """入口 e から y1 へ入り直す道の、通り方ごとの (台, 人)。lead は、今の所からその入口まで走る道のり（(h5) の
        「待つ」は、着くまでの走る時間を引く）。(h15) 台が 2 台以上の時は、台が失う時間を、入口に着いた後にほかの台の
        ために待つ見込みとの大きい方に。入口に着く時刻には、出る道で待つ秒 waited も入れる（lead + waited × 速さ）:
        出る道で、もう待った台は、着く時には離れているので、二重に数えない。"""
        legs = [(car, per) for _h, car, per in _legs(w, tr, rid, k, e, y1, pid, lead_m=lead)]
        if len(w.robots) < 2 or abs(y1 - e) <= EPS:
            return legs
        other = fleet.car_wait_s(w, tr, rid, k, e, y1, lead + waited * v)
        return [(max(c, other), p) for c, p in legs]

    def back_in(lead: float, waited: float) -> list[tuple[float, float]]:
        """相手の後ろへ入り直す道（摘み終えた側の入口から）。"""
        return entering(done_end, y_b, lead, waited)

    y_in = clip(w, k, yr, wait_place.beyond_spot(gy, dp, band, H).y)   # cea21 F21。先の側の入口から入り直して着く、見込んだ場所の先（戻らない決まりは、入り直した後には無い）

    def front_in(lead: float, waited: float) -> list[tuple[float, float]]:
        """見込んだ場所の先へ、先の側の入口から入り直す道。"""
        return entering(far_end, y_in, lead, waited)
    to_behind, to_beyond = abs(y_b - done_end), abs(y_in - far_end)

    def cheapest_leg(legs: list[tuple[float, float]], m: float, car0: float, per0: float,
                     add: float = 0.0, fadd: float = 0.0) -> tuple[float, float]:
        """入り直す道の通り方を、その候補の最後の見込み（max(満杯まで, 道のり ÷ 速さ + 台が失う) + 人が失う ×
        重み。(h10) の「満杯までは数えない」を当てた後）で選ぶ。car0・per0 は、その候補の前の足で失う秒。"""
        return min(legs, key=lambda g: early_way_cost(fill + fadd, m, v, car0 + g[0], per0 + g[1] + add, ru.weight))
    def cw(y0: float, y1: float, legs: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
        """(h15) 台が 2 台以上の時: 道で台が失う時間を、ほかの台のために待つ見込みとの大きい方に（入口の側と同じ形）。"""
        if len(w.robots) < 2 or abs(y1 - y0) <= EPS:
            return legs
        other = fleet.car_wait_s(w, tr, rid, k, y0, y1, 0.0)
        return [(h, max(c, other), p) for h, c, p in legs]
    legs_a = _legs(w, tr, rid, k, yr, y_a, pid)
    if not go:                                             # D1: 動かずに待つ台は、① の道で失う秒が 0（動かない。頼まない）
        legs_a = [("none", 0.0, 0.0)]
    for ha, ca, pa in cw(yr, y_a, legs_a):                 # ① の道
        for hf, cf, pf in cw(yr, far_end, _legs(w, tr, rid, k, yr, far_end, pid)):          # 先の側の枕地へ出る道
            for ho, co, po in cw(yr, done_end, _legs(w, tr, rid, k, yr, done_end, pid, True)):   # 摘み終えた側の枕地へ出る道
                out_m, far_m = abs(yr - done_end), abs(yr - far_end)
                fo, ff = free_s(done_end, co), free_s(far_end, cf)   # D2: 選ぶ見込みも、その候補の「どけるまで」を足して
                # ② 同じ入口から
                bc, bp = cheapest_leg(back_in(out_m, co), out_m + to_behind, co, po, fadd=fo)
                # ② 渡って
                rfc, rfp = cheapest_leg(front_in(out_m + round_m_, co), out_m + round_m_ + to_beyond, co, po, held_o, fo)
                # ③ 同じ入口から
                fbc, fbp = cheapest_leg(front_in(far_m, cf), far_m + to_beyond, cf, pf, held_f, ff)
                # ③ 渡って
                rbc, rbp = cheapest_leg(back_in(far_m + round_m_, cf), far_m + round_m_ + to_behind, cf, pf, fadd=ff)
                o1, o2, o3, o4, o5 = wait_place.ahead_options(
                    yr, rear, gy, dp, band, H, v, ru.walk, fill, ru.weight,
                    beyond_others_s=pa + held, round_m=round_m_, far_others_s=pf,
                    partner_loss_s=po, beyond_car_s=ca, out_car_s=co, far_car_s=cf,
                    behind_car_s=bc, behind_others_s=bp,
                    round_behind_car_s=rbc, round_behind_others_s=rbp,
                    round_beyond_car_s=rfc, round_beyond_others_s=rfp + held_o,
                    far_beyond_car_s=fbc, far_beyond_others_s=fbp + held_f, stay=not go,
                    behind_y=y_b if has_blocks(w) else None, beyond_y=by if has_blocks(w) else None)   # cea21 F21
                again = (lambda e: (e, ASK) if ha == ASK else e)           # 入り直した後に、① の道を通る物
                if ha == ASK:
                    rows = [(("beyond_ask", None, None, pid), ASK, o1, Job((xc, y_a), None, True, must_ask=True))]
                else:
                    rows = [((wait_place.BEYOND, None, None, pid), WAIT, o1,
                             Job((xc, y_a), None, True, ha == "none" and go))]
                if ho == ASK:
                    job = Job((xc, done_end), None, True, True, ask_target=True, must_ask=True)
                    rows += [((wait_place.ASK_PARTNER, done_end, o2.enter_end, pid), ASK, o2, job),
                             ((wait_place.ASK_PARTNER, done_end, again(o3.enter_end), pid), ASK, o3, job)]
                else:
                    job = Job((xc, done_end), None, True, ho == "none", ask_target=ho == "wait")
                    rows += [((wait_place.GO_ROUND, done_end, o2.enter_end, pid), DETOUR, o2, job),
                             ((wait_place.GO_ROUND, done_end, again(o3.enter_end), pid), DETOUR, o3, job)]
                name, kind = ("go_round_ask", ASK) if hf == ASK else (wait_place.GO_ROUND, DETOUR)
                job = Job((xc, far_end), None, True, hf != "wait", must_ask=hf == ASK)
                rows += [((name, far_end, again(o4.enter_end), pid), kind, o4, job),
                         ((name, far_end, o5.enter_end, pid), kind, o5, job)]
                for key, kd, o, jb in rows:
                    if has_blocks(w) and not _reach_row(w, k, yr, key, o, y_b, y_in, done_end):   # cea21 F21 (r1)
                        continue
                    # (h7) ②③ は、入り直す入口へ戻る時間を足す（_gates と同じ形。w132 だけ。ほかは 0）
                    back = 0.0 if o.enter_end is None else entry_return_s(
                        w, tr, rid, y_b if abs(o.enter_end - done_end) <= EPS else y_in, o.enter_end)
                    cost = o.cost_s
                    if halted and cost != INF:             # 満杯 = どけるまで + 残り。どけない（今いる所で待つ）なら ∞
                        free = free_s(key[1], co if key[1] == done_end else cf if key[1] is not None else ca)
                        cost = early_way_cost(fill + free, o.length_m, v, o.car_loss_s, o.person_loss_s, ru.weight)
                    out.setdefault(key, (Cand(key, kd, cost + back), jb))
    if kept is not None and kept not in out:               # 出ると決めた候補は、名前を替えない（頼んだ後も同じ候補）
        for key in list(out):
            if key[1] == kept[1] and key[2] == kept[2]:
                c, jb = out.pop(key)
                out[kept] = (Cand(kept, c.kind, c.cost_s), jb)
                break
    return list(out.values())


def _reach(w: World, pid: int, pos: Coordinate) -> Coordinate:
    """cea21 F21: pos に台が入れなければ、作業者 pid の渡す場所（predict.hand_for。ロボットの来る側は 1 台めの行き先）。
    入れる・点が無ければ pos のまま。"""
    if not has_blocks(w) or geometry.reachable(pos, w.traffic.rules.height, w.vehicle_pitch):
        return pos
    from .. import predict                                 # predict は traffic を読むので、ここで読む
    return predict.hand_for(w, pid, pos)


def _reach_row(w: World, k: Key, yr: float, key: tuple, o, y_b: float, y_in: float, done_end: float) -> bool:
    """cea21 F21 (r1): _ahead の候補が、台の点を越えずに通れるか。出る枕地 key[1]（None は ①）へ yr から出られ、
    入り直す入口 o.enter_end（(入口, "ask") の形もある。None は入り直さない）から、入り直して待つ所
    （摘み終えた側なら y_b、先の側なら y_in）へ届くこと。"""
    if key[1] is not None and cut(w, k, yr, key[1]):
        return False
    e = o.enter_end[0] if isinstance(o.enter_end, tuple) else o.enter_end
    if e is None:
        return True
    spot = y_b if abs(e - done_end) <= EPS else y_in
    if cut(w, k, e, spot):
        return False
    crossing = key[1] is not None and abs(e - key[1]) > EPS   # 出た枕地と違う枕地から入り直す = ほかの通路を渡る
    return not crossing or round_m(w, k) != INF


leaving = decide.leaving                                   # 出ると決めた台を読む口は、decide の 1 つ


def _near(w: World, tr: TrafficState, rid: int, target: Coordinate, stop: float, skip: frozenset[int]) -> Job:
    """人・箱 target のそば（受け渡しの距離の手前。(w4)）への行き先。同じ通路の中なら、今いる側から寄る。
    外からは、着くまでの時間 + 人が失う時間 × 重み の小さい入口から。"""
    ru = tr.rules
    r = w.robots[rid]
    k = key_of(ru, w.lane_pitch, target)
    if k is None:                                          # 枕地の上の相手・箱: (w4) 受け渡しの距離の手前で止まる
        dx = r.pos[0] - target[0]                          # 今いる側から寄る（もう距離の中なら、x はそのまま）
        gx = min(max(0.0, stop - 1e-7), abs(dx))
        return Job((target[0] + (gx if dx > 0.0 else -gx), _end(tr, target[1])))
    xc = _xc(w, k)
    gy = max(0.0, stop - abs(target[0] - xc) - 1e-7)
    if tr.at.get(rid) == k:
        side = -1.0 if r.pos[1] <= target[1] else 1.0
        y1 = _clip(tr, target[1] + side * gy)
        out = _shut_out(w, tr, rid, k, y1, skip)           # cea15 F29 (4)
        return Job((xc, out)) if out is not None else Job((xc, y1), near=(target[1], gy))
    decide.forget(tr, rid, SHUT)
    side = -1.0 if _end(tr, r.pos[1]) <= EPS else 1.0      # 入口は、道の候補で選ぶ（route.ways）
    return Job((xc, _clip(tr, target[1] + side * gy)), near=(target[1], gy))


def _shut_out(w: World, tr: TrafficState, rid: int, k: Key, y1: float, skip: frozenset[int]) -> float | None:
    """cea15 F29 (4): 人 1 人の横も通れない台が、行き止まりのある通路 k の中で、y1 までの道の人を、待っても頼んでも
    どかせない時に、一度出る枕地の y。出るまで続ける。出た後は、入口で、その人に枕地へ出てもらってから入る（use_ask の (p4)）。
    当たらなければ None（箱でふさがれている時は、出ても変わらないので None）。"""
    if tr.rules.regime != 3 or not dead_lane(w, k):
        return None
    r = w.robots[rid]
    who = (r.serving, None if r.target is None else r.target.cid)   # 用が替わったら、比べ直す
    held = decide.committed(tr, rid, SHUT)
    if isinstance(held, tuple) and (held[0], held[2]) == (k, who):
        return held[1]
    y = r.pos[1]
    go = leg(w, tr, rid, k, y, y1, skip)
    if not go.blocked or go.crate or go.wait_s != INF or go.delay_s != INF:
        return None
    e = min(ends(w, k, y), key=lambda q: abs(q - y))
    decide.commit(tr, rid, SHUT, (k, e, who))
    return e


def _let_walk(w: World, tr: TrafficState, rid: int) -> Job | None:
    """cea15 F29 (2): 巡回型の台 rid が、残った最後の 1 人の歩きを止めた時の行き先 = 相手と反対の側の、通路の入口。相手が
    歩き終えるまで、そこで待つ（ほかに訪ねる人がいる間は、次の人へ離れるので、当たらない）。当たらなければ None。"""
    r = w.robots[rid]
    pid = r.serving
    p = w.pickers[pid]
    if p.phase is not P.MOVING or any(q.phase is not P.DONE for i, q in enumerate(w.pickers) if i != pid):
        decide.forget(tr, rid, LET_WALK)
        return None
    k = tr.at.get(rid)
    if decide.committed(tr, rid, LET_WALK) != pid:
        tick, by = tr.blocked_by.get(pid, (-9, ()))
        if k is None or tick < tr.tick - 1 or rid not in by:
            return None
        decide.commit(tr, rid, LET_WALK, pid)
    if k is None:
        return Job(r.pos, None, True)
    near = ends(w, k, r.pos[1]) if has_blocks(w) else (0.0, tr.rules.height)
    e = 0.0 if r.pos[1] <= p.pos[1] else tr.rules.height
    return Job((_xc(w, k), e if e in near else near[0]), None, True)


def _room(w: World, tr: TrafficState, rid: int, at: Coordinate, stop: float) -> float:
    """cea15 F29 (6): 渡す場所 at へ相手を迎えに行く台 rid の、止まる距離。相手がまだ渡す場所に着いていない（よけた後に戻る途中・
    箱を持って歩く途中）間は、機体の真横に人が立てない幅でも相手が着けるように、機体の長さの半分 + 0.05 m は手前で待つ。"""
    pid = w.robots[rid].serving
    p = w.pickers[pid]
    k = key_of(tr.rules, w.lane_pitch, at)
    if at == p.pos or k is None or not (p.phase is P.STEP_OUT or (p.phase is P.WAITING and pid in tr.displaced)):
        return stop
    return max(stop, abs(at[0] - _xc(w, k)) + tr.rules.sizes[rid].length / 2.0 + 0.05)


def note_outside(w: World, tr: TrafficState, rid: int) -> None:
    """(h10) 通路の外にいて、用のある台は、枕地から入る台（① は、見込んだ場所の先まで進む）。相手でなく、入った事そのものを
    覚える（相手が替わっても残す）。荷台の箱数を控え、受け渡しをしたら（箱数が替わったら）解く。人・箱へ向かう台は job_of
    が、拠点へ戻る台（通路を渡る途中で、次の相手へ呼び戻される事が在る）は cars.drive_for が、毎 tick 呼ぶ。"""
    r = w.robots[rid]
    if tr.at.get(rid) is None and r.phase is not R.IDLE:
        decide.commit(tr, rid, CAME, r.bin_count)
    _forget_full(w, tr, rid)


def _forget_full(w: World, tr: TrafficState, rid: int) -> None:
    """出ると決めた覚え（slot "spot"）は、その相手へ向かう間だけ。
    D5 の覚え（FULL と、引き返して渡す HAND_BACK）は、相手が満杯で待つ間だけ。渡したら（相手が待つのを終えた・
    台が相手へ向かうのをやめた）消す。job_of・drive_for（note_outside）が、毎 tick 呼ぶ。"""
    r = w.robots[rid]
    to = mate(r) if r.phase is R.TO_PICKUP else None     # 今、向かっている相手
    kept = decide.committed(tr, rid, SPOT)
    if isinstance(kept, tuple) and len(kept) == 4 and kept[3] != to:
        decide.forget(tr, rid, SPOT)                       # (h10) 相手が外れた・替わった: 出ると決めた事を解く
    if decide.leaving(tr, rid) is None:
        decide.forget(tr, rid, WAY)                        # 出ると決めていない間は、通り方の覚えを残さない
        decide.forget(tr, rid, OTHERS)
    if to is not None and w.pickers[to].phase is P.WAITING:
        return
    decide.forget(tr, rid, FULL)
    decide.forget(tr, rid, AROUND)                         # 受け渡しが済んだ: 次の受け渡しでは、また 1 回回れる
    kept = decide.committed(tr, rid, SPOT)
    if isinstance(kept, tuple) and kept and kept[0] == HAND_BACK:
        decide.forget(tr, rid, SPOT)


_LEAVE_ASK = ("go_round_ask", wait_place.ASK_PARTNER)   # 枕地へ出る候補の名前（頼んで出る物）
_LEAVE = (HELD, wait_place.GO_ROUND) + _LEAVE_ASK       # 枕地へ出る候補の名前（_ahead の ②③ と、HELD）


def _cheapest(w: World, tr: TrafficState, rid: int, legs: list[tuple[str, float, float]], other: float
              ) -> tuple[str, float, float]:
    """道の通り方のうち、台が失う + 人が失う × 重み の小さい物（台が失うは、ほかの台を待つ見込み other との大きい方）。"""
    ws = tr.rules.weight
    return min(((h, max(c, other), p) for h, c, p in legs), key=lambda g: g[1] + g[2] * ws)


def _still_out(w: World, tr: TrafficState, rid: int, k: Key, kept: tuple, stop: float) -> tuple:
    """(h10) 枕地へ出ると決めた覚え kept を、この tick も続けるか見直して返す（替えたら覚え直す。通り方は _out_how）。
    出る枕地は替えない。通り方は、まだだれにも頼んでいない間は、その枕地への通り方を毎 tick、出る枕地を選ぶ時と同じ
    見込み（early_way_cost）で比べ、小さい方（同じなら今の通り方）。ほかを待たせるので出ると決めた台（_keeps_waiting）は、
    決める時と同じ「満杯までに間に合う」物だけを比べ、1 つも無ければ、失う時間（台 + 人 × 重み。満杯までの秒で隠さ
    ない）の小さい方（同じなら今の通り方）。頼んだ後は、待つへ替えない。
    ①②③ のどれで出ると決めた台も同じ。
    その枕地への通り方がどれも ∞ の時だけ、出る枕地から選び直す。満杯で待つ相手がこの通路にいて、両方の枕地が
    どの通り方も ∞ なら、引き返して渡す道も見る。選べる物が無ければ、そのまま。"""
    ru, r, pid = tr.rules, w.robots[rid], kept[3]
    p, yr, v, H = w.pickers[pid], r.pos[1], ru.speeds[rid], ru.height

    full = p.phase is P.WAITING
    back_y = p.pos[1] if full or r.goal is None else r.goal[1]   # 出た後に、入り直して行く所
    fill = 0.0 if full else fill_s(w, tr, pid)

    others = decide.committed(tr, rid, OTHERS) == pid      # ほかを待たせるので出ると決めた台
    cars = _queue_jobs(w, tr, rid, k, stop) if others else []

    def costs(end: float) -> list[tuple[str, float, float, bool]]:
        return _exit_costs(w, tr, rid, k, pid, end, back_y, fill, cars)
    ways = costs(kept[1])
    old = decide.committed(tr, rid, WAY)
    was = old if isinstance(old, tuple) and old[:2] == (kept[1], pid) else None
    how = was[2] if was is not None else _first_how(kept)
    asked = bool(tr.asking.get(rid)) or (was is not None and was[3])
    if ways:
        if asked:
            how = ASK
        else:
            by = 1                                         # 比べる値: 見込み
            if others:                                     # 間に合う物だけを、見込みで比べる
                by = 1 if any(g[3] for g in ways) else 2   # 1 つも無ければ、どれも、失う時間で比べる
                ways = [g for g in ways if g[3]] or ways
            how = min(ways, key=lambda g: (round(g[by], 6), g[0] != how))[0]
        if kept[0] == HELD and kept[2] != how:
            kept = (HELD, kept[1], how, pid)
            decide.commit(tr, rid, SPOT, kept)
        decide.commit(tr, rid, WAY, (kept[1], pid, how, asked))
        return kept
    end = H - kept[1]
    cands = [Cand((HELD, end, how, pid), ASK if how == ASK else DETOUR, cost, loss)
             for how, cost, loss, _ok in costs(end)]
    if not cands and full and key_of(ru, w.lane_pitch, p.pos) == k:
        gy = max(0.0, stop - abs(p.pos[0] - _xc(w, k)) - 1e-7)
        y_back = _clip(tr, p.pos[1] + (-1.0 if yr <= p.pos[1] else 1.0) * gy)
        for how, car, per in _legs(w, tr, rid, k, yr, y_back, pid):
            if car != INF:
                cost = early_way_cost(0.0, abs(yr - y_back), v, car, per, ru.weight)
                cands.append(Cand((HAND_BACK, None, None, pid), ASK if how == ASK else WAIT, cost,
                                  car + per * ru.weight))
    if cands:
        decide.release(tr, rid, SPOT)
        c = decide.decide(tr, rid, SPOT, cands)
        kept = c.key
        decide.commit(tr, rid, SPOT, kept)
        if kept[0] == HAND_BACK:
            decide.commit(tr, rid, FULL, pid)
            _start_out(w, tr, rid, k, y_back, ASK if c.kind == ASK else "wait", pid, back=True)
        else:
            _start_out(w, tr, rid, k, kept[1], kept[2], pid)
            if others:
                decide.commit(tr, rid, OTHERS, pid)
    return kept


def _exit_costs(w: World, tr: TrafficState, rid: int, k: Key, pid: int, end: float, back_y: float, fill: float,
                cars: list[float]) -> list[tuple[str, float, float, bool]]:
    """(h10) 通路 k の中の台 rid が、枕地 end へ出る、∞ でない通り方ごとの (通り方, 見込み, 失う時間〈台 + 人 × 重み〉,
    満杯までに間に合うか)（_still_out の比べ。back_y は出た後に入り直して行く所、fill は相手の満杯までの秒、cars は
    入口で待つ台の用の秒）。"""
    ru, r, p = tr.rules, w.robots[rid], w.pickers[pid]
    yr, v = r.pos[1], ru.speeds[rid]
    side = (end - yr) * (p.pos[1] - yr) > 0.0              # 相手のいる側へ出る道
    ways = [g for g in _legs(w, tr, rid, k, yr, end, pid, partner=side) if g[1] != INF]
    other = 0.0                                            # (h15) ほかの台のために待つ見込みとの大きい方
    if ways and len(w.robots) > 1 and abs(end - yr) > EPS:
        other = fleet.car_wait_s(w, tr, rid, k, yr, end, 0.0)
    out, m = [], abs(yr - end) + abs(back_y - end)
    for how, car, per in ways:
        car, wait = max(car, other), fill
        if _stops_partner(tr, rid, pid):                   # 止めている間は、満杯は進まない（_keeps_waiting と同じ）
            wait += car + wait_place.unblock_s(yr, p.pos[1], _next_y(w, tr, pid), end,
                                               ru.band(rid), v, True)
        cost = early_way_cost(wait, m, v, car, per, ru.weight)
        cost += entry_return_s(w, tr, rid, back_y, end)    # (h7)
        out.append((how, cost, car + per * ru.weight, _in_time(wait, m / v, car, per, cars)))
    return [g for g in out if g[1] != INF]


def _hand_back(w: World, tr: TrafficState, rid: int, k: Key, pid: int, stop: float, fresh: bool) -> Job:
    """(h10) 引き返して渡すと決めた台（slot "spot" が HAND_BACK）の、この tick の行き先。「出る」へは戻らない: 道の候補は、
    同じ通路の中をまっすぐ戻る道だけ（Job.straight。待つ・頼むは、ふつうの (h5) のとおり毎 tick 比べ、頼んだら続ける）。
    ただし、戻る道が「待つ」も「頼む」も選べない（どれも ∞）時だけ、出る道から選び直し、選べたら「出続ける」と決めた
    事にする（_still_out の例外の逆。その後は出続ける側の決まりのまま）。出る道も全部 ∞ なら、引き返すのまま待つ。
    fresh は、この tick に引き返すと決めた（_full_on_the_way・_still_out が選んだ）事: その tick は選び直さない（同じ
    tick の中で 2 つの選び直しが呼び合わない。7d の注意）。相手が今の通路 k にいない間は、どちらも当てない（一覧 96）。"""
    ru, r, p = tr.rules, w.robots[rid], w.pickers[pid]
    near = _near(w, tr, rid, p.pos, stop, frozenset({pid}))
    if key_of(ru, w.lane_pitch, p.pos) != k:
        # 相手が今の通路にいない（ほかの台に頼まれて、隣の通路・枕地の上へ離れた）間は、戻る道が無い: まっすぐの決まりも
        # 選び直しも当てず、(h5) のとおり道を選ぶ。HAND_BACK の覚えは消さない（相手が戻れば、また当てる。一覧 96）
        return near
    back = replace(near, straight=True)
    if fresh:
        return back
    yr = r.pos[1]
    y_back = back.D[1]
    ob = fleet.car_wait_s(w, tr, rid, k, yr, y_back, 0.0) if len(w.robots) > 1 and abs(y_back - yr) > EPS else 0.0
    if any(max(c, ob) != INF for _h, c, _p in _legs(w, tr, rid, k, yr, y_back, pid)):
        return back                                        # 戻る道が選べる: 引き返すのまま
    cands = [Cand((HELD, end, how, pid), ASK if how == ASK else DETOUR, cost, loss)
             for end in (0.0, ru.height)
             for how, cost, loss, _ok in _exit_costs(w, tr, rid, k, pid, end, p.pos[1], 0.0, [])]
    if not cands:
        return back                                        # 出る道も全部 ∞: 引き返すのまま待つ
    decide.release(tr, rid, SPOT)
    c = decide.decide(tr, rid, SPOT, cands)
    decide.commit(tr, rid, SPOT, c.key)                    # 出続けると決めた（FULL は残す: この後は _still_out の決まり）
    _start_out(w, tr, rid, k, c.key[1], c.key[2], pid)
    return _out_job(_xc(w, k), c.key[1], c.key[2], yr, p.pos[1])


def went_around(tr: TrafficState, rid: int) -> bool:
    """(h15) この受け渡しで、もう 1 度、引き返すから回るへ替えたか（一覧 101）。"""
    return decide.committed(tr, rid, AROUND) is not None


def go_around(w: World, tr: TrafficState, rid: int, k: Key, end: float) -> None:
    """(h10)(h15) 引き返して渡すと決めた台が、ほかの台のために止まり、(h15) の比べで、枕地 end へ出て回ると決めた時
    （cars._ring。輪の後退は除く）: 「出続ける」と決めた事にする（_hand_back の ② と同じ覚え方: SPOT = (HELD, end, 通り方,
    相手)。FULL は残す。その後は _still_out の決まり）。通り方は、その枕地への (h10) の見込みの小さい物（無ければ待つ）。
    回ると選んだ tick に覚えを替えるので、次の tick に、まっすぐ戻る道へ戻らない。1 回の受け渡しで 1 回まで（AROUND）。"""
    pid = w.robots[rid].serving
    if pid is None or k is None:
        return
    ways = _exit_costs(w, tr, rid, k, pid, end, w.pickers[pid].pos[1], 0.0, [])
    how = min(ways, key=lambda g: round(g[1], 6))[0] if ways else "wait"
    decide.release(tr, rid, SPOT)
    decide.commit(tr, rid, SPOT, (HELD, end, how, pid))
    decide.commit(tr, rid, FULL, pid)                      # fleet.retreat が覚え（tr.plan）を消した後なので、覚え直す
    decide.commit(tr, rid, AROUND, pid)
    _start_out(w, tr, rid, k, end, how, pid)


def _start_out(w: World, tr: TrafficState, rid: int, k: Key, y1: float, how: str, pid: int,
               back: bool = False) -> None:
    """(h10) 出る枕地を決めた（初めて・選び直し）・引き返すと決めた（back）時: 「まだ頼んでいない」から始める。y1 は
    これから行く所。前の道で頼んだ人への頼みは、ここで終える（asks._reask と同じに、頼んだ人の覚えから消す）。
    ただ、決めた通り方が「頼む」で、新しい道でも頼む相手と、頼まれてもう空けている人で、元の所が新しい道の先に
    ある人は、頼みを続ける（切ってすぐ頼み直すと、人が往復する）。"""
    decide.forget(tr, rid, WAY)
    decide.forget(tr, rid, OTHERS)
    if not back:
        decide.commit(tr, rid, WAY, (y1, pid, how, False))
    book = tr.asking.get(rid)
    if not book:
        return
    stay: set[int] = set()
    if how == ASK:
        yr = w.robots[rid].pos[1]
        d = 1.0 if y1 >= yr else -1.0
        side = not back and d * (w.pickers[pid].pos[1] - yr) > 0.0     # 相手のいる側へ出る道
        items = use_ask.plan(w, tr, rid, k, yr, y1, frozenset() if side else frozenset({pid}), side)
        stay = {i.pid for i in items or []}
        stay |= {q for q in book if q in tr.displaced and (q != pid or side)
                 and key_of(tr.rules, w.lane_pitch, tr.displaced[q]) == k
                 and 0.0 < d * (tr.displaced[q][1] - yr) <= abs(y1 - yr) + tr.rules.band(rid)}
    for q in [q for q in book if q not in stay]:
        del book[q]


def _first_how(kept: tuple) -> str:
    """枕地へ出ると決めた時の通り方。頼まずに出る候補（GO_ROUND）は「待つ」。"""
    return kept[2] if kept[0] == HELD else ASK if kept[0] in _LEAVE_ASK else "wait"


def _out_how(tr: TrafficState, rid: int, kept: tuple) -> str:
    """枕地へ出ると決めた台の、今の通り方（_out_job の how）。_still_out が毎 tick 覚える。"""
    way = decide.committed(tr, rid, WAY)
    return way[2] if isinstance(way, tuple) and way[:2] == (kept[1], kept[3]) else _first_how(kept)


def _full_on_the_way(w: World, tr: TrafficState, rid: int, stop: float, fresh: bool = False) -> Job | None:
    """D5（決め 2026-12-23）: 枕地へ出ると決めた後に、同じ相手が満杯で待ち始めたら、「引き返して渡す」と「そのまま
    出て入り直して渡す」を (h5) の見込み（満杯は過ぎたので、道のり ÷ 速さ + 台が失う + 人が失う × 重み。入り直す方
    は (h7) の戻る時間も）で 1 回だけ比べ、小さい方（同じなら出続ける）。選びは decide.decide。決めたら選び直さない
    （slot FULL に相手を覚える。通路を出た所・相手が替わった所で解く）。出ると決めていない・通路の外なら None。"""
    r = w.robots[rid]
    ru = tr.rules
    pid = r.serving
    here = tr.at.get(rid)
    kept = decide.committed(tr, rid, SPOT)
    if here is None or pid is None:
        return None
    p = w.pickers[pid]
    xc = _xc(w, here)
    gy = max(0.0, stop - abs(p.pos[0] - xc) - 1e-7)
    if decide.committed(tr, rid, FULL) == pid and isinstance(kept, tuple) and len(kept) == 4 and kept[3] == pid:
        if kept[0] == HAND_BACK:
            return _hand_back(w, tr, rid, here, pid, stop, fresh)
        kept = _still_out(w, tr, rid, here, kept, stop)
        if kept[0] == HAND_BACK:                           # 出る道がどれも ∞ で、引き返すと決めた（この tick）
            return _hand_back(w, tr, rid, here, pid, stop, True)
        return _out_job(xc, kept[1], _out_how(tr, rid, kept), r.pos[1], p.pos[1])
    if not (isinstance(kept, tuple) and len(kept) == 4 and kept[3] == pid and kept[1] is not None
            and kept[0] in _LEAVE):
        return None
    if key_of(ru, w.lane_pitch, p.pos) != here:
        # 46: 相手が別の通路へ移ってから満杯になった: 引き返す道がこの通路に無いので、比べずに、決めた枕地へ出続ける
        kept = _still_out(w, tr, rid, here, kept, stop)
        return _out_job(xc, kept[1], _out_how(tr, rid, kept), r.pos[1], p.pos[1])
    yr, end, v = r.pos[1], kept[1], ru.speeds[rid]
    H = ru.height
    two = len(w.robots) > 1
    y_back = _clip(tr, p.pos[1] + (-1.0 if yr <= p.pos[1] else 1.0) * gy)        # 引き返して寄る所（_near と同じ）
    ob = fleet.car_wait_s(w, tr, rid, here, yr, y_back, 0.0) if two and abs(y_back - yr) > EPS else 0.0
    hb, cb, pb = _cheapest(w, tr, rid, _legs(w, tr, rid, here, yr, y_back, pid), ob)
    oo = fleet.car_wait_s(w, tr, rid, here, yr, end, 0.0) if two and abs(end - yr) > EPS else 0.0
    # (h10) 出る道では、相手にも頼める（② と同じ。相手も、ほかの人と同じに見る）
    out_all = _legs(w, tr, rid, here, yr, end, pid, True)
    # (h10)「まだだれにも頼んでいない間は、待つと道を空けてもらうを毎 tick 比べ」: 頼んだ後だけ、頼む方に限る（頼んだ後か
    # の見方は _still_out の asked と同じ。覚えの通り方が ASK なだけで、まだ頼んでいなければ、両方を比べる。一覧 93）
    old = decide.committed(tr, rid, WAY)
    was = old if isinstance(old, tuple) and old[:2] == (end, pid) else None
    asked = bool(tr.asking.get(rid)) or (was is not None and was[3])
    out_legs = [g for g in out_all if g[0] == ASK] if asked else out_all
    ho, co, po = _cheapest(w, tr, rid, out_legs or out_all, oo)
    # 引き返す方の (h7) の戻る時間: 受け渡した所から、出ると決めた枕地の入口へ（出る方の同じ入口と同じ数え方）
    cands = [Cand((HAND_BACK, None, None, pid), ASK if hb == ASK else WAIT,
                  early_way_cost(0.0, abs(yr - y_back), v, cb, pb, ru.weight) + entry_return_s(w, tr, rid, y_back, end),
                  cb + pb * ru.weight)]
    # 出続ける方は、出た後の入口ごとに 1 つ（同じ入口・渡った入口）。覚えの候補は、その名前のまま（同じなら出続ける）
    mine = end if kept[0] == HELD else kept[2][0] if isinstance(kept[2], tuple) else kept[2]
    for enter in (mine, H - mine):
        if has_blocks(w) and enter not in ends(w, here, p.pos[1]):   # cea21 F21 (r1): 相手へ届かない入口からは入り直さない
            continue
        cross = 0.0 if abs(enter - end) <= EPS else round_m(w, here)   # 渡って入り直す（_ahead の round_m。cea21 F21: 点が無ければ 2 × 畝間 + H）
        y_in = _clip(tr, p.pos[1] + (-1.0 if enter <= EPS else 1.0) * gy)        # 入り直して寄る所（_near と同じ）
        lead = abs(yr - end) + cross
        oi = fleet.car_wait_s(w, tr, rid, here, enter, y_in, lead + co * v) if two and abs(y_in - enter) > EPS else 0.0
        hi, ci, pi = _cheapest(w, tr, rid, _legs(w, tr, rid, here, enter, y_in, pid, lead_m=lead), oi)
        cost = early_way_cost(0.0, lead + abs(enter - y_in), v, co + ci, po + pi, ru.weight) + entry_return_s(
            w, tr, rid, y_in, enter)
        key = kept if enter == mine else (wait_place.GO_ROUND, end, enter, pid)
        cands.append(Cand(key, DETOUR, cost, co + ci + (po + pi) * ru.weight))
    decide.release(tr, rid, SPOT)                          # 出ると決めた覚えを解いて比べる（今やっている事 = 出続ける）
    c = decide.decide(tr, rid, SPOT, cands)
    decide.commit(tr, rid, SPOT, c.key)
    decide.commit(tr, rid, FULL, pid)
    # 比べで決めた後は、どれを選んでも「ほかを待たせるので出る」を解く（この後の出る訳は、この比べ。通り方は (h10) の
    # 見込みで比べる。すぐ後に呼ぶ _still_out が OTHERS を読むので、その前に。一覧 95）
    decide.release(tr, rid, OTHERS)
    if c.key[0] == HAND_BACK:
        _start_out(w, tr, rid, here, y_back, hb, pid, back=True)
    return _full_on_the_way(w, tr, rid, stop, fresh=True)   # この tick に決めた: 選び直さない（1 度だけ呼ぶ）


def stand_of(w: World, tr: TrafficState, rid: int) -> tuple[int, float, frozenset[int]]:
    """2 台めの役の台 rid の、待つ通路 (a)・待つ端の y・渡るのに使わない通路（cea15 F20。要件 1・2・2a・2b）。
    覚え（tr.stand）は読むだけで、書かない（見張りからも呼ぶ）。

    待つ通路 (a) は、次の箱の見込みの場所（r.goal。無ければ人の今の場所）がある通路。端は、その場所に近い方
    （y の差の小さい方。同じなら、拠点に近い方）。(a) が前の tick と同じなら、端は変えない（往復しない）。
    渡るのに使わない通路は、(a) と、(b) 人の今の通路・1 台め（同じ人へ向かう、2 台めでない台）の今の通路。
    台が枕地にいて、待つ端が反対側で、(a)・(b) を外すと渡れる通路が無い時は、今いる側の端で待つ（2b。覚えの
    端の時も見る: 後から避ける通路が増えて、渡れる通路が 0 本になる事がある）。"""
    from . import route                                    # route は early を読まない。輪を避けて、ここで読む
    r = w.robots[rid]
    p = w.pickers[r.serving]
    lp, H = w.lane_pitch, tr.rules.height
    goal = r.goal if r.goal is not None else p.pos
    goal = _reach(w, r.serving, goal)                      # cea21 F21: 入れない場所（人の今の場所）は、渡す場所で見る
    ka = geometry.lane_index(goal[0], lp)                  # (a)。枕地の上の場所でも、その x の通路
    avoid = {ka, geometry.lane_index(p.pos[0], lp)}        # (b) 人の通路
    for q, o in enumerate(w.robots):
        if q != rid and o.phase is R.TO_PICKUP and mate(o) == r.serving and tr.at.get(q) is not None:
            avoid.add(tr.at[q])                            # (b) 1 台めの今の通路
    old = tr.stand.get(rid)
    near = ends(w, ka, goal[1]) if has_blocks(w) else (0.0, H)   # cea21 F21 (r6): 見込んだ場所へ届く枕地
    if old is not None and old[0] == ka and old[1] in near:
        e = old[1]
    else:
        d0, dH = goal[1], H - goal[1]
        if abs(d0 - dH) <= EPS:
            e = 0.0 if w.field.depot[1] <= H / 2.0 else H
        else:
            e = 0.0 if d0 < dH else H
        if e not in near:                                  # cea21 F21 (r6): 届かない端なら、届く端
            e = near[0]
    if (tr.at.get(rid) is None and abs(r.pos[1] - e) > EPS
            and not route._cross_keys(w, tr, {None} | avoid)):
        e = _end(tr, r.pos[1])                             # 2b: 渡れる通路が無い。今いる側で待つ
    return ka, e, frozenset(avoid)


def second_stand(w: World, tr: TrafficState, rid: int) -> tuple[Coordinate, frozenset[int]]:
    """2 台めの役の台 rid が待つ入口の点と、渡るのに使わない通路（stand_of。覚え tr.stand を書く）。"""
    ka, e, avoid = stand_of(w, tr, rid)
    tr.stand[rid] = (ka, e)
    return (geometry.lane_center(ka, w.lane_pitch), e), avoid


def _abreast_out(w: World, tr: TrafficState, rid: int, stop: float) -> Job | None:
    """cea15 F32: 1 台なら人を止めない機体の台 rid が、ほかの台と集まって相手を止め、だれもどかない時に、出る枕地の Job（当たらなければ
    None）。満杯まで・出て戻る道・台と人の待ちからの見込みの小さい方（同じなら近い方）の枕地を選び、決めたら、出るまで続ける。"""
    k, r, ru = tr.at.get(rid), w.robots[rid], tr.rules
    if k is None:
        decide.forget(tr, rid, SPOT)                       # 枕地に出た: 見込んだ場所へ入り直す
        return None
    out = decide.leaving(tr, rid)
    if out is not None and out[0] == r.serving:
        return _early(w, tr, rid, stop)                    # 出ると決めた: 枕地へ出るまで続ける
    if out is not None:
        decide.forget(tr, rid, SPOT)                       # 相手が替わった: 新しい相手で、初めから見る
    if not fleet.pinned(w, tr, rid):
        return None
    pid, yr, py, v = r.serving, r.pos[1], w.pickers[r.serving].pos[1], ru.speeds[rid]
    best = None
    for end in ends(w, k, yr) if has_blocks(w) else (0.0, ru.height):
        other = fleet.car_wait_s(w, tr, rid, k, yr, end, 0.0) if abs(end - yr) > EPS else 0.0
        m = abs(yr - end) + abs(end - r.goal[1])           # 出て、見込んだ場所へ戻る
        for how, car, per in _legs(w, tr, rid, k, yr, end, pid, partner=(end - yr) * (py - yr) > 0.0):
            car = max(car, other)
            if car == INF:
                continue
            row = (round(early_way_cost(fill_s(w, tr, pid), m, v, car, per, ru.weight), 6), abs(end - yr), end, how)
            best = row if best is None or row[:2] < best[:2] else best
    if best is None:
        return None                                        # どの枕地へも出られない
    end, how = best[2:]
    decide.commit(tr, rid, SPOT, (HELD, end, how, pid))
    _start_out(w, tr, rid, k, end, how, pid)
    return _out_job(_xc(w, k), end, how, yr, py)


def job_of(w: World, tr: TrafficState, rid: int, target: Coordinate, stop: float) -> Job:
    """台 rid の、この tick の行き先。"""
    r = w.robots[rid]
    ru = tr.rules
    note_outside(w, tr, rid)
    if r.phase is R.TO_PICKUP and r.second and r.serving is not None:   # cea15 F20: 2 台めの役は、その通路の入口へ
        stand, avoid = second_stand(w, tr, rid)
        return Job(stand, avoid=avoid)
    if r.phase is R.TO_PICKUP and r.serving is not None:
        p = w.pickers[r.serving]
        if p.phase is P.WAITING:
            decide.forget(tr, rid, BACK)
            decide.forget(tr, rid, GAVE)                   # cea15 F22: 相手が満杯になった
            go = _full_on_the_way(w, tr, rid, stop)        # D5: 出ると決めた後に満杯: 引き返すか出続けるか（1 回だけ比べる）
            if go is not None:
                return go
            decide.forget(tr, rid, SPOT)                   # (h10) 相手が満杯で待ち始めた: 出ると決めた事は、ここで終わる
            decide.forget(tr, rid, FULL)
        if p.phase is P.DEPOT_PUSH and r.goal is None:     # cea15 F25-1: 巡回型の相手。元の場所のある通路の入口で待つ
            at = _reach(w, r.serving, home_pos(w, r.serving))
            k = geometry.lane_index(at[0], w.lane_pitch)   # 枕地の上で呼ばれた人も、その x の通路
            near = ends(w, k, at[1]) if has_blocks(w) else (0.0, ru.height)
            e = _end(tr, r.pos[1])
            return Job((_xc(w, k), e if e in near else near[0]), None, True)
        if r.goal is None and p.phase is not P.WAITING:    # cea15 F29 (2)
            go = _let_walk(w, tr, rid)
            if go is not None:
                return go
        if p.phase is P.WAITING or r.goal is None:
            at = _reach(w, r.serving, p.pos)               # cea21 F21
            return _near(w, tr, rid, at, _room(w, tr, rid, at, stop), frozenset({r.serving}))   # cea15 F29 (6)
        if ru.always_in and r.mate is None:                # 人を止めない機体: 見込んだ場所へ入って待つ（cea15 F22: 追従の台は _early）
            go = _abreast_out(w, tr, rid, stop)            # cea15 F32: 台が集まると、人を止める
            if go is not None:
                return go
            j = _near(w, tr, rid, r.goal, stop, frozenset({r.serving}))
            return replace(j, early=True)
        return _early(w, tr, rid, stop)
    if r.target is not None and r.phase is R.TO_PICKUP:
        return _near(w, tr, rid, r.target.pos, stop, frozenset())
    return Job(target)


def _way_to(w: World, tr: TrafficState, rid: int, pid: int, stop: float
            ) -> tuple[tuple[Coordinate, ...], float, float]:
    """台 rid が人 pid へ向かう時の、今の位置から行く先（満杯の人なら受け渡しの所・満杯前の人なら待つ場所）までの、
    選ぶ道の (折れ線, その道で台と人が失う秒〈(h5)。人は重みを掛ける〉, そのうち台が失う秒)。
    見込むだけ: 台の用と、道・待つ所の覚えと、頼んでいる人の覚えは、元へ戻す（一覧 103）。
    job_of と route.way(dry) の先で TrafficState を書くのは、tr.plan[rid]（decide）・tr.asking[rid] の中身
    （_start_out が前の道の頼みを消す）・tr.stops_memo（use_wait_est の写し。中身は替えないので戻さない）だけ。
    台の用の 3 つのほか、台・人・箱は書かない。"""
    from . import route                                    # route は early を読まない。輪を避けて、ここで読む
    r = w.robots[rid]
    kept = (r.serving, r.phase, r.goal, r.second)       # cea15 F20: 見る間は、1 台めとして見る（second も外して戻す）
    plan = copy.deepcopy(tr.plan.get(rid))
    book = tr.asking.get(rid)
    asked = None if book is None else dict(book)           # 頼んでいる人 → 行く先 y（中身だけ控える）
    try:
        r.second = False                                   # cea15 F20
        if r.serving != pid or r.phase is not R.TO_PICKUP:
            r.serving, r.phase, r.goal = pid, R.TO_PICKUP, None
            tr.plan.pop(rid, None)                         # 前の行き先の覚えは、新しい相手の道に使わない
        opt = route.way(w, tr, rid, job_of(w, tr, rid, w.pickers[pid].pos, stop), dry=True)
        return opt.line, opt.cand.loss_s, opt.car_s
    finally:
        r.serving, r.phase, r.goal, r.second = kept
        if plan is None:
            tr.plan.pop(rid, None)
        else:
            tr.plan[rid] = plan
        if asked is None:
            tr.asking.pop(rid, None)
        else:
            assert book is not None
            book.clear()                                   # 同じ dict に戻す（ほかが持っている参照も、元の中身を見る）
            book.update(asked)
            tr.asking[rid] = book


def follow_eta(w: World, rid: int, stop: float) -> float:
    """cea15 F22 (b7): 追従の台 rid が、相手のそば（手前 stop）に着くまでの見込み [s]: 選ぶ道の道のり ÷ 台の速さ + その道で
    台が失う秒（_way_to。見込むだけ。台の用・道の覚え・頼みは戻す）。"""
    tr = w.traffic
    assert tr is not None
    line, _loss, car = _way_to(w, tr, rid, w.robots[rid].mate, stop)
    m = sum(geometry.distance(a, b) for a, b in zip(line, line[1:]))
    return m / tr.rules.speeds[rid] + car


def _line_to(w: World, tr: TrafficState, rid: int, pid: int, stop: float) -> tuple[Coordinate, ...]:
    """_way_to の、折れ線だけ。"""
    return _way_to(w, tr, rid, pid, stop)[0]


def _apart(w: World, tr: TrafficState, a: Coordinate, b: Coordinate, out: bool = False) -> float:
    """a から b までの道のり（通路の中心の上で測る）: 同じ通路なら y の差。別の通路か、out（枕地へ出て入り直す）なら、枕地を回る。
    cea21 F21: 点がある時は、a から出られて b へ入れる枕地だけを回る。両方に出入りできる枕地が無ければ、出た枕地から
    点の無い通路を渡って、反対の枕地から入る。"""
    ka, kb = (key_of(tr.rules, w.lane_pitch, p) for p in (a, b))
    if ka == kb and ka is not None and not out and not (has_blocks(w) and cut(w, ka, a[1], b[1])):
        return abs(a[1] - b[1])
    xa, xb = (p[0] if k is None else _xc(w, k) for p, k in ((a, ka), (b, kb)))
    if not has_blocks(w):
        return min(abs(a[1] - e) + abs(e - b[1]) for e in (0.0, tr.rules.height)) + abs(xa - xb)
    ea = ends(w, ka, a[1]) if ka is not None else (_end(tr, a[1]),)
    eb = ends(w, kb, b[1]) if kb is not None else (_end(tr, b[1]),)
    same = [abs(a[1] - e) + abs(e - b[1]) + abs(xa - xb) for e in ea if e in eb]
    if same:
        return min(same)
    rm = [abs(a[1] - e1) + gate_m(w, xa, xb, kb, abs(xa - xb)) + abs(e2 - b[1])
          for e1 in ea for e2 in eb if abs(e1 - e2) > EPS]
    return min(rm, default=INF)


def _full_first(w: World, tr: TrafficState, rid: int, mine: int, q: int, cost_s: float, come_s: float,
                other: int | None, last: bool) -> bool:
    """(h10) ④: 通路の中の台 rid が、満杯前の相手 mine の満杯を待つより先に、同じ通路で満杯で待つ人 q へ行くか。
    2 人の待つ秒の合計を比べる（同じなら、行かない）。台が荷役の途中なら、どれにも、その残りを足してある。
    先に行く = cost_s（q へ着くまでの come_s + 道で人が失う時間）+ 相手が満杯になってから台が来るまで。
    行かない = 次の 2 つの小さい方。①相手が満杯になるまで + 交換 + 相手の所から q まで。②相手の満杯に間に合う時だけ
    （_keeps_waiting と同じ考え）: 台が枕地へ出て、q へ向かう外の台 other が入って q に着くまで。
    last（荷台の空きが 1 箱）なら、2 人目は外の台が取るので、2 人の間は、枕地へ出て次の台が入る道のりで見る。"""
    ru = tr.rules
    v, exch = ru.speeds[rid], ru.exchange_time
    r = w.robots[rid]
    at_q, at_m = w.pickers[q].pos, r.goal if r.goal is not None else w.pickers[mine].pos
    between = _apart(w, tr, at_q, at_m, last) / v
    fill, run = fill_s(w, tr, mine), r.busy_s + _apart(w, tr, r.pos, at_m) / v
    first = cost_s + max(0.0, come_s + exch + between - fill)
    after = max(fill, run) + exch + between + max(0.0, run - fill)
    if other is not None:
        o = w.robots[other]
        gate = _end(tr, o.pos[1])
        mouth = (_xc(w, tr.at[rid]), gate)
        come = o.busy_s + (abs(o.pos[1] - gate) + abs(o.pos[0] - mouth[0])) / v      # 外の台が入口に着くまで
        reach = abs(gate - at_q[1]) / v
        for e in (0.0, ru.height):
            if has_blocks(w) and e not in ends(w, tr.at[rid], r.pos[1]):   # cea21 F21 (r1): 出られる枕地だけ
                continue
            out = r.busy_s + abs(r.pos[1] - e) / v
            if fill > max(out, come) + 2.0 * reach + exch + _apart(w, tr, (mouth[0], e), at_m) / v:   # 相手の満杯に間に合う
                after = min(after, max(out, come) + reach)
    return first < after - EPS


def _passed(w: World, line: tuple[Coordinate, ...], k: Key, waiting: list[int]
            ) -> list[tuple[float, int]]:
    """折れ線 line を進む間に、機体の中心が、通路 k の中で位置を通り越す人 (そこまでの道のり, 人)。"""
    xc = _xc(w, k)
    out: dict[int, float] = {}
    run = 0.0
    for a, b in zip(line, line[1:]):
        if abs(a[0] - xc) <= EPS and abs(b[0] - xc) <= EPS:
            d = 1.0 if b[1] >= a[1] else -1.0
            for q in waiting:
                y = w.pickers[q].pos[1]
                if d * (y - a[1]) > EPS and d * (b[1] - y) > EPS:
                    out.setdefault(q, run + abs(y - a[1]))
        run += abs(b[0] - a[0]) + abs(b[1] - a[1])
    return [(s, q) for q, s in out.items()]


def _run_to(line: tuple[Coordinate, ...], y: float) -> float:
    """折れ線 line の先で受け渡す人（y にいる）の位置までの道のり（止まる所から、その人の y までも足す）。"""
    run = sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(line, line[1:]))
    return run + abs(line[-1][1] - y)


def _straight(w: World, tr: TrafficState, rid: int, k: Key, waiting: list[int], stop: float
              ) -> list[tuple[float, int]]:
    """(h10) ②: 通路 k の中の、相手のいない台 rid が、まっすぐ進んで、だれの横も通り越さずに届く、満杯で待つ人。"""
    y0, xc = w.robots[rid].pos[1], _xc(w, k)
    ys = [w.pickers[s].pos[1] for s in people_in(w, tr, k)]
    out = []
    for q in waiting:
        px, y = w.pickers[q].pos
        if cut(w, k, y0, y):                               # cea21 F21: まっすぐ進むと点を越える人は、② で取らない
            continue
        d = 1.0 if y >= y0 else -1.0
        run = max(0.0, abs(y - y0) - max(0.0, stop - abs(px - xc)))   # 受け渡しの所までの道のり
        if not any(d * (s - y0) > EPS and d * (y0 + d * run - s) > EPS for s in ys):
            out.append((abs(y - y0), q))
    return out


def hand_over(w: World, capacity: int, stop: float, idle: frozenset[int] = frozenset()
              ) -> list[tuple[int, int | None]]:
    """(h10) 配車の側: 人 1 人の横も通れない台と、台どうしがすれ違えない通路の台は、満杯で待つ人を、先に取れる所から取る。
    相手を替える台と、新しい相手（外れるなら None）を返す（何も書き換えない）。idle は、配車がこの tick に相手を
    当てなかった台（前の相手の控えが残っていても、相手のいない台として見る）。
    通路ごとに、中にいて荷台に空きのある台（番号順）→ その通路の満杯で待つ人へ向かう外の台（近い順）の順に、
    前の台の取り替えを入れた後の相手で見る。① 行く先までの間に、中心が通り越す満杯で待つ人のうち、道のりの
    いちばん近い人（同じなら、先に満杯になった人）。② 中にいて相手のいない台は、_straight のいちばん近い人。
    ④ 中の台の相手が満杯前で、① が無い時は、待つより先に行く方が、2 人の待つ秒の合計が短い人（_full_first）。
    外の台は、人 1 人の横も通れない台だけが対象。外の台の ① と ② は、その人へ向かう台の道のりが、自分と同じか近い時は、取らない。取られた台は、取った台の
    前の相手（満杯で待つ人）へ。いなければ、相手を外す。"""
    tr = w.traffic
    if tr is None or not tr.rules.people or not (tr.rules.regime == 3 or tr.rules.one_lane):
        return []
    ru = tr.rules
    at: dict[Key, list[int]] = {}                          # 通路 → 満杯で待つ人
    for q, p in enumerate(w.pickers):
        k = key_of(ru, w.lane_pitch, p.pos) if p.phase is P.WAITING else None
        if k is not None:
            at.setdefault(k, []).append(q)
    if not at:
        return []
    first = {q.pid: n for n, q in reversed(list(enumerate(w.requests)))}   # 満杯になった順
    was: dict[int, int | None] = {
        rid: mate(r) if r.phase is R.TO_PICKUP and rid not in idle else None
        for rid, r in enumerate(w.robots)}
    now = dict(was)
    memo: dict[tuple[int, int], tuple[tuple[Coordinate, ...], float, float]] = {}

    def way_to(rid: int, pid: int) -> tuple[tuple[Coordinate, ...], float, float]:
        if (rid, pid) not in memo:
            memo[rid, pid] = _way_to(w, tr, rid, pid, stop)
        return memo[rid, pid]

    def line_to(rid: int, pid: int) -> tuple[Coordinate, ...]:
        return way_to(rid, pid)[0]

    def look(rid: int, k: Key, inside: bool) -> None:
        """台 rid を 1 度見て、取り替えがあれば now に入れる。"""
        mine = now[rid]
        if mine is None:
            found = _straight(w, tr, rid, k, at[k], stop)  # ②
        else:
            others = [q for q in at[k] if q != mine]
            found = _passed(w, line_to(rid, mine), k, others) if others else []   # ①
            if not found and inside and w.pickers[mine].phase is not P.WAITING:   # ④
                last = w.robots[rid].bin_count + 1 >= capacity
                runs = {q: w.robots[rid].busy_s + _run_to(line_to(rid, q), w.pickers[q].pos[1]) / ru.speeds[rid]
                        for q in others}
                secs = {q: s + way_to(rid, q)[1] for q, s in runs.items()}
                found = [(secs[q], q) for q in others
                         if _full_first(w, tr, rid, mine, q, secs[q], runs[q] + way_to(rid, q)[2],
                                        next((b for b, s in now.items() if s == q), None), last)]
        if not found:
            return
        run, q = min(found, key=lambda f: (round(f[0], 6), first.get(f[1], len(first)), f[1]))
        other = next((b for b, s in now.items() if s == q), None)
        if other is not None:
            always = inside and mine is not None           # 中の台の ①④ は、いつも取る（その人へ向かう台は、中の台が出るまで入れない）
            if not always and _run_to(line_to(other, q), w.pickers[q].pos[1]) <= run + 1e-6:
                return                                     # その人へ向かう台が、同じか近い
            now[other] = mine if mine is not None and w.pickers[mine].phase is P.WAITING else None
        now[rid] = q

    for k in sorted(at):
        for rid, r in enumerate(w.robots):
            if tr.at.get(rid) == k and r.bin_count < capacity:
                look(rid, k, True)
        if len(at[k]) > 1 and ru.regime == 3:              # 外の台は、人 1 人の横も通れない台だけ。1 人だけなら、途中で取る人はいない
            out = [(round(_run_to(line_to(rid, q), w.pickers[q].pos[1]), 6), rid)
                   for rid, q in now.items() if q in at[k] and tr.at.get(rid) != k]
            for _, rid in sorted(out):
                look(rid, k, False)
    return [(rid, q) for rid, q in now.items() if q != was[rid]]
