"""手押し運搬車（cea18）。計画は CEA/experiments/projects/18-handcart/plan.md。

作業者を同じ人数（1〜3 人）の組に分ける。組は運搬車を 1 台持ち、1 つの場所を摘む。場所は、垣根では畝間（向き合う
2 面。圃場の端の畝間は 1 面）、棚では 1 畝。摘んだ房は、運搬車に載せた箱へ直接入れる（作業者は箱を持たない。
PickerRT.crate_kg は 0 のまま）。

- 房の取り方: 手が空いた人は、場所の房の列（垣根は面ごと）から、次の房を 1 つ取る。今いる列（前に取った列）を続ける。
  ただし、今いる列が、遅れている列（次の房が、入った端にいちばん近い列）より、片側を続ける長さ（CartRT.reach_m =
  株間）を超えて先に出ていれば、遅れている列へ渡る。2 人の組は片側ずつ摘み、速い人は、1 株分先に出たら遅れた側を
  手伝う。3 人目と 1 人の組は、1 株分ごとに左右を行き来する。
- 満杯: 載せた箱が全部満杯になったら、組の先頭の人（押す人）が、運搬車を拠点まで押して行き、降ろして空箱を積み、
  元の場所へ戻る。ほかの人は、その場で待つ。
- 次の場所: 場所の房が尽きたら、組の全員が今の房を摘み終えるのを待って、運搬車のある所（押す人の場所）から
  いちばん近い、空いた場所へ移る。
- 終盤の手伝い: 空いた場所が無ければ、12 の決め方（domain.helping.choose）で相手の組を選び、相手の残りを末尾から
  受け持つ（運搬車ごと、反対側の端から入る）。相手もいなければ終わる。運搬車に中身が残っていれば、押す人が拠点へ
  運んで終わる（戻らない）。

運搬車は、組の人のそばにあるとみなす（畝間の中で運搬車を進める手間と、人と運搬車の距離は数えない。摘んでいる人と
押す人の距離の最大を、押す人が歩いていない時について CartRT.gap_max_m に書き留める）。時間の数え方は、相の秒（PickerRT.phase_s）に乗せる:
待つ = WAITING、拠点へ押して行く = SELF_TO_DEPOT、拠点で積み降ろして戻る = SELF_RETURN。
1 tick の中で、組の人は pid の小さい順に動く。満杯になった時刻・戻った時刻から先の秒は、その後に動く人には
正しく渡す（ready）。満杯になった tick に、先に動き終えていた人は、その tick の終わりまで動いたままになる
（1 回の往復につき、ずれは 1 tick 以内）。
cea15 F27: 拠点を動かす世界でも使える。拠点は、2〜3 人組では、押す人でない人が動かす（1 人組は本人。depot._call_pusher）。
その間に運搬車が満杯になっても、拠点を動かし終えてから組に戻る（rejoin）。運搬車は、閉じた拠点では、開くまで待つ。
手伝いありで、組の数が場所の数より多い時は、場所を取れない組が、初めから手伝う（手伝いなしなら、初めから終わっている）。
cea15 F26-1: 混雑の世界でも使える。拠点で着いた順に待つ事と、同じ畝間に 2 組が入った時の道は、cart_jam が決める。
"""
from __future__ import annotations

import math

from ..domain import geometry
from ..domain.helping import Candidate, choose
from ..domain.models.bunch import Bunch
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import cart_jam                                      # cea15 F26-1: 混雑の世界の、拠点の順番と、同じ畝間の 2 組
from . import depot                                         # cea15 F27: 拠点が開くまで待つ
from . import helping
from . import kinematics as kin
from .kinematics import EPS
from .state import CartRT, HelpEvent, P, PickerRT, World

# agents._act が、組の人のこの相を act に回す（歩く MOVING と、終わった DONE は、従来の動きのまま）
PHASES = (P.PICKING, P.WAITING, P.SELF_TO_DEPOT, P.SELF_RETURN)

_TOL = 1e-9


def enabled(phys: PhysicsParams) -> bool:
    """手押し運搬車で運ぶか（picker.handcart.enabled）。handcart を持たない物理（テストの SimpleNamespace）は、使わない。"""
    h = getattr(phys.picker, "handcart", None)
    return bool(h is not None and h.enabled)


def n_carts(n_pickers: int, phys: PhysicsParams) -> int:
    """運搬車の台数 = 人数 ÷ 組の人数。割り切れなければ止める。"""
    size = phys.picker.handcart.team_size
    if n_pickers % size:
        raise ValueError(f"人数 {n_pickers} が、組の人数 {size} で割り切れない")
    return n_pickers // size


def check(w: World, phys: PhysicsParams, policy: object, *, recording: bool = False) -> None:
    """手押し運搬車で使える世界・配車か（runner が、世界を組んだ後に呼ぶ）。"""
    name = type(policy).__name__
    if not enabled(phys):
        if name == "Handcart":
            raise ValueError("配車 handcart は、picker.handcart.enabled と一緒に使う")
        return
    if name != "Handcart":
        raise ValueError(f"手押し運搬車で使える配車は handcart だけ: {name}")
    if w.traffic is not None and cart_jam.of(w) is None:   # cea15 F26-1: build_world が入れる
        raise ValueError("混雑の世界に、手押し運搬車の混雑の状態（cart_jam）が入っていない")
    b = getattr(phys, "breaks", None)
    if b is not None and b.enabled:
        raise ValueError("手押し運搬車は、固定休憩に対応していない")
    if recording:
        raise ValueError("手押し運搬車の実行は、果房の記録（動画・軌跡）に対応していない")


def alleys(units) -> tuple[tuple[int, ...], ...]:
    """収穫の単位を、運搬車 1 台が入る場所ごとにまとめる（単位の番号の組。左の場所から順）。

    単位の key は（畝の番号, 面）。垣根の面 1（畝の中心 + δ の側）は、1 つ右の畝の面 0 と同じ畝間にあるので、
    場所の番号は「畝の番号 + 面」。棚は面が 0 だけなので、1 畝が 1 つの場所になる。
    """
    by: dict[int, list[int]] = {}
    for k, u in enumerate(units):
        by.setdefault(u.key[0] + u.key[1], []).append(k)
    return tuple(tuple(ks) for _a, ks in sorted(by.items()))


def install(w: World, phys: PhysicsParams, speeds: list[float], reach_m: float = 0.0) -> None:
    """組んだ世界に、運搬車と組を入れる（runner.build_world が、手押し運搬車の時だけ呼ぶ）。

    speeds は、運搬車ごとの、拠点との往復で押して歩く速さ [m/s]（runner が引く）。reach_m は、片側を続ける長さ [m]
    （runner が、仕立ての株間を渡す。_take が読む。既定の 0 は、房 1 つごとに遅れている列を取る）。runner が 1 人ずつ
    取らせた単位は取り消し、運搬車の番号順に、拠点からいちばん近い場所を 1 つずつ取る。
    cea15 F27: 場所を取れない組は、手伝いありなら、初めの tick に手伝う相手を探す（房を摘み終えた時と同じ道を通す:
    _pick → _next → _advance）。手伝いなしなら、初めから終わっている（人数が単位より多い時の、ほかの運び方と同じ）。
    """
    if w.board is None:
        raise ValueError("手押し運搬車は、最寄りの単位を取り続ける割当（adjacent）だけ")
    h = phys.picker.handcart
    size = h.team_size
    w.board.taken[:] = [False] * len(w.board.taken)
    w.alleys = alleys(w.board.units)
    w.carts = tuple(CartRT(k=g, members=tuple(range(g * size, (g + 1) * size)),
                           cap_kg=h.crates * w.box_kg, speed=speeds[g], reach_m=reach_m)
                    for g in range(len(speeds)))
    w.cart_index = tuple(pid // size for pid in range(len(w.pickers)))
    for p in w.pickers:
        p.seq, p.i, p.pick_left, p.phase = (), 0, 0.0, P.WAITING
    for c in w.carts:
        lines = _claim(w, w.field.depot)
        if lines is None:                          # cea15 F27: 取れる場所が無い
            c.final = not helping.enabled(phys)
            for q in c.members:
                w.pickers[q].phase = P.DONE if c.final else P.PICKING
            continue
        _enter(c, lines)
        for q in c.members:
            if _assign(w, c, q):
                w.pickers[q].phase = P.MOVING
            else:
                c.idle.add(q)                      # 房が人数より少ない: 組の人が摘み終えるのを待つ


def cart(w: World, pid: int) -> CartRT:
    """作業者 pid の組の運搬車。"""
    return w.carts[w.cart_index[pid]]


def _claim(w: World, pos: Coordinate) -> list[tuple[Bunch, ...]] | None:
    """pos からいちばん近い、空いた場所を取り、その房の列（面ごと。摘む順）を返す。無ければ None。

    場所の端までの道のり（その場所の面のうち、近い方）で選び、近い方の端から入る（遠い端から入る時は、列を逆順に
    する）。同じ道のりなら、番号の小さい場所・手前の端。取った場所の単位は、台帳で取得済みにする。
    """
    best, best_d, best_rev = -1, math.inf, False
    for a, ks in enumerate(w.alleys):
        us = [w.board.units[k] for k in ks]
        if any(w.board.taken[k] for k in ks) or not any(u.bunches for u in us):
            continue
        d_near = min(geometry.field_distance(pos, u.near, w.field.H, w.lane_pitch) for u in us if u.bunches)
        d_far = min(geometry.field_distance(pos, u.far, w.field.H, w.lane_pitch) for u in us if u.bunches)
        d, rev = (d_near, False) if d_near <= d_far else (d_far, True)
        if d < best_d:
            best, best_d, best_rev = a, d, rev
    if best < 0:
        return None
    for k in w.alleys[best]:
        w.board.taken[k] = True
    return [tuple(reversed(u.bunches)) if best_rev else u.bunches
            for u in (w.board.units[k] for k in w.alleys[best]) if u.bunches]


def _enter(c: CartRT, lines: list[tuple[Bunch, ...]]) -> None:
    """組が、新しい場所（房の列 lines）に入る。組の i 番目の人は、列 i から始める（列が足りなければ、今いる列は無し）。"""
    c.lines = list(lines)
    c.nxt = [0] * len(lines)
    c.place = tuple(line[0].x for line in lines)   # cea15 F27
    c.y0 = lines[0][0].y
    c.side = {q: i for i, q in enumerate(c.members) if i < len(lines)}
    c.n_places += 1


def _take(c: CartRT, pid: int) -> Bunch | None:
    """作業者 pid が次に摘む房を、列から 1 つ取る。どの列も尽きていれば None。

    今いる列（その人が前に取った列）を続ける。ただし、今いる列の次の房が、遅れている列（次の房の y が、入った端 y0 に
    いちばん近い列）の次の房より、reach_m を超えて先にあれば、遅れている列から取る。今いる列が無い人（3 人目の
    初め）と、今いる列が尽きた人も、遅れている列から取る。遅れている列が 2 つあれば、番号の小さい列。
    """
    live = [l for l in range(len(c.lines)) if c.nxt[l] < len(c.lines[l])]
    if not live:
        return None
    prog = {l: abs(c.lines[l][c.nxt[l]].y - c.y0) for l in live}
    low = min(prog.values())
    near = [l for l in live if prog[l] <= low + c.reach_m + _TOL]   # 遅れている列から reach_m 以内の列
    l = c.side[pid] if c.side.get(pid) in near else [l for l in live if prog[l] <= low + _TOL][0]
    b = c.lines[l][c.nxt[l]]
    c.nxt[l] += 1
    c.side[pid] = l
    return b


def _assign(w: World, c: CartRT, pid: int) -> bool:
    """作業者 pid に、次の房を持たせる（歩く先 = seq の 1 個）。房が無ければ False（何も変えない）。"""
    b = _take(c, pid)
    if b is None:
        return False
    p = w.pickers[pid]
    p.seq, p.i, p.pick_left = (b,), 0, 0.0
    return True


def act(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """組の人の、今の相の動作を最大 budget 秒進め、使った秒を返す（agents._act が、PHASES の相で呼ぶ）。"""
    p = w.pickers[pid]
    if p.phase is P.PICKING:
        return _pick(w, pid, phys, budget)
    if p.phase is P.WAITING:
        return _wait(w, pid, budget)
    return _trip(w, pid, phys, budget)


def move(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """混雑の世界で、次の房へ歩く（agents._act が呼ぶ。cea15 F26-1）。すれ違えない畝間では、組の使う端から出入りし、
    ほかの運搬車を追い越さない。ほかは、今までの歩き（agents._move）。"""
    from .agents import _move                     # agents は、この module を読むので、ここで読む
    p = w.pickers[pid]
    if cart_jam.narrow_of(w) is None:
        old = p.pos
        used = _move(w, pid, phys, budget)
        cart_jam.passed(w, pid, old)
        return used
    b = p.seq[p.i]
    arrived, used, moved = cart_jam.go(w, pid, (b.x, b.y), phys.picker.walk_speed_mean, budget)
    p.travel_m += moved
    if arrived:
        p.phase, p.pick_left = P.PICKING, b.mass
    return used


def _push(w: World, pid: int, dest: Coordinate, speed: float, budget: float) -> tuple[bool, float, float]:
    """押す人が dest へ進む。(着いたか, 使った秒, 進んだ道のり)。"""
    p, h, lanes = w.pickers[pid], w.field.H, w.lane_pitch
    if cart_jam.narrow_of(w) is not None:         # cea15 F26-1
        return cart_jam.go(w, pid, dest, speed, budget)
    old = p.pos
    p.pos, arrived, used = kin.move_for(p.pos, dest, h, speed, budget, lanes)
    cart_jam.passed(w, pid, old)
    return arrived, used, geometry.field_distance(old, p.pos, h, lanes)


def _pick(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """今の房を摘み、運搬車の箱へ入れる。房を摘み終えたら、次の房へ（0 秒の切り替え）。箱が全部満杯になったら、
    その時刻に、押す人が拠点へ出る。"""
    p, c = w.pickers[pid], cart(w, pid)
    if p.pick_left <= EPS:
        _next(w, pid, phys, budget)
        return 0.0
    rate = p.rate_kg_s if p.rate_kg_s > 0.0 else kin.pick_rate(phys)
    full = rate * budget
    amt = min(full, p.pick_left, c.cap_kg - c.kg)
    used = budget if amt >= full else amt / rate
    c.kg += amt
    p.pick_left -= amt
    p.carried_kg += amt                           # 運搬車の箱へ入れた量（手放した質量。delivered_kg の内訳）
    p0 = w.pickers[c.members[0]]
    if p0.phase is not P.MOVING:                  # 押す人が房の所にいる時だけ測る（場所を移る途中の離れは数えない）
        gap = geometry.field_distance(p.pos, p0.pos, w.field.H, w.lane_pitch)
        if gap > c.gap_max_m:
            c.gap_max_m = gap                     # 記録だけ（動きは読まない）
    if c.kg >= c.cap_kg - EPS:
        _start_trip(w, c, pid, budget - used)
    return used


def _count(c: CartRT, p: PickerRT, s: float, trip: bool) -> None:
    """待った秒を足す（trip: 運搬車の往復を待った／そうでなければ、組がそろうのを待った）。"""
    p.cur_wait_s += s
    p.wait_tick_s += s
    if trip:
        c.trip_wait_s += s
    else:
        c.sync_wait_s += s


def _close_wait(p: PickerRT) -> None:
    """進行中の待ちを、1 件として確定する（0 秒の待ちは数えない）。"""
    if p.cur_wait_s > EPS:
        p.waits.append(p.cur_wait_s)
    p.cur_wait_s = 0.0


def _wait(w: World, pid: int, budget: float) -> float:
    """待つ。戻る時刻が決まっていれば（ready）、その時刻まで待ってから、戻る時の相（back）に戻る。"""
    p, c = w.pickers[pid], cart(w, pid)
    r = c.ready.pop(pid, None)
    if r is None:
        _count(c, p, budget, c.away)
        return budget
    rest, trip = r                                # 戻る時刻は、この tick の終わりの rest 秒前
    lead = min(budget, max(0.0, budget - rest))
    _count(c, p, lead, trip)
    _close_wait(p)
    p.phase = c.back.pop(pid)
    p.resumed += 1
    return lead


def _unwait(c: CartRT, p: PickerRT, rest: float, trip: bool) -> None:
    """この tick を丸ごと待った人の待ちから、今（tick の終わりの rest 秒前）より後の分を外し、次の tick に持ち越す。"""
    from .agents import refund_wait               # agents は、この module を読むので、ここで読む
    x = min(max(rest, 0.0), p.wait_tick_s)
    refund_wait(p, x)
    if trip:
        c.trip_wait_s -= x
    else:
        c.sync_wait_s -= x


def _release(w: World, c: CartRT, q: int, by: int, rest: float, phase: P, trip: bool) -> None:
    """待っている人 q を、今（tick の終わりの rest 秒前）から phase に戻す。by は、今動いている人。

    q が by より小さければ、q はこの tick にもう動いて丸ごと待った: 今より後の分を待ちから外して、すぐ戻す。
    大きければ、q はこの tick にまだ動いていない: 戻る時刻と相を書き、q が動く時に _wait が読む。
    """
    p = w.pickers[q]
    c.idle.discard(q)
    if q < by:
        _unwait(c, p, rest, trip)
        _close_wait(p)
        p.phase = phase
        p.resumed += 1
    else:
        c.back[q] = phase
        c.ready[q] = (rest, trip)


def rejoin(w: World, pid: int) -> None:
    """拠点を動かし終えて元の場所へ戻った人 pid が、組に戻る（cea15 F27。agents._act が、呼ばれた時の相に戻った直後に呼ぶ）。
    運搬車が拠点へ往復している間なら、ほかの人と同じに待つ（運搬車が戻った時に、_trip が元の相に戻す）。"""
    p, c = w.pickers[pid], cart(w, pid)
    if c.away:
        c.back[pid], p.phase = p.phase, P.WAITING


def _start_trip(w: World, c: CartRT, by: int, rest: float) -> None:
    """箱が全部満杯になった（今 = tick の終わりの rest 秒前。満杯にしたのは by）。押す人が拠点へ出て、ほかの人は待つ。
    cea15 F27: 拠点を動かしている人（DEPOT_PUSH）は、止めない（動かし終えて戻った時に、rejoin が待たせる）。"""
    pusher = c.members[0]
    p0 = w.pickers[pusher]
    c.ready.clear()                               # 戻る時刻を待っていた人は、そのまま待つ（戻る時の相は back に残る）
    for q in c.members:
        p = w.pickers[q]
        if p.phase not in (P.WAITING, P.DEPOT_PUSH):   # 摘んでいた・歩いていた人は、手を止める
            c.back[q] = p.phase
            p.phase = P.WAITING
    if pusher in c.idle:                          # 押す人は、組がそろうのを待っていた: 戻ったら、また待つ
        c.back[pusher] = P.WAITING
        if pusher < by:
            _unwait(c, p0, rest, False)
        _close_wait(p0)
    p0.home, p0.phase = p0.pos, P.SELF_TO_DEPOT
    c.away = True
    c.n_trips += 1


def _trip(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """押す人の往復: 拠点へ押して行く → 降ろして空箱を積む → 元の場所へ戻る。最後の往復は、拠点で終わる。"""
    p, c = w.pickers[pid], cart(w, pid)
    if p.phase is P.SELF_TO_DEPOT:
        arrived, used, moved = _push(w, pid, w.field.depot, c.speed, budget)
        p.travel_m += moved
        p.carry_m += moved                        # 箱を載せて押した距離
        p.self_kg_m += c.kg * moved               # 重さ × 距離
        if arrived:
            left = budget - used
            wait = depot.wait_s(w, left)          # cea15 F27: 拠点が開くまでの秒（agents._self_to_depot と同じ）
            if wait > EPS:
                w.depot_run.picker_block_s += min(wait, left)
                if wait >= left - EPS:
                    return budget                 # この tick のうちには開かない（次の tick にまた見る）
                used += wait                      # 開いた時刻から降ろす
            n = math.ceil(c.kg / w.box_kg - _TOL)   # 降ろす箱の数（最後の往復は、中身のある箱だけ）
            if w.traffic is not None:             # cea15 F26-1: 前の運搬車が積み替え終わるまで、着いた順に待つ
                turn = cart_jam.depot_wait(w, c, budget - used, n * phys.picker.handcart.swap_time)
                if turn is None:
                    return budget
                used += turn
            p.crates += n
            p.self_kg += c.kg
            w.delivered_kg += c.kg                # 物理アンカー（拠点に着いた量）
            c.n_crates += n
            c.kg = 0.0
            p.busy_s, p.phase = n * phys.picker.handcart.swap_time, P.SELF_RETURN
        return used
    if p.busy_s > EPS:                            # 降ろして、空箱を積んでいる
        used = min(p.busy_s, budget)
        p.busy_s = 0.0 if p.busy_s - used <= EPS else p.busy_s - used
        return used
    target = p.home if p.home is not None else p.pos
    arrived, used, moved = _push(w, pid, target, c.speed, budget)
    p.travel_m += moved
    p.return_m += moved                           # 空箱を載せて戻った距離
    if arrived:
        p.home, c.away = None, False
        p.resumed += 1
        if c.final:
            p.phase = P.DONE
            return used
        p.phase = c.back.pop(pid)
        for q in c.members[1:]:
            if q in c.back:                       # 往復を待っていた人を、戻った時刻から元の相に戻す
                _release(w, c, q, pid, budget - used, c.back[q], True)
    return used


def _next(w: World, pid: int, phys: PhysicsParams, rest: float) -> None:
    """房を摘み終えた人 pid の次の動き。rest は、この tick の残りの秒。"""
    p, c = w.pickers[pid], cart(w, pid)
    if _assign(w, c, pid):
        p.phase = P.MOVING
        return
    c.idle.add(pid)                               # この場所の房は、全部だれかが取った
    p.phase = P.WAITING
    if any(w.pickers[q].phase in (P.MOVING, P.PICKING, P.DEPOT_PUSH) or q in c.back for q in c.members if q != pid):
        return                                    # 組の人が、今の房を摘み終えるのを待つ（cea15 F27: 拠点を動かしている人も）
    _advance(w, c, pid, phys, rest)


def _advance(w: World, c: CartRT, by: int, phys: PhysicsParams, rest: float) -> None:
    """組の全員が、今の場所を摘み終えた。空いた場所へ移る。無ければ手伝う。相手もいなければ終わる。"""
    lines = _claim(w, w.pickers[c.members[0]].pos)   # 運搬車のある所 = 押す人の場所
    fresh = lines is not None
    if lines is None and helping.enabled(phys):
        lines = _help(w, c, phys)
    if lines is None:
        _finish(w, c, by, rest)
        return
    if fresh:
        cart_jam.move_in(w, c, lines)             # cea15 F26-1（手伝いに行く時は、_help が join を呼んでいる）
    _enter(c, lines)
    for q in c.members:
        if not _assign(w, c, q):
            continue                              # 房が人数より少ない: 待ったまま（idle に残る）
        if q == by:
            c.idle.discard(q)
            w.pickers[q].phase = P.MOVING
        else:
            _release(w, c, q, by, rest, P.MOVING, False)


def _finish(w: World, c: CartRT, by: int, rest: float) -> None:
    """組の仕事が終わった。運搬車に中身があれば、押す人が拠点へ運んで終わる（戻らない）。ほかの人は、その場で終わる。"""
    cart_jam.finish(w, c)                         # cea15 F26-1
    c.final = True
    pusher = c.members[0]
    last_trip = c.kg > EPS
    for q in c.members:
        if q == pusher and last_trip:
            continue
        _close_wait(w.pickers[q])
        w.pickers[q].phase = P.DONE
    c.idle.clear()
    if not last_trip:
        return
    p0 = w.pickers[pusher]
    if pusher < by:                               # 押す人は、この tick を丸ごと待った: 今から拠点へ向かう
        _unwait(c, p0, rest, False)
    _close_wait(p0)
    p0.home, p0.phase = None, P.SELF_TO_DEPOT
    c.away = True
    c.n_trips += 1


def _open(c: CartRT) -> list[tuple[int, int, Bunch]]:
    """まだ誰も取っていない房の（列, 添字, 房）を、摘む順に（入った端からの道のりの小さい順。同じなら列・添字の順）。"""
    out = [(l, i, c.lines[l][i]) for l in range(len(c.lines)) for i in range(c.nxt[l], len(c.lines[l]))]
    return sorted(out, key=lambda e: (abs(e[2].y - c.y0), e[0], e[1]))


def _team_rate(w: World, c: CartRT, phys: PhysicsParams) -> float:
    """組の進む速さ [kg/s]: 組の人の進む速さ（helping._rate。房の間の歩きを含む）の和。"""
    return sum(helping._rate(w, w.pickers[q], phys) for q in c.members)


def _meet_s(w: World, k: int, phys: PhysicsParams) -> float:
    """組 k の残りの末尾へ、反対側から摘んで来る組（手伝いの相手）が着くまでの時間 [s]。いなければ inf。

    相手が今も k を相手にしていて、2 つの組とも、取られていない房が残っている時だけ数える。
    時間は、相手の取られていない房の質量 ÷ 相手の進む速さ（今摘んでいる房と、歩きは入れない）。
    """
    o = w.carts[k]
    j = o.partner
    if j is None or w.carts[j].partner != k:
        return math.inf
    left = sum(b.mass for _l, _i, b in _open(w.carts[j]))
    if left <= _TOL or not _open(o):
        return math.inf
    return left / _team_rate(w, w.carts[j], phys)


def _tail_m(w: World, c: CartRT, o: CartRT, pos: Coordinate, tail: Bunch) -> float:
    """組 c が pos から、相手 o の残りの末尾の房 tail まで行く道のり [m]。すれ違えない畝間では、末尾の側の端から入る
    （cea15 F26-1）。"""
    if cart_jam.narrow_of(w) is not None:
        return cart_jam.tail_m(w, c, o, pos, (tail.x, tail.y))
    return geometry.field_distance(pos, (tail.x, tail.y), w.field.H, w.lane_pitch)


def _share(w: World, o: CartRT) -> list[tuple[int, int, Bunch]]:
    """手伝う組が受け持てる、相手 o の残り（_open と同じ形）。すれ違えない畝間では、o がこれから行く所より先の房だけ
    （cea15 F26-1）。"""
    return cart_jam.beyond(w, o, _open(o)) if cart_jam.narrow_of(w) is not None else _open(o)


def _help(w: World, c: CartRT, phys: PhysicsParams) -> list[tuple[Bunch, ...]] | None:
    """手伝う相手の組を選び、相手の残りを末尾から受け持つ。受け持つ房の列（末尾から相手の方へ摘む順）を返す。
    手伝える相手がいなければ None（何も変えない）。

    決め方は 12 と同じ（domain.helping.choose）: 1 組で摘み切る時間のいちばん長い組を相手にし、2 つの組が同時に
    終わる取り分を、相手の残りの末尾から、房の境目で取る。候補の値は、組の値で作る（残りは、取られていない房。
    進む速さは、組の人の和。歩く時間は、運搬車のある所から、相手の残りの末尾まで）。
    """
    pos = w.pickers[c.members[0]].pos
    narrow = cart_jam.narrow_of(w) is not None    # cea15 F26-1
    cands: list[Candidate] = []
    for k, o in enumerate(w.carts):
        if o is c or o.final:
            continue
        if narrow and not cart_jam.may_join(w, c, o):
            continue                              # cea15 F26-1: 2 組に挟まれて、満杯の運搬車を出せない
        rem = _share(w, o)
        if len(rem) < 2:
            continue
        d = _tail_m(w, c, o, pos, rem[-1][2])
        cands.append(Candidate(pid=k, masses=tuple(b.mass for _l, _i, b in rem),
                               rate_kg_s=_team_rate(w, o, phys),
                               walk_s=d / phys.picker.walk_speed_mean, meet_s=_meet_s(w, k, phys)))
    got = choose(cands, _team_rate(w, c, phys), helping._min_share(w, phys),
                 phys.picker.help.min_pick_to_walk)
    if got is None:
        return None
    k, j = got
    o = w.carts[k]
    mine = _share(w, o)[j:]                       # 相手の残りの、j 番目から末尾まで
    walk_m = _tail_m(w, c, o, pos, mine[-1][2])
    lines: list[tuple[Bunch, ...]] = []
    for l in range(len(o.lines)):
        cut = min((i for ll, i, _b in mine if ll == l), default=len(o.lines[l]))
        part = o.lines[l][cut:]
        o.lines[l] = o.lines[l][:cut]             # 相手の列は、分け目の手前まで
        if part:
            lines.append(tuple(reversed(part)))   # 末尾から、相手の方へ摘む
    own = all(e.helper != o.members[0] for e in w.help_log)   # 相手の組は、自分で取った場所を摘んでいた
    w.help_log.append(HelpEvent(
        t_end=w.tick_end, helper=c.members[0], target=o.members[0], n=sum(len(x) for x in lines),
        kg=sum(b.mass for x in lines for b in x),
        walk_m=walk_m, from_owner=own))
    cart_jam.join(w, c, o)                        # cea15 F26-1: 2 組が向かい合い、互いに外側の端を使う
    c.partner, o.partner = k, c.k
    return lines
