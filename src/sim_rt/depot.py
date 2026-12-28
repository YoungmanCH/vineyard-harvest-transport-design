"""拠点を、収穫の進みに合わせて動かす（cea10）。計画は CEA/experiments/projects/10-depot-relocation/plan.md。
cea11: 拠点を置く線を、手前の枕地（y = 0）か、横断用の通路（畝の真ん中にいちばん近い 1 本）から選ぶ。通路の端に
固定する置き方（fixed）を足す。計画は CEA/experiments/projects/11-cross-aisle/plan.md。

拠点は、置く線の上だけを動く。止まる位置は、乗り物の道の線の上（棚は畝の中心、垣根は通路の中心）。
動かすのは作業者: いちばん近くで摘んでいる（か、房の間を歩いている）1 人が、拠点まで歩き、歩く速さで押し、
呼ばれた時の場所へ戻る。その間、その人は摘まない（相は P.DEPOT_PUSH）。
押す人が拠点に着いてから、押し終わるまで、拠点は閉じている: 着いたロボットと、自分で運んできた作業者は、
降ろさずに待つ。降ろしている途中の分が済んでから、押し始める。
状態は World.depot_run の 1 つ（DepotRun）。隅に固定の世界では None のままで、ここの関数は何もしない。
通路の端に固定の世界（fixed）は、状態を持つが、置きたい位置が無いので、誰も呼ばれず、拠点は動かない。
拠点は、隅と同じ x（0）の、通路の線の上にある。
cea15 F27: 終盤の手伝い・追従・2 箱運び・手押し運搬車・自分で運ぶだけ・ほかの配車・担当の固定・通れない所と、一緒に
使える。行き先は、各人（手押し運搬車は組）が今摘んでいる畝で決める。止めるのは、人が運転する乗り物と、1 人 2 台（それぞれ
check_policy・remote.check）。
cea15 F25-1: 混雑（traffic）と一緒に使える。押す人が通路を歩く間（拠点まで・元の場所まで）は、ほかの人と同じに台の横を通る
（行く先は walk_goal。止めるのは traffic.blocked）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from ..domain import geometry
from ..domain.condition import DepotSpec
from ..domain.models.field import Coordinate, Field
from ..domain.ports import PhysicsParams
from . import kinematics as kin
from .kinematics import EPS
from .state import P, R, World


@dataclass(frozen=True)
class DepotPlan:
    """置き方と、区画ごとの止まる位置（世界を組む時に 1 度だけ作る）。"""
    placement: str                   # "subblock"（畝の帯ごと）| "row_end"（作業中の畝の前）| "fixed"（動かさない）
    n_rows: int                      # 畝の数
    n_bands: int                     # subblock: 畝の帯（区画）の数。ほかでは 0
    band_x: tuple[float, ...]        # subblock: 帯ごとの止まる位置 x [m]。ほかでは空
    line_y: float = 0.0              # 拠点を置く線の y [m]（cea11。手前の枕地は 0）


@dataclass
class DepotRun:
    """拠点の移動の状態。stage は、動かしていない "" → 押す人が拠点へ歩く "to" → 拠点のそばで待つ "ready" →
    押している "push" → 押す人が戻る "back" → "" の順に進む。"""
    plan: DepotPlan
    stage: str = ""
    pusher: int | None = None        # 押す人の pid（"" の間は None）
    dest_x: float = 0.0              # 行き先の x（呼んだ時に決めて、途中で変えない）
    home: Coordinate | None = None   # 押す人が呼ばれた時にいた場所（戻る先）
    resume: P | None = None          # 押す人が呼ばれた時の相（戻った後に続ける相。摘む・房の間を歩く）
    ready_at: float = 0.0            # 押す人が拠点に着いた時刻 [s]
    open_at: float = 0.0             # 拠点が行き先に着いて開く時刻 [s]（初めは 0 ＝ 開いている）
    n_moves: int = 0                 # 動かした回数
    moved_m: float = 0.0             # 動かした距離の合計 [m]
    robot_block_s: float = 0.0       # 閉じた拠点の前でロボットが待った時間の合計 [s]
    picker_block_s: float = 0.0      # 同じく、自分で（か、手押し運搬車で）運んできた作業者が待った時間の合計 [s]
    lows: dict[int, tuple[tuple, list[int]]] = field(default_factory=dict)
    # ↑ cea15 F27: 作業者 pid →（列, 列の添字ごとの、そこから先の房のいちばん小さい畝の番号）。列が替わったら作り直す


def _lane(w: World, x: float) -> int:
    """x にある房の単位に面した、乗り物の道の番号（棚は畝の番号、垣根は通路の番号）。"""
    return geometry.lane_index(x, w.lane_pitch)


def _row(w: World, x: float) -> int:
    """x にある房の畝の番号（房は畝の中心から畝幅の半分より内側にある）。"""
    return int(x // float(w.lane_pitch))


def _stop_x(w: World, lanes: list[int]) -> float:
    """道の番号の並びの中央（偶数個なら小さい方）の道の線の x [m]。"""
    k = sorted(lanes)[(len(lanes) - 1) // 2]
    return geometry.lane_center(k, w.lane_pitch)


def line_y(field: Field, line: str) -> float:
    """拠点を置く線の y [m]（cea11）。headland は手前の枕地（0）。aisle は、畝の真ん中（H ÷ 2）にいちばん近い
    横断用の通路（同じ近さなら手前）。横断用の通路が無い圃場では止める。"""
    if line == "headland":
        return 0.0
    if not field.aisles:
        raise ValueError("拠点を横断用の通路に置く条件の圃場に、横断用の通路が無い")
    return min(field.aisles, key=lambda c: (abs(c - field.H / 2.0), c))


def _faces(w: World) -> list[tuple[int, int]]:
    """房の付く面（棚は畝、垣根は畝の左右）ごとの（畝の番号, 面した道の番号）。収穫の単位を持つ世界は、単位から（通れない
    所で分けた単位は、同じ面なので 1 つに数える）。担当を固定した世界は、全員の房の x から（cea15 F27）。"""
    if w.board is not None:
        return [(key[0], lane) for key, lane in {u.key: _lane(w, u.near[0]) for u in w.board.units}.items()]
    return [(_row(w, x), _lane(w, x)) for x in sorted({b.x for p in w.pickers for b in p.seq})]


def make_plan(w: World, spec: DepotSpec) -> DepotPlan:
    """置き方から、置く線と、畝の帯と、帯ごとの止まる位置を作る。帯の数 = 圃場の面積 ÷ 区画の面積の四捨五入
    （1 〜 畝の数）。畝 r の帯は r × 帯の数 ÷ 畝の数 の切り捨て。帯の止まる位置は、その帯の面した道の中央。"""
    faces = _faces(w)
    n_rows = max(row for row, _lane_no in faces) + 1
    y = line_y(w.field, spec.line)                 # cea11
    if spec.placement != "subblock":               # row_end・fixed は、帯を持たない
        return DepotPlan(spec.placement, n_rows, 0, (), y)
    n_bands = max(1, min(n_rows, round(w.field.W * w.field.H / spec.block_area)))
    band_x = tuple(
        _stop_x(w, [lane for row, lane in faces if row * n_bands // n_rows == b])
        for b in range(n_bands))
    return DepotPlan("subblock", n_rows, n_bands, band_x, y)


def install(w: World, spec: DepotSpec | None) -> None:
    """世界を組んだ直後に呼ぶ（runner.build_world。手押し運搬車は、組が初めの場所を取った後）。置き方が無ければ
    （隅に固定）何もしない。

    あれば、置く線の上の、初めの位置（作業者が初めの単位を取った後の、置きたい位置）に拠点を置き、ロボットを
    そこに置く。置きたい位置が無い時（通路の端に固定・畑に誰もいない）は、x を変えない（隅の x のまま、置く線の
    上に置く）。初めに置くのは移動に数えない。作業者は圃場の隅から入る（位置は変えない）。
    """
    if spec is None:
        return
    w.depot_run = DepotRun(plan=make_plan(w, spec))
    x = target_x(w)
    y = w.depot_run.plan.line_y                    # cea11: 置く線の y
    w.field = replace(w.field, depot=(w.field.depot[0] if x is None else x, y))
    for r in w.robots:
        r.pos = w.field.depot


def check_policy(w: World, policy: object, *, recording: bool = False) -> None:
    """拠点の置き方を持つ世界で使える配車か（runner が、世界を組んだ後に呼ぶ）。隅に固定の世界では何も見ない。

    cea15 F27: 止める配車は、人が運転する乗り物（haul）だけ。recording は、拠点を動かない点として書く記録
    （runner.record_condition・record_detail）の時に真で、止める。
    """
    if w.depot_run is None:
        return
    if type(policy).__name__ == "Haul":
        raise ValueError("拠点の置き方を持つ世界では、配車 haul（人が運転する乗り物）は使えない")
    if recording:
        raise ValueError("拠点の置き方を持つ世界の実行は、この記録（拠点を動かない点として書く）に対応していない")


def _low_row(w: World, run: DepotRun, pid: int) -> int:
    """作業者 pid の列の、今の房から先の房の、いちばん小さい畝の番号（cea15 F27）。最寄りの単位を取り続ける世界では、列は
    1 つの単位なので、今の単位の畝。担当を固定した世界では、列が複数の畝にまたがる。"""
    p = w.pickers[pid]
    got = run.lows.get(pid)
    if got is None or got[0] is not p.seq:
        lows = [_row(w, b.x) for b in p.seq]
        for k in range(len(lows) - 2, -1, -1):
            lows[k] = min(lows[k], lows[k + 1])
        got = run.lows[pid] = (p.seq, lows)
    return got[1][min(p.i, len(p.seq) - 1)]


def _crews(w: World) -> list[tuple[int, int]]:
    """まだ畑にいる作業者ごとの（実の残っている、いちばん小さい畝の番号, 今の房に面した道の番号）。

    畑にいる作業者は、終えていなくて、摘む列を持った事のある人。今の房は、列の今の番号の房（列を摘み終えた後は、最後の房）。
    cea15 F27: 手押し運搬車の世界は、1 人ずつでなく、組ごとに、組のいる場所（垣根は畝間、棚は畝）で見る。畝の番号は、
    その場所の面のうち、小さい方（場所を離れるまで変わらない。左右の面を行き来しても、行き先が揺れない）。
    """
    if w.carts:
        out = []
        for c in w.carts:
            xs = c.place                           # 場所に入った時の面（手伝う組に片方の面を渡しても、変わらない）
            if xs and any(w.pickers[q].phase is not P.DONE for q in c.members):
                out.append((min(_row(w, x) for x in xs), _lane(w, xs[0])))
        return out
    return [(_low_row(w, w.depot_run, pid), _lane(w, p.seq[min(p.i, len(p.seq) - 1)].x))
            for pid, p in enumerate(w.pickers) if p.phase is not P.DONE and p.seq]


def target_x(w: World) -> float | None:
    """拠点を置きたい位置の x [m]。対象が無ければ None（動かさない）。

    row_end : まだ畑にいる作業者の、今の房に面した道の中央（手押し運搬車は、組のいる場所の道の中央）。
    subblock: 実が残っている畝（誰も取っていない単位の畝と、まだ畑にいる作業者の今の単位の畝。担当を固定した世界は、
              各人の残りの房の畝）のうち、番号がいちばん小さい畝の帯の止まる位置。
    fixed   : いつも None（cea11。動かさない）。
    """
    plan = w.depot_run.plan
    if plan.placement == "fixed":
        return None
    crews = _crews(w)
    if plan.placement == "row_end":
        if not crews:
            return None
        return _stop_x(w, [lane for _low, lane in crews])
    rows = [low for low, _lane_no in crews]
    if w.board is not None:                        # cea15 F27: 担当を固定した世界は、誰も取っていない単位を持たない
        rows += [u.key[0] for k, u in enumerate(w.board.units) if not w.board.taken[k]]
    if not rows:
        return None
    return plan.band_x[min(rows) * plan.n_bands // plan.n_rows]


def _unloading(w: World) -> bool:
    """拠点で降ろしている途中のロボット（荷台が空で、荷役の残りがある）か作業者（自分で運んで降ろしている）がいるか。"""
    return (any(r.busy_s > EPS and r.bin_count == 0 for r in w.robots)
            or any(p.phase is P.SELF_RETURN and p.busy_s > EPS for p in w.pickers))


def _makes_way(w: World, pid: int) -> bool:
    """混雑の世界で、人 pid が台に道を空けている途中か（cea15 F25-1）: 前の tick に頼まれていた・元の位置へまだ戻っていない。"""
    a = w.traffic.ask.get(pid)
    return pid in w.traffic.displaced or (a is not None and a[1] >= w.traffic.tick - 1)


def walk_goal(w: World, pid: int) -> Coordinate | None:
    """押す人 pid が、通路を通って歩いて行く先（cea15 F25-1。混雑の本体が読む）: 拠点へ向かう間は拠点、戻る間は、呼ばれた時の
    場所。拠点のそばで待つ間・押している間（置く線の上にいる）と、押す人でない人は None。"""
    run = w.depot_run
    if w.pickers[pid].phase is not P.DEPOT_PUSH:
        return None
    return {"to": w.field.depot, "back": run.home}.get(run.stage)


def away_s(w: World, pid: int, walk: float) -> float:
    """押す人 pid が、元の場所へ戻るまでの見込み [s]（cea15 F25-1。歩く速さ walk）。押す人でなければ 0。拠点のそばで、降ろし終わりを
    待つ時間は、入れない。"""
    run, p = w.depot_run, w.pickers[pid]
    if p.phase is not P.DEPOT_PUSH:
        return 0.0
    H, lanes, line = w.field.H, w.lane_pitch, run.plan.line_y
    dest, m, at = (run.dest_x, line), 0.0, p.pos
    if run.stage == "to":
        m, at = geometry.field_distance(at, w.field.depot, H, lanes), w.field.depot
    if run.stage != "back":
        m, at = m + abs(dest[0] - at[0]), dest
    return (m + geometry.field_distance(at, run.home, H, lanes)) / walk


def _call_pusher(w: World, run: DepotRun, x: float) -> None:
    """押す人を呼ぶ: 摘んでいる・房の間を歩いている作業者のうち、今の拠点までの道のりがいちばん短い 1 人
    （同じなら番号の小さい方）。いなければ何もしない（次の tick にまた見る）。行き先 x はここで決める。
    cea15 F27: 手押し運搬車の 2〜3 人組では、運搬車を押す役の人（組の先頭）は呼ばない。1 人組は、本人が動かす。
    cea15 F25-1: 混雑の世界で、台に道を空けている途中の人（頼まれた人・元の位置へ戻る途中の人）は呼ばない。"""
    drivers = {c.members[0] for c in w.carts if len(c.members) > 1}
    best, best_d = None, math.inf
    for pid, p in enumerate(w.pickers):
        if p.phase not in (P.PICKING, P.MOVING) or p.rest_remaining_s > 0.0:
            continue
        if p.crate_kg >= w.box_kg - EPS:         # cea15 F17: 満杯の箱に房の残りを載せている途中の人は、呼ばない
            continue
        if pid in drivers:                       # cea15 F27
            continue
        if w.traffic is not None and _makes_way(w, pid):   # cea15 F25-1
            continue
        d = geometry.field_distance(p.pos, w.field.depot, w.field.H, w.lane_pitch)
        if d < best_d:
            best, best_d = pid, d
    if best is None:
        return
    p = w.pickers[best]
    run.pusher, run.dest_x, run.home, run.resume = best, x, p.pos, p.phase
    run.stage, p.phase = "to", P.DEPOT_PUSH


def _start_push(w: World, run: DepotRun, phys: PhysicsParams, t: float) -> None:
    """押し始める（時刻 t）: 拠点の位置を、置く線の上の行き先に替え、着く時刻まで閉じる。拠点で待機していた
    ロボットは付いて行く。"""
    dist = abs(run.dest_x - w.field.depot[0])
    w.field = replace(w.field, depot=(run.dest_x, run.plan.line_y))   # cea11: 置く線の上
    run.open_at = t + dist / phys.picker.walk_speed_mean
    run.stage = "push"
    run.n_moves += 1
    run.moved_m += dist
    for r in w.robots:
        if r.phase is R.IDLE:
            r.phase = R.RETURNING                # 新しい位置へ空で向かう（着いたら待機。途中で配車を受けられる）


def step(w: World, phys: PhysicsParams, t: float) -> None:
    """tick の頭（時刻 t）に、拠点を動かす判断を進める（engine.step が、作業者より前に呼ぶ）。

    動かしていない時: 置きたい位置が今の位置と違えば、押す人を呼ぶ。
    押す人が拠点のそばで待っている時: 降ろしている途中の主体がいなければ、押し始める。
    """
    run = w.depot_run
    if run is None:
        return
    if run.stage == "":
        x = target_x(w)
        if x is not None and abs(x - w.field.depot[0]) > EPS:
            _call_pusher(w, run, x)
    elif run.stage == "ready" and not _unloading(w):
        _start_push(w, run, phys, t)


def push_act(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """押す人の動き（相 P.DEPOT_PUSH）を最大 budget 秒進め、使った秒を返す（agents._act が呼ぶ）。

    to   : 拠点まで歩く。着いたら ready にして、着いた時刻を書く。
    ready: 拠点のそばで待つ（押し始めるのは step）。
    push : 拠点と一緒に、行き先（World.field.depot は、押し始めに行き先へ替わっている）まで歩く。着いたら back。
    back : 呼ばれた時の場所へ歩いて戻る。着いたら、呼ばれた時の相に戻る（残りの秒で、呼び手がその相を続ける）。
    速さはどれも歩く速さ（picker.walk_speed_mean）。道は人の道（World.lane_pitch）。
    """
    run = w.depot_run
    p = w.pickers[pid]
    if run.stage == "ready":
        return budget
    target = run.home if run.stage == "back" else w.field.depot
    old = p.pos
    p.pos, arrived, used = kin.move_for(p.pos, target, w.field.H, phys.picker.walk_speed_mean,
                                        budget, w.lane_pitch)
    p.travel_m += geometry.field_distance(old, p.pos, w.field.H, w.lane_pitch)
    if not arrived:
        return used
    if run.stage == "to":
        run.stage, run.ready_at = "ready", w.tick_end - (budget - used)
    elif run.stage == "push":
        run.stage = "back"
    else:                                        # back: 呼ばれた時の場所に戻った
        p.phase = run.resume
        run.stage, run.pusher, run.home, run.resume = "", None, None, None
    return used


def wait_s(w: World, left: float) -> float:
    """拠点に着いた主体が、降ろし始めるまでに待つ秒（0 なら今すぐ降ろせる。隅に固定の世界では常に 0）。

    left は、着いた後にこの tick に残っている秒。着いた時刻は、tick の終わり − left。
    押す人が拠点に着いた後（ready）に着いた主体は、押し終わるまで降ろせない（押し終わる時刻はまだ決まって
    いないので inf を返す）。押している間は、行き先で開く時刻 open_at まで。
    """
    run = w.depot_run
    if run is None:
        return 0.0
    now = w.tick_end - left
    if run.stage == "ready":
        return math.inf if now >= run.ready_at - EPS else 0.0
    return max(0.0, run.open_at - now)
