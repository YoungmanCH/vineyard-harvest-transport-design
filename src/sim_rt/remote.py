"""cea16-2: 遠隔操作で、1 人が 2 台を受け持つ（同時に走らせるのは 1 台）。計画は
CEA/experiments/projects/16-2-remote-two-vehicles/plan.md。

1 人 1 台（robot.per_operator = 1・既定）では、何もしない（World.operators は空、RobotRT.op は None）。動きは土台と同じ。
1 人 2 台は、台を番号の順に 2 台ずつ組にする（台 0・1 が人 0、台 2・3 が人 1）。組は替えない。
  - 人が要るのは、台が走る時だけ（人へ・畝の箱へ・拠点へ運ぶ・拠点へ戻る）。荷役と、止まって待つ間は要らない。
  - 走っている台は、その走りが終わる（着く・止まる）まで、人を持ち続ける。途中で行き先が替わっても（呼び戻し）、
    止まらずに走り続ける間は、同じ走りの続きと見る。
  - 走りたい台が 2 台なら、先に走りたくなった方に人が付く。同じ時刻なら、番号の小さい方。もう一方は、その場で
    止まって待つ。
  - 台を替える時は、切り替えの秒（robot.switch_time）が要る。替えた台が走れるのは、次の 3 つの遅い方から:
    前の台が走った最後の tick の終わり、前の台が着いた時刻 + 切り替えの秒、替えた台が走りたくなった時刻。
    同じ台が続けて走る時は、切り替えの秒は要らない。
動きの関数（agents._pickup・_collect・_deliver・_return_home）が、走る前に ask を、走った後に moved を呼ぶ。
agents.step_robot が、台ごとの tick の終わりに end_tick を呼ぶ。配車と見積りは、荷役の残り（busy_s）の代わりに
ready_in を使う（1 人 1 台では busy_s そのもの）。
"""
from __future__ import annotations

from ..domain import geometry
from . import kinematics as kin
from .kinematics import EPS
from .state import OperatorRT, P, R, RobotRT, World


def per_operator(phys) -> int:
    """1 人が受け持つ台の数（robot.per_operator）。持たない物理（テストの SimpleNamespace）は 1。"""
    return getattr(phys.robot, "per_operator", 1)


def install(w: World, phys) -> None:
    """1 人 2 台なら、操作する人と組を世界に入れる（runner.build_world が呼ぶ）。1 人 1 台は何もしない。

    台数が 1 人の台数の倍数でなければ、設定の誤りとして止める。
    """
    n = per_operator(phys)
    if n == 1:
        return
    if len(w.robots) % n:
        raise ValueError(f"1 人 {n} 台の遠隔操作（robot.per_operator = {n}）は、台数が {n} の倍数の時だけ"
                         f"（台数 {len(w.robots)}）")
    sw = getattr(phys.robot, "switch_time", 0.0)
    w.operators = tuple(OperatorRT(robots=tuple(range(k, k + n)), switch_s=sw)
                        for k in range(0, len(w.robots), n))
    for k, o in enumerate(w.operators):
        for rid in o.robots:
            w.robots[rid].op = k


def check(w: World, phys, policy: object) -> None:
    """1 人 2 台で使える世界・配車か（runner が、世界を組んだ後に呼ぶ）。1 人 1 台は何も見ない。

    確かめていない組み合わせは、回す前に止める。
    """
    if not w.operators:
        return
    from .policy import PredictiveAdaptiveReject, second_on   # policy がこのモジュールを読むので、ここで読む
    head = "1 人 2 台の遠隔操作（robot.per_operator = 2）と、"
    if type(policy) is not PredictiveAdaptiveReject:
        raise ValueError(head + f"History-gate（predictive_adaptive_reject）以外の配車 {type(policy).__name__} は、"
                         "一緒に使えない（確かめていない）")
    d = phys.dispatch
    form = (getattr(d, "early", "legacy"), d.gate_estimate, d.full_order)
    if form != ("path", "rollout", "fifo"):
        raise ValueError(head + f"dispatch の early: path・gate_estimate: rollout・full_order: fifo 以外 {form} は、"
                         "一緒に使えない（人が空くまでの秒を見込むのは、この形が通る所だけ）")
    if w.traffic is not None:
        raise ValueError(head + "混雑の世界（traffic:）は、一緒に使えない（確かめていない）")
    if w.carts:
        raise ValueError(head + "手押し運搬車（picker.handcart）は、一緒に使えない（確かめていない）")
    if w.depot_run is not None:
        raise ValueError(head + "拠点を動かす置き方は、一緒に使えない（確かめていない）")
    if getattr(getattr(phys.picker, "help", None), "enabled", False):
        raise ValueError(head + "終盤の手伝い（picker.help）は、一緒に使えない（確かめていない）")
    if getattr(phys.picker, "self_carry_crates", 1) != 1:
        raise ValueError(head + "2 箱運び（picker.self_carry_crates = 2）は、一緒に使えない（確かめていない）")
    if getattr(phys.robot, "overrides", None):
        raise ValueError(head + "台ごとの値（robot.overrides）は、一緒に使えない（確かめていない）")
    br = getattr(phys, "breaks", None)
    if br is not None and br.enabled:
        raise ValueError(head + "休憩（breaks.enabled）は、一緒に使えない（確かめていない）")
    if second_on(phys):
        raise ValueError(head + "2 台め（dispatch.second_robot）は、一緒に使えない（確かめていない）")


def ask(w: World, rid: int, budget: float) -> float:
    """台 rid が、今（この tick の終わりの budget 秒前）から走るのに、人を待つ秒（0 なら今から走れる。最大 budget）。

    動きの関数が、走る前に呼ぶ。1 人 1 台は、いつも 0。
    人が空いていて、同じ組に先に待っている台が無ければ、ここで人を付ける（_take）。待つ秒は op_wait_s に足す。
    """
    r = w.robots[rid]
    if r.op is None:
        return 0.0
    o = w.operators[r.op]
    now = w.tick_end - budget
    r.op_asked = w.tick_end
    if r.op_since is None:
        r.op_since = now                         # 走りたくなった時刻（先に待っている方を決める）
    if o.holder is None and _first(w, o, rid):
        _take(o, rid, now)
    if o.holder != rid:                          # 相方が人を持っている・先に待っている
        r.op_wait_s += budget
        return budget
    hold = min(budget, max(0.0, o.ready_at - now))   # 切り替えの残り
    if hold <= EPS:
        r.op_since = None                        # 走り出す
        return 0.0
    r.op_wait_s += hold
    return hold


def _first(w: World, o: OperatorRT, rid: int) -> bool:
    """同じ組に、rid より先に人を待っている台が無いか（先に待ち始めた方。同じ時刻なら番号の小さい方）。"""
    mine = w.robots[rid].op_since
    for q in o.robots:
        s = w.robots[q].op_since
        if q != rid and s is not None and (s < mine - EPS or (abs(s - mine) <= EPS and q < rid)):
            return False
    return True


def _take(o: OperatorRT, rid: int, now: float) -> None:
    """人を台 rid に付ける。替える時は、走れる時刻を 3 つの遅い方にする（同じ台が続ける時は、今から）。"""
    if o.attending is None or o.attending == rid:
        o.ready_at = now
    else:
        o.ready_at = max(o.used_until, o.arrived_at + o.switch_s, now)
        o.n_switch += 1
    o.holder = rid
    o.attending = rid


def moved(w: World, rid: int, secs: float, arrived: bool, end: float) -> None:
    """台 rid が走った後に呼ぶ（secs は走った秒、arrived は走りが終わったか、end は走りを止めた時刻）。

    人を持っている台だけを見る（1 人 1 台・人を持っていない台は何もしない）。走りが終わったら、人を放す。
    放した後も、この tick の終わりまでは、ほかの台を走らせない（_take の used_until）。
    """
    r = w.robots[rid]
    if r.op is None:
        return
    o = w.operators[r.op]
    if o.holder != rid:
        return
    o.drive_s += secs
    o.drove_tick = w.tick_end
    o.last_driver = rid
    o.last_stop = end
    r.op_moving = not arrived
    if arrived:
        _release(o, end)


def _release(o: OperatorRT, at: float) -> None:
    """人を放す。used_until は、人を持っていた台が走った最後の tick の終わり。at は前の台が着いた時刻。"""
    o.holder = None
    o.used_until = o.drove_tick
    o.arrived_at = at


def end_tick(w: World, rid: int) -> None:
    """台 rid の tick の終わり（agents.step_robot が呼ぶ）。1 人 1 台は何もしない。

    この tick に走る用が無かった台（ask を呼ばなかった台）は、待ちを消す。その台が人を持っていれば放す
    （走りの途中で、行き先が近くへ来た時など。着いた時刻は、その台が最後に走りを止めた時刻）。
    """
    r = w.robots[rid]
    if r.op is None or r.op_asked == w.tick_end:
        return
    r.op_since = None
    r.op_moving = False
    o = w.operators[r.op]
    if o.holder == rid:
        _release(o, o.last_stop if o.last_driver == rid else o.arrived_at)


def ready_in(w: World, r: RobotRT, phys) -> float:
    """台 r が、今（この tick の頭）から走り出せるまでの秒の見込み。配車と見積りが、荷役の残り busy_s の代わりに使う。

    荷役の残りと、人が空くまでの秒（op_free_in）の大きい方。1 人 1 台は荷役の残りそのもの（土台と同じ値）。
    """
    if r.op is None:
        return r.busy_s
    return max(r.busy_s, op_free_in(w, r, phys))


def op_free_in(w: World, r: RobotRT, phys) -> float:
    """台 r が、今（この tick の頭）から走ろうとした時に、人を待つ秒の見込み（状態を変えない）。

      人を持っている: 切り替えの残り。
      相方が人を持っている・相方が先に待っている: 相方が走り出せるまでの秒 ＋ 相方が今の行き先に着くまでの
        走る秒（run_left_s）＋ 切り替えの秒。相方のその先の走り（着いた後に、また走る分）は見ない。
      人が空いていて、先に待つ台も無い: _take と同じ式（替えるなら 3 つの遅い方、続けるなら 0）。
    """
    o = w.operators[r.op]
    rid = next(k for k in o.robots if w.robots[k] is r)
    now = w.tick_start
    if o.holder == rid:
        return max(0.0, o.ready_at - now)
    mate = _ahead(w, o, rid, now)
    if mate is None:
        return _switch_wait(o, rid, now)
    lead = max(0.0, o.ready_at - now) if o.holder == mate else _switch_wait(o, mate, now)
    return lead + run_left_s(w, mate, phys) + o.switch_s


def _switch_wait(o: OperatorRT, rid: int, now: float) -> float:
    """空いている人が、今から台 rid に付いた時に、走れるまでの秒（_take と同じ式）。"""
    if o.attending is None or o.attending == rid:
        return 0.0
    return max(0.0, max(o.used_until, o.arrived_at + o.switch_s) - now)


def _ahead(w: World, o: OperatorRT, rid: int, now: float) -> int | None:
    """rid より先に人を使う相方（人を持っている台。いなければ、rid より先に待っている台。どちらも無ければ None）。"""
    if o.holder is not None and o.holder != rid:
        return o.holder
    mine = w.robots[rid].op_since if w.robots[rid].op_since is not None else now
    for q in o.robots:
        s = w.robots[q].op_since
        if q != rid and s is not None and (s < mine - EPS or (abs(s - mine) <= EPS and q < rid)):
            return q
    return None


def run_left_s(w: World, rid: int, phys) -> float:
    """台 rid が、今の行き先に着くまでの走る秒（動かさずに数える）。道と止まる距離は、agents の動きの関数と同じ。

      畝の箱へ（target）・人へ（TO_PICKUP）: 行き先の手前 pickup_radius まで。人へは、配車が見込んだ場所（goal）が
        あり、相手がまだ満杯で待っていなければ、その場所。
      拠点へ（TO_DEPOT・RETURNING・AT_PICKUP）: 拠点まで。
      拠点で待つ（IDLE）: 0。
    """
    r = w.robots[rid]
    vp = w.vehicle_pitch
    radius = phys.robot.pickup_radius
    if r.target is not None:
        d = geometry.field_distance(r.pos, r.target.pos, w.field.H, vp) - radius
    elif r.phase is R.TO_PICKUP and r.serving is not None:
        p = w.pickers[r.serving]
        dest = p.pos if (r.goal is None or p.phase is P.WAITING) else r.goal
        d = geometry.field_distance(r.pos, dest, w.field.H, vp) - radius
    elif r.phase in (R.TO_DEPOT, R.RETURNING, R.AT_PICKUP):
        d = geometry.field_distance(r.pos, w.field.depot, w.field.H, vp)
    else:
        d = 0.0
    return max(0.0, d) / kin.value_or(r.speed, phys.robot.speed)
