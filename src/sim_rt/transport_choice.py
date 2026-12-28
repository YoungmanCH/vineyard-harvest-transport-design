"""満杯時「自分で運ぶ vs ロボに任せる」の経済性判定（reject 方針の単一ソース）。

DES `sim/transport_choice` を sim_rt 状態（World/PhysicsParams）へ移植。判定（self_carry_beats_robot 等）は
純関数で状態を変えず見積りだけ。唯一の作用は apply_reject_gate＝reject 前パス（満杯箱の自己運搬トリガ）で、
これを policy.WaitAwareReject / policy.OracleReject が共有する（前パスの単一ソースを 1 箇所に保つ）。
"""
from __future__ import annotations
import heapq
import math
from dataclasses import dataclass

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import agents
from . import predict                         # cea15 F24: 渡す場所
from . import remote                          # cea16-2: 人が空くまでの秒の見込み
from . import traffic                         # cea15 F9: すれ違いと混雑
from .kinematics import EPS, carry_speed, value_or
from .state import P, R, RobotRT, World


def _served(w: World) -> set[int]:
    """いずれかのロボが担当中の pid 集合。"""
    return {r.serving for r in w.robots if r.serving is not None}


def _final_box(w: World, phys: PhysicsParams, pid: int) -> bool:
    """現在の満杯箱の後に収穫残量が無い＝最終箱（持ち帰り不要で片道）。改訂 2: 動き（agents）と同じ判定を使う。"""
    return agents.nothing_left(w, pid, phys)


def _robot_free_in(w: World, phys: PhysicsParams, r: RobotRT) -> float:
    """ロボ r が現サイクルを終え新規対応できるまでの相対時間 [s]（now 基準）。個体値は value_or で解決（doc30）。"""
    s = value_or(r.speed, phys.robot.speed)
    exch = value_or(r.exchange_time, phys.robot.exchange_time)
    unld = value_or(r.unload_time, phys.robot.unload_time)
    if r.phase is R.IDLE:
        return r.busy_s
    if r.phase in (R.TO_DEPOT, R.AT_PICKUP):         # cea02: 荷台に空きのある AT_PICKUP は、従来式では拠点へ戻ると見る（κ=1 では通らない）
        return r.busy_s + geometry.field_distance(r.pos, w.field.depot, w.field.H, w.vehicle_pitch) / s + unld
    if r.phase is R.RETURNING:                       # 空車帰還（serving=None）：depot まで走るだけ（荷下ろしなし）
        return r.busy_s + geometry.field_distance(r.pos, w.field.depot, w.field.H, w.vehicle_pitch) / s
    # TO_PICKUP：picker→交換→depot→荷下ろし
    pp = w.pickers[r.serving].pos
    return (
        r.busy_s
        + geometry.field_distance(r.pos, pp, w.field.H, w.vehicle_pitch) /
        s + exch
        + geometry.field_distance(
            pp,
            w.field.depot,
            w.field.H,
            w.vehicle_pitch
        ) / s + unld
    )


def self_carry_time(w: World, phys: PhysicsParams, pid: int) -> float:
    """自己運搬の非生産時間 [s] = 往路(満杯=carry_speed) ＋（最終箱でなければ）復路(空=walk_speed_mean) ＋ 自己荷下ろし。

    満杯の往路は carry_speed（agents._self_to_depot と同じ関数）、空身の復路は walk_speed_mean（doc31 F1）。
    cea15 F18: 満杯の箱を手元に置いて次の箱を摘む人（agents.holds_next）は、持つ数 n 箱を 1 往復で運ぶ時の 1 箱あたり
    = （往路 ＋ 復路 ＋ 荷下ろし × n）÷ n。距離は、今いる場所から拠点まで。
    cea15 F24: 渡す場所で待つ人（p.home を持つ人）が手元に置く時は、距離は元の場所から拠点まで（2 箱めは、元の場所で
    摘んで、そこから運ぶ）で、元の場所へ戻る秒を足す。
    """
    p = w.pickers[pid]
    dist = geometry.field_distance(p.pos, w.field.depot, w.field.H, w.lane_pitch)
    loaded = dist / carry_speed(phys)                          # 往路（満杯）
    if _final_box(w, phys, pid):                                # 最終箱は持ち帰り不要＝片道
        return loaded + phys.picker.self_unload_time
    if agents.holds_next(w, pid, phys):                         # cea15 F18: 手元に置いて、まとめて運ぶ。1 箱あたり
        n = agents.carry_cap(phys)
        if p.home is not None:                                  # cea15 F24
            dist = geometry.field_distance(p.home, w.field.depot, w.field.H, w.lane_pitch)
            loaded = dist / carry_speed(phys)
        trip = (loaded + dist / phys.picker.walk_speed_mean + n * phys.picker.self_unload_time) / n
        return trip + agents.step_back_s(w, pid, phys)
    detour = agents.help_detour_m(w, pid, phys)
    if detour is not None:                                      # cea15 F17: 畝へ戻らず、拠点から手伝い先へ歩く
        return loaded + detour / phys.picker.walk_speed_mean + phys.picker.self_unload_time
    back = dist if p.home is None else geometry.field_distance(   # cea21: 渡す場所で待つ人の帰りは、元の場所まで
        p.home, w.field.depot, w.field.H, w.lane_pitch)
    empty = back / phys.picker.walk_speed_mean                 # 復路（空身）
    return loaded + empty + phys.picker.self_unload_time


def takes_full_next(w: World, r: RobotRT, kappa: int | None = None) -> bool:
    """満載で運んでおらず、満杯で待つ人（WAITING）へ向かっていないロボットか（cea02）。

    拠点で待つ・空で戻る途中・交換を終えて荷台に空きがある・満杯前の人へ早出し中、が真になる。
    cea15 F11: kappa（積載）を渡すと、荷台に空きを残して拠点へ向かっているロボット（TO_DEPOT で、箱数 < kappa）も
    真になる（配車が呼び戻せる）。渡さなければ、拠点へ向かうロボットは従来どおり偽。
    使う所は 2 つ: 配車（policy）が「満杯の人へ向かうロボットを付け替えない」（cea02 (D)）ための条件（kappa を
    渡さない。そこで見るのは、相手へ向かっているロボットだけ）と、配車の見え方を受け取らない見積り（_default_view）。
    """
    if r.phase is R.TO_DEPOT:
        return kappa is not None and r.bin_count < kappa
    return not (r.phase is R.TO_PICKUP and r.serving is not None
                and w.pickers[r.serving].phase is P.WAITING)


# 配車の見え方（cea02 (C)）: この tick に相手へ当てられるロボットの番号（番号順）と、満杯前の人が満杯になるまでの見込み [s]
# cea15 F19: 2 台めを出す時は、3 つめに、次の箱が最後の端数の箱になる人の、その箱が尽きるまでの見込み [s]（policy.gate_view）
View = tuple[list[int], dict[int, float]] | tuple[list[int], dict[int, float], dict[int, float]]


def _default_view(w: World, kappa: int) -> View:
    """配車の見え方を受け取らない呼び出し用（反応型の方式・単体のテスト）。当てられるロボット = takes_full_next。

    予測型の方式は policy._Predictive.gate_view（配車そのものの結果）を渡すので、ここは通らない。
    cea15 F11: 荷台に空きを残して拠点へ向かっているロボットも、当てられる（拠点へ向かうロボットの扱いは、反応型の配車の _free と同じ）。
    """
    return [rid for rid, r in enumerate(w.robots) if takes_full_next(w, r, kappa)], {}


@dataclass(frozen=True)
class _Slot:
    """先読み用: ロボットが次に動ける時刻 t [s]（今からの秒）・そのときの位置・荷台の箱数（cea02）。"""
    t: float
    pos: Coordinate
    bin_count: int
    rid: int | None = None   # cea15 F9: この tick に当てられるロボットの番号（後で空く物は None）


def _unload_s(phys: PhysicsParams, r: RobotRT | None, n: int) -> float:
    """拠点で n 箱を降ろす時間 [s]（cea02 (E)）。agents._deliver と同じ: 1 回の時間 ＋ 箱数 × 1 箱の時間。

    1 箱の時間（robot.unload_time_per_crate）の既定は 0 で、従来の「1 巡回 unload_time」と同じ。
    """
    once = value_or(r.unload_time, phys.robot.unload_time) if r is not None else phys.robot.unload_time
    return once + n * getattr(phys.robot, "unload_time_per_crate", 0.0)


def _unload_if_full(slot: _Slot, depot: Coordinate, kappa: int, s: float, unld: float, d) -> _Slot:
    """荷台が満載なら拠点へ戻って降ろす（時刻を足し、位置は拠点、荷台は空）。"""
    if slot.bin_count >= kappa:
        return _Slot(slot.t + d(slot.pos, depot) / s + unld, depot, 0)
    return slot


def _committed_slot(w: World, phys: PhysicsParams, r: RobotRT, fill: dict[int, float], d,
                    after: dict[int, float] | None = None) -> _Slot:
    """この tick の配車が当て直さないロボット r が、次に動ける時刻・位置・荷台（cea02 (C)）。

    当て直さないロボットは 2 通りだけ: 満載で運んでいる（TO_DEPOT）か、相手へ向かい続ける（TO_PICKUP）。
    （cea15 F11: 荷台に空きを残して拠点へ向かうロボットは、配車が当て直せるので、ここへは来ない。）
      TO_DEPOT : 拠点まで走り、積んでいる箱数を降ろした後、拠点で空く。
      TO_PICKUP: 相手の所で交換した後に空く。交換の始まりは、着く時刻と、相手が満杯になる見込み（fill。満杯で
                 待つ相手は 0）の遅い方。交換で満載になれば、拠点へ戻って降ろした後。
    cea15 F19: 2 台めの役の台（r.second）は、相手の次の箱（最後の端数の箱）を受け取るので、見込みは after（配車の
    見え方の 3 つめ）の値。after に相手が無ければ（見込みが外れた・相手が満杯で待っている）、今までと同じ fill。
    """
    s = value_or(r.speed, phys.robot.speed)
    exch = value_or(r.exchange_time, phys.robot.exchange_time)
    kappa = getattr(phys.robot, "bin_capacity", 1)
    depot = w.field.depot
    if r.phase is R.TO_DEPOT:
        return _Slot(remote.ready_in(w, r, phys) + d(r.pos, depot) / s + _unload_s(phys, r, r.bin_count), depot, 0)   # cea16-2
    q = w.pickers[r.serving]
    pp = q.pos if (r.goal is None or q.phase is P.WAITING) else r.goal   # cea15: 満杯前の相手へは、見込んだ場所へ向かう
    need = fill.get(r.serving, 0.0)
    if r.second and after and r.serving in after:        # cea15 F19
        need = after[r.serving]
    start = max(remote.ready_in(w, r, phys) + d(r.pos, pp) / s, need)   # cea15 F19: fill.get → need。cea16-2: 荷役の残りの代わりに、走り出せるまで
    return _unload_if_full(_Slot(start + exch, pp, r.bin_count + 1), depot, kappa, s,
                           _unload_s(phys, r, kappa), d)


def _rollout_service_time(w: World, phys: PhysicsParams, pid: int, view: View | None = None) -> float:
    """先読み（cea02 (C)）: 今の配車の決まりを、今の位置と状態から先へたどり、自分の箱の交換が終わるまでの秒を出す。

    たどる決まりは配車（policy._Predictive・full_order: fifo）と同じ:
      1. 満杯で待つ人を、満杯になった順に見る（w.requests の順）。自分より後に満杯になった人は見ない。
      2. ロボットが向かっている人は飛ばす（そのロボットは _committed_slot で「交換の後に空く」と見ている）。
      3. この tick に当てられるロボット（view の番号）が残っていれば、相手にいちばん近い 1 台を、今の場所から
         向かわせる（交換の途中なら、交換が済んでから動く。cea15 F11: 荷台に空きを残して拠点へ向かう途中の
         ロボットも、今の場所から向かう）。
      4. 残っていなければ、いちばん早く動けるようになるロボットを、その時の場所から向かわせる。
      5. 交換のたびに荷台を 1 増やし、満載になれば拠点へ戻って降ろす。
    cea15 F14: full_order が nearest・wait_aware の時は、1〜4 の代わりに、ロボットが向かっていない満杯の人の全員
    （自分より後に満杯になった人も入れる）について、配車と同じ値（走る秒 − 重み × その箱で待った秒。nearest は
    重み 0）がいちばん小さい（人, ロボット）の組から決めていく。当てられるロボットが残っていなければ、いちばん
    早く動けるようになるロボットが、残った人から値のいちばん小さい人を選ぶ。5 は同じ。
    距離は乗り物の道の実際の長さ。平均の距離は使わない。これから満杯になる人は数えない。
    cea15 F9: 混雑の世界では、配車と同じ順に、当てた後の取り替え（traffic.hand_over）を見る。この人を取る台が
    あれば、その台の荷役の残り + 今の場所からこの人までの走る秒 + 交換の時間を返す。
    """
    done, sent = _follow(w, phys, pid, view)
    if w.traffic is None:
        return done
    idle = frozenset(view[0]) - frozenset(sent) if view is not None else frozenset()
    taker = _taker(w, phys, pid, sent, idle)
    if taker is None:
        return done
    run = geometry.field_distance(taker.pos, w.pickers[pid].pos, w.field.H, w.vehicle_pitch)
    return taker.busy_s + run / phys.robot.speed + phys.robot.exchange_time


def _taker(w: World, phys: PhysicsParams, pid: int, sent: dict[int, int], idle: frozenset[int]
           ) -> RobotRT | None:
    """cea15 F9 (h10): 配車の後の取り替えで、人 pid を取るロボット（いなければ None）。sent は、この tick の配車が
    当てる見込みの {ロボット: 人}（pid と、先に満杯になった人の分）、idle は、当てられるのに当てる相手のいない
    ロボット（前の相手の控えが残っていても、配車と同じに、相手のいない台として見る）。見る間だけ当てた事にして、
    元へ戻す。"""
    kept = {rid: (w.robots[rid].serving, w.robots[rid].phase, w.robots[rid].goal) for rid in sent}
    try:
        for rid, q in sent.items():
            w.robots[rid].serving, w.robots[rid].phase, w.robots[rid].goal = q, R.TO_PICKUP, None
        swaps = traffic.hand_over(w, getattr(phys.robot, "bin_capacity", 1),
                                  phys.robot.pickup_radius, idle)
    finally:
        for rid, was in kept.items():
            w.robots[rid].serving, w.robots[rid].phase, w.robots[rid].goal = was
    return next((w.robots[rid] for rid, to in swaps if to == pid), None)


def _follow(w: World, phys: PhysicsParams, pid: int, view: View | None
            ) -> tuple[float, dict[int, int]]:
    """_rollout_service_time の 1〜5。返すのは (交換が終わるまでの秒, この tick に当てられるロボットを当てた
    {ロボット: 人})。後で空くロボットが来る人は、入らない。"""
    s = phys.robot.speed
    exch = phys.robot.exchange_time
    kappa = getattr(phys.robot, "bin_capacity", 1)
    unld = _unload_s(phys, None, kappa)                 # cea02 (E): 満載の荷台を降ろす時間
    depot = w.field.depot

    def d(a: Coordinate, b: Coordinate) -> float:
        return geometry.field_distance(a, b, w.field.H, w.vehicle_pitch)   # 改訂 2: 乗り物の道

    got = view if view is not None else _default_view(w, kappa)
    free, fill = got[0], got[1]
    after = got[2] if len(got) > 2 else {}              # cea15 F19: 配車の見え方の 3 つめ（2 台めを出す時だけ）
    now = [_Slot(remote.ready_in(w, w.robots[rid], phys), w.robots[rid].pos, w.robots[rid].bin_count, rid)   # cea16-2
           for rid in free]
    later = [_committed_slot(w, phys, r, fill, d, after) for rid, r in enumerate(w.robots) if rid not in free]   # cea15 F19: after
    served = _served(w)
    sent: dict[int, int] = {}
    mode = full_order_mode(phys)
    if mode in ("nearest", "wait_aware"):               # cea15 F14: 配車と同じ比べ方で、組を 1 つずつ決めてたどる
        weight = phys.dispatch.wait_aware_dwell_weight if mode == "wait_aware" else 0.0
        todo = [q.pid for q in w.requests if q.pid not in served]   # ロボットが向かっていない満杯の人（満杯になった順）
        if pid not in todo:
            todo.append(pid)

        def cost(sl: _Slot, i: int) -> float:           # 走る秒 − 重み × その箱で待った秒（近い順は重み 0）
            return d(sl.pos, w.pickers[i].pos) / s - weight * w.pickers[i].cur_wait_s

        while todo:
            if now:                                     # 当てられるロボットが残っている: 組で比べる
                k, j = best_pair(len(todo), len(now), lambda k, j: cost(now[j], todo[k]))
                sl = now.pop(j)
            elif later:                                 # いちばん早く動けるようになるロボットが、残った人から選ぶ
                sl = later.pop(min(range(len(later)), key=lambda j: later[j].t))
                k = min(range(len(todo)), key=lambda k: cost(sl, todo[k]))
            else:
                return math.inf, sent  # ロボットが 1 台も無い
            i = todo.pop(k)
            if sl.rid is not None:
                sent[sl.rid] = i
            done = sl.t + d(sl.pos, w.pickers[i].pos) / s + exch
            if i == pid:
                return done, sent  # 自分の箱の交換が終わる
            later.append(_unload_if_full(_Slot(done, w.pickers[i].pos, sl.bin_count + 1), depot, kappa, s, unld, d))
        raise AssertionError("到達しない")
    ahead: list[tuple[int, Coordinate]] = []                        # 自分より先に満杯になり、ロボットが向かっていない箱
    for q in w.requests:
        if q.pid == pid:
            break                                       # 自分より後の箱は数えない
        if q.pid not in served:
            ahead.append((q.pid, q.pos))
    for k, (i, pos) in enumerate([*ahead, (pid, w.pickers[pid].pos)]):
        if now:                                         # 3. 配車と同じ: 当てられるうち、いちばん近い（同じなら番号の小さい方）
            sl = now.pop(min(range(len(now)), key=lambda j: d(now[j].pos, pos)))
        elif later:                                     # 4. いちばん早く動けるようになるロボット
            sl = later.pop(min(range(len(later)), key=lambda j: later[j].t))
        else:
            return math.inf, sent  # ロボットが 1 台も無い
        if sl.rid is not None:
            sent[sl.rid] = i
        done = sl.t + d(sl.pos, pos) / s + exch
        if k == len(ahead):
            return done, sent  # 自分の箱の交換が終わる
        later.append(_unload_if_full(_Slot(done, pos, sl.bin_count + 1), depot, kappa, s, unld, d))
    raise AssertionError("到達しない")


def _legacy_service_time(w: World, phys: PhysicsParams, pid: int) -> float:
    """従来式（会議版）: 先行要求を自分の片道距離の往復で代表させる近似（byte 一致の基準・既定）。

    ⚠ 近似（DES と同様・既知の限界）: ahead は wait_aware の優先順を反映しない／tcycle は概算往復／
    空いたロボが必ず本人へ来る前提＝楽観。
    """
    p = w.pickers[pid]
    s = phys.robot.speed
    one_way = geometry.field_distance(
        p.pos, w.field.depot, w.field.H, w.vehicle_pitch
    ) / s
    # 1 ロボの概算往復
    tcycle = 2.0 * one_way + phys.robot.exchange_time + phys.robot.unload_time
    served = _served(w)
    # 自分より前の未担当
    ahead = sum(1 for q in w.requests if q.pid != pid and q.pid not in served)
    avail = [_robot_free_in(w, phys, r) for r in w.robots]
    heapq.heapify(avail)
    for _ in range(ahead):                              # 前の要求を最早ロボから捌く（使うたび +tcycle）
        heapq.heappush(avail, heapq.heappop(avail) + tcycle)
    return heapq.heappop(avail) + one_way + phys.robot.exchange_time


def full_order_mode(phys: PhysicsParams) -> str:
    """満杯の人（置き運用では畝の箱）を当てる順（cea02 (D)・cea15 F14）。dispatch.full_order が単一の出所。

    pid（既定。会議版と 01）| fifo（満杯になった順）| nearest（近い順）| wait_aware（待ちを見た順）。
    dispatch を持たない物理（旧テスト）は pid。配車（policy）と先読みの見積りが、同じ関数で読む。
    """
    return getattr(getattr(phys, "dispatch", None), "full_order", "pid")


def best_pair(n_items: int, n_bots: int, cost) -> tuple[int, int]:
    """（相手 k, ロボット j）の組のうち、cost(k, j) がいちばん小さい組（cea15 F14 の (o4)）。

    同じ値なら、k の小さい組（相手は、満杯になった順・置かれた順に並べて渡す）、次に j の小さい組。
    """
    return min(((k, j) for k in range(n_items) for j in range(n_bots)), key=lambda kj: cost(*kj))


def _gate_mode(phys: PhysicsParams) -> str:
    """見積りの方式。phys.dispatch.gate_estimate が単一の出所（legacy＝従来式・既定／rollout＝先読み・cea02）。
    SimpleNamespace の旧テストは dispatch を持たないので legacy に落とす。"""
    return getattr(getattr(phys, "dispatch", None), "gate_estimate", "legacy")


def robot_service_time(w: World, phys: PhysicsParams, pid: int, view: View | None = None) -> float:
    """ロボに任せて収穫再開できるまでの非生産時間 [s]（混雑＝行列を織り込む）。

    view は先読み（rollout）だけが使う、この tick の配車の見え方（無ければ _default_view）。
    """
    if _gate_mode(phys) == "rollout":
        return _rollout_service_time(w, phys, pid, view)
    return _legacy_service_time(w, phys, pid)


def self_carry_beats_robot(w: World, phys: PhysicsParams, pid: int, view: View | None = None) -> bool:
    """自分で運ぶ方がロボ利用より作業者の非生産時間が短いか（混雑も織り込む）。"""
    # cea21: 渡す場所でロボットに渡した後は、元の場所へ歩いて戻る。その秒を、ロボットに任せる側に足す（無ければ 0）
    return self_carry_time(w, phys, pid) < robot_service_time(w, phys, pid, view) + agents.step_back_s(w, pid, phys)


def _shut_robot_s(w: World, phys: PhysicsParams, pid: int, hand: Coordinate,
                  view: View | None) -> float:
    """入れない区間で箱ができた人 pid が、渡す場所 hand でロボットに渡して、収穫を再開するまでの秒（cea15 F24）。

    = max(箱を持って hand まで歩く秒, ロボットが hand に来るまでの秒) ＋ 交換 ＋ 元の場所へ戻る秒（戻らない人は 0）。
    ロボットが来るまでの秒は、この人が hand で待っているとした時の見積り（robot_service_time − 交換）。見積りの間だけ
    位置を替え、元へ戻す。
    """
    p = w.pickers[pid]
    here = p.pos
    m = geometry.field_distance(here, hand, w.field.H, w.lane_pitch)
    exch = phys.robot.exchange_time
    try:
        p.pos = hand
        come = robot_service_time(w, phys, pid, view) - exch
    finally:
        p.pos = here
    back = 0.0 if agents._stays_at_depot(w, pid, phys) else m / phys.picker.walk_speed_mean
    return max(m / carry_speed(phys), come) + exch + back


def _decide_shut(w: World, phys: PhysicsParams, view=None) -> None:
    """入れない区間で箱ができた人（PickerRT.undecided）の運び方を、歩き出す前に決める（cea15 F24。1 回に 2 箱持つ時）。

    満杯になった順（この tick の待ちの長い順。同じなら番号順）に見る。自分で運ぶ方が早ければ、段差へ行かず、手元に置いて
    次の箱を摘むか、そのまま拠点へ運ぶ（agents.self_carry）。遅ければ、段差へ運ぶ（agents.start_step_out）。もう台が
    担当している人は、比べずに段差へ運ぶ（渡す場所で待つ人と同じ。apply_reject_gate の served）。
    誰か 1 人を決めるたびに、配車の見え方を取り直す。
    """
    served = _served(w)
    rollout = _gate_mode(phys) == "rollout"
    todo = [i for i, p in enumerate(w.pickers) if p.undecided]
    for pid in sorted(todo, key=lambda i: (-w.pickers[i].wait_tick_s, i)):
        hand = predict.hand_for(w, pid, w.pickers[pid].pos)
        if pid not in served:
            seen = view() if rollout and view is not None else None
            if self_carry_time(w, phys, pid) < _shut_robot_s(w, phys, pid, hand, seen):
                agents.self_carry(w, pid, phys)
                continue
        agents.start_step_out(w, pid, hand)


def apply_reject_gate(w: World, phys: PhysicsParams, view=None) -> None:
    """満杯 picker のうち『自分で運ぶ方が速い』箱を自己運搬へ回す（残りはロボ配車に委ねる）。

    状態を変える唯一の作用（agents.self_carry。cea15 F18: 2 箱持つ人は、手元に置いて次の箱を摘む）。判定は self_carry_beats_robot（純）。
    WaitAwareReject と OracleReject が共有する reject 前パスの単一ソース。
    served を先に固定し、まだどのロボも担当していない満杯箱だけを対象にする（二重手配を避ける）。
    cea02 (C): 先読み（rollout）では、満杯になった順に判定する（先に満杯になった人が先に決める。後の人の
    見積りは、その結果を見て出す）。view は「この tick の配車の見え方」を返す関数（予測型の方式が渡す）。
    誰かが自分で運ぶと決めるたびに、取り直す。従来式（legacy・既定）は番号順のままで、view を呼ばない。
    cea15 F24: 入れない区間で箱ができて、運び方が決まっていない人は、その後に決める（_decide_shut）。
    """
    served = _served(w)
    rollout = _gate_mode(phys) == "rollout"
    order = [q.pid for q in w.requests] if rollout else range(len(w.pickers))
    seen: View | None = None
    for pid in order:
        p = w.pickers[pid]
        if p.phase is not P.WAITING or pid in served or p.undecided:   # cea15 F24: undecided は下で決める
            continue
        if rollout and view is not None and seen is None:
            seen = view()
        if self_carry_beats_robot(w, phys, pid, seen):
            agents.self_carry(w, pid, phys)             # cea15 F18: 拠点へ歩き出すか、手元に置いて次の箱を摘む
            seen = None                                 # 配車の見え方が変わる
    if w.shut_first:                                    # cea15 F24
        _decide_shut(w, phys, view)
