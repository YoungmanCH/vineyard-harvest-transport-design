"""ピッカー/ロボの per-tick 遷移（tick 版「mechanics」）。pid/rid で 1 体ずつ状態を進める。

engine から呼ばれ、kinematics（前進・収穫率）を使う。満杯は world.requests に積み、配車は policy が担う。
cea09: 追従（1 人に 1 台が付く）の、荷台に載せる start_load と、付いて動く _escort を足した。
改訂 2（2026-12-18）: 1 tick の dt を予算として持ち、相の動作を移りながら使い切る（端数を捨てない）。
cea10: 拠点を動かす世界では、押す人の動き（相 DEPOT_PUSH）を depot.push_act に任せ、拠点に着いた主体は、
拠点が閉じていれば開くまで待つ（depot.wait_s）。
cea15 F9: 混雑の世界（World.traffic がある）では、人を動かす前に、止まるかを混雑の本体（sim_rt.traffic）に聞き、
乗り物の移動を、混雑の本体の進む関数に任せる（_step_to・_run_to）。混雑なしの世界は、土台の関数をそのまま呼ぶ。
cea12: 手伝いあり（picker.help.enabled）では、単位を摘み終えて空いた単位も無い人が、まだ摘んでいる人の残りを
手伝う（_claim_or_finish が helping.try_help を呼ぶ）。
cea18: 手押し運搬車の世界（World.carts がある）では、組の人の、摘む・待つ・拠点との往復を handcart.act に任せる。
cea21: ロボットが入れない区間で箱ができた人は、箱を持って渡す場所まで歩き（相 STEP_OUT）、そこで運搬を頼む。
箱を手放した後、元の場所へ戻る（相 STEP_BACK）。通れない所の無い世界では、どちらの相にも入らない。
cea15 F27: 担当を固定した世界も、手伝いありなら、この先に摘む物を、手伝う相手まで見る（_sees_ahead）。区域固定は、手伝いありなら、
自分の区域を終えた後に、ほかの区域の空いた単位を取り、無ければ手伝う（_claim_unit）。拠点を動かしに行った人の所へは、
ロボットは、呼ばれた時の場所（stay_pos）へ行く。
"""
from __future__ import annotations

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import depot                                         # cea10: 拠点を動かす
from . import handcart                                      # cea18: 手押し運搬車
from . import haul                                          # cea14: 人が運転する乗り物
from . import helping                                       # cea12: 終盤の手伝い
from . import kinematics as kin
from . import predict                                       # cea21: 渡す場所（見込みと同じ関数）
from . import remote                                        # cea16-2: 遠隔操作（1 人 2 台）
from . import traffic                                       # cea15 F9: すれ違いと混雑
from .kinematics import EPS
from .state import P, PickerRT, R, Request, RobotRT, World   # 改訂 2: PickerRT・RobotRT
from .state import GroundCrate                               # cea07: 畝に置かれた箱

# 満杯トレイの受け渡し中は休憩に入らない（渡し切って手ぶらになってから休む・doc06/02 §12）。WAITING=ロボ回収待ち。
#   cea10: 拠点を動かしている間（DEPOT_PUSH）も休憩に入らない（動かし終えて元の場所に戻ってから休む）。
#   cea21: 箱を渡す場所へ運んでいる間・そこから戻る間（STEP_OUT・STEP_BACK）も休憩に入らない（元の場所に戻ってから休む）。
_DEFER_BREAK = (P.SELF_TO_DEPOT, P.SELF_RETURN, P.EXCHANGING, P.WAITING, P.DEPOT_PUSH, P.STEP_OUT, P.STEP_BACK)

_MAX_ACTS = 1000   # 改訂 2: 1 tick の中で動作を続ける回数の上限（無限ループの番人。普通は 1〜3 回）


def step_picker(w: World, pid: int, phys: PhysicsParams, t: float, dt: float) -> None:
    # ※保存則の前提: engine は毎 tick・全 picker（DONE 含む）に本関数を呼ぶ。
    p = w.pickers[pid]
    p.wait_tick_s = 0.0                           # 改訂 2: この tick に計上した待ち（休憩の tick も 0 から）
    b = getattr(phys, "breaks", None)
    # 固定休憩（doc06/02 §12・work-based deferred）: 純作業 work_block 秒で休憩満了。ただし満杯トレイの受け渡し中
    #   (SELF_*/EXCHANGING/WAITING=ロボ回収待ち)は休憩に入らず完遂＝手ぶら(PICKING/MOVING)になってから休む。
    #   休憩中は純粋 rest（何も進めず BREAK に計上）。DONE は作業に数えず休まない。ロボは休憩概念なし（engine 参照）。
    if p.rest_remaining_s > 0.0:
        p.phase_s[P.BREAK] += dt                  # 休憩中: 純粋 rest
        p.rest_remaining_s -= dt
        return
    if b is not None and b.enabled and p.work_since_break_s >= b.work_block \
       and p.phase not in _DEFER_BREAK and p.phase is not P.DONE \
       and not (p.phase is P.PICKING and p.crate_kg >= w.box_kg - EPS):   # cea15 F17: 載せている途中は休まない
        p.rest_remaining_s = b.break_dur - dt     # 満了かつ手ぶら → 休憩開始（この tick も rest）
        p.work_since_break_s = 0.0
        p.phase_s[P.BREAK] += dt
        return
    if p.undecided:                               # cea15 F24: 前の tick の配車が、運び方を決めていない（使えない配車）
        raise RuntimeError(f"作業者 {pid} の、入れない区間でできた箱の運び方が、決まっていない")
    if p.phase is not P.DONE:
        p.work_since_break_s += dt                # この tick は作業（DONE は数えない）
    if w.traffic is not None and traffic.hold(w, pid, dt):
        return                                    # cea15 F9 (h3)(p2): よけて手を止めている（秒は traffic が数える）
    # 改訂 2: この tick の dt（＋前の tick の持ち越し credit_s）を、相を移りながら使い切る。各相には、その相で
    #   実際に使った秒を計上する（Σphase_s = makespan は保たれる）。房を摘み終えた残りで次の房へ歩き、着いた
    #   残りで摘み始める。従来は 1 tick に 1 つの相だけを進め、相が変わった tick の残りを捨てていた。
    budget = dt + p.credit_s
    p.credit_s = 0.0
    for _ in range(_MAX_ACTS):
        phase = p.phase
        if w.traffic is not None and traffic.blocked(w, pid, phys, budget):
            return                                # cea15 F9 (p1)(p4)(p5): 乗り物のために動けない（秒は traffic が数える）
        used = _act(w, pid, phys, budget)
        budget -= used
        if budget <= EPS:                         # 使い切った（丸めの残り < 1e-9 s も同じ相へ＝Σphase_s を保つ）
            p.phase_s[phase] += used + budget
            return
        p.phase_s[phase] += used
    raise RuntimeError(f"作業者 {pid} が 1 tick に {_MAX_ACTS} 回を超えて相を移った")


def _act(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """今の相の動作を最大 budget 秒進め、使った秒を返す（改訂 2。元は step_picker の相の分岐）。

    相が変われば、呼び手（step_picker）が残りの秒で次の相を続ける。待ち（WAITING）と遊休（DONE）は残りを
    すべて使う（他の主体が解くまで動けない）。
    """
    p = w.pickers[pid]
    if w.carts and p.phase in handcart.PHASES:   # cea18: 手押し運搬車の組の人（歩く・終わるは、下の従来の動き）
        return handcart.act(w, pid, phys, budget)
    if w.carts and w.traffic is not None and p.phase is P.MOVING and p.i < len(p.seq):
        return handcart.move(w, pid, phys, budget)   # cea15 F26-1: 混雑の世界で、次の房へ歩く
    if w.haul is not None and (pid in w.haul.via or p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN)):
        return haul.act(w, pid, phys, budget)    # cea14: 乗り物・置き場へ運ぶ、戻る、止まった乗り物を回る
    if p.phase is P.PICKING:
        return _pick(w, pid, phys, budget)
    if p.phase is P.MOVING:
        if p.i >= len(p.seq):                    # 担当果房なし/尽き → 完了
            # cea15 F27: 初めに単位を取れなかった人は、手伝いありなら、初めの tick に手伝う相手を探す（_pick → _claim_or_finish）
            p.phase = P.PICKING if helping.may_help(w, pid, phys) else P.DONE
            return 0.0
        return _move(w, pid, phys, budget)
    if p.phase is P.WAITING:
        p.cur_wait_s += budget                   # この待ちイベントの長さ（解除時に waits へ確定）
        p.wait_tick_s += budget                  # この tick の待ち（解く側が refund_wait で外せる上限）
        return budget
    if p.phase is P.EXCHANGING:                  # 交換ハンドシェイク中（作業者拘束・Peng e_i・doc05）
        used = min(p.busy_s, budget)
        p.busy_s -= used
        if p.busy_s <= EPS:                      # 交換を終えた時刻から摘む（従来は次の tick を切り替えに使った）
            p.busy_s, p.hand = 0.0, None
            if p.home is not None:               # cea21: 渡す場所で箱を手放した。元の場所へ戻ってから摘む
                p.phase = P.STEP_BACK
                return used
            p.phase = P.PICKING                  # 交換完了→収穫再開（_pick が続き/次果房/完了を解決）
            p.resumed += 1                       # 箱を手放して収穫に戻った（箱ごとの記録が閉じる）
        return used
    if p.phase is P.SELF_TO_DEPOT:               # 自己運搬往路
        return _self_to_depot(w, pid, phys, budget)
    if p.phase is P.SELF_RETURN:                 # 自己運搬復路
        return _self_return(w, pid, phys, budget)
    if p.phase is P.DEPOT_PUSH:                  # cea10: 拠点まで歩く・そばで待つ・押す・元の場所へ戻る
        used = depot.push_act(w, pid, phys, budget)
        if w.carts and p.phase is not P.DEPOT_PUSH:
            handcart.rejoin(w, pid)              # cea15 F27: 元の場所へ戻った。運搬車が往復中なら待つ
        return used
    if p.phase is P.STEP_OUT:                    # cea21: 箱を持って、渡す場所へ歩く
        return _step_out(w, pid, phys, budget)
    if p.phase is P.STEP_BACK:                   # cea21: 渡す場所から、元の場所へ空身で戻る
        return _step_back(w, pid, phys, budget)
    return budget                                # DONE: 遊休


def refund_wait(p: PickerRT, limit_s: float) -> None:
    """この tick に計上した待ちのうち、待ちが解けた後の分（limit_s まで）を外し、次の tick に持ち越す（改訂 2）。

    作業者の step は tick の頭で走り、ロボットの到着や配車の判断はその後に来る。解けた時刻から tick の終わり
    までを待ちから外し（phase_s[WAITING]・cur_wait_s から引く）、credit_s に足す。次の tick はその分だけ
    長く動く。
    """
    x = min(max(limit_s, 0.0), p.wait_tick_s)
    if x <= 0.0:
        return
    p.phase_s[P.WAITING] -= x
    p.cur_wait_s -= x
    p.wait_tick_s -= x
    p.credit_s += x


def _refund_new_wait(p: PickerRT) -> None:
    """配車が満杯と同じ tick に待ちを解いたとき、その待ちをすべて外す（改訂 2）。

    満杯になった時刻に判断したとみなす（自分で運ぶ）。前の tick から待っていた人をこの tick に解いたときは、
    配車の時刻（tick の終わり）に解いたとみなし、外さない。
    """
    if p.cur_wait_s <= p.wait_tick_s + EPS:
        refund_wait(p, p.wait_tick_s)


def _sees_ahead(w: World, phys: PhysicsParams) -> bool:
    """今の列を終えた後に、次の仕事（空いた単位か、手伝う相手）を探す世界か（cea15 F27）。収穫単位を持つ世界と、手伝いありの
    世界。どちらでもない世界（担当の固定で、手伝いなし）は、自分の列だけを見る従来の式のまま。"""
    return w.board is not None or helping.enabled(phys)


def _unit_left(w: World, pid: int, phys: PhysicsParams) -> bool:
    """この作業者がこの後に取れる、空いた単位があるか（cea15 F27。取り方は _claim_unit と同じ）: 自分の組の単位。区域固定で
    手伝いに移れる人は、ほかの組の単位も。"""
    if w.board is None:
        return False
    group = w.group_of(pid)
    return w.board.any_free(group) or (group is not None and helping.may_help(w, pid, phys) and w.board.any_free())


def _row_done(w: World, pid: int, phys: PhysicsParams) -> bool:
    """今の列にこの先の房が無く、空いた単位も無いか（cea15 F17。手伝う相手は見ない）。次の仕事を探さない世界は偽。"""
    p = w.pickers[pid]
    return _sees_ahead(w, phys) and p.i + 1 >= len(p.seq) and not _unit_left(w, pid, phys)


def last_bunch(w: World, pid: int, phys: PhysicsParams) -> bool:
    """今の房の後に、この作業者が摘む物が無いか（cea15 F17）。次の仕事を探さない世界（_sees_ahead）は偽。状態は変えない。

    今の列にこの先の房が無く、空いた単位が無く（区域固定なら _unit_left）、手伝う相手もいない。今の房を
    摘み終えた後に _pick と _claim_or_finish が通る分かれ道（次の房・空いた単位・手伝い）と、同じ順・同じ条件。
    箱が満杯になった時、_pick は今の房の番号 p.i をまだ進めていないので、この先の房は p.i + 1 から数える。
    """
    p = w.pickers[pid]
    if not _row_done(w, pid, phys):
        return False
    helps = helping.may_help(w, pid, phys)
    return not (helps and helping.plan_help(w, pid, phys, p.pos) is not None)   # 場所を渡す: 組の相手を外さない


def nothing_left(w: World, pid: int, phys: PhysicsParams) -> bool:
    """この作業者に摘む物がもう無いか（改訂 2。cea15 F17 で、収穫単位を持つ世界の判定を変えた）。

    自分で運ぶ見積り（transport_choice._final_box）が使う。拠点に着いた後の動きは _stays_at_depot。
    収穫単位を持つ世界: 今の房の残りが 0 で、今の房の後に摘む物が無い（last_bunch）。満杯と最後の房の終わりが
    重なった時（最後の房の残りを載せた箱を含む）も真になる。
    収穫単位を持たず、手伝いも無い世界: 従来の式のまま（今の房の残りと、今の房からこの先の房の質量の合計が 0）。
    """
    p = w.pickers[pid]
    if not _sees_ahead(w, phys):
        return p.pick_left + sum(b.mass for b in p.seq[p.i:]) <= EPS
    return p.pick_left <= EPS and last_bunch(w, pid, phys)


def carry_cap(phys: PhysicsParams) -> int:
    """自分で運ぶ時に 1 回に持つ箱の数（cea15 F18。picker.self_carry_crates）。持たない物理（テストの SimpleNamespace）は 1。"""
    return getattr(phys.picker, "self_carry_crates", 1)


def holds_next(w: World, pid: int, phys: PhysicsParams) -> bool:
    """自分で運ぶと決めた満杯の箱を、運ばずに手元に置いて、次の箱を摘むか（cea15 F18）。状態は変えない。

    持つ数に空きがあり（手元の満杯の箱 + 今の箱 < 持つ数）、摘む物がまだある（nothing_left が偽）時に真。
    持つ数が 1 なら、nothing_left を呼ばずに偽を返す。動き（self_carry）と見積り（transport_choice.self_carry_time）が、
    同じこの関数で決める。
    """
    p = w.pickers[pid]
    return p.held_n + 1 < carry_cap(phys) and not nothing_left(w, pid, phys)


def check_carry(w: World, phys: PhysicsParams) -> None:
    """2 箱運びで使える世界か（cea15 F18。runner が、世界を組んだ後に呼ぶ）。持つ数が 1 なら何も見ない。"""
    if carry_cap(phys) <= 1:
        return
    if w.carts:
        raise ValueError("2 箱運び（picker.self_carry_crates = 2）と、手押し運搬車（picker.handcart）は、一緒に使えない（運搬車の組は箱を自分で運ばない）")


def _stays_at_depot(w: World, pid: int, phys: PhysicsParams) -> bool:
    """箱を拠点に降ろした後、畝へ戻らないか（改訂 2 ③。cea15 F17）。

    収穫単位を持つ世界: 今の房の残りが 0 で、今の列にこの先の房が無く、空いた単位も無い。手伝う相手は見ない
    （摘む物の無い畝へは戻らない。降ろした後に、_pick と _claim_or_finish が、拠点から手伝う相手を探す）。
    収穫単位を持たず、手伝いも無い世界: nothing_left のまま。
    """
    p = w.pickers[pid]
    if not _sees_ahead(w, phys):
        return nothing_left(w, pid, phys)
    return p.pick_left <= EPS and _row_done(w, pid, phys)


def help_detour_m(w: World, pid: int, phys: PhysicsParams) -> float | None:
    """箱を拠点へ運んでから手伝い先へ歩く時の、遠回りの距離 [m]（cea15 F17。自分で運ぶ見積りが使う）。無ければ None。

    当てはまるのは、畝へ戻らず（_stays_at_depot と同じ条件）、手伝う相手がいる時。
    値は「拠点 → 手伝い先」−「今の場所 → 手伝い先」（負にもなる）。手伝い先は、相手の列の末尾の房（helping.try_help が
    歩き出す先）。相手は、今の場所から選ぶ（拠点に着いた時に選び直すので、違う相手になることがある）。
    """
    p = w.pickers[pid]
    if p.pick_left > EPS or not _row_done(w, pid, phys):
        return None
    if not helping.may_help(w, pid, phys):
        return None
    got = helping.plan_help(w, pid, phys, p.pos)
    if got is None:
        return None
    b = w.pickers[got[0]].seq[-1]
    there = (b.x, b.y)
    return (geometry.field_distance(w.field.depot, there, w.field.H, w.lane_pitch)
            - geometry.field_distance(p.pos, there, w.field.H, w.lane_pitch))


def more_to_pick(w: World, pid: int, phys: PhysicsParams | None = None) -> bool:
    """箱を手放した後に、この作業者が摘む物がまだあるか（cea09。追従の配車が箱を荷台に載せた時に使う）。

    今の房の残り、今の単位のこの先の房、台帳の空いている単位（区域固定なら自分の組の単位）のどれかがあれば真。
    箱が満杯になった時、_pick は今の房の番号 p.i をまだ進めていない（次の呼び出しで進める）。だから、今の房は残り
    pick_left で見て、この先の房は p.i + 1 から数える。
    cea15 F23 (c5): phys を渡すと、手伝う相手がいる時も真（手伝いなしの世界と、最後の箱を出した人は、見ない）。
    cea15 F27: 担当を固定した世界でも同じ。区域固定では、ほかの組の空いた単位も見る（_unit_left）。
    """
    p = w.pickers[pid]
    if p.pick_left > EPS or p.i + 1 < len(p.seq):
        return True
    if w.board is not None and w.board.any_free(w.group_of(pid)):
        return True
    return (phys is not None and helping.may_help(w, pid, phys)                     # cea15 F23 (c5): 手伝う相手がいる
            and (_unit_left(w, pid, phys) or helping.plan_help(w, pid, phys, p.pos) is not None))


def _move(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """次の果房へ歩く。到達で PICKING（その果房の質量を pick_left に）。改訂 2: 使った秒を返す（着いた残りで摘む）。"""
    p = w.pickers[pid]
    b = p.seq[p.i]
    old = p.pos
    p.pos, arrived, used = kin.move_for(
        p.pos,
        (b.x, b.y),
        w.field.H,
        phys.picker.walk_speed_mean,
        budget, w.lane_pitch
    )
    p.travel_m += geometry.field_distance(
        old,
        p.pos,
        w.field.H,
        w.lane_pitch
    )
    if arrived:
        p.phase, p.pick_left = P.PICKING, b.mass
    return used


def _note_full(w: World) -> None:
    """箱が満杯になった（または最後の端数の箱を出した）時に、拠点に着いていない満杯の箱を 1 つ数える（cea15 記録）。

    減らすのは、拠点に着いた時（ロボットが降ろし始める _deliver、自分で運んで着く _self_to_depot）。動きは読まない。
    """
    w.full_out += 1
    if w.full_out > w.full_out_peak:
        w.full_out_peak = w.full_out


def _ask(w: World, pid: int) -> None:
    """箱ができた（満杯、または最後の端数）時に、運搬を頼む（cea21 で、3 か所の同じ 2 行を 1 つにまとめた）。

    ロボットが今いる場所へ来られるなら、従来どおり、要求を出して待つ。来られない（垣根で、同じ畝間の 2 つの
    「ロボットだけ通れない所」に挟まれた区間にいる）なら、元の場所（p.home）と渡す場所（p.hand）を書いて、箱を持って
    渡す場所へ歩き出す。要求は、渡す場所に着いた時に出す（_step_out）。渡す場所は predict.hand_for（配車の見込みと
    同じ関数。自分を担当するロボットが向かっている側）。通れない所の無い世界では、いつも前の道を通る。
    cea15 F24: World.shut_first の世界では、歩き出さずに印（undecided）を付ける。同じ tick の配車が、段差へ運ぶ
    （start_step_out）か、自分で運ぶ・手元に置く（self_carry）かを決める。要求は、まだ出さない。
    """
    p = w.pickers[pid]
    if geometry.reachable(p.pos, w.field.H, w.vehicle_pitch):
        w.requests.append(Request(pid, p.pos))
        p.phase = P.WAITING
        return
    if w.shut_first:                             # cea15 F24
        p.phase, p.undecided = P.WAITING, True
        return
    p.home, p.hand, p.phase = p.pos, predict.hand_for(w, pid, p.pos), P.STEP_OUT


def start_step_out(w: World, pid: int, hand: Coordinate) -> None:
    """配車が呼ぶトリガ（cea15 F24）: 入れない区間で箱ができた人（undecided）が、箱を持って、渡す場所 hand へ歩き出す。

    箱ができた時刻に歩き出したとみなす（この tick の待ちは外して、次の tick に持ち越す）。その後は、配車が決めない
    世界（_ask）と同じ: 着いた時に、_step_out が運搬を頼む。
    """
    p = w.pickers[pid]
    _refund_new_wait(p)
    p.undecided = False
    p.home, p.hand, p.phase = p.pos, hand, P.STEP_OUT


def _resume(w: World, pid: int, phys: PhysicsParams) -> None:
    """箱を手放して（または手元に置いて）、収穫に戻る（cea15 F24 で、4 か所の同じ終わりを 1 つにまとめた）。

    渡す場所にいる人（元の場所 p.home を持つ人）は、空身で元の場所へ戻ってから摘む（STEP_BACK。resumed は、着いた時に
    _step_back が数える）。摘む物の無い畝へは戻らない（_pickup と同じ判定 _stays_at_depot）。ほかの人は、その場で摘む。
    """
    p = w.pickers[pid]
    p.hand = None
    if p.home is not None and _stays_at_depot(w, pid, phys):
        p.home = None
    if p.home is not None:
        p.phase = P.STEP_BACK
        return
    p.phase = P.PICKING                          # _pick が、続き／次の房／次の単位／完了を解決する
    p.resumed += 1                               # 箱を手放して収穫に戻った（箱ごとの記録が閉じる）


def _step_out(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """箱を持って、渡す場所（p.hand）へ歩く（cea21）。着いたら、そこで要求を出して待つ。使った秒を返す。

    速さは、箱を持って歩く速さ（自分で拠点へ運ぶ行きと同じ kin.carry_speed）。着いた後は従来の待ちと同じで、
    ロボットが来て交換するか、配車（History-gate）が自分で運ぶに切り替える。
    """
    p = w.pickers[pid]
    old = p.pos
    p.pos, arrived, used = kin.move_for(p.pos, p.hand, w.field.H, kin.carry_speed(phys), budget, w.lane_pitch)
    moved = geometry.field_distance(old, p.pos, w.field.H, w.lane_pitch)
    p.travel_m += moved
    p.step_out_m += moved                        # 記録: 箱を持って渡す場所へ歩いた距離
    if arrived:
        p.n_step_out += 1                        # 記録: 渡す場所まで運んだ回数
        w.requests.append(Request(pid, p.pos))
        p.phase = P.WAITING
    return used


def _step_back(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """渡す場所で箱を手放した後、元の場所（p.home）へ空身で戻る（cea21）。着いたら収穫に戻る。使った秒を返す。"""
    p = w.pickers[pid]
    old = p.pos
    p.pos, arrived, used = kin.move_for(p.pos, p.home, w.field.H, phys.picker.walk_speed_mean, budget, w.lane_pitch)
    moved = geometry.field_distance(old, p.pos, w.field.H, w.lane_pitch)
    p.travel_m += moved
    p.step_back_m += moved                       # 記録: 渡す場所から空身で戻った距離
    if arrived:
        p.home, p.phase = None, P.PICKING        # _pick が、続き／次の房／次の単位を解決する（着いた残りで摘む）
        p.resumed += 1                           # 箱を手放して収穫に戻った（箱ごとの記録が閉じる）
    return used


def step_back_s(w: World, pid: int, phys: PhysicsParams) -> float:
    """渡す場所でロボットに箱を渡した後、元の場所へ歩いて戻る秒（cea21。自分で運ぶかの見積りが使う）。状態は変えない。

    渡す場所で待っていない人（p.home を持たない）と、渡した後に戻らない人（摘む物の無い畝へは戻らない。
    _pickup が元の場所を消すのと同じ判定 _stays_at_depot）は 0。
    """
    p = w.pickers[pid]
    if p.home is None or _stays_at_depot(w, pid, phys):
        return 0.0
    return geometry.field_distance(p.pos, p.home, w.field.H, w.lane_pitch) / phys.picker.walk_speed_mean


def _claim_unit(w: World, pid: int, phys: PhysicsParams):
    """今いる所からいちばん近い空いた単位を取る（近い端＋向き）。無ければ None。

    cea09: 区域固定なら、自分の組の単位だけ。cea15 F27: 手伝いに移れる人は、自分の組の単位が尽きたら、ほかの組の空いた単位の
    うち、いちばん近い物を取り、その組に移る。担当を固定した世界は、単位を持たないので None。
    """
    if w.board is None:
        return None
    p, group = w.pickers[pid], w.group_of(pid)
    got = w.board.claim_nearest(p.pos, w.field, w.lane_pitch, group)
    if got is not None or group is None or not helping.may_help(w, pid, phys):
        return got
    found = w.board.nearest(p.pos, w.field, w.lane_pitch)
    if found is None:
        return None
    w.join_group(pid, w.board.owner[found[0]])
    return w.board.claim_nearest(p.pos, w.field, w.lane_pitch, w.group_of(pid))


def _claim_or_finish(w: World, pid: int, phys: PhysicsParams) -> None:
    """[dynamic] 現単位を収穫し切ったら最寄りの空き単位へ。空きが無ければ最終部分箱を出して WAITING／空なら DONE。

    cea12: 手伝いありでは、空きが無い時に、まだ摘んでいる人の残りを手伝う（helping.try_help が列と相を書く。
    箱は持ち越し）。手伝う相手もいなければ、従来と同じ（端数の箱を出す／終わる）。端数の箱を出した人
    （last_box_out）は、箱を手放した後（ロボットに渡す・畝に置く・拠点へ自分で運ぶ）にもここを通るが、相手を
    探さずに終わる（仕様書 W-12）。終わった人（DONE）は、ここを通らない。
    cea15 F18: 手元に満杯の箱がある人は、運搬を頼まず、持っている物を全部持って拠点へ歩く（_carry_held）。
    cea15 F27: 担当を固定した世界は、手伝いありの時だけ、ここを通る（空いた単位は無い）。区域固定では、手伝う人は、相手の組に移る。
    """
    p = w.pickers[pid]
    claimed = (haul.claim(w, pid) if w.haul is not None   # cea14: 空いた単位のある、いちばん手前の畝群から
               else _claim_unit(w, pid, phys))             # 現在地から最寄りの空き畝/面
    if claimed is not None:
        unit, reverse = claimed
        seq = tuple(reversed(unit.bunches)) if reverse else unit.bunches   # 遠端入場は逆向き収穫（蛇行＝戻り歩行を避ける）
        p.seq, p.i, p.phase = seq, 0, P.MOVING                   # 次の畝/面へ歩く（クレートは持ち越し）
    elif helping.may_help(w, pid, phys) and helping.try_help(w, pid, phys):   # cea12: 空き無し＝まだ摘んでいる人を手伝う
        if w.haul is not None:                                   # cea15 F23 (c6): 相手の畝群の人として数える
            w.haul.cur[pid] = w.haul.cur[w.help_partner[pid]]
        if w.groups:                                             # cea15 F27: 区域固定。相手の組のロボットが、箱を受け取る
            w.join_group(pid, w.groups[w.help_partner[pid]])
        return
    elif p.held_n > 0:                                           # cea15 F18: 手元に満杯の箱がある。頼まずに、全部を運ぶ
        p.last_box_out = True                                    # 最後の箱を出した。降ろした後は、相手を探さずに終わる（W-12）
        _carry_held(w, pid)
    elif p.crate_kg > EPS:
        _ask(w, pid)                                             # 空き無し＝最後の部分箱を運搬要求（cea21: 入れない区間なら、先に渡す場所へ運ぶ）
        p.last_box_out = True                                    # cea12: 最後の箱を出した。手放した後は、相手を探さずに終わる（W-12）
        p.end_wait_ids.append(len(p.waits))                      # cea15 F16 記録: この箱の待ちは、次に waits へ積まれる 1 件
        _note_full(w)                            # cea15 記録: 拠点に着いていない満杯の箱を 1 つ数える
    else:
        p.phase = P.DONE                                         # 空き無し＆手持ち無し＝完了


def _pick(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """現果房を pick_rate で摘む。満杯/最終部分箱で運搬要求＆待ち。摘み切れば次果房へ。

    改訂 2: 最大 budget 秒摘み、使った秒を返す。房を摘み終えた（または箱が満杯になった）残りは、呼び手が
    次の動作（次の房へ歩く・待つ）に回す。摘み終えた房の切り替えは 0 秒で、従来のように 1 tick を使わない。
    cea15 F17: 箱が満杯になった時、今の房の後に摘む物が無ければ（last_bunch）、箱を替えずに、今の房の残りを
    同じ箱に載せる（現場は房を切り分けない）。載せ終えた時に、運搬を頼んで待つ。載せている間は、箱の中身が
    容量以上で、相は PICKING のまま（この形になるのは、載せている間だけ）。fills には、容量に達した時の秒を入れる。
    cea15 F18: 手元に満杯の箱がある人は、箱が満杯になった時・摘む物が無くなった時に、運搬を頼まず、全部を持って
    拠点へ歩き出す（_carry_held）。
    """
    p = w.pickers[pid]
    if p.pick_left <= EPS:                        # 現果房を摘み終えた（0 秒の切り替え）
        if p.i < len(p.seq):
            p.i += 1                              # 現果房を消費（i = 消費済み本数）
        if p.i < len(p.seq):
            p.phase = P.MOVING                    # 次の果房へ
        elif _sees_ahead(w, phys):                # dynamic: 単位を収穫し切った → 最寄り空き単位へ／無ければ finish（cea15 F27: 担当の固定も、手伝いありなら）
            _claim_or_finish(w, pid, phys)
        elif p.held_n > 0:                        # cea15 F18: 手元に満杯の箱がある。頼まずに、全部を運ぶ
            _carry_held(w, pid)
        elif p.crate_kg > EPS:
            _ask(w, pid)                             # 最後の部分箱も運搬要求
            _note_full(w)                            # cea15 記録: 拠点に着いていない満杯の箱を 1 つ数える
        else:
            p.phase = P.DONE
        return 0.0
    # 個別 rate（未設定は phys 既定）
    rate = p.rate_kg_s if p.rate_kg_s > 0.0 else kin.pick_rate(phys)
    full = rate * budget
    topping = p.crate_kg >= w.box_kg - EPS        # cea15 F17: 満杯の箱に、最後の房の残りを載せている途中（下の満杯の判定と同じ式）
    room = p.pick_left if topping else w.box_kg - p.crate_kg
    amt = min(full, p.pick_left, room)            # 容量で頭打ち（載せている途中は、房の残りまで）
    used = budget if amt >= full else amt / rate                  # 改訂 2: 房の残り・箱の空きで止まれば残りを返す
    p.crate_kg += amt
    p.pick_left -= amt                           # 収穫時間は phase_s[PICKING]（step_picker で計上）
    if not topping:
        p.box_s += amt / rate                    # adaptive 用（正確な収穫秒。Σ amt/rate = box/rate）。載せる分は別
    if p.crate_kg >= w.box_kg - EPS:             # 満杯→運搬要求→待ち
        if not topping:                          # この呼び出しで容量に達した
            p.fills.append(p.box_s)              # この箱の正確な収穫秒（adaptive 予測の履歴）
            p.box_s = 0.0
            topping = p.pick_left > EPS and w.board is not None and last_bunch(w, pid, phys)   # cea15 F17: 最後の房の残りを、この箱に載せる（担当の固定は、手伝いありでも載せない）
        if topping and p.pick_left > EPS:
            return used                          # 載せている途中。呼び手が、残りの秒でここへ戻る
        if p.held_n > 0:                         # cea15 F18: 2 箱めが満杯。頼まずに、その時刻に 2 箱を持って歩き出す
            _carry_held(w, pid)
            return used
        _ask(w, pid)                             # cea21: 入れない区間なら、先に渡す場所へ運ぶ
        _note_full(w)                            # cea15 記録: 拠点に着いていない満杯の箱を 1 つ数える
    return used


def _end_wait_for_self(p: PickerRT) -> None:
    """ロボットを待つのをやめて、自分で運ぶ（または手元に置く）と決まった時の、待ちの締め（改訂 2 ①④。cea15 記録）。

    満杯にしたこの tick の待ちは外し、次の tick に回す。前の tick から待っていた分は、待ち 1 件として確定する
    （待ってから自分で運ぶに切り替えた箱）。
    """
    p.undecided = False                          # cea15 F24: 運び方が決まった（入れない区間で箱ができた人）
    _refund_new_wait(p)                          # 改訂 2 ①: 満杯にしたこの tick の待ちは外し、次の tick に回す
    if p.cur_wait_s > EPS:                       # 改訂 2 ④: 待ってから切り替えた待ちを 1 件として確定する
        p.waits.append(p.cur_wait_s)
        p.wait_self_s += p.cur_wait_s            # cea15 記録: 待ってから自分で運ぶに切り替えた箱と、その待ち
        p.n_self_waited += 1
    p.cur_wait_s = 0.0


def start_self_transport(w: World, pid: int) -> None:
    """policy が呼ぶトリガ: ロボを使わず picker 自身が運ぶ（要求を取り下げ・復帰点を記録）。"""
    p = w.pickers[pid]                           # n_self は metrics で total−n_exchanges と導出（計上点を一本化）
    _end_wait_for_self(p)
    # cea15 F9 (p4): 道を空けて歩いている人の戻る先は、歩く前の位置
    if p.home is None:                           # cea21: 渡す場所で待っていた人は、元の場所（箱ができた所）を戻り先に残す
        p.home = p.pos if w.traffic is None else traffic.home_pos(w, pid)
    p.hand, p.phase = None, P.SELF_TO_DEPOT
    w.requests = [q for q in w.requests if q.pid != pid]


def self_carry(w: World, pid: int, phys: PhysicsParams) -> None:
    """配車が呼ぶトリガ（cea15 F18）: 満杯で待つ作業者が、ロボットを使わずに自分で運ぶ。

    1 回に 2 箱持つ設定で、摘む物がまだあれば（holds_next）、満杯の箱を手元に置いて次の箱を摘む（hold_crate）。
    それ以外は、今までどおり、その箱を持って拠点へ歩き出す（start_self_transport）。
    """
    if holds_next(w, pid, phys):
        hold_crate(w, pid, phys)
    else:
        start_self_transport(w, pid)


def hold_crate(w: World, pid: int, phys: PhysicsParams) -> None:
    """満杯の箱を手元に置いて、空箱で続きを摘む（cea15 F18）。置く・箱を替える時間は 0 s。

    待ちの締めは start_self_transport と同じ（_end_wait_for_self）。箱は、まだ拠点に着いていないので、full_out は
    減らさない。箱の数・重さは、拠点に着いた時に数える（_self_to_depot）。手元の箱は人と一緒に動く（場所を持たない）。
    cea15 F24: 渡す場所で待っていた人は、手元の箱を持って、元の場所へ戻ってから摘む（_resume）。
    """
    p = w.pickers[pid]
    _end_wait_for_self(p)
    p.held_kg += p.crate_kg
    p.held_n += 1
    p.crate_kg = 0.0
    _resume(w, pid, phys)
    w.requests = [q for q in w.requests if q.pid != pid]


def _carry_held(w: World, pid: int) -> None:
    """手元の満杯の箱と、今の箱（中身があれば）を持って、拠点へ歩き出す（cea15 F18）。運搬は頼まない（待たない）。

    呼ぶのは _pick と _claim_or_finish（2 箱めが満杯になった時・摘む物が無くなった時）。戻り先は今の場所（混雑の世界で
    道を空けて歩いている人は、歩く前の位置）。
    今の箱に中身があれば、拠点に着いていない箱に 1 つ数える（手元の箱は、満杯になった時に数えてある）。
    """
    p = w.pickers[pid]
    if p.crate_kg > EPS:
        _note_full(w)
    p.home, p.phase = p.pos if w.traffic is None else traffic.home_pos(w, pid), P.SELF_TO_DEPOT   # cea15 F23 (c10)


def start_drop(w: World, pid: int, phys: PhysicsParams) -> None:
    """配車（policy.GroundOldest）が呼ぶトリガ: 満杯で待つ作業者が、箱をその場に置いて収穫を続ける（cea07）。

    start_self_transport と同じ形。箱は満杯になった時刻に置いたとみなす: 満杯にしたこの tick の待ちは外して
    次の tick に持ち越し（_refund_new_wait）、置いて空箱を取る時間（picker.drop_time）だけ手を止めてから摘む。
    手を止める間は交換と同じ相（EXCHANGING）で数える。最後の端数の箱も同じに置く（置き終えたら _pick が DONE に
    する）。置いた箱は World.ground に足し、箱数と質量は置いた時に作業者の分として数える（解決地点で計上）。
    前の tick から待っていた人に呼ぶと、配車の時刻（tick の終わり）に置いたとみなし、待ちを 1 件として確定する。
    cea15 F9: 混雑の世界では、箱を置く位置を混雑の本体に聞く（traffic.drop_pos）。ずらした道のり（畝に沿った差）の
    往復の秒（行きは箱を運ぶ速さ、帰りは空身の歩く速さ）を、置く時間に足す。
    cea15 F24: 入れない区間で箱ができた人は、渡す場所に着いてから呼ばれる（置く所は、いつもロボットが来られる側）。置き
    終えたら、元の場所へ戻る（_act の EXCHANGING の終わり）。摘む物の無い畝へは戻らない（_pickup と同じ判定）。
    """
    p = w.pickers[pid]
    before = p.credit_s
    _refund_new_wait(p)                          # 満杯にしたこの tick の待ちを外す（前の tick から待っていれば外さない）
    fresh = p.credit_s - before                  # 置いてから、この tick の終わりまでの秒（外さなければ 0）
    if p.cur_wait_s > EPS:                       # 前の tick から待っていた分は、待ち 1 件として確定する
        p.waits.append(p.cur_wait_s)             #   （GroundOldest は満杯の tick に必ず呼ぶので、07 の実験では通らない）
    p.cur_wait_s = 0.0
    w.requests = [q for q in w.requests if q.pid != pid]
    # cea15 F9 (p3): 乗り物が通れなくなる所を避けて、畝に沿ってずらして置く（人の位置は動かさない）
    spot = p.pos if w.traffic is None else traffic.drop_pos(w, pid)
    c = GroundCrate(cid=w.n_dropped, pid=pid, pos=spot, kg=p.crate_kg, t_put=w.tick_end - fresh)
    w.ground.append(c)
    w.n_dropped += 1
    w.fresh[c.cid] = fresh
    p.crates += 1                                # 箱を手放した（解決地点で計上）
    p.carried_kg += p.crate_kg                   # 手放した質量（delivered_kg の内訳）
    p.dropped_kg += p.crate_kg                   # cea15 記録: 畝に置いた箱の重さ
    p.crate_kg = 0.0
    p.phase, p.busy_s = P.EXCHANGING, phys.picker.drop_time
    if p.home is not None and _stays_at_depot(w, pid, phys):
        p.home = None                            # cea15 F24
    if w.traffic is not None:                    # cea15 F9 (p3): ずらした分を、箱を運ぶ行きと空身の帰りで歩く
        shift_m = abs(spot[1] - p.pos[1])
        p.busy_s += shift_m / kin.carry_speed(phys) + shift_m / phys.picker.walk_speed_mean


def start_load(w: World, pid: int, rid: int, phys: PhysicsParams, wait_for_return: bool,
               arrived_s: float | None = None) -> None:
    """配車（policy.Follow）と、戻り着いたロボット（_escort）が呼ぶ: 箱（満杯か、最後の端数）を、そばに付いている
    ロボット rid の荷台に載せる（cea09）。

    start_drop と同じ形。作業者は、付いているロボットの上の箱に房を入れているので、載せるのに時間は掛からない（0 秒）。
    箱は、満杯になった時刻に載ったとみなす。荷台が満載になるか、この人に摘む物がもう無ければ、ロボットはその時刻に
    拠点へ出る（leave_s に、その時刻から tick の終わりまでの秒を書く。動かすのは _escort）。
    作業者は、次のどれかなら、そのまま収穫に戻る（満杯にしたこの tick の待ちは外して、次の tick に持ち越す）:
    荷台に空きが残る／摘む物がもう無い（次の _pick が DONE にする）／wait_for_return が偽（F2。手元の予備の空箱で続ける）。
    どれでもなければ（F1 で満載。入れる箱が無い）、箱を持たずにその場で待つ。その待ちは満杯の時刻から数え、ロボットが
    戻った時に _escort が 1 件として確定する。箱数と質量は、載せた時に作業者の分として数える（解決地点で計上）。
    arrived_s は、戻り着いたロボットに載せる時（_escort）だけ渡す: ロボットが着いてから tick の終わりまでの秒。
    箱は「箱ができた時刻」と「ロボットが着いた時刻」の遅い方に載る。作業者がそれまで箱を持って待った秒は、待ち 1 件に残る。
    """
    p, r = w.pickers[pid], w.robots[rid]
    new = p.cur_wait_s <= p.wait_tick_s + EPS    # この tick に満杯になった（_refund_new_wait と同じ判定）
    since = p.wait_tick_s if new else 0.0        # 箱が載った時刻から、この tick の終わりまでの秒（前の tick から待っていれば 0）
    if arrived_s is not None:
        since = min(p.wait_tick_s, arrived_s)    # 着く前には載らない（この tick に待った秒と、着いてからの秒の短い方）
    w.requests = [q for q in w.requests if q.pid != pid]
    p.crates += 1                                # 箱を手放した（解決地点で計上）
    p.carried_kg += p.crate_kg                   # 手放した質量（delivered_kg の内訳）
    p.handed_kg += p.crate_kg                    # cea15 記録: 荷台に載せた箱の重さ
    r.carrying_kg, p.crate_kg = r.carrying_kg + p.crate_kg, 0.0
    r.n_served += 1                              # 載せた箱数（全体 n_exchanges の内訳）
    r.bin_count += 1
    more = more_to_pick(w, pid, phys)
    if r.bin_count >= getattr(phys.robot, "bin_capacity", 1) or not more:
        r.leave_s = since                        # 満載、または最後の箱: 載った時刻に拠点へ出る
        if more and wait_for_return:
            return                               # F1: 入れる箱が無い。箱を持たずに待つ（待ちは満杯の時刻から続く）
    if arrived_s is None:
        _refund_new_wait(p)                      # 満杯にしたこの tick の待ちを外す（前の tick から待っていれば外さない）
    else:
        refund_wait(p, since)                    # 載った時刻から tick の終わりまでを、待ちから外す（_escort の F1 の道と同じ）
    p.wait_robot_s += p.cur_wait_s               # cea15 記録: ロボットに載せた箱の待ち
    p.waits.append(p.cur_wait_s)                 # 1 箱に 1 件の待ち（この tick に満杯になって、すぐ載った箱は 0）
    p.cur_wait_s = 0.0
    _resume(w, pid, phys)                        # cea15 F24: 渡す場所で載せた人は、元の場所へ戻ってから摘む


def _self_to_depot(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """満杯箱を持って depot へ歩く（荷重で減速＝carry_speed・既定 1.0 は同速）。到着で搬出＋自己荷下ろしへ。

    改訂 2: 使った秒を返す（着いた残りで荷下ろしを始める）。最後の箱なら戻り先を消す（拠点で終わる）。
    cea10: 着いた時に拠点が閉じていれば、開くまで箱を持って待つ（相はこのまま。待った秒は自己運搬の往路に入る）。
    cea15 F18: 手元の満杯の箱（held_kg・held_n）も一緒に運ぶ。着いた時に、持っていた箱の数だけ、箱の数・拠点に
    着いていない箱の数・降ろす時間を数える。歩く速さは、箱の数によらない。
    """
    p = w.pickers[pid]
    old = p.pos
    p.pos, arrived, used = kin.move_for(
        p.pos,
        w.field.depot,
        w.field.H,
        kin.carry_speed(phys),               # 満杯運搬は遅い（単一ソース）。空身の _move/_self_return は変えない
        budget,
        w.lane_pitch
    )
    moved = geometry.field_distance(
        old,
        p.pos,
        w.field.H,
        w.lane_pitch
    )
    load = p.crate_kg + p.held_kg                # cea15 F18: 持っている箱の全部の重さ（手元の箱が無ければ、今の箱だけ）
    p.travel_m += moved
    p.carry_m += moved                           # cea15 記録: 箱を持って歩いた距離
    p.self_kg_m += load * moved                  # cea15 記録: 重さ × 距離
    if arrived:
        left = budget - used
        wait = depot.wait_s(w, left)             # cea10: 拠点が開くまでの秒（隅に固定の世界では 0）
        if wait > EPS:
            w.depot_run.picker_block_s += min(wait, left)
            if wait >= left - EPS:
                return budget                    # この tick のうちには開かない（次の tick にまた見る）
            used += wait                         # 開いた時刻から降ろす
        n = p.held_n + (1 if p.crate_kg > EPS else 0)   # cea15 F18: 持っていた箱の数（手元の箱が無ければ 1）
        p.crates += n                            # 自己運搬で箱を解決（解決地点で計上）
        p.carried_kg += load                     # 手放した質量（delivered_kg の内訳）
        w.delivered_kg += load                   # 物理アンカー（デポ到着）
        p.self_kg += load                        # cea15 記録: 自分で運んだ箱の重さ
        w.full_out -= n                          # cea15 記録: 満杯の箱が拠点に着いた
        p.self_trips += 1                        # cea15 F18 記録: 自分で拠点へ運んだ回数
        p.crate_kg = 0.0
        p.held_kg, p.held_n = 0.0, 0
        if _stays_at_depot(w, pid, phys):        # 改訂 2 ③: 摘む物の無い畝へは戻らない
            p.home = None
        p.busy_s, p.phase = phys.picker.self_unload_time * n, P.SELF_RETURN   # 降ろす時間は 1 箱ごと
    return used


def _self_return(w: World, pid: int, phys: PhysicsParams, budget: float) -> float:
    """自己荷下ろし後、復帰点へ戻って収穫再開（次の遷移は _pick が解決）。改訂 2: 使った秒を返す。

    戻り先が無い（最後の箱）ときは、荷下ろしを終えたその場（拠点）で収穫の相に戻り、_pick が DONE にする。
    """
    p = w.pickers[pid]
    if p.busy_s > EPS:                            # 自己荷下ろし中（終えた残りで歩き出す）
        used = min(p.busy_s, budget)
        p.busy_s = 0.0 if p.busy_s - used <= EPS else p.busy_s - used
        return used
    old = p.pos
    target = p.home if p.home is not None else p.pos
    p.pos, arrived, used = kin.move_for(
        p.pos,
        target,
        w.field.H,
        phys.picker.walk_speed_mean,
        budget,
        w.lane_pitch
    )
    moved = geometry.field_distance(
        old,
        p.pos,
        w.field.H,
        w.lane_pitch
    )
    p.travel_m += moved
    p.return_m += moved                          # cea15 記録: 拠点から空身で戻った距離
    if arrived:
        p.home, p.phase = None, P.PICKING        # _pick が PICKING/MOVING/DONE を解決（着いた残りで摘む）
        p.resumed += 1                           # 箱を手放して収穫に戻った（箱ごとの記録が閉じる）
    return used


def stay_pos(w: World, pid: int) -> Coordinate:
    """ロボットが作業者 pid を訪ねる・付く時の、その人の場所（cea15 F27）: 今いる所。拠点を動かしに行っている間は、呼ばれた時に
    いた所（終えたら、そこへ戻って続ける）。"""
    p = w.pickers[pid]
    return w.depot_run.home if p.phase is P.DEPOT_PUSH else p.pos


def step_robot(w: World, rid: int, phys: PhysicsParams, dt: float) -> None:
    """ロボの 1 tick。改訂 2: dt を、荷役（交換・荷下ろし＝busy_s）と相の動作で使い切る。

    着いた残りで荷役を始め、荷役を終えた残りで次へ動く（従来は相が変わった tick の残りを捨てた）。稼働（ロボ別
    util の分子 busy_total_s）は、荷役の秒と IDLE 以外の相で使った秒。IDLE になった残りは、次の配車を待つ。
    """
    r = w.robots[rid]
    n0 = r.n_served                               # cea02: この tick の頭の交換の回数
    budget = _start_budget(w, r, dt) if r.ready else dt
    before = haul.before_tick(w, rid) if w.haul is not None else None   # cea14: この tick の用を数える素
    if w.haul is not None:
        budget = haul.cap(w, rid, budget)         # cea14 §2.11 の 1: 人の側で用が始まった tick は、その時刻から
    for _ in range(_MAX_ACTS):
        if budget <= EPS:
            break
        if r.busy_s > EPS:                        # 交換/荷下ろし中は動かない
            used = min(r.busy_s, budget)
            r.busy_s = 0.0 if r.busy_s - used <= EPS else r.busy_s - used
        elif r.phase is R.IDLE:                   # 配車 policy が serving/phase を与えるまで待機（doc29）
            break
        elif r.phase is R.AT_PICKUP and r.n_served != n0:
            break                                 # cea02: この tick に交換を終えた。配車がまだ見ていないので、次の配車を待つ
        else:
            if r.room_pending:                    # cea03: 空きを残した交換の後の、最初の動き。行き先を記録する
                _note_next(w, r)
            used = _robot_act(w, rid, phys, budget)
        r.busy_total_s += used                    # ロボ別 util の分子（全体 util は fmean(util_r)）
        budget -= used
    else:
        raise RuntimeError(f"ロボット {rid} が 1 tick に {_MAX_ACTS} 回を超えて相を移った")
    remote.end_tick(w, rid)                       # cea16-2: 走る用が無かった台の待ちを消す（1 人 1 台は何もしない）
    if before is not None:
        haul.note_tick(w, rid, dt, before)        # cea14: この tick の乗り物の用を 1 つに数える
    r.ready = r.phase is R.IDLE and r.busy_s <= EPS   # この tick を拠点で待機して終えた


def _note_next(w: World, r: RobotRT) -> None:
    """荷台に空きを残して交換を終えたロボットの、次の行き先を数える（cea03。記録だけで、動きは変えない）。

    呼ばれるのは、交換（busy_s）が済み、配車がこのロボットを見た後の最初の動きの直前。行き先は配車が決めて
    いる: 相手がいる（TO_PICKUP）なら、相手が満杯で待つ人か、満杯前の人（出る期限が来た人）か。相手がいなければ
    拠点へ向かう（AT_PICKUP のまま、または配車が TO_DEPOT にした）。あわせて、その時に満杯で待つ人数と、
    出る期限が来ている満杯前の人数（この tick の配車が数えた w.n_due_now）を足す。
    cea15 F11: 拠点と数えた時は、印 noted_depot を立てる。拠点へ向かう途中で配車に呼び戻されたら、配車
    （policy._recall）が、拠点の 1 回を、呼び戻した相手（満杯で待つ人・満杯前の人）の 1 回に数え直す。
    """
    r.room_pending = False
    r.wait_seen += sum(1 for p in w.pickers if p.phase is P.WAITING)
    r.due_seen += w.n_due_now
    if r.phase is R.TO_PICKUP and r.serving is not None:
        if w.pickers[r.serving].phase is P.WAITING:
            r.n_next_full += 1
        else:
            r.n_next_early += 1
        r.noted_depot = False
    else:
        r.n_next_depot += 1
        r.noted_depot = True                      # cea15 F11: 途中で呼び戻されたら、数え直す


def _start_budget(w: World, r: RobotRT, dt: float) -> float:
    """待機していたロボットが、この tick の配車で満杯の作業者へ向かうときに動ける秒（改訂 2）。

    作業者がこの tick の途中で満杯になったなら、要求はその時刻に出ている。ロボットは要求が出た時刻から動く
    （それまでは拠点で待つ）ので、動けるのはこの tick に作業者が待った秒（wait_tick_s）まで。前の tick から
    待っている作業者（cur_wait_s > wait_tick_s）と、満杯前に先回りする配車（予測型）は dt のまま。
    """
    if r.phase is R.TO_PICKUP and r.serving is not None and r.mate is None:   # cea15 F22: 追従の台は、相手の満杯を待たずに動く
        p = w.pickers[r.serving]
        if p.phase is P.WAITING and p.wait_tick_s > EPS and p.cur_wait_s <= p.wait_tick_s + EPS:
            return min(dt, p.wait_tick_s)
    return dt


def _robot_act(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """今の相の動作を最大 budget 秒進め、使った秒を返す（改訂 2。元は step_robot の相の分岐）。"""
    r = w.robots[rid]
    if w.haul is not None:                        # cea14: 人が運転する乗り物（行き先は haul が決める）
        return haul.act_vehicle(w, rid, phys, budget)
    if r.target is not None:                      # cea07: 畝に置かれた箱へ向かっている（相は TO_PICKUP）
        return _collect(w, rid, phys, budget)
    if r.phase is R.TO_PICKUP and r.mate is not None:   # cea09: 追従するロボット（相手に付く・相手のそばへ戻る）
        return _escort(w, rid, phys, budget)
    if r.phase is R.TO_PICKUP:
        return _pickup(w, rid, phys, budget)
    if r.phase is R.TO_DEPOT:
        return _deliver(w, rid, phys, budget)
    if r.phase is R.RETURNING:
        return _return_home(w, rid, phys, budget)
    if r.phase is R.AT_PICKUP:                    # cea02: 交換を終えて荷台に空きがあり、この tick の配車が次を与えなかった
        r.phase = R.TO_DEPOT                      #   → 0 秒で拠点へ向かう（κ=1 ではこの相に入らない）
        return 0.0
    return budget


def _note_wait(r: RobotRT, s: float) -> None:
    """相手（または配車が見込んだ場所）のそばで、満杯を待った秒を足す（cea15 記録。荷台に箱があるかで分ける）。

    この秒は、稼働（busy_total_s）にも入っている（従来どおり）。動きは読まない。
    cea15 F19: 2 台めの役の間の秒は、wait_second_s にも足す（内訳）。
    """
    if s <= EPS:
        return
    if r.bin_count > 0:
        r.wait_loaded_s += s
    else:
        r.wait_empty_s += s
    if r.second:                                 # cea15 F19
        r.wait_second_s += s


def _step_to(w: World, rid: int, dest: Coordinate, step_m: float, stop_m: float, secs: float,
             spare: float) -> Coordinate:
    """台 rid が、行き先 dest へ、道に沿って step_m [m] 進んだ後の位置（cea15 F9。相手・箱へ向かう移動）。

    混雑なしの世界は、土台の進む関数（kin.advance）。混雑の世界は、混雑の本体（traffic.drive）に任せる:
    stop_m は行き先の手前で止まる距離、secs は歩みに使う秒、spare はその後 tick の終わりまでの秒。
    止められた秒を数えるのは、混雑の本体。
    """
    if w.traffic is None:
        return kin.advance(w.robots[rid].pos, dest, w.field.H, step_m, w.vehicle_pitch)[0]
    return traffic.drive(w, rid, dest, step_m, stop=stop_m, secs=secs, spare=spare)[0]


def _run_to(w: World, rid: int, dest: Coordinate, speed: float,
            budget: float) -> tuple[Coordinate, bool, float]:
    """台 rid が、行き先 dest（拠点）へ、最大 budget 秒進んだ後の（位置, 着いたか, 使った秒）（cea15 F9）。

    混雑なしの世界は、土台の進む関数（kin.move_for）。混雑の世界は、混雑の本体（traffic.drive_for）に任せ、
    着かない tick は、持ち時間を全部使った事にする（止められた秒を数えるのは、混雑の本体）。
    """
    if w.traffic is None:
        return kin.move_for(w.robots[rid].pos, dest, w.field.H, speed, budget, w.vehicle_pitch)
    pos, arrived, used = traffic.drive_for(w, rid, dest, speed, budget)
    return pos, arrived, (used if arrived else budget)


def _pickup(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """担当ピッカーへ。到達かつ満杯なら交換（予測の早着は満杯まで現地で待つ）。

    target は picker の現在地（予測型は満杯前に出発し、picker を追って満杯時に交換）。
    改訂 2: 使った秒を返す。交換は「着いた時刻」と「作業者が待ち始めた時刻」の遅い方から始め、そこから tick の
    終わりまでを交換に使う（作業者の側は refund_wait で待ちから外して次の tick に持ち越す）。交換の始まり
    までは人手前で待つ時間として使い切る。距離と移動は乗り物の道（w.vehicle_pitch）で測る。
    """
    r = w.robots[rid]
    p = w.pickers[r.serving]                      # serving=担当 pid
    if w.traffic is not None and r.second:                # cea15 F20: 2 台めの役は、その通路の入口へ行き、待つ（受け渡さない）
        stand, _avoid = traffic.second_stand(w, w.traffic, rid)
        vp = w.vehicle_pitch
        old = r.pos
        used = 0.0
        dist = geometry.field_distance(r.pos, stand, w.field.H, vp)
        if dist > EPS:
            v = kin.value_or(r.speed, phys.robot.speed)
            step_m = min(v * budget, dist)
            used = budget if step_m >= v * budget else step_m / v
            r.pos = _step_to(w, rid, stand, step_m, 0.0, used, budget - used)
            moved = geometry.field_distance(old, r.pos, w.field.H, vp)
            if r.bin_count > 0:
                r.travel_loaded_m += moved
            else:
                r.travel_empty_m += moved
        traffic.early_wait(w, rid)                         # 読むと消える覚え（2 台めの役では立たないが、残さない）
        if geometry.field_distance(r.pos, stand, w.field.H, vp) <= EPS:
            _note_wait(r, budget - used)                   # 要件 11: 入口で待った秒は、2 台めの役の待ち
        return budget
    radius = phys.robot.pickup_radius             # 人手前で停止する距離（0=従来＝完全一致）
    vp = w.vehicle_pitch                          # 改訂 2 ②: 垣根は通路の中心を走る
    old = r.pos
    used = 0.0
    # cea15: 満杯前の相手へ出たロボットは、配車が見込んだ場所（r.goal）へ向かう。相手が満杯で待ち始めたら、相手の
    #   いる場所へ向かう。goal が無ければ（early: legacy・満杯で待つ人へ出たロボット）、従来どおり相手の今いる場所
    dest = stay_pos(w, r.serving) if (r.goal is None or p.phase is P.WAITING) else r.goal   # cea15 F27: 巡回型は、拠点を動かしに行った人の、元の場所へ
    dist = geometry.field_distance(r.pos, dest, w.field.H, vp)
    # cea15 F9 (h10): 今いる通路から枕地へ出なければならない台は、行き先のそばにいても動く（出る先は traffic が決める）
    leave = w.traffic is not None and traffic.must_leave(w, rid, dest)
    full = p.phase is P.WAITING                    # cea15 F9 (w4): 満杯で待つ相手が距離の中にいれば、動かずに受け渡す
    if dist > radius + EPS or (leave and not full):   # まだ遠い→人手前 radius まで前進（超過分で停止＝人にぶつからない）
        hold = remote.ask(w, rid, budget)          # cea16-2: 1 人 2 台は、人が付くまで走らない（1 人 1 台は 0）
        if hold > EPS:
            return hold                            #   待った秒を返す。残りの秒で、次の呼び出しがもう一度見る
        v = kin.value_or(r.speed, phys.robot.speed)
        step_m = v * budget if leave else min(v * budget, dist - radius)   # 出る台は、持ち時間いっぱい
        used = budget if step_m >= v * budget else step_m / v   # 改訂 2 ①
        r.pos = _step_to(w, rid, dest, step_m, radius, used, budget - used)
        moved = geometry.field_distance(old, r.pos, w.field.H, vp)
        if r.bin_count > 0:                        # cea02: 荷台に箱があれば実車（次の人へ寄る区間）
            r.travel_loaded_m += moved
        else:
            r.travel_empty_m += moved              # 空車（集荷へ）
        remote.moved(w, rid, used, geometry.field_distance(r.pos, dest, w.field.H, vp) <= radius + EPS,
                     w.tick_end - (budget - used))   # cea16-2: 行き先の手前に着いたら、人を放す
        if leave and full and geometry.field_distance(r.pos, p.pos, w.field.H, vp) <= radius + EPS:
            used = min(budget, moved / v)          # cea15 F9 (w4): 受け渡しは、着いた時刻から
            traffic.took_back(w, rid, budget - used)   # 一覧 112: 着いた後の秒は、混雑の待ちに数えない
    arrived = geometry.field_distance(r.pos, p.pos, w.field.H, vp) <= radius + EPS
    if not (arrived and p.phase is P.WAITING):     # まだ遠い・早着（満杯まで人手前で待つ）
        idle = budget - used                       # cea15 記録: 走り終えてから tick の終わりまで、満杯を待った秒
        if w.traffic is not None:                  # cea15 F9: 入ってよい時を待った秒（読むと消えるので、毎 tick 読む）
            early = traffic.early_wait(w, rid)
            if leave or geometry.field_distance(r.pos, dest, w.field.H, vp) > radius + EPS:
                idle = early                       # 行き先の手前まで来ていない: 混雑の待ちは traffic の記録に入っている
        _note_wait(r, idle)
        return budget
    overlap = min(budget - used, p.wait_tick_s)    # 改訂 2 ①: 交換の始まりから tick の終わりまで
    _note_wait(r, budget - used - overlap)         # cea15 記録: 着いてから交換の始まりまで、満杯を待った秒
    refund_wait(p, overlap)                        # 作業者の待ちから外し、次の tick の交換に回す
    p.crates += 1                            # ロボ交換で箱を解決（解決地点で計上）
    p.carried_kg += p.crate_kg               # 手放した質量（質量はロボへ・delivered_kg の内訳）
    p.handed_kg += p.crate_kg                # cea15 記録: 荷台に載せた箱の重さ
    r.carrying_kg, p.crate_kg = r.carrying_kg + p.crate_kg, 0.0   # 荷台へ積み増す（κ=1 では従来と同じ値・cea02）
    p.phase = P.EXCHANGING                   # 待ち解除→交換ハンドシェイク（作業者もロボと同時に交換秒だけ拘束）
    if p.home is not None and _stays_at_depot(w, r.serving, phys):
        p.home = None                        # cea21: 渡す場所で渡した。摘む物の無い畝へは戻らない（交換の間の見込みも、戻らない前提になる）
    p.busy_s = kin.value_or(r.exchange_time, phys.robot.exchange_time)   # 作業者側 e_i
    p.wait_robot_s += p.cur_wait_s           # cea15 記録: ロボットに載せた箱の待ち
    p.waits.append(p.cur_wait_s)             # この待ちイベントを確定（最悪値/裾の集計用）
    p.cur_wait_s = 0.0
    w.requests = [q for q in w.requests if q.pid != r.serving]   # その要求を除去
    if w.traffic is not None:
        traffic.handed(w, rid, r.serving)        # cea15 F9 (h1): 受け渡した相手を知らせる
    r.serving = None
    r.goal = None                                # cea15: 見込んだ場所は、交換で使い終わる
    r.second = False                             # cea15 F19: 受け取った台は、2 台めの役を終える（2 台めが今の箱を受け取った時も）
    r.was_second = False                         # cea15 F20: 1 台めとしての用も、受け渡しで終わる
    r.busy_s = kin.value_or(r.exchange_time, phys.robot.exchange_time)
    r.n_served += 1                             # ロボ別 担当箱数（全体 n_exchanges=Σr.n_served）
    r.bin_count += 1                            # 荷台に積む（cea02）
    kappa = getattr(phys.robot, "bin_capacity", 1)   # 既定 1＝従来（SimpleNamespace の旧テストも通す）
    r.phase = R.TO_DEPOT if r.bin_count >= kappa else R.AT_PICKUP   # 満載→拠点へ／空きあり→policy が次を決める
    r.room_pending = r.phase is R.AT_PICKUP     # cea03: 空きを残した交換。次の行き先を _note_next が記録する
    return budget - overlap                     # 改訂 2 ①: 残り overlap は呼び手が交換（busy_s）に使う


def _collect(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """畝に置かれた箱（r.target）へ行き、着いたら積み始める（cea07）。使った秒を返す。

    道・止まる距離・移動の数え方は _pickup と同じ: 乗り物の道（w.vehicle_pitch）で、箱の手前 pickup_radius まで
    進む。荷台に箱があれば実車、無ければ空車の移動に数える。相手は箱なので、着いた時刻に積み始める（待たない）。
    積む時間は 1 箱 robot.ground_load_time（呼び手が busy_s として使う）。荷台が満載なら拠点へ、空きがあれば
    その場で次の配車を待つ（AT_PICKUP。02 の巡回と同じ）。
    この tick の途中で置かれた箱へは、置かれた時刻から動く（それまではその場にいて、稼働にも数えない。
    cea15 F11: 拠点へ走っていて呼び戻されたロボットも、その tick は、置かれる時刻まで止まる）。
    """
    r = w.robots[rid]
    c = r.target
    lead = budget - w.fresh.get(c.cid, budget)     # この tick に置かれた箱なら、置かれる前の秒（ほかは 0）
    if lead > EPS:
        r.busy_total_s -= lead                     # 呼び手（step_robot）が足す lead を打ち消す＝稼働に数えない
        return lead                                # 置かれる時刻までは動かない。残りの秒で、次の呼び出しが動く
    radius = phys.robot.pickup_radius
    vp = w.vehicle_pitch
    old = r.pos
    used = 0.0
    dist = geometry.field_distance(r.pos, c.pos, w.field.H, vp)
    if dist > radius + EPS:                        # まだ遠い → 箱の手前 radius まで進む
        hold = remote.ask(w, rid, budget)          # cea16-2: 1 人 2 台は、人が付くまで走らない（1 人 1 台は 0）
        if hold > EPS:
            return hold
        v = kin.value_or(r.speed, phys.robot.speed)
        step_m = min(v * budget, dist - radius)
        used = budget if step_m >= v * budget else step_m / v
        r.pos = _step_to(w, rid, c.pos, step_m, radius, used, budget - used)   # cea15 F9
        moved = geometry.field_distance(old, r.pos, w.field.H, vp)
        if r.bin_count > 0:
            r.travel_loaded_m += moved             # 荷台に箱がある（次の箱へ寄る区間）
        else:
            r.travel_empty_m += moved              # 空車（箱へ向かう）
        remote.moved(w, rid, used, geometry.field_distance(r.pos, c.pos, w.field.H, vp) <= radius + EPS,
                     w.tick_end - (budget - used))   # cea16-2: 箱の手前に着いたら、人を放す
    if geometry.field_distance(r.pos, c.pos, w.field.H, vp) > radius + EPS:
        return budget                              # まだ着かない
    w.ground.remove(c)                             # 着いた: 畝から荷台へ
    if w.traffic is not None:
        traffic.loaded_at(w, rid, c.pos)           # cea15 F9 (h1): 積んだ所を知らせる
    r.target = None
    r.carrying_kg += c.kg
    r.bin_log.append((c.cid, c.t_put, w.tick_end - (budget - used)))   # 積み始めた時刻（記録だけ）
    r.busy_s = phys.robot.ground_load_time
    r.n_served += 1                                # 積んだ箱数（全体 n_exchanges の内訳）
    r.bin_count += 1
    kappa = getattr(phys.robot, "bin_capacity", 1)
    r.phase = R.TO_DEPOT if r.bin_count >= kappa else R.AT_PICKUP   # 満載→拠点へ／空きあり→配車が次を決める
    return used                                    # 残りは呼び手が積む時間（busy_s）に使う


def escort_eta(w: World, rid: int, phys: PhysicsParams) -> float:
    """追従するロボットが、今から相手（r.mate）のそばに着くまでの秒（cea09。動かさずに数える）。

    付いていないロボットが 1 tick に動く形と同じ数え方である: step_robot が荷役の残り（busy_s）を先に済ませ、_escort が
    相手の手前 pickup_radius まで、乗り物の道（w.vehicle_pitch）をロボットの速さで走る。もう手前にいれば、荷役の残りだけ。
    配車（policy.Follow._load_on_return）が、F2 の作業者の箱を置くかどうかを決めるのに使う。
    """
    r = w.robots[rid]
    p = w.pickers[r.mate]
    radius = phys.robot.pickup_radius
    dist = geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch)
    if dist <= radius + EPS:
        return r.busy_s
    if w.traffic is not None and w.traffic.rules.people:   # cea15 F22 (b7): 道のり ÷ 速さ + その道で台が失う秒（棚は下の式）
        return r.busy_s + traffic.follow_eta(w, rid, radius)
    return r.busy_s + (dist - radius) / kin.value_or(r.speed, phys.robot.speed)


def beside(w: World, rid: int, phys: PhysicsParams) -> bool:
    """cea15 F22 (b3): 追従の台 rid が、今、相手の手前 pickup_radius の中にいるか（_escort の着いた判定と同じ道のり）。"""
    r = w.robots[rid]
    return geometry.field_distance(r.pos, w.pickers[r.mate].pos, w.field.H,
                                   w.vehicle_pitch) <= phys.robot.pickup_radius + EPS


def _gated(w: World) -> bool:
    """台の道に、通れない所があるか（cea15 F24。畝幅を持たない小さい世界は偽）。"""
    return bool(getattr(w.vehicle_pitch, "blocks", ()))


def mate_spot(w: World, pid: int) -> Coordinate:
    """追従の台が付いて行く先（cea15 F24）: 相手のいる所（混雑の世界で道を空けている間は、歩く前の位置。cea15 F27: 相手が
    拠点を動かしに行っている間は、付いて行かず、呼ばれた時にいた所で待つ）。そこに台が
    入れなければ、渡す場所。段差へ運んで来る人は、その人が決めた側（p.hand）、段差から戻る人は、戻る先に近い側、
    ほかは、いる所に近い側。通れない所の無い世界では、いつも相手のいる所。"""
    p = w.pickers[pid]
    pos = stay_pos(w, pid) if w.traffic is None else traffic.home_pos(w, pid)
    if not _gated(w):
        return pos
    if p.phase is P.STEP_OUT and p.hand is not None:
        return p.hand
    if p.phase is P.STEP_BACK and p.home is not None:
        pos = p.home
    return geometry.handover(pos, w.field.H, w.vehicle_pitch)


def by_mate(w: World, rid: int, phys: PhysicsParams) -> bool:
    """追従の台 rid が、今、相手に付いているか（cea15 F24。通れない所のある世界だけ、配車が、頭で毎 tick 決め直す）。

    相手のそばへ向かう相で、荷役が残っておらず、相手が台の入れる所にいて、道のりが pickup_radius 以内なら、付いている。
    混雑なしの世界では、前の tick から付いていて、遠回りせずに行ける（geometry.direct）なら、離れていても付いている
    （相手が動いた分は、この tick のうちに寄る。_escort）。入れない区間の中の相手には、近くても付いていない。
    箱を持たずに待っている相手（F1）には、まだ付いていないと見る（着いた時に _escort が収穫へ戻す）。
    """
    r = w.robots[rid]
    p = w.pickers[r.mate]
    H, vp = w.field.H, w.vehicle_pitch
    if r.phase is not R.TO_PICKUP or r.target is not None or r.busy_s > EPS:
        return False
    if p.phase is P.WAITING and p.crate_kg <= EPS:
        return False
    if p.phase is P.DEPOT_PUSH:                    # cea15 F27: 拠点を動かしに行った相手には、付いて行かない
        return False
    if (geometry.reachable(p.pos, H, vp)
            and geometry.field_distance(r.pos, p.pos, H, vp) <= phys.robot.pickup_radius + EPS):
        return True
    return w.traffic is None and r.attached and geometry.direct(r.pos, p.pos, H, vp)


def _escort(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """追従するロボットの動き（cea09）: 相手（r.mate）に付いて動く。離れていれば、相手のそばへ戻る。使った秒を返す。

    道と止まる距離は _pickup と同じ（乗り物の道 w.vehicle_pitch で、相手の手前 pickup_radius まで）。荷台に箱があれば
    実車、無ければ空車の移動に数える。
    付いている間（attached）: 相手が動いた分だけ、その tick のうちに寄る（作業者とロボットの速さの差は無視する＝仮定）。
      配車が箱を載せて leave_s を書いていれば、箱が載った時刻まで付いていて、そこから拠点へ向かう（残りの秒で、
      呼び手が _deliver を動かす）。
    付いていない間: ロボットの速さで相手のそばへ走る。着いたら付く。箱を持たずに待っていた相手（F1）は、着いた時刻に
      収穫へ戻る（_pickup の交換の始まりと同じに、着いた時刻から tick の終わりまでを待ちから外して次の tick に持ち越す）。
      配車が「着いたら載せる」の印（load_on_return）を書いていれば（F2。配車が置かずに残した箱を、相手が持って
      待っている）、荷台に載せる（start_load）。載る時刻は、箱ができた時刻と着いた時刻の遅い方。満載か最後の箱なら、
      その時刻に拠点へ向かう。
    cea15 F24: 通れない所のある世界では、向かう先は mate_spot（相手が入れない区間にいる間は、渡す場所の手前で待つ）。
      相手へ遠回りせずに行けなくなった台は、付いていない（台の速さで走る）。着くのは、相手のいる所に入れて、向かう先が
      相手のいる所の時だけ。F1 でも、渡す場所で箱を持って待つ相手には、着いた時に載せる（印は配車が書く）。
    """
    r = w.robots[rid]
    if w.traffic is not None:                      # cea15 F22: 混雑の世界は、台の速さで、混雑の決まりで動く
        return _escort_traffic(w, rid, phys, budget)
    p = w.pickers[r.mate]
    radius = phys.robot.pickup_radius
    vp = w.vehicle_pitch
    old = r.pos
    used = 0.0
    spot = p.pos if r.leave_s is not None else mate_spot(w, r.mate)   # cea15 F24: 載せて出る台は、載せた所から出る
    at_mate = spot == p.pos                        # cea15 F24: 向かう先が、相手のいる所（通れない所の無い世界では、いつも真）
    dist = geometry.field_distance(r.pos, spot, w.field.H, vp)
    if r.attached and r.leave_s is None:           # cea15 F24: 相手が入れない区間へ入った・点の向こうへ行ったら、離れる（by_mate と同じ判定）
        r.attached = at_mate and (dist <= radius + EPS or geometry.direct(r.pos, p.pos, w.field.H, vp))
    if dist > radius + EPS:                        # 離れている → 相手の手前 radius まで進む
        if r.attached:
            step_m = dist - radius                 # 付いている: その tick のうちに寄る（速さの差は無視）
        else:
            v = kin.value_or(r.speed, phys.robot.speed)
            step_m = min(v * budget, dist - radius)
            used = budget if step_m >= v * budget else step_m / v
        r.pos, _ = kin.advance(r.pos, spot, w.field.H, step_m, vp)
        moved = geometry.field_distance(old, r.pos, w.field.H, vp)
        if r.bin_count > 0:
            r.travel_loaded_m += moved             # 荷台に箱がある
        else:
            r.travel_empty_m += moved              # 空車
    if r.attached:
        if r.leave_s is None:
            return budget                          # 付いたまま、この tick を終える
        lead = max(0.0, budget - r.leave_s)        # 箱が載った時刻までは付いている
        r.leave_s, r.attached, r.phase = None, False, R.TO_DEPOT
        return lead                                # 残りの秒で、呼び手が拠点へ動かす
    if not at_mate or geometry.field_distance(r.pos, p.pos, w.field.H, vp) > radius + EPS:
        return budget                              # まだ着かない（cea15 F24: 渡す場所の手前で、相手が出て来るのを待つ）
    r.attached = True                              # 着いた: ここから付いて動く
    if p.phase is P.WAITING and p.crate_kg <= EPS:   # F1: 箱を持たずに待っていた相手が、収穫へ戻る
        refund_wait(p, min(budget - used, p.wait_tick_s))   # 着いた時刻から tick の終わりまでを待ちから外す
        p.wait_robot_s += p.cur_wait_s           # cea15 記録: ロボットに載せた箱の待ち
        p.waits.append(p.cur_wait_s)               # この待ちイベントを確定（最悪値/裾の集計用）
        p.cur_wait_s = 0.0
        _resume(w, r.mate, phys)                   # cea15 F24: 渡す場所で待っていた人は、元の場所へ戻ってから摘む
    elif r.load_on_return:                         # F2: 配車が置かずに残した箱（相手が持って待っている。cea15 F24: F1 も）
        wait, r.load_on_return, r.wait_return = r.wait_return, False, False
        start_load(w, r.mate, rid, phys, wait_for_return=wait, arrived_s=budget - used)   # 0 秒で載る
        if r.leave_s is not None:                  # 満載か最後の箱: 箱が載った時刻に拠点へ出る（付いている間の道と同じ）
            lead = max(0.0, budget - used - r.leave_s)   # 着いてから、箱が載るまで付いている秒（箱が先なら 0）
            r.leave_s, r.attached, r.phase = None, False, R.TO_DEPOT
            return used + lead                     # 残りの秒で、呼び手が拠点へ動かす
    return used                                    # 残りの秒は、付いて動く（次の呼び出し）


def _escort_traffic(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """cea15 F22: 混雑の世界の追従の台（(b1)〜(b4)）。行き先は混雑の本体（job_of → early._early。配車が serving・goal を
    書いている）が決め、台は台の速さで _step_to（traffic.drive）を通って進む。相手の手前 pickup_radius の中にいる間が
    「付いている」で、離れたら付いていない（(b3)）。1 tick に traffic.drive を 2 度呼ばない: 着いた tick に箱を載せて満載に
    なったら、その tick はそこにいて、次の tick に拠点へ出る。
    cea15 F24: 通れない所のある世界では、待っていない相手へ向かう先は mate_spot。入れない区間の中の相手には、近くても
    付いていない。"""
    r = w.robots[rid]
    pid = r.mate
    p = w.pickers[pid]
    radius, vp, H = phys.robot.pickup_radius, w.vehicle_pitch, w.field.H
    if r.leave_s is not None:                      # 配車が箱を載せた: 載った時刻まで付いていて、そこから拠点へ（この tick はまだ走っていない）
        lead = max(0.0, budget - r.leave_s)
        _hand_off(w, rid, pid)
        return lead                                # 残りの秒で、呼び手が _deliver を動かす
    old = r.pos
    used = 0.0
    pushing = p.phase is P.DEPOT_PUSH              # cea15 F25-1: 拠点を動かしに行った相手には、付いて行かない
    spot = mate_spot(w, pid) if pushing or (_gated(w) and p.phase is not P.WAITING) else p.pos   # cea15 F24
    dist = geometry.field_distance(r.pos, spot, H, vp)
    leave = traffic.must_leave(w, rid, spot)       # 行き先が今の所と違う（付いて行く・後ろへ回る・入口で待つ・下がる）
    full = p.phase is P.WAITING                    # 待つ相手が距離の中にいれば、動かない（_pickup の (w4) と同じ）
    if dist > radius + EPS or (leave and not full):
        v = kin.value_or(r.speed, phys.robot.speed)
        step_m = v * budget if leave else min(v * budget, dist - radius)
        used = budget if step_m >= v * budget else step_m / v
        r.pos = _step_to(w, rid, spot, step_m, radius, used, budget - used)
        moved = geometry.field_distance(old, r.pos, H, vp)
        if r.bin_count > 0:
            r.travel_loaded_m += moved
        else:
            r.travel_empty_m += moved
        if leave and full and geometry.field_distance(r.pos, p.pos, H, vp) <= radius + EPS:
            used = min(budget, moved / v)          # 着いた時刻から載せる（_pickup の (w4) と同じ）
            traffic.took_back(w, rid, budget - used)   # 着いた後の秒は、混雑の待ちに数えない
    traffic.early_wait(w, rid)                     # 満杯を待つ所で待った秒（読むと消える。追従は記録しない: 09 と同じ）
    if (pushing or not geometry.reachable(p.pos, H, vp)   # cea15 F24: 相手が入れない区間にいる
            or geometry.field_distance(r.pos, p.pos, H, vp) > radius + EPS):
        r.attached = False                         # (b3) 止められて・遅れて、2 m より離れた
        return budget
    if r.attached:
        return budget                              # 付いたまま、この tick を終える
    r.attached = True                              # 着いた: ここから付いている
    if p.phase is P.WAITING and p.crate_kg <= EPS:   # F1: 箱を持たずに待っていた相手が、収穫へ戻る（_escort と同じ）
        refund_wait(p, min(budget - used, p.wait_tick_s))
        p.wait_robot_s += p.cur_wait_s
        p.waits.append(p.cur_wait_s)
        p.cur_wait_s = 0.0
        _resume(w, pid, phys)                      # cea15 F24
    elif r.load_on_return:                         # F2: 配車が置かずに残した箱（_escort と同じ。cea15 F24: F1 も）
        wait, r.load_on_return, r.wait_return = r.wait_return, False, False
        start_load(w, pid, rid, phys, wait_for_return=wait, arrived_s=budget - used)
        if r.leave_s is not None:                  # 満載か最後の箱: この tick はもう走った。次の tick の初めから拠点へ
            _hand_off(w, rid, pid)
    return budget


def _hand_off(w: World, rid: int, pid: int) -> None:
    """cea15 F22: 追従の台が、箱を載せて拠点へ出る。受け渡した相手を混雑の本体に知らせ、向かう相手を消す（_pickup の
    受け渡しと同じ）。"""
    r = w.robots[rid]
    traffic.handed(w, rid, pid)
    r.serving, r.goal = None, None
    r.leave_s, r.attached, r.phase = None, False, R.TO_DEPOT


def _deliver(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """デポへ。到達＝荷下ろし: delivered 加算・荷下ろし時間 busy・IDLE。改訂 2: 使った秒を返す（着いた残りで降ろす）。

    cea10: 着いた時に拠点が閉じていれば、開くまで積んだまま待つ（相は TO_DEPOT のまま。待った秒は稼働に数える。
    cea15 F11: 荷台に空きがあれば、待つ間に配車が次の相手・箱へ当てることがある）。
    畝の箱が拠点に着いた時刻（crate_log）は、降ろし始めた時刻にする。
    """
    r = w.robots[rid]
    vp = w.vehicle_pitch                          # 改訂 2 ②
    old = r.pos
    if geometry.field_distance(r.pos, w.field.depot, w.field.H, vp) > EPS:   # cea16-2: 走る時だけ、人が要る
        hold = remote.ask(w, rid, budget)
        if hold > EPS:
            return hold
    r.pos, arrived, used = _run_to(w, rid, w.field.depot,             # cea15 F9
                                   kin.value_or(r.speed, phys.robot.speed), budget)
    r.travel_loaded_m += geometry.field_distance(old, r.pos, w.field.H, vp)   # 実車（デポへ）
    remote.moved(w, rid, used, arrived, w.tick_end - (budget - used))   # cea16-2: 拠点に着いたら、人を放す
    if arrived:
        left = budget - used
        wait = depot.wait_s(w, left)             # cea10: 拠点が開くまでの秒（隅に固定の世界では 0）
        if w.traffic is not None:                # cea15 F25-1: 閉じている間に着いた台も、着いた順に並ぶ
            traffic.depot_arrive(w, rid, left)
        if wait > EPS:
            w.depot_run.robot_block_s += min(wait, left)
            if wait >= left - EPS:
                return budget                    # この tick のうちには開かない（次の tick にまた見る）
            used += wait                         # 開いた時刻から降ろす
        if w.traffic is not None:                # cea15 F9 (d1)(d2): 降ろす場所が空くまで、着いた順に待つ
            queue_s = traffic.depot_wait(w, rid, budget - used)
            if queue_s is None:
                return budget                    # この tick のうちには降ろせない（待った秒は traffic が数える）
            used += queue_s                      # 空いた時刻から降ろす
        n_unload = r.bin_count                   # cea02: 降ろす箱数
        w.delivered_kg += r.carrying_kg          # 物理アンカー（デポ到着・荷台の全量）
        r.carrying_kg = 0.0
        r.bin_count = 0                          # 荷台を空にする（cea02）
        r.n_tours += 1                           # 巡回 1 回完了（cea02）
        if n_unload == 1:                        # cea03: 巡回ごとの箱数を数える（記録だけ）
            r.n_tours_1 += 1
        elif n_unload == 2:
            r.n_tours_2 += 1
        elif n_unload >= 3:
            r.n_tours_3p += 1
        if n_unload >= 6:                        # cea15 記録: 3 箱以上の内訳
            r.n_tours_6p += 1
        elif n_unload == 5:
            r.n_tours_5 += 1
        elif n_unload == 4:
            r.n_tours_4 += 1
        elif n_unload == 3:
            r.n_tours_3 += 1
        if n_unload >= getattr(phys.robot, "bin_capacity", 1):   # cea15 記録: 満載で降ろした
            r.n_tours_full += 1
        w.full_out -= n_unload                   # cea15 記録: 満杯の箱が拠点に着いた
        if r.bin_log:                            # cea07: 畝から積んだ箱が拠点に着いた時刻を書き留める（記録だけ）
            t_arr = w.tick_end - (budget - used)
            w.crate_log.extend((cid, t_put, t_load, t_arr) for cid, t_put, t_load in r.bin_log)
            r.bin_log = []
        r.busy_s, r.phase = kin.value_or(r.unload_time, phys.robot.unload_time), R.IDLE
        r.busy_s += n_unload * getattr(phys.robot, "unload_time_per_crate", 0.0)   # cea02 (E): 1 箱ごとの降ろす時間（既定 0）
    return used


def _return_home(w: World, rid: int, phys: PhysicsParams, budget: float) -> float:
    """担当なしで空車のまま depot へ戻る。到着で IDLE（depot 待機）。畑での取り残し防止（doc29）。

    改訂 2: 使った秒を返す（着いた残りは次の配車を待つ）。
    """
    r = w.robots[rid]
    vp = w.vehicle_pitch                          # 改訂 2 ②
    old = r.pos
    if geometry.field_distance(r.pos, w.field.depot, w.field.H, vp) > EPS:   # cea16-2: 走る時だけ、人が要る
        hold = remote.ask(w, rid, budget)
        if hold > EPS:
            return hold
    r.pos, arrived, used = _run_to(w, rid, w.field.depot,             # cea15 F9
                                   kin.value_or(r.speed, phys.robot.speed), budget)
    r.travel_empty_m += geometry.field_distance(old, r.pos, w.field.H, vp)   # 空走（deadhead）
    remote.moved(w, rid, used, arrived, w.tick_end - (budget - used))   # cea16-2: 拠点に着いたら、人を放す
    if arrived:
        r.phase = R.IDLE
    return used
