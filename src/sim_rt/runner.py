"""composition root: 実験条件 cond から世界を組み、エンジンを走らせ、指標を返す。

build_planting＋assign（レイアウト構築）と World/engine 構築を**ここで接続**し、rt（dt/max_time/u/seed）を注入する
＝domain/engine は config を知らない（DI・ハードコーディングしない）。PickerAssignment.vines を果房列へ平坦化
して PickerRT.seq に。個別収穫速度は対数正規（平均=phys 由来 pick_rate・CV=u・seed で再現）＝予測型用。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from ..domain import assignment, geometry, layout
from ..domain.condition import Condition
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams, RobotOverridePort
from ..domain.training import get_topology, lane_pitch_of, unit_pitch_of   # 改訂 2: lane_pitch_of。cea21: unit_pitch_of
from .depot import check_policy as check_depot_policy   # cea10: 拠点の置き方を持つ世界で使える配車か
from .depot import install as install_depot   # cea10: 拠点の置き方を持つ条件の世界に、初めの位置と移動の状態を入れる
from . import agents                          # cea15 F18: 2 箱運びで使える世界か（check_carry）
from . import engine
from . import cart_jam                        # cea15 F26-1: 手押し運搬車の混雑
from . import handcart                        # cea18: 手押し運搬車
from . import haul                            # cea14: 人が運転する乗り物
from . import helping                         # cea12: 終盤の手伝い（使える組み合わせの確かめ）
from . import kinematics as kin
from . import remote                          # cea16-2: 遠隔操作（1 人 2 台）
from . import traffic                         # cea15 F9: すれ違いと混雑
from .clock import Clock
from .metrics import Metrics, PickerStat, RobotStat, metrics, picker_stats, robot_stats
from .policy import Policy
from .events import CrateEvent, CrateEventRecorder
from .path_recorder import PathRecorder
from .recorder import CompositeRecorder, FrameRecorder, HarvestRecorder, SeriesSpec
from .state import P, PickerRT, R, RobotRT, UnitBoard, World
from .trace import Frame, HarvestPoint, RtTrace


def _lognormal_rates(n: int, mean: float, cv: float, seed: int) -> list[float]:
    """平均=mean・変動係数 CV=cv の対数正規を n 個（cv≤0 は全員 mean＝決定論）。crew._draw_lognormal と同規約。"""
    if cv <= 0.0:
        return [mean] * n
    sigma = math.sqrt(math.log(1.0 + cv * cv))     # CV を厳密に保つ対数空間 σ
    mu = math.log(mean) - sigma * sigma / 2.0
    rng = random.Random(seed)
    return [math.exp(mu + sigma * rng.gauss(0.0, 1.0)) for _ in range(n)]


PUSH_SEED_OFFSET = 1_000_000   # cea18: 押して歩く速さの乱数の種のずらし（摘む速さの種と重ねない。sim.crew の歩く速さと同じ値）


def _override(o: RobotOverridePort | None, attr: str) -> float | None:
    """個体 override の attr（override が無い／その項目が未指定なら None＝使う側で既定に解決・doc30）。"""
    return getattr(o, attr) if o is not None else None


def _build_robots(cond: Condition, phys: PhysicsParams) -> tuple[RobotRT, ...]:
    """ロボ生成（個体 override 解決・depot 起点）。static/dynamic で共有＝重複しない。"""
    ro = phys.robot                                # 個体 override（無ければ None＝使う側が既定に解決・doc30）
    return tuple(
        RobotRT(
            pos=cond.field.depot,
            speed=_override(ro.overrides.get(rid), "speed"),
            exchange_time=_override(ro.overrides.get(rid), "exchange_time"),
            unload_time=_override(ro.overrides.get(rid), "unload_time"),
        )
        for rid in range(cond.R)
    )


def _walk_m_per_kg(planting, cond: Condition, lanes: float) -> float:
    """同じ収穫単位の中で隣の房へ歩く道のりの合計 ÷ 単位の果房の質量の合計 [m/kg]（改訂 2）。

    単位（棚は畝・垣根は面）の収穫順のまま、agents._move と同じ field_distance で測る。単位へ入る歩き・単位を
    移る歩き・拠点との往復は入れない（それは sim がそのまま歩く）。
    """
    from ..domain.units import build_units
    walk = mass = 0.0
    for unit in build_units(planting, cond):
        bs = unit.bunches
        mass += sum(b.mass for b in bs)
        walk += sum(geometry.field_distance((a.x, a.y), (b.x, b.y), cond.field.H, lanes)
                    for a, b in zip(bs, bs[1:]))
    return walk / mass if mass > 0.0 else 0.0


def _ref_walk_m_per_kg(cond: Condition, own_walk_m_per_kg: float) -> float:
    """摘む速さを合わせる圃場の、房の間の道のり [m/kg]（F12）。

    仕立てが基準の仕立て（training.rate_ref）を持てば、区画はそのままで、基準の仕立ての圃場を組んで測る。
    持たなければ、この条件の圃場の値（own_walk_m_per_kg。呼び手が測った値）をそのまま返す＝従来。
    """
    ref = cond.training.rate_ref
    if ref is None:
        return own_walk_m_per_kg
    base = replace(cond, training=ref)
    planting = layout.build_planting(base, get_topology(ref.topology).vine_lines(base))
    return _walk_m_per_kg(planting, base, lane_pitch_of(base))


def _kg(planting) -> float:
    """圃場の房の質量の合計 [kg]。"""
    return sum(b.mass for v in planting.vines for b in v.bunches)


def _mean_rate(phys: PhysicsParams, walk_m_per_kg: float) -> float:
    """作業者の平均の摘む速さ [kg/s]（改訂 2）。picker.rate_includes_walk が False・無い物理は従来の pick_rate。"""
    if not getattr(phys.picker, "rate_includes_walk", False):
        return kin.pick_rate(phys)
    return kin.pick_rate_net(phys, walk_m_per_kg)


def build_world(cond: Condition, phys: PhysicsParams, *, u: float, seed: int,
                harvest_mode: str = "zone", grouped: bool = False) -> World:
    """build_planting＋割当 → World。各ピッカーへ担当果房と個別収穫速度（CV=u）を設定。

    harvest_mode="zone"（既定）は均等分割ゾーン（assignment.assign で固定 seq）。
    harvest_mode="adjacent" は UnitBoard を積み各人を depot から最寄りの空き単位へ着席させる（exp007・設計01）。
    mode 値の集合は schema の HarvestMode（Literal）が単一ソース（ここは受けた値で分岐するだけ）。
    World の組み立ては**末尾の 1 箇所だけ**：分岐は「pickers（＋board）」という差分だけを作り、共通の幾何
    （lane_pitch・pickup_radius）は単一の構築点で注入する＝モード追加時の注入漏れを構造的に防ぐ（設計00 D11）。
    cea09: grouped=True（区域固定の配車）なら、作業者を台数と同じ数の組に分け（World.groups）、adjacent では
    収穫単位も組ごとに分ける（board.owner）。既定の False は従来と同じ世界。
    cea10: 条件が拠点の置き方（cond.depot）を持てば、組んだ世界に install_depot（sim_rt.depot.install）が初めの位置と
    移動の状態を入れる。
    持たなければ（既定）従来と同じ世界。
    cea12: 株 1 本分の量（World.vine_kg）を書く。読むのは手伝い（sim_rt.helping）だけ。
    cea15 F9: 物理が混雑の設定（traffic）を持てば、組んだ世界に混雑の状態（World.traffic）を入れる。持たなければ
    （既定）None のままで、従来と同じ世界。
    F12: 摘む速さは、仕立てが基準の仕立て（training.rate_ref）を持てば、その圃場の房の間の歩きで合わせる。予測が使う
    房の間の歩き（World.walk_s_per_kg）は、この条件の圃場の値のまま。持たなければ（既定）従来と同じ世界。
    cea19: 条件が実の付き方（cond.crop）を持てば、組んだ圃場から房を除く（layout.thin_planting。乱数は seed で決まる）。
    摘む速さは、房を除く前の圃場（または、その基準の仕立ての圃場）で合わせた値のまま使う（房が減って歩きが増えた分は、
    そのまま時間に出る）。予測が使う房の間の歩きは、房を除いた後の圃場の値。持たなければ（既定）従来と同じ世界。
    cea18: 手押し運搬車（picker.handcart.enabled）なら、組んだ世界に handcart.install が運搬車と組を入れる。押して歩く
    速さは、運搬車ごとに、平均 push_speed_mean（書かなければ歩く速さ）・変動係数 push_speed_cv の対数正規から引く。
    片側を続ける長さ（左右の面を渡る間隔）は、仕立ての株間。
    """
    lines = get_topology(cond.training.topology).vine_lines(cond)
    full = layout.build_planting(cond, lines)
    planting = layout.thin_planting(full, cond.crop, seed) if cond.crop is not None else full   # cea19
    lanes = lane_pitch_of(cond)                    # 改訂 2 ②: 畝幅と lane の並び方（仕立てが決める）
    includes_walk = getattr(phys.picker, "rate_includes_walk", False)
    flat = cond if cond.blocks is None else replace(cond, blocks=None)   # cea21: 摘む速さは、通れない所を外した圃場で合わせる
    walk_full = (_walk_m_per_kg(full, flat, lane_pitch_of(flat))   # 改訂 2 ①: 房の間の道のり [m/kg]。cea19: 房を除く前の圃場
                 if includes_walk else 0.0)
    walk_ref = _ref_walk_m_per_kg(flat, walk_full) if includes_walk else 0.0   # F12: 摘む速さを合わせる圃場の道のり
    rate = _mean_rate(phys, walk_ref)              # 改訂 2 ①: p̂ から房の間の歩きを引いた摘む速さ。F12: 基準の圃場で合わせる
    walk_m = (_walk_m_per_kg(planting, flat, lane_pitch_of(flat))   # cea19: 予測が使う歩きは、房を除いた後の圃場
              if includes_walk and cond.crop is not None else walk_full)
    groups = assignment.picker_groups(cond.N, cond.R) if grouped else ()   # cea09: 作業者 → 組（区域固定）
    if harvest_mode == "adjacent":
        pickers, board = _dynamic_pickers(cond, phys, planting, lanes, rate, u=u, seed=seed, groups=groups)
    else:
        plans = assignment.assign(planting, cond)
        rates = _lognormal_rates(len(plans), rate, u, seed)   # 改訂 2 ①: 平均は _mean_rate
        seqs = [tuple(b for v in pl.vines for b in v.bunches) for pl in plans]
        if cond.blocks is not None:                # cea15 F24: 人も通れない所で、担当の畝を分けて摘む
            from ..domain.units import order_by_parts
            cuts = unit_pitch_of(cond, lanes)      # 単位を分ける点（「分けるだけ」も同じ点で。_dynamic_pickers と同じ）
            seqs = [order_by_parts(seq, pl.start, cond.field.H, cuts, lanes)
                    for pl, seq in zip(plans, seqs)]
        pickers = tuple(
            PickerRT(pos=pl.start, seq=seqs[idx], rate_kg_s=rates[idx])
            for idx, pl in enumerate(plans)
        )
        board = None
    one_vine = cond.training.yield_per_vine * lines[0].yield_factor   # cea12: 株 1 本分の量（垣根は 1 面の分）
    if cond.crop is not None:                      # cea15 F22 (a7): 房を除いた後の量で測る（手伝いの取り分の下限）
        one_vine *= _kg(planting) / _kg(full)
    w = World(field=cond.field, box_kg=phys.crate.capacity,
              pickers=pickers, robots=_build_robots(cond, phys), lane_pitch=lanes,   # 改訂 2 ②
              board=board, pickup_radius=phys.robot.pickup_radius,
              walk_s_per_kg=walk_m / phys.picker.walk_speed_mean,   # 改訂 2 ①: 予測が使う房の間の歩き
              robot_cross_rows=cond.training.robot_cross_rows,      # cea02: 棚の下を横切れる圃場か（training 由来）
              groups=groups,                                        # cea09: 区域固定の組（既定は空）
              yield_per_m=_yield_per_m(board, cond.field, lanes),   # cea15: 畝 1 m あたりの平均の収量（満杯の場所の見込み用）
              vine_kg=one_vine)
    if handcart.enabled(phys):                     # cea18: 運搬車と組を入れる（既定は何もしない）。cea15 F27: 拠点を置く前（組が取った場所で、初めの位置が決まる）
        h = phys.picker.handcart
        mean = h.push_speed_mean if h.push_speed_mean is not None else phys.picker.walk_speed_mean
        handcart.install(w, phys, _lognormal_rates(handcart.n_carts(cond.N, phys), mean, h.push_speed_cv,
                                                   seed + PUSH_SEED_OFFSET),
                         reach_m=cond.training.vine_spacing)   # 片側を続ける長さ = 株間
    install_depot(w, cond.depot)                   # cea10: 拠点の置き方を持つ条件なら、初めの位置に置く（既定は何もしない）
    if getattr(phys, "traffic", None) is not None:   # cea15 F9: 混雑の設定を持つ物理だけ（無ければ None のまま）
        w.traffic = traffic.make_state(phys, w, cond)   # 使えない組は、ここで設定の誤りとして止まる
        if handcart.enabled(phys):
            cart_jam.install(w, phys)              # cea15 F26-1: 拠点の順番と、同じ畝間の 2 組
    remote.install(w, phys)                        # cea16-2: 1 人 2 台なら、操作する人と組を入れる（1 人 1 台は何もしない）
    if haul.enabled(phys):                         # cea14: 畝群・置き場・乗り物の状態を入れる（混雑の状態の後。既定は何もしない）
        if w.traffic is None:
            raise ValueError("haul は、混雑の世界（traffic:）と一緒に使う")
        haul.install(w, phys)
    return w


def check_traffic_policy(w: World, policy: Policy) -> None:
    """混雑の世界で使える配車か（cea15 F9 の (x1)(x2)）。使えなければ、混雑の本体が止める。混雑なしは何も見ない。"""
    if w.traffic is not None:
        traffic.check_policy(w, policy)


# cea15 F24: 入れない区間で箱ができた時、歩き出す前に、その tick の配車が決める配車（World.shut_first）。
#   1 行め: 自分で運ぶだけ（段差へ寄らない）と追従（運ぶ側を決める）。2 行め: 1 回に 2 箱持つ時だけ（先に自分で運ぶかを比べる）
_SHUT_FIRST = ("SelfTransport", "Follow", "FollowDrop")
_SHUT_FIRST_TWO = ("WaitAwareReject", "OracleReject", "PredictiveAdaptiveReject",
                   "PredictiveOracleAgingReject")


def check_blocks(cond: Condition, w: World, phys: PhysicsParams, policy: object) -> None:
    """通れない所（cond.blocks）と一緒に使える世界・配車か（cea21。計画 §2.3）。通れない所が無ければ何も見ない。
    使えるなら、入れない区間で箱ができた時に配車が決めるかの印（World.shut_first）を書く（cea15 F24）。

    cea21 F21: 混雑（traffic:）と 2 台め（dispatch.second_robot）は、一緒に使える。
    cea15 F24: 終盤の手伝い・2 箱運び・畝に置く・追従・自分で運ぶだけ・ほかの配車・担当の固定・横断用の通路・横切れない
    棚とも、一緒に使える。止めるのは、1 人 2 台・手押し運搬車・人が運転する乗り物。
    cea15 F27: 拠点を動かす置き方とも、一緒に使える（拠点は枕地か横断用の通路の上だけを動くので、いつもロボットが入れる）。
    """
    if cond.blocks is None:
        return
    if w.operators:
        raise ValueError("通れない所と、1 人 2 台の遠隔操作（robot.per_operator = 2）は、一緒に使えない（確かめていない）")
    name = type(policy).__name__
    if handcart.enabled(phys) or name == "Handcart":
        raise ValueError("通れない所と、手押し運搬車は、一緒に使えない")
    if name == "Haul":
        raise ValueError("通れない所と、人が運転する乗り物は、一緒に使えない")
    if getattr(getattr(phys, "dispatch", None), "early", "legacy") != "path":
        raise ValueError("通れない所では、dispatch.early を path にする")
    w.shut_first = name in _SHUT_FIRST or (agents.carry_cap(phys) > 1 and name in _SHUT_FIRST_TWO)


def _yield_per_m(board: UnitBoard | None, fld, lanes: float) -> float:
    """畝の長さ 1 m あたりの平均の収量 [kg/m]（cea15）。全部の収穫単位の房の質量の合計 ÷ 単位の長さの合計。

    配車の見込み（predict.forecast）が、1 房ごとの重さの代わりに使う、畑の平均の値。収穫単位を持たない世界
    （固定の割当）と、長さが 0 の時は 0（見込まない）。
    """
    if board is None:
        return 0.0
    length = sum(geometry.field_distance(u.near, u.far, fld.H, lanes) for u in board.units)
    if length <= 0.0:
        return 0.0
    return sum(b.mass for u in board.units for b in u.bunches) / length


def _dynamic_pickers(cond: Condition, phys: PhysicsParams, planting, lanes: float, rate: float,
                     *, u: float, seed: int, groups: tuple[int, ...] = ()) -> tuple[tuple[PickerRT, ...], UnitBoard]:
    """動的モデルの**差分だけ**を作る：収穫単位を UnitBoard に積み、各作業者を depot から最寄りの空き単位へ着席（設計01）。

    World は組み立てない（構築点は build_world 末尾の 1 箇所・設計00 D11）。
    起点は全員 depot。pid 順に claim_nearest(depot)＝集荷所に近い単位から埋まる（波状の初期配置）。
    N>U（人数 > 単位数）の余剰作業者は seq 空＝即 DONE（働けない）。cea15 F27: 手伝いありなら、DONE にせず、初めの tick に
    手伝う相手を探す（agents._act の MOVING）。
    改訂 2: 畝幅は lane の並び方つきの値（lanes）、摘む速さの平均は呼び手が渡す値（rate）。
    cea09: groups（作業者 → 組）を渡すと、単位を組ごとに分け（assignment.unit_groups）、各人は自分の組の単位だけを取る。
    """
    from ..domain.units import build_units
    units = build_units(planting, cond, unit_pitch_of(cond, lanes))   # cea21: 「人もロボットも通れない所」で単位を分ける（無ければ従来と同じ。「分けるだけ」も同じ点で）
    owner = assignment.unit_groups(len(units), groups) if groups else ()   # cea09: 単位 → 組
    board = UnitBoard(units=units, taken=[False] * len(units), owner=owner)
    rates = _lognormal_rates(cond.N, rate, u, seed)              # 改訂 2 ①
    depot = cond.field.depot
    pickers_list: list[PickerRT] = []
    for pid in range(cond.N):
        claimed = board.claim_nearest(depot, cond.field, lanes,   # 改訂 2 ②: depot から最寄りの空き単位を 1 つ
                                      groups[pid] if groups else None)   # cea09: 区域固定なら自分の組の単位から
        if claimed is not None:
            u0, reverse = claimed
            seq = tuple(reversed(u0.bunches)) if reverse else u0.bunches
        else:
            seq = ()
        pickers_list.append(
            PickerRT(pos=depot, seq=seq, rate_kg_s=rates[pid],
                     phase=P.MOVING if seq or helping.enabled(phys) else P.DONE))
    return tuple(pickers_list), board


def run_condition(
    cond: Condition,
    phys: PhysicsParams,
    policy: Policy,
    dt: float,
    max_time: float,
    *,
    u: float,
    seed: int,
    harvest_mode: str = "zone",
) -> Metrics:
    """1 条件を走らせて指標を返す（dt/max_time/u/seed は呼び出し側＝config から注入）。

    harvest_mode="adjacent"（exp007）は最寄り空き単位を取り続ける。既定 "zone" は均等分割＝exp004/5/6 と byte 一致。
    """
    return run_condition_world(cond, phys, policy, dt, max_time, u=u, seed=seed,   # 変更（部品の移し替え）
                               harvest_mode=harvest_mode)[0]


def run_condition_world(                                                         # 追加（部品の移し替え）
    cond: Condition,
    phys: PhysicsParams,
    policy: Policy,
    dt: float,
    max_time: float,
    *,
    u: float,
    seed: int,
    harvest_mode: str = "zone",
) -> tuple[Metrics, World]:
    """run_condition と同じ実行で、指標と実行後の World を返す（World に残る値を読みたい掃引が使う）。"""
    w = build_world(cond, phys, u=u, seed=seed, harvest_mode=harvest_mode,   # 以下は元の run_condition の本体のまま
                    grouped=getattr(policy, "grouped", False))   # cea09: 区域固定の配車は、区域つきの世界で回す
    check_depot_policy(w, policy)                  # cea10: 拠点の置き方を持つ世界で使える配車か（隅に固定なら何も見ない）
    helping.check(w, phys, policy)                 # cea12: 手伝いありで使える世界・配車か（手伝いなしなら何も見ない）
    check_blocks(cond, w, phys, policy)            # cea21: 通れない所と一緒に使える世界・配車か（通れない所が無ければ何も見ない）
    agents.check_carry(w, phys)                    # cea15 F18: 2 箱運びで使える世界か（持つ数が 1 なら何も見ない）
    check_traffic_policy(w, policy)                # cea15 F9: 混雑の世界で使える配車か
    handcart.check(w, phys, policy)                # cea18: 手押し運搬車で使える世界・配車か
    haul.check(w, phys, policy)                    # cea14: 人が運転する乗り物で使える世界・配車か（haul でなければ、配車 haul だけを止める）
    remote.check(w, phys, policy)                  # cea16-2: 1 人 2 台で使える世界・配車か（1 人 1 台は何も見ない）
    clock = Clock(dt=dt)
    erec = CrateEventRecorder()                    # 箱効率の素（World を読むだけ＝World 由来指標は byte 一致・doc05）
    engine.run(w, phys, policy, clock, max_time, recorder=erec)
    erec.finalize(w, clock.t)                       # 終端で未解決（max_t 到達等）の箱も起票
    return metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None)), w


def record_condition(
    cond: Condition,
    phys: PhysicsParams,
    policy: Policy,
    dt: float,
    max_time: float,
    *,
    u: float,
    seed: int,
    stride: int = 1,
    window: tuple[float, float] | None = None,
) -> tuple[Metrics, RtTrace]:
    """run_condition と同一の決定論実行に、毎 tick の実状態を間引き記録する（記録は副作用なし＝metrics 不変）。

    stride=時間方向の間引き幅（1=全 tick）。window=記録する時間窓 [t0,t1]（None=全行程）。
    返り値は (Metrics, RtTrace)。seqs は build_world 時点の担当果房の実座標（苗点・消滅判定の単一ソース）。
    """
    w = build_world(cond, phys, u=u, seed=seed)
    check_depot_policy(w, policy, recording=True)   # cea15 F27: この記録は、拠点を動かない点として書く（止める）
    helping.check(w, phys, policy, recording=True)   # cea12: 手伝いありの実行は、記録に対応していない（止める）
    check_blocks(cond, w, phys, policy)              # cea21: run_condition_world と同じ
    agents.check_carry(w, phys)                    # cea15 F18: 2 箱運びで使える世界か（持つ数が 1 なら何も見ない）
    check_traffic_policy(w, policy)                # cea15 F9: run_condition と同じ
    handcart.check(w, phys, policy, recording=True)  # cea18: 手押し運搬車の実行は、記録に対応していない（止める）
    haul.check(w, phys, policy, recording=True)   # cea14: haul の実行は、記録に対応していない（止める）
    remote.check(w, phys, policy)                  # cea16-2: 1 人 2 台で使える世界・配車か（1 人 1 台は何も見ない）
    clock = Clock(dt=dt)
    rec = FrameRecorder(stride=stride, window=window)
    erec = CrateEventRecorder()                    # metrics を run_condition と一致させる（箱効率・doc05）
    hrec = HarvestRecorder()                        # 果房消費（残果房＝消滅アニメの単一ソース・設計00 §5.2）
    engine.run(w, phys, policy, clock, max_time, recorder=CompositeRecorder([rec, erec, hrec]))
    if window is None or window[0] <= clock.t <= window[1]:
        rec.finalize(w, clock.t)                   # 終端（完了）の実状態を必ず最後に入れる
    erec.finalize(w, clock.t)
    hrec.finalize(w, clock.t)                       # 摘み残しを t=inf で確定（窓非依存の全行程データ）
    m = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    trace = RtTrace(
        field_W=w.field.W,
        field_H=w.field.H,
        depot=w.field.depot,
        frames=tuple(rec.frames),
        makespan=m.makespan_s,
        harvest_events=tuple(hrec.events),
        lane_pitch=w.lane_pitch,
        robot_cross_rows=w.robot_cross_rows,
    )
    return m, trace


def record_detail(
    cond: Condition,
    phys: PhysicsParams,
    policy: Policy,
    dt: float,
    max_time: float,
    *,
    u: float,
    seed: int,
    frame_stride: int = 1,
    window: tuple[float, float] | None = None,
) -> tuple[Metrics, RtTrace, list[CrateEvent], World]:
    """record_condition に per-crate イベント記録を加える（frames＝T3 空間図／events＝T2 分布図・metrics 不変）。

    events は毎 tick 検出＝stride 非依存で正確。frames は frame_stride で間引く（大規模条件のメモリ抑制）。
    返り値の World は実行後の最終状態（per-robot の travel_m/n_served/busy_total_s＝ロボ別 CSV の素）。
    """
    w = build_world(cond, phys, u=u, seed=seed)
    check_depot_policy(w, policy, recording=True)   # cea15 F27: この記録は、拠点を動かない点として書く（止める）
    helping.check(w, phys, policy, recording=True)   # cea12: record_condition と同じ
    check_blocks(cond, w, phys, policy)              # cea21: run_condition_world と同じ
    agents.check_carry(w, phys)                    # cea15 F18: 2 箱運びで使える世界か（持つ数が 1 なら何も見ない）
    check_traffic_policy(w, policy)                # cea15 F9: run_condition と同じ
    handcart.check(w, phys, policy, recording=True)  # cea18: record_condition と同じ
    haul.check(w, phys, policy, recording=True)   # cea14: haul の実行は、記録に対応していない（止める）
    remote.check(w, phys, policy)                  # cea16-2: 1 人 2 台で使える世界・配車か（1 人 1 台は何も見ない）
    clock = Clock(dt=dt)
    frec = FrameRecorder(stride=frame_stride, window=window)
    erec = CrateEventRecorder()
    hrec = HarvestRecorder()                                   # 果房消費（消滅アニメ/俯瞰/診断の単一ソース・§5.2）
    prec = PathRecorder()                                      # 実走行経路の厳密記録（軌跡図の単一ソース・stride 非依存）
    engine.run(w, phys, policy, clock, max_time, recorder=CompositeRecorder([frec, erec, hrec, prec]))
    if window is None or window[0] <= clock.t <= window[1]:
        frec.finalize(w, clock.t)
    erec.finalize(w, clock.t)
    hrec.finalize(w, clock.t)                                  # 窓非依存の全行程データ（無条件）
    prec.finalize(w, clock.t)
    m = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    trace = RtTrace(
        field_W=w.field.W,
        field_H=w.field.H,
        depot=w.field.depot,
        frames=tuple(frec.frames),
        makespan=m.makespan_s,
        harvest_events=tuple(hrec.events),
        lane_pitch=w.lane_pitch,
        robot_cross_rows=w.robot_cross_rows,
        picker_tracks=prec.picker_tracks(),
        robot_tracks=prec.robot_tracks(),
    )
    return m, trace, erec.events, w


@dataclass(frozen=True)
class RecordedRun:
    """1 実行ぶんの全記録（sim_rt 語彙のみ＝experiment/Bundle/Path を知らない・設計04 §3.3）。

    RtTrace そのものを系列ごとに持たない: tracks（PathRecorder）は系列非依存の全行程データなので
    **1 回だけ**持ち、RtTrace への合成（detail=tracks あり／viz=tracks なし）は読み手（experiment.recording）が行う。
    harvest_events も同様に系列非依存で 1 回だけ持つ（旧 seqs は撤去・all_bunches は RtTrace が導出・設計00 §3/D13）。
    """
    metrics: Metrics
    field_W: float
    field_H: float
    depot: Coordinate
    harvest_events: tuple[HarvestPoint, ...]
    lane_pitch: float
    frames_by_series: dict[SeriesSpec, tuple[Frame, ...]]
    events: tuple[CrateEvent, ...]
    picker_tracks: tuple[tuple[Coordinate, ...], ...]             # with_paths=False なら ()
    robot_tracks: tuple[tuple[tuple[Coordinate, R], ...], ...]    # 同上（(pos, R相) 頂点列＝色分け用）
    picker_stats: tuple[PickerStat, ...]
    robot_stats: tuple[RobotStat, ...]
    robot_cross_rows: bool = False                                # 棚の下を横切れる圃場か（World 由来・cea02）


def run_recorded(
    cond: Condition,
    phys: PhysicsParams,
    policy: Policy,
    dt: float,
    max_time: float,
    *,
    u: float,
    seed: int,
    harvest_mode: str = "zone",
    series: tuple[SeriesSpec, ...],
    with_paths: bool = False,
) -> RecordedRun:
    """run_condition と同一の決定論実行に、series の全系列＋events（＋実経路）の受動記録を挿す（sim は 1 回）。

    記録は World を読むだけ（engine.run は capture を呼ぶだけ）＝Metrics は run_condition と不変
    （既存不変条件「recorder=None と byte 一致」の拡張）。harvest_mode は build_world へ素通し
    （record_condition/record_detail の zone 固定を持ち込まない＝設計04 基準4）。
    byte 一致の要（設計04 §3.3）: 系列ごとの finalize は record_condition と同一の窓ゲート
    （CompositeRecorder.finalize の無条件配布を使わない＝窓外終端フレームを混ぜない）。
    """
    w = build_world(cond, phys, u=u, seed=seed, harvest_mode=harvest_mode,
                    grouped=getattr(policy, "grouped", False))   # cea09: run_condition と同じ世界
    check_depot_policy(w, policy)                  # cea10: run_condition と同じ
    helping.check(w, phys, policy, recording=True)   # cea12: 手伝いありの実行は、記録に対応していない（止める）
    check_blocks(cond, w, phys, policy)              # cea21: run_condition_world と同じ
    agents.check_carry(w, phys)                    # cea15 F18: 2 箱運びで使える世界か（持つ数が 1 なら何も見ない）
    check_traffic_policy(w, policy)                # cea15 F9: run_condition と同じ
    handcart.check(w, phys, policy, recording=True)  # cea18: 手押し運搬車の実行は、記録に対応していない（止める）
    haul.check(w, phys, policy, recording=True)   # cea14: haul の実行は、記録に対応していない（止める）
    remote.check(w, phys, policy)                  # cea16-2: 1 人 2 台で使える世界・配車か（1 人 1 台は何も見ない）
    clock = Clock(dt=dt)
    frecs: list[FrameRecorder] = [FrameRecorder(stride=s.stride, window=s.window) for s in series]
    erec = CrateEventRecorder()
    hrec = HarvestRecorder()
    prec: PathRecorder | None = PathRecorder() if with_paths else None
    recorders: list = [*frecs, erec, hrec] + ([prec] if prec is not None else [])
    engine.run(w, phys, policy, clock, max_time, recorder=CompositeRecorder(recorders))
    for s, frec in zip(series, frecs):
        if s.window is None or s.window[0] <= clock.t <= s.window[1]:
            frec.finalize(w, clock.t)          # 系列ごとの窓ゲート＝record_condition と同一
    erec.finalize(w, clock.t)
    hrec.finalize(w, clock.t)
    if prec is not None:
        prec.finalize(w, clock.t)
    m: Metrics = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    return RecordedRun(
        metrics=m,
        field_W=w.field.W, field_H=w.field.H, depot=w.field.depot,
        harvest_events=tuple(hrec.events), lane_pitch=w.lane_pitch,
        robot_cross_rows=w.robot_cross_rows,
        frames_by_series={s: tuple(f.frames) for s, f in zip(series, frecs)},
        events=tuple(erec.events),
        picker_tracks=prec.picker_tracks() if prec is not None else (),
        robot_tracks=prec.robot_tracks() if prec is not None else (),
        picker_stats=tuple(picker_stats(w, m.makespan_s)),     # World をプロセス外へ出さない＝worker 内で集計（基準5）
        robot_stats=tuple(robot_stats(w, m.makespan_s)),
    )
