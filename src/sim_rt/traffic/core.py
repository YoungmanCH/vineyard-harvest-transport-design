"""すれ違いと混雑（cea15。作り直し B）: 状態・幅の判定・人の側・拠点・記録。

仕組み 1（幅の式は 1 つ）: 人・箱・台のだれが動いても、(w3)(w7) の式が破れる形には入らない。判定は judge だけ。
台の動き（道・待つ場所・道を空けてもらう）は cars.py・route.py・early.py・asks.py。ここは、状態と、人の歩き・よける・箱を置く・拠点の順番。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...domain import geometry, vehicle
from ...domain.condition import Condition
from ...domain.models.field import Coordinate
from ...domain.ports import PhysicsParams
from .. import haul as haul_mod                   # cea14: 人が運転する乗り物（載せに来た人の免除・行き先・回る）
from .. import depot as depot_mod                 # cea15 F25-1: 拠点を動かす人の行く先・戻るまでの秒・拠点の開閉
from .. import helping
from .. import kinematics as kin
from ..cart_jam import CartJam                    # cea15 F26-1: 手押し運搬車の混雑
from ..state import P, R, World
from .est import cut_in
from .fleet_state import CarHold

EPS = 1e-9
INF = math.inf
FREE, YIELD, HARD_PERSON, HARD_CRATE, HARD_CAR = 0, 1, 2, 3, 4
STALL_S = 7200.0                                # (m3) 摘んだ量も届いた量も進まなければ打ち切る
DROP_CLEAR = 0.001                              # (p3)「以内」を外すための 1 mm
Key = int                                       # 通路の番号（枕地は None）
_STOPS = (P.PICKING, P.MOVING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK,
          P.DEPOT_PUSH)                         # (h3) よける時に手が止まる相（cea21 F21: STEP_*。cea15 F25-1: 拠点を動かす人は、歩いて行く先のある間だけ。hold）


@dataclass(frozen=True)
class Rules:
    """試行の初めに決まる値。regime は機体と畝間の型: 1 = 人・箱の横をいつも通れる（寄ってもらうだけ）、
    2 = 向かい合う 2 つ（人と人・人と箱・箱と箱）の間だけ通れない、3 = 人 1 人の横も通れない。"""
    kind: str
    height: float
    pitch: float
    sizes: tuple[vehicle.Size, ...]
    one_lane: bool
    people: bool
    side: float
    gap: float
    pass_gap: float
    e_work: float
    e_yield: float
    e_crate: float
    yield_time: float
    depot_spots: int
    speeds: tuple[float, ...]
    walk: float
    weight: float
    pick_rate: float
    exchange_time: float
    load_time: float                            # 地面の箱を 1 箱積む時間
    regime: int
    always_in: bool                             # (h10) 止まった機体の横を、寄った人がいつも通れる
    drop_out: bool                              # (p3) 畝の端の先（枕地）に箱を置いても、邪魔にならない

    def band(self, rid: int) -> float:
        """(w5) 横の範囲（片側）。"""
        return vehicle.band(self.sizes[rid], self.gap)


@dataclass(frozen=True)
class Ahead:
    """(p5) 進もうとしている台の行く手（cars.py が、走ろうとした tick に書く。走ろうとしない台は消す）。"""
    k: Key                                      # 行く手のある通路
    y_end: float                                # その通路での道の終わり（止まる所か、出口の枕地）
    ends_inside: bool                           # 通路の中で終わる（そこで用を済ませる）
    task_s: float                               # 用の時間（交換の時間／1 箱積む時間）
    held: bool = False                          # 入口で、人・台が離れるのを待っている
    asked: bool = False                         # 入口で、道を空けてもらっている
    start_s: float = 0.0                        # 入口で道を空けてもらっている台が、動き出すまでの秒
    tick: int = -1                              # 書いた tick（前の tick より古い物は、見ない）


@dataclass
class TrafficState:
    rules: Rules
    tick: int = 0
    dt: float = 0.0
    at: dict[int, Key | None] = field(default_factory=dict)             # 台 → いる通路
    occ0: dict[Key, frozenset[int]] = field(default_factory=dict)       # tick の頭に通路にいた台
    waits: dict[int, tuple[Key, int, int]] = field(default_factory=dict)  # 台 → 入口で待つ (通路, 始め, 最後)
    served: dict[int, set[int]] = field(default_factory=dict)           # 台 → 受け渡した相手（横を離れるまで）
    loaded: dict[int, tuple[Key, float]] = field(default_factory=dict)  # 台 → 箱を積んだ所
    contacts: dict[int, set[int]] = field(default_factory=dict)         # 台 → 今の通過でよけてもらった人
    hold_s: list[float] = field(default_factory=list)                   # 人 → よけて手を止める残り
    ask: dict[int, tuple[int, int, float]] = field(default_factory=dict)   # 人 → (頼んだ台, tick, 行く先 y)
    asking: dict[int, dict[int, float]] = field(default_factory=dict)   # 台 → 頼んでいる人 → 行く先 y
    displaced: dict[int, Coordinate] = field(default_factory=dict)      # 人 → 道を空けて歩く前の位置
    # 歩く途中で空けた人 → (最後に頼んだ台, 行く先, その行く先へ着くまでに〈歩いて空けてあげた台みな, 頼んだ台みな〉)
    way: dict[int, tuple[int, Coordinate, frozenset[int], frozenset[int]]] = field(default_factory=dict)
    blocked_tick: dict[int, int] = field(default_factory=dict)          # 人 → 最後に止められた tick
    back_by: dict[int, tuple[int, tuple[int, ...]]] = field(default_factory=dict)      # 一覧 113: 人 → 元の位置へ戻る歩きを止められた tick と、止めた台
    blocked_by: dict[int, tuple[int, tuple[int, ...]]] = field(default_factory=dict)   # 人 → 歩きを止められた tick と、止めた台（(h10) の満杯までの見込み）
    jam: dict[int, int] = field(default_factory=dict)                   # 人 → 道を空けに歩けなかった tick
    jam_by: dict[int, tuple[int, ...]] = field(default_factory=dict)    # 人 → その tick に、歩けなくした台（頼んだ台を除く）
    jam_at: dict[int, float] = field(default_factory=dict)              # 人 → 歩けなかった時の y
    jam_pos: dict[int, tuple[Coordinate, tuple[Coordinate, ...]]] = field(default_factory=dict)  # 人 → (その時の人の位置,
    # jam_by の台の、その時の位置)。止めた台がどれも動かず、人も動かない間は、頼めない（判断と采配の決め 2026-12-23）
    jam_home: dict[int, Coordinate] = field(default_factory=dict)       # cea15 F33: 歩く途中でよけた人 → よけ始めた所
    went_from: dict[int, Coordinate] = field(default_factory=dict)      # 台 → 前の tick の頭にいた所（tick の頭に控える）
    plan: dict[int, dict[str, object]] = field(default_factory=dict)    # 台 → 今の行き先への道の決め（続ける）
    stops_memo: dict[tuple, tuple] = field(default_factory=dict, repr=False, compare=False)
    # ↑ 人の、これから摘む房の並びの読みの使い回し（use_wait_est.person_of。速さだけ。答えは同じ）
    early: dict[int, float] = field(default_factory=dict)               # 台 → この tick に満杯を待った秒
    stand: dict[int, tuple[int, float]] = field(default_factory=dict)   # cea15 F20: 2 台めの役の台 → (待つ通路, 待つ端の y)
    cause: dict[int, tuple[str, int]] = field(default_factory=dict)     # 台 → 最後に止まった (訳, tick)
    car_hold: dict[int, CarHold] = field(default_factory=dict)
    # ↑ 台 → ほかの台のために止まった覚え（fleet が書く）
    back: dict[int, tuple[Key, float]] = field(default_factory=dict)    # 台 → 輪を解くために出る (通路, 枕地の y)
    seen: dict[int, tuple[Coordinate, int | None, float | None]] = field(default_factory=dict)
    # ↑ 台 → tick の頭の (位置, 向かう相手, 回収する箱の y)。(m2) と (d2) が使う
    move_hook: bool = False                     # cars._go が moved を呼んでいる（(m2) を、動いた直後に見る）
    forced: dict[int, tuple[set[int], set[int]]] = field(default_factory=dict)
    # ↑ 台 → 今の通りで、もう (m2) に数えた (人, 箱の cid)。横の範囲から出たら消す（通る 1 回に 1 と数える）
    held_by: dict[int, tuple[int, tuple[int, ...]]] = field(default_factory=dict)      # cea15 F30 (7): 人のために止まった台 → (tick, 止めている人)
    wait_est: dict[int, tuple[float, int]] = field(default_factory=dict)
    # ↑ 台 → (人・箱のために止まった時の、解けるまでの見込みの秒, tick)。cars._go が書き、fleet が読む
    path: dict[int, Ahead] = field(default_factory=dict)                # 台 → 行く手（(p5)。cars が書く）
    stood: dict[int, tuple[Key, int]] = field(default_factory=dict)
    # ↑ 満杯を待って止まっている台 → (通路, 相手)。tick の頭に控える（_note_stood。(h15) で fleet が読む）
    busy0: frozenset[int] = frozenset()                                 # tick の頭に、荷役の途中だった台
    unloading: set[int] = field(default_factory=set)
    unload_left: dict[int, float] = field(default_factory=dict)
    lost_now: dict[int, tuple] = field(default_factory=dict)            # 一覧 112: 台 → この tick に混雑の待ちへ数えた (tick, 訳, 秒, 初めか, 前の cause, 前の person_wait)
    depot_q: list[int] = field(default_factory=list)
    depot_arr: dict[int, tuple[int, float]] = field(default_factory=dict)   # 台 → 拠点に着いた (tick, 秒)
    prog: tuple[float, float] = (-1.0, -1.0)
    prog_tick: int = 0
    stalled: bool = False
    # 記録
    aisle_wait_s: list[float] = field(default_factory=list)
    person_wait_s: list[float] = field(default_factory=list)
    vehicle_wait_s: list[float] = field(default_factory=list)
    depot_wait_s: list[float] = field(default_factory=list)
    person_block_s: list[float] = field(default_factory=list)
    make_way_s: list[float] = field(default_factory=list)
    yield_s: list[float] = field(default_factory=list)
    n_yield: list[int] = field(default_factory=list)
    n_aisle_waits: int = 0
    n_person_waits: int = 0
    n_vehicle_waits: int = 0
    n_depot_waits: int = 0
    n_person_blocks: int = 0
    n_step_back: int = 0
    aside_m: float = 0.0                        # cea21 F21 (r13): 行き止まりのある通路で、人が頼まれてよけて歩いた道のりの合計 [m]
    aside_max_m: float = 0.0                    # 同じく、1 回のよけ（頼まれてから戻り着く・行き先へ向かうまで）の最大 [m]
    aside_ep: dict[int, float] = field(default_factory=dict)   # 人ごとの、今のよけの道のり（記録の途中）
    n_forced: int = 0
    n_forced_crate: int = 0
    n_detour: int = 0
    n_retreat: int = 0
    n_retreat_served: int = 0
    n_drop_shift: int = 0
    drop_shift_m: float = 0.0
    n_drop_nowhere: int = 0
    max_in_segment: int = 0
    help_phys: PhysicsParams | None = field(default=None, repr=False, compare=False)
    # ↑ cea15 F22: 手伝いありの世界だけが持つ物理。満杯までの見込み（fill_s）が、手伝い先を選ぶのに使う
    carts: CartJam | None = field(default=None, repr=False, compare=False)
    # ↑ cea15 F26-1: 手押し運搬車の混雑（cart_jam.install が書く。手押しでなければ None）


@dataclass(frozen=True)
class TrafficStats:
    """試行の記録 27 列（metrics が同じ名前の列に移す。(m1)）。"""
    vehicle_width_m: float
    vehicle_length_m: float
    one_lane: bool
    aisle_wait_s: float
    n_aisle_waits: int
    person_wait_s: float
    n_person_waits: int
    vehicle_wait_s: float
    n_vehicle_waits: int
    depot_wait_s: float
    n_depot_waits: int
    n_yield: int
    yield_per_picker_s: float
    person_block_per_picker_s: float
    n_person_blocks: int
    n_step_back: int
    make_way_per_picker_s: float
    n_forced: int
    n_forced_crate: int
    n_detour: int
    n_retreat: int
    n_retreat_served: int
    n_drop_shift: int
    drop_shift_m: float
    n_drop_nowhere: int
    max_in_segment: int
    stalled: bool


# ===== 作る =====
def make_state(phys: PhysicsParams, w: World, cond: Condition) -> TrafficState | None:
    """設定に traffic があれば状態を作る（無ければ None。(k1)）。設定の誤りは、ここで止める（(w1)(x1)(x3)(x4)）。"""
    p = getattr(phys, "traffic", None)
    if p is None:
        return None
    if w.field.aisles:
        raise ValueError("すれ違いと混雑（traffic）は、横断用の通路のある圃場では使えない")
    kind = geometry.lane_kind(w.lane_pitch)
    pitch = float(w.lane_pitch)
    aisle = kind == "aisle"
    canopy = cond.training.canopy.width / 2.0 if cond.training.canopy is not None else 0.0   # 半幅
    size = vehicle.Size(p.vehicle.width, p.vehicle.length)
    n = len(w.robots)
    side, gap = p.side_margin, p.person_gap
    e_work, e_yield = vehicle.person_edges(aisle, canopy, p.person.work_width, p.person.yield_width)
    e_crate = p.crate.width
    turns = (vehicle.can_turn_radius(p.vehicle.turn_radius, p.headland_width, side)   # cea14: 半径で回る機体
             if p.vehicle.turn == "radius" else vehicle.can_turn(size, p.headland_width, side))
    if not (vehicle.fits(size.width, pitch, side) and turns):
        raise ValueError(f"幅 {size.width:.2f} m・長さ {size.length:.2f} m のロボットは、通路（畝間 {pitch:.2f} m）"
                         f"に入れないか、枕地 {p.headland_width} m で曲がれない")
    if n >= 2 and not vehicle.can_pass(size.width, size.width, p.headland_width, side, p.pass_gap):
        raise ValueError(f"枕地（幅 {p.headland_width} m）で 2 台がすれ違えない機体は扱わない")
    two = vehicle.can_pass(size.width, size.width, pitch, side, p.pass_gap)
    if not aisle and ((n >= 2 and not two)
                      or not vehicle.passes(size.width, e_work, e_work, pitch, side, gap)):
        raise ValueError("棚の下で 2 台がすれ違えない・人の横を動かずに通れない機体は扱わない")

    def ok(a: float | None, b: float | None, extra: float = 0.0) -> bool:
        return vehicle.passes(size.width, a, b, pitch, side, gap, extra)

    if not ok(e_yield, None):
        regime = 3
    elif ok(e_yield, e_yield) and ok(e_yield, e_crate) and ok(e_crate, e_crate):
        regime = 1
    else:
        regime = 2
    extra = size.width + p.pass_gap if (two and n >= 2) else 0.0
    # (p3) 畝の端の先の箱: 枕地で、箱の横を 2 台（1 台の試行では、台と人）がすれ違え、通路の入口で、箱
    # （畝の真ん中に置くので、出るのは短い辺の半分）と、向かいの寄った人の間を、台が通れる時だけ置く
    other = size.width + side if n >= 2 else p.person.work_width
    drop_out = (e_crate + gap + size.width + p.pass_gap + other <= p.headland_width + EPS
                and ok(e_crate / 2.0, e_yield))
    rules = Rules(
        kind=kind, height=w.field.H, pitch=pitch, sizes=tuple(size for _ in range(n)),
        one_lane=aisle and not two, people=aisle, side=side, gap=gap, pass_gap=p.pass_gap,
        e_work=e_work, e_yield=e_yield, e_crate=e_crate, yield_time=p.person.yield_time,
        depot_spots=p.depot_spots,
        speeds=tuple(kin.value_or(r.speed, phys.robot.speed) for r in w.robots),
        walk=phys.picker.walk_speed_mean, weight=p.person_time_weight, pick_rate=kin.pick_rate(phys),
        exchange_time=phys.robot.exchange_time,
        load_time=phys.robot.ground_load_time, regime=regime,
        always_in=ok(e_yield, max(e_yield, e_crate), extra), drop_out=drop_out)
    m = len(w.pickers)
    tr = TrafficState(rules=rules, hold_s=[0.0] * m, aisle_wait_s=[0.0] * n, person_wait_s=[0.0] * n,
                      vehicle_wait_s=[0.0] * n, depot_wait_s=[0.0] * n, person_block_s=[0.0] * m,
                      make_way_s=[0.0] * m, yield_s=[0.0] * m, n_yield=[0] * m)
    tr.help_phys = phys if helping.enabled(phys) else None   # cea15 F22
    for rid, r in enumerate(w.robots):
        tr.at[rid] = key_of(rules, w.lane_pitch, r.pos)
    return tr


def check_policy(w: World, policy: object) -> None:
    """混雑を入れた世界で使える配車か（(x1)(x2)。cea15 F22 (b8): 追従は使える。F2 は箱の横を通れない機体を止める）。"""
    tr = w.traffic
    if tr is None:
        return
    name = type(policy).__name__
    ru = tr.rules
    if name == "GroundOldest" and ru.people and ru.sizes and not vehicle.passes(
            ru.sizes[0].width, ru.e_crate, None, ru.pitch, ru.side, ru.gap):
        raise ValueError(f"置き運用で、幅 {ru.sizes[0].width:.2f} m のロボットは地面の箱 1 つの横も通れない")
    if name == "FollowDrop" and ru.people and ru.sizes and not vehicle.passes(   # cea15 F22 (b8)
            ru.sizes[0].width, ru.e_crate, None, ru.pitch, ru.side, ru.gap):
        raise ValueError(f"追従 F2 で、幅 {ru.sizes[0].width:.2f} m のロボットは地面の箱 1 つの横も通れない")


# ===== 通路と、幅の判定（仕組み 1） =====
def key_of(rules: Rules, lane_pitch: float, pos: Coordinate) -> Key | None:
    """pos がいる通路の番号（枕地と棚は None）。"""
    if rules.kind != "aisle" or pos[1] <= EPS or pos[1] >= rules.height - EPS:
        return None
    return geometry.lane_index(pos[0], lane_pitch)


def mate(r) -> int | None:
    """混雑の本体が読む、台 r の相手（cea15 F20。要件 7）。2 台めの役の台（r.second）は、相手なし: その人へ向かう台
    として扱わない（免除・頼み・取り替え・控え・入口の待つ順の数え）。ほかは r.serving のまま。"""
    return None if r.second else r.serving


def occ(tr: TrafficState, k: Key) -> list[int]:
    """通路 k の中にいる台（番号順）。"""
    return sorted(q for q, kk in tr.at.items() if kk == k)


def judge(tr: TrafficState, rid: int, people: list[bool], crates: list[bool], extra: float = 0.0) -> int:
    """同時に横にいる人（右側か）・箱（右側か）の組の横を、台 rid が通れるか（(w3)(w7)(h2)〜(h4)）。
    箱だけで通れなければ HARD_CRATE、人が動かずに通れれば FREE、寄れば通れれば YIELD、だめなら HARD_PERSON。
    extra は、並ぶ台の分（Σ 全幅 + 台の間）。"""
    ru = tr.rules
    width = ru.sizes[rid].width

    def ok(e_person: float | None) -> bool:
        def edge(right: bool) -> float | None:
            es = [ru.e_crate for s in crates if s == right]
            if e_person is not None:
                es += [e_person for s in people if s == right]
            return max(es) if es else None
        return vehicle.passes(width, edge(False), edge(True), ru.pitch, ru.side, ru.gap, extra)

    if crates and not ok(None):
        return HARD_CRATE
    if ok(ru.e_work):
        return FREE
    return YIELD if ok(ru.e_yield) else HARD_PERSON


def people_in(w: World, tr: TrafficState, k: Key) -> list[int]:
    """通路 k の中にいる、終えていない人。"""
    return [pid for pid, p in enumerate(w.pickers)
            if p.phase is not P.DONE and key_of(tr.rules, w.lane_pitch, p.pos) == k]


def fill_s(w: World, tr: TrafficState, pid: int) -> float:
    """人 pid の箱が満杯になるまでの見込み [s]: 箱の残り ÷ その人の摘む速さ（(h10)）。空いている畝がもう無く、
    残りの房が箱の残りより少ない時は、満杯にならずに待ち始めるので、残りの房を摘み終えるまで。
    cea15 F22: 手伝いありの世界では、残りの房を摘み終えた後に手伝いへ移るなら、手伝い先まで見込む（_help_fill_s）。
    cea15 F24: 担当を固定した世界（収穫単位を持たない）は、空いている畝が無いのと同じ。
    cea15 F25-1: 拠点を動かしている人は、元の場所へ戻るまでの秒を足し、呼ばれた時の続きから数える。"""
    p = w.pickers[pid]
    if p.phase is P.DEPOT_PUSH:                            # cea15 F25-1
        return depot_mod.away_s(w, pid, tr.rules.walk) + _fill_s(w, tr, pid, w.depot_run.resume)
    return _fill_s(w, tr, pid, p.phase)


def _fill_s(w: World, tr: TrafficState, pid: int, phase: P) -> float:
    """fill_s の、摘み続ける時の秒。phase は、その人の相（拠点を動かしている人は、戻った時の相。cea15 F25-1）。"""
    p = w.pickers[pid]
    rate = p.rate_kg_s if p.rate_kg_s > 0.0 else tr.rules.pick_rate
    room = max(0.0, w.box_kg - p.crate_kg)
    if w.board is None or all(w.board.taken):
        walking = phase is P.MOVING                        # 歩いている人の seq[i] は、これから摘む房。ほかは、今の房
        rest = (0.0 if walking else p.pick_left) + sum(b.mass for b in p.seq[p.i if walking else p.i + 1:])
        if rest < room and tr.help_phys is not None:       # cea15 F22
            more = _help_fill_s(w, tr.help_phys, pid, room, rest, rate)
            if more is not None:
                return more
        room = min(room, rest)
    return room / rate


def _help_fill_s(w: World, phys: PhysicsParams, pid: int, room: float, rest: float, rate: float) -> float | None:
    """cea15 F22: 今の列の残り rest [kg] を摘み終えた人 pid が手伝いへ移る時の、満杯（か、手伝う分の終わり）までの秒。
    移らない時（最後の箱を出した人・列の無い人・手伝う相手がいない）は None。選び方は、実際の手伝い（helping.try_help）と
    配車の見込み（predict._help_hop）と同じ関数。見込む手伝いは、配車の見込みと同じく 1 回だけ。"""
    p = w.pickers[pid]
    if p.last_box_out or not p.seq:
        return None
    end = (p.seq[-1].x, p.seq[-1].y)
    if rest <= EPS and getattr(w.lane_pitch, "vblocks", ()):   # cea15 F24: 渡す場所に残った人は、今いる所から歩く
        end = home_pos(w, pid)
    t = rest / rate
    got = helping.plan_help(w, pid, phys, end, t)
    if got is None:
        return None
    k, cut = got
    seq = w.pickers[k].seq
    walk = geometry.field_distance(end, (seq[-1].x, seq[-1].y), w.field.H, w.lane_pitch) / phys.picker.walk_speed_mean
    return t + walk + min(room - rest, sum(b.mass for b in seq[cut:])) / rate


# ===== tick の頭 =====
def begin_tick(w: World, dt: float) -> None:
    """時計を進め、tick の頭の姿を控え、使い終えた覚えを消し、詰まりを見張る（(l2)(l4)(d1)(m3)）。"""
    tr = w.traffic
    assert tr is not None
    tr.tick += 1
    tr.dt = dt
    ks = {k for k in tr.at.values() if k is not None}
    tr.occ0 = {k: frozenset(occ(tr, k)) for k in ks}
    tr.waits = {q: v for q, v in tr.waits.items() if v[2] >= tr.tick - 1}
    tr.early.clear()
    tr.stand = {q: v for q, v in tr.stand.items() if w.robots[q].second}   # cea15 F20: 役を終えた台の覚えを消す
    _note_stood(w, tr)
    for q in list(tr.unloading):
        rq = w.robots[q]
        was = tr.unload_left.get(q, INF)                   # 降ろす秒は、始めた次の tick に控え、後は時計で減らす
        left = was - dt if was != INF else rq.busy_s       # （次の用が付いても、降ろし終えるまで、ふさぐ）
        away = geometry.distance(rq.pos, w.field.depot) > EPS
        if left <= EPS or away:                            # (d1) 降ろし終えた（次の荷役を始めた台も、場所は空ける）
            tr.unloading.discard(q)
            tr.unload_left.pop(q, None)
        else:
            tr.unload_left[q] = left
    _leave_queue(w, tr)
    _forget_jams(w, tr)
    for rid, book in tr.asking.items():                    # 荷役の途中の台は動かない（土台が drive を呼ばない）が、
        if w.robots[rid].busy_s > EPS:                     # 頼みは、用を済ませて出て行くまで続く（(p4) 戻る時）
            for pid, to in book.items():
                a = tr.ask.get(pid)
                if a is not None and a[0] == rid and a[1] == tr.tick - 1:
                    tr.ask[pid] = (rid, tr.tick, to)
    for rid, r in enumerate(w.robots):
        k = tr.at.get(rid)
        band = tr.rules.band(rid)
        for name in ("served", "contacts"):                # 受け渡した相手・よけてもらった人は、横を離れるまで
            seen: set[int] = getattr(tr, name).get(rid, set())
            for pid in list(seen):
                q = w.pickers[pid].pos
                if k is None or key_of(tr.rules, w.lane_pitch, q) != k or abs(q[1] - r.pos[1]) > band:
                    seen.discard(pid)
        # (h1) ③ 積んだ所は、台がその通路を出るか、次の用（相手・箱）に替わるまで覚える
        # （受け渡しの距離の手前で積む台は、積んだ所が、初めから横の範囲の外にある事がある）
        ld = tr.loaded.get(rid)
        if ld is not None and (k != ld[0] or r.target is not None or r.serving is not None):
            del tr.loaded[rid]
    _note_forced(w, tr)
    from . import use_record
    use_record.tick(w, tr)
    now = (sum(p.carried_kg + p.crate_kg for p in w.pickers), w.delivered_kg)
    if now != tr.prog:
        tr.prog, tr.prog_tick = now, tr.tick
    elif (tr.tick - tr.prog_tick) * dt > STALL_S:
        tr.stalled = True


def _note_stood(w: World, tr: TrafficState) -> None:
    """(h15) 相手の満杯を待って、通路の中で止まっている台を、tick の頭に控える（この tick に頼まれる台は、まだ入らない。
    見る台の番号の順でも替わらない）: 前の tick に動けたのに（荷役の途中でない）、行く手を持たない台。1 度控えたら、相手に
    付いて動く間も、通路と相手が同じなら続ける。行く手がこの通路を出る台（見込んだ場所が別の通路へ替わった時など）は、消す。"""
    now: dict[int, tuple[Key, int]] = {}
    for q, r in enumerate(w.robots):
        k, path = tr.at.get(q), tr.path.get(q)
        if k is None or r.phase is not R.TO_PICKUP or mate(r) is None or r.busy_s > EPS:
            continue
        still = q not in tr.busy0 and (path is None or path.tick < tr.tick - 1)
        out = path is not None and path.tick >= tr.tick - 1 and not path.ends_inside   # 行く手が枕地へ出る（この通路を出て行く）
        if still or (tr.stood.get(q) == (k, mate(r)) and not out):
            now[q] = (k, mate(r))
    tr.stood = now
    tr.busy0 = frozenset(q for q, r in enumerate(w.robots) if r.busy_s > EPS)


def _forget_jams(w: World, tr: TrafficState) -> None:
    """(h6)「道を空けようとして、ほかの台の横の手前で進めなかった人には頼まない（その台が動けば、頼める）」の覚えを、
    tick の頭で消す: 止めた台（jam_by）が 1 台でも、止めた時の位置から動いた（通路を出たのも動いた）時と、その人が
    自分の仕事で、控えた所から動いた時。どちらも無い間は、覚えを残す（頼めない。判断と采配の決め 2026-12-23）。
    道を空ける歩き・元の位置へ戻る歩き（_track が控えた人の位置を替える）は、自分の仕事に入れない。cea15 F33: 歩く途中で
    よけた人が、よけ始めた所（jam_home）までを歩き直す間も、入れない。"""
    for pid in list(tr.jam):
        me, cars = tr.jam_pos.get(pid, (None, ()))
        moved_car = any(geometry.distance(w.robots[q].pos, at) > EPS
                        for q, at in zip(tr.jam_by.get(pid, ()), cars))
        moved_me = me is None or geometry.distance(w.pickers[pid].pos, me) > EPS
        if moved_me and pid in tr.jam_home and _on_way_back(me, w.pickers[pid].pos, tr.jam_home[pid]):
            _track(tr, pid, w.pickers[pid].pos)
            moved_me = False
        if moved_car or moved_me:
            for book in (tr.jam, tr.jam_by, tr.jam_at, tr.jam_pos, tr.jam_home):
                book.pop(pid, None)


def _on_way_back(me: Coordinate, pos: Coordinate, home: Coordinate) -> bool:
    """cea15 F33: 同じ面の上で、pos が、よけた先 me と、よけ始めた所 home の間（両端を含む）にあるか。"""
    lo, hi = sorted((me[1], home[1]))
    return abs(pos[0] - me[0]) <= EPS and abs(pos[0] - home[0]) <= EPS and lo - EPS <= pos[1] <= hi + EPS


def _track(tr: TrafficState, pid: int, pos: Coordinate) -> None:
    """道を空ける歩き・元の位置へ戻る歩きで動いた人の、jam の控えの位置を、今の所に替える（覚えは消さない）。
    jam_at も替える: _leaving が、止めた台がその人から離れたかを見る所で、人の今の位置で測るため。"""
    if pid in tr.jam_pos:
        tr.jam_pos[pid] = (pos, tr.jam_pos[pid][1])
        tr.jam_at[pid] = pos[1]


def _note_forced(w: World, tr: TrafficState) -> None:
    """tick の頭の台の姿を控える。cars._go が moved を呼ばない間は、ここで、前の tick の動きを (m2) で見る。"""
    for rid, r in enumerate(w.robots):
        old = tr.seen.get(rid)
        if old is not None:
            tr.went_from[rid] = old[0]                     # 前の tick の頭にいた所（(h5) 頼み続ける間の見方）
        tr.seen[rid] = (r.pos, mate(r), r.target.pos[1] if r.target is not None else None)
        if old is not None and not tr.move_hook:
            _forced(w, tr, rid, old[0], r.pos, old[1], old[2])


def moved(w: World, tr: TrafficState, rid: int, before: Coordinate, after: Coordinate) -> None:
    """(m2) 台 rid が before から after へ動く時に、cars._go が、返す直前に呼ぶ（その時の人・箱の位置で見る）。"""
    tr.move_hook = True
    r = w.robots[rid]
    _forced(w, tr, rid, before, after, mate(r),
            r.target.pos[1] if r.target is not None else None)


def _forced(w: World, tr: TrafficState, rid: int, before: Coordinate, pos: Coordinate,
            partner: int | None, target_y: float | None) -> None:
    """(m2) 台が before から pos へ動いた 1 歩を、人・箱が横の範囲に入る・出る所で区切り、区間の真ん中ごとと、
    着いた所で確かめる（1 tick の間にまたいだ所も、見落とさない）。"""
    k = key_of(tr.rules, w.lane_pitch, pos)
    at = before
    if k is not None and key_of(tr.rules, w.lane_pitch, before) == k:
        y0, y1, band = before[1], pos[1], tr.rules.band(rid)
        ys = [w.pickers[q].pos[1] for q in people_in(w, tr, k)]
        ys += [g.pos[1] for g in w.ground if key_of(tr.rules, w.lane_pitch, g.pos) == k]
        cuts = sorted({e for y in ys for e in (y - band, y + band) if min(y0, y1) < e < max(y0, y1)}, reverse=y1 < y0)
        for a, b in zip([y0, *cuts], [*cuts, y1]) if cuts else ():
            if abs(b - a) > EPS:
                mid = (pos[0], (a + b) / 2.0)
                _forced_at(w, tr, rid, at, mid, partner, target_y)
                at = mid
    _forced_at(w, tr, rid, at, pos, partner, target_y)


def _forced_at(w: World, tr: TrafficState, rid: int, before: Coordinate, pos: Coordinate,
               partner: int | None, target_y: float | None) -> None:
    """(m2) 動いた台が、着いた所で、人・箱から 0.5 m を取れていたかを確かめ、取れていない人・箱を数える
    （0 のはず。通る 1 回に 1）。見ない相手は (h1) の 3 つ: 向かう相手（通り越さない時）／回収する箱と、
    それに並ぶ箱／受け渡した相手・積んだ所に残る箱から離れる向き。並ぶ台（(h11)）がいる時は、見ない相手も
    数える。partner・target_y は、動く前の、向かう相手と、回収する箱の y。"""
    ru = tr.rules
    for r in [w.robots[rid]]:
        k = key_of(ru, w.lane_pitch, pos)
        fp, fc = tr.forced.setdefault(rid, (set(), set()))
        y1, band = pos[1], ru.band(rid)
        near = {g.cid for g in w.ground
                if k is not None and key_of(ru, w.lane_pitch, g.pos) == k
                and abs(g.pos[1] - y1) <= band}
        fp.intersection_update({q for q in (people_in(w, tr, k) if k is not None else [])
                                if abs(w.pickers[q].pos[1] - y1) <= band})
        fc.intersection_update(near)
        if k is None or not ru.people or geometry.distance(before, pos) <= EPS:
            continue
        y0 = before[1] if key_of(ru, w.lane_pitch, before) == k else y1
        c = geometry.lane_center(k, w.lane_pitch)

        def passed(y: float) -> bool:
            return (y0 - y) * (y1 - y) < -EPS

        def leaving(y: float) -> bool:
            return abs(y1 - y) >= abs(y0 - y) - EPS and not passed(y)

        ppl = [q for q in people_in(w, tr, k) if abs(w.pickers[q].pos[1] - y1) <= band + EPS]
        crs = [g for g in w.ground
               if key_of(ru, w.lane_pitch, g.pos) == k and abs(g.pos[1] - y1) <= band + EPS]
        ys = [w.pickers[q].pos[1] for q in ppl] + [g.pos[1] for g in crs]
        cars = [q for q in occ(tr, k) if q != rid
                and any(abs(y - w.robots[q].pos[1]) <= ru.band(q) + EPS for y in ys)]
        if not cars:
            mine = {q for q in (partner, mate(r)) if q is not None}
            done = tr.served.get(rid, set())
            ppl = [q for q in ppl if not (
                (q in mine and not passed(w.pickers[q].pos[1]))
                or (q in done and leaving(w.pickers[q].pos[1])))]
            tgt = [y for y in (target_y, r.target.pos[1] if r.target is not None else None)
                   if y is not None]
            ld = tr.loaded.get(rid)
            crs = [g for g in crs if not (
                any(abs(g.pos[1] - ty) <= band + EPS for ty in tgt)
                or (ld is not None and ld[0] == k and abs(g.pos[1] - ld[1]) <= band + EPS
                    and leaving(g.pos[1])))]
        extra = sum(ru.sizes[q].width + ru.pass_gap for q in cars)
        if (ppl or crs) and judge(tr, rid, [w.pickers[q].pos[0] > c for q in ppl],
                                  [g.pos[0] > c for g in crs], extra) >= HARD_PERSON:
            tr.n_forced += len(set(ppl) - fp)
            tr.n_forced_crate += len({g.cid for g in crs} - fc)
            fp.update(ppl)
            fc.update(g.cid for g in crs)


# ===== 人の側（(h3)(p1)(p2)(p4)） =====
def _asked(tr: TrafficState, pid: int) -> tuple[int, int, float] | None:
    """人 pid への、今も生きている頼み (頼んだ台, tick, 行く先 y)（(p4)）。頼みは、台が前の tick に頼み直して
    いる間だけ生きる。頼んだ台が、もう通路を出て枕地にいて、行く手も持たない時（用を済ませて出て来た時）
    は、その tick で終わる（枕地へ出て空けた人は、乗り物がその枕地へ出て来るまで待つ）。"""
    a = tr.ask.get(pid)
    if a is None or a[1] < tr.tick - 1:
        return None
    path = tr.path.get(a[0])
    if tr.at.get(a[0]) is None and (path is None or path.tick < tr.tick - 1):
        return None
    return a


def jammed_for(tr: TrafficState, rid: int, pid: int) -> bool:
    """(h5)(p4) 台 rid から見て、人 pid が、ほかの台の横の手前で止められて歩けない（頼めない）か。歩けない（jam の
    覚えが在る間）でも、rid がもう pid に頼んでいて、止めている台がどれも、その人から離れる向きに動いている間（前の
    tick の頭から今の tick の頭までに、その人との縦の差が広がった台）は、頼める間に入れる（頼みを続け、向きを
    変えない）。止めている台が 1 台でも止まっている・近づいた（同じ所を行き来して、縮む向きの tick）なら、今までどおり
    頼めない。新しく頼む時（rid がまだ頼んでいない人）は、頼めない。覚え（jam）は、止めた台がどれも動かず、人も
    動かない間は残る（_forget_jams が tick の頭で消す。判断と采配の決め 2026-12-23。前の「進めなかった tick と、
    その次の tick は頼まない」は、これに置き替わった）。頼む台 rid 自身が止めた人は当たらない（文「ほかの台の横の
    手前で」）: 止めた台が rid だけなら頼める。ほかの台も止めていれば、その台が動くまで頼めない。"""
    by = [q for q in tr.jam_by.get(pid, ()) if q != rid]     # 「ほかの台の横の手前で」: 自分が止めた人には、自分は頼める
    if pid not in tr.jam or not by:
        return False
    if pid not in tr.asking.get(rid, {}):
        return True
    return not all(_leaving(tr, q, pid) for q in by)


def _leaving(tr: TrafficState, q: int, pid: int) -> bool:
    """台 q が、前の tick の頭から今の tick の頭までに、人 pid から離れた（縦の差が広がった）か。人 pid は、止められて
    歩けずにいるので、その位置は、止められた時の所（tr.jam_at）で見る。"""
    old, cur = tr.went_from.get(q), tr.seen.get(q)
    at = tr.jam_at.get(pid)
    if old is None or cur is None or at is None:
        return False
    return abs(cur[0][1] - at) > abs(old[1] - at) + EPS


def making_way(w: World, tr: TrafficState, rid: int, pid: int) -> tuple[float, float] | None:
    """(h9) ② 人 pid が、rid でない台のために、今 道を空けに歩いている途中なら (歩く先の y, 歩き終えるまでの秒)。
    着いた人・ほかの台の横の手前で進めない人（jam）・頼まれていない人は None。"""
    a = _asked(tr, pid)
    if a is None or a[0] == rid or tr.jam.get(pid, -9) >= tr.tick - 1:
        return None
    left = abs(a[2] - w.pickers[pid].pos[1])
    return (a[2], left / tr.rules.walk) if left > EPS else None



# ===== cea21 F21: 人の通れない所（人の値 w.lane_pitch の点 =「人もロボットも」）=====
def walk_ok(ru: Rules, lp: geometry.LanePitch, k: Key, y0: float, y1: float) -> bool:
    """人が通路 k を y0 から y1 へ畝に沿って歩いて、人の点を越えないか（cea21 F21）。垣根で点がある時だけ見る。"""
    return not (ru.kind == "aisle" and geometry._has_blocks(lp)
                and geometry._cut(geometry.lane_center(k, lp), y0, y1, lp))


def walk_ends(ru: Rules, lp: geometry.LanePitch, k: Key, y: float) -> tuple[float, ...]:
    """通路 k の y から、人が点を越えずに出られる枕地の y（0.0・H の順。cea21 F21）。点が無ければ (0.0, H)。
    「人もロボットも」の点は 1 つの通路に 1 つまで（21）なので、空にはならない。"""
    return tuple(e for e in (0.0, ru.height) if walk_ok(ru, lp, k, y, e))


def walk_clip(ru: Rules, lp: geometry.LanePitch, k: Key, y_from: float, y: float) -> float:
    """歩く先 y を、通路 k の y_from から人が点を越えずに行ける区間の中へ寄せる（cea21 F21。区間の端は、点から
    geometry._STEP_SIDE だけ内側）。点が無ければ y のまま。"""
    if walk_ok(ru, lp, k, y_from, y):
        return y
    lo, hi = 0.0, ru.height
    for b in geometry._lane_blocks(lp, k):
        if geometry._above(y_from, b):
            lo = max(lo, b + geometry._STEP_SIDE)
        else:
            hi = min(hi, b - geometry._STEP_SIDE)
    return min(max(y, lo), hi)


def dead_lane(w: World, k: Key | None) -> bool:
    """通路 k に台の点がある（行き止まりのある通路）か（cea21 F21 (r13) の記録の対象）。"""
    return (k is not None and w.traffic is not None and w.traffic.rules.kind == "aisle"
            and bool(geometry._lane_blocks(w.vehicle_pitch, k)))

def hold(w: World, pid: int, dt: float) -> bool:
    """よけて手を止めている間（(h3)）。True なら、この tick の dt を「よける」に数える。"""
    tr = w.traffic
    assert tr is not None
    p = w.pickers[pid]
    if tr.hold_s[pid] <= EPS or p.phase not in _STOPS:
        return False
    if p.phase is P.DEPOT_PUSH and depot_mod.walk_goal(w, pid) is None:   # cea15 F25-1: 拠点のそばで待つ・押している間
        return False
    if _asked(tr, pid) is not None:                        # (p4) 頼まれている間は、よける時間でも止まらない
        return False
    tr.hold_s[pid] = max(0.0, tr.hold_s[pid] - dt)
    p.phase_s[P.YIELD] += dt
    tr.yield_s[pid] += dt
    return True


def _walk_goal(w: World, pid: int, phys: PhysicsParams) -> tuple[Coordinate, float] | None:
    """この tick に人が歩く行き先と速さ（歩かない相は None）。cea21 F21: 渡す場所へ箱を持って歩く人（STEP_OUT。
    箱を持って歩く速さ）・元の場所へ空身で戻る人（STEP_BACK）も。"""
    p = w.pickers[pid]
    if w.haul is not None:                                 # cea14: 乗り物・置き場へ運ぶ、止まった乗り物を回る
        g = haul_mod.walk_goal(w, pid, phys)
        if g is not haul_mod.BASE:
            return g
    if p.phase is P.MOVING and p.i < len(p.seq):
        return (p.seq[p.i].x, p.seq[p.i].y), phys.picker.walk_speed_mean
    if p.phase is P.SELF_TO_DEPOT:
        return w.field.depot, kin.carry_speed(phys)
    if p.phase is P.SELF_RETURN and p.busy_s <= EPS:
        return (p.home if p.home is not None else p.pos), phys.picker.walk_speed_mean
    if p.phase is P.STEP_OUT and p.hand is not None:       # cea21 F21 (r4)
        return p.hand, kin.carry_speed(phys)
    if p.phase is P.STEP_BACK and p.home is not None:      # cea21 F21 (r4)
        return p.home, phys.picker.walk_speed_mean
    to = depot_mod.walk_goal(w, pid)                       # cea15 F25-1: 拠点を動かしに行く・元の場所へ戻る
    return None if to is None else (to, phys.picker.walk_speed_mean)


def person_hit(w: World, tr: TrafficState, pid: int, cur: Coordinate, nxt: Coordinate,
               dest: Coordinate | None = None) -> list[int]:
    """cur から nxt へ歩く人 pid を止める台（(p1)）。台の横の範囲へ、幅の式が破れる形で新しく入る・中にいて
    台の側へ寄る歩きを止める。離れる歩きは止めない。向かう相手・受け渡した相手は、0.5 m を取らずに近づいて
    よいが、機体の真横（中心 ± 全長 ÷ 2）へは、摘む人の体が入る時（畝間 ÷ 2 − 全幅 ÷ 2 ≥ 摘む人の端）だけ
    入れる。歩いて行く先 dest が台の向こう側にある相手は、ほかの人と同じに見る（ユーザー判断 2026-12-22）。"""
    ru = tr.rules
    k = key_of(ru, w.lane_pitch, nxt)
    if k is None:
        return []
    c = geometry.lane_center(k, w.lane_pitch)
    out = []
    for rid in occ(tr, k):
        r = w.robots[rid]
        yr, band, size = r.pos[1], ru.band(rid), ru.sizes[rid]
        dn = abs(nxt[1] - yr)
        if dn > band + EPS:
            continue
        inside = key_of(ru, w.lane_pitch, cur) == k and abs(cur[1] - yr) <= band + EPS
        over = (cur[1] - yr) * (nxt[1] - yr) < -EPS         # 1 歩で台の中心を過ぎる歩きは、離れる歩きでない
        if inside and not over and dn >= abs(cur[1] - yr) - EPS:
            continue                                       # 離れる・横だけの歩き
        ty = nxt[1]                                        # 歩いて行く先の y（ほかの通路・枕地なら、進む向きの端）
        if dest is not None:
            same = key_of(ru, w.lane_pitch, dest) == k
            ty = dest[1] if same else (ru.height if nxt[1] > cur[1] else 0.0 if nxt[1] < cur[1] else nxt[1])
        beyond = (ty - yr) * (cur[1] - yr) < -EPS
        near_p = [w.pickers[q].pos for q in people_in(w, tr, k)
                  if q != pid and abs(w.pickers[q].pos[1] - yr) <= band + EPS]
        near_c = [g.pos for g in w.ground
                  if key_of(ru, w.lane_pitch, g.pos) == k and abs(g.pos[1] - yr) <= band + EPS]
        ys = [nxt[1]] + [q[1] for q in near_p + near_c]
        cars = [q for q in occ(tr, k) if q != rid and (    # (h11) 同じ所・同じ人・箱の横に並ぶ台
            abs(w.robots[q].pos[1] - yr)
            <= (size.length + ru.sizes[q].length) / 2.0 + ru.pass_gap + EPS
            or any(abs(w.robots[q].pos[1] - y) <= ru.band(q) + EPS for y in ys))]
        loader = w.haul is not None and haul_mod.loading_to(w, pid, rid)   # cea14: その乗り物へ載せに来た人
        if (pid == mate(r) or loader) and not beyond and not cars:   # 向かう相手（並ぶ台がいれば、除かない）
            fits_beside = ru.pitch / 2.0 - size.width / 2.0 >= ru.e_work - EPS
            if dn < size.length / 2.0 - EPS and not fits_beside:
                out.append(rid)
            continue
        ppl = [q[0] > c for q in near_p]
        crs = [q[0] > c for q in near_c]
        extra = sum(ru.sizes[q].width + ru.pass_gap for q in cars)
        if judge(tr, rid, ppl + [nxt[0] > c], crs, extra) >= HARD_PERSON:
            out.append(rid)
    return out


def _others(w: World, tr: TrafficState, rid: int, k: Key, pid: int, y_car: float,
            y_end: float) -> list[cut_in.Thing]:
    """(p5) 台 rid の行く手（y_car → y_end）のそばに、もういる人（寄った端）・箱。(h1) の見ない相手は除く:
    向かう相手は、道がその手前か真横で終わる時だけ／受け渡した相手・積んだ所に残る箱は、離れる向きの時だけ／
    回収する箱と、それに並ぶ箱。"""
    ru = tr.rules
    r = w.robots[rid]
    c = geometry.lane_center(k, w.lane_pitch)
    band = ru.band(rid)
    d = 1.0 if y_end >= y_car else -1.0

    def behind(y: float) -> bool:
        return d * (y - y_car) <= EPS

    def seen(q: int) -> bool:
        y = w.pickers[q].pos[1]
        if q == mate(r):
            return d * (y_end - y) > EPS                    # 道が相手を通り越す時は、ほかの人と同じ
        return not (q in tr.served.get(rid, set()) and behind(y))

    out = [cut_in.Thing(w.pickers[q].pos[1], w.pickers[q].pos[0] <= c, ru.e_yield)
           for q in people_in(w, tr, k) if q != pid and seen(q)]
    spots = [ld[1] for ld in [tr.loaded.get(rid)]
             if ld is not None and ld[0] == k and behind(ld[1])]
    if r.target is not None and key_of(ru, w.lane_pitch, r.target.pos) == k:
        spots.append(r.target.pos[1])
    out += [cut_in.Thing(g.pos[1], g.pos[0] <= c, ru.e_crate) for g in w.ground
            if key_of(ru, w.lane_pitch, g.pos) == k
            and not any(abs(g.pos[1] - y) <= band + EPS for y in spots)]
    return out


def goes_past(y_car: float, y: float, y_end: float, band: float) -> bool:
    """(h1) ① 向かう相手（y にいる）を、台の道（y_car → y_end）が通り越すか。通り越す時は、横の範囲を離れる
    まで、ほかの人と同じに見る。"""
    d = 1.0 if y_end >= y_car else -1.0
    return d * (y - y_car) >= -band - EPS and d * (y_end - y) > EPS


def cut_hit(w: World, tr: TrafficState, pid: int, cur: Coordinate, nxt: Coordinate,
            dest: Coordinate, back: bool = False, askers: frozenset[int] = frozenset()) -> list[int]:
    """cur から nxt へ歩く人 pid を、行く手の手前で待たせる台（(p5)）。人が、進もうとしている台の行く手に、
    通れなくなる形で新しく入る時だけ、人が待つ時間 × 重み と、台が失う時間（cars.cut_loss）を比べる。
    back = 道を空けた後に元の位置へ戻る歩き（(p4): 乗り物が通り過ぎるまで、着いた所で待つ。比べない）。
    askers = 歩く途中で道を空けた人の、頼んだ台みな（(p4): 行く先へ着くまで、その台とは比べずに待つ）。
    道を空けた人は、向かう相手でも、台の道が自分を通り越す時（台が相手から離れて出る時）は、その台を見る。"""
    ru = tr.rules
    k = key_of(ru, w.lane_pitch, nxt)
    if k is None or not tr.path:
        return []
    from . import cars                                     # cars は core を読むので、ここで読む
    c = geometry.lane_center(k, w.lane_pitch)
    left = nxt[0] <= c
    out = []
    for rid, a in tr.path.items():
        r = w.robots[rid]
        size, band = ru.sizes[rid], ru.band(rid)
        y_car = r.pos[1]
        if tr.at.get(rid) != k:                            # 入口の台は、入口の y から（遠い端へ向かう）
            y_car = 0.0 if r.pos[1] <= EPS else ru.height
        yielded = back or rid in askers                    # (p4) 道を空けて、着いた所にいる人
        toward = mate(r) == pid and not (yielded and goes_past(y_car, cur[1], a.y_end, band))
        if a.k != k or a.tick < tr.tick - 1 or not cut_in.has_path(
                toward, r.busy_s > EPS, a.held, a.asked):
            continue
        if abs(a.y_end - y_car) <= EPS:                    # 道の終わりに着いた台（枕地へ出た台）は、行く手を持たない
            continue
        span = cut_in.ahead(y_car, a.y_end)
        others = _others(w, tr, rid, k, pid, y_car, a.y_end)
        def extra_at(y: float) -> float:
            """(w7)(h11) y に立つ人と、その組（向かいの物）のどれかが、横の範囲に入っている台の分。"""
            ys = [y] + [o.y for o in others if o.left != left and abs(o.y - y) <= 2.0 * band + EPS]
            return sum(ru.sizes[q].width + ru.pass_gap for q in occ(tr, k) if q != rid
                       and any(abs(w.robots[q].pos[1] - t) <= ru.band(q) + EPS for t in ys))

        def shut(y: float, cars_too: bool = True) -> bool:
            return cut_in.blocks(y, left, ru.e_yield, others, span, band, size.width, ru.pitch,
                                 ru.side, ru.gap, extra_at(y) if cars_too else 0.0)

        here = key_of(ru, w.lane_pitch, cur) == k
        enters = not (here and shut(cur[1])) and shut(nxt[1])
        if yielded and here:                               # (p4) 残った人・箱と通れない組に戻るなら待つ。着いた所が、
            enters = enters or (not shut(cur[1], False) and shut(nxt[1], False))   # 横に並ぶ台のために通れない時も
        if not enters:
            continue
        if yielded:                                        # (p4) 道を空けた人は、比べずに、着いた所で待つ
            out.append(rid)
            continue
        solo = cut_in.is_solo(size.width, ru.e_yield, ru.pitch, ru.side, ru.gap,
                               extra_at(nxt[1]))
        at_dest = key_of(ru, w.lane_pitch, dest) == k and shut(dest[1])
        where = cut_in.where_to_compare(at_dest, solo)
        spot = dest[1] if where is cut_in.Where.DEST else nxt[1]
        d = 1.0 if a.y_end >= y_car else -1.0
        if d * (spot - y_car) < -EPS:                      # 台の中心より後ろ（まだ横の範囲の中）は、比べずに、
            out.append(rid)                                # 台が横の範囲から出るまで待つ（(p5) の終わりの文）
            continue
        if key_of(ru, w.lane_pitch, dest) == k:            # 歩いて行く先（外なら、歩いて出る端）
            ty = dest[1]
        else:
            ty = ru.height if nxt[1] > cur[1] else 0.0 if nxt[1] < cur[1] else nxt[1]
        wait = cut_in.person_wait_s(y_car, spot, a.y_end, d, band, ru.speeds[rid], a.ends_inside,
                                    a.task_s, a.start_s, cur[1], ty)
        loss = 0.0 if where is cut_in.Where.STUCK else cars.cut_loss(w, tr, rid, pid, spot, left)
        if cut_in.cut_in(where, wait, ru.weight, loss) is cut_in.Act.HOLD:
            out.append(rid)
    return out


def _lost(w: World, tr: TrafficState, pid: int, dt: float, way: bool) -> None:
    """人が、乗り物のために失った秒を数える（(p2)(m1)。相は進めない。数え方は use_record）。"""
    from . import use_record                               # use_record は core を読むので、ここで読む
    use_record.person_lost(w, tr, pid, dt, way)


def _still_passing(w: World, tr: TrafficState, pid: int) -> bool:
    """ロボットを待って立つ人 pid が、道を空けた後、着いた所でまだ待つか（(p4) の戻る時）。頼んだ台が、
    横の範囲にいる間と、これから横を通る間（進む範囲が、その人の横の範囲に届く間）は真。通り過ぎて、差が
    横の範囲を超えた時と、進む範囲がその人の手前で終わる時は偽。自分へ向かう台は、道が自分を通り越す時だけ見る。"""
    a = tr.ask.get(pid)
    y = w.pickers[pid].pos[1]
    k = key_of(tr.rules, w.lane_pitch, w.pickers[pid].pos)
    if a is None or k is None:
        return False
    rid, r = a[0], w.robots[a[0]]
    band = tr.rules.band(rid)
    if mate(r) == pid:
        to = tr.path.get(rid)
        if to is None or to.k != k or not goes_past(r.pos[1], y, to.y_end, band):
            return False
    if tr.at.get(rid) == k and abs(r.pos[1] - y) <= band + EPS:
        return True
    path = tr.path.get(rid)
    if (path is None or path.k != k or path.tick < tr.tick - 1
            or not cut_in.has_path(False, r.busy_s > EPS, path.held, path.asked)):
        return False
    y_car = r.pos[1]
    if tr.at.get(rid) != k:                                # 入口の台は、入口の y から
        y_car = 0.0 if r.pos[1] <= EPS else tr.rules.height
    lo, hi = min(y_car, path.y_end) - band, max(y_car, path.y_end) + band
    return lo - EPS <= y <= hi + EPS


def blocked(w: World, pid: int, phys: PhysicsParams, dt: float) -> bool:
    """人 pid が、乗り物のために歩けない・道を空けるか（True なら相を進めない）。
    1. 道を空けるよう頼まれている人は、渡された行く先へ歩き、着いたら待つ（(p4)）。
    2. 頼まれなくなったら、元の位置へ戻る。歩いて行く先のある人は、戻らずにそこへ向かう。
    3. この tick の歩きが、台の横の範囲に、幅の式が破れる形で入るなら、手前で待つ（(p1)）。
    ロボットを待っている人は、1・2 で動いても False（待ちのまま数える）。"""
    tr = w.traffic
    assert tr is not None
    if not tr.rules.people:
        return False
    p = w.pickers[pid]
    if p.phase in (P.DONE, P.EXCHANGING) or p.rest_remaining_s > 0.0:
        return False
    v = phys.picker.walk_speed_mean
    waiting = p.phase is P.WAITING
    a = _asked(tr, pid)
    goal = _walk_goal(w, pid, phys)
    if goal is None or (pid in tr.way and tr.way[pid][1] != goal[0]):      # 行く先に着いた・変わった
        tr.way.pop(pid, None)
    if a is not None:
        cars, asked = tr.way[pid][2:] if pid in tr.way else (frozenset[int](), frozenset[int]())
        again = a[0] in cars                               # 行く先へ着くまで、同じ台のためには 1 回
        tr.displaced.setdefault(pid, p.pos)
        if goal is not None:
            tr.way[pid] = (a[0], goal[0], cars, asked | {a[0]})
        kp = key_of(tr.rules, w.lane_pitch, p.pos)
        ty = a[2] if kp is None else walk_clip(tr.rules, w.lane_pitch, kp, p.pos[1], a[2])   # cea21 F21 (r2)
        move = max(-v * dt, min(v * dt, ty - p.pos[1]))
        if abs(move) > EPS:
            nxt = (p.pos[0], p.pos[1] + move)
            by = [q for q in person_hit(w, tr, pid, p.pos, nxt, (p.pos[0], ty)) if q != a[0]]
            if by:
                tr.jam[pid] = tr.tick
                tr.jam_by[pid] = tuple(by)
                tr.jam_at[pid] = p.pos[1]
                tr.jam_pos[pid] = (p.pos, tuple(w.robots[q].pos for q in by))
            else:                                          # 1 歩でも動いた人だけ、空けた人に数える
                from . import use_record
                tr.n_step_back += 0 if again else use_record.step_back(w, tr, pid)
                if pid in tr.way:
                    tr.way[pid] = (*tr.way[pid][:2], cars | {a[0]}, tr.way[pid][3])
                p.travel_m += abs(move)
                p.pos = nxt
                _track(tr, pid, nxt)
                if dead_lane(w, kp):                       # cea21 F21 (r13): 行き止まりのある通路で、よけて歩いた道のり
                    ep = tr.aside_ep.get(pid, 0.0) + abs(move)
                    tr.aside_ep[pid] = ep
                    tr.aside_m += abs(move)
                    tr.aside_max_m = max(tr.aside_max_m, ep)
        if waiting:
            return False
        _lost(w, tr, pid, dt, True)
        return True
    if pid in tr.displaced and goal is not None:
        if pid in tr.jam:                                  # cea15 F33: よけられなかった人が、歩き直す
            tr.jam_home[pid] = tr.displaced[pid]
        del tr.displaced[pid]
        tr.aside_ep.pop(pid, None)                         # cea21 F21 (r13): 1 回のよけの終わり
    if pid in tr.displaced:
        home = tr.displaced[pid]
        move = max(-v * dt, min(v * dt, home[1] - p.pos[1]))
        nxt = (p.pos[0], p.pos[1] + move)
        if waiting and _still_passing(w, tr, pid):         # よける時間が無い人は、台が横を通り過ぎるまで待つ
            return False
        hit = person_hit(w, tr, pid, p.pos, nxt, home) or cut_hit(w, tr, pid, p.pos, nxt, home, True)
        if hit:
            if waiting:
                tr.blocked_tick[pid] = tr.tick
            else:
                tr.back_by[pid] = (tr.tick, tuple(hit))    # 一覧 113: (h10) の「待たせる」に数える（early._keeps_waiting）
        else:
            p.travel_m += abs(move)
            p.pos = nxt
            if abs(nxt[1] - home[1]) <= EPS:
                p.pos = home
                del tr.displaced[pid]
                tr.aside_ep.pop(pid, None)                 # cea21 F21 (r13)
            _track(tr, pid, p.pos)
        if waiting:
            return False
        _lost(w, tr, pid, dt, True)
        return True
    if goal is None:
        return False
    nxt, _ = kin.advance(p.pos, goal[0], w.field.H, goal[1] * dt, w.lane_pitch)
    askers = tr.way[pid][3] if pid in tr.way else frozenset[int]()   # 頼んだ台みな（(p4)）
    by = (person_hit(w, tr, pid, p.pos, nxt, goal[0])
          or cut_hit(w, tr, pid, p.pos, nxt, goal[0], askers=askers))
    if not by:
        return False
    if w.haul is not None and haul_mod.detour(w, pid, by):   # cea14 §2.7 の 8: 止まった乗り物の向こうへは、枕地を回る
        return False
    tr.blocked_by[pid] = (tr.tick, tuple(by))
    _lost(w, tr, pid, dt, not askers.isdisjoint(by))       # 頼んだ台を待つ秒は、道を空けて失った秒
    return True


def home_pos(w: World, pid: int) -> Coordinate:
    """自分で運ぶ人の、戻る先（道を空けて歩いている間は、歩く前の位置。cea15 F25-1: 拠点を動かしている間は、呼ばれた時の場所）。"""
    tr = w.traffic
    assert tr is not None
    if w.pickers[pid].phase is P.DEPOT_PUSH:
        return w.depot_run.home
    return tr.displaced.get(pid, w.pickers[pid].pos)


def drop_pos(w: World, pid: int) -> Coordinate:
    """箱を置く所（(p3)）: 通路の中の台の横の範囲と、向かいの箱と組になって箱だけで通れなくなる所
    （その箱から 横の範囲 × 2 以内）を避け、畝に沿っていちばん近い所へずらす。同じ近さなら奥
    （拠点の y から遠い方）。ずらした先が通路の端を越える側は、邪魔にならない機体（rules.drop_out）なら、その
    枕地の線の上（x は、その人の畝の真ん中）も候補。置ける所が無ければ、今の位置（数える）。
    cea15 F24: ロボットの通れない所の向こうへは、ずらさない（ロボットが取りに来られる側に置く）。"""
    tr = w.traffic
    assert tr is not None
    p = w.pickers[pid]
    ru = tr.rules
    k = key_of(ru, w.lane_pitch, p.pos)
    if not ru.people or k is None or not ru.sizes:
        return p.pos
    c = geometry.lane_center(k, w.lane_pitch)
    right = p.pos[0] > c
    band = max(ru.band(q) for q in range(len(ru.sizes)))
    width = ru.sizes[0].width
    pair_bad = not vehicle.passes(width, ru.e_crate, ru.e_crate, ru.pitch, ru.side, ru.gap)
    shut = [(r.pos[1] - band, r.pos[1] + band) for r in w.robots
            if key_of(ru, w.lane_pitch, r.pos) == k]                       # ① 台の横の範囲
    if pair_bad:                                                           # ② 向かいの箱と組になる所
        shut += [(g.pos[1] - 2.0 * band, g.pos[1] + 2.0 * band) for g in w.ground
                 if key_of(ru, w.lane_pitch, g.pos) == k and (g.pos[0] > c) != right]

    y0, depot_y = p.pos[1], w.field.depot[1]
    vp = w.vehicle_pitch

    def over(y: float) -> bool:                            # cea15 F24: 今の位置から y へは、点を越える
        return geometry._has_blocks(vp) and geometry._cut(c, y0, min(max(y, 0.0), ru.height), vp)

    def ok(y: float) -> bool:
        return (EPS < y < ru.height - EPS and not over(y)
                and not any(lo - EPS <= y <= hi + EPS for lo, hi in shut))

    if ok(y0):
        return p.pos
    tips = [y for lo, hi in shut for y in (lo - DROP_CLEAR, hi + DROP_CLEAR)]
    edges = [y for y in tips if ok(y)]
    if ru.drop_out:                                        # 端を越える側は、枕地の線の上（0 か 畝の長さ）
        edges += [min(max(y, 0.0), ru.height) for y in tips
                  if (y <= EPS or y >= ru.height - EPS) and not over(y)]
    if not edges:
        tr.n_drop_nowhere += 1
        return p.pos
    y = min(edges, key=lambda e: (round(abs(e - y0), 6), -abs(e - depot_y)))
    tr.n_drop_shift += 1
    tr.drop_shift_m += abs(y - y0)
    if y <= EPS or y >= ru.height - EPS:                   # 畝の端の先は、その人の畝の真ん中
        return (c + (ru.pitch if right else -ru.pitch) / 2.0, 0.0 if y <= EPS else ru.height)
    return (p.pos[0], y)


# ===== 拠点（(d1)(d2)。仕組み 2: 来た順） =====
def _leave_queue(w: World, tr: TrafficState) -> None:
    """(d2) 待つ間に呼び戻された台（拠点へ向かっていない台）を、待つ順から外す。cea15 F25-1: 拠点が動いて、置いて行かれた台も
    外す（新しい場所に着いた時に、また並ぶ）。"""
    moves = w.depot_run is not None
    for q in [q for q in tr.depot_q if w.robots[q].phase is not R.TO_DEPOT
              or (moves and geometry.distance(w.robots[q].pos, w.field.depot) > 1e-6)]:
        tr.depot_q.remove(q)
        tr.depot_arr.pop(q, None)


def _sooner(w: World, tr: TrafficState, rid: int, now: float) -> bool:
    """(d2) 台 rid より先に、この tick のうちに拠点へ着く台が、まだ動いていないか（結果を、台を動かす順に
    よらなくする）。見るのは、拠点へ向かっていて、tick の頭の位置から動いていない台。着く時刻は、tick の
    頭の位置からの道のり ÷ 速さ。降ろす時間（1 箱 10 s）は 1 tick より長いので、先の台がいれば、後の台は
    この tick には降ろし始められない。"""
    if tr.depot_arr.get(rid, (tr.tick, now))[0] != tr.tick:
        return False                                       # 前の tick から待っている台は、もう先にいる
    for q, r in enumerate(w.robots):
        old = tr.seen.get(q)
        v = tr.rules.speeds[q]
        if (q == rid or r.phase is not R.TO_DEPOT or q in tr.depot_q or q in tr.unloading
                or old is None or geometry.distance(old[0], r.pos) > EPS or v <= 0.0):
            continue
        eta = geometry.field_distance(r.pos, w.field.depot, w.field.H, w.vehicle_pitch) / v
        if eta < now - EPS or (abs(eta - now) <= EPS and q < rid):
            return True
    return False


def depot_arrive(w: World, rid: int, left: float) -> None:
    """拠点に着いた台 rid（この tick の残りは left）を、待つ順に入れる。もう入っていれば、何もしない。cea15 F25-1: 拠点が閉じて
    いる間に着いた台も、着いた時に入れる（開いた後は、着いた順に降ろす）。"""
    tr = w.traffic
    assert tr is not None
    _leave_queue(w, tr)                                    # 配車は begin_tick の後なので、ここでも見る
    if rid not in tr.depot_q:
        tr.depot_q.append(rid)
        tr.depot_arr[rid] = (tr.tick, tr.dt - left)
        tr.depot_q.sort(key=lambda q: (tr.depot_arr[q], q))    # (d2) 着いた時刻の順（同じなら番号の順）


def depot_wait(w: World, rid: int, left: float) -> float | None:
    """拠点に着いた台 rid が、降ろし始めるまでに待つ秒（この tick の残りは left）。この tick に降ろせなければ None。
    cea15 F25-1: 前の台が降ろし終える時に、押す人がもう拠点に着いていれば（閉じている）、降ろし始めない。"""
    tr = w.traffic
    assert tr is not None
    now = tr.dt - left
    depot_arrive(w, rid, left)
    if _sooner(w, tr, rid, tr.depot_arr[rid][1]):                           # この tick に、先に着く台がまだ動いていない
        tr.depot_wait_s[rid] += left
        tr.n_depot_waits += int(tr.cause.get(rid, ("", -9)) != ("depot", tr.tick - 1))
        tr.cause[rid] = ("depot", tr.tick)
        return None
    others = [q for q in tr.unloading if q != rid]
    need = len(others) - tr.rules.depot_spots + 1 + tr.depot_q.index(rid)
    wait = 0.0
    if need > 0:
        frees = sorted(tr.unload_left.get(q, INF) for q in others)
        wait = max(0.0, frees[need - 1] - now) if need - 1 < len(frees) else INF
    first = tr.cause.get(rid, ("", -9)) != ("depot", tr.tick - 1)
    if (wait < left - EPS or wait <= EPS) and depot_mod.wait_s(w, left - wait) <= EPS:
        tr.depot_q.remove(rid)
        tr.depot_arr.pop(rid, None)
        tr.unloading.add(rid)
        tr.unload_left[rid] = INF
        if wait > EPS:
            tr.depot_wait_s[rid] += wait
            tr.n_depot_waits += int(first)
        return wait
    tr.depot_wait_s[rid] += left
    tr.n_depot_waits += int(first)
    tr.cause[rid] = ("depot", tr.tick)
    return None


# ===== 記録 =====
def took_back(w: World, rid: int, s: float) -> None:
    """一覧 112: 台 rid が、この tick に止められた後、受け渡しの距離の中にいて、受け渡しを始めた（agents._pickup）。
    止められた後の秒 s は、満杯を待つ秒・交換の秒に入るので、この tick に混雑の待ちへ数えた秒から外す。
    全部外した時は、止まった 1 回も数えない（回数・cause・person_wait の覚えを、数える前に戻す）。"""
    tr = w.traffic
    assert tr is not None
    got = tr.lost_now.pop(rid, None)
    if got is None or got[0] != tr.tick or s <= EPS:
        return
    _, cause, lost, first, cause0, memo0 = got
    back = min(s, lost)
    book = {"aisle": tr.aisle_wait_s, "car": tr.vehicle_wait_s}.get(cause, tr.person_wait_s)
    book[rid] -= back
    if cause == "aisle" and w.robots[rid].was_second:    # cea15 F20: 入口の待ちの内訳も、同じだけ戻す
        w.robots[rid].aisle_wait_after_second_s -= back
    if lost - back > EPS:
        return                                             # 受け渡しの前に、まだ止められていた秒がある: 1 回のまま
    if cause0 is None:
        tr.cause.pop(rid, None)
    else:
        tr.cause[rid] = cause0
    if cause == "aisle":
        tr.n_aisle_waits -= int(first)
    elif cause == "car":
        tr.n_vehicle_waits -= int(first)
    else:
        memo = tr.plan.setdefault(rid, {})
        tr.n_person_waits -= int(memo0 != tr.tick - 1)
        if memo0 is None:
            memo.pop("person_wait", None)
        else:
            memo["person_wait"] = memo0


def handed(w: World, rid: int, pid: int) -> None:
    """受け渡した相手を控える（(h1) の ③）。"""
    tr = w.traffic
    assert tr is not None
    tr.served.setdefault(rid, set()).add(pid)
    from . import use_record
    use_record.handed(tr, rid, pid)


def passed(w: World, rid: int, pid: int) -> None:
    """cea15 F29 (1): 訪ねたが満杯でなく、受け取らずに離れる相手を控える。離れる向きの扱いは、受け渡した相手と同じ（(h1) の ③）。
    受け渡しの回数には入れない（引き返しの列は tr.served も読むので、用を済ませて出た側に数える）。"""
    tr = w.traffic
    assert tr is not None
    tr.served.setdefault(rid, set()).add(pid)


def loaded_at(w: World, rid: int, pos: Coordinate) -> None:
    """箱を積んだ所を控える（(h1) の ③）。"""
    tr = w.traffic
    assert tr is not None
    k = key_of(tr.rules, w.lane_pitch, pos)
    if k is not None:
        tr.loaded[rid] = (k, pos[1])


def early_wait(w: World, rid: int) -> float:
    """満杯前に出た台が、この tick に、入ってよい時・満杯を待った秒（読んだら消える）。"""
    tr = w.traffic
    assert tr is not None
    return tr.early.pop(rid, 0.0)


def stats(w: World) -> TrafficStats | None:
    tr = w.traffic
    if tr is None:
        return None
    n = max(1, len(w.pickers))
    size = tr.rules.sizes[0] if tr.rules.sizes else vehicle.Size(0.0, 0.0)
    c = tr.carts or CartJam(False, False, [], [])          # cea15 F26-1: 手押し運搬車の待ちも、同じ列に足す
    return TrafficStats(
        vehicle_width_m=size.width, vehicle_length_m=size.length, one_lane=tr.rules.one_lane,
        aisle_wait_s=sum(tr.aisle_wait_s) + c.lane_wait_s, n_aisle_waits=tr.n_aisle_waits + c.n_lane_waits,
        person_wait_s=sum(tr.person_wait_s), n_person_waits=tr.n_person_waits,
        vehicle_wait_s=sum(tr.vehicle_wait_s), n_vehicle_waits=tr.n_vehicle_waits,
        depot_wait_s=sum(tr.depot_wait_s) + c.depot_wait_s, n_depot_waits=tr.n_depot_waits + c.n_depot_waits,
        n_yield=sum(tr.n_yield),
        yield_per_picker_s=sum(tr.yield_s) / n, person_block_per_picker_s=sum(tr.person_block_s) / n,
        n_person_blocks=tr.n_person_blocks, n_step_back=tr.n_step_back,
        make_way_per_picker_s=sum(tr.make_way_s) / n, n_forced=tr.n_forced,
        n_forced_crate=tr.n_forced_crate,
        n_detour=tr.n_detour, n_retreat=tr.n_retreat, n_retreat_served=tr.n_retreat_served,
        n_drop_shift=tr.n_drop_shift, drop_shift_m=tr.drop_shift_m, n_drop_nowhere=tr.n_drop_nowhere,
        max_in_segment=tr.max_in_segment, stalled=tr.stalled)
