"""満杯予測（予測型配車の核）。純関数。

現クレートが満杯になる残り時間 ≈ (残り容量) / 推定 rate。樹間移動は近似で無視（DES と同じ近似）。
rate の出どころ（平均/真値/履歴）は policy が決める＝この関数は rate を受け取るだけ。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import helping                                       # cea15 F15: 手伝い先の見込み
from . import kinematics as kin
from .kinematics import EPS
from .state import P, PickerRT, World


def time_to_full(p: PickerRT, box_kg: float, rate_kg_s: float) -> float:
    """現クレートが満杯になるまでの残り時間 [s]（rate≤0 は ∞）。"""
    if rate_kg_s <= 0.0:
        return float("inf")
    return max(0.0, (box_kg - p.crate_kg) / rate_kg_s)


@dataclass(frozen=True)
class Forecast:
    """満杯前の作業者の、次にロボットが要る時刻と場所の見込み（cea15）。"""
    dt: float                   # 今から、箱が満杯になる（または摘む物が尽きる）までの秒。ロボットが要らなければ inf
    place: Coordinate           # その時に作業者がいる場所の見込み
    last: bool                  # 満杯にならずに、摘む物が尽きて終わる箱（最後の端数の箱）か
    after: tuple[float, Coordinate] | None = None   # cea15 F19: 今の箱の次が最後の端数の箱なら、その箱が尽きる（今からの秒, 場所）。forecast(two=True) の時だけ出す



_MAX_UNITS = 64                 # 見込みが先へたどる収穫単位の数の上限（箱 1 つで越える単位は、ふつう 1〜2）


def _help_hop(w: World, phys: PhysicsParams, pid: int, at: Coordinate,
              after_s: float) -> tuple[Coordinate, Coordinate] | None:
    """作業者 pid が、今から after_s 秒後に at で単位を摘み終えた時の、手伝い先の範囲（cea15 F15）。

    返すのは（歩いて行く端 = 相手の列の最後の房の場所, 摘み終える端 = 分け目の房の場所）。手伝いなしの世界（既定）、
    最後の箱を出した人、手伝う相手がいない時は None。条件は agents._claim_or_finish と同じ、選び方は実際の手伝い
    （helping.try_help）と同じ関数（helping.plan_help）。ほかの人は、after_s 秒の間、今の進む速さで摘み進むと見る。
    """
    if not helping.may_help(w, pid, phys):
        return None
    got = helping.plan_help(w, pid, phys, at, after_s)
    if got is None:
        return None
    k, cut = got
    seq = w.pickers[k].seq
    return (seq[-1].x, seq[-1].y), (seq[cut].x, seq[cut].y)


def _next_unit(w: World, phys: PhysicsParams, pid: int, end: Coordinate, group: int | None,
               seen: set[int]) -> tuple[int, bool, int | None] | None:
    """見込みで、作業者 pid が end の次に取る単位の（番号, 遠い端から入るか, 取った後の組）。無ければ None。台帳は変えない。

    取り方は、実際の取り方（agents._claim_unit）と同じ: 自分の組の空いた単位のうち、いちばん近い物。cea15 F27: 区域固定で
    手伝いに移れる人は、自分の組の単位が尽きたら、ほかの組の空いた単位から選び、その組に移る。
    """
    skip = frozenset(seen)
    got = w.board.nearest(end, w.field, w.lane_pitch, group, skip)
    if got is None and group is not None and helping.may_help(w, pid, phys):
        got = w.board.nearest(end, w.field, w.lane_pitch, None, skip)
        group = w.board.owner[got[0]] if got is not None else group
    return None if got is None else (*got, group)


def _bunch_left(p: PickerRT) -> bool:
    """作業者の今の列に、摘む房が残っているか（cea15 F16）。今の房の残りか、今の房より先の房。

    agents.more_to_pick の、今の単位の分と同じ判定（箱が満杯になった時、今の房の番号 i は、まだ進んでいない）。
    房の重さは、有るか無いかにだけ使う。量は見込みに入れない。
    """
    return p.pick_left > EPS or p.i + 1 < len(p.seq)


def _gap_share(w: World) -> float:
    """房の間 1 つ分の長さに ρ を掛けた量が、房 何個分かの逆数（cea15 F9）。(B − U) ÷ B。B = 畑の房の数、U = 房のある単位の数。

    ρ（w.yield_per_m）は「全部の房の質量 ÷ 単位ごとの先頭の房〜末尾の房の道のりの合計」。房 n 個の単位の道のりは、
    房の間 n − 1 個なので、ρ × 房の間 = 房 B ÷ (B − U) 個分。今の房の残りを別に数える時は、この割合を掛けて、
    房の間 1 つ = 房 1 個分に直す（掛けないと、単位の頭で 1 房多く数える）。房の数だけを使い、重さは使わない。
    """
    if w.board is None:
        return 1.0
    bunches = sum(len(u.bunches) for u in w.board.units)
    units = sum(1 for u in w.board.units if u.bunches)
    return (bunches - units) / bunches if bunches > 0 else 1.0


def _mean_bunch(p: PickerRT) -> float:
    """作業者の今の列の、房 1 つの平均の重さ [kg]（cea15 F19。列が空なら 0）。"""
    return sum(b.mass for b in p.seq) / len(p.seq) if p.seq else 0.0


def _end_after(w: World, phys: PhysicsParams, pid: int, rate_kg_s: float, t: float, end: Coordinate,
               rest: float, seen: set[int], helped: bool) -> tuple[float, Coordinate] | None:
    """cea15 F19 (1): 作業者 pid の今の箱が、今から t 秒で満杯になった後、次の箱が最後の端数の箱になるなら、その箱が
    尽きる（今からの秒, 場所）。ならなければ None。純関数（台帳は変えない）。

    end・rest・seen・helped は、forecast が満杯の所で持っていた値: 今の単位の終わりの場所、今の単位の満杯の後の残り
    [kg]（平均の収量で見た量）、見込みが既にたどった単位、手伝い先を見込んだか。量と歩きは forecast と同じ見方。
      1. 交換の時間（phys.robot.exchange_time）を足し、空き = 箱の容量 で続ける。
      2. 今の単位の残りが空き以上なら、次の箱も満杯になる（None）。足りなければ、単位の終わりまで摘む。
      3. 最寄りの空き単位（UnitBoard.nearest。seen は選ばない）の近い端へ歩き、その単位の量（平均の収量 × 長さ）が
         空き以上なら、次の箱も満杯になる（None）。足りなければ、摘み切って、次の空き単位へ続ける。
      4. 空き単位が無い時: forecast が手伝い先を見込んでいなければ、手伝い先を見込む（_help_hop）。あれば、手伝いへ
         移る（None。移る人には 2 台めを出さない。要件 (7)）。
      5. 移らなければ、摘む物が尽きる。箱に入る量が、今の列の房 1 つの平均の重さ以下なら、最後の房の残りを満杯の箱に
         載せる（15-8）と見る（None）。より多ければ、その時刻と、最後の単位の終わりの場所を返す。
    収穫単位を上限（_MAX_UNITS）までたどっても尽きなければ None。
    """
    p = w.pickers[pid]
    lanes, H = w.lane_pitch, w.field.H
    walk = phys.picker.walk_speed_mean
    group = w.group_of(pid)
    space = w.box_kg
    t += phys.robot.exchange_time                        # 1. 箱を替える
    if space <= rest + EPS:
        return None                                      # 2. 今の単位の残りで、次の箱も満杯になる
    t += rest / rate_kg_s
    space -= rest
    skip = set(seen)
    for _ in range(_MAX_UNITS):
        found = _next_unit(w, phys, pid, end, group, skip)
        if found is None:
            if not helped and _help_hop(w, phys, pid, end, t) is not None:
                return None                              # 4. 手伝いへ移る
            if w.box_kg - space <= _mean_bunch(p) + EPS:
                return None                              # 5. 最後の房の残りを、満杯の箱に載せると見る
            return t, end
        k, rev, group = found
        skip.add(k)
        unit = w.board.units[k]
        start, nxt = (unit.far, unit.near) if rev else (unit.near, unit.far)
        t += geometry.field_distance(end, start, H, lanes) / walk    # 3. 次の単位の近い端へ歩く
        have = w.yield_per_m * geometry.field_distance(start, nxt, H, lanes)
        if space <= have + EPS:
            return None                                  # 3. 次の単位で、次の箱も満杯になる
        t += have / rate_kg_s
        space -= have
        end = nxt
    return None


def serving_goal(w: World, pid: int) -> Coordinate | None:
    """作業者 pid を担当して向かっているロボットの行き先（cea21）。担当がいない・行き先を持たない時は None。

    行き先（RobotRT.goal）は、満杯前に出たロボットだけが持つ。渡す場所を決める時に「ロボットの来る側」として使う。
    """
    for r in w.robots:
        if r.serving == pid and not r.second:              # cea21 F21 (r8): 2 台めの役の台は飛ばす
            return r.goal
    return None


def hand_for(w: World, pid: int, place: Coordinate) -> Coordinate:
    """作業者 pid が place で箱を作った時の、渡す場所（cea21。計画 §2.1 (e)1）。ロボットが place に入れるなら place。

    実際の動き（agents）と見込み（forecast）が同じ決まりを使うための、ただ 1 つの出所。
    """
    return geometry.handover_toward(place, w.field.H, w.vehicle_pitch, serving_goal(w, pid))


def forecast(w: World, phys: PhysicsParams, pid: int, rate_kg_s: float, two: bool = False) -> Forecast:
    """作業者 pid の箱が次に要るロボットの時刻と場所の見込み（cea21）。純関数。

    土台の見込み（_forecast）を、通れない所に合わせて直す（計画 §2.1 (f)）。通れない所が無い世界では _forecast のまま。
      - 段差へ箱を運んでいる人（STEP_OUT）: 渡す場所に着くまでの秒と、渡す場所。
      - 見込みの場所にロボットが入れない時: 場所を渡す場所に替え、そこまで箱を持って歩く秒を足す。
    段差で交換している人・段差から戻っている人の分は、_forecast が元の場所から見込む。
    two（cea15 F19 の 2 箱先の見込み）は _forecast へ渡す。
    cea21 F21 (r7): 上の 2 つの枝も、two なら after を出す。after の場所（次の箱が尽きる所）にロボットが入れない
    時は、渡す場所に替え、そこまで箱を持って歩く秒を足す（3 つの枝とも。通れない所が無い世界では何も変えない）。
    """
    p = w.pickers[pid]
    lanes, H = w.lane_pitch, w.field.H
    if p.phase is P.STEP_OUT and p.hand is not None:
        left = geometry.field_distance(p.pos, p.hand, H, lanes)
        t1 = left / kin.carry_speed(phys)
        nxt = None
        if two and p.home is not None:                   # cea21 F21 (r7): 渡して、元の場所へ戻り、そこから次の箱
            back = geometry.field_distance(p.hand, p.home, H, lanes) / phys.picker.walk_speed_mean
            nxt = _fix_after(w, phys, pid, _after_from(w, phys, pid, rate_kg_s, t1 + back, p.home))
        return Forecast(t1, p.hand, w.box_kg - p.crate_kg > EPS, nxt)
    fc = _forecast(w, phys, pid, rate_kg_s, two)
    if math.isinf(fc.dt) or geometry.reachable(fc.place, H, w.vehicle_pitch):
        return fc if fc.after is None else replace(fc, after=_fix_after(w, phys, pid, fc.after))   # cea21 F21 (r7)
    hand = hand_for(w, pid, fc.place)
    carry = geometry.field_distance(fc.place, hand, H, lanes) / kin.carry_speed(phys)
    nxt = None
    if fc.after is not None:                             # cea21 F21 (r7): 渡す場所へ運んで、満杯の所へ戻る秒を足す
        back = geometry.field_distance(hand, fc.place, H, lanes) / phys.picker.walk_speed_mean
        nxt = _fix_after(w, phys, pid, (fc.after[0] + carry + back, fc.after[1]))
    return Forecast(fc.dt + carry, hand, fc.last, nxt)


def _after_from(w: World, phys: PhysicsParams, pid: int, rate_kg_s: float, t0: float, at: Coordinate
                ) -> tuple[float, Coordinate] | None:
    """cea21 F21 (r7): 作業者 pid の今の箱が、今から t0 秒後に at（元の場所）で満杯（渡し終えて戻った所）とした時の、
    次の箱の _end_after。_forecast の「この単位の中で満杯になる」枝の、空き = 0 の時と同じ値の出し方: 今の単位で
    まだ摘める量 = 今の房の残り + ρ × 房の間の割合 × (at から単位の終わりまで)。たどった単位は無い・手伝いは見込んで
    いない。"""
    p = w.pickers[pid]
    if w.board is None or w.yield_per_m <= 0.0 or not p.seq:   # cea15 F24: 担当の固定では見込まない（_forecast と同じ）
        return None
    lanes, H = w.lane_pitch, w.field.H
    end = (p.seq[-1].x, p.seq[-1].y)
    have = w.yield_per_m * _gap_share(w) * geometry.field_distance(at, end, H, lanes) + max(p.pick_left, 0.0)
    return _end_after(w, phys, pid, rate_kg_s, t0, end, have, set(), False)


def _fix_after(w: World, phys: PhysicsParams, pid: int, after: tuple[float, Coordinate] | None
               ) -> tuple[float, Coordinate] | None:
    """cea21 F21 (r7): after の場所にロボットが入れなければ、渡す場所に替え、そこまで箱を持って歩く秒を足す。"""
    if after is None or geometry.reachable(after[1], w.field.H, w.vehicle_pitch):
        return after
    hand = hand_for(w, pid, after[1])
    carry = geometry.field_distance(after[1], hand, w.field.H, w.lane_pitch) / kin.carry_speed(phys)
    return after[0] + carry, hand


def _forecast(w: World, phys: PhysicsParams, pid: int, rate_kg_s: float, two: bool = False) -> Forecast:
    """作業者 pid の箱が次に満杯になる時刻と場所を、畝の変わり目の歩きまで入れて見込む（cea15）。純関数。

    使うのは、導入前・作業中に現場で分かる量だけ: 収穫単位の両端の位置、作業者の今の場所と今の単位の終わり、
    箱の中身、摘む速さの見込み rate_kg_s（房の間の歩きを含む。配車が履歴から出す）、畑の平均の収量
    w.yield_per_m [kg/m]、歩く速さ。1 房ごとの重さは使わない。
      1. 交換・置く時間の残り（busy_s）を足す。単位の入口へ歩いている途中なら、入口までの歩く秒を足す。
         cea21: 段差で箱を渡している・段差から戻っている人は、元の場所（p.home）へ戻る秒を足し、元の場所から見込む。
      2. 今の単位の残りの長さ L に平均の収量を掛けた量が、箱の空きより多ければ、この単位の中で満杯になる。
         時刻は 空き ÷ 速さ、場所は 空き ÷ 平均の収量 だけ先。
      3. 足りなければ、単位の終わりまで摘み（L × 平均の収量 ÷ 速さ）、最寄りの空き単位の近い端へ歩き
         （道のり ÷ 歩く速さ）、そこで続ける。空き単位は UnitBoard.nearest で選ぶ（台帳は変えない）。
      4. 空き単位が無ければ、摘む物が尽きる。箱に中身があれば、その時刻と単位の終わりを返す（last）。無ければ inf。
         cea15 F15: 手伝いありの世界では、その前に 1 回だけ、手伝い先を見込む（_help_hop）。相手がいれば、相手の
         残りの末尾へ歩き、分け目の房までを、3 と同じ形で続ける。手伝い先の選び方だけは、作業者が現場で決める
         決まり（helping）をそのまま使うので、相手の残りの房の重さと、進む速さの真の値を読む。
      5. cea15 F9（どの世界でも。入口へ歩いている途中は除く）: 今の単位で、まだ摘める量を、
         今の房の残り pick_left ＋ ρ × 残りの長さ × (B − U) ÷ B にする（_gap_share。ρ × 単位の長さ は、端の房まで
         入った量なので、今の房を別に数える時は、房の間 1 つを房 1 個分に直す）。残りの長さは、摘んでいる時は今いる所（乗り物に道を空けて歩いた
         人は、歩く前の位置）から、次の房へ歩いている途中は、摘み終えた房の位置から測る。量は、摘む間も歩く間も
         「箱の空き − 今の房の残り」と同じだけ動くので、見込んだ場所が 1 房ごとに入れ替わらない。次の単位からは 2・3。
      6. cea15 F19: two が真なら、この単位の中で満杯になる時（2 の場合）に、次の箱が最後の端数の箱かも見込み
         （_end_after）、after に入れる。摘む物が尽きて終わる箱（last）・満杯にならない見込み（inf）・従来の見込みでは、
         after は None。two が偽なら、今までと同じ値を返す（after はいつも None）。
    収穫単位を持たない世界・平均の収量が 0 の世界では、従来の見込み（time_to_full。場所は今いる場所）に busy_s を足して返す。
    cea15 F24: その世界でも、段差で箱を渡している・段差から戻っている人は、元の場所へ戻る秒を足し、場所は元の場所にする。
    """
    p = w.pickers[pid]
    if rate_kg_s <= 0.0:
        return Forecast(math.inf, p.pos, False)
    lead = p.busy_s
    space = w.box_kg - p.crate_kg
    rho = w.yield_per_m
    if w.board is None or rho <= 0.0 or not p.seq:
        if p.home is not None and p.phase in (P.EXCHANGING, P.STEP_BACK):   # cea15 F24
            back = geometry.field_distance(p.pos, p.home, w.field.H, w.lane_pitch)
            lead += back / phys.picker.walk_speed_mean
            return Forecast(lead + max(0.0, space / rate_kg_s), p.home, False)
        return Forecast(lead + max(0.0, space / rate_kg_s), p.pos, False)
    lanes, H = w.lane_pitch, w.field.H
    walk = phys.picker.walk_speed_mean
    group = w.group_of(pid)
    first = (p.seq[0].x, p.seq[0].y)
    end = (p.seq[-1].x, p.seq[-1].y)
    cur, t = p.pos, lead
    if p.home is not None and p.phase in (P.EXCHANGING, P.STEP_BACK):
        # cea21: 段差で箱を渡している・段差から戻っている。元の場所へ戻る秒を足して、元の場所から見込む
        t += geometry.field_distance(cur, p.home, H, lanes) / walk
        cur = p.home
    pick, part = 0.0, 1.0                                # cea15 F9: 今の房の残りと、今の単位の「房の間」の割合
    if p.i == 0 and p.phase is P.MOVING:                 # 単位の入口へ歩いている途中（今いる所から歩く）
        t += geometry.field_distance(cur, first, H, lanes) / walk
        cur = first
    else:                                                # cea15 F9: 今の単位の房を、今の房の残りから数える
        part = _gap_share(w)                             # 房の間 1 つは、房 1 個より少し多い（ρ × 長さ は端の房まで入る）
        if p.phase is P.MOVING and 0 < p.i < len(p.seq):
            cur = (p.seq[p.i - 1].x, p.seq[p.i - 1].y)   # 次の房へ歩いている途中: 摘み終えた房の位置から測る
        else:
            if w.traffic is not None:                    # cea15 F9: 道を空けて歩いた人は、歩く前の位置
                from . import traffic                    # ここで読む（混雑の本体が predict を読むので）
                cur = traffic.home_pos(w, pid)
            pick = max(p.pick_left, 0.0)                 # 今摘んでいる房の残り
    shut = bool(getattr(lanes, "vblocks", ()))          # cea21: ロボットだけ通れない所のある世界か（無ければ、下の直しは通らない）
    seen: set[int] = set()
    helped = False                                       # cea15 F15: 手伝い先を見込むのは 1 回まで
    for _ in range(_MAX_UNITS):
        length = geometry.field_distance(cur, end, H, lanes)
        if shut and cur is p.pos and p.phase in (P.EXCHANGING, P.PICKING) and not _bunch_left(p):
            length = 0.0                                 # cea21: 今の単位に摘む物が無い（渡す場所に残った人）。摘み終えた所を数えない
            end = cur                                    # cea15 F24: 手伝い先へは、今いる所から歩く
        have = rho * part * length + pick               # この単位でまだ摘める量（今の単位は、どの世界でも 5 の形。次からは ρ × 長さ）
        if space <= have + EPS:                          # この単位の中で満杯になる
            ahead = (space - pick) / (rho * part) if part > 0.0 else 0.0
            place, _ = kin.advance(cur, end, H, min(length, max(0.0, ahead)), lanes)
            full = t + max(0.0, space / rate_kg_s)       # cea15 F19: 値は土台と同じ（名前を付けただけ）
            nxt = (_end_after(w, phys, pid, rate_kg_s, full, end, max(0.0, have - space), seen, helped)
                   if two else None)                     # cea15 F19: 次の箱が最後の端数の箱か
            return Forecast(full, place, False, nxt)     # cea15 F19: after を足した
        t += have / rate_kg_s                            # 単位の終わりまで摘む
        space -= have
        pick, part = 0.0, 1.0                            # 次の単位からは、入口から数える（ρ × 長さ）
        found = _next_unit(w, phys, pid, end, group, seen)
        if found is None:                                # 空き単位が無い
            hop = None if helped else _help_hop(w, phys, pid, end, t)
            if hop is not None:                          # cea15 F15: 手伝いへ移り、相手の残りの末尾から摘み続ける
                helped = True
                start, nxt = hop
                t += geometry.field_distance(end, start, H, lanes) / walk
                cur, end = start, nxt
                continue
            if w.box_kg - space <= EPS and not (helped or _bunch_left(p)):   # 摘む物が尽きる
                return Forecast(math.inf, end, True)     # 箱が空のまま終わる。ロボットは要らない
            return Forecast(t, end, True)                # cea15 F16: 箱が空でも、摘む房が残っていれば（手伝い先へ移るなら）、要る
        k, rev, group = found
        seen.add(k)
        unit = w.board.units[k]
        start, nxt = (unit.far, unit.near) if rev else (unit.near, unit.far)
        t += geometry.field_distance(end, start, H, lanes) / walk    # 次の単位の近い端へ歩く
        cur, end = start, nxt
    return Forecast(math.inf, p.pos, False)              # 上限まで満杯にならない（収量がほぼ 0 の世界）。ロボットは出さない
