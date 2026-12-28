"""座標・速度の純計算（経路上の前進・収穫率）。FSM（agents）とは分離。"""
from __future__ import annotations

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams

EPS = 1e-9


def advance(
    pos: Coordinate,
    target: Coordinate,
    h: float,
    step: float,
    lane_pitch: float = 0.0
) -> tuple[Coordinate, bool]:
    """field_path（lane 拘束・sim/viz 単一ソース）に沿い弧長 step 前進。到達で (target, True)。
    cea21: 行き先が入れない区間の中なら、道は渡す場所で終わる。その時は (道の終わりの点, False) を返す
    （行き先へ飛ばない）。通れない所が無ければ、道の終わりは行き先なので、前と同じ値。"""
    remain, cur = step, pos
    # 経路の各セグメント（軸並行）
    for nxt in geometry.field_path(pos, target, h, lane_pitch)[1:]:
        seg = geometry.distance(cur, nxt)
        if remain + EPS >= seg:                            # このセグメントを通過
            remain = max(0.0, remain - seg)                # 改訂 2 ⑤: 不足（EPS 以内）を負のまま次の区間へ持ち越さない
            cur = nxt
        else:                                              # 途中で step 切れ→内分点で停止
            f = remain / seg
            return (cur[0] + (nxt[0] - cur[0]) * f, cur[1] + (nxt[1] - cur[1]) * f), False
    if tuple(cur) != tuple(target):                        # cea21: 道が渡す場所で終わった
        return cur, False
    return target, True


def move_for(                                              # 改訂 2
    pos: Coordinate,
    target: Coordinate,
    h: float,
    speed: float,
    budget_s: float,
    lane_pitch: float = 0.0
) -> tuple[Coordinate, bool, float]:
    """速さ speed で最大 budget_s 秒だけ経路に沿って進む。(位置, 着いたか, 使った秒) を返す（改訂 2）。

    着いたときの使った秒は道のり ÷ speed（field_path の長さ = field_distance）。残りは呼び手が次の動作に
    回す（tick の端数を捨てない）。着かなければ budget_s をすべて使う。
    """
    new, arrived = advance(pos, target, h, speed * budget_s, lane_pitch)
    if not arrived:
        return new, False, budget_s
    d = geometry.field_distance(pos, target, h, lane_pitch)
    return new, True, min(budget_s, d / speed)


def pick_rate(phys: PhysicsParams) -> float:
    """収穫速度 [kg/s] = harvest_rate[crates/h] × capacity[kg/crate] ÷ 3600。"""
    return phys.picker.harvest_rate * phys.crate.capacity / 3600.0


def pick_rate_net(phys: PhysicsParams, walk_m_per_kg: float) -> float:
    """房を摘んでいる間の速さ [kg/s]（改訂 2）。p̂ は房の間を歩く時間を含む箱/h（文献の値）とみなす。

    1 箱の時間 3600/p̂ から、基準の歩く速さ picker.rate_walk_ref（無ければ walk_speed_mean）で 1 箱分の
    房の間（walk_m_per_kg × 箱の容量 [m]）を歩く時間を引き、残りで 1 箱を摘む。picker.rate_includes_walk が
    False・無い物理（テストの SimpleNamespace）は pick_rate と同じ。
    """
    base = pick_rate(phys)
    if not getattr(phys.picker, "rate_includes_walk", False) or walk_m_per_kg <= 0.0:
        return base
    v_ref = getattr(phys.picker, "rate_walk_ref", None) or phys.picker.walk_speed_mean
    cap = phys.crate.capacity
    t_crate = cap / base                                   # 3600/p̂ [s/箱]
    t_walk = cap * walk_m_per_kg / v_ref                   # 1 箱分の房の間を基準の速さで歩く秒
    if t_walk >= t_crate:
        raise ValueError(f"房の間の歩き {t_walk:.1f} s/箱 が 3600/p̂ = {t_crate:.1f} s/箱 以上")
    return cap / (t_crate - t_walk)


def value_or(individual: float | None, default: float) -> float:
    """個体値があればそれ、無ければ既定を返す（None=個体指定なし）。ロボ/作業者の個体差で共用（doc30）。"""
    return default if individual is None else individual


def carry_speed(phys: PhysicsParams) -> float:
    """満杯クレート運搬時の歩行速度 [m/s] = walk_speed_mean × carry_speed_factor（doc31 F1）。

    実際の移動（agents._self_to_depot）と損得計算（transport_choice.self_carry_time）が必ず同じ値を
    見るための単一ソース。空身（木から木へ・自己運搬の復路）は walk_speed_mean のまま。既定 1.0=同速。
    """
    return phys.picker.walk_speed_mean * phys.picker.carry_speed_factor
