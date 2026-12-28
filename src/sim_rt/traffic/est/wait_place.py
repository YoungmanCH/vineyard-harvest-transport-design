"""仕組み 6・(h10) 満杯前に出た台の「ちょうど着くように入る」と「満杯を待つ場所」。純関数（World や候補の状態を
受け取らない）。y は通路に沿った位置 [m]（端は 0 と height）、時間は s。pick_dir は、相手が摘み進む向き（+1・-1）。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.3 の (h10)。見込みの式は way_cost.early_way_cost。書き手 daily-command-list-71
（2026-12-22）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .way_cost import early_way_cost

EPS = 1e-9
CLEAR = 0.05          # 「横の範囲より離れた所」の、横の範囲に足す余裕 [m]（(p4) の 0.05 m と同じ値。仮定）
BEYOND, ASK_PARTNER, GO_ROUND = "beyond", "ask_partner", "go_round"


# ===== ① 入ってよい時 =====


def may_enter(fill_s: float, run_s: float, partner_in_aisle: bool, partner_stuck: bool) -> bool:
    """入ってよい時: 相手がその通路にいて、乗り物のために歩けずにいるのでなく、相手が満杯になるまでの見込み ≤
    入口から、見込んだ場所の手前まで走る時間 run_s（(h10) の文のまま。待つ所までの時間ではない）。"""
    return partner_in_aisle and not partner_stuck and fill_s <= run_s + EPS


# ===== ② 待つ所 =====
@dataclass(frozen=True)
class Spot:
    y: float
    on_headland: bool                            # 待つ所が通路の端を越える → その側の枕地の上（入口）で待つ


def _spot(y: float, height: float) -> Spot:
    if y <= EPS:
        return Spot(0.0, True)
    if y >= height - EPS:
        return Spot(height, True)
    return Spot(y, False)


def car_is_behind(y_car: float, y_partner: float, pick_dir: float) -> bool:
    """台が、相手の摘み終えた側にいるか（相手の摘み進む向きと反対の側。同じ y は、先の側と数える）。"""
    return (y_car - y_partner) * pick_dir < -EPS


def behind_spot(y_partner: float, pick_dir: float, band: float, height: float,
                clear: float = CLEAR) -> Spot:
    """相手の後ろ: 相手から、通路に沿って、横の範囲より離れた所（相手が進めば、同じだけ付いて行く）。"""
    return _spot(y_partner - pick_dir * (band + clear), height)


def beyond_spot(y_goal: float, pick_dir: float, band: float, height: float,
                clear: float = CLEAR) -> Spot:
    """見込んだ場所の先: 見込んだ場所から、通路に沿って、横の範囲より離れた所。"""
    return _spot(y_goal + pick_dir * (band + clear), height)


def unblock_s(y_car: float, y_partner: float, y_next: float, y_dest: float, band: float, speed: float,
              headland: bool) -> float:
    """D2（決め 2026-12-23）「どけるまで」= 台が、相手の歩き（今の所 y_partner から次の房 y_next まで。次の房が別の
    通路なら、この通路を出る端まで: 呼ぶ側が y_next に入れる）を止めなくなるまでの秒。台が y_car から y_dest へ
    進む途中で、台の横の範囲（± band）が、その区間に当たらなくなるまで。もともと当たっていなければ 0。
    headland（y_dest が枕地: ②・③）は、枕地に着けば止めなくなるので、当たらなくなるまでと、枕地に着くまでの
    早い方（③）。ただし、相手の今の所 y_partner が進む向きの先にある（相手のいる側を通って枕地へ出る: ②）なら、
    枕地 y_dest に着くまで（相手は道を空けて、台が出るまで待つ。判断と采配の決め 2026-12-23）。そうでない時（① の
    待つ所）に、着いても当たる（動かない時も）なら ∞。道でほかの台を待つ秒は、呼ぶ側で足す。"""
    if headland and (y_dest - y_car) * (y_partner - y_car) > 0.0:
        return abs(y_dest - y_car) / speed
    lo, hi = min(y_partner, y_next), max(y_partner, y_next)
    if y_car - band > hi + EPS or y_car + band < lo - EPS:
        return 0.0
    dist = abs(y_dest - y_car)
    clear = (hi + band - y_car) if y_dest > y_car + EPS else (y_car - (lo - band)) if y_dest < y_car - EPS else math.inf
    if clear <= dist + EPS:
        return clear / speed
    return dist / speed if headland else math.inf


# ===== ③ 台が相手の先の側にいる時の 3 つ =====
@dataclass(frozen=True)
class Option:
    name: str                                    # "beyond"・"ask_partner"・"go_round"
    length_m: float                              # 道のり
    car_loss_s: float                            # 台が失う時間
    person_loss_s: float                         # 人が失う時間（重みを掛ける前）
    cost_s: float                                # way_cost.early_way_cost の見込み（選べない時は ∞）
    enter_end: float | None = None               # 入り直す入口の枕地の y（① は None）


def ahead_options(y_car: float, y_partner: float, y_goal: float, pick_dir: float, band: float,
                  height: float, speed: float, v_walk: float, fill_s: float, weight: float,
                  beyond_others_s: float, round_m: float, round_car_s: float = 0.0,
                  round_others_s: float = 0.0, out_others_s: float = 0.0,
                  far_others_s: float = 0.0, clear: float = CLEAR,
                  partner_loss_s: float | None = None, beyond_car_s: float = 0.0,
                  out_car_s: float = 0.0, far_car_s: float = 0.0,
                  behind_car_s: float = 0.0, behind_others_s: float = 0.0,
                  round_behind_car_s: float | None = None,
                  round_behind_others_s: float | None = None,
                  round_beyond_car_s: float | None = None, round_beyond_others_s: float | None = None,
                  far_beyond_car_s: float | None = None, far_beyond_others_s: float | None = None,
                  stay: bool = False, behind_y: float | None = None, beyond_y: float | None = None
                  ) -> list[Option]:
    """台が相手の先の側にいる時の候補と、その見込み。比べない（選ぶのは、呼び手が渡す選ぶ所）。②③ は、
    入り直す入口ごとに 1 つずつ（同じ入口から ／ ほかの通路を渡って、反対の入口から）。並びは、① → ②（同じ
    入口・渡る）→ ③（同じ入口・渡る）。beyond_car_s・out_car_s・far_car_s は、①の道・摘み終えた側の枕地へ
    出る道・先の側の枕地へ出る道で、台が失う時間（(h10) の見込み = max(満杯まで, 道のり ÷ 速さ + 台が失う
    時間) + 人が失う時間 × 重み）。

    ① beyond: 見込んだ場所の先で待つ。道のり = 待つ所まで（もう先にいれば 0。戻らない）。beyond_others_s は、途中か着く所にいる相手でない人が
       失う時間の合計（いなければ 0。頼んでも止まれない〈箱がある・頼めない人〉時は ∞ を渡す → 選ばない）。
       待つ所が奥の端を越える時は、その側の枕地（入口）まで。
    ② ask_partner: 相手に、摘み終えた側の入口の枕地へ出てもらい、台も、その枕地へ出る。相手が戻った後に、
       入り直す: 同じ入口から、相手の後ろへ／ほかの通路を渡って、先の側の入口から、見込んだ場所の先へ。
       人が失う時間 = 相手が枕地へ歩く + 台が出て来るのを待つ + 元の所へ戻る（+ out_others_s: 出る道にいる、
       相手でない人の分）。
    ③ go_round: 先の側の枕地へ出て（far_others_s: 出る道にいる人の分）、入り直す: 同じ入口から、見込んだ場所の
       先へ／ほかの通路を渡って、摘み終えた側の入口から、相手の後ろへ。
    round_m は、ほかの通路を渡る時の、枕地を走る分 + 渡る通路の長さ（呼び手が、いちばん早い通路で出す）。
    round_car_s・round_others_s は、渡る道で台・人が失う時間。見込んだ場所の先へ入り直す道には、
    beyond_others_s を足す。相手の後ろへ入り直す道（摘み終えた側の入口から）には、behind_car_s・behind_others_s
    （その道で台・相手でない人が失う時間）を足す。③ の渡って入り直す道には、round_behind_car_s・round_behind_others_s
    （同じ道を、先の側の枕地へ出て渡って来た時の値。待つ見込みから引く走る時間が、② と違う。省くと behind_* と同じ）。
    見込んだ場所の先へ、先の側の入口から入り直す道は、② の渡る候補に round_beyond_*、③ の同じ入口の候補に
    far_beyond_*（その入口から見込んだ場所の先までの道で、台・人が失う時間。省くと beyond_* と同じ）。partner_loss_s を渡すと、② で人が失う時間は、その値（相手の分も、出る道の
    ほかの人の分も入った値。実装の、道を空けてもらう見込みを、そのまま使う時）で、上の式と out_others_s は使わない。
    behind_y・beyond_y を渡すと、相手の後ろ・見込んだ場所の先の待つ所は、その y（cea21 F21: 点のきわへ寄せた所）。
    省くと、今の behind_spot・beyond_spot。
    """
    done_end = 0.0 if pick_dir > 0 else height          # 摘み終えた側の枕地
    far_end = height - done_end
    behind = behind_spot(y_partner, pick_dir, band, height, clear)
    beyond = beyond_spot(y_goal, pick_dir, band, height, clear)
    if behind_y is not None:                               # cea21 F21: 点のきわへ寄せた所
        behind = _spot(behind_y, height)
    if beyond_y is not None:                               # cea21 F21
        beyond = _spot(beyond_y, height)
    to_behind = abs(behind.y - done_end)                 # 摘み終えた側の入口から、相手の後ろまで
    to_beyond = abs(beyond.y - far_end)                  # 先の側の入口から、見込んだ場所の先まで

    def opt(name: str, length: float, car: float, person: float, end: float | None) -> Option:
        bad = math.inf in (length, car, person)
        cost = math.inf if bad else early_way_cost(fill_s, length, speed, car, person, weight)
        return Option(name, length, car, person, cost, end)

    # ① の道のり: 待つ所まで。stay（D1: 待つ所より先にいて、待つ所への道に失う時間が在り、動かずに今いる所で
    # 待つ台）は 0
    y1 = y_car if stay else beyond.y
    out: list[Option] = [opt(BEYOND, abs(y1 - y_car), beyond_car_s, beyond_others_s, None)]
    walk = abs(y_partner - done_end) / v_walk            # 相手が枕地へ歩く（戻りも同じ）
    car_out = abs(y_car - done_end) / speed
    partner = walk + max(0.0, car_out - walk) + walk + out_others_s
    if partner_loss_s is not None:                       # 呼び手が出した、相手を含む、出る道で人が失う時間
        partner = partner_loss_s
    run = abs(y_car - done_end)
    out.append(opt(ASK_PARTNER, run + to_behind, out_car_s + behind_car_s, partner + behind_others_s, done_end))
    rf_car = beyond_car_s if round_beyond_car_s is None else round_beyond_car_s
    rf_others = beyond_others_s if round_beyond_others_s is None else round_beyond_others_s
    out.append(opt(ASK_PARTNER, run + round_m + to_beyond, out_car_s + round_car_s + rf_car,
                   partner + round_others_s + rf_others, far_end))
    run = abs(y_car - far_end)
    fb_car = beyond_car_s if far_beyond_car_s is None else far_beyond_car_s
    fb_others = beyond_others_s if far_beyond_others_s is None else far_beyond_others_s
    out.append(opt(GO_ROUND, run + to_beyond, far_car_s + fb_car,
                   far_others_s + fb_others, far_end))
    rb_car = behind_car_s if round_behind_car_s is None else round_behind_car_s
    rb_others = behind_others_s if round_behind_others_s is None else round_behind_others_s
    out.append(opt(GO_ROUND, run + round_m + to_behind, far_car_s + round_car_s + rb_car,
                   far_others_s + round_others_s + rb_others, done_end))
    return out


def held_beside_spot_s(fill_s: float, run_s: float, exchange_s: float, y_spot: float,
                       y_person: float, band: float) -> float:
    """① の待つ所の横（横の範囲の中）にいる、相手でない人が失う時間: 台が着いてから、相手が満杯になり、交換を
    終えて台が去るまで、その人は頼まれ続けて摘めない = max(満杯まで − 着くまで, 0) + 交換の時間。
    待つ所の横にいない人（道の途中だけの人）は 0（その人の分は、道を空ける時間を、呼び手が別に足す）。"""
    if abs(y_person - y_spot) > band + EPS:
        return 0.0
    return max(fill_s - run_s, 0.0) + exchange_s


# ===== ④ 中で待つ間に、ほかを待たせる時 =====
def keeps_others_waiting(n_people_held: int, n_cars_at_entrance: int) -> bool:
    """待たせているか: 台の横の範囲のために歩けずにいる、相手でない人（ロボットを待って立っている人は除いて
    数える）がいるか、すれ違えないほかの台が、その通路の入口で待っている。"""
    return n_people_held > 0 or n_cars_at_entrance > 0


def queued_job_s(entrance_to_stop_m: float, speed: float, handling_s: float,
                 passes_through: bool = False, row_length_m: float = 0.0) -> float:
    """入口で待つ台 1 台が、入って用を済ませて出て来るまでの見込み: 入口から行き先の手前までの往復 + 荷役の時間。
    行き先がほかの通路（通り抜ける）なら、通り抜ける時間（畝の長さ ÷ 速さ）。"""
    if passes_through:
        return row_length_m / speed
    return 2.0 * entrance_to_stop_m / speed + handling_s


