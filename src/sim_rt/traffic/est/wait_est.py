"""(h9) 待つ見込み: 通れない組が、人が自分の仕事で動いて解けるまでの秒（待つか、別の決め方かを決めるだけに使う）。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.3 の (h9)。純関数（World や候補の状態を受け取らない）。y は通路に沿った位置 [m]、
時間は s。待っても解けない相手は math.inf。書き手 daily-command-list-71（2026-12-22）。
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

EPS = 1e-9
_CARRY = ("SELF_TO_DEPOT", "SELF_RETURN", "STEP_OUT", "STEP_BACK")   # cea21 F21: 行き先が 1 点へ歩く人


@dataclass(frozen=True)
class Stop:
    """これから摘む房 1 つ（今の房の次から、摘む順）。"""
    y: float
    kg: float
    elsewhere: bool = False                      # ほかの通路の房
    exit_y: float | None = None                  # ほかの通路の房へ行く時に、この通路を出る枕地の y（③ を見るのに使う）
    walk_m: float | None = None                  # そこまで歩く道のり（None = 前の位置との y の差）


@dataclass(frozen=True)
class Person:
    y: float
    phase: str
    rate: float                                  # 摘む速さ [kg/s]
    pick_left: float = 0.0                       # 今の房の残り [kg]
    stops: tuple[Stop, ...] = ()
    busy_s: float = 0.0                          # 交換の残り [s]
    stuck: bool = False                          # ② 乗り物のために歩けない・道を空けている・戻る途中
    robot_run_s: float | None = None             # ① 向かう台が同じ通路にいて止められていない時の、走る秒
    heading: float = 0.0                         # 自分で運ぶ人・戻る人の歩く向き（+1・-1。0 = 分からない）
    aside: tuple[float, float] | None = None     # ② ほかの台のために空けに歩いている人の (歩く先の y, 残りの秒)


def _start(p: Person, span_m: float, v_walk: float, exchange_s: float) -> tuple[float, bool]:
    """(秒, 房をたどるか)。たどらない人（②・①・自分で運ぶ人）は、秒が答え。たどる人は、たどり始めるまでの秒。"""
    if p.stuck:
        return math.inf, False                                    # ②
    if p.phase == "WAITING":                                      # ① 台が来て、交換した後に、房をたどる
        if p.robot_run_s is None:
            return math.inf, False
        return p.robot_run_s + exchange_s, True
    if p.phase in _CARRY:
        return span_m / v_walk, False                             # 上限の見込み
    return (p.busy_s if p.phase == "EXCHANGING" else 0.0), True


def _trace(p: Person, start: float, outside: Callable[[float], bool], v_walk: float,
           blocked: Callable[[float, float, float], bool]) -> float:
    """房の並びをたどり、外の房へ歩き終えた時（か、摘み終えた時）までの秒。blocked(u, v, t) の t は、u から v へ
    歩き終える時刻（今から数えた秒。一覧 115）。"""
    t = start
    pos = p.y
    if p.phase != "MOVING":
        t += p.pick_left / p.rate
    for s in p.stops:
        to = s.exit_y if s.elsewhere else s.y
        walk = (abs(s.y - pos) if s.walk_m is None else s.walk_m) / v_walk
        if to is not None and blocked(pos, to, t + (abs(to - pos) / v_walk if s.elsewhere else walk)):   # 出る人は、枕地に着く時刻
            return math.inf                                       # ③ 機体の手前で止められる
        t += walk
        pos = s.y
        if s.elsewhere or outside(pos):
            return t
        t += s.kg / p.rate
    return t


def leave_range_s(p: Person, lo: float, hi: float, band: float, v_walk: float, exchange_s: float,
                  y_car: float | None = None,
                  car_at: Callable[[float, float], float] | None = None) -> float:
    """人だけで通れない組: 人 p が、道の範囲から出るまでの秒。lo・hi は、機体の中心が通る範囲。道の範囲は、
    その ± 横の範囲 band（[lo − band, hi + band]。(p5) と同じ。足すのは、ここ 1 か所）。

    y_car（人 1 人の横も通れない機体の中心）を渡すと、③ を見る: 次の房が、機体の横の範囲の中か、機体の
    向こう側にある人は ∞（自分で運ぶ人・戻る人は heading、ほかの通路へ行く人は Stop.exit_y で見る）。もう横の
    範囲にいる人（境目ちょうどを含む。(w5) の「以内」）は、今横にいる事そのものでは当たらない。ただ、その人が、
    次に機体の側へ歩く（次の房・歩く向きが、機体の中心の側）なら、待っても解けないので ∞。離れる向きへ歩くなら、
    歩き出るまでの秒（2e の決め 2026-12-23）。機体から離れる向きの人は、当たらない。
    y_car を渡す時は、運ぶ人・戻る人の heading（+1・-1）と、ほかの通路の房の exit_y が要る（無ければ例外。
    渡し忘れて、黙って有限の値になるのを防ぐ）。
    car_at（一覧 115）を渡すと、房へ歩く人の ③ は、歩き終える時刻 t に機体の中心がいる所 car_at(t, u)（u は歩き
    始める所）から見る。台が着く前に歩き終える歩きは、止められない（_stopped と同じ見方）。もう横にいる人も、
    car_at から見る（1 房進んだ後の人を、初めの待つ所から見ない）。運ぶ人・戻る人の向きは、y_car のまま。
    """
    if y_car is not None:
        if p.phase in _CARRY and p.heading not in (1.0, -1.0):
            raise ValueError("y_car を渡す時は、自分で運ぶ人・戻る人の heading（+1・-1）が要る")
        if any(s.elsewhere and s.exit_y is None for s in p.stops):
            raise ValueError("y_car を渡す時は、ほかの通路の房の exit_y が要る")
    if (y_car is not None and not p.stuck and p.phase in _CARRY
            and p.heading * (y_car - p.y) > EPS):
        return math.inf                                           # ③ 運ぶ人・戻る人が、機体へ向かって歩く
    a, b = lo - band, hi + band
    start, go = _start(p, b - a, v_walk, exchange_s)
    if not go:
        return start

    def outside(y: float) -> bool:
        return y < a - EPS or y > b + EPS

    def blocked(u: float, v: float, t: float) -> bool:
        if y_car is None:
            return False
        c = y_car if car_at is None else car_at(t, u)             # 一覧 115: 歩き終える時の機体の中心
        if abs(u - c) <= band + EPS:                              # もう横にいる所から: 機体の側へ歩く時だけ
            return (v - u) * (c - u) > EPS
        return abs(v - c) <= band + EPS or (u - c) * (v - c) < -EPS

    return _trace(p, start, outside, v_walk, blocked)


def leave_crate_s(p: Person, y_crate: float, band: float, v_walk: float,
                  exchange_s: float) -> float:
    """箱があるから通れない組（人だけなら通れる）: 人 p が、箱から畝に沿って 横の範囲 × 2 より離れるまでの秒。"""
    start, go = _start(p, 4.0 * band, v_walk, exchange_s)
    if not go:
        return start

    def outside(y: float) -> bool:
        return abs(y - y_crate) > 2.0 * band + EPS

    return _trace(p, start, outside, v_walk, lambda u, v, t: False)


def dissolve_s(times: list[float], passable: Callable[[frozenset[int]], bool]) -> float:
    """通れない組が解けるまでの秒: 人を、離れる見込み times の早い順に除いていき、残りが、幅の式で通れる組に
    なった時（起点の決め 2026-12-22）。passable は、残った人の番号（times の中の順番）の集まりを受け取り、
    その人たち（と、呼び手が知っている箱）の横を通れるかを返す。

    向かい合う 2 人の間だけ通れない機体は、早い方の 1 人が出た時。人 1 人の横も通れない機体は、みな出た時。
    だれを除いても通れない組（④ 箱だけで通れない）と、通れるようになる前に ∞ の人が残る組は ∞。
    """
    left = frozenset(range(len(times)))
    if passable(left):
        return 0.0
    for i in sorted(left, key=lambda k: (times[k], k)):
        if times[i] == math.inf:
            return math.inf
        left = left - {i}
        if passable(left):
            return times[i]
    return math.inf
