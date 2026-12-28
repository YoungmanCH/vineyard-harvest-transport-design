"""15-4（手収穫の葡萄畑の、乗り物のすれ違い・混雑）: ほかの台を待つか回るか (h15)・輪 (h13) の純関数。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.3 の (h13)(h15)。World や候補の状態を受け取らない（値だけ）。
時間は s、長さは m、速さは m/s、tick は整数、台は番号（int）。幅の式は domain/vehicle.passes。
書き手 daily-command-list-e2（2026-12-22）。
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from src.domain.vehicle import passes

INF = math.inf
ROUND = 6          # 待つか回るかの比べは、1e-6 s に丸めた値（(h5) と同じ）

Action = Literal["wait", "retreat"]


@dataclass(frozen=True)
class Hold:
    """(h13) ほかの台のために止まった台の覚え。

    since = 止まり始めた tick、seen = 最後に止まっていた tick、by = 自分を止めている台の番号、
    in_aisle = 通路の中で止まったか（入口で待つ台は False。輪に入らない）、retreating = 後退の途中か。
    """
    since: int
    seen: int
    by: tuple[int, ...]
    in_aisle: bool
    retreating: bool = False


# ===== (h15) 台が離れるまでの見込み =====
def leave_time(handling_left_s: float, held_estimate_s: float, leaving: bool, band: float,
               speed: float, toward_m: float | None = None) -> float:
    """(h15) 止めている台が離れるまでの見込み [s]。

    = 荷役（交換・積む）の残り + （通路の中で止まっている台なら、止まった時に出した見込み。
    出ると決めた台〈leaving〉は 0）+ 横の範囲 × 2 を走る時間（2 × band ÷ speed）。
    走っている台は、handling_left_s = held_estimate_s = 0 を渡す（最後の項だけになる）。
    toward_m は、待つ台のいる側へ走って来る台の、2 台がすれ違える初めの所（枕地を含む）までの道のり。渡すと、
    最後の項は、横の範囲 × 2 の代わりに、これを走る時間（判断と采配の決め 2026-12-23。問い 22）。
    band・speed は、止めている台（離れていく側）の横の範囲と速さ。止めている台ごとに呼ぶ
    （機体・速さが台ごとに違ってよい。起点の決め 2026-12-22）。
    """
    held = 0.0 if leaving else held_estimate_s
    return handling_left_s + held + (2.0 * band if toward_m is None else toward_m) / speed


def clear_time(width: float, blockers: Sequence[tuple[float, float]], left: float | None,
               right: float | None, pitch: float, side: float, gap: float,
               pass_gap: float) -> float:
    """(h15)(w7) 止めている台が、離れる見込みの早い順にいなくなるとして、通れるようになった時 [s]。

    blockers は (離れる見込み, 全幅) の並び。残った台の分 Σ（全幅 + pass_gap）を (w7) の式に足して、
    「左に要る幅 + width + Σ + 右に要る幅 ≤ pitch」が成り立つ、いちばん早い時。今もう通れるなら 0。
    全部いなくなっても通れない（人・箱のために通れない）なら、いちばん遅い台の離れる見込み（人・箱の分は (h5)(h6)(h9)
    が別に数える。(h15) は「止めている台が離れるまでの見込み」）。止めている台が無い時（blockers が空）は、今までどおり
    INF。left・right は、人・箱の外側の端。
    並ぶ台がいる時は、自分の見ない相手（(h1) の 3 つ）も、組に入れた端を渡す（(h11)）。
    """
    order = sorted(blockers, key=lambda b: b[0])
    extra = sum(w + pass_gap for _, w in order)
    if passes(width, left, right, pitch, side, gap, extra):
        return 0.0
    for leave_s, w in order:
        extra -= w + pass_gap
        if passes(width, left, right, pitch, side, gap, max(0.0, extra)):
            return leave_s
    return order[-1][0] if order else INF


# ===== (h15) 通路の中で止まった台: 待つか、回るか =====
def detour_extra(reverse_candidates_s: Sequence[float], current_s: float) -> float:
    """(h15) 進む向きと反対の枕地へ出て、別の道で行く時に、余分にかかる時間 [s]。

    = 今の通路を反対の向きへ出る道の候補の、(h5) の見込みのいちばん小さいもの − 今の道の見込み。
    current_s に、今いる通路の残りで失う時間を入れないのは、呼ぶ側。候補が無ければ INF。
    候補も current_s も、(h5) の式（道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み）で出した値を
    渡す。満杯前に出た台でも、(h10) の「満杯までは数えない」（max(満杯までの見込み, …)）は使わない。
    """
    if not reverse_candidates_s:
        return INF
    return min(reverse_candidates_s) - current_s


def detour_better(clear_s: float, extra_s: float) -> bool:
    """(h15) 離れるまでの見込みの方が、回る時の余分より長ければ True（枕地へ出て回る＝後退）。

    同じなら False（待つ。仕組み 3 の同じ時間の時）。どちらも INF（回る道が無い）も False。
    """
    if math.isinf(clear_s) or math.isinf(extra_s):
        return clear_s > extra_s
    return round(clear_s, ROUND) > round(extra_s, ROUND)


# ===== (h15) 通路に入る前 =====
def late_on_arrival(clear_s: float, dist_to_nearest_m: float, speed: float) -> float:
    """(h15) 着く時にも、まだ通れない見込み [s]。

    = 通れるようになるまでの見込み − 止めている台のうち、いちばん近い台まで走る時間。負なら 0。
    0 より大きければ、その秒を (h5) の道の見込みに入れる。
    """
    return max(0.0, clear_s - dist_to_nearest_m / speed)


# ===== (h13) 輪 =====
def live_holds(me: int, tick: int, holds: Mapping[int, Hold]) -> dict[int, Hold]:
    """(h13) この tick に、台 me が輪を見るのに使える覚えだけを残す。

    通路の中で止まった台だけ（入口で待つ台は輪に入らない）。台は番号順に動くので、me 以下の番号の
    台は、この tick の覚え（seen == tick）だけ。me より大きい番号の台は、まだ動いていないので、
    前の tick の覚え（seen == tick − 1）も使う。それより古い覚えは、消えた物（1 tick 止まらなかった）。
    """
    out: dict[int, Hold] = {}
    for car, h in holds.items():
        if not h.in_aisle:
            continue
        if h.seen == tick or (car > me and h.seen == tick - 1):
            out[car] = h
    return out


def _reach(start: int, by: Mapping[int, Sequence[int]]) -> set[int]:
    """start を止めている台を、by に載っている台だけ、順にたどって着ける台（start は、戻れた時だけ入る）。"""
    seen: set[int] = set()
    stack = [b for b in by.get(start, ()) if b in by]
    while stack:
        car = stack.pop()
        if car in seen:
            continue
        seen.add(car)
        stack.extend(b for b in by[car] if b in by)
    return seen


def find_ring(me: int, by: Mapping[int, Sequence[int]]) -> tuple[int, ...]:
    """(h13) 止めている台を、ほかの台のために止まっている台（by に載っている台）だけ、順にたどって、
    自分に戻る時、輪の台を番号順に返す（自分を含む）。輪でなければ ()。

    輪の台 = 自分からたどれて、そこから自分へ戻れる台。止めている台が 1 台ずつなら、1 本の輪と同じ。
    """
    if me not in by:
        return ()
    ahead = _reach(me, by)
    if me not in ahead:
        return ()
    return tuple(sorted(c for c in ahead if c == me or me in _reach(c, by)))


def ring_yielder(ring: Sequence[int], since: Mapping[int, int],
                 retreating: Collection[int]) -> int | None:
    """(h13) 輪の中の、後退の途中でない台のうち、いちばん後から止まった台（同じ tick なら番号の大きい台）。

    みな後退の途中なら None（だれも新しく後退を始めない）。
    """
    cands = [c for c in ring if c not in retreating]
    if not cands:
        return None
    return max(cands, key=lambda c: (since[c], c))


def yields_now(me: int, ring: Sequence[int], since: Mapping[int, int],
               retreating: Collection[int], decided_this_tick: Collection[int]) -> bool:
    """(h13) 台 me が、この tick に通路を空けると決めるか。

    自分が ring_yielder で、同じ tick に、輪のほかの台が、先に空けると決めていない時だけ True。
    """
    if any(c != me and c in decided_this_tick for c in ring):
        return False
    return ring_yielder(ring, since, retreating) == me


# ===== まとめ: ほかの台のために、通路の中で止まった tick の動き =====
def blocked_action(retreating: bool, in_ring: bool, i_yield: bool, clear_s: float,
                   extra_s: float) -> Action:
    """(h13)(h15) ほかの台のために通路の中で止まった台が、その tick にする事。

    後退の途中 → 新しく後退を始めない（wait）。輪 → 空ける番（i_yield）なら retreat、でなければ wait。
    輪でない → 離れるまでの見込み clear_s が、回る時の余分 extra_s より長ければ retreat、でなければ wait。
    """
    if retreating:
        return "wait"
    if in_ring:
        return "retreat" if i_yield else "wait"
    return "retreat" if detour_better(clear_s, extra_s) else "wait"
