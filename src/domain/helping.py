"""終盤の手伝いの決め方（cea12。純関数で、世界の状態は読まない）。
計画は CEA/experiments/projects/12-help-harvest/plan.md。

自分の単位（棚は畝・垣根は面）を摘み終え、誰も取っていない単位も無い人が、まだ摘んでいる人の残りを、残りの
末尾（相手から見ていちばん遠い端）から相手の方へ摘む。ここは、相手の選び方と分け目だけを決める。
候補 1 人分の値（Candidate）は sim_rt.helping が世界から作る。

- 相手: 1 人で摘み切るまでの時間がいちばん長い人。同じなら、歩く時間の短い人、番号の小さい人。
- 分け目: 2 人が同時に終わる取り分 M_h = (M − r_o·t_w)·r_h ÷ (r_o + r_h) を、末尾の房から、房の境目で、
  超えない範囲で取る。M は相手の残り [kg]、r_o・r_h は相手と手伝う人の進む速さ [kg/s]、t_w は手伝う人が
  相手の残りの末尾まで歩く時間 [s]。相手が今摘んでいる房（masses[0]）は取らない。
- 手伝わない場合: 1 房も取れない。取った量が下限（min_share_kg）より小さい。取った量を摘む時間が、歩く時間の
  min_pick_to_walk 倍より短い。歩いて取った量を摘み終える前に、相手の残りの末尾へ反対側から摘んで来る人が
  着く（meet_s 秒後）。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

_TOL = 1e-9


@dataclass(frozen=True)
class Candidate:
    """手伝う相手の候補 1 人分。"""
    pid: int
    masses: tuple[float, ...]     # 残りの房の質量 [kg]（今の房の残りを先頭に、摘む順）
    rate_kg_s: float              # その人の進む速さ [kg/s]（房の間の歩きを含む）
    walk_s: float                 # 手伝う人が、その人の残りの末尾まで歩く時間 [s]
    meet_s: float = math.inf      # その人の残りの末尾へ、反対側から摘んで来る人が着くまでの時間 [s]（いなければ inf）

    @property
    def remaining_s(self) -> float:
        """その人が 1 人で摘み切るまでの時間 [s]。"""
        return sum(self.masses) / self.rate_kg_s


def share_kg(c: Candidate, helper_rate_kg_s: float) -> float:
    """2 人が同時に終わる、手伝う人の取り分の目安 M_h [kg]（負になる時は 0）。"""
    m, r_o, r_h = sum(c.masses), c.rate_kg_s, helper_rate_kg_s
    return max(0.0, (m - r_o * c.walk_s) * r_h / (r_o + r_h))


def split_index(c: Candidate, helper_rate_kg_s: float, min_share_kg: float,
                min_pick_to_walk: float) -> int | None:
    """手伝う人が取る最初の房の添字（c.masses の添字。1 以上）。手伝わない時は None。

    末尾の房から、合計が取り分の目安を超えない範囲で取る。masses[0]（相手の今の房）は取らない。
    """
    target = share_kg(c, helper_rate_kg_s)
    taken, j = 0.0, len(c.masses)
    while j - 1 >= 1 and taken + c.masses[j - 1] <= target + _TOL:
        j -= 1
        taken += c.masses[j]
    if j == len(c.masses):                                           # 1 房も取れない
        return None
    if taken < min_share_kg - _TOL:                                  # 下限より小さい
        return None
    if taken / helper_rate_kg_s < min_pick_to_walk * c.walk_s - _TOL:   # 歩く時間に見合わない
        return None
    if c.walk_s + taken / helper_rate_kg_s > c.meet_s + _TOL:        # 摘み終える前に、反対側の人が末尾に着く
        return None
    return j


def choose(cands: Sequence[Candidate], helper_rate_kg_s: float, min_share_kg: float,
           min_pick_to_walk: float) -> tuple[int, int] | None:
    """(相手の pid, 分け目の添字) を返す。手伝える相手がいなければ None。

    1 人で摘み切る時間の長い順（同じなら歩く時間の短い順、番号の小さい順）に見て、分け目が決まる最初の人。
    """
    for c in sorted(cands, key=lambda c: (-c.remaining_s, c.walk_s, c.pid)):
        j = split_index(c, helper_rate_kg_s, min_share_kg, min_pick_to_walk)
        if j is not None:
            return c.pid, j
    return None
