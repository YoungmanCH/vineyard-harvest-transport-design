"""仕組み 3「失う時間を比べて選ぶ」と、仕組み 5「決めたら続ける」。選ぶ所は、この関数 1 つ。

純関数（World を受け取らない）。時間は s。要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.0 の 3・5 と、(h5) の「同じ時間の時」
「選び直さない」、(h8) の「変えない」、(h10) の「出ると決めたら」。

どの場面も、候補を並べて pick に渡すだけ。見込みの秒は、作り手が way_cost.way_cost・early_way_cost で出す。
pick が返すのは候補（道）だけ。どこで止まるかは、候補の作り手が、候補の道として作る。
書き手 daily-command-list-2e（2026-12-23）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Sequence

ROUND = 6                                        # 比べは、1e-6 s に丸めた値
WAIT, DETOUR, ASK = "wait", "detour", "ask"
_ORDER = {WAIT: 0, DETOUR: 1, ASK: 2}            # 同じ時間の時: 待つ → 回る → 道を空けてもらう


@dataclass(frozen=True)
class Cand:
    """候補 1 つ。

    key は、候補の名前（tick をまたいで同じ候補だと分かる物。入口・渡る通路・止まる所・選び方の組など）。
    kind は "wait"（待つ・そのまま進む）・"detour"（回る）・"ask"（道を空けてもらう）。
    cost_s は見込み（道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み。選べない時は ∞）。
    loss_s は、台が失う時間 + 人が失う時間 × 重み（土台の道の判定に使う）。
    base は、土台の道（いちばん短い道）か。道の候補だけに付ける。土台の折れ線を「待つ」「頼む」に開いた時は、
    その全部に付ける。key は、並びの中で 1 つずつ違う事。
    """
    key: Hashable
    kind: str
    cost_s: float
    loss_s: float = 0.0
    base: bool = False


def _find(cands: Sequence[Cand], key: Hashable | None) -> Cand | None:
    if key is None:
        return None
    return next((c for c in cands if c.key == key), None)


def pick(cands: Sequence[Cand], current: Hashable | None = None,
         committed: Hashable | None = None) -> Cand:
    """候補の並びから 1 つ選ぶ。current は、前の tick に選んだ候補の key（今やっている事）。committed は、
    続けると決めた候補の key（頼んだ・出ると決めた。解くまで、呼び手が渡し続ける）。

    順に:
    1. committed の候補が並びにあり、選べる（見込みが ∞ でない）間は、それ（選び直さない）。
    2. 土台の道（base）の候補があり、その失う時間が 0 なら、比べずに土台の道。
    3. 見込み（1e-6 s に丸めた値）のいちばん小さい候補。
    4. 同じ見込みの候補がいくつもあれば、current（今やっている事を続ける）。
    5. current がその中に無ければ、待つ → 回る → 道を空けてもらう の順。それも同じなら、並びの先の物。
    6. どれも選べない（みな ∞）時は、current の候補（並びに無ければ、土台の道。それも無ければ、並びの先）。
    """
    if not cands:
        raise ValueError("候補が無い")
    for c in cands:
        if c.kind not in _ORDER:
            raise ValueError(f"kind は wait・detour・ask: {c.kind!r}")
        if math.isnan(c.cost_s) or math.isnan(c.loss_s):
            raise ValueError(f"見込みが数でない: {c.key!r}")
    if len({c.key for c in cands}) != len(cands):
        raise ValueError("同じ key の候補が 2 つある")
    keep = _find(cands, committed)
    if keep is not None and keep.cost_s != math.inf:
        return keep
    cur = _find(cands, current)

    def first(group: list[Cand]) -> Cand:
        """同じ時: 今やっている事 → 待つ・回る・頼むの順 → 並びの先。"""
        return cur if cur is not None and cur in group else min(group, key=lambda c: _ORDER[c.kind])

    bases = [c for c in cands if c.base]                 # 土台の折れ線の候補（待つ・頼むに開いた時は 2 つ以上）
    free = [c for c in bases if round(c.loss_s, ROUND) == 0.0 and c.cost_s != math.inf]
    if free:                                             # 土台の道に失う時間が無い: 比べない
        low = min(round(c.cost_s, ROUND) for c in free)
        return first([c for c in free if round(c.cost_s, ROUND) == low])
    base = first(bases) if bases else None
    best = min(round(c.cost_s, ROUND) for c in cands)
    if best == math.inf:
        return cur if cur is not None else (base if base is not None else cands[0])
    return first([c for c in cands if round(c.cost_s, ROUND) == best])   # min は、同じなら並びの先の物を返す
