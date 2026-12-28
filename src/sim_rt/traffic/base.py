"""すれ違いと混雑（cea15。作り直し B）: 台の側のファイルが共に使う小さい物（行き先 Job・通路の中心・枕地）。持つ人 2e。
"""
from __future__ import annotations

from ...domain import geometry
from ...domain.models.field import Coordinate
from ..state import P, R, World
from .core import EPS, INF, Key, TrafficState, fill_s, key_of, occ, people_in
from dataclasses import dataclass

CLEAR = 0.05                                    # 横の範囲の外で止まる時の余り [m]


@dataclass(frozen=True)
class Job:
    """この tick の行き先。D は走る線の上の点。e_in は、D の通路へ入る枕地の y（中にいる・枕地が行き先なら None）。
    early は、満杯を待つ動き（止まった秒は、満杯を待った秒に数える）。"""
    D: Coordinate
    e_in: float | None = None
    early: bool = False
    ask: bool = True                            # 止められたら、道を空けてもらうか（(h5): 入口・通路の中・引き返す途中も同じ）
    ask_target: bool = False                    # 向かう相手にも頼む（(h10) の ②。early が立てる）
    must_ask: bool = False                      # 通り方は、もう選んである（頼む）: 頼める足では「待つ」を並べない
    near: tuple[float, float] | None = None     # 人・箱のそばへ寄る行き先: (その y, 手前で止まる縦の距離)。
    # ↑ 止まる所は、入る向きで決まる（道の候補ごと。route._dest）。D は、今いる側から寄る時の点
    straight: bool = False                      # 同じ通路の中の行き先へは、通路の中をまっすぐ行く道だけ（(h10) 引き返して
    # ↑ 渡すと決めた台。「出る」へは戻らない。一覧 91）。待つ・頼むは、ふつうの (h5) のとおり毎 tick 比べる
    avoid: frozenset[int] = frozenset()       # cea15 F20: 渡るのに使わない通路（2 台めの役の台の、その人の通路 (a)・(b)）


def _xc(w: World, k: Key) -> float:
    return geometry.lane_center(k, w.lane_pitch)


def _end(tr: TrafficState, y: float) -> float:
    """y に近い枕地の y。"""
    return 0.0 if y <= tr.rules.height / 2.0 else tr.rules.height


def _clip(tr: TrafficState, y: float) -> float:
    """通路の端を越える y は、枕地の y にする。"""
    return 0.0 if y <= EPS else tr.rules.height if y >= tr.rules.height - EPS else y


def _settle(tr: TrafficState, rid: int, k: Key | None) -> None:
    tr.at[rid] = k
    if k is not None:
        tr.max_in_segment = max(tr.max_in_segment, len(occ(tr, k)))
        tr.waits.pop(rid, None)


# ===== cea21 F21: 通れない所（台の値 w.vehicle_pitch の点）=====
def has_blocks(w: World) -> bool:
    """混雑の世界の垣根で、台の値に通れない所があるか（cea21 F21）。偽なら、F21 の直しは 1 つも働かない（(r12)）。
    横切れる棚は、混雑の世界でも台が kin.advance（点を守る）で進むので、ここは偽（traffic の中の直しは要らない）。"""
    vp = w.vehicle_pitch
    return (w.traffic is not None and w.traffic.rules.kind == "aisle"
            and geometry._has_blocks(vp))


def cut(w: World, k: Key, y0: float, y1: float) -> bool:
    """通路 k を y0 から y1 へ、台が畝に沿って進むと、点を越えるか（cea21 F21。geometry._cut を台の値で）。"""
    return has_blocks(w) and geometry._cut(_xc(w, k), y0, y1, w.vehicle_pitch)


def ends(w: World, k: Key, y: float) -> tuple[float, ...]:
    """通路 k の y から、台が点を越えずに出られる枕地の y（0.0・H の順。cea21 F21）。点が無ければ (0.0, H)。"""
    H = w.traffic.rules.height
    return tuple(e for e in (0.0, H) if not cut(w, k, y, e))


def free(w: World, k: Key) -> bool:
    """通路 k に、台の点が 1 つも無いか（端から端まで渡れる。cea21 F21）。"""
    return not has_blocks(w) or not geometry._lane_blocks(w.vehicle_pitch, k)


def clip(w: World, k: Key, y_from: float, y: float) -> float:
    """y を、通路 k の y_from から台が点を越えずに行ける区間の中へ寄せる（cea21 F21）。区間の端は、点から
    geometry._STEP_SIDE だけ内側（渡す場所と同じ。点の真上に台を止めない）。点が無ければ y のまま。"""
    if not has_blocks(w):
        return y
    lo, hi = 0.0, w.traffic.rules.height
    for b in geometry._lane_blocks(w.vehicle_pitch, k):
        if geometry._above(y_from, b):
            lo = max(lo, b + geometry._STEP_SIDE)
        else:
            hi = min(hi, b - geometry._STEP_SIDE)
    return min(max(y, lo), hi)


def round_m(w: World, k: Key) -> float:
    """通路 k の片方の枕地から、ほかの通路を 1 本渡って、反対の枕地の同じ x へ着く道のり（cea21 F21。_ahead・
    _full_on_the_way の 2 × 畝間 + H）。gate_m の、出る所と着く所が通路 k の中心の物（点が無ければ、今の値と同じ）。"""
    xk = _xc(w, k)
    return gate_m(w, xk, xk, k, 0.0)


def gate_m(w: World, x0: float, x1: float, skip: Key | None, dx_old: float) -> float:
    """枕地の上の x0 から、ほかの通路を 1 本渡って、反対の枕地の x1 へ着く道のり（_gates の「反対の枕地なら、ほかの
    通路を 1 本渡る」。cea21 F21）。点が無ければ今の式（dx_old = |x0 − x1|。畝間より小さければ、隣の通路まで往復）の
    まま。点があれば、点の無い通路 c（skip = 行き先の通路は除く。今の式も、行き先の通路を通り抜ける道は数えない）を渡る
    |x0 − c| + H + |c − x1| のいちばん小さい物（無ければ ∞）。"""
    ru = w.traffic.rules
    if not has_blocks(w):
        return (dx_old if dx_old >= ru.pitch - EPS else 2.0 * ru.pitch) + ru.height
    ms = [abs(x0 - _xc(w, c)) + ru.height + abs(_xc(w, c) - x1) for c in _lanes(w) if c != skip and free(w, c)]
    return min(ms) if ms else INF


def section(w: World, k: Key | None, y: float) -> int:
    """通路 k の y が、台の点で分かれた区間の何番め（下から。点の y と同じ y は下の側〈geometry._above〉）か
    （cea21 F21）。点が無い・枕地の上（k が None）は 0。同じ通路でも、区間が違えば、台は中を通って行けない。"""
    if not has_blocks(w) or k is None:
        return 0
    return sum(1 for b in geometry._lane_blocks(w.vehicle_pitch, k) if geometry._above(y, b))


def _lanes(w: World) -> list[Key]:
    """圃場の幅の中の通路（route._cross_keys の並びと同じ数え方。cea21 F21）。"""
    n = int(round(w.field.W / w.traffic.rules.pitch))
    return [k for k in range(0, n + 1) if -EPS <= _xc(w, k) <= w.field.W + EPS]
