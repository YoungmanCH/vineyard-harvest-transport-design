"""幾何・時間の純関数。状態を変えない・engine 非依存＝単体テスト可能。

会合点 F(k)・距離・移動/満杯時間・部分箱割合の式の単一ソース。engine はこれらを薄いラッパで公開し
（travel_time / fill_walltime / next_crate_mass_frac）、dispatcher 契約は無改修のまま。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..domain.geometry import distance

if TYPE_CHECKING:                       # 型のみ（実行時 import しない＝循環回避）
    from .state import SimState, PickerRuntime
    from .crew import LaborCalendar
    from ..domain.models.field import Coordinate


def frac_after(plot_yield: float, crates: int, box_kg: float) -> float:
    """crates 個収穫し終えた時点の進捗（質量割合）∈[0,1]＝min(crates·box_kg, 収量)/収量。

    「収穫済み crates_done での位置」も「次の満杯 crates_done+1 の位置」も同じこの式で出す（単一ソース）。
    box_kg＝箱容量 [kg]（注入された params.crate.capacity）。
    """
    return min(crates * box_kg, plot_yield) / plot_yield if plot_yield > 0 else 0.0


def full_pos(state: "SimState", p: "PickerRuntime") -> "Coordinate":
    """満杯(=現 crate の収穫区間終端 F(k))の picker 位置。robot 会合点・待ち/交換の表示位置。"""
    return state.harvest_pos(p.pid, frac_after(state.plot_yield(p.pid), p.crates_done + 1,
                                               state.physics.crate.capacity))


def dist_to(state: "SimState", p: "PickerRuntime") -> float:
    """集荷拠点から満杯位置 F(k) までの距離 [m]（集荷拠点往復型の配車距離・policy 不変の核）。"""
    return distance(state.field.depot, full_pos(state, p))


def travel_time(d: float, speed: float) -> float:
    """距離 d [m] を speed [m/s] で走破する所要時間 [s]（speed は呼び出し側が注入＝個体別 or fleet 公称）。"""
    return d / speed


def fill_walltime(calendar: "LaborCalendar | None", t_start: float, rate: float, frac: float = 1.0) -> float:
    """収穫速度 rate [crates/h] で 1 箱が満杯になる wall 時刻 [s]。

    純収穫時間 H = (3600/rate)·frac（frac は満杯箱に占める質量割合・最後の部分箱のみ <1）。
    休憩あり（calendar）なら休止を飛ばして消化、休憩なし（None）は t_start + H。
    """
    h = (3600.0 / rate) * frac
    return t_start + h if calendar is None else calendar.add_work(t_start, h)


def crate_mass_frac(capacity: int, plot_yield: float, crates_done: int, box_kg: float) -> float:
    """次に満たす箱が満杯(box_kg)に占める質量割合 ∈ (0,1]（最後の部分箱のみ <1）。

    最後の箱（= capacity 番目）は担当範囲の収量の余り（収量 − box_kg·(capacity−1)）。box_kg＝箱容量 [kg]。
    """
    if crates_done + 1 < capacity:
        return 1.0
    rem = plot_yield - box_kg * (capacity - 1)
    return max(0.0, min(1.0, rem / box_kg)) if box_kg > 0 else 1.0
