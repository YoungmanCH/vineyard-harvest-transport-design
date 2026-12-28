"""15-4（すれ違いと混雑）の記録: 27 列の数え方の純関数（要件 (m1)(p2)。計画書 15-sim-fixes/F9-passing-congestion.md §2.8・§2.4）。

World や候補の状態を受け取らない。前の tick の事（歩けた tick の数・もう選んだ入口・引き返した通路）は、
呼ぶ側が持って、値で渡す。書き手 daily-command-list-00（2026-12-22）。
ここにあるのは、本体（use_record.py）が呼ぶ数え方だけ。待ちの回数の数え始め・tick の残りの秒・
0.5 m 取れずに通った数（(m2)）・台数の最大・詰まり・1 人あたりは、本体の側（cars.py・core.py・base.py）
に 1 つずつあるので、ここには置かない（同じ数え方を 2 か所に持たない。2026-12-23）。
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Literal


# (m1) 27 列（report.yaml の runs の最後の 27 列と同じ順）
COLUMNS: tuple[str, ...] = (
    "vehicle_width_m", "vehicle_length_m", "one_lane",        # 機体の全幅・全長、すれ違えない世界か
    "aisle_wait_s", "n_aisle_waits",                          # 入口で待った時間と回数
    "person_wait_s", "n_person_waits",                        # 人・箱で待った時間と回数
    "vehicle_wait_s", "n_vehicle_waits",                      # ほかの台と並べずに待った時間と回数
    "depot_wait_s", "n_depot_waits",                          # 拠点で待った時間と回数
    "n_yield", "yield_per_picker_s",                          # よけた回数と時間
    "person_block_per_picker_s", "n_person_blocks",           # 人が横・行く手の手前で待った
    "n_step_back", "make_way_per_picker_s",                   # 人が道を空けた回数と、失った時間
    "n_forced", "n_forced_crate",                             # 0.5 m 取れずに横を通った人・箱
    "n_detour", "n_retreat", "n_retreat_served",              # 遠回り、引き返し（2 列）
    "n_drop_shift", "drop_shift_m", "n_drop_nowhere",         # 箱をずらして置いた・置けなかった
    "max_in_segment", "stalled",                              # 同じ通路の台数の最大、打ち切り
)

Gate = tuple[int, int]                                        # (通路の番号, 端 0・1)
Cause = Literal["person", "crate", "vehicle"]
RetreatColumn = Literal["n_retreat", "n_retreat_served"]
RouteColumn = Literal["n_detour", "n_retreat", "n_retreat_served"]
LostPhase = Literal["yield", "wait"]


# ===== (m1) 人が手前で待った回数の数え方 =====


def block_count(walked_ticks: int | None, merge_ticks: int) -> int:
    """人が、乗り物の横・行く手の手前で止められた tick に足す回数（(p1)(p5) の列）。

    walked_ticks は、前に止められた tick の後、歩けた tick の数（前の tick も止められていれば 0。
    まだ 1 度も止められていなければ None）。歩けた tick が merge_ticks（2）以下で、また止められた時は、
    同じ 1 回（0 を返す）。超えていれば、新しい 1 回。
    """
    if walked_ticks is None:
        return 1
    return 0 if walked_ticks <= merge_ticks else 1


def walked_next(walked_ticks: int | None, blocked: bool, moved: bool) -> int | None:
    """block_count に渡す「歩けた tick の数」を、1 tick 進める（起点の決め 2026-12-22）。

    止められた tick は 0 に戻す。歩いて位置が変わった tick（moved）だけ 1 足す。間に摘んでいた tick
    （歩いても止められてもいない）は、数えず、回の切れ目にもしない（そのまま）。
    まだ 1 度も止められていなければ None のまま。止められた tick は、block_count を呼んだ後に進める。
    """
    if blocked:
        return 0
    if walked_ticks is None or not moved:
        return walked_ticks
    return walked_ticks + 1


# ===== (p2) 相の時間 =====


def lost_phase(waiting_robot: bool) -> LostPhase:
    """よけた・手前で待った・道を空けて失った秒を入れる相。

    ロボットを待っている人が道を空ける・戻る秒は、待ちのまま（"wait"）。そのほかは "yield"。
    """
    return "wait" if waiting_robot else "yield"


def make_way_seconds(lost_s: float, waiting_robot: bool) -> float:
    """`make_way_per_picker_s` の合計に足す秒（起点の決め 2026-12-22）。

    ロボットを待っている人が道を空ける・戻る秒は、足さない（0。ロボットを待つ時間に数える。
    待ちの記録を変えない）。そのほかの人は lost_s。回数（n_step_back。make_way_count）は、
    ロボットを待っている人も数える。
    """
    return 0.0 if waiting_robot else lost_s


def make_way_count(asked: bool, away: bool) -> int:
    """道を空けた回数: 頼まれて歩き始めた時に 1 回。元の位置へ戻り終えるまで（away）は増やさない。

    ロボットを待っている人も、同じに数える（秒だけ、make_way_seconds で足さない）。
    """
    return 1 if asked and not away else 0


# ===== (m1) 遠回り・引き返しの数え分け =====
def retreat_column(cause: Cause, turned: bool, counted_here: bool,
                   served_in_block: bool) -> RetreatColumn | None:
    """引き返し・後退を足す列（足さない時は None）。行き先が同じ間、通路ごとに 1 回。

    箱だけの組からの後退・ほかの台のための後退も、同じに、通路ごとに 1 回（起点の決め 2026-12-22）。
    「通路ごとに 1 回」は、原因（人・箱だけ・ほかの台）をまたいで 1 回（起点の決め B）。列は、初めに
    数えた時の原因で、2 つのうちのどちらか 1 つに入る。

    cause: "person" = 土台の道の先（その通路の残り）に、人・箱のために失う時間があり、反対の向きへ
    出る道を選んだ。"crate" = 箱だけで通れない組から出る後退。"vehicle" = ほかの台のために通路を
    空ける後退（(h13)(h15)）。
    turned = 向きを変えて、枕地へ向かい始めたか。前から、その向きへ進もうとしていた台は None
    （遠回りの方で数える。route_column が決める。呼ぶ側は、route_column だけを呼べばよい）。counted_here = 行き先が同じ間に、この通路でもう数えた。
    served_in_block = 土台の道を止めている組に、用を済ませた相手（受け渡した人・積んだ所に残る箱）
    がいる → 「用を済ませた後、来た側へ出た」。いなければ「途中でふさがれて引き返した」。
    ほかの台のための後退は、いつも「途中でふさがれて引き返した」。
    """
    if not turned or counted_here:
        return None
    if cause != "vehicle" and served_in_block:
        return "n_retreat_served"
    return "n_retreat"


def route_column(base_gate: Gate, chosen_gate: Gate, seen: Collection[Gate], aisle: int | None,
                 cause: Cause | None, turned: bool, served_in_block: bool,
                 retreats: Mapping[int, Cause]) -> RouteColumn | None:
    """この tick に選んだ道を、遠回り・引き返しのどの列に 1 足すか（足さない時は None）。

    遠回りか引き返しかは、この中で決まる（呼ぶ側は、事実だけを渡す）。行き先が同じ間の覚えは 2 つ:
    seen = もう選んだ入口（行き先が枕地なら出口）、retreats = 引き返し・後退を数えた通路 → その原因。
    aisle は、台が今いる通路（枕地なら None）。cause は、土台の道の先（その通路の残り）で失う時間の
    原因（"person" = 人・箱のために失う時間がある、"crate" = 箱だけで通れない組から出る後退、
    "vehicle" = ほかの台のために通路を空ける後退。どれも無ければ None）。turned は、向きを変えて
    枕地へ向かい始めたか。served_in_block は、止めている組に用を済ませた相手がいるか。

    1. 通路の中で、原因があり、向きを変えた → 引き返し・後退。retreat_column の列（その通路でもう
       数えていれば None）。遠回りには数えない。
    2. 引き返し・後退を数えた通路の中にいる間、後退（"crate"・"vehicle"）を数えた後は、同じ行き先の
       まま選ぶ道を、遠回りに数えない → None。
    3. そのほかで、土台の道と違う入口を新しく選んだ（seen に無い）→ "n_detour"。入口ごとに 1 回。
       前から、その向きへ進もうとしていた台（向きを変えていない）は、ここで数える。
    呼んだ後に、呼ぶ側は chosen_gate を seen に足し、返り値が引き返しの列なら retreats[aisle] = cause。
    """
    if aisle is not None and cause is not None and turned:
        return retreat_column(cause, True, aisle in retreats, served_in_block)
    if aisle is not None and aisle in retreats:
        return None
    if any(c != "person" for c in retreats.values()):
        return None
    if chosen_gate == base_gate or chosen_gate in seen:
        return None
    return "n_detour"
