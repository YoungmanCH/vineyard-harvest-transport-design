"""test_cea15_scenes_more.py の助け（台どうし・入口の列・拠点・箱の置き場所）。実装の中身に寄らない。

使うのは、_world15.py の助けと、差し込み口の begin_tick・drive だけ。`w.traffic` の中身は読まない。
"""
from __future__ import annotations

from tests import _world15 as W
from src.domain.models.field import Coordinate
from src.domain.ports import PhysicsParams
from src.sim_rt import traffic
from src.sim_rt.state import World
from src.sim_rt.traffic import use_ask
from src.sim_rt.traffic.core import INF, TrafficState

W038 = (0.38, 0.53)                             # 実験の機体 w038。横の範囲 0.53 ÷ 2 + 0.5 = 0.765
Move = tuple[int, Coordinate]                   # （台の番号, 行き先）


def free_world(phys: PhysicsParams, training: str, r: int) -> World:
    """60 × 40 m の垣根・台 r 台（みな拠点 (0, 0)・用事なし）。人はみな奥の枕地の上 (40, 40)。"""
    w = W.lane_world(phys, training, r)
    for robot in w.robots:
        robot.serving, robot.goal = None, None
    return w


def tick_all(w: World, moves: list[Move], step: float) -> dict[int, bool]:
    """1 tick（0.5 s）: moves の台を、番号順に、行き先へ step [m] ずつ進める（手前で止まる距離 0）。
    台ごとの「着いたか」を返す。moves に無い台は、その場にいるだけ（動かさない）。"""
    traffic.begin_tick(w, 0.5)
    arrived: dict[int, bool] = {}
    for rid, target in sorted(moves):
        w.robots[rid].pos, arrived[rid] = traffic.drive(w, rid, target, step, stop=0.0)
    return arrived


def ask_cost(w: World, tr: TrafficState, rid: int, k: int, y0: float, y1: float,
             skip: frozenset[int] = frozenset(), ask_target: bool = False, allow_exit: bool = True,
             approach_m: float = 0.0) -> tuple[float, float]:
    """use_ask.plan の結果の (台が遅れる秒の最大, 人が失う秒の和)。頼めない人・箱が道をふさいでいれば
    (INF, INF)、頼む人がいなければ (0, 0)。"""
    items = use_ask.plan(w, tr, rid, k, y0, y1, skip, ask_target, allow_exit=allow_exit,
                         approach_m=approach_m)
    if items is None:
        return INF, INF
    return max((i.est.delay_s for i in items), default=0.0), sum((i.est.lost_s for i in items), 0.0)
