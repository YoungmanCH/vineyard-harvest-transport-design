"""巡回型: 出荷地点からの距離順に並べた共通ルートを、複数ロボが間隔を空けて掃く。

位置づけ: 作業者要求を見ない「配車なし」のベースライン。巡回監視(patrolling)理論の
**循環(cyclic)戦略**にあたる（demand-agnostic＝需要非依存）。固定グループ(partition)ではなく
全ロボが1本の共通ルートを位相をずらして共有するため、特定個人にロボが固定されない（aging 項なし）。

根拠・データソース（巡回監視理論＋物流）:
- 最大待ち間隔: 長さ C のルートに k 台を等間隔配置すると任意地点の最大訪問間隔は L = C/k
  （On Cyclic Solutions to the Min-Max Latency Multi-Robot Patrolling, arXiv:2203.07280, 2022）。
  循環解は min-max latency 最適の 2(1-1/k)-近似（k=2 で最適、多数台で最大 2 倍まで離れうる）。
- 戦略分類 cyclic / partition / reactive: Chevaleyre 2004、Machado ら（patrolling survey）。
  本方式は cyclic。発想元は物流の milk-run（事前順序で複数地点を巡回し回収）。
- 農業収穫物流で固定巡回を明示ベースラインにした実証研究は未特定＝「配車なしの下限」を本研究で
  自前に測る意義（literature/topic-fixed-patrol-vineyard.md）。
"""
from __future__ import annotations

import bisect

from .base import Dispatcher
from ..sim import Engine, commands
from ..sim.state import RobotRuntime


class RoundRobin(Dispatcher):
    name = "round_robin"

    def __init__(self) -> None:
        self._order: list[int] = []      # 共通巡回ルート: picker index を出荷地点距離の昇順に並べた固定列
        self._pos: dict[int, int] = {}   # rid [—] → ルート上の現在位置（self._order の添字）

    def setup(self, sim: Engine) -> None:
        """共通ルートを作り、R 台を距離の累積で等間隔の位相に置いて巡回を開始する。

        ロボ k は累積距離 ≈ k·Σd/R の地点から開始するため、全台が 1 本のルートを位相だけ
        ずらして掃く（特定個人に固定されない）。
        """
        pickers = sim.state.pickers

        # 出荷地点からの距離（setup 時＝起点位置）の昇順に並べた共通巡回ルート（固定）
        self._order = sorted(
            range(len(pickers)),
            key=lambda i: (sim.state.depot_distance(pickers[i]), i)
        )

        # 位相座標 = 出荷地点距離の累積。phase[j] = order[0..j] の depot 距離の総和
        # （order は depot 距離の昇順なので単調増加＝「ルートをどこまで進んだか」の目安）。
        phase, acc = [], 0.0
        for i in self._order:
            acc += sim.state.depot_distance(pickers[i])
            phase.append(acc)

        # R 台を位相で等間隔に配置: ロボ rid を「累積位相が (rid/R)·総距離 を最初に超える picker」から開始。
        total, R = acc, len(sim.state.robots)            # R = ロボ台数（= cond.R。Engine は条件を持たない）
        for robot in sim.state.robots:
            target = robot.rid * total / R                   # このロボの開始位相 [m]
            start = bisect.bisect_left(phase, target)        # phase[start] >= target の最小 start
            self._pos[robot.rid] = start
            commands.start_patrol_leg(sim, robot, self._order[start])

    def on_arrive_at_waypoint(self, sim: Engine, robot: RobotRuntime) -> None:
        """巡回脚の到着先で分岐: 満杯なら回収、全収穫済みなら停止、休憩中は depot 待機、それ以外は次の作業者へ。"""
        picker = sim.state.pickers[self._order[self._pos[robot.rid]]]
        if sim.state.is_pending(picker):
            commands.service(sim, robot, picker)        # 満杯 → 回収 → 出荷地点 → on_robot_idle で次へ
        elif sim.state.all_pickers_completed():
            commands.park(sim, robot)                             # 全収穫済みなら停止
        elif sim.in_break():
            commands.park_until_work(sim, robot)        # 休憩中は巡回せず depot へ戻って待機
        else:
            self._round_robin(sim, robot)               # 満杯でなければ次の作業者へ

    def on_robot_idle(self, sim: Engine, robot: RobotRuntime) -> None:
        """回収・荷下ろし後の再開: 全収穫済みは停止、休憩中は depot 待機、それ以外はルートの次の作業者へ。"""
        if sim.state.all_pickers_completed():
            commands.park(sim, robot)
        elif sim.in_break():
            commands.park_until_work(sim, robot)        # 休憩中は巡回せず depot 待機
        else:
            self._round_robin(sim, robot)

    def _round_robin(self, sim: Engine, robot: RobotRuntime) -> None:
        """ルート上の次の作業者へ進み、次の巡回脚を出す（末尾は先頭へ循環）。"""
        self._pos[robot.rid] = (self._pos[robot.rid] + 1) % len(self._order)
        commands.start_patrol_leg(sim, robot, self._order[self._pos[robot.rid]])
