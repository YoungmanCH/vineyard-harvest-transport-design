"""満杯時「自分で運ぶ vs ロボに任せる」の経済性判定（reject 方針の単一ソース・純関数）。

engine から切り出した判定ロジック（呼び手は wait_aware_reject と engine の薄い委譲のみ）。状態は変えない
＝見積りだけ。engine はこれを 1 行委譲で公開する（dispatcher / test の API は不変）。
"""
from __future__ import annotations

import heapq

from . import kinematics as kin
from .state import PickerRuntime, SimState
from ..domain.models.robot import RobotStatus


def _travel_time(state: SimState, p: PickerRuntime) -> float:
    """集荷拠点→満杯位置 F(k) の片道移動時間 [s]（fleet 公称速度）。"""
    return kin.travel_time(kin.dist_to(state, p), state.physics.robot.speed)


def self_carry_time(state: SimState, p: PickerRuntime) -> float:
    """作業者 p が満杯箱を自分で集荷拠点へ運ぶ非生産時間 [s] = 歩行 + 荷下ろし。

    通常は往復（空 crate を持ち帰る）＝ 2·(片道距離)/v_walk + SELF_UNLOAD_TIME。
    ただし**最終箱（残り 1 個）は片道**（持ち帰り不要）＝ (片道距離)/v_walk + SELF_UNLOAD_TIME。
    荷下ろしは作業者専用の SELF_UNLOAD_TIME（ロボの UNLOAD_TIME とは別概念・config 管理）。
    距離は travel_time と同じ depot_distance（同一経路）。v_walk 未設定は明示エラー。
    """
    vw = p.v_walk                              # 作業者ごとの積載歩行速度（純 Picker の不変パラメータ）
    if vw is None or vw <= 0:
        raise ValueError(
            "self_carry_time requires picker.v_walk > 0 (reject/self_transport 用の歩行速度)"
        )
    one_way = state.depot_distance(p) / vw
    remaining = state.capacity[p.pid] - p.crates_done   # 今満ちた箱を含む残数
    legs = 1 if remaining <= 1 else 2                    # 最終箱は片道、それ以外は往復
    return legs * one_way + p.self_unload_time


def robot_service_time(state: SimState, p: PickerRuntime, t: float, t_cycle: float) -> float:
    """いまロボに任せた場合に作業者 p が収穫を再開できるまでの非生産時間 [s]。

    = (ロボが p に向けて出発できるまでの待ち) + 片道移動で到着 + 交換（EXCHANGE_TIME）。
    待ちは**キューの順番**を織り込む: p の前に並ぶ要求数 ahead（＝いま pending の他要求。p は最後に
    並んだ）を、各ロボの再稼働（idle=即時／busy=robot_free_at、使うたび +T_cycle）で先に捌き、
    ahead+1 番目に空いたロボが p に来る時刻で見積もる。空きロボが足りれば待ち 0（到着＝travel）、
    混雑（自分の前が多い・全ロボ塞がり）ほど待ちが伸びる。

    近似（既知の限界）: (1) ahead は「いま pending の他要求すべて」を自分より前と数えるが、
    wait_aware の優先規則（travel−dwell 順）は反映しない＝近い p は実際は先に処理されうる。
    (2) 再稼働間隔に設計平均 T_cycle を使う（近い/遠い picker で実サイクルは違う）。
    (3) 空いたロボが必ず p へ来る前提＝楽観。＝reject 発火数は妥当な推定であり厳密値ではない。
    """
    ahead = max(0, len(state.pending_pickers()) - 1)    # p より前に並ぶ要求数
    avail = [t if r.status == RobotStatus.WAITING_AT_DEPOT else r.free_at
             for r in state.robots]
    heapq.heapify(avail)
    for _ in range(ahead):                              # 前の要求を最早ロボから順に捌く
        a = heapq.heappop(avail)
        heapq.heappush(avail, max(a, t) + t_cycle)      # そのロボは 1 サイクル後に再び空く

    depart = max(heapq.heappop(avail), t)               # p に来るロボが出発できる時刻
    wait = (depart - t) + _travel_time(state, p)        # 出発→到着までの待ち
    return wait + state.physics.robot.exchange_time     # reject 見積りの公称交換時間


def self_carry_beats_robot(state: SimState, p: PickerRuntime, t: float, t_cycle: float) -> bool:
    """自分で運ぶ方が、ロボに任せるより作業者の非生産時間が短いか（混雑も織り込む）。"""
    return self_carry_time(state, p) < robot_service_time(state, p, t, t_cycle)
