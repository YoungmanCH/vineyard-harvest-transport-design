"""sim / theory が必要とする「物理パラメータ」の抽象ポート（依存性逆転＝DIP）。

下位層（domain / sim）はこの Protocol だけに依存し、config の具体（pydantic ExperimentSpec）が
**構造的に**これを満たす。これで domain→config の依存逆転を断つ（physics の単一ソースは config の
入力検証層に置いたまま、domain は「自分が必要とする形」だけを宣言する）。

ここに並ぶのは robot / picker / crate / dispatch / breaks ＝ sim と theory が実際に読む面のみ。
conditions / trainings は harness（experiment / config 層）が読む面なのでここには含めない。
"""
from __future__ import annotations

from typing import Mapping, Protocol

from .models.robot import RobotStatus


class RobotOverridePort(Protocol):
    speed: float | None
    exchange_time: float | None
    unload_time: float | None


class PickerOverridePort(Protocol):
    request_delay: float | None
    self_unload_time: float | None


class RobotParamsPort(Protocol):
    speed: float
    exchange_time: float
    unload_time: float
    pickup_radius: float                     # m  人手前で停止する距離（0=完全一致）
    bin_capacity: int                        # 箱  1 巡回で積める箱数 κ（1=従来・cea02）
    unload_time_per_crate: float             # s/箱  拠点で 1 箱ごとにかかる降ろす時間（既定 0・cea02）
    ground_load_time: float                  # s/箱  畝に置かれた箱を 1 箱積む時間（置き運用・cea07）
    per_operator: int                        # 台  遠隔操作で 1 人が受け持つ台の数（1・2。既定 1・cea16-2）
    switch_time: float                       # s   1 人 2 台で、走らせる台を替える時の切り替えの秒（既定 0・cea16-2）
    initial_status: RobotStatus
    overrides: Mapping[int, RobotOverridePort]


class HelpParamsPort(Protocol):
    enabled: bool                            # 終盤の手伝いありか（cea12。既定は偽＝従来と同じ）
    min_share_kg: float                      # kg  取り分の下限
    min_share_vines: float                   # 本  取り分の下限（株の本数。垣根は 1 面の分）
    min_pick_to_walk: float                  # -   取り分を摘む時間 ÷ そこまで歩く時間の下限


class HandcartParamsPort(Protocol):
    enabled: bool                            # 手押し運搬車で運ぶか（cea18。既定は偽＝従来と同じ）
    team_size: int                           # 人  1 台を使う組の人数
    crates: int                              # 箱  1 台に載せる箱の数
    swap_time: float                         # s   拠点で、満杯の 1 箱を降ろして空箱を 1 つ積む時間
    push_speed_mean: float | None            # m/s 拠点との往復で、押して歩く速さの平均（None は歩く速さ）
    push_speed_cv: float                     # -   押して歩く速さの、押す人ごとの変動係数


class PickerParamsPort(Protocol):
    harvest_rate: float
    walk_speed_mean: float
    walk_speed_cv: float
    carry_speed_factor: float                # 満杯運搬の減速係数（doc31 F1。1.0=空身と同速）
    request_delay: float
    self_unload_time: float
    drop_time: float                         # s  満杯の箱を置いて空箱を取る時間（置き運用・cea07）
    self_carry_crates: int                   # 箱  自分で運ぶ時に 1 回に持つ箱の数（cea15 F18。1 = 従来）
    help: HelpParamsPort                     # 終盤の手伝い（cea12）。sim_rt.helping だけが読む
    handcart: HandcartParamsPort             # 手押し運搬車（cea18）。sim_rt.handcart と runner だけが読む
    overrides: Mapping[int, PickerOverridePort]


class CrateParamsPort(Protocol):
    capacity: float


class DispatchParamsPort(Protocol):
    wait_aware_dwell_weight: float
    gate_estimate: str                       # 自己運搬ゲートの見積り: legacy（従来式・既定）| rollout（先読み・cea02）
    full_order: str                          # 満杯の人の配車順: pid（既定）| fifo（満杯になった順・cea02）| nearest | wait_aware（cea15 F14）


class BreaksParamsPort(Protocol):
    enabled: bool
    work_block: float
    break_dur: float


class CrateSizePort(Protocol):
    """地面の箱の外寸（15-4）。"""
    length: float                            # m  長い辺
    width: float                             # m  短い辺（畝の中心線からの、箱の外側の端）
    height: float                            # m


class VehicleBodyPort(Protocol):
    """機体の外形（15-4）。"""
    width: float                             # m  全幅
    length: float                            # m  全長
    turn: str                                # in_place | radius
    turn_radius: float | None                # m  turn が radius の時だけ


class PersonSpacePort(Protocol):
    """人の幅と、よける時間（15-4）。"""
    work_width: float                        # m  摘む人の幅
    yield_width: float                       # m  樹冠に寄った人の幅
    yield_time: float                        # s  よける 1 回の時間


class TrafficParamsPort(Protocol):
    """混雑の設定の全体（15-4）。PhysicsParams には載せない: 持たない物理が今までどおり通るように、
    読む側は `getattr(phys, "traffic", None)` で、あれば使う。"""
    vehicle: VehicleBodyPort
    crate: CrateSizePort
    person: PersonSpacePort
    side_margin: float                       # m  畝の中心線から機体まで
    pass_gap: float                          # m  すれ違う 2 台の間
    person_gap: float                        # m  人・地面の箱から機体まで
    headland_width: float                    # m  枕地の幅
    depot_spots: int                         # 台  拠点で同時に降ろせる台数
    person_time_weight: float                # -   人の 1 秒を、台の何秒と数えるか


class PhysicsParams(Protocol):
    """sim / theory に注入する物理パラメータの面（config.ExperimentSpec が構造的に満たす）。"""
    robot: RobotParamsPort
    picker: PickerParamsPort
    crate: CrateParamsPort
    dispatch: DispatchParamsPort
    breaks: BreaksParamsPort
