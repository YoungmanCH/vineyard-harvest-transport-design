"""世界の可変状態（データのみ・時間を進めるのは Clock。cea07 の tick_end は engine が書く写し）。複数ピッカー/ロボに対応。

picker/robot は FSM の相（phase）と座標を持つ可変ランタイム。World は空間状態（全 picker/robot・
未処理の満杯要求 requests・搬出量・移動距離）。各 picker の在荷クレートは ≤1（満杯で WAITING）。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

from ..domain import geometry
from ..domain.models.bunch import Bunch
from ..domain.models.field import Coordinate, Field
from ..domain.units import HarvestUnit

if TYPE_CHECKING:                                # cea10: 型の名前だけ（depot は state を読むので、ここでは読み込まない）
    from .depot import DepotRun
    from .traffic import TrafficState            # cea15 F9: 同じく型の名前だけ（traffic は state を読む）
    from .haul import HaulState                  # cea14: 同じく型の名前だけ（haul は state を読む）


class P(Enum):
    MOVING = auto()
    PICKING = auto()
    WAITING = auto()
    DONE = auto()
    SELF_TO_DEPOT = auto()
    SELF_RETURN = auto()        # 自己運搬：往路 / 復路
    BREAK = auto()              # 固定休憩中。相は変えず休止秒だけ別勘定（Σphase_s=makespan を保つ・doc04 付録A）
    EXCHANGING = auto()         # ロボ交換ハンドシェイク中。作業者も交換時間だけ拘束＝Peng e_i（doc05・05_eff_idle_and_rho）
    DEPOT_PUSH = auto()         # cea10: 拠点を動かしている（拠点まで歩く・そばで待つ・押す・元の場所へ戻る）。摘まない
    YIELD = auto()              # cea15 F9: 乗り物をよけて手を止めた・乗り物の手前で待った・道を空けた秒。
    #                             休憩と同じに、人の今の相は変えず、秒だけを別に数える（数えるのは sim_rt.traffic）
    STEP_OUT = auto()           # cea21: 箱を持って、ロボットが来られる所（渡す場所）へ歩いている。摘まない
    STEP_BACK = auto()          # cea21: 渡す場所で箱を手放し、元の場所へ空身で戻っている。摘まない


class R(Enum):
    IDLE = auto()
    TO_PICKUP = auto()
    TO_DEPOT = auto()
    RETURNING = auto()          # 担当なしで depot へ空車帰還（畑での IDLE 取り残し禁止・doc29）
    AT_PICKUP = auto()          # 交換直後・荷台に空きあり（cea02）。policy が次の集荷を与えなければ TO_DEPOT へ


@dataclass
class PickerRT:
    pos: Coordinate
    seq: tuple[Bunch, ...]      # 担当果房（収穫順）
    i: int = 0                  # 次に摘む果房 index（= 消費済み本数）
    crate_kg: float = 0.0       # 現クレートの中身
    pick_left: float = 0.0      # 現果房の残り質量
    phase: P = P.MOVING
    phase_s: dict[P, float] = field(default_factory=lambda: {p: 0.0 for p in P})
    # ↑ 相ごと累積時間 [s]（収穫=PICKING/待ち=WAITING/歩行=MOVING/自己運搬=SELF_*/遊休=DONE）。
    #   Σphase_s=makespan＝per-picker 時間収支の唯一のソース（旧 pick_s/wait_s を統合）。
    rate_kg_s: float = 0.0      # 個別収穫速度 [kg/s]（runner が設定。0=phys 既定で代用＝後方互換）
    fills: list[float] = field(default_factory=list)   # 各箱の正確な収穫秒（adaptive 予測の履歴）
    box_s: float = 0.0          # 現箱の正確な収穫秒の累積（Σ amt/rate＝box/rate。真rate 推定用）
    home: Coordinate | None = None   # 自己運搬の復帰点（出発位置）。最後の箱では None にする（改訂 2）
    hand: Coordinate | None = None   # cea21: 箱を渡す場所（段差へ運んでいる間だけ持つ）
    last_box_out: bool = False       # cea12: 空いた単位も手伝う相手も無く、最後の箱を出した（手放した後は、相手を探さずに終わる。仕様書 W-12）
    busy_s: float = 0.0         # 自己荷下ろし中の残り時間 [s]
    cur_wait_s: float = 0.0     # 進行中の待ちイベントの長さ [s]（解除時に waits へ積む）
    waits: list[float] = field(default_factory=list)   # 完了した待ちイベント毎の長さ [s]（最悪値/裾の集計用）
    travel_m: float = 0.0       # この作業者の累積移動距離 [m]（全体 picker_travel_m の内訳）
    crates: int = 0             # 満杯にした箱数 [件]（ロボ交換＋自己運搬・解決地点で計上）
    carried_kg: float = 0.0     # 収穫し手放した総質量 [kg]（全体 delivered_kg の内訳）
    work_since_break_s: float = 0.0   # 前回休憩からの作業時間 [s]（rest/DONE は数えない・固定休憩 doc06/02 §12）
    rest_remaining_s: float = 0.0     # 残り休憩 [s]（>0 なら休憩中＝純粋 rest・doc06/02 §12）
    # 改訂 2: tick の端数の持ち越し
    credit_s: float = 0.0       # 前の tick で待ちから外した秒。次の tick の予算に足す
    wait_tick_s: float = 0.0    # この tick に計上した待ち [s]（待ちを解く側が外せる上限）
    resumed: int = 0            # 箱を手放して収穫に戻った回数（箱ごとの記録がこの数で箱を閉じる）
    # cea15 記録（15-2）。下の 9 つは記録だけで、動きは読まない
    carry_m: float = 0.0        # 箱を持って拠点へ歩いた距離 [m]（自分で運ぶ行き。travel_m の内訳）
    return_m: float = 0.0       # 拠点から空身で戻った距離 [m]（自分で運ぶ帰り。travel_m の内訳）
    handed_kg: float = 0.0      # ロボットの荷台に載せた箱の重さ [kg]（交換・追従。carried_kg の内訳）
    dropped_kg: float = 0.0     # 畝に置いた箱の重さ [kg]（置き運用。carried_kg の内訳）
    self_kg: float = 0.0        # 自分で拠点へ運んだ箱の重さ [kg]（carried_kg の内訳）
    self_kg_m: float = 0.0      # 自分で運んだ 重さ × 距離 [kg·m]
    wait_robot_s: float = 0.0   # ロボットに載せた箱の待ちの合計 [s]（waits の内訳）
    wait_self_s: float = 0.0    # 待ってから自分で運ぶに切り替えた箱の、切り替えるまでの待ちの合計 [s]（waits の内訳）
    n_self_waited: int = 0      # 待ってから自分で運ぶに切り替えた箱の数 [件]
    end_wait_ids: list[int] = field(default_factory=list)   # cea15 F16 記録: 最後の端数の箱の待ちが、waits の何番目か（動きは読まない）
    # cea15 F18（15-10）: 自分で運ぶ時に、満杯の箱を手元に置いて次の箱を摘む（2 箱まとめて運ぶ）
    held_kg: float = 0.0        # 手元に置いた満杯の箱の中身の合計 [kg]（crate_kg は、今摘んでいる箱だけ）
    held_n: int = 0             # 手元に置いた満杯の箱の数 [箱]（0 か 1）
    self_trips: int = 0         # 記録: 自分で拠点へ運んだ回数 [回]（2 箱を運んだ 1 往復は 1 回。動きは読まない）
    # cea21 記録。下の 3 つは記録だけで、動きは読まない（秒は phase_s の STEP_OUT・STEP_BACK）
    n_step_out: int = 0         # 箱を渡す場所まで運んだ回数 [回]（渡す場所に着いた時に数える）
    step_out_m: float = 0.0     # 箱を持って渡す場所へ歩いた距離 [m]（travel_m の内訳）
    step_back_m: float = 0.0    # 渡す場所から空身で元の場所へ戻った距離 [m]（travel_m の内訳）
    # cea15 F24: 入れない区間で箱ができ、運び方（か運ぶ側）を、この tick の配車が決める（World.shut_first の世界だけ。
    #   tick の終わりには、いつも偽）
    undecided: bool = False


@dataclass
class RobotRT:
    pos: Coordinate
    # 個体値（None=個体指定なし＝全体の既定スカラを使う。使う側が kin.value_or で解決・doc30）。
    # 速度に 0.0 を既定にしない（0 速度＝移動 0/ゼロ除算の不正状態を構造体に持たせない）。
    speed: float | None = None          # この機の速度 [m/s]（None=phys.robot.speed）
    exchange_time: float | None = None  # この機の交換時間 [s]（None=phys.robot.exchange_time）
    unload_time: float | None = None    # この機の荷下ろし時間 [s]（None=phys.robot.unload_time）
    phase: R = R.IDLE
    carrying_kg: float = 0.0
    busy_s: float = 0.0         # 交換/荷下ろしの残り時間
    serving: int | None = None  # 担当中のピッカー pid（None=空き）
    busy_total_s: float = 0.0   # この機の累積稼働秒 [s]（移動＋交換＋荷下ろし）＝ロボ別 util の分子
    travel_empty_m: float = 0.0  # 空車で動いた距離 [m]（集荷へ向かう・空走率の分子）
    travel_loaded_m: float = 0.0  # 実車で動いた距離 [m]（デポへ運ぶ）
    n_served: int = 0           # この機が担当（交換）した箱数 [件]（全体 n_exchanges の内訳）
    ready: bool = True          # 改訂 2: 前の tick を拠点で待機して終えた（初めは拠点で待機している）
    bin_count: int = 0          # 荷台の箱数 [件]（0..κ・cea02。拠点で降ろすと 0 に戻る）
    n_tours: int = 0            # 拠点で降ろした回数＝巡回数 [回]（cea02。κ=1 では n_served に一致）
    # cea03: 記録だけに使う数（動きは読まない）
    n_tours_1: int = 0          # 1 箱で降ろした巡回の回数
    n_tours_2: int = 0          # 2 箱で降ろした巡回の回数
    n_tours_3p: int = 0         # 3 箱以上で降ろした巡回の回数
    room_pending: bool = False  # 荷台に空きを残して交換した後、次の行き先をまだ記録していない
    n_next_full: int = 0        # 空きを残した交換の後、満杯で待つ人へ向かった回数
    n_next_early: int = 0       # 同じく、満杯前の人（出る期限が来た人）へ向かった回数
    n_next_depot: int = 0       # 同じく、回る相手が無く拠点へ向かった回数（cea15 F11: 途中で呼び戻された分は、相手の方に数え直す）
    n_recalled: int = 0         # cea15 F11: 荷台に空きを残して拠点へ向かう途中で、次の相手・箱へ呼び戻された回数（記録だけ）
    goal: Coordinate | None = None   # cea15: 満杯前の相手へ出た時の行き先（配車が見込んだ、満杯になる場所）。None なら相手の今いる場所へ向かう
    noted_depot: bool = False   # cea15 F11: いちばん新しい「空きを残した交換の後の行き先」を、拠点と数えた（呼び戻された時に数え直す。記録だけ）
    second: bool = False        # cea15 F19: 2 台めの役（1 台めが向かっている人の、次の箱〈最後の端数の箱〉のために出た）。配車が書く。受け取ったら外す
    n_second: int = 0           # cea15 F19 記録: 2 台めとして出た回数
    wait_second_s: float = 0.0  # cea15 F19 記録: 2 台めの役の間に、相手（見込んだ場所）のそばで待った秒（wait_empty_s・wait_loaded_s の内訳）
    was_second: bool = False             # cea15 F20: 2 台めの役から 1 台めになった台（その用の間。受け渡し・外れで消える）
    aisle_wait_after_second_s: float = 0.0   # cea15 F20: was_second の間に、通路の入口で待った秒（混雑の世界。aisle_wait_s の内訳）
    # cea15 記録（15-2）。下の 7 つは記録だけで、動きは読まない
    wait_empty_s: float = 0.0   # 空で、相手（または見込んだ場所）のそばで満杯を待った時間 [s]（busy_total_s の内訳）
    wait_loaded_s: float = 0.0  # 箱を積んだまま、同じく待った時間 [s]（busy_total_s の内訳）
    n_tours_3: int = 0          # 3 箱で降ろした巡回の回数（n_tours_3p の内訳。下の 3 つも）
    n_tours_4: int = 0          # 4 箱で降ろした巡回の回数
    n_tours_5: int = 0          # 5 箱で降ろした巡回の回数
    n_tours_6p: int = 0         # 6 箱以上で降ろした巡回の回数
    n_tours_full: int = 0       # 満載（積載と同じ箱数）で降ろした巡回の回数
    wait_seen: int = 0          # 上の 3 つを数えた時に、満杯で待っていた人数の合計
    due_seen: int = 0           # 同じ時に、出る期限が来ていた満杯前の人数の合計（予測型の配車だけが数える）
    # cea07: 置き運用（畝に置かれた箱を集める）。ほかの方式では target は None・bin_log は空のまま
    target: "GroundCrate | None" = None   # 向かっている畝の箱（配車 GroundOldest が当てる。積み始めたら None）
    bin_log: list[tuple[int, float, float]] = field(default_factory=list)
    # ↑ 荷台にある畝の箱の（番号, 置かれた時刻 [s], 積み始めた時刻 [s]）。拠点に着いたら World.crate_log へ移す（記録だけ）
    # cea09: 追従（1 人に 1 台が付く）。ほかの方式では mate は None・attached は False・leave_s は None・load_on_return は False のまま
    mate: int | None = None       # 付く相手の作業者 pid（配車 Follow が最初の tick に決める。変えない）
    attached: bool = False        # 相手のそばに付いている（付いている間は、相手が動いた分だけ、その tick のうちに寄る）
    leave_s: float | None = None  # 拠点へ出る時刻を、この tick の終わりの何秒前かで持つ（agents.start_load が書き、_escort が読んで消す）
    load_on_return: bool = False  # 相手のそばへ戻り着いたら、相手が持って待っている箱を荷台に載せる（配車 Follow が F2 で書き、_escort が読んで消す）
    # cea16-2: 遠隔操作で 1 人 2 台（1 人 1 台では、op は None のまま。下の 4 つも初めの値のまま）
    op: int | None = None         # 受け持つ操作する人の番号（World.operators の添字）
    op_since: float | None = None # 人を待ち始めた時刻 [s]（走り出したら、または走る用が無くなったら None）
    op_asked: float = -1.0        # 人を求めた（remote.ask を呼んだ）tick の終わりの時刻 [s]
    op_moving: bool = False       # 人を持って、走りの途中で tick を終えた
    op_wait_s: float = 0.0        # 記録: 人を待った秒 [s]（busy_total_s の内訳）
    # cea15 F24: load_on_return の箱を載せて満載になったら、相手は台が戻るまで待つ（F1。通れない所のある世界だけ）
    wait_return: bool = False

    @property
    def travel_m(self) -> float:                 # 累積移動距離 [m]＝空車＋実車（単一ソース・旧フィールドの代替）
        return self.travel_empty_m + self.travel_loaded_m


@dataclass
class OperatorRT:
    """cea16-2: 遠隔操作する人 1 人。受け持つ台は robots（番号の順に 2 台）。同時に走らせるのは 1 台（sim_rt.remote）。"""
    robots: tuple[int, ...]
    switch_s: float = 0.0         # 走らせる台を替える時の切り替えの秒 [s]（robot.switch_time）
    holder: int | None = None     # 人を持っている台（走っている台、または切り替えの先の台）
    attending: int | None = None  # 人が今見ている台（替える時に、切り替えの秒が要るかを決める）
    ready_at: float = 0.0         # holder が走り出せる時刻 [s]（切り替えの終わり）
    used_until: float = 0.0       # 人を放した台が走った、最後の tick の終わりの時刻 [s]
    arrived_at: float = 0.0       # 人を放した台が着いた時刻 [s]
    drove_tick: float = 0.0       # 人を持つ台が走った、最後の tick の終わりの時刻 [s]
    last_driver: int | None = None   # 最後に走った台
    last_stop: float = 0.0        # 最後に走った台が、走りを止めた時刻 [s]（tick の終わりまで走った時は、その時刻）
    drive_s: float = 0.0          # 記録: 台を走らせた秒 [s]
    n_switch: int = 0             # 記録: 走らせる台を替えた回数 [回]


@dataclass(frozen=True)
class Request:
    """満杯クレートの集荷待ち。pid のピッカーが pos で待っている。"""
    pid: int
    pos: Coordinate


@dataclass(frozen=True)
class GroundCrate:
    """畝に置かれた箱（cea07）。置いた人はその場を離れるので、位置と質量を箱が持つ。"""
    cid: int                    # 置かれた順の通し番号（0 始まり）
    pid: int                    # 置いた作業者
    pos: Coordinate             # 置かれた位置（作業者が箱を満たした位置）
    kg: float                   # 箱の中身 [kg]
    t_put: float                # 置かれた時刻 [s]（記録と、置き運用の「待ちを見た順」が読む。cea15 F14）


@dataclass(frozen=True)
class HelpEvent:
    """手伝いの 1 回（cea12。記録と、手伝いで摘んだ量の集計に使う。動きは読まない）。"""
    t_end: float                # 決めた tick の終わりの時刻 [s]
    helper: int                 # 手伝う人
    target: int                 # 相手
    n: int                      # 受け持った房の数
    kg: float                   # 受け持った質量 [kg]
    walk_m: float               # 相手の残りの末尾まで歩く道のり [m]（決めた時の位置から）
    from_owner: bool            # 相手が、自分で取った単位を摘んでいたか（偽 = 相手も手伝いで受け持った範囲を摘んでいた）


@dataclass
class CartRT:
    """手押し運搬車 1 台と、それを使う組（cea18。sim_rt.handcart だけが書く）。"""
    k: int                              # 運搬車の番号（World.carts の添字）
    members: tuple[int, ...]            # 組の作業者 pid（先頭が、拠点へ押して行く人）
    cap_kg: float                       # 載せた箱が全部満杯になる量 [kg] = 箱の数 × 箱の容量
    speed: float                        # 拠点との往復で、押して歩く速さ [m/s]（押す人の値）
    reach_m: float = 0.0                # 片側を続ける長さ [m]（株間）。今いる列が、遅れている列よりこれを超えて先に出たら渡る
    lines: list[tuple[Bunch, ...]] = field(default_factory=list)   # 今いる場所の房の列（垣根は面ごと。摘む順）
    nxt: list[int] = field(default_factory=list)                   # 列ごとの、次に取る房の添字
    y0: float = 0.0                     # 今の場所へ入った端の y [m]（列の進み具合を測る起点）
    side: dict[int, int] = field(default_factory=dict)             # 作業者 pid → 今いる列（前に房を取った列）
    place: tuple[float, ...] = ()       # cea15 F27: 今の場所に入った時の、面（列）ごとの房の x。列が空になっても残る（拠点の行き先が読む）
    kg: float = 0.0                     # 載せた箱の中身の合計 [kg]
    away: bool = False                  # 押す人が、拠点へ往復している
    final: bool = False                 # 組の仕事が終わった（最後の往復は、拠点で終わる）
    back: dict[int, P] = field(default_factory=dict)               # 手を止めて待っている人 pid → 戻る時の相
    ready: dict[int, tuple[float, bool]] = field(default_factory=dict)
    # ↑ 戻る時刻が決まった人 pid →（その時刻から tick の終わりまでの秒, 往復を待っていたか）。その tick のうちに読んで消す
    idle: set[int] = field(default_factory=set)                    # 取る房が無く、組の人が摘み終えるのを待っている人
    partner: int | None = None          # いちばん新しい手伝いの相手の運搬車の番号（手伝った組と手伝われた組の両方に書く）
    # 記録だけ（動きは読まない）
    n_trips: int = 0                    # 拠点へ往復した回数 [回]（最後の片道も 1 回）
    n_crates: int = 0                   # 拠点で降ろした箱の数 [箱]
    n_places: int = 0                   # 入った場所の数 [か所]（手伝いで入った所も数える）
    trip_wait_s: float = 0.0            # 組の人が、運搬車の往復を待った時間の合計 [人・s]
    sync_wait_s: float = 0.0            # 組の人が、組がそろうのを待った時間の合計 [人・s]
    gap_max_m: float = 0.0              # 摘んでいる人と、押す人の距離の最大 [m]（押す人が房へ歩いている間は測らない）


@dataclass
class UnitBoard:
    """動的割当の runtime 台帳: 収穫単位の空き状態を持ち、最寄りの空き単位を1つ払い出す（sim_rt の可変状態）。

    単位そのもの（bunches/entry）は domain.units が純関数で作る（不変）。ここは「空き/取得済み」の可変フラグと
    最近傍取得だけを担う（責務分離）。取得済みは二度と空きに戻らない（担当者が最後まで収穫＝畝/面の非重複）。
    """
    units: tuple[HarvestUnit, ...]
    taken: list[bool]                                     # units と同順・True=取得済み（収穫中/完了）
    owner: tuple[int, ...] = ()                           # cea09: units と同順・その単位を受け持つ組の番号（空 = 区域を分けない）

    def claim_nearest(self, pos: Coordinate, field: Field, lane_pitch: float,
                      group: int | None = None) -> tuple[HarvestUnit, bool] | None:
        """pos から最寄りの空き単位を取得し (unit, reversed) を返す（無ければ None）。取得した単位は taken=True。

        各単位は両端 near/far を持つ。**近い端**までの距離で単位を選び、その端から収穫する（reversed=True は遠端 far
        から入る＝bunches を反転して逆向き収穫＝ゾーンと同じ蛇行で戻り歩行を避ける）。距離は通路拘束の
        field_distance（実歩行距離）。同距離のタイは units 順（畝→面）・near 優先で決定的。
        cea09: group を渡すと、その組の単位（owner が group）だけから選ぶ（区域固定）。渡さなければ従来と同じ。
        """
        found = self.nearest(pos, field, lane_pitch, group)
        if found is None:
            return None
        best, best_rev = found
        self.taken[best] = True
        return self.units[best], best_rev

    def nearest(self, pos: Coordinate, field: Field, lane_pitch: float, group: int | None = None,
                skip: frozenset[int] = frozenset()) -> tuple[int, bool] | None:
        """pos から最寄りの空き単位の（番号, reversed）を返す（無ければ None）。台帳は変えない（cea15）。

        選び方は claim_nearest と同じ（claim_nearest がこれを呼ぶ）。skip は、空いていても選ばない単位の番号
        （満杯の見込みが、先の単位を順にたどる時に使う）。
        """
        best, best_d, best_rev = -1, float("inf"), False
        for k, unit in enumerate(self.units):
            if self.taken[k] or k in skip:
                continue
            if group is not None and self.owner[k] != group:    # cea09: 区域固定では、自分の組の単位だけを取る
                continue
            d_near = geometry.field_distance(pos, unit.near, field.H, lane_pitch)
            d_far = geometry.field_distance(pos, unit.far, field.H, lane_pitch)
            d, rev = (d_near, False) if d_near <= d_far else (d_far, True)
            if d < best_d:
                best, best_d, best_rev = k, d, rev
        if best < 0:
            return None
        return best, best_rev

    def any_free(self, group: int | None = None) -> bool:
        """空いている単位が残っているか（cea09）。group を渡すと、その組の単位だけを見る。"""
        return any(not t and (group is None or self.owner[k] == group) for k, t in enumerate(self.taken))


@dataclass
class World:
    field: Field
    box_kg: float                                  # = crate.capacity
    pickers: tuple[PickerRT, ...]
    robots: tuple[RobotRT, ...]
    lane_pitch: float = 0.0                         # 畝幅 rw と lane の並び方（人の道・改訂 2）
    requests: list[Request] = field(default_factory=list)   # 未処理の満杯（複数）
    delivered_kg: float = 0.0                       # デポ到着総質量（保存則の物理アンカー。m.delivered_kg は Σp.carried_kg で導出）
    board: "UnitBoard | None" = None                # 動的割当の台帳。None=static（固定 seq・現行）／非None=dynamic（最寄り空き単位を取り続ける）
    pickup_radius: float = 0.0                       # 人手前停止距離（phys.robot 由来を退避）。_snap の充填待ち判定用（lane_pitch と同型・設計00 §5.1）
    yield_per_m: float = 0.0                        # cea15: 畝の長さ 1 m あたりの平均の収量 [kg/m]（満杯の場所の見込みが使う。0 なら見込まない）
    full_out: int = 0                               # cea15 記録（15-2）: 満杯になって（最後の端数の箱を出して）から、まだ拠点に着いていない箱の数
    full_out_peak: int = 0                          # 同じく、その最大（記録だけ。動きは読まない）
    walk_s_per_kg: float = 0.0                      # 改訂 2: 房の間を歩く秒 [s/kg]（予測が満杯の見込みに入れる。較正しない物理は 0）
    robot_cross_rows: bool = False                   # 棚の下を横切れる圃場か（training 由来・cea02。記録と式が読む）
    n_due_now: int = 0                               # cea03: この tick の配車で、出る期限が来ていた満杯前の人数（予測型の配車が書く。記録だけが読む）。cea15 early: path では _early_plan の due の人数
    # cea07: 置き運用（配車 GroundOldest だけが使う。ほかの方式では、下の 4 つは初めの値のまま）
    ground: list[GroundCrate] = field(default_factory=list)   # 畝にある、まだ積まれていない箱（置かれた順）
    n_dropped: int = 0                               # 畝に置かれた箱の累計 [件]
    fresh: dict[int, float] = field(default_factory=dict)
    # ↑ この tick に置かれた箱の番号 → 置かれてから tick の終わりまでの秒。配車が毎 tick 作り直す。ロボットが、
    #   箱が置かれる前に動かないために使う（agents._collect）
    crate_log: list[tuple[int, float, float, float]] = field(default_factory=list)
    # ↑ 拠点に着いた畝の箱の（番号, 置かれた時刻, 積み始めた時刻, 拠点に着いた時刻）[s]（記録だけが読む）
    tick_end: float = 0.0                            # cea07: この tick の終わりの時刻 [s]（engine.step が書く。箱の記録の時刻と、cea09 の追従 F2 の配車が刻みを出すのと、cea10 の拠点の開閉の時刻に使う）
    # cea09: 区域固定（配車 ZonePredictiveAdaptive の世界だけが持つ。ほかの方式では空のまま）
    groups: tuple[int, ...] = ()                     # 作業者 pid → 組の番号。組 g はロボット g が受け持つ（空 = 区域を分けない）
    # ↑ cea15 F27: 手伝いありでは、ほかの区域の単位を取った人・ほかの区域の人を手伝う人の組が、移った先の組に変わる（join_group）
    depot_run: "DepotRun | None" = None              # cea10: 拠点の移動の状態（sim_rt.depot）。None = 隅に固定（従来）
    # cea12: 終盤の手伝い（vine_kg は runner が書く。help_partner・help_log は sim_rt.helping だけが書き、手伝いなしでは空のまま）
    vine_kg: float = 0.0                             # 株 1 本分の量 [kg]（垣根は 1 面の分。取り分の下限に使う。runner が書く）
    help_partner: dict[int, int] = field(default_factory=dict)
    # ↑ 作業者 pid → いちばん新しい手伝いの相手（手伝った人と手伝われた人の両方に書く。合流までの時間に使う）
    help_dir: dict[int, float] = field(default_factory=dict)
    # ↑ cea15 F22: 作業者 pid → 手伝いで分けた後の列を摘み進む向き（y の +1 か −1）。混雑の本体（traffic.early._dp）が読む
    help_log: list[HelpEvent] = field(default_factory=list)   # 手伝いの記録（起きた順）
    traffic: "TrafficState | None" = None            # cea15 F9: 混雑の状態（sim_rt.traffic）。None = 混雑なし
    # cea18: 手押し運搬車（sim_rt.handcart.install が書く。手押し運搬車でなければ、下の 3 つは空のまま）
    carts: tuple[CartRT, ...] = ()                   # 運搬車と組
    alleys: tuple[tuple[int, ...], ...] = ()         # 運搬車 1 台が入る場所 → 収穫の単位の番号（垣根は畝間の 1〜2 面、棚は 1 畝）
    cart_index: tuple[int, ...] = ()                 # 作業者 pid → 運搬車の番号
    # cea16-2: 遠隔操作（operators は sim_rt.remote.install が書く。1 人 1 台では空のまま）
    operators: tuple[OperatorRT, ...] = ()           # 操作する人
    tick_start: float = 0.0                          # この tick の頭の時刻 [s]（engine.step が書く。人が空くまでの見込みが読む）
    haul: "HaulState | None" = None                  # cea14: 人が運転する乗り物の状態（sim_rt.haul）。None = haul でない
    # cea15 F24: 入れない区間で箱ができた時、歩き出す前に配車が決めるか（runner.check_blocks が書く）
    shut_first: bool = False

    @property
    def vehicle_pitch(self) -> float:
        """ロボットの移動と距離に使う畝幅（改訂 2）。垣根は通路の中心を走る道、棚は lane_pitch と同じ。"""
        return geometry.vehicle_lanes(self.lane_pitch)

    def group_of(self, pid: int) -> int | None:
        """作業者 pid の組の番号（cea09）。区域を分けていなければ None。"""
        return self.groups[pid] if self.groups else None

    def join_group(self, pid: int, group: int) -> None:
        """作業者 pid を、組 group に移す（cea15 F27。区域固定 × 手伝い）。次の配車から、その組のロボットが箱を受け取る。"""
        self.groups = tuple(group if i == pid else g for i, g in enumerate(self.groups))
