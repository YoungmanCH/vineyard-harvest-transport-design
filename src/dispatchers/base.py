"""配車方式の基底インタフェース（ABC）。

Engine（エンジン）から規定のタイミングで呼ばれるフックを定義する。
各フックは sim（Engine）を受け取り、コマンド（commands.assign / start_patrol_leg / service / park）と
移動時間（sim.travel_time）で割当を指示する。状態の読み取りは sim.state の read クエリ（idle_robots /
pending_pickers / assignable_pickers / is_pending / all_pickers_completed / depot_distance /
request_time_of / harvest_since_of）を直接参照する。既定は no-op。

注: ロボット自体の挙動（バッテリー・通信・故障など）は配車方式とは別概念であり、
ここでは扱わない（将来 robot モデル拡張で追加する）。
"""
from ..sim import Engine, commands
from ..sim.state import PickerRuntime, RobotRuntime


class Dispatcher:
    name = "base"

    def setup(self, sim: Engine) -> None:
        """シミュレーション開始時に 1 回。初期配置・初期予約など。"""
        return

    def on_transport_request(self, sim: Engine, picker: PickerRuntime) -> None:
        """picker の crate が満杯になり運搬要求が発生したとき。"""
        return

    def on_robot_idle(self, sim: Engine, robot: RobotRuntime) -> None:
        """robot が荷下ろしを終え集荷拠点で idle になったとき。"""
        return

    def on_arrive_at_waypoint(self, sim: Engine, robot: RobotRuntime) -> None:
        """robot が巡回ウェイポイントに到着したとき（固定巡回用）。"""
        return


class ReactiveBase(Dispatcher):
    """反応型(worker-led)の共通骨格。差分は選択規則 `_select` のみ（fifo/nearest/wait_aware）。

    アイドル挙動は「集荷拠点で待機」。要求発生時／ロボ解放時に、空きロボを待ち要求へ 1 台ずつ貪欲割当。
    """

    def on_transport_request(self, sim: Engine, picker: PickerRuntime) -> None:
        self._assign_idle_robots(sim)

    def on_robot_idle(self, sim: Engine, robot: RobotRuntime) -> None:
        self._assign_idle_robots(sim)

    def _assign_idle_robots(self, sim: Engine) -> None:
        """空きロボと待ち要求がある限り、選択規則 `_select` で 1 台ずつ割り当てる。

        各 `sim.assign` で割当ロボは idle から・割当 picker は pending から外れるため、毎回 1 件ずつ
        減り空になれば終了する（≤ R 回で停止＝有界。無限ループにはならない）。
        """
        while True:
            idle = sim.state.idle_robots()
            pending = sim.state.pending_pickers()
            if not idle or not pending:
                break
            commands.assign(sim, idle[0], self._select(sim, pending))

    def _select(self, sim: Engine, pending: list[PickerRuntime]) -> PickerRuntime:
        """待ち要求の中から 1 つ選ぶ規則（サブクラスで実装）。"""
        raise NotImplementedError
