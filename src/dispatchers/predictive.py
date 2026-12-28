"""予測型配車（3 系統）: 満杯を予測し release delay で事前出発する。

各空きロボに「最も早く満杯になるピッカー」を予約し、`出発 = 満杯予測時刻 − 移動時間` に出発させる
（現地待ちを最小化）。満杯予測時刻は engine.fill_walltime(harvest_since, 推定rate) で計算する
（休憩 calendar があれば休止を飛ばして消化＝予測も休憩を織り込む。exp002 §3.3）。

3 系統は「満杯を見積もる速度」だけが違う:
- `predictive`          固定の平均速度 p̂（個人差を見ない）＝**旧予測型**。exp001 と同一挙動（決定論では誤差0）。
- `predictive_adaptive` 各作業者の**過去の満杯間隔の平均**から速度を推定（真値は見ず履歴だけ）＝**履歴推定予測型**。
- `predictive_oracle`   真の速度 picker.rate を既知＝**完全予測型（上界・参照）**。完全予測型。
"""
from __future__ import annotations

from .base import Dispatcher
from ..sim import Engine, commands
from ..sim.state import PickerRuntime, RobotRuntime
from ..domain.models.picker import PickerStatus


class _PredictiveBase(Dispatcher):
    """予測型の共通骨格。差分は `_rate`（満杯予測に使う収穫速度）のみ。"""

    def setup(self, sim: Engine) -> None:
        self._reserve(sim)

    def on_robot_idle(self, sim: Engine, robot: RobotRuntime) -> None:
        self._reserve(sim)

    def _reserve(self, sim: Engine) -> None:
        """空きロボがある限り、選択規則 `_predictive` で 1 人ずつ予約し、満杯と同時に着くよう先発させる。

        休憩中(breaks)は先読み配車せず、空きロボを depot で待機させる（作業再開時に再開）。
        """
        if sim.in_break():
            for r in sim.state.idle_robots():
                commands.park_until_work(sim, r)           # 休憩中は depot 待機（先読みしない）
            return
        while True:
            idle = sim.state.idle_robots()
            candidates = sim.state.assignable_pickers()   # 未完了・未予約（満杯前も候補）
            if not idle or not candidates:
                break
            picker = self._predictive(sim, candidates)
            release_s = self._next_full_time(sim, picker) - sim.travel_time(picker)  # 出発 = 満杯予測 − 移動
            commands.assign(sim, idle[0], picker, depart_at=release_s)

    def _predictive(self, sim: Engine, candidates: list[PickerRuntime]) -> PickerRuntime:
        """最も早く満杯になると予測されるピッカーを選ぶ（同時刻は pid 昇順で決定的）。"""
        return min(candidates, key=lambda p: (self._next_full_time(sim, p), p.pid))

    def _next_full_time(self, sim: Engine, p: PickerRuntime) -> float:
        """picker が次に満杯になると**予測**する時刻 [s]。

        満杯待ち中なら実際の要求時刻、収穫中なら現区間開始 + 推定純収穫時間（休憩込み）。
        推定 rate は系統ごと（_rate）。真の rate と違えば予測が外れ、u 増大で劣化する。
        """
        if p.status == PickerStatus.WAITING_FOR_ROBOT:
            return sim.state.request_time_of(p)
        return sim.fill_walltime(
            sim.state.harvest_since_of(p), self._rate(sim, p),
            sim.next_crate_mass_frac(p)
        )

    def _rate(self, sim: Engine, p: PickerRuntime) -> float:
        raise NotImplementedError


class Predictive(_PredictiveBase):
    """旧予測型: 全員を固定の平均速度 p̂ と見なす（個人差を見ない）。exp001 と同一挙動。"""
    name = "predictive"

    def _rate(self, sim: Engine, p: PickerRuntime) -> float:
        return sim.state.physics.picker.harvest_rate


class PredictiveAdaptive(_PredictiveBase):
    """履歴推定予測型: 各作業者の過去の純収穫秒（observed_fill）の平均から速度を推定。

    真の速度 picker.rate は見ない。観測した満杯間隔だけから推定するので、箱が貯まるほど実速度に近づく。
    """
    name = "predictive_adaptive"

    def _rate(self, sim: Engine, p: PickerRuntime) -> float:
        obs = sim.state.observed_fill_of(p)            # その人の過去の「1箱の純収穫秒」
        if obs:
            return 3600.0 / (sum(obs) / len(obs))      # crates/h（観測の平均から推定）
        return sim.state.physics.picker.harvest_rate            # 未観測（初箱）は平均速度で代用


class PredictiveOracle(_PredictiveBase):
    """完全予測型（上界・参照）: 真の収穫速度を既知とする。誤差ゼロ・非現実、点線の天井として併記。"""
    name = "predictive_oracle"

    def _rate(self, sim: Engine, p: PickerRuntime) -> float:
        return p.rate
