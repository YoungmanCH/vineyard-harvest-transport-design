"""v1 離散イベント・シミュレータ（オーケストレータ）。
棚仕立てブドウ・列内走行(Manhattan)・集荷拠点往復(return-to-depot)モデル。
主指標 Eff = mean_i [ t_ef_i / (t_ef_i + t_fe_i) ]。

Simulator の責務はこの 3 つだけ:
  1. 初期化する   … 部品（SimState/EventQueue/Recorder/Engine）を組み立て、初期イベントを投入し、
                  dispatcher を初期化する。
  2. 実行を委ねる … Engine.run() に実行（イベントループ＋終了判定）を任せる。
  3. 結果を返す   … Recorder が集計した Metrics。

シミュレーションの実行（run/step/終了判定）は Engine、状態遷移は mechanics、場・エンティティ + 読みクエリは
SimState、構築は builder、イベントキューは EventQueue、測定は Recorder に分離している。
"""
from __future__ import annotations

from ..domain.condition import Condition
from ..domain import theory
from .records import RunRecord
from .recorder import Recorder
from .builder import build_state
from .engine import Engine
from .events import EventKind, EventQueue
from .crew import Crew, LaborCalendar
from ..domain.ports import PhysicsParams


class Simulator:
    def __init__(
        self,
        cond: Condition,
        dispatcher,
        physics: PhysicsParams,
        record_trace: bool = False,
        crew: Crew | None = None,
        calendar: LaborCalendar | None = None,
    ):
        self.cond = cond
        self.dispatcher = dispatcher
        self.crew = crew
        self.physics = physics                # 注入された解決済み設定（PhysicsParams ポート）
        self.state = build_state(cond, physics, crew)
        self.events = EventQueue()
        self.rec = Recorder(cond.N, cond.R)
        self.engine = Engine(
            self.state,
            self.events,
            self.rec,
            dispatcher, theory.t_cycle(cond, self.physics),
            record_trace=record_trace, calendar=calendar
        )
        self._seed_initial_events()
        self.engine.seed_trace()        # 初期 pose（t=0）を可視化トレースに（record_trace 時のみ）
        dispatcher.setup(self.engine)

    def _seed_initial_events(self) -> None:
        """各ピッカーの最初の crate_full を投入。全員 t=0 同時開始（満杯時刻は個人速度で決まる）。"""
        for i, p in enumerate(self.state.pickers):
            p.harvest_since = 0.0
            self.events.push(
                self.engine.fill_walltime(
                    0.0,
                    p.rate,
                    self.engine.next_crate_mass_frac(p)
                ),
                EventKind.CRATE_FULL, i
            )

    def run(self) -> RunRecord:
        """Engine に実行（ループ＋終了判定）を委ね、集計済み結果を返す。"""
        self.engine.run()
        return self.rec.result(
            self.cond,
            self.engine.t,
            self.dispatcher.name,
            design=theory.design(self.cond, self.physics)
        )
