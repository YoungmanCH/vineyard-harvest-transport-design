"""構築: 条件から SimState を組み立てる。

各作業者の HarvestPlot（担当範囲＝収穫位置と収量）を作って容量を算定し、開始点に picker・集荷拠点に
robot を factory で生成する。副作用なし（イベント投入や dispatcher 初期化はエンジン側の責務）。
"""
from __future__ import annotations

from ..domain.condition import Condition
from ..domain.ports import PhysicsParams
from ..domain import layout, theory
from ..domain.models.harvest_plot import HarvestPlot
from ..domain.models.picker import PickerStatus
from ..domain.models.robot import RobotStatus
from ..domain.factory import create_picker, create_robot
from .crew import Crew
from .state import SimState, PickerRuntime, RobotRuntime


def build_state(cond: Condition, physics: PhysicsParams, crew: Crew | None = None) -> SimState:
    """条件から初期 SimState（圃場・担当範囲・容量・picker・robot の runtime）を構築して返す。

    crew=None なら全員 p̂（exp001＝決定論）。個人差は crew.rates で与える。純エンティティ（factory）を
    runtime（初期 status・位置つき）でラップする。個体別 paramは physics の overrides で上書きする。
    physics は注入された解決済み設定＝composition root（run/Simulator）が渡す（PhysicsParams ポート）。
    """
    if crew is None:
        crew = Crew.uniform(cond.N, physics)
    # 空間モデルの唯一の生成口（位置＋収量）
    plots = theory.build_plots(cond)
    capacity = [
        theory.crates_of(p.yield_kg, physics.crate.capacity)
        for p in plots
    ]  # pid → 総 crate
    return SimState(
        field=cond.field,
        plots=plots,
        capacity=capacity,
        pickers=_build_pickers(cond, crew, plots, physics),
        robots=_build_robots(cond, physics),
        physics=physics,
    )


def _build_pickers(
    cond: Condition,
    crew: Crew,
    plots: list[HarvestPlot],
    physics: PhysicsParams
) -> list[PickerRuntime]:
    """各 picker を純エンティティ（override 適用）＋初期 runtime（HARVESTING・収穫開始点）で生成。"""
    overrides = physics.picker.overrides                      # pid→個体別上書き（無指定は runtime が config 既定に解決）
    pickers = []
    for i in range(cond.N):
        ov = overrides.get(i)
        # 担当範囲の収穫開始点（最初の畝の下端）
        x0, y0 = layout.position(plots[i].segs, 0.0)
        picker = create_picker(
            i,
            crew.rates[i],
            crew.walk_speed(i),
            request_delay=ov.request_delay if ov else None,
            self_unload_time=ov.self_unload_time if ov else None,
        )
        pickers.append(
            PickerRuntime(
                picker=picker,
                status=PickerStatus.HARVESTING,
                x=x0,
                y=y0,
                physics=physics
            )
        )
    return pickers


def _build_robots(cond: Condition, physics: PhysicsParams) -> list[RobotRuntime]:
    """各 robot を純エンティティ（override 適用）＋初期 runtime（集荷拠点・初期 status）で生成。"""
    overrides = physics.robot.overrides                       # rid→個体別上書き（無指定は config 既定）

    # 検証＋正規化（不正値は ValueError）
    init_status = RobotStatus(physics.robot.initial_status)
    dx, dy = cond.field.depot
    robots = []
    for j in range(cond.R):
        ov = overrides.get(j)
        robot = create_robot(
            j,
            speed=ov.speed if ov else None,
            exchange_time=ov.exchange_time if ov else None,
            unload_time=ov.unload_time if ov else None,
        )
        robots.append(
            RobotRuntime(
                robot=robot,
                status=init_status,
                x=dx,
                y=dy,
                physics=physics
            )
        )
    return robots
