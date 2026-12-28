"""doc30 §5.2: robot.overrides を sim_rt で消費（1 台ごとの速度）。

個体値は RobotRT に float|None で載り、使う側が value_or で「個体値 or 既定」を解決する。
0.0 を既定にしないので、速度 0 のような不正値を構造体に持てない（doc30 §5.2）。
"""
from __future__ import annotations

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.config.schema import RobotOverride
from src.sim_rt import kinematics as kin, runner


def test_value_or_resolves_individual_then_default():
    assert kin.value_or(None, 0.5) == 0.5      # 個体指定なし→既定
    assert kin.value_or(0.1, 0.5) == 0.1       # 個体値があればそれ


def test_per_robot_speed_override_loads():
    """override で 1 台に個体値が載り、指定の無い機は None（使う側で既定に解決）。"""
    s = load_setup("exp004")
    s.robot.overrides = {1: RobotOverride(speed=0.1)}
    cond = build_conditions(s, load_training_specs("exp004"), s.trainings[0])["C2"]   # robots>=2
    w = runner.build_world(cond, s, u=0.0, seed=0)
    assert w.robots[1].speed == 0.1                                   # override が載る
    assert w.robots[0].speed is None                                 # 指定なし＝使う側で既定に解決
    assert kin.value_or(w.robots[0].speed, s.robot.speed) == s.robot.speed


def test_no_override_is_backward_compatible():
    """override 無しなら全機が None＝既定。従来どおり。"""
    s = load_setup("exp004")
    cond = build_conditions(s, load_training_specs("exp004"), s.trainings[0])["C1"]
    w = runner.build_world(cond, s, u=0.0, seed=0)
    assert all(r.speed is None and r.exchange_time is None and r.unload_time is None for r in w.robots)


def test_slower_robot_changes_simulation():
    """要件の挙動確認: override の速度が実シミュに効く。唯一のロボを遅くすると makespan・待ちが増える。"""
    from src.sim_rt.policy import get_policy

    def run(overrides):
        s = load_setup("exp004"); s.robot.overrides = overrides
        cond = build_conditions(s, load_training_specs("exp004"), s.trainings[0])["C1"]  # R=1
        return runner.run_condition(cond, s, get_policy("fifo"), s.rt.dt, s.rt.max_time, u=0.0, seed=0)

    base = run({})
    slow = run({0: RobotOverride(speed=0.1)})           # 唯一のロボを 0.5→0.1 に
    assert slow.makespan_s > base.makespan_s            # 遅いロボで完了が伸びる＝override が効いている
    assert slow.mean_wait_s > base.mean_wait_s
