"""doc31 F1: 満杯運搬の歩行速度を carry_speed_factor で設定可能にする（既定 1.0=空身と同速）。

満杯運搬（_self_to_depot）と reject の損得計算（self_carry_time）が、同じ kinematics.carry_speed を見る。
既定 1.0 では carry_speed == walk_speed_mean なので挙動は不変（変数だけ用意した状態）。
"""
from __future__ import annotations

import pytest

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.sim_rt import kinematics as kin, runner, transport_choice as tc
from src.sim_rt.policy import get_policy


def _phys(factor=1.0):
    s = load_setup("exp004")
    s.picker.carry_speed_factor = factor          # _Strict は非 frozen＝代入可。都度ロードで汚染回避
    return s


def _cell(s, cond="C1"):
    return build_conditions(s, load_training_specs("exp004"), s.trainings[0])[cond]


def test_carry_speed_scales_mean():
    assert kin.carry_speed(_phys(1.0)) == _phys(1.0).picker.walk_speed_mean      # ×1.0 は厳密一致＝後方互換
    p = _phys(0.5)
    assert kin.carry_speed(p) == pytest.approx(0.5 * p.picker.walk_speed_mean)


def test_self_carry_time_increases_when_loaded_slower():
    """factor<1 で往路が遅くなり self_carry_time が増える（reject がロボ寄りに動く）。"""
    s_fast, s_slow = _phys(1.0), _phys(0.5)
    w_fast = runner.build_world(_cell(s_fast), s_fast, u=0.0, seed=0)
    w_slow = runner.build_world(_cell(s_slow), s_slow, u=0.0, seed=0)
    assert tc.self_carry_time(w_slow, s_slow, 0) > tc.self_carry_time(w_fast, s_fast, 0)


def test_inter_tree_move_independent_of_carry_factor():
    """空身の移動は係数に依らない。fifo（自己運搬なし）で factor を変えても picker_travel は同じ。"""
    s1, s2 = _phys(1.0), _phys(0.5)
    m1 = runner.run_condition(_cell(s1), s1, get_policy("fifo"), s1.rt.dt, s1.rt.max_time, u=0.0, seed=0)
    m2 = runner.run_condition(_cell(s2), s2, get_policy("fifo"), s2.rt.dt, s2.rt.max_time, u=0.0, seed=0)
    assert m1.picker_travel_m == pytest.approx(m2.picker_travel_m)


def test_self_transport_actually_slower_with_lower_factor():
    """挙動確認: factor<1 で自己運搬の往路が実際に遅くなり、self_transport の makespan が伸びる。"""
    s1, s2 = _phys(1.0), _phys(0.5)
    m1 = runner.run_condition(_cell(s1), s1, get_policy("self_transport"), s1.rt.dt, s1.rt.max_time, u=0.0, seed=0)
    m2 = runner.run_condition(_cell(s2), s2, get_policy("self_transport"), s2.rt.dt, s2.rt.max_time, u=0.0, seed=0)
    assert m2.makespan_s > m1.makespan_s


def test_default_factor_is_one_and_value_equals_walk_speed():
    """既定は 1.0＝変数は用意したが値は空身と同じ（現状の挙動を変えない）。"""
    s = load_setup("exp004")
    assert s.picker.carry_speed_factor == 1.0
    assert kin.carry_speed(s) == s.picker.walk_speed_mean


def test_carry_speed_factor_out_of_range_rejected():
    """schema が範囲外（0 以下・1 超）を構築時に弾く（doc30 の不正値検査と同じ担保）。"""
    from pydantic import ValidationError
    s = load_setup("exp004")
    for bad in (0.0, 1.5, -0.1):
        d = s.model_dump(); d["picker"]["carry_speed_factor"] = bad
        with pytest.raises(ValidationError):
            type(s).model_validate(d)
