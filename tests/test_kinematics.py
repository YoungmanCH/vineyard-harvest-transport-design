"""kinematics（engine から抽出した幾何・時間の純関数）の単体テスト。

engine 経由（e2e）でなく式そのものを直接検算する＝抽出の payoff（テスト容易性）。
"""
import pytest

from src.sim import kinematics as kin
from tests._physics import CRATE_CAPACITY, ROBOT_SPEED
from src.sim.crew import LaborCalendar
from src.sim.builder import build_state
from tests._world import CONDITIONS, SPEC
from src.domain.geometry import distance


def test_travel_time_distance_over_speed():
    assert kin.travel_time(100.0, 0.5) == 200.0                 # speed は注入（DI・必須）
    assert kin.travel_time(100.0, 0.25) == 400.0
    assert kin.travel_time(100.0, ROBOT_SPEED) == 100.0 / ROBOT_SPEED


def test_frac_after():
    Yp = 100.0
    assert kin.frac_after(Yp, 0, CRATE_CAPACITY) == 0.0
    assert kin.frac_after(Yp, 2, CRATE_CAPACITY) == min(2 * CRATE_CAPACITY, Yp) / Yp
    assert kin.frac_after(0.0, 3, CRATE_CAPACITY) == 0.0        # 収量0 はゼロ割回避で 0
    assert kin.frac_after(40.0, 10, CRATE_CAPACITY) == 1.0      # 箱数過多は min で 1.0 にクランプ


def test_crate_mass_frac_full_then_partial_last():
    # capacity=3, 収量50 → 満杯箱2個(40kg)＋最後の部分箱(10kg=0.5)。box_kg は注入
    assert kin.crate_mass_frac(3, 50.0, 0, CRATE_CAPACITY) == 1.0              # 1箱目満杯
    assert kin.crate_mass_frac(3, 50.0, 1, CRATE_CAPACITY) == 1.0             # 2箱目満杯
    assert kin.crate_mass_frac(3, 50.0, 2, CRATE_CAPACITY) == pytest.approx((50.0 - CRATE_CAPACITY * 2) / CRATE_CAPACITY)


def test_fill_walltime_no_calendar_is_proportional():
    assert kin.fill_walltime(None, 1000.0, 3.5, 1.0) == 1000.0 + 3600.0 / 3.5
    assert kin.fill_walltime(None, 0.0, 3.5, 0.5) == pytest.approx(0.5 * 3600.0 / 3.5)   # 部分箱は比例して短い


def test_fill_walltime_with_calendar_skips_break():
    cal = LaborCalendar(work_block=12600.0, break_dur=3600.0)
    assert kin.fill_walltime(cal, 0.0, 3.5, 1.0) == cal.add_work(0.0, 3600.0 / 3.5)


def test_full_pos_and_dist_to_consistent_with_state():
    """full_pos = harvest_pos(frac_after(…+1))・dist_to = depot からの距離（state と一貫）。"""
    s = build_state(CONDITIONS["C1"], SPEC)
    p = s.pickers[0]
    expected = s.harvest_pos(0, kin.frac_after(s.plot_yield(0), p.crates_done + 1, s.physics.crate.capacity))
    assert kin.full_pos(s, p) == expected
    assert kin.dist_to(s, p) == distance(s.field.depot, expected)
