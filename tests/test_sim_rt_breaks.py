"""固定休憩（fixed break）の sim_rt 実装＝**work-based deferred**（設計書 doc06/02 §12）。

モデル：作業者は純作業 work_block 秒で休憩満了。ただし満杯トレイの受け渡し中(SELF_*/EXCHANGING/WAITING)は
休憩に入らず完遂＝手ぶら(PICKING/MOVING)になってから break_dur 休む。休憩中は純粋 rest（何も進めず BREAK）。
ロボは休憩概念なし＝通常運転。会計は「rest の“長さ”だけ除く（makespan=clock.t−phase_s[BREAK]）／
ロボ稼働のバックログ効果は残す」。OFF（enabled=false）は結果不変（byte 一致）。B1/B2/T8/T9 は暦の純関数。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import agents, engine, runner
from src.sim_rt.clock import in_break, work_elapsed
from src.sim_rt.policy import Fifo, get_policy
from src.sim_rt.state import P, R, PickerRT, Request, RobotRT, World

_CAP = 10.0


def _breaks(enabled=False, work_block=1.0, break_dur=1.0):
    return SimpleNamespace(enabled=enabled, work_block=work_block, break_dur=break_dur)


def _phys(breaks=None, harvest_rate=180.0, walk=1.0, capacity=_CAP):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=2.0, exchange_time=10.0, unload_time=10.0, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0, self_unload_time=10.0),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=breaks if breaks is not None else _breaks(),
    )


def _cond(n=3, r=1, w=24.0, h=12.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


# ===== B1/B2: in_break（暦の純関数・DES LaborCalendar と同式。§12 本体は未使用だが暦ユーティリティとして保持）=====
def test_b1_off_never_in_break():
    for t in (0.0, 5.0, 12.3, 1000.0, 99999.9):
        assert in_break(_breaks(enabled=False, work_block=10.0, break_dur=5.0), t) is False
        assert in_break(None, t) is False


def test_b2_period_boundaries():
    b = _breaks(enabled=True, work_block=10.0, break_dur=5.0)   # 周期 P=15：作業[0,10)・休止[10,15)
    assert in_break(b, 5.0) is False
    assert in_break(b, 10.0) is True
    assert in_break(b, 14.9) is True
    assert in_break(b, 15.0) is False


# ===== T8: work_elapsed（暦の純関数・保持）=====
def test_t8_work_elapsed_excludes_break():
    b = _breaks(enabled=True, work_block=30.0, break_dur=30.0)   # 周期 60
    assert work_elapsed(b, 30.0) == pytest.approx(30.0)
    assert work_elapsed(b, 60.0) == pytest.approx(30.0)
    assert work_elapsed(b, 90.0) == pytest.approx(60.0)
    assert work_elapsed(None, 100.0) == 100.0


# ===== T9: CrateEvent.downtime は休憩を含まない（box-eff の汚染除去・安全網）=====
def test_t9_crate_downtime_excludes_break():
    from src.sim_rt.events import CrateEvent
    e = CrateEvent(0, 0, 100.0, 200.0, 50.0, "robot", 0.0, 0.0, break_s=30.0)
    assert e.downtime_s == pytest.approx(70.0)                   # (200-100) - 30
    assert e.eff == pytest.approx(50.0 / (50.0 + 70.0))
    e0 = CrateEvent(0, 0, 100.0, 200.0, 50.0, "robot", 0.0, 0.0)  # break_s=0（OFF）
    assert e0.downtime_s == pytest.approx(100.0)


# ===== D1: OFF（enabled=false / None）は結果 byte 一致・休憩は起きない =====
def test_d1_off_is_byte_identical():
    cond, dt = _cond(n=3), 0.5
    m_none = runner.run_condition(cond, _phys(breaks=None), Fifo(), dt, 1e9, u=0.0, seed=0)
    m_off = runner.run_condition(cond, _phys(breaks=_breaks(enabled=False)), Fifo(), dt, 1e9, u=0.0, seed=0)
    assert m_off.makespan_s == m_none.makespan_s                 # OFF は None と完全一致
    assert m_off.eff == m_none.eff
    assert m_off.break_per_picker_s == 0.0                       # 休憩は起きない


# ===== D2: 満了しても受け渡し中(SELF_*/EXCHANGING/WAITING)は休憩に入らない・手ぶらで開始 =====
def test_d2_defer_break_until_empty_handed():
    on = _phys(breaks=_breaks(enabled=True, work_block=10.0, break_dur=10.0))
    for phase in (P.SELF_TO_DEPOT, P.SELF_RETURN, P.EXCHANGING, P.WAITING):
        p = PickerRT(pos=(2.0, 5.0), seq=())
        p.phase, p.work_since_break_s = phase, 20.0             # work_block 超過＝満了
        p.crate_kg, p.busy_s = 20.0, 5.0
        w = World(field=Field(24.0, 12.0, (0.0, 0.0)), box_kg=20.0, pickers=(p,), robots=())
        agents.step_picker(w, 0, on, 0.0, 0.5)
        assert p.rest_remaining_s == 0.0, f"{phase} で休憩に入った（deferred 違反）"
        assert p.phase_s[P.BREAK] == 0.0
    # 手ぶら(PICKING) → 休憩開始
    p = PickerRT(pos=(0.0, 0.0), seq=(), rate_kg_s=1.0)
    p.phase, p.pick_left, p.work_since_break_s = P.PICKING, 100.0, 20.0
    w = World(field=Field(10.0, 10.0, (0.0, 0.0)), box_kg=10.0, pickers=(p,), robots=())
    agents.step_picker(w, 0, on, 0.0, 0.5)
    assert p.rest_remaining_s == pytest.approx(9.5)             # break_dur(10) - dt(0.5)
    assert p.phase_s[P.BREAK] == pytest.approx(0.5)
    assert p.work_since_break_s == 0.0                          # リセット
    assert p.crate_kg == 0.0                                    # 収穫は進まない（休憩開始 tick）


# ===== D3: 休憩中は純粋 rest（何も進めず BREAK のみ・相/位置 保持）=====
def test_d3_rest_is_pure():
    on = _phys(breaks=_breaks(enabled=True, work_block=10.0, break_dur=10.0))
    p = PickerRT(pos=(3.0, 4.0), seq=(), rate_kg_s=1.0)
    p.phase, p.pick_left, p.rest_remaining_s = P.PICKING, 100.0, 5.0   # 休憩中
    w = World(field=Field(10.0, 10.0, (0.0, 0.0)), box_kg=10.0, pickers=(p,), robots=())
    before = (p.crate_kg, p.i, p.pos)
    agents.step_picker(w, 0, on, 0.0, 0.5)
    assert (p.crate_kg, p.i, p.pos) == before                  # 何も進まない
    assert p.phase is P.PICKING                                # 相保持（明けに再開）
    assert p.phase_s[P.BREAK] == pytest.approx(0.5)
    assert p.phase_s[P.PICKING] == 0.0
    assert p.rest_remaining_s == pytest.approx(4.5)


# ===== D4: ロボは休憩概念なし＝通常運転（休憩中の作業者がいても要求があれば配車）=====
def test_d4_robots_operate_during_worker_break():
    on = _phys(breaks=_breaks(enabled=True, work_block=10.0, break_dur=10.0))
    p = PickerRT(pos=(5.0, 5.0), seq=())
    p.phase, p.rest_remaining_s = P.WAITING, 5.0               # 休憩中の作業者（満杯待ち相のまま rest）
    r = RobotRT(pos=(0.0, 0.0))                                # depot IDLE
    w = World(field=Field(24.0, 12.0, (0.0, 0.0)), box_kg=20.0, pickers=(p,), robots=(r,),
              requests=[Request(0, (5.0, 5.0))])
    engine.step(w, on, Fifo(), 0.0, 0.5)                      # 休憩中でも配車される
    assert w.robots[0].serving == 0                            # ロボは通常運転（要求を捌く）
    assert w.robots[0].pos != (0.0, 0.0)                       # 集荷へ動いた（凍結しない）


# ===== D5: box eff は rest の長さで汚染されない（backlog なし=self_transport で厳密不変）=====
#   ※fifo（ロボ）では eff は休憩で変わる＝バックログ効果（待ちが変わる＝信号）で、汚染ではない。
#     rest 長さの汚染がないことは backlog のない self_transport で確かめる（箱サイクルに休憩挟まらず不変）。
def test_d5_box_eff_no_rest_contamination():
    cond, dt = _cond(n=3), 0.5
    st = get_policy("self_transport")
    off = runner.run_condition(cond, _phys(breaks=_breaks(enabled=False)), st, dt, 1e9, u=0.0, seed=0)
    on = runner.run_condition(cond, _phys(breaks=_breaks(enabled=True, work_block=100.0, break_dur=50.0)),
                              st, dt, 1e9, u=0.0, seed=0)
    assert on.break_per_picker_s > 0.0                         # 休憩は起きた
    assert on.eff == pytest.approx(off.eff, abs=0.005)         # box eff は不変（rest 長さで汚染されない・Peng 準拠）


# ===== D6: u=0 は makespan(work)≈無休憩（同期休憩・ロボ idle）／休憩は別計上 =====
def test_d6_u0_makespan_work_near_no_break():
    cond, dt = _cond(n=3), 0.5
    st = get_policy("self_transport")                         # ロボ競合なし＝u=0 で完全同期
    off = runner.run_condition(cond, _phys(breaks=_breaks(enabled=False)), st, dt, 1e9, u=0.0, seed=0)
    on = runner.run_condition(cond, _phys(breaks=_breaks(enabled=True, work_block=100.0, break_dur=50.0)),
                              st, dt, 1e9, u=0.0, seed=0)
    assert on.break_per_picker_s > 0.0                         # 休憩は起きた（別計上）
    assert on.makespan_s == pytest.approx(off.makespan_s, rel=0.03)   # rest 長さは除外＝作業時間は無休憩相当


# ===== D7: 作業ベース周期（work_block 純作業→break_dur 休み→リセット）=====
def test_d7_work_based_cycle():
    on = _phys(breaks=_breaks(enabled=True, work_block=2.0, break_dur=1.0))   # 作業2s→休憩1s
    p = PickerRT(pos=(0.0, 0.0), seq=(), rate_kg_s=1.0)
    p.phase, p.pick_left = P.PICKING, 1e9
    w = World(field=Field(10.0, 10.0, (0.0, 0.0)), box_kg=1e9, pickers=(p,), robots=())
    for _ in range(4):                                        # work_block=2.0=4tick ぶん作業
        agents.step_picker(w, 0, on, 0.0, 0.5)
    assert p.work_since_break_s == pytest.approx(2.0)         # 満了（まだ休憩前）
    assert p.rest_remaining_s == 0.0
    agents.step_picker(w, 0, on, 0.0, 0.5)                    # 次 tick で休憩開始
    assert p.rest_remaining_s == pytest.approx(0.5)          # break_dur(1.0) - dt(0.5)
    assert p.work_since_break_s == 0.0                        # リセット
    for _ in range(2):                                       # 休憩 1.0s=残 0.5 →明けて作業再開
        agents.step_picker(w, 0, on, 0.0, 0.5)
    assert p.rest_remaining_s == 0.0                          # 休憩明け
    assert p.phase_s[P.BREAK] == pytest.approx(1.0)          # 休憩は break_dur=1.0 積んだ
