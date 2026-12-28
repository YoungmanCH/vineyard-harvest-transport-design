"""（休憩×ロボ）: 固定休憩 calendar 下のロボ挙動を固定するテスト。

決定（11_review_and_plan.md §2.3）: 休憩中は全機が depot で待機する（捌いてから休む）。

- 反応型(worker-led): サイクルは必ず depot（荷下ろし）で終わるので、捌き切ったロボは depot で idle ＝
  休憩で走行距離は増えない（決定をすでに満たす・無改修）。
- 巡回型(round_robin)・予測型(predictive): 休憩中は巡回/先読みを止めて depot へ戻り待機し、作業再開で再稼働
  （engine.park_until_work + WAKE イベント）。巡回型は連続巡回で走行が膨らむ問題（旧: +29%）が解消。
- breaks 既定 OFF（calendar=None）では in_break() が常に False＝完全に挙動不変（byte 一致）。
"""
import pytest

from tests._world import CONDITIONS, SPEC
from src.dispatchers import get_dispatcher
from src.sim import Simulator, mechanics
from src.sim.crew import LaborCalendar
from src.domain import theory
from src.analysis.metrics import Metrics

_CAL = LaborCalendar(work_block=12600.0, break_dur=3600.0)   # 3.5h 作業 / 1h 休止


def _m(method, calendar):
    return Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher(method), SPEC, calendar=calendar).run())


def test_breaks_off_is_default_byte_identical():
    """calendar=None（既定）は従来挙動（baseline）と一致＝休憩は opt-in。"""
    assert _m("fifo", None).Eff == pytest.approx(0.8754129861568126)


def test_calendar_from_config_enabled_override():
    """calendar_from_config の enabled 上書き: setup.yaml 既定 OFF でも True で休憩 calendar を作れる
    （exp003 だけ休憩 ON の per-experiment 制御）。False/None(=既定OFF) は None。"""
    from src.sim.crew import calendar_from_config
    assert calendar_from_config(SPEC) is None                    # setup.yaml 既定（enabled=false）
    assert calendar_from_config(SPEC, enabled=False) is None
    cal = calendar_from_config(SPEC, enabled=True)                 # 上書きで ON
    assert cal is not None and cal.work_block == 12600.0 and cal.break_dur == 3600.0


@pytest.mark.parametrize("method", ["fifo", "nearest_neighbor", "wait_aware"])
def test_reactive_serves_all_pending_across_breaks(method):
    """反応型: 休憩を入れても全箱がロボ交換され、走行距離は休憩 OFF と不変（捌いてから depot 待機）。"""
    off, on = _m(method, None), _m(method, _CAL)
    total = theory.total_crates(CONDITIONS["C1"], SPEC)
    assert on.n_exchanges == total                       # 全箱がロボ交換（取りこぼし無し）
    assert on.total_dist == pytest.approx(off.total_dist)  # 休憩で余分な走行は出ない（depot 待機）
    assert on.makespan_h > off.makespan_h                  # 収穫が止まるぶん makespan は伸びる


def test_reactive_robots_idle_during_breaks():
    """反応型: 休憩中はロボが depot で待機する＝稼働率 util が休憩 OFF より下がる。"""
    off, on = _m("fifo", None), _m("fifo", _CAL)
    assert on.util < off.util


def test_round_robin_parks_at_depot_during_breaks():
    """巡回型: 休憩中は巡回を止めて depot 待機＝util が下がり走行が膨らまない（旧は連続巡回で +29%）。"""
    off, on = _m("round_robin", None), _m("round_robin", _CAL)
    total = theory.total_crates(CONDITIONS["C1"], SPEC)
    assert on.n_exchanges == total                       # 全箱回収（休憩跨ぎでも取りこぼし無し）
    assert on.util < off.util                            # 休憩中は depot 待機＝稼働率が下がる（旧: 1.0 のまま）
    assert on.total_dist < off.total_dist * 1.1          # 連続巡回しない＝走行は膨らまない（旧: 約+29%）
    assert on.makespan_h > off.makespan_h                 # 収穫が止まるぶん makespan は伸びる


def test_predictive_parks_during_breaks_without_extra_distance():
    """予測型: 休憩中は先読み配車せず depot 待機（util 低下・走行は不変）。"""
    off, on = _m("predictive", None), _m("predictive", _CAL)
    assert on.n_exchanges == theory.total_crates(CONDITIONS["C1"], SPEC)
    assert on.util < off.util
    assert on.total_dist == pytest.approx(off.total_dist)


# ---- 7.A: wait の休憩控除（harvest と対称に、待ちからも休止を除く）----
def test_wait_excludes_break_in_start_exchange():
    """休憩を跨いで交換開始したら、記録 wait は休止を除いた net 待ち（work_between）になる。"""
    cal = LaborCalendar(work_block=100.0, break_dur=1000.0)   # 作業100s / 休止1000s（P=1100）
    sim = Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC, calendar=cal)
    eng = sim.engine
    p, r = sim.state.pickers[0], sim.state.robots[0]
    p.request_time = 50.0                                     # 満杯（作業窓 [0,100) 内）
    eng.t = 1050.0
    mechanics.start_exchange(eng, r, p, 1050.0)              # 休止 [100,1100) を跨いで交換開始
    row = sim.rec.crates[-1]
    assert row.wait == pytest.approx(cal.work_between(50.0, 1050.0))  # 休止を除いた net wait
    assert row.wait == pytest.approx(50.0)                            # [50,100) の作業 50s ぶんのみ
    assert row.wait < 1050.0 - 50.0                                   # raw(=1000) より小さい＝休止除外


def test_wait_is_raw_without_calendar():
    """calendar=None（breaks OFF）では wait は素の経過＝従来どおり（byte 一致の核）。"""
    sim = Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC)   # calendar None
    eng = sim.engine
    p, r = sim.state.pickers[0], sim.state.robots[0]
    p.request_time = 50.0
    eng.t = 200.0
    mechanics.start_exchange(eng, r, p, 200.0)
    assert sim.rec.crates[-1].wait == pytest.approx(150.0)      # 200 − 50（休止なし）


@pytest.mark.parametrize("method", ["fifo", "nearest_neighbor", "wait_aware",
                                    "round_robin", "predictive", "predictive_oracle"])
def test_no_robot_starts_a_trip_during_breaks(method):
    """全方式: 休憩中はどのロボも新規の往路（ピッカーへの出発）を始めない＝全機 depot 待機。

    予測型の休憩明け先読みも出発時刻を作業再開までクランプするので、休憩窓に往路開始は出ない。
    休憩前に始めた運搬の完遂（depot へ戻る復路）は許す（捌いてから休む）。
    """
    P = _CAL.work_block + _CAL.break_dur
    r = Simulator(CONDITIONS["C1"], get_dispatcher(method), SPEC, calendar=_CAL, record_trace=True).run()
    departs_in_break = [s.t0 for s in r.trace
                        if s.entity.startswith("robot:") and s.kind == "moving_to_picker"
                        and (s.t0 % P) >= _CAL.work_block]
    assert departs_in_break == [], f"{method}: 休憩中に往路出発 {departs_in_break}"
