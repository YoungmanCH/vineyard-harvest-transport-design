"""sim_rt の per-crate イベント記録（events.CrateEventRecorder / runner.record_detail）の TDD。

記録は World を読むだけ＝metrics は不変（コア tick 無改変）。1 箱 = 1 イベントで内訳が n_exchanges/n_self に一致。
"""
from __future__ import annotations
from collections import defaultdict

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.sim_rt import runner
from src.sim_rt.policy import get_policy


def _cond(training: str = "overhead", name: str = "C1"):
    setup = load_setup("exp004")
    ts = load_training_specs("exp004")
    return build_conditions(setup, ts, training)[name], setup


def test_record_detail_metrics_invariant():
    """イベント記録は副作用なし＝metrics は run_condition と完全一致（コア tick 不変の固定）。"""
    cond, setup = _cond()
    m_plain = runner.run_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, u=0.0, seed=0)
    m_det, _, _, _ = runner.record_detail(cond, setup, get_policy("fifo"), 0.5, 1e7, frame_stride=50, u=0.0, seed=0)
    assert m_det == m_plain


def test_one_event_per_crate():
    """1 箱 = 1 イベント。総数＝total_crates、robot/self の内訳＝n_exchanges/n_self。"""
    cond, setup = _cond()
    m, _, ev, _ = runner.record_detail(cond, setup, get_policy("fifo"), 0.5, 1e7, frame_stride=200, u=0.0, seed=0)
    assert len(ev) == int(m.total_crates)
    assert sum(e.mode == "robot" for e in ev) == int(m.n_exchanges)
    assert sum(e.mode == "self" for e in ev) == int(m.n_self)


def test_event_fields_sane():
    """各イベント: t_done>=t_full・harvest>0・eff∈(0,1]・満杯位置は圃場内・seq は作業者ごと 0..k-1。"""
    cond, setup = _cond()
    _, tr, ev, _ = runner.record_detail(cond, setup, get_policy("fifo"), 0.5, 1e7, frame_stride=200, u=0.0, seed=0)
    assert ev
    for e in ev:
        assert e.t_done >= e.t_full
        assert e.harvest_s > 0.0
        assert 0.0 < e.eff <= 1.0
        assert -1.0 <= e.fill_x <= tr.field_W + 1.0 and -1.0 <= e.fill_y <= tr.field_H + 1.0
    by_p: dict[int, list[int]] = defaultdict(list)
    for e in ev:
        by_p[e.picker_id].append(e.seq)
    for seqs in by_p.values():
        assert seqs == list(range(len(seqs)))      # 作業者ごとに連番


def test_self_transport_events_for_reject():
    """reject 方式（自己運搬あり・混雑 C4）では self イベントが n_self 件出る。"""
    cond, setup = _cond(name="C4")
    m, _, ev, _ = runner.record_detail(cond, setup, get_policy("wait_aware_reject"), 0.5, 1e7, frame_stride=500, u=0.0, seed=0)
    assert int(m.n_self) > 0
    assert sum(e.mode == "self" for e in ev) == int(m.n_self)


def test_oracle_instant_exchange_not_dropped():
    """先回り(oracle)は WAITING を経ず満杯と同時に交換される箱が多い。それも取りこぼさず events==total_crates。

    （回帰固定：以前は WAITING を起点に起票していたため即時交換の箱を大量に欠落＝crates_over_time が頭打ちになっていた。）
    """
    cond, setup = _cond(name="C1")
    m, _, ev, _ = runner.record_detail(cond, setup, get_policy("predictive_oracle"), 0.5, 1e7, frame_stride=10**9, u=0.0, seed=0)
    assert len(ev) == int(m.total_crates)                 # 1 箱 = 1 イベント（欠落なし）
    # doc05: 交換で作業者も e10 秒拘束されるため oracle 箱の downtime ≈ e10（待ち≈0）。以前の「<0.5」から更新。
    e10 = setup.robot.exchange_time
    assert sum(e.downtime_s < e10 + 1.0 for e in ev) > len(ev) // 2   # 大半が待ち≈0（先回り）＝downtime は交換ぶんのみ
