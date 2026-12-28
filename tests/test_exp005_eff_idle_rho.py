"""exp005/05: eff を Peng 箱効率へ再定義・4 集計・交換 e_i を作業者拘束(A)・self 往復 downtime(B)・ρ 区間 t*/active_frac。

設計書 projects/exp005/05_eff_idle_and_rho_divisibility.md。箱効率族(aggregate_crates)と t*/active_frac は純関数＝
合成データで sim を回さず直接検証（T1〜T5）。A（交換で作業者拘束）・B（self 往復 downtime）は実ランで固定（T6/T7）。
"""
from __future__ import annotations

from statistics import fmean, median
from types import SimpleNamespace

import pytest

from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateAgg, CrateEvent, aggregate_crates
from src.sim_rt.metrics import metrics as rt_metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, PickerRT, World


# ===== T1/T2: aggregate_crates（純関数・合成イベント）=====

def _ev(pid: int, seq: int, h: float, down: float, mode: str = "robot") -> CrateEvent:
    """harvest=h・downtime=down の合成 CrateEvent（t_full=0, t_done=down）。"""
    return CrateEvent(picker_id=pid, seq=seq, t_full=0.0, t_done=down, harvest_s=h, mode=mode, fill_x=0.0, fill_y=0.0)


def test_aggregate_crates_unequal_load_all_differ():          # T1
    """作業量が不均等だと box/pool/macro/median が全て異なる（既知値で厳密）。"""
    evs = [_ev(0, 0, 100.0, 0.0), _ev(0, 1, 100.0, 0.0), _ev(1, 0, 100.0, 100.0)]  # p0: eff 1,1 / p1: eff 0.5
    a = aggregate_crates(evs)
    assert a.n_crates == 3
    assert a.eff_box == pytest.approx(fmean([1.0, 1.0, 0.5]))          # 箱を等重み 0.8333
    assert a.eff_pooled == pytest.approx(300.0 / 400.0)              # 時間重み 0.75
    assert a.eff_macro == pytest.approx(fmean([1.0, 0.5]))           # 人を等重み 0.75
    assert a.eff_median == pytest.approx(median([0.5, 1.0, 1.0]))    # 1.0
    assert len({round(a.eff_box, 4), round(a.eff_pooled, 4), round(a.eff_median, 4)}) == 3   # 全て割れる


def test_aggregate_crates_ignores_idle_and_empty():           # T2
    """箱効率は idle/makespan を式に含まない（同イベントなら不変）・空は全 0。"""
    assert aggregate_crates([_ev(0, 0, 90.0, 10.0)]).eff_box == pytest.approx(0.9)   # 90/(90+10)
    assert aggregate_crates(()) == CrateAgg(0, 0.0, 0.0, 0.0, 0.0)


# ===== T3/T4/T5: metrics（合成 World）=====

def _pk(harvest: float, idle: float, exch: float = 0.0) -> PickerRT:
    """harvest 秒収穫・idle 秒遊休・exch 秒交換の作業者（makespan は Clock.t で与える）。"""
    p = PickerRT(pos=(0.0, 0.0), seq=())
    p.phase_s[P.PICKING] = harvest
    p.phase_s[P.DONE] = idle
    p.phase_s[P.EXCHANGING] = exch
    return p


def test_t_star_and_active_frac():                            # T3
    """t* = makespan − max(idle)・active_frac = t*/makespan（早い人ほど idle 大）。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0,
              pickers=(_pk(75.0, 25.0), _pk(100.0, 0.0)), robots=())        # makespan=100
    m = rt_metrics(w, Clock(0.5, t=100.0))                    # events 無し → 箱効率族は 0
    assert m.t_star_s == pytest.approx(75.0)                  # 100 − max(25, 0)
    assert m.active_frac == pytest.approx(0.75)


def test_active_frac_one_when_balanced():                     # T4
    """全員同時完了（idle=0）なら active_frac=1（割り切れる vsp の理想）。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0,
              pickers=(_pk(100.0, 0.0), _pk(100.0, 0.0)), robots=())
    m = rt_metrics(w, Clock(0.5, t=100.0))
    assert m.active_frac == pytest.approx(1.0)
    assert m.t_star_s == pytest.approx(100.0)


def test_eff_redefined_and_exchange_counted():                # T5（＋交換の集計）
    """events を渡すと eff=箱効率(idle 不在)・eff_span_macro=旧 makespan マクロ(idle 込み)・交換が作業者に計上。"""
    w = World(field=Field(10.0, 10.0), box_kg=10.0,
              pickers=(_pk(75.0, 15.0, exch=10.0),), robots=())              # makespan=100・旧 eff=75/100
    m = rt_metrics(w, Clock(0.5, t=100.0), [_ev(0, 0, 75.0, 10.0)])         # 箱: 75/(75+10)
    assert m.eff == pytest.approx(75.0 / 85.0)                              # Peng 箱効率（e_i 込み・idle 不在）
    assert m.eff_span_macro == pytest.approx(0.75)                         # 旧 eff＝収穫/makespan（idle 込み）
    assert m.exchange_per_picker_s == pytest.approx(10.0)                  # 作業者に e_i が計上（A）
    assert m.n_crates_eff == 1


# ===== T6/T7: A・B の実ラン固定 =====

def _phys(exchange: float = 10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=2.0, exchange_time=exchange, unload_time=10.0, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=180.0, walk_speed_mean=1.0, carry_speed_factor=1.0, self_unload_time=10.0, request_delay=0.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
        breaks=SimpleNamespace(enabled=False, work_block=1e9, break_dur=0.0),
    )


def _cond(n=3, r=1, w=24.0, h=12.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def test_exchange_blocks_worker_and_grows_makespan():         # T6（A）
    """交換 e_i を大きく/小さくすると、作業者の交換拘束と makespan がその分だけ増える（作業者が拘束される＝A）。"""
    m0 = runner.run_condition(_cond(), _phys(exchange=0.0), get_policy("fifo"), 0.5, 1e9, u=0.0, seed=0)
    m1 = runner.run_condition(_cond(), _phys(exchange=10.0), get_policy("fifo"), 0.5, 1e9, u=0.0, seed=0)
    # exchange=0 でも遷移 tick 1 個（dt）が EXCHANGING に載る（dt 粒度の微小分・自己荷下ろしと同型）。exchange=10 で桁違いに増える。
    assert m1.exchange_per_picker_s > m0.exchange_per_picker_s + 100.0   # 交換10秒で作業者拘束が大きく増える（Peng e_i）
    assert m1.makespan_s > m0.makespan_s + 100.0                        # 交換ぶん makespan が伸びる（作業者が止まる＝A）


def test_self_crate_downtime_is_round_trip():                 # T7（B）
    """self 運搬箱の downtime は往路のみでなく往復全体（荷下ろし＋復路を含む）＝作業者が収穫へ戻るまで。"""
    _, _, ev, _ = runner.record_detail(_cond(n=8, r=1, w=60.0, h=40.0), _phys(),
                                       get_policy("wait_aware_reject"), 0.5, 1e9, frame_stride=10**9, u=0.0, seed=0)
    self_ev = [e for e in ev if e.mode == "self"]
    assert self_ev                                            # 過負荷で自己運搬が出る
    # 復路（帰り歩行）＋荷下ろし 10s を含むので、片道推定より必ず大きい（往路のみなら荷下ろしすら入らない）
    assert all(e.downtime_s > 10.0 for e in self_ev)          # 少なくとも荷下ろし 10s を上回る＝往路のみでない
    assert all(0.0 < e.eff <= 1.0 for e in self_ev)


def test_run_box_eff_robust_to_divisibility():                # T8（§0 基準1）
    """箱効率は idle+歩行を分母から外す＝makespan マクロ以上。割り切れない側ほど idle 損失（eff−eff_span_macro）が大。"""
    indiv = runner.run_condition(_cond(n=8, r=2, w=100.0, h=100.0), _phys(), get_policy("predictive_oracle"), 0.5, 1e9, u=0.0, seed=0)  # 畝25/8=割り切れず
    div = runner.run_condition(_cond(n=5, r=2, w=100.0, h=100.0), _phys(), get_policy("predictive_oracle"), 0.5, 1e9, u=0.0, seed=0)    # 畝25/5=5（割り切れる）
    assert indiv.eff >= indiv.eff_span_macro                                       # 箱効率は idle+歩行を分母から外す
    assert abs(indiv.eff - indiv.eff_span_macro) > abs(div.eff - div.eff_span_macro)   # 割り切れない側ほど idle 損失大
