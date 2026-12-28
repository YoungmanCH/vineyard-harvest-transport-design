"""exp008 設計書01（優先分離・配備可能 gate）の TDD テスト（T1〜T10）。

新 3 方式: predictive_oracle_aging（完全予測＋aging 優先）／predictive_adaptive_reject（履歴推定＋gate）／
predictive_oracle_aging_reject（合成）＋別名 predictive_oracle_reject（=oracle_reject・同一クラス）。

層: 機構（T1/T2）→ 縮退（T4/T5/T6）→ 保存則（T8）→ 回帰・既定不変（T3）＋ config ロード（T10）。
run レベルの回帰アンカー（T11＝exp007 の summary と一致）は run_exp008.emit_compare が担う（設計書01 §6）。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import load_setup
from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.policy import (
    OracleReject, Predictive, PredictiveAdaptive, PredictiveAdaptiveReject, PredictiveOracle,
    PredictiveOracleAging, PredictiveOracleAgingReject, aged_order, get_policy)
from src.sim_rt.state import P, R, Request


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=120.0, walk=1.0, capacity=10.0):
    """test_sim_rt_dispatch_predictive._phys と同型＋reject 系が読む picker キー（self_unload_time 等）。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload,
                              pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk,
                               carry_speed_factor=1.0, self_unload_time=10.0),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n=4, r=1, w=30.0, h=30.0):
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def _run(method, u, seed=0, n=4, r=1):
    return runner.run_condition(_cond(n=n, r=r), _phys(), get_policy(method),
                                dt=0.5, max_time=1e9, u=u, seed=seed)


_TOTAL = 7 * 10 * (1.6 * 4.0 * 3.0)     # M=⌊30/4⌋·k=⌊30/3⌋·yield_per_vine = 1344 kg（既存テストと同一）


# ===== T1: aged_order（純関数）＝発生順・未登録は末尾・恒等・決定的 =====

def test_aged_order_sorts_by_request_creation():
    reqs = [Request(2, (0.0, 0.0)), Request(0, (0.0, 0.0)), Request(1, (0.0, 0.0))]
    assert aged_order([0, 1, 2], reqs) == [2, 0, 1]


def test_aged_order_unknown_pid_goes_last():
    reqs = [Request(1, (0.0, 0.0))]
    assert aged_order([0, 1], reqs) == [1, 0]          # 0 は requests に無い＝末尾（安全側）


def test_aged_order_identity_cases():
    assert aged_order([], []) == []
    assert aged_order([3], []) == [3]
    reqs = [Request(0, (0.0, 0.0)), Request(1, (0.0, 0.0))]
    assert aged_order([0, 1], reqs) == [0, 1]          # 発生順=pid 順なら恒等


def test_aged_order_deterministic():
    reqs = [Request(2, (0.0, 0.0)), Request(0, (0.0, 0.0))]
    assert aged_order([0, 2], reqs) == aged_order([0, 2], reqs) == [2, 0]


# ===== T2: 機構＝aging が dispatch の割当先を実際に変える（World 手組み・1 回の dispatch）=====

def _two_full_world():
    """満杯 2 人（要求は pid1 が古い）＋ロボ 1 台の最小 World。dispatch の選択だけを見る。"""
    w = runner.build_world(_cond(n=2, r=1), _phys(), u=0.0, seed=0)
    for p in w.pickers:
        p.phase = P.WAITING
    w.requests = [Request(1, w.pickers[1].pos), Request(0, w.pickers[0].pos)]   # pid1 が先に満杯
    return w


def test_oracle_picks_pid_order_but_aging_picks_oldest():
    phys = _phys()
    w = _two_full_world()
    get_policy("predictive_oracle").dispatch(w, phys, 0.0)
    assert w.robots[0].serving == 0                    # 現行＝pid 列挙順（設計書01 §1.1 の「未設計」の記録）
    w = _two_full_world()
    get_policy("predictive_oracle_aging").dispatch(w, phys, 0.0)
    assert w.robots[0].serving == 1                    # aging＝最古の満杯（pid1）から
    assert w.robots[0].phase is R.TO_PICKUP


# ===== T3: 既定不変（番人）＝既存クラスの _full_order は恒等・別名は同一クラス =====

def test_full_order_default_is_identity():
    w = runner.build_world(_cond(n=2, r=1), _phys(), u=0.0, seed=0)
    for cls in (Predictive, PredictiveOracle, PredictiveAdaptive, OracleReject):
        assert cls()._full_order(w, [1, 0]) == [1, 0]  # 既定 no-op＝既存 3 変種＋oracle_reject は挙動不変


def test_alias_predictive_oracle_reject_is_same_class():
    assert type(get_policy("predictive_oracle_reject")) is type(get_policy("oracle_reject")) is OracleReject


def test_alias_runs_identically_to_old_key():
    a, b = _run("oracle_reject", 0.0), _run("predictive_oracle_reject", 0.0)
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg and a.n_self == b.n_self


# ===== T4: 縮退（推定器）＝u=0 で adaptive_reject ≡ oracle_reject（設計書01 §3-4）=====

def test_adaptive_reject_equals_oracle_reject_at_u0():
    a, o = _run("predictive_adaptive_reject", 0.0), _run("oracle_reject", 0.0)
    assert a.makespan_s == o.makespan_s
    assert a.delivered_kg == o.delivered_kg
    assert a.n_self == o.n_self
    assert a.wait_s == pytest.approx(o.wait_s)


# ===== T5: 縮退（優先）＝同時満杯の順序が結果を変えない条件で aging ≡ oracle =====

def test_aging_differs_from_oracle_under_saturation_even_at_u0():
    """飽和（R=1）では u=0 でも aging ≠ oracle＝実験の存在意義そのもの（実装時に判明した事実の記録）。

    初回は全員同期満杯（pid 順=aged 順）だが、先に交換された picker の**再満杯**が新しい要求として
    末尾に並ぶため、以降 pid 順（oracle 既定）は「近い pid の新しい箱」を、aged は「最古の箱」を選び分岐する。
    符号は P1-1 の予想どおり: aging は給仕が公平（burden gap 小）になる。収量はどちらも保存。
    """
    a, o = _run("predictive_oracle_aging", 0.0), _run("predictive_oracle", 0.0)
    assert a.makespan_s != o.makespan_s                 # 飽和下では u=0 でも順序が効く
    assert a.burden_pc_gap < o.burden_pc_gap            # aging＝最古優先で picker 間の給仕負担が均される
    assert a.delivered_kg == pytest.approx(_TOTAL) and o.delivered_kg == pytest.approx(_TOTAL)   # 収量は保存（丸めの 1e-13 は見ない）


def test_aging_equals_oracle_when_no_saturation():
    """R≥N（余裕）＝同時満杯が実質 1 件以下＝順序の出番なし → aging は oracle と一致（設計書01 T5）。"""
    a = _run("predictive_oracle_aging", 0.3, r=4)
    o = _run("predictive_oracle", 0.3, r=4)
    assert a.makespan_s == o.makespan_s and a.delivered_kg == o.delivered_kg


# ===== T6: 縮退（gate）＝gate が発火しない条件で aging_reject ≡ aging =====

def test_aging_reject_equals_aging_when_gate_never_fires():
    """R≥N・ロボ速 2.0 > 歩行 1.0＝常にロボが速い → n_self=0 → gate は no-op（設計書01 T6）。"""
    gr = _run("predictive_oracle_aging_reject", 0.0, r=4)
    ag = _run("predictive_oracle_aging", 0.0, r=4)
    assert gr.n_self == 0
    assert gr.makespan_s == ag.makespan_s and gr.delivered_kg == ag.delivered_kg


# ===== T7: 合成の安全性＝aging_reject はロボが SELF_* の picker を追わない（毎 tick 不変条件）=====

def test_aging_reject_never_serves_self_carrying_picker():
    w = runner.build_world(_cond(n=8, r=1), _phys(), u=0.0, seed=0)   # 過負荷＝gate が発火する域
    phys, c, pol = _phys(), Clock(0.5), get_policy("predictive_oracle_aging_reject")
    fired = False
    for _ in range(6000):
        if engine.done(w):
            break
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        fired = fired or any(p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN) for p in w.pickers)
        for r in w.robots:
            if r.serving is not None:
                assert w.pickers[r.serving].phase not in (P.SELF_TO_DEPOT, P.SELF_RETURN)
    assert fired                                       # 前提の確認＝この条件で gate は実際に発火している


# ===== T8: 保存則＝新 3 方式でも delivered_kg = 総収量（u に依らず）=====

@pytest.mark.parametrize("method", ["predictive_oracle_aging", "predictive_adaptive_reject",
                                    "predictive_oracle_aging_reject"])
def test_new_methods_conserve_yield(method):
    m = _run(method, 0.3, r=2)
    assert m.delivered_kg == pytest.approx(_TOTAL)


# ===== T9: CRN 再現＝同一 seed で同一結果（u>0）=====

def test_crn_reproducible_for_new_methods():
    a = _run("predictive_adaptive_reject", 0.3, seed=7)
    b = _run("predictive_adaptive_reject", 0.3, seed=7)
    assert a.makespan_s == b.makespan_s and a.delivered_kg == b.delivered_kg and a.wait_s == b.wait_s


# ===== T10: config＝load_setup("exp008") が exp007 コピー＋方式追記を受理し、全方式が解決する =====

_NEW = ["predictive_oracle_aging", "predictive_adaptive_reject", "predictive_oracle_aging_reject"]


def test_exp008_setup_loads_with_13_methods():
    s = load_setup("exp008")
    assert len(s.methods) == 13
    assert "oracle_reject" in s.methods                # 既存キーは残す（ユーザ要求・設計書01 §1.2）
    for m in _NEW:
        assert m in s.methods
    assert s.harvest_modes == ["adjacent", "zone"]     # 両モード掃引（設計書06・先頭＝基準）
    assert s.harvest_mode == "adjacent"                # 単数＝先頭に同期（engine 経路の現在値）
    assert s.u_levels == [0.0, 0.10, 0.20, 0.30]
    assert s.robot_speed_levels == [0.2, 0.5, 0.7, 0.9, 1.0, 1.389]   # 6 速度・昇順（doc07 §1.1）
    assert s.base_speed == 0.5 and s.robot.speed == 0.5               # 基準速度は明示宣言（位置規約廃止・doc07 §1.2）
    for m in s.methods:                                # methods は全て registry で解決（未知名は明示エラー）
        get_policy(m)


_RENAME = {"C1": "S2", "C2": "M3", "C3": "L", "C4": "S1",
           "C5": "M4", "C6": "M5", "C7": "M6", "C8": "M7"}   # doc07 §1.1 の対応表（2026-07-12: S 番号は面積昇順）


def test_exp008_matches_exp007_shared_config():
    """物理・語彙は exp007 と同一、条件は doc07 §1.1 の改称＋R 軸 3 条件（M1/M2/M8）の追加だけ、を機械検証。"""
    s7, s8 = load_setup("exp007"), load_setup("exp008")
    for name in ("robot", "picker", "crate", "dispatch", "trainings"):
        assert getattr(s7, name) == getattr(s8, name), name
    # breaks は enabled のみ意図的な差分（exp008 は固定休憩 OFF＝ユーザ決定・doc06）。窓パラメータは同一。
    assert (s7.breaks.work_block, s7.breaks.break_dur) == (s8.breaks.work_block, s8.breaks.break_dur)
    assert s7.u_levels == s8.u_levels
    assert set(s7.robot_speed_levels) <= set(s8.robot_speed_levels)   # 旧 3 速度は温存（回帰接続・doc07 §1.1）
    assert s7.harvest_mode == s8.harvest_mode
    assert [m for m in s8.methods if m in s7.methods] == s7.methods   # 包含＋順序維持
    by8 = {c.name: c for c in s8.conditions}
    for old, new in _RENAME.items():                                  # 旧 8 条件は名前だけ変わり幾何は不変
        c7 = next(c for c in s7.conditions if c.name == old)
        c8 = by8[new]
        assert (c7.width, c7.length, c7.pickers, c7.robots) == \
               (c8.width, c8.length, c8.pickers, c8.robots), (old, new)
    assert set(by8) - set(_RENAME.values()) == {"M1", "M2", "M8"}     # 追加は R 軸 3 条件のみ


def test_get_policy_rejects_unknown_method():
    with pytest.raises(ValueError):
        get_policy("predictive_aging")                 # 旧仮名は登録しない（正式名のみ・設計書01 §2）


def test_get_policy_new_classes():
    assert isinstance(get_policy("predictive_oracle_aging"), PredictiveOracleAging)
    assert isinstance(get_policy("predictive_adaptive_reject"), PredictiveAdaptiveReject)
    assert isinstance(get_policy("predictive_oracle_aging_reject"), PredictiveOracleAgingReject)
