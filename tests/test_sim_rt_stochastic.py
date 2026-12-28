"""u>0 + 多seed の方式比較（run_rows の multi-seed 集約）の検証。

核: n_reps=1/u=0 で従来どおり（後方互換）・u=0 は seed に依らず std=0・u>0 は std>0 で方式が分かれる・
同 seed/n_reps で決定論。CRN（同 rep は全方式で同一 seed）で公平に対比する。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.experiment import batch_rt as H
from src.domain.condition import Condition
from src.domain.models.canopy import Canopy
from src.domain.models.field import Field
from src.domain.models.training_spec import TrainingSpec
from src.sim_rt import runner
from src.sim_rt.policy import get_policy


def _phys(speed=2.0, exchange=10.0, unload=10.0, harvest_rate=180.0, walk=1.0,
          capacity=10.0, self_unload=10.0):
    return SimpleNamespace(
        robot=SimpleNamespace(speed=speed, exchange_time=exchange, unload_time=unload, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=harvest_rate, walk_speed_mean=walk, carry_speed_factor=1.0, self_unload_time=self_unload),
        crate=SimpleNamespace(capacity=capacity),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def _cond(n: int = 4, r: int = 1, w: float = 24.0, h: float = 12.0) -> Condition:
    spec = TrainingSpec(name="o", topology="overhead", crop_yield=1.6, row_spacing=4.0,
                        vine_spacing=3.0, canopy=Canopy(0.3, 3.0), bunch_mass=0.5)
    return Condition(name="t", scale="s", field=Field(w, h), N=n, R=r, training=spec)


def test_n_reps_one_is_backward_compatible():
    rows = H.run_rows(_phys(), [_cond()], ["fifo"], 0.5, 1e9, u=0.0, seed=0, n_reps=1)
    assert rows[0]["n_reps"] == 1 and rows[0]["eff_std"] == 0.0


def test_u0_multiseed_zero_variance():
    """u=0 は seed に依らず同一 → eff_std=0（u=0 でも動く＝縮退）。"""
    rows = H.run_rows(_phys(), [_cond()], ["predictive"], 0.5, 1e9, u=0.0, seed=0, n_reps=5)
    assert rows[0]["eff_std"] == pytest.approx(0.0)


def test_u_positive_multiseed_has_variance():
    """u>0 は seed で個人差が変わる → eff_std>0。"""
    rows = H.run_rows(_phys(), [_cond()], ["predictive"], 0.5, 1e9, u=0.3, seed=0, n_reps=5)
    assert rows[0]["eff_std"] > 0.0


def test_predictive_variants_distinguishable_at_u_positive():
    """u>0 多seed 平均で予測3が分かれる（u=0 の縮退が解ける）。"""
    methods = ["predictive", "predictive_oracle", "predictive_adaptive"]
    rows = H.run_rows(_phys(), [_cond()], methods, 0.5, 1e9, u=0.3, seed=0, n_reps=5)
    waits = {round(r["wait_s"], 3) for r in rows}
    assert len(waits) >= 2


def test_oracle_mean_at_least_predictive_under_crn():
    """多seed 平均で predictive_oracle ≥ predictive（真 rate の予測は平均が悪くない＝群内分離の意味のある向き）。

    reactive3 は低混雑では真に ~同一なので分離を主張しない（doc §13③）。意味があるのは予測型の分離。
    収穫順是正（畝沿い serpentine・doc22）後は oracle と predictive がほぼ同値で差は微小。oracle の真 rate
    情報が効くのは**ロボがボトルネックの領域だけ**（R 過多だと picker が待たず予測精度が無関係になり、符号は
    純粋な timing ノイズで揺れる）。同一畝直行の経路是正（畝端まわり込み除去・doc??）後はその傾向が顕在化
    するため、ロボ律速の N>R 構成（N=6, R=1）で評価する＝主張が物理的に意味を持つ領域。n_reps=16 で固定。
    変更（cea01 改訂 2）: 反復ごとの差（oracle − predictive）は平均 +0.0001・標準偏差 0.0034 で、oracle が上の反復は
    32/64。16 反復の平均の向きは反復数で揺れる（8: −0.0010、16: −0.0006、32: +0.0002、64: +0.0001）ので、
    「oracle が目立って悪くならない」を幅 0.002（16 反復の平均の標準誤差 0.00085 の約 2.4 倍）で見る。
    oracle 優位の大きさ自体は doc §13 の再評価対象。
    """
    rows = H.run_rows(_phys(), [_cond(n=6, r=1)], ["predictive", "predictive_oracle"],
                      0.5, 1e9, u=0.3, seed=0, n_reps=16)
    by = {r["method"]: r["eff"] for r in rows}
    assert by["predictive_oracle"] >= by["predictive"] - 0.002


def _phys_real():
    """exp004 実寄りの物理（低速ロボ＝混雑を作れる）。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=10.0, unload_time=10.0, pickup_radius=0.0, overrides={}),
        picker=SimpleNamespace(harvest_rate=3.5, walk_speed_mean=0.79, carry_speed_factor=1.0, self_unload_time=10.0),
        crate=SimpleNamespace(capacity=20.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0),
    )


def test_congestion_binds_selection_rule():
    """混雑（高 picker/robot 比・低速ロボ）で reactive3 が分かれる（選択規則 binding）。非混雑では同一。

    これが reactive 群を区別する条件（C4）の根拠＝§13③。u=0 でも決定論的に出る（堅牢）。
    """
    phys = _phys_real()

    def effs(n: int, r: int, w: float, h: float) -> set[float]:
        c = _cond(n=n, r=r, w=w, h=h)
        return {round(runner.run_condition(c, phys, get_policy(m), 0.5, 1e9, u=0.0, seed=0).eff, 4)
                for m in ("fifo", "nearest_neighbor", "wait_aware")}
    assert len(effs(8, 1, 60.0, 40.0)) >= 2      # 混雑(C4)＝reactive3 が分かれる（選択規則が効く）
    assert len(effs(3, 1, 50.0, 60.0)) == 1      # 非混雑(C1)＝reactive3 同一（規則が binding しない）


def test_determinism_same_seed_and_reps():
    a = H.run_rows(_phys(), [_cond()], ["predictive_oracle"], 0.5, 1e9, u=0.3, seed=7, n_reps=3)
    b = H.run_rows(_phys(), [_cond()], ["predictive_oracle"], 0.5, 1e9, u=0.3, seed=7, n_reps=3)
    assert a[0]["eff"] == b[0]["eff"] and a[0]["eff_std"] == b[0]["eff_std"]


def test_crn_same_seed_across_methods():
    """同 rep は全方式で同一 seed＝同じ個人差シナリオで対比（保存則は u に依らず成立）。"""
    rows = H.run_rows(_phys(), [_cond()], ["fifo", "predictive_oracle"], 0.5, 1e9, u=0.3, seed=0, n_reps=4)
    total = 6 * 4 * (1.6 * 4.0 * 3.0)
    for row in rows:
        assert row["delivered_kg"] == pytest.approx(total)     # 収量は u/方式に依らず保存
