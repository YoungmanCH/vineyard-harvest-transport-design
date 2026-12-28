"""指標の交絡（confound）を文書化するテスト。

実装バグではないが、**指標の解釈**に関わる重要な性質を「事実」として固定する:
- A: eff_p_gap（ピッカー間 Eff の max−min）は u>0 で**速度差**を測ってしまう
     （完全予測＝待ち≈0 でも gap>0、しかも遅い人ほど Eff が高い）。配車の公平性とは別物。
- B: 1 箱の純収穫の期待値は E[3600/rate] = FILL_TIME·(1+u²) で **u とともに増える**（1/rate の凸性）。
     → 単一方式の Eff/makespan の u 依存は、配車だけでなく収穫時間インフレも含む。
"""
import statistics as st
from collections import defaultdict

import pytest

from tests._physics import FILL_TIME, HARVEST_RATE
from tests._world import CONDITIONS, SPEC
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.sim.crew import Crew, draw_rates
from src.analysis.metrics import Metrics


def _per_picker(r):
    agg = defaultdict(lambda: [0.0, 0.0, 0.0])
    for c in r.crates:
        a = agg[c.picker_id]
        a[0] += c.harvest
        a[1] += c.wait
        a[2] += c.exchange
    eff = {p: a[0] / (a[0] + a[1] + a[2]) for p, a in agg.items()}
    return eff


def test_A_fairness_gap_confounded_by_speed_not_dispatch():
    """完全予測（理想配車・待ち≈0）でも eff_p_gap>0 で、しかも遅い人ほど Eff が高い。

    ＝ eff_p_gap は u>0 で『配車の不公平』でなく『速度差による Eff のばらつき』を測っている。
    """
    cond = CONDITIONS["C3"]
    sc = Crew(rates=draw_rates(cond.N, 0.30, 3, rate=HARVEST_RATE))
    r = Simulator(cond, get_dispatcher("predictive_oracle"), SPEC, crew=sc).run()
    eff = _per_picker(r)
    # 待ちは理想配車でほぼ 0（畝モデルで実位置に散るため緩め・典型 344s に対し near-zero）
    assert Metrics.from_record(r).mean_wait < 20.0
    # それでも gap は無視できない大きさで存在
    assert (max(eff.values()) - min(eff.values())) > 0.02
    # 速度と Eff は逆相関（遅い人＝rate小ほど Eff 高い）＝速度由来である証拠
    slow = min(eff, key=lambda p: sc.rates[p])
    fast = max(eff, key=lambda p: sc.rates[p])
    assert eff[slow] > eff[fast], "遅い人の Eff が速い人より高い（速度由来の gap）はず"


def test_A_wait_dispersion_is_cleaner_fairness_signal():
    """対照: 完全予測の『待ちのばらつき』は u を上げても増えない（配車は公平なまま）。

    ＝配車の公平性を見るなら Eff-gap より待ち時間の分散の方が素直。
    """
    cond = CONDITIONS["C3"]

    def wait_gap(u):
        sc = Crew(rates=draw_rates(cond.N, u, 3, rate=HARVEST_RATE))
        r = Simulator(cond, get_dispatcher("predictive_oracle"), SPEC, crew=sc).run()
        agg = defaultdict(lambda: [0.0, 0])
        for c in r.crates:
            agg[c.picker_id][0] += c.wait
            agg[c.picker_id][1] += 1
        mw = {p: s / n for p, (s, n) in agg.items()}
        return max(mw.values()) - min(mw.values())
    # 理想配車では待ちgap は u で爆発しない（速度由来の Eff-gap と対照的）
    assert wait_gap(0.30) < 3 * max(wait_gap(0.0), 1.0)


def test_B_expected_harvest_time_inflates_with_u():
    """1 箱の純収穫の平均 = FILL_TIME·(1+u²)（1/rate の凸性）。u で系統的に増える。"""
    for u in (0.0, 0.15, 0.30):
        h = [3600.0 / x for x in draw_rates(40000, u, 9, rate=HARVEST_RATE)]
        assert st.mean(h) == pytest.approx(FILL_TIME * (1 + u * u), rel=0.02), \
            f"u={u}: 平均harvest {st.mean(h):.1f} ≠ FILL_TIME(1+u²) {FILL_TIME*(1+u*u):.1f}"
    # 単調増加であること（u=0 < 0.15 < 0.30）
    means = [st.mean([3600.0 / x for x in draw_rates(40000, u, 9, rate=HARVEST_RATE)]) for u in (0.0, 0.15, 0.30)]
    assert means[0] < means[1] < means[2]
