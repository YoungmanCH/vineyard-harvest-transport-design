"""物理・単位の不変条件テスト（実装に依存しない第一原理の検算）。

ロジック/単位のバグを捕まえるための「外から確かめられる」性質だけを検証する:
- Eff の理論上限（待ち0でも交換ぶんは引かれる）
- 1 箱の純収穫時間 = 3600/rate（crates/h → s の単位整合・速度モデルの配線）
- 交換時間・箱数・距離・makespan 単位連鎖・指標の値域
"""

import pytest

from collections import defaultdict

from tests._physics import FILL_TIME, EXCHANGE_TIME, HARVEST_RATE, ROBOT_SPEED, CRATE_CAPACITY
from src.domain import theory
from tests._world import CONDITIONS, SPEC
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.sim.crew import Crew, draw_rates
from src.analysis.metrics import Metrics

_EFF_CEILING = FILL_TIME / (FILL_TIME + EXCHANGE_TIME)   # 待ち0でも交換10sは引かれる＝Eff の理論上限


def _run(cond_name, method, u=0.0, seed=1):
    cond = CONDITIONS[cond_name]
    sc = Crew(rates=draw_rates(cond.N, u, seed, rate=HARVEST_RATE))
    return cond, sc, Simulator(cond, get_dispatcher(method), SPEC, crew=sc).run()


@pytest.mark.parametrize("cond", ["C1", "C2", "C3"])
@pytest.mark.parametrize("method", ["round_robin", "fifo", "predictive", "predictive_oracle"])
@pytest.mark.parametrize("u", [0.0, 0.15, 0.30])
def test_eff_equals_mean_of_box_components(cond, method, u):
    """Eff = 各箱 harvest/(harvest+wait+exchange) の平均（Eff 実装・集計単位の検算）。

    各箱 Eff は wait≥0 より harvest/(harvest+exchange) 以下。u>0 では遅い作業者ほど harvest が
    大きく、その上限自体が上がるので「固定の天井」は存在しない（u=0 のみ FILL_TIME ベースの天井が成立）。
    """
    from statistics import mean
    _, _, r = _run(cond, method, u)
    m = Metrics.from_record(r)
    box_eff = [c.harvest / (c.harvest + c.wait + c.exchange) for c in r.crates]
    assert m.Eff == pytest.approx(mean(box_eff), rel=1e-9)         # 平均の実装が正しい
    assert m.Eff_max == pytest.approx(max(box_eff), rel=1e-9)
    for c, e in zip(r.crates, box_eff):                           # 各箱 ≤ 待ち0の値（wait≥0）
        assert e <= c.harvest / (c.harvest + c.exchange) + 1e-12


def test_eff_ceiling_holds_at_u0():
    """u=0 では全箱 harvest=FILL_TIME なので Eff は FILL_TIME/(FILL_TIME+交換) を超えない。"""
    for cond in ["C1", "C2", "C3"]:
        for m in ["round_robin", "fifo", "predictive"]:
            _, _, r = _run(cond, m, 0.0)
            assert Metrics.from_record(r).Eff_max <= _EFF_CEILING + 1e-9


@pytest.mark.parametrize("u,seed", [(0.0, 1), (0.2, 3), (0.3, 7)])
def test_per_crate_harvest_full_or_partial_last(u, seed):
    """満杯箱の純収穫 = 3600/rate。各ピッカーの最後の1個だけ部分箱（株収量の余り＝より短い）。

    株ベース(β)では crate は質量20kgごとに満杯になり、ゾーン最後は箱容量未満の部分箱。よって
    「全箱=3600/rate」ではなく「各箱 ≤ 3600/rate」かつ「ピッカー総和 = (ゾーン収量/箱容量)×3600/rate」
    （＝採った全質量ぶんの収穫時間＝質量保存）が正しい不変条件。
    """
    cond, sc, r = _run("C2", "fifo", u, seed)
    zy = theory.plot_yields(cond)
    tot = defaultdict(float)
    for c in r.crates:
        full_h = 3600.0 / sc.rates[c.picker_id]
        assert c.harvest <= full_h + 1e-9                      # 満杯箱を超える箱はない
        tot[c.picker_id] += c.harvest
    for pid in range(cond.N):                                     # ピッカー総和＝質量保存
        expected = (zy[pid] / CRATE_CAPACITY) * (3600.0 / sc.rates[pid])
        assert tot[pid] == pytest.approx(expected, rel=1e-9)


def test_u0_harvest_full_T_FILL_last_partial():
    """u=0: 満杯箱の純収穫 = FILL_TIME、各ピッカーの最後だけ部分箱。満杯箱は capacity−1 個。"""
    cond, _, r = _run("C2", "fifo", 0.0)
    zy = theory.plot_yields(cond)
    cap = theory.plot_capacities(cond, SPEC)
    tot, nfull = defaultdict(float), defaultdict(int)
    for c in r.crates:
        assert c.harvest <= FILL_TIME + 1e-9
        tot[c.picker_id] += c.harvest
        if abs(c.harvest - FILL_TIME) <= 1e-6:
            nfull[c.picker_id] += 1
    for pid in range(cond.N):
        assert tot[pid] == pytest.approx((zy[pid] / CRATE_CAPACITY) * FILL_TIME, rel=1e-9)
        assert nfull[pid] in (cap[pid] - 1, cap[pid])             # 最後が部分（割り切れる時のみ全部満杯）
    assert FILL_TIME == pytest.approx(3600.0 / HARVEST_RATE)


@pytest.mark.parametrize("method", ["round_robin", "fifo", "nearest_neighbor", "wait_aware",
                                    "predictive", "predictive_adaptive", "predictive_oracle"])
def test_exchange_is_constant_and_count_matches_capacity(method):
    """交換時間は常に EXCHANGE_TIME。箱数 = ゾーン容量の総和（収穫量は方式不変）。"""
    cond, _, r = _run("C3", method, 0.15, seed=2)
    total_cap = sum(theory.plot_capacities(cond, SPEC))
    assert Metrics.from_record(r).n_exchanges == total_cap
    assert len(r.crates) == total_cap
    for c in r.crates:
        assert c.exchange == pytest.approx(EXCHANGE_TIME)


def test_total_dist_is_policy_invariant():
    """総走行距離は配車方式に依らず一定（1 箱＝出荷地点往復1回）。反応型・予測型で同値。"""
    base = None
    for m in ["fifo", "nearest_neighbor", "wait_aware", "predictive",
              "predictive_adaptive", "predictive_oracle"]:
        _, _, r = _run("C2", m, 0.15, seed=4)
        td = Metrics.from_record(r).total_dist
        if base is None:
            base = td
        else:
            assert td == pytest.approx(base), f"{m} の総走行が他方式と不一致"


def test_total_dist_equals_round_trip_to_full_positions():
    """集荷拠点往復型の総走行 = Σ_box 2·|depot→F(k)|（ロボは満杯位置 F(k) へ往復）。

    会合点が満杯位置 F(k)＝`layout.position(segs, k箱ぶん収穫済みの割合)` であることを、配車ロジックに
    依らず幾何だけから独立に組み立てて突合する。会合ギャップが残っていれば（F(k-1) で測る等）破れる。
    """
    from src.domain import layout
    from src.domain.geometry import distance
    cond = CONDITIONS["C2"]
    sim = Simulator(cond, get_dispatcher("fifo"), SPEC, crew=Crew(rates=draw_rates(cond.N, 0.15, 9, rate=HARVEST_RATE)))
    r = sim.run()
    depot = sim.state.field.depot
    expected = 0.0
    for pid, plot in enumerate(sim.state.plots):
        Yp = plot.yield_kg
        for k in range(sim.state.capacity[pid]):                    # 各箱 k の満杯位置 F(k)
            frac = min((k + 1) * CRATE_CAPACITY, Yp) / Yp
            expected += 2.0 * distance(depot, layout.position(plot.segs, frac))   # 往路＋復路
    assert Metrics.from_record(r).total_dist == pytest.approx(expected, rel=1e-9)


def test_makespan_unit_chain():
    """makespan の単位連鎖: 秒フィールド → makespan_h(時) → summary(分)。"""
    _, _, r = _run("C2", "fifo", 0.15)
    m = Metrics.from_record(r)
    assert m.makespan_h == pytest.approx(r.makespan / 3600.0)         # 秒→時（makespan は生レコード）
    from src.analysis.report import load_report_spec
    from src.analysis.report import summary_row
    assert summary_row(r, m, load_report_spec())["makespan"] == pytest.approx(r.makespan / 60.0)  # 秒→分


@pytest.mark.parametrize("cond", ["C1", "C2", "C3"])
@pytest.mark.parametrize("method", ["round_robin", "fifo", "predictive"])
def test_metric_ranges(cond, method):
    """値域・大小関係のサニティ: 待ち 0≤min≤mean≤max、E_t/util ∈ [0,1]。"""
    _, _, r = _run(cond, method, 0.2, seed=5)
    m = Metrics.from_record(r)
    assert 0.0 <= m.min_wait <= m.mean_wait <= m.max_wait
    assert 0.0 <= m.E_t <= 1.0
    assert 0.0 <= m.util <= 1.0 + 1e-9
    assert m.p95_wait <= m.max_wait and m.min_wait <= m.p95_wait


def test_travel_time_is_distance_over_speed():
    """移動時間 = 会合距離 / ROBOT_SPEED（m/(m/s)=s）。会合点は満杯位置 F(k)＝engine._dist_to。"""
    cond, _, _ = _run("C1", "fifo", 0.0)
    sim = Simulator(cond, get_dispatcher("fifo"), SPEC)
    p = sim.state.pickers[0]
    d = sim.engine._dist_to(p)
    assert sim.engine.travel_time(p) == pytest.approx(d / ROBOT_SPEED)


def test_total_harvest_conserved_across_methods():
    """収穫量保存: 総純収穫時間は配車方式に依らず一定 = Σ (ゾーン収量_p/箱容量) × 3600/rate_p。

    同一クルーなら全 7 方式で総収穫・箱数が完全一致するはず（配車は収穫量を変えない）。
    株ベース(β)では最後の部分箱があるので cap×3600/rate ではなく「採った全質量ぶん」で数える。
    会計バグ（収穫の二重計上・取りこぼし）があれば破れる。
    """
    cond = CONDITIONS["C2"]
    rates = draw_rates(cond.N, 0.2, 123, rate=HARVEST_RATE)
    cap = theory.plot_capacities(cond, SPEC)
    zy = theory.plot_yields(cond)
    expected = sum((zy[p] / CRATE_CAPACITY) * 3600.0 / rates[p] for p in range(cond.N))
    methods = ["round_robin", "fifo", "nearest_neighbor", "wait_aware",
               "predictive", "predictive_adaptive", "predictive_oracle"]
    for m in methods:
        r = Simulator(cond, get_dispatcher(m), SPEC, crew=Crew(rates=rates)).run()
        assert sum(c.harvest for c in r.crates) == pytest.approx(expected, rel=1e-9), \
            f"{m}: 総収穫が Σcap×3600/rate と不一致（収穫会計バグ）"
        assert len(r.crates) == sum(cap)


def test_predictive_not_worse_than_reactive_wait_at_u0():
    """u=0（理想条件）では予測型の平均待ち ≤ 反応型（先回りの利）。"""
    for cond in ["C1", "C2", "C3"]:
        _, _, pr = _run(cond, "predictive", 0.0)
        _, _, ff = _run(cond, "fifo", 0.0)
        assert Metrics.from_record(pr).mean_wait <= Metrics.from_record(ff).mean_wait + 1e-9
