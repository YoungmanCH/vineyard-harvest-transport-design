"""自己運搬モデル + reject 方式（滞留考慮型+reject / self_transport）の TDD テスト。

設計は logs/v1/exp002_design.md §3.2。要点:
- self_carry_time(p) = legs·depot_distance(p)/v_walk + SELF_UNLOAD_TIME。
  legs = 2（往復＝空箱を持ち帰る）。ただし**最終箱は legs=1（片道・持ち帰り不要）**。
- reject（自分で運ぶ）= self_carry < ロボ利用時の作業者の非生産時間
  = (最早ロボが空くまで) + 片道移動 + 交換（EXCHANGE_TIME）。混雑（空きロボなし）ほどロボ側が大きく
  なり、長く待つ箱が選択的に自己運搬になる（全か無かではない）。
- self_carry 中は収穫停止＝その箱の非生産時間に計上（ロボ非関与）。運搬完了で収穫再開 or 完了
  （最終箱の運搬時間も makespan に含む）。Eff = 収穫/(収穫+待ち+交換+自己運搬)。
- self_transport = 常に自己運搬（ロボを使わない下限基準）。
"""
from statistics import mean, pstdev

import pytest

from tests._physics import SELF_UNLOAD_TIME, EXCHANGE_TIME, ROBOT_SPEED, WALK_SPEED_MEAN, WALK_SPEED_CV, HARVEST_RATE
from tests._world import CONDITIONS, SPEC
from src.domain import theory
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.sim.crew import Crew, draw_rates, draw_walk_speeds
from src.analysis.metrics import Metrics


def _run(cond_name, method, u=0.15, v_walk=None, seed=1):
    cond = CONDITIONS[cond_name]
    sc = Crew(rates=draw_rates(cond.N, u, seed, rate=HARVEST_RATE), v_walk=v_walk)
    return Simulator(cond, get_dispatcher(method), SPEC, crew=sc).run()


def _sum_self_carry(res):
    return sum(c.self_carry for c in res.crates)


def _n_self_carried(res):
    return sum(1 for c in res.crates if c.self_carry > 0.0)


# ---- 自己運搬時間の式（往復／最終箱片道）----
def test_self_carry_time_round_trip():
    cond = CONDITIONS["C2"]
    sim = Simulator(cond, get_dispatcher("self_transport"), SPEC,
                    crew=Crew(rates=[3.5] * cond.N, v_walk=1.0))
    p = sim.state.pickers[0]
    p.crates_done = 0                       # まだ箱が多く残る＝往復
    d = sim.state.depot_distance(p)
    assert sim.engine.self_carry_time(p) == pytest.approx(2 * d / 1.0 + SELF_UNLOAD_TIME)


def test_self_carry_time_last_box_one_way():
    """最終箱（残り1個）は空箱を持ち帰らないので片道。"""
    cond = CONDITIONS["C2"]
    sim = Simulator(cond, get_dispatcher("self_transport"), SPEC,
                    crew=Crew(rates=[3.5] * cond.N, v_walk=1.0))
    p = sim.state.pickers[0]
    cap = sim.state.capacity[p.pid]
    d = sim.state.depot_distance(p)
    p.crates_done = cap - 1                  # 残り1個＝最終箱
    assert sim.engine.self_carry_time(p) == pytest.approx(d / 1.0 + SELF_UNLOAD_TIME)


def test_self_carry_time_requires_v_walk():
    """v_walk 未設定で自己運搬時間を求めると明示エラー（黙って 0 や inf にしない）。"""
    cond = CONDITIONS["C1"]
    sim = Simulator(cond, get_dispatcher("wait_aware"), SPEC, crew=Crew(rates=[3.5] * cond.N))
    with pytest.raises((ValueError, AssertionError, TypeError)):
        sim.engine.self_carry_time(sim.state.pickers[0])


# ---- self_transport（全箱を自己運搬）----
def test_self_transport_all_self_carry():
    res = _run("C2", "self_transport", u=0.15, v_walk=1.0)
    assert all(c.wait == 0.0 for c in res.crates)
    assert all(c.exchange == 0.0 for c in res.crates)
    assert all(c.self_carry > 0.0 for c in res.crates)
    assert all(r.n_served == 0 for r in res.robots)               # ロボは 1 箱も運ばない
    assert len(res.crates) == theory.total_crates(CONDITIONS["C2"], SPEC)  # 総箱数＝容量合計（保存）


def test_self_transport_eff_uses_self_carry():
    """self_transport の Eff は 収穫/(収穫+自己運搬) の箱平均（待ち・交換は 0）。"""
    res = _run("C1", "self_transport", u=0.0, v_walk=1.0)
    expect = sum(c.harvest / (c.harvest + c.self_carry) for c in res.crates) / len(res.crates)
    assert Metrics.from_record(res).Eff == pytest.approx(expect)


def test_self_transport_makespan_includes_last_leg():
    """makespan は各作業者の全拘束時間（収穫+自己運搬、最終運搬も含む）の最大に一致する。
    （最終箱の運搬を makespan から取りこぼしていないことの検証）。"""
    res = _run("C2", "self_transport", u=0.0, v_walk=1.0)
    busy = {}
    for c in res.crates:                       # 待ち=0 なので作業者は t=0 から連続稼働
        busy[c.picker_id] = busy.get(c.picker_id, 0.0) + c.harvest + c.self_carry
    assert res.makespan == pytest.approx(max(busy.values()))


# ---- reject の発火 ----
def test_reject_slow_walk_equals_wait_aware():
    """歩行が極端に遅い（v_walk→0）と自己運搬が常にロボより遅く reject は発火しない
    ＝ wait_aware と完全一致（自己運搬ゼロ）。"""
    base = _run("C3", "wait_aware", u=0.15)
    rej = _run("C3", "wait_aware_reject", u=0.15, v_walk=0.001)
    assert _sum_self_carry(rej) == 0.0
    mb, mr = Metrics.from_record(base), Metrics.from_record(rej)
    assert mr.Eff == pytest.approx(mb.Eff)
    assert mr.mean_wait == pytest.approx(mb.mean_wait)
    assert mr.n_exchanges == mb.n_exchanges


def test_reject_fast_walk_triggers():
    """歩行が十分速い（v_walk 大）と自己運搬がロボより速く reject が頻発する。"""
    rej = _run("C3", "wait_aware_reject", u=0.15, v_walk=100.0)
    assert _n_self_carried(rej) > 0


def test_reject_partial_middle_ground():
    """混雑する条件では『一部だけ自己運搬』する v_walk が存在する（全か無かではない）。
    ＝混雑で長く待つ箱だけ選択的に reject が発火することの検証（F1 の根治）。"""
    total = theory.total_crates(CONDITIONS["C3"], SPEC)
    partial = []
    for v in (0.5, 0.7, 0.85, 1.0, 1.1, 1.3, 1.6):
        n = _n_self_carried(_run("C3", "wait_aware_reject", u=0.15, v_walk=v))
        partial.append(0 < n < total)
    assert any(partial), "どの v_walk でも全か無かで、中間（選択的 reject）が出ていない"


def test_reject_crate_conservation():
    """wait_aware_reject: ロボ運搬数 + 自己運搬数 = 総箱数。"""
    res = _run("C3", "wait_aware_reject", u=0.15, v_walk=1.1)
    robot_served = sum(r.n_served for r in res.robots)
    self_carried = _n_self_carried(res)
    total = theory.total_crates(CONDITIONS["C3"], SPEC)
    assert robot_served + self_carried == total
    assert len(res.crates) == total


def test_reject_decision_idle_robot_threshold():
    """全ロボが idle の瞬間（混雑なし）は、判定が self_carry < 片道移動 + 交換 と一致する。"""
    cond = CONDITIONS["C1"]
    sim = Simulator(cond, get_dispatcher("wait_aware_reject"), SPEC,
                    crew=Crew(rates=[3.5] * cond.N, v_walk=1.0))
    e = sim.engine
    p = sim.state.pickers[0]
    # 構築直後は全ロボ idle → ロボ利用時間 = 片道移動 + 交換（待ち 0）
    assert e.robot_service_time(p) == pytest.approx(e.travel_time(p) + EXCHANGE_TIME)
    assert e.self_carry_beats_robot(p) == (e.self_carry_time(p) < e.travel_time(p) + EXCHANGE_TIME)


# ---- 後方互換: v_walk 無し・既存方式は不変 ----
def test_backward_compat_no_v_walk():
    """v_walk を渡さなければ既存方式は従来どおり（self_carry 列は 0）。"""
    res = _run("C2", "wait_aware", u=0.15)
    assert _sum_self_carry(res) == 0.0


# ---- v_walk の per-picker 反映（Peng 0001 Table7 分布）----
def test_draw_walk_speeds_matches_peng_distribution():
    """draw_walk_speeds は Peng 基準（平均 WALK_SPEED_MEAN・CV WALK_SPEED_CV）の正の値を返す。"""
    v = draw_walk_speeds(20000, seed=7, mean=WALK_SPEED_MEAN, cv=WALK_SPEED_CV)
    assert len(v) == 20000
    assert all(x > 0 for x in v)
    assert mean(v) == pytest.approx(WALK_SPEED_MEAN, rel=0.03)
    assert pstdev(v) / mean(v) == pytest.approx(WALK_SPEED_CV, rel=0.08)


def test_draw_walk_speeds_reproducible():
    assert draw_walk_speeds(50, seed=3, mean=WALK_SPEED_MEAN, cv=WALK_SPEED_CV) == draw_walk_speeds(50, seed=3, mean=WALK_SPEED_MEAN, cv=WALK_SPEED_CV)


def test_per_picker_v_walk_used():
    """v_walk を作業者ごとのリストで渡すと self_carry_time が各人の値を使う（ハードコーディングでない）。"""
    cond = CONDITIONS["C2"]
    vlist = [0.5 + 0.1 * i for i in range(cond.N)]
    sim = Simulator(cond, get_dispatcher("self_transport"), SPEC,
                    crew=Crew(rates=[3.5] * cond.N, v_walk=vlist))
    for p in sim.state.pickers:
        p.crates_done = 0
        d = sim.state.depot_distance(p)
        assert sim.engine.self_carry_time(p) == pytest.approx(2 * d / vlist[p.pid] + SELF_UNLOAD_TIME)


def test_per_picker_heterogeneity_gives_middle_ground():
    """作業者ごとに速い人（>2·v_robot）と遅い人を混ぜると、混雑の無い C3 でも
    『速い人は自分で運び、遅い人は待つ』で中間が出る（個人差由来の中間）。"""
    cond = CONDITIONS["C3"]
    fast, slow = 4 * ROBOT_SPEED, 0.6 * ROBOT_SPEED     # 1.2（>境界1.0）と 0.3（<境界）
    vlist = [fast if i % 3 == 0 else slow for i in range(cond.N)]
    res = Simulator(cond, get_dispatcher("wait_aware_reject"), SPEC,
                    crew=Crew(rates=draw_rates(cond.N, 0.15, 1, rate=HARVEST_RATE), v_walk=vlist)).run()
    total = theory.total_crates(cond, SPEC)
    assert 0 < _n_self_carried(res) < total


# ---- レビュー指摘の修正を固定するテスト ----
def test_n_exchanges_excludes_self_carry():
    """n_exchanges は実交換のみ（自己運搬は含まない）／total_crates は総箱数。"""
    res = _run("C2", "self_transport", u=0.15, v_walk=1.0)
    assert Metrics.from_record(res).n_exchanges == 0
    assert len(res.crates) == theory.total_crates(CONDITIONS["C2"], SPEC)


def test_make_crew_reproducible_with_vwalk():
    """make_crew は (n,u,seed) で再現でき、per-picker v_walk を持つ（シード規約の一元化）。"""
    from src.sim.crew import make_crew
    a = make_crew(5, 0.15, 42, SPEC)
    b = make_crew(5, 0.15, 42, SPEC)
    assert a.rates == b.rates and a.v_walk == b.v_walk
    assert len(a.v_walk) == 5 and all(x > 0 for x in a.v_walk)


def test_breaks_disabled_by_default():
    """setup.yaml の breaks.enabled=false なら calendar_from_config は None（挙動不変）。"""
    from src.sim.crew import calendar_from_config
    assert calendar_from_config(SPEC) is None
