"""エンドツーエンド: 決定論シミュレータの結果が既知値に一致するか（回帰の番兵）。

挙動を変えるリファクタはここが落ちるので、安全網として機能する。
既知値は箱(crate)単位 Eff（Peng Eq.20）で v1.2 時点で確定したもの。
"""
import pytest

from tests._world import CONDITIONS, SPEC
from src.config import load_setup
from src.dispatchers import get_dispatcher
from src.experiment.runner import run_experiment
from src.sim import Simulator
from src.sim.crew import make_crew
from src.analysis.metrics import Metrics

METHODS = load_setup("exp001").methods   # 比較方式は exp001 の入力から


# 既知値は （ロボ会合点＝満杯位置 F(k)）導入後の確定値。
@pytest.mark.parametrize("method, eff, n_ex", [
    ("fifo", 0.8754129861568126, 231),
    ("nearest_neighbor", 0.8754129861568126, 231),
    ("wait_aware", 0.8754129861568126, 231),
    ("predictive", 0.9836208434213113, 231),
    ("round_robin", 0.8676541719388937, 231),
])
def test_c1_metrics_are_deterministic(method, eff, n_ex):
    m = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher(method), SPEC).run())
    assert m.Eff == pytest.approx(eff)
    assert m.n_exchanges == n_ex
    assert 0.0 <= m.Eff <= 1.0
    assert m.Eff_min <= m.Eff <= m.Eff_max


def test_c3_round_robin_metrics():
    m = Metrics.from_record(Simulator(CONDITIONS["C3"], get_dispatcher("round_robin"), SPEC).run())
    assert m.Eff == pytest.approx(0.5183953851748291)
    assert m.n_exchanges == 2355


def test_total_crates_constant_across_methods():
    """総箱数は方式に依らず一定（サニティ）。自己運搬系は v_walk が要るので crew を与える
    （n_exchanges は self_transport=0・reject<231 と方式で変わるが、収穫する総箱数は不変）。"""
    crew = make_crew(CONDITIONS["C1"].N, 0.0, 0, SPEC)
    n = {Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher(mtd), SPEC, crew=crew).run()).total_crates
         for mtd in METHODS}
    assert n == {231}


def test_finished_after_run():
    sim = Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC)
    assert not sim.engine._is_finished()       # 開始時は未完（終了判定は Engine の責務）
    sim.run()
    assert sim.engine._is_finished()           # 完了時は終了条件成立
    assert sim.state.all_pickers_completed()


def test_full_sweep_shape():
    results = run_experiment(list(CONDITIONS.values()), METHODS, SPEC)
    assert len(results) == len(CONDITIONS) * len(METHODS)
    assert all(0.0 <= Metrics.from_record(r).Eff <= 1.0 for r in results)
