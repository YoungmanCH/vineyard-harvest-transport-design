"""7.B-2: exp002 掃引の並列化＝「並列 == 逐次」byte 一致（seed 固定の決定論）。

粒度＝(条件×仕立て, u, rep) を 1 タスクとし、各タスク内で全方式を同一クルーで回す（対応のある比較を保つ）。
ProcessPoolExecutor の map は投入順を保つので、行の順序・値とも逐次と完全一致する。
"""
from src.experiment import runner as sweep


class _Cfg:
    """SweepConfig の最小スタブ（小規模＝テスト用）。"""
    u_levels = [0.0, 0.15]
    n_reps = 1
    methods = ["fifo", "predictive"]


def test_parallel_sweep_equals_sequential():
    from tests._world import SPEC, TRAINING_SPECS
    from src.analysis.report import load_report_spec
    kw = dict(setup=SPEC, report_spec=load_report_spec("exp001"), training_specs=TRAINING_SPECS)
    seq = sweep.run_sweep(_Cfg(), parallel=False, **kw)
    par = sweep.run_sweep(_Cfg(), parallel=True, **kw)
    assert seq == par                      # 行の順序・値まで完全一致（決定論）
    # 条件3 × 仕立て × (u=0:1rep + u=0.15:1rep) × 方式2（仕立ては setup.yaml の SPEC.trainings で総当たり）
    assert len(seq) == 3 * len(SPEC.trainings) * 2 * 2
