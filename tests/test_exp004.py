"""exp004（A・DES）: 9方式 × 2仕立て（棚・線 overhead／垣根 vsp）の設定ロードと実行配線の smoke テスト。

仕立て差は DES では行間・株間・反収・topology 由来。面(tendone/arbor)は研究目的で不要のため削除済み。
"""
from __future__ import annotations

from src.analysis.report import load_report_spec
from src.config import load_setup, load_training_specs
from src.experiment.runner import expand_by_training, run_experiment

_TRAININGS = {"overhead", "vsp"}


def test_exp004_config_loads():
    s = load_setup("exp004")
    assert len(s.methods) == 9
    assert set(s.trainings) == _TRAININGS
    t = load_training_specs("exp004")
    assert _TRAININGS <= set(t)
    r = load_report_spec("exp004")
    assert len(r.method_order) == 9 and _TRAININGS <= set(r.training_label)


def test_exp004_runs_subset():
    """1 仕立て × 3 条件 × 1 方式 を DES で回し、件数どおり結果が出る（配線確認）。"""
    s = load_setup("exp004")
    t = load_training_specs("exp004")
    conds = expand_by_training(s, t, ["overhead"])     # 3 条件 × 1 仕立て
    res = run_experiment(conds, ["fifo"], s, record_trace=False)
    assert len(res) == len(conds)                           # 条件 × 方式（1 方式）＝ 3


def test_exp004_trainings_differ_in_throughput():
    """DES でも仕立て差は出る: 棚(flat)と垣根(vsp)は行間・株間・反収・topology が違い、総箱数が異なる。"""
    s = load_setup("exp004")
    t = load_training_specs("exp004")
    flat = run_experiment(expand_by_training(s, t, ["overhead"]), ["fifo"], s, record_trace=False)
    vsp = run_experiment(expand_by_training(s, t, ["vsp"]), ["fifo"], s, record_trace=False)
    assert len(flat[0].crates) != len(vsp[0].crates)       # 仕立てで反収・幾何が違う → 箱数が違う
