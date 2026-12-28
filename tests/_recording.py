"""record-once（設計 projects/exp006/04）テスト共通の小型セットアップ。

C4 を縮小（30×20・2人・1台）・overhead 1 仕立て・2 方式＝sim が数秒で完走する（test_rt_detail と同じ流儀）。
detail spec は C4×overhead×全方式に絞る（rspec の他部分は exp004 実物＝カタログ整合はそのまま検証される）。
"""
from __future__ import annotations

from src.analysis.report import DetailSpec, load_report_spec
from src.config import load_setup, load_training_specs
from src.experiment.runner import expand_by_training


def small_setup(methods: tuple[str, ...] = ("fifo", "predictive")):
    """(setup, training_specs, conds, rspec) の小型一式を返す（C4 縮小・overhead・指定方式）。"""
    base = load_setup("exp004")
    c4 = next(c for c in base.conditions if c.name == "C4").model_copy(
        update={"width": 30.0, "length": 20.0, "pickers": 2, "robots": 1})
    setup = base.model_copy(update={"methods": list(methods), "conditions": [c4],
                                    "trainings": ["overhead"]})
    tspecs = load_training_specs("exp004")
    conds = expand_by_training(setup, tspecs, setup.trainings)
    rspec = load_report_spec("exp004").model_copy(update={
        "detail": DetailSpec(dist_conds=["C4"], dist_trainings=["overhead"], spatial_methods="all")})
    return setup, tspecs, conds, rspec
