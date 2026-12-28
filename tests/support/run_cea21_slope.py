"""cea21: 傾斜そのもの（ロボットの積載を減らす・人の歩く速さを下げる）。計画は CEA/experiments/projects/21-slope-impassable/plan.md。

本体は cea13 と同じ（run_cea13_worker_inputs.main）。違うのは設定（params/cea21_slope/）だけ。シミュレーターは変えない。
実行: uv run python run_cea21_slope.py
"""
from __future__ import annotations

from run_cea13_worker_inputs import main

EXP = "cea21_slope"

if __name__ == "__main__":
    main(EXP)
