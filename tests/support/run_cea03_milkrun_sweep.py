"""cea03: 積載 κ × 台数 R の掃引。計画は CEA/experiments/projects/03-milkrun-sweep/plan.md。

本体は cea02 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea03_milkrun_sweep/）だけで、
kappa.robots が台数の軸になる。実行: uv run python run_cea03_milkrun_sweep.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea03_milkrun_sweep"

if __name__ == "__main__":
    main(EXP)
