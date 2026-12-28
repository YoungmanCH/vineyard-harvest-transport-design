"""cea10: 拠点を、収穫の進みに合わせて動かす。計画は CEA/experiments/projects/10-depot-relocation/plan.md。

本体は cea02・cea03・cea07・cea08 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea10_depot_relocation/）で、
区画が拠点の置き方を持つ。実行: uv run python run_cea10_depot_relocation.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea10_depot_relocation"

if __name__ == "__main__":
    main(EXP)
