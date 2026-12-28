"""cea21: 通れない所（ロボットだけ通れない・人もロボットも通れない）。計画は CEA/experiments/projects/21-slope-impassable/plan.md。

本体は cea02・cea03・cea07・cea08・cea10・cea19 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea21_impassable/）で、
区画が、通れない所を持つ。実行: uv run python run_cea21_impassable.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea21_impassable"

if __name__ == "__main__":
    main(EXP)
