"""cea21: ロボットが入れない区間を、手で置いた点で作る（垣根だけ）。計画は CEA/experiments/projects/21-slope-impassable/plan.md。

本体は run_cea21_impassable と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea21_shut/）で、区画が、手で置いた
「ロボットだけ通れない所」2 つ（同じ畝間）を持つ。実行: uv run python run_cea21_shut.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea21_shut"

if __name__ == "__main__":
    main(EXP)
