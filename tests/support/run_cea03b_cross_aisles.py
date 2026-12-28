"""cea03b: 畝を途中で区切る横断用の通路。計画は CEA/experiments/projects/03b-cross-aisles/plan.md。

本体は cea02・cea03 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea03b_cross_aisles/）だけで、
conditions の aisle_spacing・aisle_width が通路を置く。実行: uv run python run_cea03b_cross_aisles.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea03b_cross_aisles"

if __name__ == "__main__":
    main(EXP)
