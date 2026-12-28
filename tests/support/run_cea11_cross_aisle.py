"""cea11: 中間通路の上に拠点を置く。計画は CEA/experiments/projects/11-cross-aisle/plan.md。

本体は cea02・cea03・cea07・cea08・cea10 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea11_cross_aisle/）で、
区画が、横断用の通路と、拠点を置く線を持つ。実行: uv run python run_cea11_cross_aisle.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea11_cross_aisle"

if __name__ == "__main__":
    main(EXP)
