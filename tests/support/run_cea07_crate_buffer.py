"""cea07: 置き運用（満杯の箱を畝に置き、予備の空箱で収穫を続ける）。計画は CEA/experiments/projects/07-crate-buffer/plan.md。

本体は cea02・cea03 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea07_crate_buffer/）だけで、
方式が置き運用（ground_oldest）になる。実行: uv run python run_cea07_crate_buffer.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea07_crate_buffer"

if __name__ == "__main__":
    main(EXP)
