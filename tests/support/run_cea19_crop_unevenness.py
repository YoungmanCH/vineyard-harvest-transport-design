"""cea19: 収量のむら（被害で房を失う）と、熟し方で収穫を何回かに分ける。計画は CEA/experiments/projects/19-crop-unevenness/plan.md。

本体は cea02・cea03・cea07・cea08・cea10 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea19_crop_unevenness/）で、
区画が、その年の実の付き方を持つ。実行: uv run python run_cea19_crop_unevenness.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea19_crop_unevenness"

if __name__ == "__main__":
    main(EXP)
