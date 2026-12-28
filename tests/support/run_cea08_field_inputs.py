"""cea08: 圃場の条件（反収）を振る。計画は CEA/experiments/projects/08-field-inputs/plan.md。

本体は cea02・cea03・cea07 と同じ（run_cea02_milkrun.main）。違うのは設定（params/cea08_field_inputs/）だけで、
反収の水準ごとに仕立ての設定を 1 つずつ持つ。実行: uv run python run_cea08_field_inputs.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXP = "cea08_field_inputs"

if __name__ == "__main__":
    main(EXP)
