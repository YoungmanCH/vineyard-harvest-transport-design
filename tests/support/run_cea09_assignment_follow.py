"""cea09: ロボットの担当の決め方（共有・区域固定・追従）。計画は CEA/experiments/projects/09-assignment-follow/plan.md。

本体は cea02・cea03 と同じ（run_cea02_milkrun.main）。設定が 2 つある。区域固定を 2・3 台で回す cea09_zone と、
台数 = 人数で共有・区域固定・追従 F1・F2 を回す cea09_pair。続けて回し、results/cea09_zone/ と results/cea09_pair/ に書く。
実行: uv run python run_cea09_assignment_follow.py
"""
from __future__ import annotations

from run_cea02_milkrun import main

EXPS = ("cea09_zone", "cea09_pair")

if __name__ == "__main__":
    for exp in EXPS:
        main(exp)
