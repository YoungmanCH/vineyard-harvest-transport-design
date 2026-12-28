"""cea02 の回帰 golden を作る（02 の sim の変更を入れる**前**に、01 の土台 fix/cea01-base で 1 回だけ実行し、JSON をコミットする）。

小さな条件 × 仕立て 2 × 割当 2 × 方式 4 を u=0 で回し、Metrics 全列を tests/data/cea02_golden.json に保存する。
test_cea02_milkrun.test_kappa1_matches_golden がこれと厳密一致（==）を要求する＝byte 一致の番人。
実行: uv run python -m tests.make_cea02_golden（tests はパッケージ＝src を解決できる）
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from src.config import load_setup, load_training_specs
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.sim_rt.policy import get_policy
from src.sim_rt.runner import run_condition

OUT = Path(__file__).resolve().parent / "data" / "cea02_golden.json"
EXP = "exp008"                                  # 物理は会議版（bin_capacity 既定 1）
METHODS = ["fifo", "nearest_neighbor", "predictive_adaptive", "predictive_adaptive_reject"]
MODES = ["zone", "adjacent"]
FIELD = Field(W=30.0, H=40.0)                   # 小さな圃場（数秒で回る）
N, R = 2, 1


def golden_cases() -> list[tuple[str, str, str]]:
    return [(tr, mode, m) for tr in ("overhead", "vsp") for mode in MODES for m in METHODS]


def run_case(training: str, mode: str, method: str) -> dict[str, float]:
    phys = load_setup(EXP)
    tr = load_training_specs(EXP)[training]
    cond = Condition(name="G", scale="golden", field=FIELD, N=N, R=R, training=tr)
    m = run_condition(cond, phys, get_policy(method), phys.rt.dt, phys.rt.max_time, u=0.0, seed=0,
                      harvest_mode=mode)
    return asdict(m)


def main() -> None:
    golden = {f"{tr}/{mode}/{m}": run_case(tr, mode, m) for tr, mode, m in golden_cases()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT} ({len(golden)} cases)")


if __name__ == "__main__":
    main()
