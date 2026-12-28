"""cea15 F29: 人 1 人の横も通れない幅のロボット（1.32 m）が、混雑の世界で詰まらない確かめ。小さい圃場 57 試行。

計画は CEA/experiments/projects/15-sim-fixes/F29-wide-robot-stuck.md（§3）。
実行（同時に回す本数は、環境変数 F29_WORKERS。既定は 6）:
  python run_cea29_wide.py none | robot | both     通れない所: なし | ロボットだけ | 人もロボットも。19 ずつ
書く物: results/cea29_wide/{none,robot,both}.csv。
"""
from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_cea25_f251 as f25
from run_cea24_f24 import METHODS12
from src.experiment.results import write_csv

OUT = Path(__file__).resolve().parent / "results" / "cea29_wide"
WORKERS = int(os.environ.get("F29_WORKERS", "6"))
WAYS = tuple((m, 1) for m in METHODS12) + tuple((c["method"], c.get("cap", 1)) for c in f25.CARRIERS)
KINDS = {"none": "", "robot": "robot", "both": "both"}


def jobs_of(name: str) -> list[f25.Job]:
    """拠点は隅に固定・手伝いなし・幅 1.32 m・混雑あり・種 1。"""
    jobs = [f25.Job(name, method=m, cap=cap, kind=KINDS[name], body="w132") for m, cap in WAYS]
    assert len(jobs) == len(set(jobs)) == 19
    return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in KINDS:
        raise SystemExit("usage: run_cea29_wide.py none | robot | both")
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(f25.try_job, jobs_of(name)))
    write_csv(OUT / f"{name}.csv", rows, list(max(rows, key=len)))
    good = [r for r in rows if not r["error"]]
    logging.info("%s: error=%d bad=%d hard=%d stalled=%d timeout=%d / %d", name, len(rows) - len(good),
                 sum(r["n_bad"] > 0 for r in good), sum(r["n_hard"] > 0 for r in good),
                 sum(r["stalled"] for r in good), sum(r["timeout"] for r in good), len(rows))


if __name__ == "__main__":
    main()
