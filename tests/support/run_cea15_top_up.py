"""cea15 F17（15-8）: 最後の房の残りを満杯の箱に載せる直しの確かめ。12 と 02 の History-gate の 156 試行を回す。

計画は CEA/experiments/projects/15-sim-fixes/F17-top-up-last-bunch.md。
実行: uv run python run_cea15_top_up.py before   （直す前。芯は土台のまま）
      uv run python run_cea15_top_up.py after    （直した後。before の結果と比べる）
試行の組と 1 試行の回し方は、15-7 の run_cea15_last_crate（JOBS・run_one）と同じ。設定も同じ。
書く物: results/cea15_top_up/runs_before.csv・runs_after.csv（各 156 行）と compare.csv（同じ行との差）。
"""
from __future__ import annotations

import csv
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

from run_cea15_last_crate import JOBS, KEY, run_one
from src.experiment.results import write_csv
from src.sim_rt.metrics import Metrics

EXP = "cea15_top_up"
OUT = Path(__file__).resolve().parent / "results" / EXP
SHOW = ("total_crates", "delivered_kg", "wait_end_s", "n_wait_end", "makespan_s")   # 前と後を並べて書く列


def read_rows(path: Path) -> dict[tuple, dict]:
    with open(path, encoding="utf-8") as fh:
        return {tuple(r[k] for k in KEY): r for r in csv.DictReader(fh)}


def compare(rows: list[dict], old: dict[tuple, dict]) -> list[dict]:
    """試行ごとに、直す前の同じ行と比べる。same は、指標の列が全部同じか。

    待ち（wait_s）は、ロボットに渡した箱と、自分で運んだ箱の待ちの合計。
    """
    out = []
    for r in rows:
        o = old[tuple(str(r[k]) for k in KEY)]
        diff = [f.name for f in fields(Metrics) if float(o[f.name]) != float(r[f.name])]
        row = {**{k: r[k] for k in KEY}, "same": int(not diff), "n_diff": len(diff),
               "wait_s_before": float(o["wait_robot_s"]) + float(o["wait_self_s"]),
               "wait_s": r["wait_robot_s"] + r["wait_self_s"]}
        for k in SHOW:
            row[f"{k}_before"], row[k] = o[k], r[k]
        out.append(row)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("before", "after"):
        raise SystemExit("usage: run_cea15_top_up.py before|after")
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(run_one, *zip(*JOBS)))
    write_csv(OUT / f"runs_{mode}.csv", rows, list(rows[0]))
    logging.info("wrote %s (%d rows)", OUT / f"runs_{mode}.csv", len(rows))
    if mode == "after":
        cmp = compare(rows, read_rows(OUT / "runs_before.csv"))
        write_csv(OUT / "compare.csv", cmp, list(cmp[0]))
        logging.info("same: %d / %d", sum(c["same"] for c in cmp), len(cmp))


if __name__ == "__main__":
    main()
