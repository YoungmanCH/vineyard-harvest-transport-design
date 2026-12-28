"""cea15 F19（15-9）: 最後の端数の箱に 2 台めを先に出す直しの確かめ。12 と 02 の History-gate の 156 試行を回す。

計画は CEA/experiments/projects/15-sim-fixes/F19-second-robot.md。
実行: python run_cea15_second_robot.py before   （直す前。芯は土台のまま。2 台めの設定を書かない）
      python run_cea15_second_robot.py after    （直した後。dispatch.second_robot を真にする。before の結果と比べる）
      python run_cea15_second_robot.py dt [区画] [刻み]   （刻みの確かめ。6 組 × 刻み 0.5 s・0.05 s。second_robot は真。
                                                       毎 tick の見張りを付ける。区画・刻みを書けば、その分だけ回して dt.csv に足す）
試行の組と設定は、15-7 の run_cea15_last_crate（JOBS・KEY）と同じ。1 試行の回し方も同じで、2 台めと刻みだけを差し替える。
書く物: results/cea15_second_robot/runs_before.csv・runs_after.csv（各 156 行）・compare.csv（同じ行との差）・dt.csv（12 行。
見張りの外れの数 n_bad と、初めの 3 件 bad_first の列を足す）。
同時に回すのは 3 本まで。
"""
from __future__ import annotations

import csv
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import run_cea15_order
from run_cea12_help_harvest import level_setup
from run_cea15_last_crate import GATE, JOBS, KEY
from src.config.loader import load_setup, load_training_specs
from src.experiment.kappa_sweep import grid_setup, tree_setup
from src.experiment.results import write_csv
from src.experiment.runner import expand_by_training
from src.sim_rt import engine, helping, predict
from src.sim_rt.clock import Clock
from src.sim_rt.depot import check_policy as check_depot_policy
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.runner import build_world
from src.sim_rt.state import R

EXP = "cea15_second_robot"
OUT = Path(__file__).resolve().parent / "results" / EXP
SHOW = ("total_crates", "delivered_kg", "wait_end_s", "n_wait_end", "makespan_s", "robot_travel_empty_m")
NEW = ("n_second", "robot_wait_second_s")              # 直す前の結果には無い列
WORKERS = 3
DT_JOBS = [("02", "L", tr, k, 0, False, 0) for tr in ("overhead", "vsp") for k in (1, 10)] \
    + [("12", "S1", "overhead", 1, 2, on, 0) for on in (False, True)]


def watched(base: type) -> type:
    """毎 tick の見張り（要件 (10)）を付けた配車の型。配車の前に見込みを取り、配車の後に、2 台めを出した相手と、
    1 人に向かう台の数を見る。見るだけで、動きは変えない（外れは bad に足す）。
    型の名前は、元の配車と同じにする（helping.check は、手伝いありで使える配車を型の名前で見る。見張りは元の配車
    として通す。2026-12-24、12 の S1 の刻みが "Watched" の名前で止まったため）。"""

    class Watched(base):
        def __init__(self, bad: list) -> None:
            super().__init__()
            self.bad = bad

        def dispatch(self, w, phys, t):
            fc = {i: predict.forecast(w, phys, i, self._rate(w, phys, i), True) for i in range(len(w.pickers))}
            before = [(r.n_second, r.serving if r.phase is R.TO_PICKUP else None) for r in w.robots]
            super().dispatch(w, phys, t)
            for rid, r in enumerate(w.robots):
                if r.n_second != before[rid][0]:
                    firsts = [b for b, (_, s) in enumerate(before) if s == r.serving and b != rid]
                    if fc[r.serving].after is None or not firsts:
                        self.bad.append((t, rid, "2 台めを出す相手ではない"))
            for i in range(len(w.pickers)):
                n = sum(1 for r in w.robots if r.phase is R.TO_PICKUP and r.serving == i)
                if n > 2:
                    self.bad.append((t, i, f"{n} 台が向かう"))
                if any(r.second and r.serving == i for r in w.robots) and n < 2:
                    if not any(r.phase is R.TO_PICKUP and r.serving == i and not r.second for r in w.robots):
                        self.bad.append((t, i, "2 台めだけが向かう"))

    Watched.__name__ = Watched.__qualname__ = base.__name__
    return Watched


def run_one(exp: str, cond_name: str, training: str, kappa: int, robots: int, on: bool, seed: int,
            second: bool = False, dt: float = 0.5, watch: bool = False) -> dict:
    """run_cea15_last_crate.run_one と同じ作り方で 1 試行を回す。second が真なら dispatch.second_robot を真に、
    dt が 0.5 でなければ刻みを差し替える（どちらも、物理を組んだ後に写しを作って替える）。
    watch が真なら、配車に毎 tick の見張りを付け、外れの数（n_bad）と初めの 3 件（bad_first）を行に足す。"""
    if exp == "12":
        setup = load_setup("cea12_help_harvest")
        s_lv = level_setup(setup, next(x for x in setup.help_sweep.levels if x.enabled == on))
        grid = grid_setup(s_lv)
        conds = expand_by_training(grid, load_training_specs("cea12_help_harvest"), s_lv.trainings)
        cond = next(c for c in conds if c.name == f"{cond_name}R{robots}" and c.training.name == training)
    else:
        s_lv = run_cea15_order.setup_for("cea02_milkrun", "fifo")
        grid = grid_setup(s_lv)
        conds = expand_by_training(grid, load_training_specs("cea02_milkrun"), s_lv.trainings)
        cond = next(c for c in conds if c.name == cond_name and c.training.name == training)
    u = s_lv.u_levels[0]
    phys = tree_setup(grid, "adjacent", s_lv.robot_speed_levels[0], u, kappa)
    if second:
        phys = phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True})})
    if dt != 0.5:
        phys = phys.model_copy(update={"rt": phys.rt.model_copy(update={"dt": dt})})
    bad: list = []
    pol = watched(type(get_policy(GATE)))(bad) if watch else get_policy(GATE)
    w = build_world(cond, phys, u=u, seed=seed, harvest_mode="adjacent", grouped=getattr(pol, "grouped", False))
    check_depot_policy(w, pol)
    helping.check(w, phys, pol)
    clock, erec = Clock(dt=phys.rt.dt), CrateEventRecorder()
    erec.capture(w, clock.t)
    while not engine.done(w) and clock.t < phys.rt.max_time:
        engine.step(w, phys, pol, clock.t, clock.dt)
        clock.tick()
        erec.capture(w, clock.t)
    erec.finalize(w, clock.t)
    m = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    return {"exp": exp, "help": "on" if on else "off", "cond": cond_name, "training": training, "kappa": kappa,
            "R": cond.R, "seed": seed, "dt": dt, **{f.name: getattr(m, f.name) for f in fields(Metrics)},
            **({"n_bad": len(bad), "bad_first": repr(bad[:3])} if watch else {})}


def read_rows(path: Path) -> dict[tuple, dict]:
    with open(path, encoding="utf-8") as fh:
        return {tuple(r[k] for k in KEY): r for r in csv.DictReader(fh)}


def compare(rows: list[dict], old: dict[tuple, dict]) -> list[dict]:
    """試行ごとに、直す前の同じ行と比べる。same は、直す前の結果にある指標の列が、全部同じか（NEW の 2 列は見ない）。

    待ち（wait_s）は、ロボットに渡した箱と、自分で運んだ箱の待ちの合計。
    """
    out = []
    for r in rows:
        o = old[tuple(str(r[k]) for k in KEY)]
        names = [f.name for f in fields(Metrics) if f.name in o]
        diff = [k for k in names if float(o[k]) != float(r[k])]
        row = {**{k: r[k] for k in KEY}, "same": int(not diff), "n_diff": len(diff),
               "wait_s_before": float(o["wait_robot_s"]) + float(o["wait_self_s"]),
               "wait_s": r["wait_robot_s"] + r["wait_self_s"]}
        for k in SHOW:
            row[f"{k}_before"], row[k] = o[k], r[k]
        for k in NEW:
            row[k] = r[k]
        out.append(row)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("before", "after", "dt"):
        raise SystemExit("usage: run_cea15_second_robot.py before|after|dt [区画] [刻み]")
    if mode == "dt":
        cond = sys.argv[2] if len(sys.argv) > 2 else None
        step = float(sys.argv[3]) if len(sys.argv) > 3 else None
        jobs = [(*j, True, dt, True) for j in DT_JOBS for dt in (0.5, 0.05)
                if (cond is None or j[1] == cond) and (step is None or dt == step)]
    else:
        jobs = [(*j, mode == "after", 0.5) for j in JOBS]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_one, *zip(*jobs)))
    name = "dt.csv" if mode == "dt" else f"runs_{mode}.csv"
    if mode == "dt" and (OUT / name).exists():          # 分けて回した分を、同じ組・同じ刻みの行を替えて足す
        mine = {(*(str(r[k]) for k in KEY), str(r["dt"])) for r in rows}
        with open(OUT / name, encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if (*(r[k] for k in KEY), r["dt"]) not in mine] + rows
    write_csv(OUT / name, rows, list(rows[-1]))
    logging.info("wrote %s (%d rows)", OUT / name, len(rows))
    if mode == "after":
        cmp = compare(rows, read_rows(OUT / "runs_before.csv"))
        write_csv(OUT / "compare.csv", cmp, list(cmp[0]))
        logging.info("same: %d / %d", sum(c["same"] for c in cmp), len(cmp))


if __name__ == "__main__":
    main()
