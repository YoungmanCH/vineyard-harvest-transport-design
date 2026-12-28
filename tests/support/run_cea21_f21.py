"""cea15 F21: 混雑の世界（15-4）・2 台め（F19・F20）と、通れない所（21）を一緒に使う確かめ。35 試行。

計画は CEA/experiments/projects/15-sim-fixes/F21-blocks-in-traffic.md（§3.3・§5）。
実行（同時に回すのは WORKERS 本まで。Mac が混む時は 1）:
  python run_cea21_f21.py same15 <15-4 の runs.csv>   一致: 15-4 の History-gate 16・置き運用 5（点なし。second_robot は書かない）
  python run_cea21_f21.py same21 <21 の結果のフォルダ> 一致: 21（混雑なし）5。フォルダは cea21_impassable と cea21_shut の親
  python run_cea21_f21.py watch                        見張り 7（1 ha・混雑あり × 点あり × 2 台めあり）
  python run_cea21_f21.py dt                           刻み 2（見張りの 2 本 × 0.05 s。0.5 s は watch の行）
  python run_cea21_f21.py one <watch|dt> <番号>        1 本だけ回して、秒を出す（回す前の時間の見積り）
書く物: results/cea21_f21/{same15,same21,watch,dt}.csv。どの行にも wall_s（その試行の実時間 [s]）を書く。
"""
from __future__ import annotations

import csv
import dataclasses
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import run_cea15_traffic as rt
from run_cea15_second_traffic import GATE, KEY, Probe, phys_of, same_trials, second_watched
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import KappaReportSpec, TrafficReportSpec
from src.domain import geometry
from src.domain.condition import BlocksSpec
from src.experiment.kappa_sweep import run_sweep
from src.experiment.records import write_records
from src.experiment.results import write_csv
from src.config.conditions import build_conditions
from src.sim_rt import engine, runner, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy

EXP = "cea21_f21"
OUT = Path(__file__).resolve().parent / "results" / EXP
WORKERS = 1
GROUND = "ground_oldest"
GROUND_PAIRS = (("w038", "vsp_r20"), ("w038", "vsp_r25"), ("w060", "vsp_r20"), ("w060", "vsp_r25"),
                ("w132", "vsp_r25"))                     # 置き運用の 5 組（15-4 の置き運用の機体と畝間）
KEY21 = ("cond", "training", "mode", "v", "u", "method", "kappa", "N", "R", "rep", "seed")
# 見張り 7 本: (機体, 仕立て, 区画の名前, 区画の元の実験)。区画は 21 の設定の物を、台 4 台にして使う
WATCH = (("w038", "vsp_r20", "M3r10s2", "cea21_impassable"),
         ("w060", "vsp_r20", "M3r10s2", "cea21_impassable"),
         ("w038", "vsp_r20", "M3b10s2", "cea21_impassable"),
         ("w060", "vsp_r20", "M3b10s2", "cea21_impassable"),
         ("w038", "vsp_r20", "M3h50", "cea21_shut"),
         ("w060", "vsp_r20", "M3h50", "cea21_shut"),
         ("w038", "overhead", "M3r10s2", "cea21_impassable"))
DT = ((0, 0.05), (1, 0.05))                              # 見張りの 0 番・1 番（垣根・ロボットだけ・0.38 m・0.60 m）を 0.05 s で
ROBOTS = 4
STILL_S = 600.0                                          # 動かない台（数えるだけ。合否に使わない）


# ===== 一致: 15-4 =====
def ground_trials() -> list[rt.Trial]:
    """15-4 の本番の試行から、置き運用・箱 10 kg・区画 M3R4・反復 0 の 5 組。"""
    s = load_setup(rt.EXP)
    out = [t for t in rt.all_trials(s, load_training_specs(rt.EXP))
           if t.method == GROUND and t.crate == "kg10" and t.cond.name == "M3R4" and t.rep == 0
           and (t.body, t.cond.training.name) in GROUND_PAIRS]
    assert len(out) == 5, len(out)
    return out


def _timed15(t: rt.Trial) -> tuple[rt.TrafficRun, float]:
    t0 = time.perf_counter()
    run = rt.run_trial(t)
    return run, time.perf_counter() - t0


def same15(ref_path: Path) -> None:
    trials = same_trials() + ground_trials()
    with ProcessPoolExecutor(WORKERS) as ex:
        got = list(ex.map(_timed15, trials))
    runs, secs = [g[0] for g in got], [g[1] for g in got]
    report = load_report(rt.EXP, TrafficReportSpec)
    write_records(OUT / "same15_runs.csv", runs, report.columns.runs)
    rows = _compare(OUT / "same15_runs.csv", ref_path, KEY, secs)
    write_csv(OUT / "same15.csv", rows, list(rows[0]))
    logging.info("same15: %d / %d", sum(r["n_diff"] == 0 for r in rows), len(rows))


def _compare(mine_path: Path, ref_path: Path, key: tuple[str, ...], secs: list[float]) -> list[dict]:
    """mine の行ごとに、ref の同じ鍵の行と、鍵でない全部の列を、文字列のまま比べる。"""
    with open(mine_path, encoding="utf-8") as fh:
        mine = list(csv.DictReader(fh))
    with open(ref_path, encoding="utf-8") as fh:
        ref = {tuple(r[k] for k in key): r for r in csv.DictReader(fh)}
    rows = []
    for r, s in zip(mine, secs):
        o = ref[tuple(r[k] for k in key)]
        diff = [k for k in o if k not in key and o[k] != r.get(k)]
        rows.append({**{k: r[k] for k in key}, "n_cols": len(o) - len(key), "n_diff": len(diff),
                     "diff": " ".join(diff), "wall_s": round(s, 1)})
    return rows


# ===== 一致: 21（混雑なし）=====
SAME21 = (("cea21_impassable", "vsp", ("M3r10s2", "M3b10s2", "M3u10s2")),
          ("cea21_impassable", "overhead", ("M3r10s2",)),
          ("cea21_shut", "vsp", ("M3h50",)))


def _sweep21(exp: str, training: str, names: tuple[str, ...]) -> tuple[list, float]:
    """21 の設定 exp を、区画 names・仕立て training・反復 0 だけにして回す（物理・方式・積載・台数は 21 のまま）。"""
    s = load_setup(exp)
    sub = s.model_copy(update={"conditions": [c for c in s.conditions if c.name in names],
                               "trainings": [training],
                               "rt": s.rt.model_copy(update={"n_reps": 1})})
    t0 = time.perf_counter()
    runs = run_sweep(sub, load_training_specs(exp))
    return runs, time.perf_counter() - t0


def same21(ref_dir: Path) -> None:
    rows: list[dict] = []
    for exp, training, names in SAME21:
        runs, sec = _sweep21(exp, training, names)
        assert len(runs) == len(names), (exp, len(runs))
        report = load_report(exp, KappaReportSpec)
        mine = OUT / f"same21_{exp}_{training}.csv"
        write_records(mine, runs, report.columns.runs)
        rows += _compare(mine, ref_dir / exp / "runs.csv", KEY21, [sec / len(runs)] * len(runs))
    write_csv(OUT / "same21.csv", rows, list(rows[0]))
    logging.info("same21: %d / %d", sum(r["n_diff"] == 0 for r in rows), len(rows))


# ===== 見張り =====
class BlockProbe:
    """F21 の毎 tick の見張り（見るだけ）。外れは bad に足す: 台が、台の届かない所（入れない区間の中）にいる・台が、
    前の tick の位置から今の位置へ、台の点を越えた・人が、人の点を越えた。数える物: 同じ所に STILL_S 以上いた台の回数。"""

    def __init__(self, bad: list) -> None:
        self.bad = bad
        self.prev_r: dict[int, tuple] = {}
        self.prev_p: dict[int, tuple] = {}
        self.still: dict[int, tuple] = {}
        self.n_still = 0

    def __call__(self, w, t: float) -> None:
        H, vp, lp = w.field.H, w.vehicle_pitch, w.lane_pitch
        for rid, r in enumerate(w.robots):
            q = r.pos
            if 0.0 < q[1] < H and not geometry.reachable(q, H, vp):
                self.bad.append((t, rid, "台が届かない所にいる"))
            a = self.prev_r.get(rid)
            if a is not None and abs(a[0] - q[0]) <= 1e-9 and 0.0 < min(a[1], q[1]) and max(a[1], q[1]) < H \
                    and geometry._cut(q[0], a[1], q[1], vp):
                self.bad.append((t, rid, "台が点を越えた"))
            self.prev_r[rid] = q
            s = self.still.get(rid)
            if s is None or geometry.distance(s[0], q) > 1e-6:
                self.still[rid] = (q, t, False)
            elif not s[2] and t - s[1] >= STILL_S:
                self.n_still += 1
                self.still[rid] = (s[0], s[1], True)
        for pid, p in enumerate(w.pickers):
            q = p.pos
            a = self.prev_p.get(pid)
            if a is not None and abs(a[0] - q[0]) <= 1e-9 and 0.0 < min(a[1], q[1]) and max(a[1], q[1]) < H \
                    and geometry._cut(q[0], a[1], q[1], lp):
                self.bad.append((t, pid, "人が点を越えた"))
            self.prev_p[pid] = q


def watch_cond(training: str, name: str, exp: str):
    """21 の設定 exp の区画 name を、仕立て training（15-4 の垣根 2.0 m か、21 の棚）で組み、台を ROBOTS 台にする。"""
    s = load_setup(exp)
    specs = {**load_training_specs(rt.EXP), **load_training_specs(exp)}
    sub = s.model_copy(update={"conditions": [c for c in s.conditions if c.name == name]})
    (cond,) = build_conditions(sub, specs, training).values()
    assert cond.blocks is not None
    return dataclasses.replace(cond, R=ROBOTS)


def run_watch(i: int, dt: float = 0.5) -> dict:
    body, training, name, exp = WATCH[i]
    phys = phys_of(body, dt)
    cond = watch_cond(training, name, exp)
    bad: list = []
    pol = second_watched(type(get_policy(GATE)))(bad)
    t0 = time.perf_counter()
    w = runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")
    runner.check_blocks(cond, w, phys, pol)
    traffic.check_policy(w, pol)
    probe, bprobe = Probe(pol, bad), BlockProbe(bad)
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time and not w.traffic.stalled:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        probe(w, c.t)
        bprobe(w, c.t)
    erec.finalize(w, c.t)
    m = metrics(w, c, erec.events)
    return {"i": i, "body": body, "training": training, "cond": name, "dt": dt,
            "stalled": int(w.traffic.stalled), "n_bad": len(bad), "bad_first": repr(bad[:3]),
            "n_still": bprobe.n_still, "alone_by_swap": pol.alone_by_swap,          # F20 §12.10: 取り替えの 1 tick（外れでない）
            "wall_s": round(time.perf_counter() - t0, 1),
            **{f.name: getattr(m, f.name) for f in fields(Metrics)}}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "same15" and len(sys.argv) > 2:
        same15(Path(sys.argv[2]))
        return
    if mode == "same21" and len(sys.argv) > 2:
        same21(Path(sys.argv[2]))
        return
    if mode == "one" and len(sys.argv) > 3:
        i, dt = (int(sys.argv[3]), 0.5) if sys.argv[2] == "watch" else DT[int(sys.argv[3])]
        row = run_watch(i, dt)
        logging.info("one %s %s: wall_s=%s stalled=%s n_bad=%s n_second=%s", sys.argv[2], sys.argv[3],
                     row["wall_s"], row["stalled"], row["n_bad"], row["n_second"])
        return
    if mode == "watch":
        jobs = [(i, 0.5) for i in range(len(WATCH))]
    elif mode == "dt":
        jobs = list(DT)
    else:
        raise SystemExit("usage: run_cea21_f21.py same15 <runs.csv> | same21 <dir> | watch | dt | one <watch|dt> <i>")
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_watch, *zip(*jobs)))
    write_csv(OUT / f"{mode}.csv", rows, list(rows[0]))
    logging.info("wrote %s (%d rows). n_bad: %s n_second: %s", OUT / f"{mode}.csv", len(rows),
                 [r["n_bad"] for r in rows], [r["n_second"] for r in rows])


if __name__ == "__main__":
    main()
