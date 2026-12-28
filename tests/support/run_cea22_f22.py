"""cea15 F22: 終盤の手伝い（12）と追従（09）を、混雑の世界（15-4）で使う確かめ。67 試行。

計画は CEA/experiments/projects/15-sim-fixes/F22-help-follow-in-traffic.md（§3）。
実行（同時に回す本数は、環境変数 F22_WORKERS。既定は 3）:
  python run_cea22_f22.py same15 <15-4 の runs.csv>    一致: 混雑だけ 13
  python run_cea22_f22.py same12 <12 の runs.csv>      一致: 手伝いだけ 4
  python run_cea22_f22.py same09 <09 の runs.csv>      一致: 追従だけ 2
  python run_cea22_f22.py help                         手伝い × 混雑 22
  python run_cea22_f22.py follow                       追従 × 混雑 22
  python run_cea22_f22.py dt                           刻み 0.05 s の 4（0.5 s は help・follow の行）
  python run_cea22_f22.py trace                        刻みで外れた 3 条件の、動きの記録つき 6（計画 §3.3）
  python run_cea22_f22.py second                       手伝いと 2 台めが一緒に働く区画 L の 4（計画 §3.3）
書く物: results/cea22_f22/{same15,same12,same09,help,follow,dt}.csv。
"""
from __future__ import annotations

import dataclasses
import logging
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import run_cea15_traffic as rt
from run_cea12_help_harvest import HelpRun, level_setup
from run_cea15_second_traffic import GATE, KEY, Probe, same_trials, second_watched
from run_cea21_f21 import GROUND, GROUND_PAIRS, KEY21, _compare, _timed15
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import HelpReportSpec, KappaReportSpec, TrafficReportSpec
from src.domain import geometry
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import run_sweep
from src.experiment.records import write_records
from src.experiment.results import write_csv
from src.sim_rt import engine, helping, runner, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P
from tests.monitor15 import Monitor, rules_from

OUT = Path(__file__).resolve().parent / "results" / "cea22_f22"
EXP12, EXP09 = "cea12_help_harvest", "cea09_pair"
WORKERS = int(os.environ.get("F22_WORKERS", "3"))
CARS = ("w038", "w060", "w132")
ROWS = ("vsp_r20", "vsp_r25")
GATE_PAIRS = tuple((b, tr) for b in CARS for tr in ROWS)        # 6 組
F1, F2 = "follow_f1", "follow_f2"
FIELDS = ("S1", "M3")
# 見張りの試行: (畑, 機体, 仕立て, 配車)
HELP = tuple((f, b, tr, m) for f in FIELDS
             for m, pairs in ((GATE, GATE_PAIRS), (GROUND, GROUND_PAIRS)) for b, tr in pairs)
FOLLOW = tuple((f, b, tr, m) for f in FIELDS
               for m, pairs in ((F1, GATE_PAIRS), (F2, GROUND_PAIRS)) for b, tr in pairs)
DT = tuple(("S1", "w060", "vsp_r20", m) for m in (GATE, GROUND, F1, F2))
TRACE = tuple((*j, dt) for j in DT[:3] for dt in (0.5, 0.05))                    # 計画 §3.3
SECOND = tuple(("L", b, tr, GATE) for b in ("w038", "w060") for tr in ROWS)
KEY12 = ("help", "row_spacing") + KEY21
HARD = ("V1", "V1h", "V2a", "V2b", "V3", "V3in", "V6", "V7", "V8", "V10")   # 合否に使う見張り（計画 §3.1）
READ = ("V1b", "V4_ticks", "V4_longest_s", "V5_n", "V5_longest_s", "V9_max")           # 数えるだけ
EPS = 1e-9


# ===== 一致 =====
def _pick15(body: str, training: str, method: str, cond: str) -> rt.Trial:
    """15-4 の本番の試行から 1 本（箱 10 kg・反復 0。機体なしは積載 1）。"""
    got = [t for t in rt.all_trials(load_setup(rt.EXP), load_training_specs(rt.EXP))
           if (t.body, t.cond.training.name, t.method, t.cond.name) == (body, training, method, cond)
           and t.crate == "kg10" and t.rep == 0 and (body != "none" or t.kappa == 1)]
    assert len(got) == 1, (body, training, method, cond, len(got))
    return got[0]


def _report(rows: list[dict], name: str, n: int) -> None:
    assert len(rows) == n, (name, len(rows))
    write_csv(OUT / f"{name}.csv", rows, list(rows[0]))
    logging.info("%s: %d / %d", name, sum(r["n_diff"] == 0 for r in rows), n)


def same15(ref: Path) -> None:
    trials = [t for t in same_trials() if t.cond.name == "S1R2"]
    trials += [_pick15(b, tr, GROUND, "S1R2") for b, tr in GROUND_PAIRS]
    with ProcessPoolExecutor(WORKERS) as ex:
        got = list(ex.map(_timed15, trials))
    mine = OUT / "same15_runs.csv"
    write_records(mine, [g[0] for g in got], load_report(rt.EXP, TrafficReportSpec).columns.runs)
    _report(_compare(mine, ref, KEY, [g[1] for g in got]), "same15", 13)


def _only(s, cond: str, trainings: list[str], robots: list[int] | None, methods: list[str]):
    """設定 s を、区画 cond・仕立て・台数・配車・積載 1・反復 0 だけにした物（物理は変えない）。"""
    kappa = {"levels": [1]} if robots is None else {"levels": [1], "robots": robots}
    return s.model_copy(update={"conditions": [c for c in s.conditions if c.name == cond], "trainings": trainings,
                                "methods": methods, "kappa": s.kappa.model_copy(update=kappa),
                                "rt": s.rt.model_copy(update={"n_reps": 1})})


def same12(ref: Path) -> None:
    s = load_setup(EXP12)
    (on,) = [lv for lv in s.help_sweep.levels if lv.enabled]
    specs = load_training_specs(EXP12)
    t0 = time.perf_counter()
    runs = run_sweep(_only(level_setup(s, on), "S1", ["overhead", "vsp"], [2], [GATE, GROUND]), specs)
    sec = (time.perf_counter() - t0) / len(runs)
    mine = OUT / "same12_runs.csv"
    write_records(mine, [HelpRun(on.name, specs[r.cell.training].row_spacing, r) for r in runs],
                  load_report(EXP12, HelpReportSpec).columns.runs)
    _report(_compare(mine, ref, KEY12, [sec] * len(runs)), "same12", 4)


def same09(ref: Path) -> None:
    t0 = time.perf_counter()
    runs = run_sweep(_only(load_setup(EXP09), "S1R8", ["vsp"], None, [F1, F2]), load_training_specs(EXP09))
    sec = (time.perf_counter() - t0) / len(runs)
    mine = OUT / "same09_runs.csv"
    write_records(mine, runs, load_report(EXP09, KappaReportSpec).columns.runs)
    _report(_compare(mine, ref, KEY21, [sec] * len(runs)), "same09", 2)


# ===== 見張り =====
class BunchProbe:
    """房と質量の見張り（見るだけ）。外れは bad に足す: 総量が変わった・同じ房が 2 人の列にある・摘み終えた房がまた列に
    入った・手放した量が、畝 + 荷台 + 拠点と合わない。初めの 1 回（動く前）で、畑の総量を控える。"""

    def __init__(self, bad: list) -> None:
        self.bad = bad
        self.total: float | None = None
        self.tails: dict[int, tuple] = {}
        self.n_taken, self.free = -1, 0.0
        self.seqs: list | None = None
        self.ids: set[int] | None = None

    def _left(self, pid: int, p) -> float:
        """人 pid の列に残っている質量 [kg]（後ろからの和は、列が替わった時だけ作り直す）。"""
        got = self.tails.get(pid)
        if got is None or got[0] is not p.seq:
            acc = [0.0]
            for b in reversed(p.seq):
                acc.append(acc[-1] + b.mass)
            got = self.tails[pid] = (p.seq, acc[::-1])
        if p.i >= len(p.seq):
            return 0.0
        return (p.seq[p.i].mass if p.phase is P.MOVING else p.pick_left) + got[1][p.i + 1]

    def __call__(self, w, t: float) -> None:
        board = w.board
        open_units = [u for u, taken in zip(board.units, board.taken) if not taken]
        if len(open_units) != self.n_taken:
            self.n_taken = len(open_units)
            self.free = sum(b.mass for u in open_units for b in u.bunches)
        total = self.free + sum(self._left(i, p) + p.crate_kg + p.held_kg + p.carried_kg for i, p in enumerate(w.pickers))   # held_kg は cea15 F23（2 箱運び）
        if self.total is None:
            self.total = total
        if abs(total - self.total) > 1e-6:
            self.bad.append((t, None, f"総量が変わった {total}"))
        out = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(out - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            self.bad.append((t, None, f"手放した量と合わない {out}"))
        cur = [p.seq for p in w.pickers]
        if self.seqs is None or any(a is not b for a, b in zip(cur, self.seqs)):
            ids = [id(b) for p in w.pickers for b in p.seq[p.i:]]
            ids += [id(b) for u in open_units for b in u.bunches]
            if len(ids) != len(set(ids)):
                self.bad.append((t, None, "同じ房が 2 人の列にある"))
            if self.ids is not None and not set(ids) <= self.ids:
                self.bad.append((t, None, "摘み終えた房が、また列に入った"))
            self.ids, self.seqs = set(ids), cur


class NearCount:
    """追従の台が、相手から付く距離（pickup_radius。台の道のりで測る）の中へ、外から入った回数（前提の確かめ。計画 §3.1 の 3）。
    初めの tick は人も台も拠点にいるので、控えるだけで数えない。"""

    def __init__(self) -> None:
        self.near: dict[int, bool] = {}
        self.n = 0

    def __call__(self, w, t: float) -> None:
        for rid, r in enumerate(w.robots):
            if r.mate is None:
                continue
            d = geometry.field_distance(r.pos, w.pickers[r.mate].pos, w.field.H, w.vehicle_pitch)
            now = d <= w.pickup_radius + EPS
            self.n += now and not self.near.get(rid, True)
            self.near[rid] = now


class Trace:
    """動きの記録（見るだけ。計画 §3.3）。人・台の様子が変わった tick だけを控える。書く形: (時刻, "p" か "r", 番号, 様子, 位置, 値)。"""

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.old: dict[tuple, tuple] = {}

    def _put(self, t: float, key: tuple, state: tuple, pos: tuple, val: tuple) -> None:
        if self.old.get(key) != state:
            self.old[key] = state
            self.rows.append((round(t, 6), *key, state, pos, val))

    def __call__(self, w, t: float) -> None:
        tr = w.traffic
        for i, p in enumerate(w.pickers):
            self._put(t, ("p", i), (p.phase.name, p.i, len(p.seq), p.crates, i in tr.displaced), p.pos,
                      (p.crate_kg, p.pick_left, p.cur_wait_s))
        for i, r in enumerate(w.robots):
            book = tr.plan.get(i, {}).get("pick", {})
            kept = tuple(sorted((k, repr(v["keep"])) for k, v in book.items() if "keep" in v))
            self._put(t, ("r", i), (r.phase.name, r.serving, r.second, r.target.cid if r.target is not None else None,
                                    r.bin_count, tr.at.get(i), r.busy_s > EPS, kept), r.pos, (r.busy_s, r.goal))
        self._put(t, ("h", 0), (len(w.help_log),), (), tuple(w.help_log[-1:]))


def watch_trial(field: str, body: str, training: str, method: str) -> rt.Trial:
    """見張りの 1 本。15-4 の S1・M3（2 台）の試行から、手伝いは「手伝いあり・2 台めあり」、追従は「台数 = 人数・配車」を変える。
    区画 L は、F20 と同じ大きさ・人数・台数（計画 §3.3）。"""
    if method in (GATE, GROUND):
        t = _pick15(body, training, method, "M3R2" if field == "L" else f"{field}R2")
        if field == "L":
            t = dataclasses.replace(t, cond=Condition(name="L", scale="大・余裕", field=Field(W=150.0, H=200.0), N=12, R=12,
                                                      training=t.cond.training))
        pk, d = t.phys.picker, t.phys.dispatch
        phys = t.phys.model_copy(update={
            "picker": pk.model_copy(update={"help": pk.help.model_copy(update={"enabled": True})}),
            "dispatch": d.model_copy(update={"second_robot": True})})
        return dataclasses.replace(t, phys=phys)
    t = _pick15(body, training, GATE, f"{field}R2")
    cond = dataclasses.replace(t.cond, name=f"{field}R{t.cond.N}", R=t.cond.N)
    return dataclasses.replace(t, cond=cond, method=method)


def run_watch(field: str, body: str, training: str, method: str, dt: float = 0.5, trace: Trace | None = None) -> dict:
    tr = watch_trial(field, body, training, method)
    phys = tr.phys.model_copy(update={"rt": tr.phys.rt.model_copy(update={"dt": dt})})
    bad: list = []
    gate = method == GATE
    pol = second_watched(type(get_policy(GATE)))(bad) if gate else get_policy(method)
    t0 = time.perf_counter()
    w = runner.build_world(tr.cond, phys, u=tr.u, seed=tr.seed, harvest_mode=tr.mode)
    helping.check(w, phys, pol)
    traffic.check_policy(w, pol)
    mon, bunch, near = Monitor(rules_from(w, phys), dt=dt), BunchProbe(bad), NearCount()
    probes = [mon, bunch, near] + ([Probe(pol, bad)] if gate else []) + ([trace] if trace is not None else [])
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    mon(w, c.t)
    bunch(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time and not w.traffic.stalled:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        for probe in probes:
            probe(w, c.t)
    erec.finalize(w, c.t)
    mon.finish(w)
    m, seen = metrics(w, c, erec.events), mon.summary()
    if abs(w.delivered_kg - bunch.total) > 1e-6:
        bad.append((c.t, None, f"届いた量 {w.delivered_kg} が、畑の総量 {bunch.total} と違う"))
    return {"field": field, "body": body, "training": training, "method": method, "N": tr.cond.N, "R": tr.cond.R,
            "kappa": tr.kappa, "dt": dt, "stalled": int(w.traffic.stalled), "timeout": int(not engine.done(w)),
            "n_bad": len(bad), "bad_first": repr(bad[:3]),
            "n_hard": sum(int(seen[k]) for k in HARD), "total_kg": bunch.total, "n_near": near.n,
            **{f"mon_{k}": seen[k] for k in HARD + READ}, "mon_first": repr(seen["first"])[:2000],
            "wall_s": round(time.perf_counter() - t0, 1),
            **{f.name: getattr(m, f.name) for f in fields(Metrics)}}


def watch(name: str, jobs: tuple, dt: float = 0.5) -> None:
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_watch, *zip(*[(*j, dt) for j in jobs])))
    write_csv(OUT / f"{name}.csv", rows, list(rows[0]))
    logging.info("%s: bad=%d hard=%d stalled=%d / %d", name, sum(r["n_bad"] > 0 for r in rows),
                 sum(r["n_hard"] > 0 for r in rows), sum(r["stalled"] for r in rows), len(rows))


def run_trace(field: str, body: str, training: str, method: str, dt: float) -> dict:
    """動きの記録つきの 1 本。記録は trace_<配車>_<刻み>.pkl。"""
    rec = Trace()
    row = run_watch(field, body, training, method, dt, rec)
    (OUT / f"trace_{method}_{dt}.pkl").write_bytes(pickle.dumps(rec.rows))
    return row


def trace() -> None:
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_trace, *zip(*TRACE)))
    write_csv(OUT / "trace.csv", rows, list(rows[0]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    assert (len(HELP), len(FOLLOW), len(DT), len(TRACE), len(SECOND)) == (22, 22, 4, 6, 4)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    same = {"same15": same15, "same12": same12, "same09": same09}
    if mode in same and len(sys.argv) > 2:
        same[mode](Path(sys.argv[2]))
    elif mode == "help":
        watch("help", HELP)
    elif mode == "follow":
        watch("follow", FOLLOW)
    elif mode == "dt":
        watch("dt", DT, 0.05)
    elif mode == "trace":
        trace()
    elif mode == "second":
        watch("second", SECOND)
    else:
        raise SystemExit("usage: run_cea22_f22.py same15|same12|same09 <runs.csv> | help | follow | dt | trace | second")


if __name__ == "__main__":
    main()
