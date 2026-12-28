"""cea15 F20: 混雑ありの世界の 2 台め（その人の通路の入口で待つ）の確かめ。34 試行。

計画は CEA/experiments/projects/15-sim-fixes/F20-second-robot-traffic.md。
実行: python run_cea15_second_traffic.py same <15-4 の runs.csv>   （書かなければ変わらない 16。second_robot は書かない）
      python run_cea15_second_traffic.py watch                      （毎 tick の見張り 12。second_robot は真）
      python run_cea15_second_traffic.py dt                         （刻み 6。second_robot は真）
書く物: results/cea15_second_traffic/same.csv（16 行と、比べた列の数・違った列）・watch.csv（12 行）・dt.csv（6 行）。
同時に回すのは 3 本まで。
"""
from __future__ import annotations

import csv
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import run_cea15_traffic as rt
from run_cea15_second_robot import watched
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import TrafficBlock, TrafficReportSpec
from src.domain import geometry
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.experiment.records import write_records
from src.experiment.results import write_csv
from src.sim_rt import engine, runner, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R

EXP = "cea15_second_traffic"
OUT = Path(__file__).resolve().parent / "results" / EXP
GATE = "predictive_adaptive_reject"
BODIES = ("none", "w038", "w060", "w132")
CARS = BODIES[1:]                                       # 混雑の世界の機体
SAME_CONDS = ("S1R2", "M3R4")
TRAININGS = ("vsp_r20", "vsp_r25")                      # 畝間 2.0・2.5 m
KEY = ("body", "crate", "cond", "training", "mode", "v", "u", "method", "kappa", "N", "R", "rep", "seed")
WORKERS = 3


def same_trials() -> list[rt.Trial]:
    """15-4 の本番の試行から、History-gate・箱 10 kg・区画 S1R2 と M3R4・反復 0 を選ぶ（機体なしは積載 1）。16 本。"""
    s = load_setup(rt.EXP)
    out = [t for t in rt.all_trials(s, load_training_specs(rt.EXP))
           if t.body in BODIES and t.crate == "kg10" and t.method == GATE and t.cond.name in SAME_CONDS
           and t.rep == 0 and (t.body != "none" or t.kappa == 1)]
    assert len(out) == 16, len(out)
    return out


def phys_of(body: str, dt: float = 0.5):
    """15-4 の機体 body・箱 10 kg のかたまりの物理に、second_robot を真にし、刻みを dt にした物。"""
    s = load_setup(rt.EXP)
    block = TrafficBlock(body=body, crate="kg10", trainings=s.trainings, methods=s.methods)
    t = rt.block_setup(s, block)
    (kappa,) = t.kappa.levels
    phys = tree_setup(t, "adjacent", t.base_speed, 0.1, kappa)
    return phys.model_copy(update={"dispatch": phys.dispatch.model_copy(update={"second_robot": True}),
                                   "rt": phys.rt.model_copy(update={"dt": dt})})


def _roles(w, idle=frozenset()) -> dict[int, tuple[int, bool]]:
    """人へ向かう台 → (相手, 2 台めの役か)。idle の台は、相手のいない台として外す。"""
    return {rid: (r.serving, r.second) for rid, r in enumerate(w.robots)
            if r.phase is R.TO_PICKUP and r.serving is not None and rid not in idle}


def second_watched(base: type) -> type:
    """F19 の見張り（watched）に、配車の後の役を控える所と、混雑の本体の取り替え（hand_over）の見張りを足した型
    （見るだけ。計画 §12.5・§12.10）。取り替えで 1 台めが替わり、2 台めだけが残った 1 tick は、要件 4 の動きなので、
    外れでなく alone_by_swap に数え、次の配車で 1 台めになるかを見る。"""

    class W(watched(base)):
        def __init__(self, bad: list) -> None:
            super().__init__(bad)
            self.alone_by_swap = 0
            self.left: set[int] = set()                    # 前の配車で、2 台めだけが残った人

        def dispatch(self, w, phys, t):
            seen: list[tuple[dict, dict]] = []              # 取り替えの直前の (台 → (相手, 役))・取り替え (台 → 新しい相手)
            real = traffic.hand_over

            def spy(w_, capacity, stop, idle=frozenset()):
                roles = _roles(w_, idle)
                swaps = real(w_, capacity, stop, idle)
                seen.append((roles, dict(swaps)))
                return swaps

            n0 = len(self.bad)
            traffic.hand_over = spy
            try:
                super().dispatch(w, phys, t)
            finally:
                traffic.hand_over = real
            after = _roles(w)
            roles, swaps = seen[0] if seen else (after, {})
            for i in sorted(self.left):                     # 前の配車で残った人: 取り替えの前に、1 台めがいるか
                two = [sec for s, sec in roles.values() if s == i]
                if all(two) and (two or w.pickers[i].phase is P.WAITING):
                    self.bad.append((t, i, "次の配車で 1 台めにならない"))
            self.left = set()
            keep = []
            for b in self.bad[n0:]:
                i = b[1]
                firsts = [rid for rid, v in roles.items() if v == (i, False)]
                stay = [rid for rid, v in after.items() if v == (i, True)]
                if (b[2] == "2 台めだけが向かう" and firsts and all(rid in swaps for rid in firsts)
                        and not any(rid in swaps for rid in stay)):
                    self.alone_by_swap += 1
                    self.left.add(i)
                else:
                    keep.append(b)
            self.bad[n0:] = keep
            for rid, i in swaps.items():
                if i is not None and w.robots[rid].second:
                    self.bad.append((t, rid, "取り替えで相手を得たのに 2 台めの役"))
            for i in range(len(w.pickers)):
                two = [sec for s, sec in after.values() if s == i]
                if len(two) > 1 and all(two):
                    self.bad.append((t, i, "向かう台が全部 2 台めの役"))
            self.role = [r.second for r in w.robots]

    W.__name__ = W.__qualname__ = base.__name__
    return W


class Probe:
    """毎 tick の見張り（要件 12）。見るだけで、覚え（tr.stand）も書かない。合否は bad に足す: 前の tick と今の tick の
    両方で避ける通路だった (a)・(b) へ、新しく入った、待つ通路が続く 2 tick で
    2 回替わった、2 台めの役のまま受け渡した。記録: 役が付いた時・替わった時に (a)・(b) の中にいた回数（inside）、
    反対側の枕地へ渡った回数（cross）、待つ通路が A → B → A と戻った回数（back）。"""

    def __init__(self, pol, bad: list) -> None:
        self.pol, self.bad = pol, bad
        self.prev: dict[int, tuple] = {}
        self.inside = self.cross = self.back = 0

    def __call__(self, w, t: float) -> None:
        tr = w.traffic
        for rid, r in enumerate(w.robots):
            two = r.second
            k = traffic.key_of(tr.rules, w.lane_pitch, r.pos)
            side = None if k is not None else (0.0 if r.pos[1] <= tr.rules.height / 2.0 else tr.rules.height)
            was = self.prev.get(rid)
            if not two:
                if was is not None and was[0] and r.n_served != was[5] and self.pol.role[rid]:
                    self.bad.append((t, rid, "2 台めの役のまま受け渡した"))
                self.prev[rid] = (False, k, side, None, (), r.n_served, -9, frozenset())
                continue
            a, _e, avoid = traffic.stand_of(w, tr, rid)      # 覚えを書かない関数（見るだけ）
            hist, last = (was[4], was[6]) if was is not None and was[0] else ((), -9)
            if k is not None and k in avoid:
                if was is not None and was[0] and was[1] != k and k in was[7]:
                    self.bad.append((t, rid, f"通路 {k} へ新しく入った"))   # 前の tick も避ける通路だった所へ入った
                elif was is None or not was[0] or was[1] != k or was[1] not in was[7]:
                    self.inside += 1                       # 役が付いた・避ける通路が替わった時に中にいた（読む）
            if was is not None and was[0]:
                if side is not None and was[2] is not None and side != was[2]:
                    self.cross += 1
                if a != was[3]:
                    if tr.tick - last <= 1:
                        self.bad.append((t, rid, "待つ通路が続く 2 tick で 2 回替わった"))
                    if len(hist) >= 2 and hist[-2] == a:
                        self.back += 1
                    hist, last = hist + (a,), tr.tick
            else:
                hist = (a,)
            self.prev[rid] = (True, k, side if side is not None else (was[2] if was else None), a, hist,
                              r.n_served, last, avoid)


def run_watch(body: str, training: str, seed: int, dt: float = 0.5) -> dict:
    """02 の区画 L（150 × 200 m・12 人・12 台・ばらつき 0.1）を、見張りを付けて終わりまで回す（§6 の区画の替え）。"""
    phys = phys_of(body, dt)
    spec = load_training_specs(rt.EXP)[training]
    cond = Condition(name="L", scale="大・余裕", field=Field(W=150.0, H=200.0), N=12, R=12, training=spec)
    bad: list = []
    pol = second_watched(type(get_policy(GATE)))(bad)
    w = runner.build_world(cond, phys, u=0.1, seed=seed, harvest_mode="adjacent")
    traffic.check_policy(w, pol)
    probe = Probe(pol, bad)
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time and not w.traffic.stalled:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        probe(w, c.t)
    erec.finalize(w, c.t)
    m = metrics(w, c, erec.events)
    return {"body": body, "training": training, "seed": seed, "dt": dt, "stalled": int(w.traffic.stalled),
            "n_bad": len(bad), "bad_first": repr(bad[:3]), "inside": probe.inside, "cross": probe.cross,
            "back": probe.back, "alone_by_swap": pol.alone_by_swap, **{f.name: getattr(m, f.name) for f in fields(Metrics)}}


def same(ref_path: Path) -> None:
    trials = same_trials()
    with ProcessPoolExecutor(WORKERS) as ex:
        runs = list(ex.map(rt.run_trial, trials))
    report = load_report(rt.EXP, TrafficReportSpec)
    write_records(OUT / "same_runs.csv", runs, report.columns.runs)
    with open(OUT / "same_runs.csv", encoding="utf-8") as fh:
        mine = list(csv.DictReader(fh))
    with open(ref_path, encoding="utf-8") as fh:
        ref = {tuple(r[k] for k in KEY): r for r in csv.DictReader(fh)}
    rows = []
    for r in mine:
        o = ref[tuple(r[k] for k in KEY)]
        diff = [k for k in o if k not in KEY and o[k] != r[k]]
        rows.append({**{k: r[k] for k in KEY}, "n_cols": len(o) - len(KEY), "n_diff": len(diff),
                     "diff": " ".join(diff)})
    write_csv(OUT / "same.csv", rows, list(rows[0]))
    logging.info("same: %d / %d", sum(r["n_diff"] == 0 for r in rows), len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "same" and len(sys.argv) > 2:
        same(Path(sys.argv[2]))
        return
    if mode == "watch":
        jobs = [(b, tr, s, 0.5) for b in CARS for tr in TRAININGS for s in (0, 1)]
    elif mode == "dt":
        jobs = [(b, "vsp_r20", 0, dt) for b in CARS for dt in (0.5, 0.05)]
    else:
        raise SystemExit("usage: run_cea15_second_traffic.py same <runs.csv> | watch | dt")
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run_watch, *zip(*jobs)))
    write_csv(OUT / f"{mode}.csv", rows, list(rows[0]))
    logging.info("wrote %s (%d rows). n_second: %s", OUT / f"{mode}.csv", len(rows),
                 [r["n_second"] for r in rows])


if __name__ == "__main__":
    main()
