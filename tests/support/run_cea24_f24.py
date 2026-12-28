"""cea15 F24: 通れない所（21）を、ほかの動き・配車・割当・圃場の形と一緒に使う確かめ。小さい圃場 221 試行。

計画は CEA/experiments/projects/15-sim-fixes/F24-blocks-with-others.md（§3）。
実行（同時に回す本数は、環境変数 F24_WORKERS。既定は 6）:
  python run_cea24_f24.py front      前半: 運び方と手伝い × 通れない所 130
  python run_cea24_f24.py front_dt   前半の、刻み 0.05 s 7
  python run_cea24_f24.py back       後半: ほかの配車・担当の固定・中間通路・横切れない棚 80
  python run_cea24_f24.py back_dt    後半の、刻み 0.05 s 4
書く物: results/cea24_f24/{front,front_dt,back,back_dt}.csv。
"""
from __future__ import annotations

import dataclasses
import logging
import os
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

from run_cea21_f21 import BlockProbe
from run_cea22_f22 import HARD, READ, BunchProbe
from src.config.loader import load_training_specs
from src.domain import geometry, layout
from src.domain.condition import BlocksSpec, Condition
from src.domain.models.field import Field
from src.domain.training import get_topology
from src.experiment.results import write_csv
from src.sim_rt import agents, engine, helping, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, World
from tests import _world15 as W
from tests.monitor15 import Monitor, rules_from

OUT = Path(__file__).resolve().parent / "results" / "cea24_f24"
WORKERS = int(os.environ.get("F24_WORKERS", "6"))
GATE, GROUND, F1, F2, SELF = "predictive_adaptive_reject", "ground_oldest", "follow_f1", "follow_f2", "self_transport"
N, WIDTH, HEIGHT = 4, 30.0, 40.0                       # 4 人・30 × 40 m
AISLE_Y, AISLE_W = 20.0, 2.0                           # 中間通路の中心と幅（03b・11 と同じ幅）
EPS = 1e-9
# 通れない所（lane, y）。垣根は通路 0〜12、棚は畝の帯 0〜6。中間通路の帯（19〜21 m）には置かない
SPOTS = {
    ("vsp", False, "robot"): ((3, 8.0), (3, 32.0), (6, 8.0), (6, 32.0)),
    ("vsp", False, "both"): ((3, 20.0), (7, 12.0)),
    ("vsp", True, "robot"): tuple((k, y) for k in (3, 6) for y in (4.0, 14.0, 26.0, 36.0)),
    ("vsp", True, "both"): ((3, 10.0), (7, 30.0)),
    ("shelf", False, "robot"): ((1, 8.0), (1, 32.0), (4, 8.0), (4, 32.0)),
    ("shelf", False, "both"): ((1, 20.0), (4, 12.0)),
    ("shelf", True, "robot"): tuple((k, y) for k in (1, 4) for y in (4.0, 14.0, 26.0, 36.0)),
    ("shelf", True, "both"): ((1, 10.0), (4, 30.0)),
}


@dataclass(frozen=True)
class Job:
    """1 試行の条件。training: vsp（垣根 2.5 m）| open（横切れる棚 4 m）| row（横切れない棚 4 m）。"""

    part: str
    method: str
    kind: str                     # 通れない所: robot（ロボットだけ）| both（人もロボットも）
    traffic: bool = False
    training: str = "vsp"
    help: bool = False
    cap: int = 1                  # 自分で 1 回に運ぶ箱の数
    aisle: bool = False           # 中間通路
    mode: str = "adjacent"        # adjacent | zone（担当の固定）
    seed: int = 1
    dt: float = 0.5


def carriers() -> tuple[dict, ...]:
    """運び方と手伝いの組 13（計画 §3.2）。"""
    both = [dict(method=m, cap=c, help=h) for m, c in ((GROUND, 1), (F1, 1), (F2, 1), (GATE, 2), (SELF, 1), (SELF, 2))
            for h in (False, True)]
    return (dict(method=GATE, cap=1, help=True), *both)


METHODS12 = ("fifo", "nearest_neighbor", "wait_aware", "predictive", "predictive_oracle", "predictive_adaptive",
             "round_robin", "wait_aware_reject", "oracle_reject", "predictive_oracle_aging",
             "predictive_oracle_aging_reject", "zone_predictive_adaptive")
KINDS = ("robot", "both")
OFF_ON = (False, True)


def front() -> list[Job]:
    jobs = [Job("carrier", kind=k, traffic=t, seed=s, **c)
            for c in carriers() for k in KINDS for t in OFF_ON for s in (1, 2)]
    return jobs + [Job("open", kind="both", traffic=t, training="open", **c) for c in carriers() for t in OFF_ON]


def front_dt() -> list[Job]:
    seven = [dict(method=m, cap=c)
             for m, c in ((GATE, 1), (GROUND, 1), (F1, 1), (F2, 1), (GATE, 2), (SELF, 1), (SELF, 2))]
    return [Job("carrier", kind="robot", help=True, dt=0.05, **c) for c in seven]


def back() -> list[Job]:
    jobs = [Job("method", method=m, kind=k, traffic=t) for m in METHODS12 for k in KINDS for t in OFF_ON]
    jobs += [Job("zone", method=m, kind=k, traffic=t, mode="zone")
             for m in (GATE, GROUND) for k in KINDS for t in OFF_ON]
    four = (GATE, GROUND, F1, SELF)
    jobs += [Job("aisle", method=m, kind=k, training=tr, aisle=True)
             for tr in ("vsp", "row") for m in four for k in KINDS]
    return jobs + [Job("row", method=m, kind=k, training="row") for m in four for k in KINDS]


def back_dt() -> list[Job]:
    return [Job("aisle", method=GATE, kind="robot", aisle=True, dt=0.05),
            Job("row", method=GATE, kind="robot", training="row", dt=0.05),
            Job("method", method="round_robin", kind="robot", dt=0.05),
            Job("zone", method=GATE, kind="both", mode="zone", dt=0.05)]


def patrol() -> list[Job]:
    """(c6) 混雑ありの巡回型。kind "none" は、通れない所なし。"""
    return [Job("patrol", method="round_robin", kind=k, traffic=True) for k in (*KINDS, "none")]


def setup(j: Job) -> tuple[Condition, object]:
    """条件と物理。機体は 15-4 の w060（1 回に 2 箱）、箱は 10 kg。混雑なしは、同じ物理から traffic だけを外す。"""
    base = W.phys_real("w060", "kg10")
    pk, d = base.picker, base.dispatch
    phys = base.model_copy(update={
        "picker": pk.model_copy(update={"help": pk.help.model_copy(update={"enabled": j.help}),
                                        "self_carry_crates": j.cap}),
        "dispatch": d.model_copy(update={"second_robot": j.method in (GATE, GROUND)}),   # F22 と同じ。ほかは 2 台めなし
        "rt": base.rt.model_copy(update={"dt": j.dt}),
        **({} if j.traffic else {"traffic": None})})
    spec = (load_training_specs(W.EXP)["vsp_r25"] if j.training == "vsp"
            else load_training_specs("cea15_two_crates")["overhead"])
    if j.training == "row":
        spec = dataclasses.replace(spec, robot_cross_rows=False)
    field = Field(WIDTH, HEIGHT, aisles=(AISLE_Y,), aisle_width=AISLE_W) if j.aisle else Field(WIDTH, HEIGHT)
    blocks = None if j.kind == "none" else BlocksSpec(
        j.kind, at=SPOTS["vsp" if j.training == "vsp" else "shelf", j.aisle, j.kind])
    cond = Condition(name=j.part, scale="小", field=field, N=N, R=N if j.method in (F1, F2) else 2,
                     training=spec, blocks=blocks)
    return cond, phys


class Shape:
    """人と台の様子の見張り（見るだけ）。外れは bad に足す。1 本の中で起きた回数も数える。"""

    def __init__(self, bad: list, walk_m: float) -> None:
        self.bad, self.walk_m = bad, walk_m            # walk_m: 1 刻みに人が歩ける長さ
        self.n_load = 0

    def __call__(self, w: World, t: float) -> None:
        H, vp = w.field.H, w.vehicle_pitch
        for i, p in enumerate(w.pickers):
            if p.undecided:
                self.bad.append((t, i, "運び方が決まらないまま、刻みが終わった"))
            if p.phase is P.WAITING and i not in (w.traffic.displaced if w.traffic is not None else ()) \
                    and not geometry.reachable(p.pos, H, vp):
                self.bad.append((t, i, "台の入れない所で待っている"))
            if p.phase is P.STEP_OUT and (p.crate_kg <= 0.0 or p.hand is None or p.home is None
                                          or geometry.reachable(p.home, H, vp) or not geometry.reachable(p.hand, H, vp)):
                self.bad.append((t, i, "段差へ運ぶ人の、箱・渡す場所・元の場所がおかしい"))
            if p.phase is P.STEP_BACK and (p.crate_kg > 0.0 or p.home is None):
                self.bad.append((t, i, "元の場所へ戻る人が、新しい箱を持っているか、戻る先を持たない"))
            if p.phase in (P.PICKING, P.MOVING, P.DONE) and p.hand is not None:
                self.bad.append((t, i, "摘んでいる人が、渡す場所を持っている"))
        for rid, r in enumerate(w.robots):
            if r.attached and r.mate is not None and not geometry.reachable(w.pickers[r.mate].pos, H, vp):
                self.bad.append((t, rid, "台の入れない所にいる相手に、付いている"))
        for g in w.ground:
            if not geometry.reachable(g.pos, H, vp):
                self.bad.append((t, g.pid, "台の入れない所に、箱が置いてある"))

    def load(self, w: World, pid: int, rid: int, radius: float) -> None:
        """追従の台に箱を載せた時（start_load の頭）。台は、相手のそば（この刻みに相手が歩いた分まで）にいる事。"""
        self.n_load += 1
        d = geometry.field_distance(w.robots[rid].pos, w.pickers[pid].pos, w.field.H, w.vehicle_pitch)
        if not geometry.reachable(w.pickers[pid].pos, w.field.H, w.vehicle_pitch) or d > radius + self.walk_m + 1e-6:
            self.bad.append((w.tick_end, pid, f"{d:.2f} m 離れた台に、箱が載った"))


@contextmanager
def _seen_loads(shape: Shape) -> Iterator[None]:
    """start_load の呼び出しを、shape.load に見せる（動きは変えない）。"""
    real = agents.start_load

    def seen(w, pid, rid, phys, *a, **kw):
        shape.load(w, pid, rid, phys.robot.pickup_radius)
        return real(w, pid, rid, phys, *a, **kw)

    agents.start_load = seen
    try:
        yield
    finally:
        agents.start_load = real


class Kg(BunchProbe):
    """F22 の房と質量の見張り。収穫単位を持たない世界（担当の固定）は、空いている単位が無い台帳と同じに見る。"""

    def __call__(self, w: World, t: float) -> None:
        if w.board is not None:
            super().__call__(w, t)
            return
        super().__call__(SimpleNamespace(board=SimpleNamespace(units=(), taken=()), pickers=w.pickers, ground=w.ground,
                                         robots=w.robots, delivered_kg=w.delivered_kg), t)


def field_kg(cond: Condition) -> float:
    """畑の総量 [kg]（世界を通さずに、植え付けから足す）。"""
    topo = get_topology(cond.training.topology)
    return sum(b.mass for v in layout.build_planting(cond, topo.vine_lines(cond)).vines for b in v.bunches)


def run_job(j: Job) -> dict:
    cond, phys = setup(j)
    pol, bad = get_policy(j.method), []
    t0 = time.perf_counter()
    w = runner.build_world(cond, phys, u=0.1, seed=j.seed, harvest_mode=j.mode, grouped=getattr(pol, "grouped", False))
    helping.check(w, phys, pol)                        # runner.run_condition_world と同じ順
    runner.check_blocks(cond, w, phys, pol)
    agents.check_carry(w, phys)
    runner.check_traffic_policy(w, pol)
    shape, kg = Shape(bad, phys.picker.walk_speed_mean * j.dt), Kg(bad)
    probes = [shape, kg, BlockProbe(bad)]
    mon = Monitor(rules_from(w, phys), dt=j.dt, visits=j.method == "round_robin") if j.traffic else None
    c, erec = Clock(dt=j.dt), CrateEventRecorder()
    erec.capture(w, c.t)
    kg(w, c.t)
    if mon is not None:
        mon(w, c.t)
    with _seen_loads(shape):
        while not engine.done(w) and c.t < phys.rt.max_time and not engine.stalled(w):
            engine.step(w, phys, pol, c.t, c.dt)
            c.tick()
            erec.capture(w, c.t)
            for probe in probes:
                probe(w, c.t)
            if mon is not None:
                mon(w, c.t)
    erec.finalize(w, c.t)
    want = field_kg(cond)
    if abs(w.delivered_kg - want) > 1e-6 or abs((kg.total or 0.0) - want) > 1e-6:
        bad.append((c.t, None, f"届いた量 {w.delivered_kg}・動く前の量 {kg.total} が、畑の総量 {want} と違う"))
    if mon is not None:
        mon.finish(w)
    seen = mon.summary() if mon is not None else {}
    m = metrics(w, c, erec.events)
    return {**asdict(j), "R": cond.R, "stalled": int(engine.stalled(w)), "timeout": int(not engine.done(w)),
            "n_bad": len(bad), "bad_first": repr(bad[:3]), "n_hard": sum(int(seen.get(k, 0)) for k in HARD),
            "n_load": shape.n_load, "n_drop": w.n_dropped, "n_out": sum(p.n_step_out for p in w.pickers),
            "field_kg": want, **{f"mon_{k}": seen.get(k, "") for k in HARD + READ},
            "mon_first": repr(seen.get("first", ""))[:2000], "wall_s": round(time.perf_counter() - t0, 1),
            **{f.name: getattr(m, f.name) for f in fields(Metrics) if f.name != "stalled"}}


def try_job(j: Job) -> dict:
    """1 試行。途中で落ちたら、条件と理由だけの行を返す（ほかの試行の結果を失わない）。"""
    try:
        return {"error": "", **run_job(j)}
    except Exception as e:                             # noqa: BLE001  どの落ち方も、外れとして表に残す
        return {"error": f"{type(e).__name__}: {e}", **asdict(j)}


PARTS = {"front": (front, 130), "front_dt": (front_dt, 7), "back": (back, 80), "back_dt": (back_dt, 4), "patrol": (patrol, 3)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PARTS:
        raise SystemExit("usage: run_cea24_f24.py front | front_dt | back | back_dt | patrol")
    make, n = PARTS[name]
    jobs = make()
    assert len(jobs) == len(set(jobs)) == n, (name, len(jobs), len(set(jobs)))
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(try_job, jobs))
    write_csv(OUT / f"{name}.csv", rows, list(max(rows, key=len)))
    good = [r for r in rows if not r["error"]]
    logging.info("%s: error=%d bad=%d hard=%d stalled=%d timeout=%d / %d", name, n - len(good),
                 sum(r["n_bad"] > 0 for r in good), sum(r["n_hard"] > 0 for r in good),
                 sum(r["stalled"] for r in good), sum(r["timeout"] for r in good), n)


if __name__ == "__main__":
    main()
