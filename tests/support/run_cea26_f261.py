"""cea15 F26-1: 手押し運搬車（18）を、混雑の世界で使う確かめ。小さい圃場 117 試行。

計画は CEA/experiments/projects/15-sim-fixes/F26-1-handcart-in-traffic.md（§3）。
実行（同時に回す本数は、環境変数 F26_WORKERS。既定は 3）:
  python run_cea26_f261.py pair    混雑ありとなしの組 80（畝間 2.0・2.5 m × 箱 2 × 人数 5 × 種 2 × 混雑 2）
  python run_cea26_f261.py other   すれ違える垣根・棚・2〜3 人組 24
  python run_cea26_f261.py dt      刻み 0.05 s 13
書く物: results/cea26_f261/{pair,other,dt}.csv。
"""
from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from run_cea22_f22 import HARD
from run_cea24_f24 import field_kg
from run_cea27_f27 import CartWatch, Kg
from src.config.loader import load_training_specs
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.experiment.results import write_csv
from src.sim_rt import engine, handcart, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, World
from tests import _world15 as W
from tests.monitor15 import Monitor, rules_from

OUT = Path(__file__).resolve().parent / "results" / "cea26_f261"
WORKERS = int(os.environ.get("F26_WORKERS", "3"))
WIDTH, HEIGHT = 30.0, 40.0                             # 小さい圃場（F24・F27 と同じ）
CART_W = 0.75                                          # m  手押し運搬車の全幅（計画 §2）
CRATES = {"kg10": 5, "kg20": 4}                        # 1 台の箱の数（最終実験と同じ）
SWAP_S = 10.0                                          # s  1 箱の積み替え（18）
TRAINING = {"vsp20": ("cea15_traffic", "vsp_r20"), "vsp25": ("cea15_traffic", "vsp_r25"),
            "vsp30": ("cea12_help_harvest", "vsp_r30"), "open": ("cea15_two_crates", "overhead")}
EPS = 1e-6


@dataclass(frozen=True)
class Job:
    part: str
    training: str
    crate: str = "kg10"
    n: int = 4
    team: int = 1
    seed: int = 1
    traffic: bool = True
    dt: float = 0.5


def pair() -> list[Job]:
    return [Job("pair", tr, c, n, 1, s, t) for tr in ("vsp20", "vsp25") for c in CRATES for n in (2, 4, 8, 12, 20)
            for s in (1, 2) for t in (False, True)]


def other() -> list[Job]:
    return [*[Job("wide", "vsp30", n=n, seed=s) for n in (4, 8, 12) for s in (1, 2)],
            *[Job("shelf", "open", n=n, seed=s) for n in (4, 8) for s in (1, 2)],
            *[Job("team", tr, n=n, team=2, seed=s) for tr in ("vsp20", "vsp25") for n in (4, 8, 16) for s in (1, 2)],
            *[Job("team", "vsp25", n=n, team=3) for n in (6, 12)]]


def dt() -> list[Job]:
    """pair・other にある条件のうち 13 を、刻みだけ 0.05 s にする。"""
    return [*[Job("pair", tr, n=n, dt=0.05) for tr in ("vsp20", "vsp25") for n in (2, 4, 8, 12, 20)],
            Job("wide", "vsp30", n=8, dt=0.05), Job("shelf", "open", n=8, dt=0.05), Job("team", "vsp25", n=8, team=2, dt=0.05)]


def setup(j: Job) -> tuple[Condition, object]:
    """条件と物理。機体（使わない 1 台）は 15-4 の w060。混雑なしは、同じ物理から traffic だけを外す。"""
    base = W.phys_real("w060", j.crate)
    pk = base.picker
    cart = pk.handcart.model_copy(update={"enabled": True, "team_size": j.team, "crates": CRATES[j.crate], "swap_time": SWAP_S,
                                          "push_speed_mean": pk.walk_speed_mean, "width": CART_W})
    phys = base.model_copy(update={
        "picker": pk.model_copy(update={"help": pk.help.model_copy(update={"enabled": True}), "handcart": cart}),
        "rt": base.rt.model_copy(update={"dt": j.dt}), **({} if j.traffic else {"traffic": None})})
    exp, name = TRAINING[j.training]
    return Condition(name=j.part, scale="小", field=Field(WIDTH, HEIGHT), N=j.n, R=1,
                     training=load_training_specs(exp)[name]), phys


class JamWatch:
    """手押し運搬車の混雑の見張り（見るだけ。sim_rt.cart_jam を使わない）。外れは bad に足す。

    すれ違えない畝間（2 × 幅 + 両側 0.3 + すき間 0.5 が畝間より広い）: 同じ畝間の 2 台の順番が入れ替わらない（出入りの
    tick も見る）・1 つの畝間を受け持つ組は 2 つまで。拠点: 積み替えの時間が重ならない・先の tick に着いた台を追い越さない。
    """

    def __init__(self, bad: list, j: Job, cond: Condition, phys) -> None:
        self.bad, self.vsp = bad, j.training != "open"
        self.pitch = WIDTH / int(WIDTH / cond.training.row_spacing)   # m  畝の数で割った、実際の畝間
        self.swap = phys.picker.handcart.swap_time
        self.narrow = self.vsp and 2 * CART_W + 2 * 0.3 + 0.5 > self.pitch + EPS
        self.old: list[tuple[float, float]] | None = None
        self.side: dict[tuple[int, int], tuple[int, float]] = {}   # 2 台 →（畝間, 前に見た順番の符号）
        self.crates: list[int] = []
        self.came: dict[int, float] = {}               # 台 → 拠点で待っているのを初めて見た時刻
        self.end = 0.0                                 # 拠点の、いちばん後の積み替えの終わり
        self.n_pair = self.max_home = self.n_swap = 0  # 2 組が受け持つ畝間のあった tick・1 つの畝間の組の最大・入れ替わり

    def lane(self, pos: tuple[float, float]) -> int | None:
        x, y = pos
        if not self.vsp or not EPS < y < HEIGHT - EPS or not EPS < x < WIDTH - EPS:
            return None
        return round(x / self.pitch)

    def __call__(self, w: World, t: float) -> None:
        ps = [w.pickers[c.members[0]] for c in w.carts]
        now = [p.pos for p in ps]
        if self.old is not None:
            self._order(ps, now, t)
        homes: dict[int, int] = {}
        for c in w.carts:
            if self.vsp and not c.final and c.place:
                k = round(c.place[0] / self.pitch)
                homes[k] = homes.get(k, 0) + 1
        top = max(homes.values(), default=0)
        self.max_home, self.n_pair = max(self.max_home, top), self.n_pair + (top >= 2)
        if self.narrow and top > 2:
            self.bad.append((t, None, f"すれ違えない畝間を、3 組以上が受け持つ {homes}"))
        self._depot(w, ps, t)
        self.old = now

    def _order(self, ps: list, now: list, t: float) -> None:
        for a in range(len(now)):
            for b in range(a + 1, len(now)):
                if ps[a].phase is P.DONE or ps[b].phase is P.DONE:
                    self.side.pop((a, b), None)
                    continue
                ka, kb = self.lane(now[a]), self.lane(now[b])
                if ka is None or ka != kb:
                    self.side.pop((a, b), None)
                    self._ends(a, b, now, t)
                    self._ends(b, a, now, t)
                    continue
                d = now[a][1] - now[b][1]
                sign = 0.0 if abs(d) <= EPS else 1.0 if d > 0 else -1.0
                k0, s0 = self.side.get((a, b), (ka, 0.0))
                if k0 == ka and s0 * sign < 0:
                    self._swap(t, a, b)
                self.side[a, b] = (ka, sign or (s0 if k0 == ka else 0.0))
                if self.lane(self.old[a]) is None and self.lane(self.old[b]) == ka:
                    self._enter(a, b, now, t)
                if self.lane(self.old[b]) is None and self.lane(self.old[a]) == ka:
                    self._enter(b, a, now, t)

    def _ends(self, a: int, b: int, now: list, t: float) -> None:
        """a が、この tick に、b のいる畝間から出た: 出た端との間に、b がいなかったか。"""
        k = self.lane(self.old[a])
        if k is None or self.lane(now[a]) is not None or self.lane(now[b]) != k or self.lane(self.old[b]) != k:
            return
        e = 0.0 if self.old[a][1] < HEIGHT / 2 else HEIGHT
        if abs(now[b][1] - e) < abs(self.old[a][1] - e) - EPS and abs(self.old[b][1] - e) < abs(self.old[a][1] - e) - EPS:
            self._swap(t, a, b)

    def _enter(self, a: int, b: int, now: list, t: float) -> None:
        """a が、この tick に、b のいる畝間へ入った: 入った端との間に、b がいないか。"""
        e = 0.0 if now[a][1] < HEIGHT / 2 else HEIGHT
        if abs(now[b][1] - e) < abs(now[a][1] - e) - EPS and abs(self.old[b][1] - e) < abs(now[a][1] - e) - EPS:
            self._swap(t, a, b)

    def _swap(self, t: float, a: int, b: int) -> None:
        self.n_swap += 1
        if self.narrow:
            self.bad.append((t, a, f"すれ違えない畝間で、運搬車 {a} と {b} の順番が入れ替わった"))

    def _depot(self, w: World, ps: list, t: float) -> None:
        crates = [c.n_crates for c in w.carts]
        started = []
        for c, p, n0 in zip(w.carts, ps, self.crates or [0] * len(crates)):
            if c.n_crates > n0:                        # この tick に積み替えを始めた（始まりは、終わりから戻して数える）
                end = t + p.busy_s
                started.append((end - (c.n_crates - n0) * self.swap, end, c.k, self.came.pop(c.k, t)))
            elif p.phase is P.SELF_TO_DEPOT and p.pos == w.field.depot:
                self.came.setdefault(c.k, t)
        for start, end, k, came in sorted(started):
            if start < self.end - EPS:
                self.bad.append((t, k, f"前の運搬車の積み替えが終わる {self.end} より前に、{start} から始めた"))
            if any(x < came - EPS for x in self.came.values()):
                self.bad.append((t, k, f"先に着いた運搬車を追い越した {came} {self.came}"))
            self.end = max(self.end, end)
        self.crates = crates


def run_job(j: Job) -> dict:
    cond, phys = setup(j)
    pol, bad = get_policy("handcart"), []
    t0 = time.perf_counter()
    w = runner.build_world(cond, phys, u=0.1, seed=j.seed, harvest_mode="adjacent")
    runner.check_traffic_policy(w, pol)
    handcart.check(w, phys, pol)
    kg = Kg(bad)
    jam = JamWatch(bad, j, cond, phys) if j.traffic else None
    probes = [kg, CartWatch(bad), *([jam] if jam else [])]
    mon = Monitor(rules_from(w, phys), dt=j.dt) if j.traffic else None
    c, erec = Clock(dt=j.dt), CrateEventRecorder()
    erec.capture(w, c.t)
    kg(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time and not engine.stalled(w):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        for probe in [*probes, *([mon] if mon else [])]:
            probe(w, c.t)
    erec.finalize(w, c.t)
    want = field_kg(cond)
    if abs(w.delivered_kg - want) > 1e-6 or abs((kg.total or 0.0) - want) > 1e-6:
        bad.append((c.t, None, f"届いた量 {w.delivered_kg}・動く前の量 {kg.total} が、畑の総量 {want} と違う"))
    if mon is not None:
        mon.finish(w)
    seen = mon.summary() if mon is not None else {}
    m = metrics(w, c, erec.events)
    return {**asdict(j), "stalled": int(engine.stalled(w)), "timeout": int(not engine.done(w)),
            "n_bad": len(bad), "bad_first": repr(bad[:3]), "n_hard": sum(int(seen.get(k, 0)) for k in HARD),
            "n_trips": sum(q.n_trips for q in w.carts), "n_help": len(w.help_log),
            "n_pair": jam.n_pair if jam else "", "max_home": jam.max_home if jam else "", "n_swap": jam.n_swap if jam else "",
            "field_kg": want, "wall_s": round(time.perf_counter() - t0, 1),
            **{f.name: getattr(m, f.name) for f in fields(Metrics) if f.name != "stalled"}}


def try_job(j: Job) -> dict:
    """1 試行。途中で落ちたら、条件と理由だけの行を返す（ほかの試行の結果を失わない）。"""
    try:
        return {"error": "", **run_job(j)}
    except Exception as e:                             # noqa: BLE001  どの落ち方も、外れとして表に残す
        return {"error": f"{type(e).__name__}: {e}", **asdict(j)}


PARTS = {"pair": (pair, 80), "other": (other, 24), "dt": (dt, 13)}


def jobs_of(name: str) -> list[Job]:
    make, n = PARTS[name]
    jobs = make()
    assert len(jobs) == len(set(jobs)) == n, (name, len(jobs), len(set(jobs)))
    if name == "dt":                                   # 比べる相手（刻み 0.5 s）が、必ずある
        assert {replace(j, dt=0.5) for j in jobs} <= {*pair(), *other()}
    return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PARTS:
        raise SystemExit("usage: run_cea26_f261.py pair | other | dt")
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(try_job, jobs_of(name)))
    write_csv(OUT / f"{name}.csv", rows, list(max(rows, key=len)))
    good = [r for r in rows if not r["error"]]
    logging.info("%s: error=%d bad=%d hard=%d stalled=%d timeout=%d / %d", name, len(rows) - len(good),
                 sum(r["n_bad"] > 0 for r in good), sum(r["n_hard"] > 0 for r in good),
                 sum(r["stalled"] for r in good), sum(r["timeout"] for r in good), len(rows))


if __name__ == "__main__":
    main()
