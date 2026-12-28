"""cea15 F25-1: 拠点の移動（10）を、すれ違いと混雑（15-4）の世界で使う確かめ。小さい圃場 86 試行。

計画は CEA/experiments/projects/15-sim-fixes/F25-1-moving-depot-in-traffic.md（§3）。
実行（同時に回す本数は、環境変数 F25_WORKERS。既定は 6）:
  python run_cea25_f251.py row      垣根・作業中の畝の前へ動かす 28
  python run_cea25_f251.py sub      垣根・畝の帯ごとに動かす 28
  python run_cea25_f251.py other    横切れる棚 14・通れない所 8・担当の固定 4
  python run_cea25_f251.py dt       刻み 0.05 s 4
書く物: results/cea25_f251/{row,sub,other,dt}.csv。
"""
from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import run_cea27_f27 as f27
from run_cea24_f24 import F1, F2, GATE, GROUND, SELF
from src.domain.condition import Condition
from src.experiment.results import write_csv
from src.sim_rt.state import P, R, World
from tests import _world15 as W

OUT = Path(__file__).resolve().parent / "results" / "cea25_f251"
WORKERS = int(os.environ.get("F25_WORKERS", "6"))
CARRIERS = (dict(method=GATE), dict(method=GATE, cap=2), dict(method=GROUND), dict(method=F1), dict(method=F2),
            dict(method=SELF), dict(method=SELF, cap=2))
FOUR = (dict(method=GATE), dict(method=GROUND), dict(method=F1), dict(method=SELF))
OFF_ON, BODIES, PLACES = (False, True), ("w060", "w132"), ("row", "sub")


@dataclass(frozen=True)
class Job(f27.Job):
    """1 試行の条件。body は機体（15-4 の w060 = 幅 0.60 m・w132 = 幅 1.32 m）。どれも混雑あり。"""

    body: str = "w060"
    traffic: bool = True


def vsp(depot: str) -> list[Job]:
    return [Job("vsp", depot=depot, help=h, body=b, **c) for c in CARRIERS for h in OFF_ON for b in BODIES]


def other() -> list[Job]:
    jobs = [Job("open", depot=d, help=True, training="open", **c) for c in CARRIERS for d in PLACES]
    jobs += [Job("blocks", depot="row", kind=k, **c) for c in FOUR for k in ("robot", "both")]
    return jobs + [Job("zone", depot="row", mode="zone", **c) for c in FOUR]


def dt() -> list[Job]:
    """vsp("row") にある条件のうち 4 つを、刻みだけ 0.05 s にする。"""
    return [Job("vsp", depot="row", help=True, dt=0.05, **c) for c in FOUR]


def setup(j: Job) -> tuple[Condition, object]:
    """条件と物理。F27 と同じ圃場・同じ人で、機体（幅・長さ・積める数）だけを body にする。"""
    cond, phys = f27.setup(j)
    car = W.phys_real(j.body, "kg10")
    return cond, phys.model_copy(update={"robot": car.robot, "traffic": car.traffic})


class Watch(f27.DepotWatch):
    """F27 の拠点の見張りに、混雑の世界の決まりを足す（見るだけ）: 道を空けている途中の人は、呼ばれない／拠点を動かしている人は、
    道を空けるよう頼まれない・歩く速さより速く動かない／台は、今の拠点に着いた順に降ろす（同じ tick に着いた台どうしは見ない）。"""

    def __init__(self, bad: list, j: Job, phys) -> None:
        super().__init__(bad, j, phys)
        self.walk_m = phys.picker.walk_speed_mean * j.dt
        self.busy: set[int] = set()                    # 前の tick の終わりに、道を空けている途中だった人
        self.queue: dict[int, float] = {}              # 今の拠点で、降ろさずに待っている台 → 初めに見た時刻
        self.at: tuple[float, float] | None = None
        self.spots: list = []
        self.tours: list[int] = []

    def _moved(self, w: World, t: float, o: dict, x: float) -> None:
        people = [(P.DONE if i in self.busy else phase, pos, kg) for i, (phase, pos, kg) in enumerate(o["people"])]
        super()._moved(w, t, {**o, "people": people}, x)

    def __call__(self, w: World, t: float) -> None:
        super().__call__(w, t)
        tr, bad = w.traffic, self.bad
        for i, p in enumerate(w.pickers):
            if p.phase is P.DEPOT_PUSH and tr.ask.get(i, (0, -9, 0.0))[1] >= tr.tick:
                bad.append((t, i, "拠点を動かしている人に、道を空けるよう頼んだ"))
            if p.phase is P.DEPOT_PUSH and self.spots and sum(abs(a - b) for a, b in zip(self.spots[i], p.pos)) > \
                    self.walk_m + p.credit_s + 1e-6 and self.old_phase[i] is P.DEPOT_PUSH:
                bad.append((t, i, f"拠点を動かしている人が、歩く速さより速く動いた {self.spots[i]} {p.pos}"))
        if w.field.depot != self.at:                   # 拠点が動いた: 並び直す
            self.at, self.queue = w.field.depot, {}
        for rid, r in enumerate(w.robots):
            if self.tours and r.n_tours > self.tours[rid]:         # この tick に降ろし始めた
                mine = self.queue.pop(rid, t)
                late = [q for q, s in self.queue.items() if s < mine - 1e-9 and w.robots[q].phase is R.TO_DEPOT]
                if late:
                    bad.append((t, rid, f"先に着いた台 {late} より先に降ろした"))
        for rid, r in enumerate(w.robots):
            if r.phase is R.TO_DEPOT and max(abs(r.pos[0] - self.at[0]), abs(r.pos[1] - self.at[1])) <= 1e-6:
                self.queue.setdefault(rid, t)
            else:
                self.queue.pop(rid, None)
        self.tours = [r.n_tours for r in w.robots]
        self.spots, self.old_phase = [p.pos for p in w.pickers], [p.phase for p in w.pickers]
        self.busy = set(tr.displaced) | {i for i, a in tr.ask.items() if a[1] >= tr.tick}


def try_job(j: Job) -> dict:
    """1 試行。途中で落ちたら、条件と理由だけの行を返す（ほかの試行の結果を失わない）。"""
    try:
        return {"error": "", **f27.run_job(j, setup, Watch)}
    except Exception as e:                             # noqa: BLE001  どの落ち方も、外れとして表に残す
        return {"error": f"{type(e).__name__}: {e}", **asdict(j)}


PARTS = {"row": (lambda: vsp("row"), 28), "sub": (lambda: vsp("sub"), 28), "other": (other, 26), "dt": (dt, 4)}


def jobs_of(name: str) -> list[Job]:
    make, n = PARTS[name]
    jobs = make()
    assert len(jobs) == len(set(jobs)) == n, (name, len(jobs), len(set(jobs)))
    if name == "dt":                                   # 比べる相手（刻み 0.5 s）が、必ずある
        assert {replace(j, dt=0.5) for j in jobs} <= set(vsp("row"))
    return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PARTS:
        raise SystemExit("usage: run_cea25_f251.py row | sub | other | dt")
    jobs = jobs_of(name)
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(try_job, jobs))
    write_csv(OUT / f"{name}.csv", rows, list(max(rows, key=len)))
    good = [r for r in rows if not r["error"]]
    logging.info("%s: error=%d bad=%d hard=%d stalled=%d timeout=%d / %d", name, len(rows) - len(good),
                 sum(r["n_bad"] > 0 for r in good), sum(r["n_hard"] > 0 for r in good),
                 sum(r["stalled"] for r in good), sum(r["timeout"] for r in good), len(rows))


if __name__ == "__main__":
    main()
