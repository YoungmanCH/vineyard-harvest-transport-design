"""cea15 F27: 拠点の移動（10・11）と終盤の手伝い（12）を、ほかの運び方・配車・割当と一緒に使う確かめ。小さい圃場 158 試行。

計画は CEA/experiments/projects/15-sim-fixes/F27-moving-depot-with-others.md（§3）。
実行（同時に回す本数は、環境変数 F27_WORKERS。既定は 6）:
  python run_cea27_f27.py carrier   拠点の移動 × 運び方と手伝い 64
  python run_cea27_f27.py other     ほかの配車・担当の固定・通れない所・中間通路・人が畝より多い時 82
  python run_cea27_f27.py dt        刻み 0.05 s 12
書く物: results/cea27_f27/{carrier,other,dt}.csv。
"""
from __future__ import annotations

import logging
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from run_cea21_f21 import BlockProbe
from run_cea22_f22 import HARD, READ
from run_cea24_f24 import (AISLE_W, AISLE_Y, F1, F2, GATE, GROUND, HEIGHT, METHODS12, SELF, SPOTS, WIDTH, Shape,
                           _seen_loads, field_kg)
from src.config.loader import load_training_specs
from src.domain import geometry
from src.domain.condition import BlocksSpec, Condition, DepotSpec
from src.domain.models.field import Field
from src.experiment.results import write_csv
from src.sim_rt import agents, depot, engine, handcart, haul, helping, remote, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, World
from tests import _world15 as W
from tests.monitor15 import Monitor, rules_from

OUT = Path(__file__).resolve().parent / "results" / "cea27_f27"
WORKERS = int(os.environ.get("F27_WORKERS", "6"))
CART = "handcart"
N = 4                                                  # 人（人が畝より多い時だけ 8 人）
CRATES, SWAP_S = 5, 10.0                               # 手押し運搬車: 10 kg の箱 5 個・1 箱の積み替え 10 s（18 の cart_10kg_x5）
AREA = 400.0                                           # 畝の帯ごとの置き方の、1 区画の面積 [m^2]（30 × 40 m で 3 帯）
STOPS = {"vsp": (5.0, 15.0, 25.0), "open": (45.0 / 7.0, 15.0, 165.0 / 7.0)}   # 3 帯の止まる x（10 の計画の手計算）
ROWS = {"vsp": 12, "open": 7}                          # 畝の数
EPS = 1e-9


@dataclass(frozen=True)
class Job:
    """1 試行の条件。training: vsp（垣根 2.5 m）| open（横切れる棚 4 m）。"""

    part: str
    method: str
    depot: str = ""               # 拠点: ""（隅に固定）| row（作業中の畝の前）| sub（畝の帯ごと）| fixed（通路の上に固定）
    line: str = "headland"        # 拠点を置く線: headland | aisle（中間通路）
    help: bool = False
    cap: int = 1                  # 自分で 1 回に運ぶ箱の数
    team: int = 0                 # 手押し運搬車の組の人数（0 = 手押しでない）
    traffic: bool = False
    training: str = "vsp"
    aisle: bool = False           # 中間通路
    kind: str = ""                # 通れない所: ""（なし）| robot | both
    mode: str = "adjacent"        # adjacent | zone（担当の固定）
    n: int = N
    seed: int = 1
    dt: float = 0.5


CARRIERS = (dict(method=GATE), dict(method=GATE, cap=2), dict(method=GROUND), dict(method=F1), dict(method=F2),
            dict(method=SELF), dict(method=SELF, cap=2), dict(method=CART, team=1), dict(method=CART, team=2))
FOUR = (dict(method=GATE), dict(method=GROUND), dict(method=F1), dict(method=SELF))
OFF_ON = (False, True)


def carriers() -> list[dict]:
    """運び方 9 × 手伝い 2 から、前から使える 2 つ（手伝いなしの History-gate 1 箱・置く形）を引いた 16（計画 §3.2）。"""
    old = (dict(method=GATE), dict(method=GROUND))
    return [dict(help=h, **c) for c in CARRIERS for h in OFF_ON if h or c not in old]


def carrier() -> list[Job]:
    return [Job("carrier", depot=d, training=tr, **c) for c in carriers() for d in ("row", "sub") for tr in ("vsp", "open")]


def other() -> list[Job]:
    jobs = [Job("method", m, help=True, traffic=t) for m in METHODS12 for t in OFF_ON]
    jobs += [Job("method", m, depot="row") for m in METHODS12]
    jobs += [Job("zone", help=True, traffic=t, mode="zone", **c) for c in FOUR for t in OFF_ON]
    jobs += [Job("zone", depot=d, mode="zone", **c) for c in FOUR for d in ("row", "sub")]
    jobs += [Job("blocks", depot=d, kind=k, **c) for c in FOUR for k in ("robot", "both") for d in ("row", "sub")]
    jobs += [Job("aisle", m, depot="sub", line=ln, aisle=True) for m in (GATE, GROUND) for ln in ("headland", "aisle")]
    jobs += [Job("aisle", depot=d, line="aisle", aisle=True, **c)
             for c in (dict(method=F1), dict(method=CART, team=1), dict(method=SELF, cap=2)) for d in ("row", "fixed")]
    return jobs + [Job("many", help=True, training="open", n=8, **c) for c in (*FOUR[:3], dict(method=CART, team=1))]


def dt() -> list[Job]:
    """carrier・other にある条件のうち 12 を、刻みだけ 0.05 s にする。"""
    return [*[Job("carrier", depot="row", help=True, dt=0.05, **c) for c in CARRIERS],
            Job("zone", GATE, depot="row", mode="zone", dt=0.05), Job("method", "round_robin", depot="row", dt=0.05),
            Job("method", "zone_predictive_adaptive", help=True, dt=0.05)]


def setup(j: Job) -> tuple[Condition, object]:
    """条件と物理。機体は 15-4 の w060（1 回に 2 箱）、箱は 10 kg（F24 と同じ）。混雑なしは、同じ物理から traffic だけを外す。"""
    base = W.phys_real("w060", "kg10")
    pk, d = base.picker, base.dispatch
    cart = pk.handcart.model_copy(update={"enabled": True, "team_size": j.team, "crates": CRATES, "swap_time": SWAP_S,
                                          "push_speed_mean": pk.walk_speed_mean}) if j.team else pk.handcart
    phys = base.model_copy(update={
        "picker": pk.model_copy(update={"help": pk.help.model_copy(update={"enabled": j.help}),
                                        "self_carry_crates": j.cap, "handcart": cart}),
        "dispatch": d.model_copy(update={"second_robot": j.method in (GATE, GROUND)}),   # F22・F24 と同じ
        "rt": base.rt.model_copy(update={"dt": j.dt}),
        **({} if j.traffic else {"traffic": None})})
    spec = (load_training_specs(W.EXP)["vsp_r25"] if j.training == "vsp"
            else load_training_specs("cea15_two_crates")["overhead"])
    field = Field(WIDTH, HEIGHT, aisles=(AISLE_Y,), aisle_width=AISLE_W) if j.aisle else Field(WIDTH, HEIGHT)
    blocks = BlocksSpec(j.kind, at=SPOTS["vsp" if j.training == "vsp" else "shelf", j.aisle, j.kind]) if j.kind else None
    spot = {"": None, "row": "row_end", "sub": "subblock", "fixed": "fixed"}[j.depot]
    place = DepotSpec(spot, AREA if spot == "subblock" else 0.0, j.line) if spot else None
    robots = j.n if j.method in (F1, F2) else 1 if j.team else 2
    return Condition(name=j.part, scale="小", field=field, N=j.n, R=robots, training=spec, blocks=blocks, depot=place), phys


class Kg:
    """房と質量の見張り（見るだけ）。外れは bad に足す: 総量が変わった・同じ房が 2 か所にある・摘み終えた房がまた列に
    入った・手放した量が、畝 + 荷台 + 運搬車 + 拠点と合わない。初めの 1 回（動く前）で、畑の総量を控える。

    房は、空いている単位・作業者の列（今の房から先）・手押し運搬車の組の列（だれも取っていない房）のどれか 1 か所にある。
    今の房の残りは、その人の相で決まる（歩いている間は全量、摘んでいる間は残り）。拠点を動かしている人と、運搬車の往復を
    待っている人は、戻る時の相で見る。"""

    def __init__(self, bad: list) -> None:
        self.bad = bad
        self.total: float | None = None
        self.tails: dict = {}
        self.n_open, self.free = -1, 0.0
        self.seqs: list | None = None
        self.ids: set[int] | None = None

    def _rest(self, key, seq: tuple, i: int) -> float:
        """列 seq の、i 番目から先の質量（後ろからの和は、列が替わった時だけ作り直す）。"""
        got = self.tails.get(key)
        if got is None or got[0] is not seq:
            acc = [0.0]
            for b in reversed(seq):
                acc.append(acc[-1] + b.mass)
            got = self.tails[key] = (seq, acc[::-1])
        return got[1][min(i, len(seq))]

    def _left(self, w: World, pid: int) -> float:
        p = w.pickers[pid]
        if p.i >= len(p.seq):
            return 0.0
        phase = p.phase
        if phase is P.DEPOT_PUSH:
            phase = w.depot_run.resume
        elif w.carts:
            phase = handcart.cart(w, pid).back.get(pid, phase)
        return (p.seq[p.i].mass if phase is P.MOVING else p.pick_left) + self._rest(pid, p.seq, p.i + 1)

    def __call__(self, w: World, t: float) -> None:
        units = [u for u, taken in zip(w.board.units, w.board.taken) if not taken] if w.board is not None else []
        if len(units) != self.n_open:
            self.n_open, self.free = len(units), sum(b.mass for u in units for b in u.bunches)
        lines = [((c.k, i), line, c.nxt[i]) for c in w.carts for i, line in enumerate(c.lines)]
        total = (self.free + sum(self._rest(*x) for x in lines)
                 + sum(self._left(w, i) + p.crate_kg + p.held_kg + p.carried_kg for i, p in enumerate(w.pickers)))
        if self.total is None:
            self.total = total
        if abs(total - self.total) > 1e-6:
            self.bad.append((t, None, f"総量が変わった {total}"))
        out = (sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + sum(c.kg for c in w.carts)
               + w.delivered_kg)
        if abs(out - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            self.bad.append((t, None, f"手放した量と合わない {out}"))
        seqs = [p.seq for p in w.pickers] + [line for _k, line, _i in lines]
        if self.seqs is None or len(seqs) != len(self.seqs) or any(a is not b for a, b in zip(seqs, self.seqs)):
            ids = [id(b) for p in w.pickers for b in p.seq[p.i:]] + [id(b) for u in units for b in u.bunches]
            ids += [id(b) for _k, line, i in lines for b in line[i:]]
            if len(ids) != len(set(ids)):
                self.bad.append((t, None, "同じ房が 2 か所にある"))
            if self.ids is not None and not set(ids) <= self.ids:
                self.bad.append((t, None, "摘み終えた房が、また列に入った"))
            self.ids, self.seqs = set(ids), seqs


class DepotWatch:
    """拠点の見張り（見るだけ）。計画 §2 の要件を、sim_rt.depot と別の出し方で毎 tick 見る。外れは bad に足す。

    見る物: 拠点が置く線の上の、道の線の上にいる・押し始めた tick にだけ動く／呼ぶ・呼ばない、呼ばれる人（いちばん近い人。
    2〜3 人組の運搬車を押す役は除く）、行き先（今摘んでいる畝）が決まりのとおり／押す人は摘まず、手元の物も変わらない／
    閉じている間は、台も人も降ろさない／追従の台は、押しに行った相手に付いて行かない・付くまでは自分の速さで走る。
    """

    def __init__(self, bad: list, j: Job, phys) -> None:
        self.bad, self.j = bad, j
        self.vsp, self.rw = j.training == "vsp", WIDTH / ROWS[j.training]
        self.y = AISLE_Y if j.line == "aisle" else 0.0
        self.step_m = phys.robot.speed * j.dt
        self.old: dict | None = None
        self.sites: dict[int, tuple[int, list[float]]] = {}   # 組 →（入った場所の数, その場所に入った時の房の x）
        self.n_closed = 0                              # 閉じている拠点の前で待っている主体がいた tick の数（記録）

    def _lane_x(self, xs: list[float]) -> float:
        """房の x の集まりの、面した道の中央（偶数なら小さい方）の x。道は、垣根がいちばん近い通路の中心、棚は畝の中心。"""
        lanes = sorted(round(x / self.rw) if self.vsp else math.floor(x / self.rw) for x in xs)
        k = lanes[(len(lanes) - 1) // 2]
        return k * self.rw if self.vsp else (k + 0.5) * self.rw

    def want(self, w: World) -> float | None:
        """拠点を置きたい x。作業者（手押しは組）の、今の房（組は、いる場所の房）の道の中央か、実の残る最小の畝の帯。"""
        now, rest = [], []                             # 今の房の x（道を決める）・まだ摘む房の x（帯を決める）
        if w.carts:
            for c in w.carts:
                if c.n_places != self.sites.get(c.k, (0,))[0]:   # 新しい場所に入った
                    self.sites[c.k] = (c.n_places, [b.x for line in c.lines for b in line[:1]])
                xs = self.sites.get(c.k, (0, []))[1]
                if xs and any(w.pickers[q].phase is not P.DONE for q in c.members):
                    now.append(xs[0])
                    rest += xs
        else:
            for p in w.pickers:
                if p.phase is not P.DONE and p.seq:
                    k = min(p.i, len(p.seq) - 1)
                    now.append(p.seq[k].x)
                    rest += [b.x for b in p.seq[k:]] if self.j.mode == "zone" and self.j.depot == "sub" else [p.seq[k].x]
        if self.j.depot == "fixed" or not (now or self.j.depot == "sub"):
            return None
        if self.j.depot == "row":
            return self._lane_x(now)
        if w.board is not None:
            rest += [u.bunches[0].x for u, taken in zip(w.board.units, w.board.taken) if not taken]
        if not rest:
            return None
        return STOPS[self.j.training][math.floor(min(rest) / self.rw) * 3 // ROWS[self.j.training]]

    def __call__(self, w: World, t: float) -> None:
        run, (x, y) = w.depot_run, w.field.depot
        self.want(w)                                   # 組が入った場所を、毎 tick 控える
        t0, bad, o = t - self.j.dt, self.bad, self.old
        off = 0.0 if self.vsp else 0.5
        if y != self.y or (x != 0.0 if self.j.depot == "fixed" else abs(x / self.rw - off - round(x / self.rw - off)) > 1e-6):
            bad.append((t, None, f"拠点が、置く線の上の、道の線の上にない {(x, y)}"))
        pushing = [i for i, p in enumerate(w.pickers) if p.phase is P.DEPOT_PUSH]
        if pushing != ([run.pusher] if run.stage else []):
            bad.append((t, None, f"押す人と相が合わない {run.stage} {run.pusher} {pushing}"))
        if o is not None:
            self._moved(w, t, o, x)
            closed = o["t"] > 0.0 and run.ready_at <= t0 + EPS and (run.stage == "ready" or run.open_at >= t - EPS)
            if closed:                                 # この tick の間、ずっと閉じていた
                if [r.n_tours for r in w.robots] != o["tours"]:
                    bad.append((t, None, "閉じている拠点で、台が降ろした"))
                first = run.ready_at > t0 - self.j.dt + EPS   # 押す人が着いた次の tick: 前の tick から持ち越した秒の分は、先に着いた
                for i, p in enumerate(w.pickers):
                    if p.self_kg != o["self_kg"][i] and not (first and o["credit"][i] > EPS):
                        bad.append((t, i, "閉じている拠点で、人が降ろした"))
            self.n_closed += closed and (any(r.phase is R.TO_DEPOT and r.pos == (x, y) for r in w.robots) or any(
                p.phase is P.SELF_TO_DEPOT and p.pos == (x, y) for p in w.pickers))
            for i in pushing:
                p = w.pickers[i]
                if (p.i, p.pick_left, p.crate_kg, p.held_kg, p.carried_kg) != o["hand"][i]:
                    bad.append((t, i, "拠点を動かしている人が、摘んだか、手元の物が変わった"))
            for rid, r in enumerate(w.robots):
                if not o["attached"][rid] and geometry.distance(o["robots"][rid], r.pos) > self.step_m + 1e-6:
                    bad.append((t, rid, f"付いていない台が、台の速さより速く動いた {o['robots'][rid]} {r.pos}"))
        for rid, r in enumerate(w.robots):
            if r.mate is not None and r.attached and r.mate in pushing and w.pickers[r.mate].pos != run.home:
                bad.append((t, rid, "拠点を動かしに行った相手に、付いている"))
        self.old = dict(t=t, x=x, stage=run.stage, tours=[r.n_tours for r in w.robots],
                        self_kg=[p.self_kg for p in w.pickers], credit=[p.credit_s for p in w.pickers],
                        hand=[(p.i, p.pick_left, p.crate_kg, p.held_kg, p.carried_kg) for p in w.pickers],
                        robots=[r.pos for r in w.robots], attached=[r.attached for r in w.robots],
                        people=[(p.phase, p.pos, p.crate_kg) for p in w.pickers],
                        want=self.want(w) if run.stage == "" else None)

    def _moved(self, w: World, t: float, o: dict, x: float) -> None:
        """前の tick の終わり（= この tick の頭）の様子 o から、呼ぶ・動かす判断を見る。"""
        run, bad = w.depot_run, self.bad
        if x != o["x"] and not (o["stage"] == "ready" and x == run.dest_x):
            bad.append((t, None, f"押す人が着いていないか、行き先でない所へ、拠点が動いた {o['x']} {x}"))
        if o["stage"] != "":
            return
        drivers = {c.members[0] for c in w.carts if len(c.members) > 1}
        can = [i for i, (phase, _pos, kg) in enumerate(o["people"])
               if phase in (P.PICKING, P.MOVING) and i not in drivers and kg < w.box_kg - EPS]
        due = o["want"] is not None and abs(o["want"] - o["x"]) > EPS and bool(can)
        if due != (run.stage != ""):
            bad.append((t, None, f"押す人を呼ぶ・呼ばないが、決まりと違う {o['want']} {o['x']} {run.stage}"))
        elif due:
            near = min(can, key=lambda i: (geometry.field_distance(o["people"][i][1], (o["x"], self.y), w.field.H,
                                                                   w.lane_pitch), i))
            if (run.pusher, run.resume, run.home) != (near, *o["people"][near][:2]):
                bad.append((t, run.pusher, f"呼ばれた人が、いちばん近い人 {near} でないか、戻る所・戻る相が違う"))
            if abs(run.dest_x - o["want"]) > EPS:
                bad.append((t, run.pusher, f"行き先が、今摘んでいる畝の前でない {run.dest_x} {o['want']}"))


class CartWatch:
    """手押し運搬車の見張り（見るだけ）: 中身は容量まで・運搬車が無い間、組の人は待つ（拠点を動かしている人を除く）・
    2〜3 人組で拠点を動かすのは、運搬車を押す役でない人。"""

    def __init__(self, bad: list) -> None:
        self.bad = bad

    def __call__(self, w: World, t: float) -> None:
        for c in w.carts:
            driver, rest = w.pickers[c.members[0]], [w.pickers[q] for q in c.members[1:]]
            if not -EPS <= c.kg <= c.cap_kg + EPS:
                self.bad.append((t, c.k, f"運搬車の中身が、容量を超えた {c.kg}"))
            if c.away != (driver.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN)):
                self.bad.append((t, c.k, "往復の印と、押す役の相が合わない"))
            if c.away and any(p.phase not in (P.WAITING, P.DONE, P.DEPOT_PUSH) for p in rest):
                self.bad.append((t, c.k, "運搬車が無い間に、組の人が動いた"))
            if any(p.phase in (P.SELF_TO_DEPOT, P.SELF_RETURN) for p in rest) or (rest and driver.phase is P.DEPOT_PUSH):
                self.bad.append((t, c.k, "押す役でない人が運搬車を押したか、押す役の人が拠点を動かした"))


class GroupWatch:
    """区域固定の見張り（見るだけ）: 台は、自分の組の人だけへ向かう。組が替わった回数（n）も数える。"""

    def __init__(self, bad: list) -> None:
        self.bad, self.n, self.old = bad, 0, None

    def __call__(self, w: World, t: float) -> None:
        if self.old is not None:
            self.n += sum(a != b for a, b in zip(self.old, w.groups))
        self.old = w.groups
        for rid, r in enumerate(w.robots):
            if w.groups and r.phase is R.TO_PICKUP and r.serving is not None and w.groups[r.serving] != rid:
                self.bad.append((t, rid, f"ほかの組の人 {r.serving} へ向かっている"))


def run_job(j: Job, make=setup, watch=DepotWatch) -> dict:
    """1 試行。make は条件と物理の作り方、watch は拠点の見張り（cea15 F25-1 が、混雑の世界の物に差し替える）。"""
    cond, phys = make(j)
    pol, bad = get_policy(j.method), []
    t0 = time.perf_counter()
    w = runner.build_world(cond, phys, u=0.1, seed=j.seed, harvest_mode=j.mode, grouped=getattr(pol, "grouped", False))
    depot.check_policy(w, pol)                         # runner.run_condition_world と同じ順
    helping.check(w, phys, pol)
    runner.check_blocks(cond, w, phys, pol)
    agents.check_carry(w, phys)
    runner.check_traffic_policy(w, pol)
    handcart.check(w, phys, pol)
    haul.check(w, phys, pol)
    remote.check(w, phys, pol)
    n_seatless = sum(not p.seq for p in w.pickers)     # 初めに畝を取れなかった人
    shape, kg, groups = Shape(bad, phys.picker.walk_speed_mean * j.dt), Kg(bad), GroupWatch(bad)
    spot = watch(bad, j, phys) if j.depot else None
    probes = [shape, kg, groups, CartWatch(bad), *([spot] if spot else []), *([BlockProbe(bad)] if j.kind else [])]
    mon = Monitor(rules_from(w, phys), dt=j.dt, visits=j.method == "round_robin") if j.traffic else None
    c, erec = Clock(dt=j.dt), CrateEventRecorder()
    erec.capture(w, c.t)
    for probe in (kg, groups, *([spot] if spot else []), *([mon] if mon else [])):
        probe(w, c.t)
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
    if w.depot_run is not None and w.depot_run.stage:
        bad.append((c.t, w.depot_run.pusher, "拠点を動かしている途中で、終わった"))
    if mon is not None:
        mon.finish(w)
    seen = mon.summary() if mon is not None else {}
    m = metrics(w, c, erec.events)
    return {**asdict(j), "R": cond.R, "stalled": int(engine.stalled(w)), "timeout": int(not engine.done(w)),
            "n_bad": len(bad), "bad_first": repr(bad[:3]), "n_hard": sum(int(seen.get(k, 0)) for k in HARD),
            "n_load": shape.n_load, "n_drop": w.n_dropped, "n_out": sum(p.n_step_out for p in w.pickers),
            "n_seatless": n_seatless, "n_no_pick": sum(p.phase_s[P.PICKING] <= EPS for p in w.pickers),
            "n_regroup": groups.n, "n_closed": spot.n_closed if spot else 0,
            "field_kg": want, **{f"mon_{k}": seen.get(k, "") for k in HARD + READ},
            "mon_first": repr(seen.get("first", ""))[:2000], "wall_s": round(time.perf_counter() - t0, 1),
            **{f.name: getattr(m, f.name) for f in fields(Metrics) if f.name != "stalled"}}


def try_job(j: Job) -> dict:
    """1 試行。途中で落ちたら、条件と理由だけの行を返す（ほかの試行の結果を失わない）。"""
    try:
        return {"error": "", **run_job(j)}
    except Exception as e:                             # noqa: BLE001  どの落ち方も、外れとして表に残す
        return {"error": f"{type(e).__name__}: {e}", **asdict(j)}


PARTS = {"carrier": (carrier, 64), "other": (other, 82), "dt": (dt, 12)}


def jobs_of(name: str) -> list[Job]:
    make, n = PARTS[name]
    jobs = make()
    assert len(jobs) == len(set(jobs)) == n, (name, len(jobs), len(set(jobs)))
    if name == "dt":                                   # 比べる相手（刻み 0.5 s）が、必ずある
        assert {replace(j, dt=0.5) for j in jobs} <= {*carrier(), *other()}
    return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PARTS:
        raise SystemExit("usage: run_cea27_f27.py carrier | other | dt")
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
