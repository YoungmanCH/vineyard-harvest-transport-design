"""One field in the browser: run the simulator of this repository with a slanted far edge, a chosen collection point, a chosen starting point and impassable spots.

The simulator (src/), the conditions (run_final_a.py) and the cost (pick6.py) are read as they are. With a rectangular field and everything at the corner, nothing is wrapped, and the values are those of run_final_a.run_one.
"""
import dataclasses
import json
from contextlib import contextmanager

BASE_YIELD = {"overhead": 1.6, "overhead_nocross": 1.6, "vsp": 1.3}      # kg/m2 at yield_x = 1
FRAMES = 900                                                             # upper limit of the recorded instants
CELL = 2.0                                                               # m, length of one drawn piece of a row


class Refused(ValueError):
    """A combination that cannot be simulated. The argument is the key of the sentence shown on the page."""


def edge(q, x):
    """Length of the rows at x [m]: a straight line from the left side to the right side of the field."""
    return q["H"] + (q["H_right"] - q["H"]) * min(max(x / q["W"], 0.0), 1.0)


@contextmanager
def slanted(q, wrap):
    """While the world is built and run: no grapes beyond the far edge, and rows are changed at the far edge between the two rows."""
    if not wrap:
        yield
        return
    from src.domain import geometry, layout
    from src.domain.models.planting import Planting
    from src.domain.models.vine import Vine
    old = geometry.field_distance, geometry.field_path, layout.build_planting
    far = lambda p1, p2: max(edge(q, p1[0]), edge(q, p2[0]), p1[1], p2[1])          # the edge is straight, so the largest value is at an end

    def height(p1, p2, lanes, cross_rows):
        h = far(p1, p2)
        if geometry._has_blocks(lanes) and not cross_rows:                          # a detour can leave the range between the two points
            for _ in range(3):
                path = old[1](p1, p2, h, lanes) if geometry.reachable(p1, h, lanes) else (p1, p2)
                more = max([h, *(edge(q, x) for x, y in path if y >= h - 1e-9)])
                if more <= h: break
                h = more
        return h

    def distance(p1, p2, _h, lanes=0.0, *, cross_rows=False):
        return old[0](p1, p2, height(p1, p2, lanes, cross_rows), lanes, cross_rows=cross_rows)

    def path(p1, p2, _h, lanes=0.0, *, cross_rows=False):
        return old[1](p1, p2, height(p1, p2, lanes, cross_rows), lanes, cross_rows=cross_rows)

    def planting(cond, lines):
        full, out = old[2](cond, lines), []
        for v in full.vines:
            kept = tuple(b for b in v.bunches if b.y <= edge(q, b.x))
            if kept: out.append(Vine(v.x, v.y, kept))
        return Planting(tuple(out), full.lane_xs)
    geometry.field_distance, geometry.field_path, layout.build_planting = distance, path, planting
    try:
        yield
    finally:
        geometry.field_distance, geometry.field_path, layout.build_planting = old


def rows_of(q):
    return int(q["W"] / q["spacing"] + 1e-9)


def lanes_of(q):
    """Centers of the lanes where machines run [m]: the row centers under overhead trellises, the alleys in hedgerows."""
    n = rows_of(q); w = q["W"] / n
    return [k * w for k in range(n + 1)] if q["training"] == "vsp" else [(k + 0.5) * w for k in range(n)]


def spot(q, s):
    """(x, y) of a place on an edge. s = {"x": m, "side": "near" | "far"}. The left near corner stays at (0, 0), as in the paper."""
    x = float(s["x"])
    if s["side"] == "near" and x <= 1e-9: return 0.0, 0.0
    x = min(lanes_of(q), key=lambda c: abs(c - x))
    return x, 0.0 if s["side"] == "near" else edge(q, x)


DEFAULT = dict(W=100.0, H=50.0, H_right=None, training="overhead", spacing=4.0, yield_kg_m2=1.6, rate_kg_h=70.0, crate="kg20", people=5, way="handcart", robots=1, load=2,
               depot={"x": 0.0, "side": "near"}, start=None, move=False, block_kind="robot", blocks=[], rep=0)


def setup(q):
    """The inputs -> (farm, design, variant, condition, depot, start, rectangular)."""
    import run_final_a as A
    from src.domain.condition import BlocksSpec
    from src.domain.models.field import Field
    q = {**DEFAULT, **q}
    if q["H_right"] is None: q["H_right"] = q["H"]
    robots = 0 if q["way"] in ("handcart", "self1", "self2") else q["people"] if q["way"].startswith("follow") else int(q["robots"])
    f = A.Farm("web", float(q["W"]), float(max(q["H"], q["H_right"])), q["training"], float(q["spacing"]), q["yield_kg_m2"] / BASE_YIELD[q["training"]], q["rate_kg_h"] / 20.0)
    d = A.Design(q["way"], q["crate"], int(q["people"]), robots, "move" if q["move"] else "corner")
    v = A.Var("web", rep=int(q["rep"]), kappa=int(q["load"]))
    flat = abs(q["H"] - q["H_right"]) < 1e-9
    depot = spot(q, q["depot"]); start = spot(q, q["start"]) if q["start"] else depot
    if q["move"] and not (flat and depot == start == (0.0, 0.0)): raise Refused("move")
    cond = A.condition(f, d, v)
    if q["blocks"]:
        if q["way"] == "handcart": raise Refused("handcart_blocks")
        lanes = lanes_of(q); at = sorted({(min(range(len(lanes)), key=lambda k: abs(lanes[k] - b["x"])), float(b["y"])) for b in q["blocks"]})
        if any(not 0.5 <= y <= edge(q, lanes[k]) - 0.5 for k, y in at): raise Refused("block_edge")
        if q["block_kind"] == "both" and q["training"] != "overhead" and len({k for k, _ in at}) < len(at): raise Refused("block_two")
        if len({k for k, _ in at}) >= len(lanes): raise Refused("block_all")
        cond = dataclasses.replace(cond, blocks=BlocksSpec(q["block_kind"], at=tuple(at)))
    if start != (0.0, 0.0): cond = dataclasses.replace(cond, field=Field(f.W, f.H, depot=start))       # the crew takes the free row nearest to its starting point
    return q, f, d, v, cond, depot, start, flat


class Film:
    """Recorder of engine.run: reads the world only. Positions every `step` seconds of field time, and the time at which each piece of a row was last picked."""

    def __init__(self, total, say, watch=None):
        self.total, self.say, self.watch, self.step, self.next, self.t, self.frames, self.cells = total, say, watch, 10.0, 0.0, [], [], {}

    def capture(self, w, t):
        from src.sim_rt.state import P
        if self.watch: self.watch(w, t)
        for p in w.pickers:
            if p.phase is P.PICKING: self.cells[round(p.pos[0], 2), int(p.pos[1] / CELL)] = t
        if t + 1e-9 < self.next: return
        self.next += self.step; self.shot(w, t)
        if len(self.t) > FRAMES:                                                     # a long harvest: keep every second instant
            self.t, self.frames, self.step = self.t[::2], self.frames[::2], self.step * 2
            self.next = self.t[-1] + self.step
        if self.say and len(self.t) % 20 == 0: self.say(min(w.delivered_kg / self.total, 1.0), t / 3600)

    def shot(self, w, t):
        from src.sim_rt.state import P
        r1 = lambda a: round(float(a), 1)
        self.t.append(round(t, 1))
        self.frames.append(dict(p=[[r1(p.pos[0]), r1(p.pos[1]), 0 if p.phase is P.DONE else 1 if p.phase is P.PICKING else 2 if p.phase is P.WAITING else 3] for p in w.pickers],
                                r=[[r1(r.pos[0]), r1(r.pos[1]), r.bin_count] for r in w.robots], g=[[r1(c.pos[0]), r1(c.pos[1])] for c in w.ground],
                                d=[r1(w.field.depot[0]), r1(w.field.depot[1])], kg=round(float(w.delivered_kg))))


def run(q, say=None, watch=None, force_wrap=False):
    """One simulation. Same steps as src/sim_rt/runner.run_condition_world (adjacent rows)."""
    import run_final_a as A
    from src.sim_rt import agents, engine, handcart, haul, helping, remote, runner
    from src.sim_rt.clock import Clock
    from src.sim_rt.events import CrateEventRecorder
    from src.sim_rt.metrics import metrics
    from src.sim_rt.policy import get_policy
    from src.sim_rt.recorder import CompositeRecorder
    q, f, d, v, cond, depot, start, flat = setup(q)
    phys, policy = A.physics(d.way, d.crate, f.rate, v), get_policy(A.method(d, v))
    with slanted(q, force_wrap or not flat):
        w = runner.build_world(cond, phys, u=v.u, seed=A.seed_of(f, v), harvest_mode="adjacent", grouped=getattr(policy, "grouped", False))
        if depot != start:                                                           # the machines leave from the collection point
            w.field = dataclasses.replace(w.field, depot=depot)
            if not d.way.startswith("follow"):                                       # a following robot starts beside its picker
                for r in w.robots: r.pos = depot
        runner.check_depot_policy(w, policy); helping.check(w, phys, policy); runner.check_blocks(cond, w, phys, policy); agents.check_carry(w, phys)
        runner.check_traffic_policy(w, policy); handcart.check(w, phys, policy); haul.check(w, phys, policy); remote.check(w, phys, policy)
        total = sum(b.mass for u in w.board.units for b in u.bunches)
        cells = sorted({(round(b.x, 2), int(b.y / CELL)) for u in w.board.units for b in u.bunches})
        clock, erec, film = Clock(dt=phys.rt.dt), CrateEventRecorder(), Film(total, say, watch)
        engine.run(w, phys, policy, clock, phys.rt.max_time, recorder=CompositeRecorder([erec, film]))
        erec.finalize(w, clock.t); film.shot(w, clock.t)
        m = metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None))
    ok = bool(engine.done(w) and not m.stalled and abs(m.delivered_kg - total) < 1e-6)
    return dict(q=q, farm=f, design=d, ok=ok, total=total, m=dataclasses.asdict(m), film=film, cells=cells, world=w)


def answer(q, say=None):
    """What the page shows for one way of working: time, person-hours, machine-hours, walking distance and the film."""
    import pick6 as P
    try:
        r = run(q, say)
    except Refused as e:
        return {"refused": str(e)}
    if not r["ok"]: return {"refused": "unfinished"}
    m, d, film = r["m"], r["design"], r["film"]; hours = m["makespan_s"] / 3600; kind = P.kinds(d.way)[0]
    row = P.Row(r["farm"], d, 0, "", 0, hours, m["total_crates"], 0.0, True, 0.0, m["total_crates"] - m["n_self"])
    a, b = P.cost(kind, row, P.Mode(False, False))
    last = {c: round(t) for c, t in film.cells.items()}
    return dict(hours=hours, person_h=float(a), machine_h=float(b) if kind != "handcart" else 0.0, crates=m["total_crates"], kg=r["total"], machines=d.R, people=d.N,
                walk_km=sum(p.travel_m for p in r["world"].pickers) / d.N / 1000, t=film.t, frames=film.frames,
                cells=[[x, k * CELL, last.get((x, k), 0)] for x, k in r["cells"]], lanes=lanes_of(r["q"]))


def main(text, say=None):
    return json.dumps(answer(json.loads(text), say))
