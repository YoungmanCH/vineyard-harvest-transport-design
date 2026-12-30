"""Decision page: choose the cheapest harvest-transport design of one field with the mathematical model of the paper.

The model (model/), the cost definition (pick6.py) and the set of designs (run_final_a.py) are the files of this repository, read as they are.
run_final_a.py also imports the simulator. The page does not run the simulator, so stand_ins() puts empty modules in its place.

  import tool; tool.stand_ins(); tool.evaluate(dict(tool.DEFAULT, W=100, H=150))
"""
import sys
import types

BASE_YIELD = {"overhead": 1.6, "overhead_nocross": 1.6, "vsp": 1.3}      # kg/m2 at yield_x = 1 (params/cea09_pair/training/*.yaml)
NAMES = {"run_cea14_cart_transport": (), "run_cea18_handcart": (), "run_cea12_help_harvest": ("level_setup",), "src": (), "src.config": (),
         "src.config.loader": ("load_setup",), "src.config.schema": ("TrafficParams",), "src.domain": (), "src.domain.models": (),
         "src.domain.condition": ("BlocksSpec", "Condition", "CropSpec", "DepotSpec"), "src.domain.models.field": ("Field",), "src.experiment": (),
         "src.experiment.kappa_sweep": ("tree_setup",), "src.sim_rt": (), "src.sim_rt.engine": (), "src.sim_rt.runner": ("_lognormal_rates",),
         "src.sim_rt.policy": ("get_policy",)}
LOAD = {("self1", "kg10"): 1, ("self1", "kg20"): 1, ("self2", "kg10"): 2, ("handcart", "kg10"): 5, ("handcart", "kg20"): 4, ("cart_wait", "kg10"): 10, ("cart_wait", "kg20"): 5,
        ("cart_near", "kg10"): 10, ("cart_near", "kg20"): 5}                 # crates carried at once by the means without robots (fitted.geo)
STAGES = ("manual", "mechanised", "automated")
STAGE_OF = {"人力": "manual", "機械化": "mechanised", "自動化": "automated"}   # pick6.STAGE
KINDS = ("self", "handcart", "cart", "remote", "follow", "hand", "mech")   # pick6.KINDS: the means that can be left out
DEPOTS = {"best": ("corner", "move"), "corner": ("corner",), "move": ("move",)}   # the collection point: the cheaper of the two, a corner, or moved every 0.5 ha
MOVE_FROM_HA = 1.0                                                         # run_final_a.MOVE_FROM_M2: the collection point is moved only in fields of this size or larger
MAX_PEOPLE = 20                                                            # the largest crew of the experiments
DUE_MAX = 80.0                                                             # the completion deadline of the experiments [h]

# Limits accepted by the page = ranges of the conditions of the experiments (spacing depends on the training system)
RANGE = {"W": (40, 200), "H": (25, 155), "yield_kg_m2": {"overhead": (0.96, 2.56), "overhead_nocross": (0.96, 2.56), "vsp": (0.78, 2.08)},
         "spacing": {"overhead": (2.5, 6.0), "overhead_nocross": (2.5, 6.0), "vsp": (2.0, 3.5)}, "rate_kg_h": (30, 170), "people": (1, MAX_PEOPLE),
         "due_h": (10, DUE_MAX), "fee": (0, 100000), "wage": (1, 100000), "price": (0, 100000), "saving": (0, 50)}
DEFAULT = dict(W=100.0, H=50.0, training="overhead", spacing=4.0, yield_kg_m2=1.6, rate_kg_h=70.0, crates=("kg10", "kg20"), people=20, crew="upto", due_h=80.0,
               fee=100.0, wage=1177.0, price=100.0, depot="best", kinds=KINDS, fee_step=10, saving=0.0)
# wage, fee and price are in one currency, whichever it is: the designs depend only on their ratios. fee_step: interval of the fee in "curve"
# saving: rent only if the cost is lower by this share [%] or more; it changes the fee limit only


def stand_ins():
    """Empty modules in place of the simulator. A name used by mistake stops with an error."""
    def stop(name):
        def f(*_, **__): raise RuntimeError(f"the simulator is not part of the page: {name}")
        return f
    for name, items in NAMES.items():
        m = types.ModuleType(name); m.__path__ = []
        for x in items: setattr(m, x, stop(f"{name}.{x}"))
        sys.modules[name] = m
    for name in NAMES:
        up, _, last = name.rpartition(".")
        if up: setattr(sys.modules[up], last, sys.modules[name])
    sys.modules["src.config.loader"].load_training_specs = lambda _: {k: types.SimpleNamespace(crop_yield=y) for k, y in BASE_YIELD.items()}


def outside(q):
    """Names of the inputs outside the conditions of the experiments, with the limits."""
    out = {}
    for k, lim in RANGE.items():
        lo, hi = lim[q["training"]] if isinstance(lim, dict) else lim
        if not lo - 1e-9 <= q[k] <= hi + 1e-9: out[k] = (lo, hi)
    rows = int(q["W"] / q["spacing"] + 1e-9) * (2 if q["training"] == "vsp" else 1)                           # the scope of the model: pickers <= rows (sides of rows in hedgerows)
    if "people" not in out and q["crew"] == "all" and q["people"] > rows: out["people"] = (1, rows)
    if q["depot"] == "move" and q["W"] * q["H"] < MOVE_FROM_HA * 1e4: out["depot"] = (MOVE_FROM_HA, None)
    if not set(q["kinds"]) & set(KINDS): out["kinds"] = (1, len(KINDS))
    return out


def options(q, late=False):
    """The designs of the field: (field, kind, design, load) -> (meets the limits, a, b), and the rows with the model values. Cost = a x wage + b x fee.
    crew = "all": everybody available works. crew = "upto": the crew may be smaller. late = True: also the designs whose picking alone takes longer than the deadline, with everybody working."""
    import fee as F, model as M, pick6 as P, run_final_a as A
    f = A.Farm("web", float(q["W"]), float(q["H"]), q["training"], float(q["spacing"]), q["yield_kg_m2"] / BASE_YIELD[q["training"]], q["rate_kg_h"] / 20.0)
    top, all_in = int(q["people"]), late or q["crew"] == "all"; fits = lambda kind, d: kind in q["kinds"] and (P.people(kind, d, False) == top if all_in else P.people(kind, d, False) <= top)
    old = A.PEOPLE, A.ROBOTS, A.PICK_LIMIT_H, F.DUE
    try:
        A.ROBOTS = tuple(sorted({n for n in old[1] if n <= top} | {top}))                                      # the levels of the experiments, and the people available
        A.PEOPLE = tuple(range(1, top + 1)) if all_in else A.ROBOTS
        if late: A.PICK_LIMIT_H = float("inf")
        F.DUE = float(q["due_h"]); v0 = A.Var("web")
        keys = [(f, d, v.kappa, v.body) for d in A.designs() if d.crate in q["crates"] and d.depot in DEPOTS[q["depot"]] and any(fits(k, d) for k in P.kinds(d.way)) for v in A.loads(d, v0) if A.runs(f, d, v)]
        if keys: keys = [k for k, ok in zip(keys, M.inside(F.table(keys))) if ok]                               # the scope of the model: pickers <= rows
        rows = F.rows(keys) if keys else {}
        opt = {x: o for x, o in F.options(rows, lambda r: r.hours, True).items() if fits(x[1], x[2])}
    finally:
        A.PEOPLE, A.ROBOTS, A.PICK_LIMIT_H, F.DUE = old
    return f, opt, rows


_last = {}


def _options(q, late=False):
    """The same field with another wage, fee or price is not calculated again."""
    key = late, *(tuple(q[k]) if k in ("crates", "kinds") else q[k] for k in ("W", "H", "training", "spacing", "yield_kg_m2", "rate_kg_h", "crates", "people", "crew", "due_h", "depot", "kinds"))
    if key not in _last:
        if len(_last) > 8: _last.clear()
        _last[key] = options(q, late)
    return _last[key]


def evaluate(q):
    """The answer for one field: the cheapest design of each stage at the fee, the fee limit with the numbers of its formula, and the smallest crew of each stage."""
    import fee as F, pick6 as P, run_final_a as A, validate as V
    q = {**DEFAULT, **q}; bad = outside(q)
    if bad: return {"outside": bad}
    wage, due, old = float(q["wage"]), float(q["due_h"]), P.WAGE
    stage = lambda x: STAGE_OF[P.STAGE[x[1]]]
    try:
        P.WAGE = wage; f, opt, rows = _options(q); kg = (f.W / f.spacing + 1e-9) // 1 * f.spacing * f.H * q["yield_kg_m2"]     # fitted.geo: C x crate size
        def show(x, opt, rows):
            _, kind, d, k = x; ok, a, b = opt[x]; r = rows[f, d, k][0]; fee = V.price(kind, q["fee"]) * wage; done = min(1.0, due / r.hours); vary = F.Z * A.U / d.N ** .5      # fee.options: allowance for the variation of the picking rate
            return dict(design=(d.way, d.crate, d.N, d.R, d.depot, k), kind=kind, way=d.way, crate=d.crate, pickers=d.N, machines=d.N if kind == "handcart" else 0 if kind == "self" else d.R, depot=d.depot,
                        load=LOAD.get((d.way, d.crate), k), people=P.people(kind, d, False), hours=float(r.hours),
                        dwell_h=float(r.wait_h), person_h=float(a), machine_h=float(b), labour=float(a * wage), rent=float(b * fee), cost=float(a * wage + b * fee), ok=bool(ok), done=float(done),
                        vary=vary, time="ok" if r.hours * (1 + vary) <= due else "tight" if r.hours * (1 - vary) <= due else "late", dwell_ok=bool(r.wait_h <= F.HOLD))
        stages = {}
        for s in STAGES:
            mine = {x: o for x, o in opt.items() if stage(x) == s}; got = V.best(mine, f, q["fee"])
            stages[s] = dict(best=got and show((f, *got), opt, rows), fewest=min((P.people(x[1], x[2], False) for x, o in mine.items() if o[0]), default=None))
        means = {k: V.best({x: o for x, o in opt.items() if x[1] == k}, f, q["fee"]) for k in P.KINDS}; means = {k: show((f, *v), opt, rows) for k, v in means.items() if v}
        whole = V.best(opt, f, q["fee"]); out = dict(outside={}, best=whole and show((f, *whole), opt, rows), stage=whole and stage((f, *whole)), stages=stages, means=means, designs=len(opt), kg=kg, area_ha=f.W * f.H / 1e4)
        # no design of the stage meets the limits: the fastest one, with everybody working
        if not all(stages[s]["best"] for s in ("manual", "automated")):
            _, o2, r2 = _options(q, late=True)
            for s in STAGES:
                mine = [x for x in o2 if stage(x) == s]
                if mine and not stages[s]["best"]: stages[s]["late"] = show(min(mine, key=lambda x: (r2[f, x[2], x[3]][0].wait_h > F.HOLD, r2[f, x[2], x[3]][0].hours, str(x))), o2, r2)
        auto = [(o[1] * wage, o[2]) for x, o in opt.items() if o[0] and stage(x) == "automated"]
        out["curve"] = [[y, min(a + b * y for a, b in auto)] for y in (i * q["fee_step"] for i in range(101))] if auto else []        # the lowest cost of the automated stage at each fee
        return out | dict(limit=fee_limit(opt, stage, wage, show, rows, q), short=short_limit(stages, opt, stage, q, kg, show, rows))
    finally:
        P.WAGE = old


def fee_limit(opt, stage, wage, show, rows, q):
    """The fee [yen/h] below which automation is the cheapest: the largest (H0 - H1) x wage / machine hours over the automated designs (the adoption threshold fee of the paper; the design is chosen again at that fee).
    The remotely operated carrier pays the same fee and one operator each, so it is never cheaper than the robot of the same design, and it does not move this value. None when either side has no design within the limits.
    With a required saving, H0 x wage is multiplied by (1 - saving): at the limit, automation costs exactly that much less.
    When that robot (hand) is left out, the carrier can be the cheapest way without robots. It pays the fee too, so there is no single limit: None."""
    ref = min(((o[1], str(x[2]), x) for x, o in opt.items() if o[0] and stage(x) != "automated" and x[1] != "remote"), default=None)
    if ref is None: return None
    highest = lambda h0: max((((h0 - o[1]) / o[2] * wage, str(x[2]), x) for x, o in opt.items() if o[0] and stage(x) == "automated"), default=None)
    top = highest(ref[0])
    if top and "hand" not in q["kinds"]:
        at = min(q["fee"], top[0]) / wage
        if any(o[1] + o[2] * at < ref[0] for x, o in opt.items() if o[0] and x[1] == "remote"): return None
    if q["saving"]: top = highest(ref[0] * (1 - q["saving"] / 100))
    return top and dict(fee=float(top[0]), without=show(ref[2], opt, rows), robot=show(top[2], opt, rows))


def short_limit(stages, opt, stage, q, kg, show, rows):
    """When the crew cannot finish in time without robots but can with them: the largest fee [yen/h] = (value of the grapes that would be left + wage x (H0 - H1)) / machine hours.
    H0: everybody works without robots until the deadline. The harvested amount is taken as proportional to time, as in the paper."""
    old = min((stages[s]["late"] for s in ("manual", "mechanised") if "late" in stages[s]), key=lambda r: r["hours"], default=None)
    if any(stages[s]["best"] for s in ("manual", "mechanised")) or not stages["automated"]["best"] or old is None: return None
    if old["kind"] == "remote" and set(q["kinds"]) != set(KINDS): return None       # the carrier pays the fee too
    auto = [(x, o) for x, o in opt.items() if o[0] and stage(x) == "automated"]; due = q["due_h"]
    def top(pace):                                                                  # pace: the hours relative to the estimate, for both ways (the same people)
        t0 = old["hours"] * pace; left = kg * (1 - min(1.0, due / t0)); h0 = old["people"] * min(t0, due)
        fee, _, x = max(((left * q["price"] + (h0 - o[1] * pace) * q["wage"]) / (o[2] * pace), str(x[2]), x) for x, o in auto)
        return float(fee), float(left), float(h0), x
    fee, left, h0, x = top(1.0); vary = old["vary"]
    return dict(fee=fee, left_kg=left, worth=left * q["price"], person_h0=h0, without=old, robot=show(x, opt, rows), vary=vary, slow=top(1 + vary)[0], fast=top(1 - vary)[0])


def crew_needed(q):
    """The smallest number of people who can finish in time (up to 20): by hand cart (by hand when hand carts are left out), and by robots with the loading and unloading mechanism (robots loaded by people when those are left out).
    None when 20 are not enough. *_by: the means that were counted; None when all of them are left out."""
    import fee as F, model as M, pick6 as P, run_final_a as A
    q = {**DEFAULT, **q}; f = A.Farm("web", float(q["W"]), float(q["H"]), q["training"], float(q["spacing"]), q["yield_kg_m2"] / BASE_YIELD[q["training"]], q["rate_kg_h"] / 20.0)
    has = set(q["kinds"]).__contains__
    manual = next((k for k in ("handcart", "self") if has(k)), None); robots = {k for k in ("follow", "mech") if has(k)} or {k for k in ("hand",) if has(k)}
    v0, old, levels = A.Var("web"), F.DUE, range(1, MAX_PEOPLE + 1)
    def designs(depot, c, n):
        if manual == "handcart": yield A.Design("handcart", c, n, 0, depot)
        if manual == "self": yield from (A.Design(w, c, n, 0, depot) for w in ("self1", "self2") if (w, c) in LOAD)
        if "follow" in robots: yield A.Design("follow_f2", c, n, n, depot)
        for k in ("mech", "hand"):
            if k in robots: yield from (A.Design(k, c, n, r, depot) for r in A.ROBOTS if r <= n)
    keys = [(f, d, v.kappa, v.body) for depot in DEPOTS[q["depot"]] for c in q["crates"] for n in levels for d in designs(depot, c, n) for v in A.loads(d, v0) if A.runs(f, d, v)]
    keys = [k for k, ok in zip(keys, M.inside(F.table(keys))) if ok] if keys else []
    try:
        F.DUE = float(q["due_h"]); opt = F.options(F.rows(keys), lambda r: r.hours, True) if keys else {}
    finally:
        F.DUE = old
    few = lambda kinds: min((x[2].N for x, o in opt.items() if o[0] and x[1] in kinds), default=None)
    return dict(manual=few({manual}), automated=few(robots), manual_by=manual, automated_by="hand" if "hand" in robots else "mech" if robots else None)
