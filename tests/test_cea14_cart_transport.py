"""cea14（乗り物で運ぶ）。計画 CEA/experiments/projects/14-cart-transport/plan.md §6.7。

1. 設定: 試行の数（§3.3 の 444）・水準の値の差し替え（level_setup）・読む時に止める物（§2.12）。
2. 見張り（毎 tick）: 小さい圃場で、荷台が κ を超えない・止まった乗り物が摘む人の前と横の範囲に居続けない・
   運転する人の時間の内訳の和 = 完了時間・どの箱も 1 回だけ拠点に着く（収穫した量 = 着いた量）・止まらない。
3. 14 を書かない設定は、14 の口を通らない（haul が無い世界）。
"""
from __future__ import annotations

import pytest
import math, sys, os
sys.path.insert(0, os.path.dirname(__file__))

import run_cea14_cart_transport as R
from src.config.loader import load_setup, load_training_specs, load_yaml, setup_path
from src.config.schema import Cea14CartSetup
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.domain import geometry
from src.sim_rt import engine, haul, runner
from src.sim_rt.policy import get_policy

EXP = R.EXP


@pytest.fixture(scope="module")
def setup():
    return load_setup(EXP)


@pytest.fixture(scope="module")
def trials(setup):
    return R.all_trials(setup, load_training_specs(EXP))


def test_trials_are_444_as_in_the_plan(trials):
    assert len(trials) == 444
    assert R.count_by_part(trials) == {"A": 176, "B": 192, "C": 68, "self": 8}
    n = {}
    for t in trials:
        n[(t.part, t.split)] = n.get((t.part, t.split), 0) + 1
    # 作る用・検証用（§3.3）: A (9 + 7 + 2) × 8 = 144 と 4 × 8 = 32、B (11 + 7 + 2) × 8 = 160 と 32、C 9 × 4 = 36 と 32
    assert n == {("A", "build"): 144, ("A", "check"): 32, ("B", "build"): 160, ("B", "check"): 32,
                 ("C", "build"): 36, ("C", "check"): 32, ("self", "build"): 8}
    assert len({R.tag_of(t) for t in trials}) == 444          # 同じ試行は無い


def one(trials, level, training="vsp_r25", crate="kg20"):
    return next(t for t in trials if t.level == level and t.cond.training.name == training and t.crate == crate)


def test_a_level_switches_only_its_values(trials):
    t = one(trials, "A_base")
    assert (t.method, t.kappa, t.v, t.phys.robot.bin_capacity) == ("haul", 5, 0.5, 5)
    assert (t.phys.robot.ground_load_time, t.phys.robot.unload_time, t.phys.robot.unload_time_per_crate) == (10.0, 0.0, 10.0)
    assert (t.phys.haul.part, t.phys.haul.reposition_m, t.phys.haul.cross_time) == ("A", 10.0, 0.0)
    assert (t.phys.traffic.vehicle.width, t.phys.traffic.vehicle.length, t.phys.traffic.headland_width) == (1.03, 1.95, 5.0)
    assert (t.phys.crate.capacity, t.phys.picker.harvest_rate) == (20.0, 3.5)
    t = one(trials, "A_base", crate="kg10")
    assert (t.kappa, t.phys.crate.capacity, t.phys.picker.harvest_rate) == (10, 10.0, 7.0)   # kg/h は同じ 70
    t = one(trials, "B_k17_v14")
    assert (t.kappa, t.v, t.phys.traffic.vehicle.turn, t.phys.traffic.vehicle.turn_radius, t.split) == (17, 1.4, "radius", 3.6, "check")
    assert (t.phys.haul.part, t.phys.haul.cross_time) == ("B", 10.0)
    t = one(trials, "C_v14_e20_t1200")      # C: 空ける → ground_load_time、積み替え → unload_time（1 回）、1 箱は 0
    assert (t.kappa, t.v, t.phys.robot.ground_load_time, t.phys.robot.unload_time, t.phys.robot.unload_time_per_crate) \
        == (100, 1.4, 20.0, 1200.0, 0.0)
    assert (t.phys.haul.reposition_m, t.phys.haul.stack_height) == (3.0, None)
    t = one(trials, "self_r20", training="vsp_r20", crate="kg10")
    assert (t.method, t.phys.traffic, t.phys.haul, t.phys.picker.harvest_rate) == ("self_transport", None, None, 7.0)


def test_stack_heights_under_the_overhead_are_the_plan_values(trials):
    """§2.10: MC110 0.45 m + 20 kg 0.305 m × 1 段 = 0.755 m、10 kg 0.240 m × 2 段 = 0.93 m。房の下の空き 1.60 m。"""
    assert one(trials, "A_base", "overhead", "kg20").phys.haul.stack_height == pytest.approx(0.755)
    assert one(trials, "B_v14", "overhead", "kg10").phys.haul.stack_height == pytest.approx(0.93)
    assert {t.phys.haul.clearance for t in trials if t.phys.haul is not None} == {1.6}


@pytest.mark.parametrize("change,word", [
    (lambda d: d.update(haul={"part": "A", "reposition_m": 10.0, "cross_time": 0.0, "clearance": 1.6}), "直に書かない"),
    (lambda d: d["cart"]["base"].pop("self"), "4 つ"),
    (lambda d: d["cart"]["levels"].append(dict(d["cart"]["levels"][0])), "重複"),
    (lambda d: d["cart"]["levels"].append({**d["cart"]["levels"][0], "name": "x"}), "2 度"),
    (lambda d: d["cart"]["levels"][0].update(trainings=["vsp"]), "仕立て"),
    (lambda d: d["cart"]["levels"][0].update(crates=["kg15"]), "箱の種類"),
    (lambda d: d["cart"]["base"]["B"].pop("cross"), "cross"),
    (lambda d: d["cart"]["levels"][0].update(set={"body": "k99"}), "機体"),
    (lambda d: d["cart"]["bodies"]["k5"]["kappa"].pop("kg10"), "積める数"),
    (lambda d: d["cart"]["bodies"]["k5"].update(bed_height=1.0), "棚の下の空き"),   # 1.0 + 0.24 × 2 = 1.48 は通る。20 kg 1.305 も
    (lambda d: d["cart"]["bodies"]["k5"].pop("bed_height"), "bed_height"),
])
def test_setup_values_are_checked(change, word):
    d = load_yaml(setup_path(EXP))
    change(d)
    if word == "棚の下の空き":
        d["cart"]["bodies"]["k5"]["bed_height"] = 1.2          # 1.2 + 0.24 × 2 = 1.68 > 1.60
    with pytest.raises(ValueError, match=word):
        Cea14CartSetup(**d)


def test_no_haul_means_the_hooks_are_idle(trials):
    """§2.13: 14 を書かない世界（自分で運ぶだけの行）は、World.haul が無く、14 の口はどれも通らない。"""
    t = one(trials, "self_r20", training="vsp_r20", crate="kg20")
    small = Condition(name="t", scale="t", field=Field(W=10.0, H=10.0), N=2, R=1, training=t.cond.training)
    m, w = runner.run_condition_world(small, t.phys, get_policy(t.method), 0.5, 1e6, u=0.1, seed=0,
                                      harvest_mode="adjacent")
    assert w.haul is None and not haul.enabled(t.phys)
    assert w.delivered_kg == pytest.approx(sum(b.mass for u in w.board.units for b in u.bunches))


def waits_step(w, ws: dict) -> dict[str, int]:
    """止まった乗り物を待ち続ける人（§6.7）。人ごとに、(h3) の手止めの最中でない tick が 3 続く・手止めも含めて 10 tick
    続く、を数える（決め直しは 1〜2 tick）。ws は人 → [手止め以外の続き, 全部の続き]。"""
    on = haul.r0_stopped(w) and haul.near(w)
    who = {i for i, tp in w.haul.trips.items() if on and tp.kind == haul.TO_VEH and tp.waiting}
    out = {"waits_at_stopped": 0, "waits_at_stopped_10": 0}
    for i in list(ws):
        if i not in who:
            del ws[i]
    for i in who:
        c = ws.setdefault(i, [0, 0])
        c[0] = 0 if w.traffic.hold_s[i] > 0.0 else c[0] + 1
        c[1] += 1
        out["waits_at_stopped"] += c[0] == 3
        out["waits_at_stopped_10"] += c[1] == 10
    return out


def lines_step(w, ls: dict) -> None:
    """§6.1 の 8 の L1・L2 を、1 tick 分数える（engine.step の後に呼ぶ。ls に足す）。真ん中の通路で、乗り物が組のそばへ行く
    用（team）の時だけ線にし、ほかは見るだけの列。
    L2: 越えられない（regime 3）乗り物が、真ん中の通路の摘む人・待つ人に、乗り物の進む先の側（待つ所の向き）へ新しく
    頼んだ回数。今いる側の端への道にも摘む人・待つ人がいる時（挟まれた）は L2_pinned。
    L1: 運ぶ人・戻る人が、頼まれている間に、自分の行き先（置き場・乗り物・戻る先）と反対へ歩いた道のりの 1 続き。5 m を
    超えた続きの数（L1_team_n）と最大（L1_team_max_m）。真ん中の通路の外・組のそば以外の用は L1_other_max_m。"""
    from src.domain import geometry
    tr, hs = w.traffic, w.haul
    for c in ("L2_team", "L2_pinned", "L2_other", "L1_team_n"):
        ls.setdefault(c, 0)
    for c in ("L1_team_max_m", "L1_other_max_m"):
        ls.setdefault(c, 0.0)
    seen, run, prev = ls.setdefault("_seen", {}), ls.setdefault("_run", {}), ls.setdefault("_prev", {})
    ls["leaves"] = getattr(hs, "n_leave", 0)
    r = w.robots[0]
    if hs.part == "A" or not hs.aisle or not tr.rules.people or tr.rules.regime != 3:
        return
    team = r.phase is RS.TO_PICKUP and r.target is None
    k = hs.lines[haul.team_group(w)]
    in_k = haul._veh_aisle(w) == k
    gy = haul.post(w)[1]
    for pid, p in enumerate(w.pickers):
        a = tr.ask.get(pid)
        live = a is not None and a[0] == 0 and a[1] >= tr.tick - 1
        y0 = prev.get(pid, p.pos)[1]
        prev[pid] = p.pos
        if p.phase in (P.PICKING, P.WAITING):
            if not live:
                seen.pop(pid, None)
                continue
            if seen.get(pid) != a[2] and geometry.lane_index(p.pos[0], w.lane_pitch) == k and in_k \
                    and (a[2] - p.pos[1]) * (gy - r.pos[1]) > 1e-9:
                e = 0.0 if gy > r.pos[1] else w.field.H
                pinned = haul._between(w, k, r.pos[1], e, carriers=False, homes=False)
                ls["L2_pinned" if team and pinned else ("L2_team" if team else "L2_other")] += 1
            seen[pid] = a[2]
            continue
        t = hs.trips.get(pid)
        if p.phase is P.SELF_TO_DEPOT and t is not None:
            goal = (getattr(t, "spot", None) or hs.spot)[1] if t.kind == haul.TO_SPOT else r.pos[1]   # 運び始めた時に決めた置き場
        elif p.phase is P.SELF_RETURN and p.home is not None:
            goal = p.home[1]
        else:
            goal = None
        dy = p.pos[1] - y0
        if live and goal is not None and dy * (goal - y0) < 0:
            col = "team" if team and in_k and geometry.lane_index(p.pos[0], w.lane_pitch) == k else "other"
            c, m = run.get(pid, (col, 0.0))
            run[pid] = (col, m + abs(dy))
        elif pid in run and not live:
            col, m = run.pop(pid)
            if col == "team":
                ls["L1_team_n"] += m > 5.0
                ls["L1_team_max_m"] = max(ls["L1_team_max_m"], m)
            else:
                ls["L1_other_max_m"] = max(ls["L1_other_max_m"], m)
    for pid, (col, m) in run.items():                        # 続いている物も最大に入れる（終わりの tick を待たない）
        key = "L1_team_max_m" if col == "team" else "L1_other_max_m"
        ls[key] = max(ls[key], m)


class _Ground(list):
    """w.ground の見張り用の包み（動きは変えない）: 置かれた箱ごとに、置いた時の箱の所と、置いた人の所を控える。"""
    def __init__(self, items, w):
        super().__init__(items)
        self.w, self.put = w, {}

    def append(self, g):
        self.put[g.cid] = (g.pos, self.w.pickers[g.pid].pos)
        super().append(g)


def crates_step(w, phys, cs: dict) -> None:
    """§6.1 の 8 の箱の所の見張り（番号 186 の直しの後）を、1 tick 分数える（engine.step の後に呼ぶ。cs に足す）。
    (a) crate_off: 地面に置かれた箱が、置いた時に、置いた人の今いる所から 0.01 m を超えて離れている。
    (b) load_off: 荷台に新しく載った箱が、地面の箱なら箱の所が、直接載せた箱なら載せた人が、乗り物（中心 ± L/2 の線分）から
    pickup_radius（垣根越しならさらに畝間）+ 0.01 m を超えて離れている。置いた箱の所は、置いた時に控える（同じ tick に
    置かれて積まれた箱も見るため。最初の呼び出しで w.ground を包む）。"""
    hs, r = w.haul, w.robots[0]
    if not isinstance(w.ground, _Ground):
        w.ground = _Ground(w.ground, w)
    for k in ("crate_off", "load_off"):
        cs.setdefault(k, 0)
    for k in ("crate_off_max_m", "load_off_max_m"):
        cs.setdefault(k, 0.0)
    nlog, was, done = cs.get("_n", 0), cs.setdefault("_ld", set()), cs.setdefault("_put", set())
    if nlog > len(r.bin_log):                                # 拠点で降ろすと bin_log は空になる
        nlog = 0
    half = w.traffic.rules.sizes[0].length / 2.0 if w.traffic is not None else 0.0
    P_ = float(w.lane_pitch)

    def off(pt, extra):                                      # 乗り物の線分から、許す距離を超えた分
        lo, hi = r.pos[1] - half, r.pos[1] + half
        dy = max(lo - pt[1], 0.0, pt[1] - hi)
        return math.hypot(pt[0] - r.pos[0], dy) - (phys.robot.pickup_radius + extra + 0.01)

    for cid, (gp, pp) in w.ground.put.items():               # (a)
        if cid in done:
            continue
        done.add(cid)
        d = geometry.distance(gp, pp)
        if d > 0.01:
            cs["crate_off"] += 1
            cs["crate_off_max_m"] = max(cs["crate_off_max_m"], d)
    now = {pid for pid, t in hs.trips.items() if t.loading}   # 載せる・置くの途中（A の運搬車へ直接載せる人は TO_SPOT のまま）
    new_loaders = [pid for pid in now if pid not in was]
    for e in r.bin_log[nlog:]:                               # (b)
        if e[0] >= 0:
            m = off(w.ground.put[e[0]][0], 0.0) if e[0] in w.ground.put else float("inf")
        else:
            m = min((off(w.pickers[pid].pos, P_ if hs.trips[pid].cross else 0.0) for pid in new_loaders),
                    default=float("inf"))
        if m > 0:
            cs["load_off"] += 1
            cs["load_off_max_m"] = max(cs["load_off_max_m"], m)
    cs["_n"] = len(r.bin_log)
    cs["_ld"] = now


def flips_step(w, fs: dict) -> dict[str, int]:
    """乗り物の位置が変わらないまま、止まっている（still）の真偽が入れ替わった続きの回数（§6.7。20 回 = 10 s で外れ）と、
    頼まれた人が戻る先から離れた道のり（見るだけ）。fs は {"pos", "still", "run", "away"}。"""
    hs, r, tr = w.haul, w.robots[0], w.traffic
    same = fs.get("pos") == r.pos
    fs["run"] = fs.get("run", 0) + 1 if same and fs.get("still") is not None and fs["still"] != hs.still else 0
    fs["pos"], fs["still"] = r.pos, hs.still
    for pid, home in tr.displaced.items():
        p = w.pickers[pid]
        fs["away"] = max(fs.get("away", 0.0), abs(p.pos[0] - home[0]) + abs(p.pos[1] - home[1]))
    return {"still_flips": int(fs["run"] == 20)}


INFO: dict[str, int] = {}                                    # watch の見るだけの値（合否に使わない）


def watch(t, field: Field, n: int, seed: int) -> dict[str, int]:
    """小さい圃場で 1 試行を tick ごとに回し、ありえない動きを数える（どれも 0 が合格）。"""
    cond = Condition(name="t", scale="t", field=field, N=n, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.1, seed=seed, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    bad = {"over_kappa": 0, "stays_in_front": 0, "stalled": 0, "kg": 0, "sum": 0,
           "loader_rounds": 0, "round_changed": 0, "crate_twice": 0, "waits_at_stopped": 0, "waits_at_stopped_10": 0, "still_flips": 0,
           "L2_team": 0, "L1_team": 0, "crate_off": 0, "load_off": 0}
    clock, front, rounds, wait, ws, fs, ls, cs = 0.0, 0, {}, 0, {}, {}, {}, {}
    INFO.clear()
    while not engine.done(w) and not w.traffic.stalled and clock < 2e5:
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        r = w.robots[0]
        bad["over_kappa"] += r.bin_count > t.kappa
        stopped_in_front = (t.phys.haul.part != "A" and haul.r0_stopped(w) and w.haul.aisle
                            and haul._in_front(w, r.pos))
        held = stopped_in_front and (haul._someone_beside(w) or haul._loading_now(w))   # §2.5 の 4・§2.8 の 3: 載せる人を待つ
        front = front + 1 if stopped_in_front and not held else 0
        bad["stays_in_front"] += front > 1                   # 1 tick は、人が入ってきた tick（次の配車で動く）
        wait = wait + 1 if held else 0
        for k, v in waits_step(w, ws).items():
            bad[k] += v
        for k, v in flips_step(w, fs).items():
            bad[k] += v
        lines_step(w, ls)
        crates_step(w, t.phys, cs)
        INFO["asked_away_m"] = fs.get("away", 0.0)          # 見るだけ: 頼まれた人が、戻る先から離れた最大の道のり
        INFO["held_front_ticks"] = max(INFO.get("held_front_ticks", 0), wait)   # 見るだけ: 載せる人を待って前に居た長さ
        for pid, pts in w.haul.via.items():                  # §2.7 の 4・8: 載せに来た人は回らない、回る道は着くまで替えない
            bad["loader_rounds"] += haul.loading_to(w, pid, 0)
            old = rounds.get(pid)
            if old is not None and list(pts) != old[len(old) - len(pts):]:
                bad["round_changed"] += 1
            rounds[pid] = list(pts) if old is None or list(pts) != old[len(old) - len(pts):] else old
        for pid in list(rounds):
            if pid not in w.haul.via:
                del rounds[pid]
    bad["stalled"] = int(w.traffic.stalled or not engine.done(w))
    INFO["clock"], INFO["entrance_s"], INFO["leaves"] = clock, w.haul.entrance_s, getattr(w.haul, "n_leave", 0)   # 見るだけ
    bad["L2_team"], bad["L1_team"] = ls.get("L2_team", 0), ls.get("L1_team_n", 0)   # §6.1 の 8 の線（R1・R2・R3）
    INFO.update({k: v for k, v in ls.items() if not k.startswith("_")})          # 見るだけの列
    bad["crate_off"], bad["load_off"] = cs.get("crate_off", 0), cs.get("load_off", 0)   # §6.1 の 8 の箱の所（番号 186）
    INFO.update({k: v for k, v in cs.items() if k.endswith("_max_m")})
    total = sum(b.mass for u in w.board.units for b in u.bunches)
    bad["kg"] = int(abs(w.delivered_kg - total) > 1e-6)
    ids = [c[0] for c in w.crate_log]                        # どの箱も 1 回だけ拠点に着く（置いた箱は正、直接載せた箱は負の番号）
    want = set(range(w.n_dropped)) | {-i for i in range(1, w.haul.cid + 1)}
    bad["crate_twice"] = int(len(ids) != len(set(ids)) or set(ids) != want)
    st = haul.stats(w, clock)
    bad["sum"] = int(abs(st["driver_sum_s"] - clock) > 1e-6)
    return bad


@pytest.mark.parametrize("level,training,crate,seed", [
    ("A_base", "vsp_r25", "kg20", 0), ("A_base", "vsp_r20", "kg10", 1), ("A_base", "overhead", "kg10", 0),
    ("B_base", "vsp_r25", "kg20", 1), ("B_k10", "vsp_r20", "kg20", 4), ("B_k17", "vsp_r25", "kg10", 2),
    ("B_base", "overhead", "kg20", 0), ("C_base", "vsp_r25", "kg20", 1),
])
def test_watch_finds_nothing_impossible(trials, level, training, crate, seed):
    t = one(trials, level, training, crate)
    assert all(v == 0 for v in watch(t, Field(W=30.0, H=30.0), 4, seed).values())


@pytest.mark.parametrize("level,two", [("A_base", True), ("B_base", False)])
@pytest.mark.parametrize("dt", [0.5, 0.1])
def test_one_row_matches_the_hand_sum(trials, level, two, dt):
    """シミュレーターを使わない足し算（§6.1 の 5）: 棚 4 × 6 m・1 人・1 畝（x = 2 m の 76 房・38.4 kg → 20 kg と 18.4 kg の
    2 箱）、乗り物 κ5。乗り物は置き場（線 0 の、最初の房の y）で待ち、置き場は動かない（畝 6 m < reposition_m 10 m）。
    完了 = 最初の房へ歩く + 畝に沿って歩く + 摘む（M ÷ 速さ）+ 1 箱め（往復 + 載せる）+ 2 箱め（片道 + 載せる）
          + 乗り物が拠点へ走る + 2 箱を降ろす。道の長さは x の差 + y の差（§2.7 の 2）。
    A は運転する人が手すきなので、二人で載せて、作業者は半分（§2.8 の 2）。完了は、刻みの終わりに切り上がる。"""
    t = one(trials, level, "overhead", "kg20")
    cond = Condition(name="t", scale="t", field=Field(W=4.0, H=6.0), N=1, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    bs = [b for u in w.board.units for b in u.bunches]
    p, spot = w.pickers[0], w.haul.spot
    assert (len(bs), spot) == (76, (0.0, bs[0].y)) and all(b.x == 2.0 for b in bs)
    v, load, unl, vr = t.phys.picker.walk_speed_mean, t.phys.robot.ground_load_time, t.phys.robot.unload_time_per_crate, t.phys.robot.speed
    mass, cum, y1 = sum(b.mass for b in bs), 0.0, None
    for b in bs:
        cum += b.mass
        if y1 is None and cum >= 20.0 - 1e-9:
            y1 = b.y                                         # 1 箱めが満杯になる房
    d = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    each = load / 2.0 if two else load
    hand = (d((0.0, 0.0), (2.0, bs[0].y)) / v + (bs[-1].y - bs[0].y) / v + mass / p.rate_kg_s
            + 2 * d((2.0, y1), spot) / v + each + d((2.0, bs[-1].y), spot) / v + each
            + d(spot, (0.0, 0.0)) / vr + 2 * unl)
    m, w2 = runner.run_condition_world(cond, t.phys, get_policy("haul"), dt, 1e6, u=0.0, seed=0, harvest_mode="adjacent")
    assert hand - 1e-6 <= m.makespan_s and m.makespan_s - hand < dt + 1e-6
    assert haul.stats(w2, m.makespan_s)["n_two"] == (2 if two else 0)


# ---- 手の場面（30 × 30 m・垣根 2.5 m・2 人。§6.1 の 5）----
import _world15 as W                                         # noqa: E402（15-4 の場面の助け: 台を通路に入れる・人を置く）
from src.sim_rt.state import GroundCrate, P, R as RS          # noqa: E402


def scene(trials, level: str):
    """組の線 1（x = 2.5 m）の通路に、乗り物を y = 12 で入れ、人 0 を y = 25 に置いて摘ませる（前向き。止める位置は
    その後ろ）。人 1 は、呼び手が置く。"""
    t = one(trials, level)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=30.0), N=2, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    hs = w.haul
    cx = hs.lines[1] * float(w.lane_pitch)
    W.enter(w, 0, (cx, 12.0))
    w.robots[0].phase, w.robots[0].target = RS.TO_PICKUP, None
    W.place(w, 0, (cx + 0.8, 25.0), kg=100.0)
    hs.cur[0] = hs.cur[1] = 1
    return t, w, pol, cx


def test_a_crate_at_the_spot_does_not_pull_the_vehicle_away_but_is_taken_after_the_depot(trials):
    """§2.6: B は、組のそばにいる間に置き場に箱が置かれても取りに行かない。拠点で降ろし終えた後は、先に積む。"""
    t, w, pol, cx = scene(trials, "B_base")
    W.place(w, 1, (cx - 0.8, 26.0), kg=100.0)
    clock = 0.0
    for _ in range(80):                                      # 止める位置に着くまで
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
    r, hs = w.robots[0], w.haul
    assert haul.stopped(w) and r.target is None
    w.ground.append(GroundCrate(cid=0, pid=1, pos=hs.spot, kg=20.0, t_put=clock))
    w.n_dropped = 1
    pos = r.pos
    for _ in range(20):
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        assert r.target is None and r.pos == pos              # そばにいる間は動かない
    r.pos, r.phase = w.field.depot, RS.IDLE                   # 拠点で降ろし終えた所
    hs.still = False
    engine.step(w, t.phys, pol, clock, 0.5)
    assert r.target is w.ground[0] if w.ground else r.bin_count == 1


def test_the_vehicle_does_not_move_off_while_the_loader_is_beside(trials):
    """§2.7 の 4: 載せ終えた人が横の範囲にいる間は、乗り物は動き出さない。人は自分で出られる。"""
    t, w, pol, cx = scene(trials, "B_base")
    W.place(w, 1, (cx - 0.8, 10.0), kg=0.0)
    p1, r = w.pickers[1], w.robots[0]
    p1.crate_kg, p1.phase = 20.0, P.WAITING                   # 満杯で待つ
    band, step = w.traffic.rules.band(0), t.phys.robot.speed * 0.5
    clock, loaded, first_move = 0.0, None, None
    for n in range(300):
        before = r.pos
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        if loaded is None and r.bin_count == 1:
            loaded = n
        if loaded is not None and 1 not in w.haul.trips and r.pos != before and first_move is None:
            first_move = (n, abs(p1.pos[1] - r.pos[1]))
            break
    assert loaded is not None and first_move is not None
    assert first_move[1] >= band - step - 1e-9               # 動き出した時、人はもう横の範囲の外にいた（1 tick に走る分まで）


def test_a_walker_who_cannot_pass_is_asked_to_make_way_and_nothing_stalls(trials):
    """§2.7 の 8・§2.5 の 1（R3）: 軽トラ（2.5 m で人は横を通れない）が止める位置へ走る道に、戻る人がいる。戻る人は戻る先
    で見るので、乗り物はその後ろに止まり、人は頼まれずに、まっすぐ戻る先へ戻る（R3 の前は、道を空けてもらい、枕地を
    回って戻った）。どちらも止まらない。"""
    t, w, pol, cx = scene(trials, "B_k17")
    W.place(w, 1, (cx - 0.8, 15.0), kg=100.0)
    p1 = w.pickers[1]
    p1.phase, p1.home = P.SELF_RETURN, (cx - 0.8, 8.0)
    clock, rounded = 0.0, False
    for _ in range(600):
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        rounded = rounded or 1 in w.haul.via
        if p1.phase is P.PICKING and haul.stopped(w):
            break
    assert p1.phase is P.PICKING and p1.pos == (cx - 0.8, 8.0) and haul.stopped(w)
    band = w.traffic.rules.band(0)
    assert w.robots[0].pos[1] <= 8.0 - band + 1e-9                  # 戻る先の後ろ（横の範囲の外）
    assert w.traffic.n_step_back == 0 and not rounded and not w.traffic.stalled


def _loader(w, pid: int, pos) -> None:
    """人 pid を pos に置き、満杯の箱を持たせる（次の tick に、乗り物へ運ぶ道を決める）。"""
    W.place(w, pid, pos, kg=0.0)
    w.pickers[pid].crate_kg, w.pickers[pid].phase = 20.0, P.WAITING


def _run(w, t, pol, n: int, until=None) -> float:
    clock = 0.0
    for i in range(n):
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        assert not w.traffic.stalled
        if until is not None and until(w):
            return i
    return n


def _fixed_stand(monkeypatch, w, cx: float, y: float) -> list:
    """止める位置を手で決める（摘む人の動きで止める位置が替わらないように）。返す箱の [0] を書き換えると、替わる。"""
    at = [(cx, y)]
    monkeypatch.setattr(haul, "stand_of", lambda w: at[0])
    monkeypatch.setattr(haul, "_heading", lambda w: False)
    w.haul.stand = at[0]
    return at


def _waiting_loader_in_the_way(trials, monkeypatch):
    """軽トラが y 22.3 に止まり、載せる人（y 14 から）が乗り物へ歩く。止める位置を y 11 へ替えると、乗り物は人へ向かって
    走り、人は §2.7 の 4 でその場で待つ（今回の止まりの形。B_k17・10 kg・種 2）。"""
    t, w, pol, cx = scene(trials, "B_k17")
    at = _fixed_stand(monkeypatch, w, cx, 22.3)
    r, hs = w.robots[0], w.haul
    assert _run(w, t, pol, 100, lambda w: haul.stopped(w) and r.pos == at[0]) < 100
    _loader(w, 1, (cx - 0.8, 14.0))
    _run(w, t, pol, 4)
    at[0] = (cx, 11.0)
    return t, w, pol, cx, at


def test_a_waiting_loader_in_the_way_stops_the_truck_and_loads_there(trials, monkeypatch):
    """§2.5 の 6: 走る乗り物の行く手で、載せる人が待つ。乗り物はその手前で止まり、人は端から 1.2 m 以下で載せ、乗り物は
    止める位置へ進む。"""
    t, w, pol, cx, at = _waiting_loader_in_the_way(trials, monkeypatch)
    r, hs = w.robots[0], w.haul
    held = []
    def seen(w):
        if hs.hold is not None and not held:
            held.append((hs.hold[0], w.pickers[1].pos, hs.trips[1].waiting))
        return r.bin_count == 1
    assert _run(w, t, pol, 200, seen) < 200 and held and held[0][2]
    (vx, vy), (px, py), _ = held[0]
    half = w.traffic.rules.sizes[0].length / 2.0
    assert abs(py - vy) - half <= 1.2 + 1e-9                  # §2.8 の 1: 端から 1.2 m 以下
    assert _run(w, t, pol, 300, lambda w: hs.hold is None and haul.stopped(w) and r.pos == at[0]) < 300


def test_after_the_hold_the_vehicle_moves_at_once_off_a_picker(trials, monkeypatch):
    """§2.5 の 6・4: 止めた所が、別の摘む人の横の範囲の中。止めている間は動かず、載せた人が横から出たら、すぐ動く。"""
    t, w, pol, cx, at = _waiting_loader_in_the_way(trials, monkeypatch)
    r, hs = w.robots[0], w.haul
    assert _run(w, t, pol, 200, lambda w: hs.hold is not None) < 200
    hy = hs.hold[0][1]
    W.place(w, 0, (cx + 0.8, hy + 1.0), kg=100.0)             # 摘む人が、止めた乗り物の横の範囲の中
    pos = r.pos
    n = _run(w, t, pol, 200, lambda w: hs.hold is None)
    assert n < 200 and r.pos == pos and r.bin_count == 1      # 解けるまで動かない
    assert _run(w, t, pol, 4, lambda w: r.pos != pos) < 4     # 解けたら、すぐ動く


def test_a_loader_just_inside_the_entrance_does_not_block_the_vehicle(trials, monkeypatch):
    """§2.5 の 6 の外（乗り物が入口の枕地にいて、止める位置 y 6 は reposition_m の中）: すぐ内側（y 1）に載せる人がいる。
    乗り物は 15-4 の (p4) でその人に入口の枕地へ出てもらって入り、止まった後、人は端へ歩いて載せる。止まらない。"""
    t, w, pol, cx = scene(trials, "B_k17")
    at = _fixed_stand(monkeypatch, w, cx, 6.0)
    r, hs = w.robots[0], w.haul
    r.pos = (cx, 0.0)
    w.traffic.at[0] = None
    _loader(w, 1, (cx - 0.8, 1.0))
    assert _run(w, t, pol, 200, lambda w: r.bin_count == 1) < 200 and r.pos == at[0] and w.n_dropped == 0


def test_a_waiting_loader_behind_a_vehicle_leaving_another_aisle(trials, monkeypatch):
    """§2.5 の 6（M3 の 1 本めの形）: 組の線が隣の通路（x 5.0）へ替わり、乗り物は線の外の通路（x 2.5）から y = 0 の入口へ
    出る途中。その道の上（後ろ）で、載せる人 1 が待ち、隣の通路（組の線）でも人 0 が待つ。乗り物は人 1 の手前で止まり、
    2 人とも載せ、乗り物は組の線の止める位置（y 2。reposition_m の中）へ行って止まる。"""
    t, w, pol, cx = scene(trials, "B_k17")
    r, hs = w.robots[0], w.haul
    hs.cur[0] = hs.cur[1] = 2                                 # 組の線は x 5.0
    at = _fixed_stand(monkeypatch, w, cx, 2.0)
    pitch = float(w.lane_pitch)
    monkeypatch.setattr(haul, "stand_of", lambda w: (hs.lines[haul.team_group(w)] * pitch, 2.0))   # 組の線の中
    hs.stand = at[0] = haul.stand_of(w)
    W.enter(w, 0, (cx, 4.0))
    r.phase, r.target = RS.TO_PICKUP, None
    _loader(w, 1, (cx - 0.8, 1.2))
    _loader(w, 0, (cx + 2.5 - 0.8, 4.0))
    assert haul._my_aisle(w, 0) - haul._veh_aisle(w) == 1 and haul._my_aisle(w, 1) == haul._veh_aisle(w)
    held = []
    n = _run(w, t, pol, 400, lambda w: (held.append(1) if hs.hold is not None else None) or r.bin_count == 2)
    assert n < 400 and held
    assert _run(w, t, pol, 600, lambda w: haul.stopped(w) and r.pos == haul.stand_of(w)) < 600


def test_the_vehicle_does_not_move_while_someone_hands_over_the_trellis(trials, monkeypatch):
    """§2.8 の 3: 隣の通路から垣根越しに載せている途中に、止める位置が替わっても、乗り物は載せ終わるまで動かない。"""
    t, w, pol, cx = scene(trials, "B_base")
    at = _fixed_stand(monkeypatch, w, cx, 22.3)
    r, hs = w.robots[0], w.haul
    assert _run(w, t, pol, 100, lambda w: haul.stopped(w) and r.pos == at[0]) < 100
    _loader(w, 1, (cx + 2.5 - 0.8, 22.3))
    assert haul._my_aisle(w, 1) - haul._veh_aisle(w) == 1
    assert _run(w, t, pol, 60, lambda w: 1 in hs.trips and hs.trips[1].loading) < 60 and hs.trips[1].cross
    at[0] = (cx, 8.0)
    pos = r.pos
    while 1 in hs.trips:
        _run(w, t, pol, 1)
        assert r.pos == pos                                   # 載せている間は動かない
    assert r.bin_count == 1
    assert _run(w, t, pol, 4, lambda w: r.pos != pos) < 4     # 載せ終えたら動く


def _post_moves_while_a_loader_is_beside(trials, monkeypatch, waiting: bool, full: bool):
    """§2.5 の 4（③ still × A）: 止まった乗り物（y 22.3）の横の範囲に、載せる人 1 が来ている（歩いて来る途中か、待って
    いる）。その時、摘む人 0 が乗り物の横へ戻り、止める位置が y 16 へ替わろうとする。"""
    t, w, pol, cx = scene(trials, "B_base")
    at = _fixed_stand(monkeypatch, w, cx, 22.3)
    r, hs = w.robots[0], w.haul
    assert _run(w, t, pol, 100, lambda w: haul.stopped(w) and r.pos == at[0]) < 100
    band = w.traffic.rules.band(0)
    if waiting:
        _loader(w, 1, (cx - 0.8, 23.5))                          # 次の tick に、横の範囲の中で待ち始める
    else:
        _loader(w, 1, (cx - 0.8, 26.0))
        assert _run(w, t, pol, 40, lambda w: abs(w.pickers[1].pos[1] - r.pos[1]) <= band
                    and 1 in hs.trips and not hs.trips[1].loading) < 40
    if full:
        r.bin_count = int(t.phys.robot.bin_capacity)
    W.place(w, 0, (cx + 0.8, r.pos[1] - 0.5), kg=100.0)         # 摘む人が横に戻る
    at[0] = (cx, 16.0)
    return t, w, pol, r, hs


@pytest.mark.parametrize("waiting,full", [(False, False), (True, False), (False, True)])
def test_the_stand_does_not_move_while_a_loader_is_beside(trials, monkeypatch, waiting, full):
    """載せる人が横の範囲にいる間は、止める位置を替えない。人は今の所で載せる（満杯なら置き場へ決め直して出る）。
    出たら、乗り物は新しい止める位置（満杯なら拠点）へ動く。直す前のコードでは、互いに待って動かない。"""
    t, w, pol, r, hs = _post_moves_while_a_loader_is_beside(trials, monkeypatch, waiting, full)
    n0 = r.bin_count
    if full:
        assert _run(w, t, pol, 100, lambda w: r.phase is RS.TO_DEPOT) < 100 and r.bin_count == n0
    else:
        assert _run(w, t, pol, 100, lambda w: r.bin_count == n0 + 1) < 100
        assert _run(w, t, pol, 200, lambda w: r.pos == (r.pos[0], 16.0) and haul.stopped(w)) < 200


@pytest.mark.parametrize("xy,yy", [(12.6, 13.8), (13.0, 14.5), (13.5, 13.8), (13.5, 15.5)])
def test_a_waiting_loader_behind_the_centre_with_a_picker_ahead(trials, monkeypatch, xy, yy):
    """2.5 m の κ5（1 人の横は通れる・regime 2）: 走る乗り物（y 12 → 20）の横で、待つ載せる人 X（左）と、前の向かいの
    摘む人 Y（右）が組になる形。止まらず、X が載せ、乗り物は止める位置に止まる。直す前のコード（前だけを見る §2.5 の 6）
    でも、この 4 通りでは、乗り物は 15-4 の (p4) で道を空けてもらって通り、止まらなかった（2026-12-25）。"""
    t, w, pol, cx = scene(trials, "B_base")
    assert w.traffic.rules.regime == 2
    r, hs = w.robots[0], w.haul
    at = _fixed_stand(monkeypatch, w, cx, 20.0)
    _loader(w, 1, (cx - 0.8, xy))
    W.place(w, 0, (cx + 0.8, yy), kg=100.0)
    assert _run(w, t, pol, 300, lambda w: r.bin_count == 1) < 300
    assert _run(w, t, pol, 600, lambda w: haul.stopped(w) and r.pos == at[0]) < 600


@pytest.mark.parametrize("stand,xy,xs", [(22.0, 18.5, -0.8), (22.0, 20.5, -0.8), (20.0, 19.0, -0.8),
                                         (20.0, 20.0, -0.8), (20.0, 21.0, 0.8)])
def test_a_waiting_loader_who_made_way_waits_where_it_is(trials, monkeypatch, stand, xy, xs):
    """§2.8 の 4（36 の B_k17・M3・種 1 の止まり）: 載せる人が、乗り物の行く手（y xy）で待ち、乗り物（y 12 → stand）に
    頼まれて先へ退く。乗り物が止まると、人は退いた先から載せる（元の待ち場所へ戻らない）。直す前のコードでは、元の
    待ち場所が止まる所の後ろか真横の 3 通り（前の 3 つ）で、人は person_hit に止められ続け、載せない。"""
    t, w, pol, cx = scene(trials, "B_k17")
    r, hs = w.robots[0], w.haul
    _fixed_stand(monkeypatch, w, cx, stand)
    _loader(w, 1, (cx + xs, xy))
    assert _run(w, t, pol, 100, lambda w: r.bin_count == 1) < 100


def _drawn(trials, top: bool, near: float, home: float, near0: float, home0: float):
    """§2.9 の 8 の手の場面: C_v14_e5_t1200・30 × 30 m。乗り物は入口（top なら上 y 30、でなければ下 y 0）。人 2 は、
    頼まれて戻る先 home から near まで入口へ寄った所（入口から離れる向きに摘む）、人 0 は向かいの面で home0 から near0 へ
    寄った所。帳面には「2 → 入口」「0 → near0」。休憩は入れない（休憩で頼めなくなって抜けた物を、直ったと数えない）。"""
    t = one(trials, "C_v14_e5_t1200")
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=30.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    hs, r, tr = w.haul, w.robots[0], w.traffic
    cx = hs.lines[1] * float(w.lane_pitch)
    hs.cur[:] = [1] * len(hs.cur)
    for i in range(4):
        W.place(w, i, (cx + 12.5, 15.0), kg=1e6)             # 使わない人は、離れた通路で摘み続ける
        w.pickers[i].work_since_break_s = -1e9
    end = 30.0 if top else 0.0
    r.pos, r.phase, r.target = (cx, end), RS.TO_PICKUP, None
    haul._update_spot(w, force=True)
    def ys(h):                                               # 入口から離れる向きに、0.5 m おきの房
        n = int((h if top else 30.0 - h) / 0.5)
        return [h - 0.5 * j if top else h + 0.5 * j for j in range(n)]
    for pid, x, y, h in ((2, cx - 1.05, near, home), (0, cx + 1.05, near0, home0)):
        W.walker(w, pid, x, ys(h), 1e6, 0.0)
        w.pickers[pid].pos = (x, y)
        tr.displaced[pid] = (x, h)
    tr.asking[0] = {2: end, 0: near0}
    tr.ask[2], tr.ask[0] = (0, 0, end), (0, 0, near0)
    return t, w, pol


def _flips(t, w, pol, n: int, at=None) -> tuple[int, int]:
    """n tick 回して、still の入れ替わりの最大の続きと、最後の tick を返す。at は tick → 呼ぶ物（場面を替える）。"""
    fs, worst, clock = {}, 0, 0.0
    for k in range(n):
        if at and k in at:
            at[k](w)
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        flips_step(w, fs)
        worst = max(worst, fs["run"])
    return worst, k


@pytest.mark.parametrize("top,near,home,near0,home0", [(True, 24.4, 5.0, 12.0, 3.0), (False, 5.6, 25.0, 18.0, 27.0)])
def test_an_ask_off_the_way_ends_and_the_vehicle_follows_in(trials, top, near, home, near0, home0):
    """§2.9 の 8（本番の 3 回めの止まりの形。上下を逆にした形も）: 頼まれて入口へ寄った人は、今の道に掛からないので、頼みが
    終わる。人は戻る先へ戻り、乗り物はその後ろを付いて入る。still の入れ替わりは続かない（直す前は 2,000 回を超えて続いた）。"""
    t, w, pol = _drawn(trials, top, near, home, near0, home0)
    worst, _ = _flips(t, w, pol, 2400)
    r, hs = w.robots[0], w.haul
    assert worst < 20 and hs.still and hs.stand is not None and r.pos == hs.stand
    assert w.pickers[2].pos[1] == pytest.approx(home) and w.pickers[0].pos[1] == pytest.approx(home0)
    assert not w.traffic.displaced and abs(r.pos[1] - (30.0 if top else 0.0)) > 15.0


def test_a_jump_of_the_stand_does_not_start_asks_and_lets_go(trials):
    """§2.9 の 8（止める位置が 1 tick に大きく跳ぶ形）: 乗り物が人 2 の後ろへ入る途中で、人 2 が次の列へ移る（ほかの
    通路へ）。止める位置は人 0 の後ろへ 10 m 以上跳ぶが、頼みの入れ替わりは続かず、乗り物は人 0 の後ろに止まる。"""
    t, w, pol = _drawn(trials, True, 20.0, 20.0, 8.0, 8.0)
    w.traffic.asking[0], w.traffic.displaced = {}, {}
    w.traffic.ask.clear()
    cx = w.haul.lines[1] * float(w.lane_pitch)
    def move(w):
        W.place(w, 2, (cx + 12.5, 20.0), kg=1e6)
    worst, _ = _flips(t, w, pol, 2400, {20: move})
    r, hs = w.robots[0], w.haul
    assert worst < 20 and hs.still and r.pos == hs.stand and r.pos[1] == pytest.approx(8.0 + 2.635 + 0.5)


def test_someone_who_must_make_way_keeps_the_ask_until_the_vehicle_is_past(trials, monkeypatch):
    """§2.9 の 8 と §2.5 の 1（本当に空けてもらう形）: 次の房（y 5）へ歩く人 2 が、入口の近く（y 27）にいる。乗り物は
    人 0 の後ろ（y 15.135）へ入るので、人 2 は道の上にいて、prune_asks は人 2 の頼みを消さない（頼みが終わるのは、
    乗り物が人 2 の所を過ぎた時の 15-4 の決まり）。歩く人は、道を空けている間も次の房で見るので、止める位置は替わらず、
    乗り物は入って止まり、人 2 は房へ戻って摘む（直す前は、still の入れ替わりが 2,000 回を超えて続いた）。"""
    t, w, pol = _drawn(trials, True, 27.0, 27.0, 12.0, 12.0)
    tr = w.traffic
    tr.asking[0], tr.displaced = {}, {}
    tr.ask.clear()
    p2 = w.pickers[2]
    cx = w.haul.lines[1] * float(w.lane_pitch)
    W.walker(w, 2, cx - 1.05, [5.0 - 0.5 * j for j in range(10)], 1e6, 0.0, phase=P.MOVING)
    p2.pos = (cx - 1.05, 27.0)
    cut, asked = [0], [False]
    orig = haul.prune_asks
    def prune(w, tr, rid, y_end):
        before = set(tr.asking.get(rid, {}))
        orig(w, tr, rid, y_end)
        cut[0] += 2 in before and 2 not in tr.asking.get(rid, {})
    monkeypatch.setattr(haul, "prune_asks", prune)
    fs, worst, clock = {}, 0, 0.0
    for k in range(400):                                   # 人 0 の箱が満杯になる前（約 1,100 s）で見る
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        asked[0] |= 2 in tr.asking.get(0, {})
        flips_step(w, fs)
        worst = max(worst, fs["run"])
    r, hs = w.robots[0], w.haul
    assert asked[0] and cut[0] == 0 and worst < 20
    assert hs.still and r.pos == hs.stand and r.pos[1] == pytest.approx(12.0 + 2.635 + 0.5)
    assert p2.phase is P.PICKING and p2.pos[1] <= 5.0 + 1e-9


# ---- §2.9 の 8・§2.5 の 1 の総当たり（初めの置き方だけを替える。§6.7）----
STATES, ASKS, PLACES = ("pick", "wait", "walk"), ("none", "end", "mid"), ("near", "mid", "far")


def sweep_cases() -> list[tuple]:
    """真ん中の通路の 2 人（人 2 は左の面、人 0 は右の面）それぞれ: 摘む・待つ・歩く × 頼み無し・入口へ・道の途中へ
    × 位置（入口のきわ・中ほど・奥）、× 乗り物が入口・通路の中 × 上・下の入口。外す組: 乗り物が通路の中で、人が
    乗り物の横の範囲 + 0.5 m の中にいる（置けない）。"""
    one_ = [(s, a, q) for s in STATES for a in ASKS for q in PLACES]
    out = []
    for top in (True, False):
        for inside in (False, True):
            for p2 in one_:
                for p0 in one_:
                    if inside and "near" in (p2[2], p0[2]):
                        continue                             # 入口のきわ（入口から 4 m）は、通路の中の乗り物（入口から 3 m）と重なる
                    out.append((top, inside, p2, p0))
    return out


def sweep_one(trials, case, n: int = 240) -> dict[str, int]:
    """1 つの置き方を n tick 回し、still の入れ替わりの最大の続きと、乗り物が動こうとして動けない最長の続き・道を空けた
    人と乗り物がどちらも動かない最長の続き（tick）を返す。休憩は入れない。"""
    top, inside, p2, p0 = case
    t = one(trials, "C_v14_e5_t1200")
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=30.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    hs, r, tr = w.haul, w.robots[0], w.traffic
    cx = hs.lines[1] * float(w.lane_pitch)
    hs.cur[:] = [1] * len(hs.cur)
    end = 30.0 if top else 0.0
    away = -1.0 if top else 1.0                              # 入口から離れる向き（摘む向き）
    if inside:
        W.enter(w, 0, (cx, end + 3.0 * away), far=top)
    else:
        r.pos = (cx, end)
    r.phase, r.target = RS.TO_PICKUP, None
    for i in range(4):
        W.place(w, i, (cx + 12.5, 15.0), kg=1e6)
        w.pickers[i].work_since_break_s = -1e9
    haul._update_spot(w, force=True)
    tr.asking[0] = {}
    for pid, x, (st, ask, q) in ((2, cx - 1.05, p2), (0, cx + 1.05, p0)):
        y = end + away * {"near": 4.0, "mid": 15.0, "far": 26.0}[q]
        ys = [y + away * 0.5 * j for j in range(int((30.0 - abs(y - end)) / 0.5))]
        if st == "walk":
            W.walker(w, pid, x, [y + away * 2.0 + away * 0.5 * j for j in range(4)], 1e6, 0.0, phase=P.MOVING)
            w.pickers[pid].pos = (x, y)
        else:
            W.walker(w, pid, x, ys, 1e6, 0.0)
            if st == "wait":
                w.pickers[pid].crate_kg, w.pickers[pid].phase, w.pickers[pid].pick_left = w.box_kg, P.WAITING, 0.0
        if ask != "none":
            home = (x, y + away * 2.0)                       # 頼まれて、入口の側へ 2 m 寄った所
            if st == "walk":
                home = (x, y)
            to = end if ask == "end" else y - away * 3.0
            tr.displaced[pid] = home
            tr.asking[0][pid] = to
            tr.ask[pid] = (0, 0, to)
    fs, flips, stuck, both, clock = {}, 0, 0, 0, 0.0
    run_v = run_b = 0
    prev = None
    for k in range(n):
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        flips_step(w, fs)
        flips = max(flips, fs["run"])
        now = (r.pos, tuple(p.pos for p in w.pickers))
        moved = prev is None or now[0] != prev[0]
        run_v = run_v + 1 if (not moved and not hs.still and r.phase is RS.TO_PICKUP) else 0
        anyone = prev is None or now != prev
        run_b = run_b + 1 if (not anyone and tr.displaced) else 0
        stuck, both = max(stuck, run_v), max(both, run_b)
        prev = now
    return {"flips": flips, "stuck": stuck, "frozen": both}


@pytest.mark.parametrize("case", [c for i, c in enumerate(sweep_cases()) if i % 97 == 0])
def test_sweep_representatives_do_not_flip(trials, case):
    """§2.9 の 8・§2.5 の 1 の総当たりの代表（97 おきに 1 つ）。全部は post/sweep14.py で 1 度流す（§6.7）。"""
    out = sweep_one(trials, case)
    assert out["flips"] < 20 and out["frozen"] < 40, out


@pytest.mark.parametrize("top", [True, False])
def test_an_old_ask_does_not_come_back_after_loading(trials, top):
    """§2.9 の 8 の 1: 乗り物が入口に止まっている間に、満杯の人 0（入口のきわで、道の途中へ頼まれていた人）が、乗り物へ
    載せに出て戻る。止まっている間は頼み直さないので、その頼みは帳面から消える。乗り物が動き出しても、古い行き先は
    出し直されない（直す前は、人がその行き先で立ち、乗り物がその人に止められ、誰も動かなかった）。"""
    case = (top, False, ("pick", "none", "mid"), ("wait", "mid", "near"))
    assert case in sweep_cases()
    out = sweep_one(trials, case)
    assert out["flips"] < 20 and out["frozen"] < 40 and out["stuck"] < 40, out


# ---- §2.5 の 7（R1）の総当たり（30 × 100 m。番号 215 の押す形・戻す形を出す置き方）----
SIDES, JOBS, PYS, DIRS, CARRIERS, SANDWICH = ("front", "back", "beside"), ("team", "depot"), (20.0, 50.0, 80.0), (1.0, -1.0), \
    ("none", "same", "facing", "same_b", "facing_b"), (False, True)
LONG_LEVELS = (("C_v14_e5_t1200", "vsp_r25"), ("B_k10", "vsp_r20"), ("B_k17", "vsp_r25"))


def long_cases() -> list[tuple]:
    """真ん中の通路の摘む人 P（y 20・50・80、摘む向き + / −）に対して、乗り物が前の側（まだ摘んでいない側、5 m）・
    後ろの側（5 m）・横の範囲のすぐ外（前の側）× 用（組のそばへ・満杯で拠点へ）× 運ぶ人 K（無し・乗り物と同じ向きへ
    運ぶ・向かい合う。乗り物の前 2 m か後ろ 2 m〈_b〉。運んだ後は、戻る先がそこの戻る人）× 挟む 2 人目 Q（乗り物の、P と反対の側 4 m）の有無 × 3 機体。外す組: 乗り物か Q が通路に収まらない。"""
    out = []
    for lv, trn in LONG_LEVELS:
        for side in SIDES:
            for job in JOBS:
                for py in PYS:
                    for d in DIRS:
                        for k in CARRIERS:
                            for q in SANDWICH:
                                out.append((lv, trn, side, job, py, d, k, q))
    return out


def long_one(trials, case, n: int = 1200, room: int | None = None, two: bool = False) -> dict:
    """1 つの置き方を n tick 回す。返す物: L2（越えられない真ん中の通路の人に、乗り物の進む先の側へ頼んだ回数。用ごと）、
    push_m（その人が戻る先から、乗り物の進む先の側へ離れた最大の道のり）、L1_m（運ぶ人が、頼まれて自分の行き先と
    反対へ歩いた道のり）、exits（R1 で出た回数）、flips・frozen（総当たり 1 と同じ）。置けない組は None。"""
    lv, trn, side, job, py, d, kk, q = case
    t = one(trials, lv, training=trn)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=100.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    hs, r, tr = w.haul, w.robots[0], w.traffic
    H = w.field.H
    cx = hs.lines[1] * float(w.lane_pitch)
    hs.cur[:] = [1] * len(hs.cur)
    band = tr.rules.band(0)
    L = tr.rules.sizes[0].length
    vy = {"front": py + d * 5.0, "back": py - d * 5.0, "beside": py + d * (band + 0.1)}[side]
    qy = vy + (vy - py) / abs(vy - py) * 4.0
    if not (L / 2.0 <= vy <= H - L / 2.0) or (q and not (0.5 <= qy <= H - 0.5)):
        return None
    W.enter(w, 0, (cx, vy), far=vy > py)                     # P の側を通らずに入れる
    r.phase, r.target = RS.TO_PICKUP, None
    for i in range(4):
        W.place(w, i, (cx + 12.5, 50.0), kg=1e6)
        w.pickers[i].work_since_break_s = -1e9
    ys = lambda y0: [y0 + d * 0.5 * j for j in range(int(((H - y0) if d > 0 else y0) / 0.5))]
    W.walker(w, 2, cx - 0.8, ys(py), 1e6, 0.0)               # P（摘む人）
    if q:
        W.walker(w, 0, cx + 0.8, [qy + d * 0.5 * j for j in range(4)], 1e6, 0.0)
    if job == "depot":
        r.bin_count = int(t.phys.robot.bin_capacity)
    elif room is not None:
        r.bin_count = int(t.phys.robot.bin_capacity) - room   # 荷台の空きを room 箱にする（R2 の予約を見る）
    haul._update_spot(w, force=True)
    goal_y = (haul.stand_of(w) or haul.entrance(w))[1]
    tv = 1.0 if goal_y > vy else -1.0                         # 乗り物の進む向き（組のそばへの時）
    if kk != "none":
        end = (H if tv > 0 else 0.0) if kk.startswith("same") else (0.0 if tv > 0 else H)
        hs.spot, hs.spot_end = (cx + 1.0, end), end
        ky = vy + tv * 2.0 if not kk.endswith("_b") else vy - tv * 2.0   # _b: 乗り物の後ろ 2 m（運んだ後は、戻る先が乗り物の後ろの戻る人）
        _loader(w, 1, (cx + 0.8, ky))                         # K（満杯の箱を持つ。次の tick に運ぶ道を決める。運んだ後は戻る人）
        if two:
            _loader(w, 3, (cx + 0.8, ky + (ky - vy) / abs(ky - vy) * 1.0))   # 2 人目（K の 1 m 向こう。続けて来る）
    keep_spot = hs.spot, hs.spot_end
    orig_spot = haul._update_spot
    def fixed_spot(w, force=False):
        if kk != "none":
            w.haul.spot, w.haul.spot_end = keep_spot
        else:
            orig_spot(w, force)
    haul._update_spot = fixed_spot
    out = {"L2_team": 0, "L2_other": 0, "L2_pinned": 0, "L2_entr": 0, "push_m": 0.0, "L1_m": 0.0, "L1_ret_m": 0.0, "L1_other_m": 0.0, "exits": 0, "flips": 0, "frozen": 0, "reach": None}
    fs, clock, prev, run_b, seen = {}, 0.0, None, 0, {}
    try:
        for k in range(n):
            before = {i: w.pickers[i].pos for i in (0, 1, 2)}
            ry0 = r.pos[1]
            engine.step(w, t.phys, pol, clock, 0.5)
            team = r.phase is RS.TO_PICKUP and r.target is None       # この tick の用（頼みは、この tick の用で出る）
            goal_y = haul.post(w)[1] if team else goal_y
            clock += 0.5
            flips_step(w, fs)
            out["flips"] = max(out["flips"], fs["run"])
            move = r.pos[1] - ry0
            for i in (2, 0):                                  # 真ん中の通路の人
                a = tr.ask.get(i)
                if a is None or a[1] < tr.tick - 1:
                    seen.pop(i, None)
                    continue
                ahead = (a[2] - w.pickers[i].pos[1]) * (goal_y - r.pos[1] if team else move) > 1e-9
                if ahead and seen.get(i) != a[2]:
                    e = 0.0 if goal_y > r.pos[1] else H
                    pinned = team and haul._between(w, hs.lines[1], r.pos[1], e, carriers=False, homes=False)   # 出る道にも人（挟まれた）
                    out["L2_pinned" if pinned else ("L2_team" if team else "L2_other")] += 1
                    if team and not pinned and haul.stand_of(w) is None:
                        out["L2_entr"] += 1                                        # 43 m の形（止める位置が無く、入口へ）
                seen[i] = a[2]
                h = tr.displaced.get(i)
                if h is not None:
                    out["push_m"] = max(out["push_m"], abs(w.pickers[i].pos[1] - h[1]))
            if kk != "none":
                a = tr.ask.get(1)
                p1 = w.pickers[1]
                t1 = hs.trips.get(1)
                if p1.phase is P.SELF_TO_DEPOT and t1 is not None:
                    goal1, col = ((getattr(t1, "spot", None) or hs.spot)[1] if t1.kind == haul.TO_SPOT else r.pos[1]), "L1_m"
                elif p1.phase is P.SELF_RETURN and p1.home is not None:
                    goal1, col = p1.home[1], "L1_ret_m"                  # 戻る人: 行き先は戻る先
                else:
                    goal1 = None
                if a is not None and a[1] >= tr.tick - 1 and goal1 is not None:
                    dy = p1.pos[1] - before[1][1]
                    if dy * (goal1 - before[1][1]) < 0:
                        out[col if team else "L1_other_m"] += abs(dy)   # 組のそばへ行く用の時だけ線。ほかは見るだけ
            out["exits"] = getattr(hs, "n_leave", 0)
            if out["reach"] is None and job == "team" and hs.still and r.phase is RS.TO_PICKUP:
                out["reach"] = clock
            now = (r.pos, tuple(p.pos for p in w.pickers), round(sum(p.crate_kg for p in w.pickers), 9))
            run_b = run_b + 1 if now == prev and tr.displaced else 0
            out["frozen"] = max(out["frozen"], run_b)
            prev = now
    finally:
        haul._update_spot = orig_spot
    out["direct"] = hs.n_direct                               # 乗り物へ直接載せた箱
    out["over"] = int(r.bin_count > int(t.phys.robot.bin_capacity))
    out["push_m"] = round(out["push_m"], 2)
    for c in ("L1_m", "L1_ret_m", "L1_other_m"):
        out[c] = round(out[c], 2)
    return out


def return_cases() -> list[tuple]:
    """総当たり 2 の続き（戻る人。番号 215 の t 17,134・71,293 の形）: 乗り物は摘み終えた側の入口から 3 m 入った所、組の
    そばへ行く用。真ん中の通路の摘む人 P（y 50・80 か、入口からの向きで同じだけ）と、戻る人 R（戻る先が入口から 10 m・30 m、
    今いる所は戻る先の ±2 m、戻る先へ歩いている）× 3 機体 × 摘む向き + / −。"""
    return [(lv, trn, pd, d, hd, rd) for lv, trn in LONG_LEVELS for pd in (50.0, 80.0) for d in DIRS
            for hd in (10.0, 30.0) for rd in (-2.0, 2.0)]


def return_one(trials, case, n: int = 1200) -> dict:
    """1 つの置き方を n tick 回す。L1_ret_m: R が、頼まれて戻る先と反対へ歩いた道のり。push_m: P が戻る先から離れた最大。
    reach: 待つ所に着いた時刻。exits: R1 で出た回数。"""
    lv, trn, pd, d, hd, rd = case
    t = one(trials, lv, training=trn)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=100.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.0, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    hs, r, tr = w.haul, w.robots[0], w.traffic
    H = w.field.H
    cx = hs.lines[1] * float(w.lane_pitch)
    hs.cur[:] = [1] * len(hs.cur)
    y_of = (lambda s: s) if d > 0 else (lambda s: H - s)    # 入口（摘み終えた側）からの距離 → y
    W.enter(w, 0, (cx, y_of(3.0)), far=d < 0)
    r.phase, r.target = RS.TO_PICKUP, None
    for i in range(4):
        W.place(w, i, (cx + 12.5, 50.0), kg=1e6)
        w.pickers[i].work_since_break_s = -1e9
    ys = lambda y0: [y0 + d * 0.5 * j for j in range(int(((H - y0) if d > 0 else y0) / 0.5))]
    W.walker(w, 2, cx - 0.8, ys(y_of(pd)), 1e6, 0.0)         # P
    W.walker(w, 3, cx - 0.8, ys(y_of(hd)), 1e6, 0.0)         # R の摘む所
    p3 = w.pickers[3]
    p3.phase, p3.home, p3.pos = P.SELF_RETURN, (cx - 0.8, y_of(hd)), (cx + 0.8, y_of(hd + rd))
    haul._update_spot(w, force=True)
    out = {"L1_ret_m": 0.0, "push_m": 0.0, "reach": None, "exits": 0, "flips": 0}
    fs, clock = {}, 0.0
    for k in range(n):
        y3 = p3.pos[1]
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        flips_step(w, fs)
        out["flips"] = max(out["flips"], fs["run"])
        a = tr.ask.get(3)
        if p3.phase is P.SELF_RETURN and p3.home is not None and a is not None and a[1] >= tr.tick - 1:
            dy = p3.pos[1] - y3
            if dy * (p3.home[1] - y3) < 0:
                out["L1_ret_m"] += abs(dy)
        h = tr.displaced.get(2)
        if h is not None:
            out["push_m"] = max(out["push_m"], abs(w.pickers[2].pos[1] - h[1]))
        if out["reach"] is None and hs.still and r.phase is RS.TO_PICKUP:
            out["reach"] = clock
    out["exits"] = hs.n_leave
    out["L1_ret_m"], out["push_m"] = round(out["L1_ret_m"], 2), round(out["push_m"], 2)
    return out


@pytest.mark.parametrize("d", [1.0, -1.0])
@pytest.mark.parametrize("side,kk", [("back", "facing"), ("front", "facing"), ("beside", "same_b"), ("front", "same_b")])
def test_r2_a_carrier_meets_the_vehicle_in_the_aisle_and_loads_there(trials, d, side, kk):
    """§2.7 の 1 の 2（R2）: 箱を持った人が、置き場への道で、横を通れない空きのある乗り物（組のそばへ）に出会うと、置き場へ
    行かずにその乗り物へ載せる。頼まれて行き先と反対へ歩かない。上・下の入口（摘む向き + / −）。"""
    o = long_one(trials, ("B_k10", "vsp_r20", side, "team", 50.0, d, kk, False), n=400)
    assert o["direct"] >= 1 and o["L1_m"] <= 1.2 + 1e-9 and o["L2_team"] == 0 and o["over"] == 0
    assert o["flips"] < 20 and o["frozen"] < 40


@pytest.mark.parametrize("d", [1.0, -1.0])
def test_r2_two_carriers_and_room_for_one(trials, d):
    """R2 の予約: 荷台の空きが 1 箱で、2 人が続けて来る。載せるのは 1 箱だけ（荷台を超えない）。もう 1 人は置き場へ。"""
    o = long_one(trials, ("B_k10", "vsp_r20", "back", "team", 50.0, d, "facing", False), n=400, room=1, two=True)
    assert o["direct"] == 1 and o["over"] == 0 and o["flips"] < 20 and o["frozen"] < 40


@pytest.mark.parametrize("d", [1.0, -1.0])
def test_r1_the_vehicle_goes_round_instead_of_pushing_a_picker(trials, d):
    """§2.5 の 7（R1）: 人の前の側にいる乗り物は、人を前へ押さずに、今いる側の端へ出て、摘み終えた側の入口から入り直す
    （出入り 1 回）。3,600 tick で着き、行ったり来たりしない（番号 215 の 50 m の形）。"""
    o = long_one(trials, ("C_v14_e5_t1200", "vsp_r25", "front", "team", 50.0, d, "none", False), n=3600)
    assert o["L2_team"] == 0 and o["push_m"] <= 1.2 + 1e-9 and o["exits"] == 1 and o["reach"] is not None


@pytest.mark.parametrize("d", [1.0, -1.0])
def test_r3_a_returning_person_is_not_sent_away_from_home(trials, d):
    """§2.5 の 1（R3）: 戻る人は戻る先で見る。乗り物は、その後ろに止まり、戻る人を戻る先と反対へ歩かせない（番号 215 の
    t 17,134・71,293 の形）。"""
    o = return_one(trials, ("C_v14_e5_t1200", "vsp_r25", 50.0, d, 10.0, 2.0))
    assert o["L1_ret_m"] == 0.0 and o["reach"] is not None and o["flips"] < 20


def test_a_returner_behind_the_stopped_vehicle_goes_round(trials):
    """§2.7 の 8: 戻る先（y 8）の後ろ（y 5.3）に止まった軽トラの、手前（y 1）から戻る人は、横を通れないので、枕地を
    回って戻る先へ着く（R3 で、乗り物は戻る先の後ろに止まる）。止まらない。"""
    t, w, pol, cx = scene(trials, "B_k17")
    W.place(w, 1, (cx - 0.8, 1.0), kg=100.0)
    p1 = w.pickers[1]
    p1.phase, p1.home = P.SELF_RETURN, (cx - 0.8, 8.0)
    clock, rounded = 0.0, False
    for _ in range(600):
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        rounded = rounded or 1 in w.haul.via
        if p1.phase is P.PICKING and haul.stopped(w):
            break
    assert p1.phase is P.PICKING and p1.pos == (cx - 0.8, 8.0) and haul.stopped(w)
    assert rounded and not w.traffic.stalled


@pytest.mark.parametrize("level,training", [("A_base", "vsp_r25"), ("B_base", "vsp_r25"), ("A_base", "overhead")])
def test_a_crate_is_put_where_the_carrier_arrives_when_the_spot_moves(trials, level, training, monkeypatch):
    """§2.4 の 5・§2.8 の 5（番号 186 の形）: 人が置き場へ運ぶ途中で置き場が移っても、人は運び始めた時の置き場へ行き、
    着いたその所に箱を置く（箱が飛ばない）。その箱は乗り物が取りに行き、最後に全部の箱が拠点に着く。"""
    t = one(trials, level, training)
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=30.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.1, seed=0, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    orig, mv = haul._update_spot, {}

    def moved(w, force=False):                              # 最初の置き場へ運ぶ人が出たら、置き場を反対の端（棚は +10 m）へ移す
        orig(w, force)
        if "to" in mv:
            w.haul.spot, w.haul.spot_end = mv["to"]
    monkeypatch.setattr(haul, "_update_spot", moved)
    clock, cs, s0, put = 0.0, {}, None, []
    while not engine.done(w) and not w.traffic.stalled and clock < 2e5:
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        hs = w.haul
        if s0 is None:
            tr = next((q for q in hs.trips.values() if q.kind == haul.TO_SPOT), None)
            if tr is not None:
                s0 = tr.spot
                mv["to"] = (((s0[0], w.field.H - s0[1]), w.field.H - s0[1]) if hs.aisle
                            else ((s0[0], min(s0[1] + 10.0, w.field.H)), hs.spot_end))
        put += [g for g in w.ground if g.pos == s0 and g.cid not in {c.cid for c in put}]
        crates_step(w, t.phys, cs)
    assert s0 is not None and put, "置き場が移る前の置き場に、箱が置かれていない"
    assert cs["crate_off"] == 0 and cs["load_off"] == 0, cs
    assert engine.done(w) and not w.traffic.stalled
    total = sum(b.mass for u in w.board.units for b in u.bunches)
    assert abs(w.delivered_kg - total) <= 1e-6
    ids = {c[0] for c in w.crate_log}
    assert {c.cid for c in put} <= ids                       # 元の置き場の箱も、拠点に着いた


def _small(t, seed=0):
    cond = Condition(name="t", scale="t", field=Field(W=30.0, H=30.0), N=4, R=1, training=t.cond.training)
    w = runner.build_world(cond, t.phys, u=0.1, seed=seed, harvest_mode="adjacent")
    pol = get_policy("haul")
    haul.check(w, t.phys, pol)
    return w, pol


def test_a_carrier_helps_load_the_rest_at_the_spot(trials):
    """§2.8 の 2: A で、運搬車が置き場の箱を積んでいる時に着いた人は、運搬車が今いる所（pickup_radius 以内）の残りの箱の
    半分を手伝う（A_k17・2.5 m・10 kg・30 × 30 m・種 0。手伝いの判定を運搬車の真上〈EPS〉で見た版では 0 になった）。"""
    t = one(trials, "A_k17", "vsp_r25", "kg10")
    w, pol = _small(t)
    clock = 0.0
    while not engine.done(w) and not w.traffic.stalled and clock < 2e5:
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
    assert engine.done(w) and w.haul.n_help >= 1, w.haul.n_help


def test_a_carrier_loads_onto_the_cart_at_the_old_spot(trials):
    """§2.8 の 1・2: 置き場が移った後、前の置き場（その人が運び始めた時の置き場）のそばで箱を積んでいる運搬車（AT_PICKUP）に、
    着いた人は直接載せ、残りの箱の半分を手伝う（垣根 2.5 m・A_base・30 × 30 m・種 0。置き場は手で移す）。"""
    t = one(trials, "A_base", "vsp_r25", "kg20")
    w, pol = _small(t)
    hs, r = w.haul, w.robots[0]
    clock, pid = 0.0, None
    while pid is None and clock < 2e5:
        engine.step(w, t.phys, pol, clock, 0.5)
        clock += 0.5
        pid = next((q for q, x in hs.trips.items() if x.kind == haul.TO_SPOT and not x.loading), None)
    s0 = hs.trips[pid].spot
    orig = haul._update_spot
    new = ((s0[0], w.field.H - s0[1]), w.field.H - s0[1])

    def moved(w, force=False):
        orig(w, force)
        w.haul.spot, w.haul.spot_end = new
    haul._update_spot = moved
    try:
        hs.spot, hs.spot_end = new
        for i in range(2):                                    # 前の置き場に残る 2 箱（運搬車が積んでいる途中の形）
            w.ground.append(GroundCrate(cid=w.n_dropped, pid=pid, pos=s0, kg=20.0, t_put=clock))
            w.n_dropped += 1
        r.pos, r.phase, r.target, r.bin_count, r.carrying_kg = s0, RS.AT_PICKUP, None, 0, 0.0
        r.busy_s, hs.busy_kind = 300.0, "load"
        d0, h0 = hs.n_direct, hs.n_help
        while pid in hs.trips and not hs.trips[pid].loading and clock < 2e5:
            engine.step(w, t.phys, pol, clock, 0.5)
            clock += 0.5
        assert hs.n_direct == d0 + 1 and hs.n_help == h0 + 1, (hs.n_direct - d0, hs.n_help - h0)
    finally:
        haul._update_spot = orig
