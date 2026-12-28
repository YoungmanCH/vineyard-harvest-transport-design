"""最終実験（上位の設計の選び直しと、境界の近くの追加のほか）。計画は projects/22-final/plan.md。

実験: compare 段階と作業体系の比べ / screen 選別の確かめ / machine 機械の性能 / system 残りの作業体系と圃場 / check 確かめ用 / check_jam 混雑ありの確かめ用 / check_spec 機械の性能の確かめ用。
見込みの計算時間で約 10 分ずつのかたまりに分け、済むたびに results/final_a/<実験>_<初めの番号>.jsonl を書く。
済んだかたまりは飛ばすので、止めても続きから回せる。check で始まる 3 つの結果は、式を固定するまで開かない。
  python run_final_a.py count                                             本数を数えるだけ
  python run_final_a.py run <実験か all> <同時に回す本数> <機体の番号> <機体の数>    本番。all は、全部の実験を 1 つの列にし、重いかたまりから回す
  python run_final_a.py try <実験> <同時に回す本数>                         試し（計画 §5.2）
  python run_final_a.py heavy <同時に回す本数>                             重い組の計算時間の測り（計画 §5.2）
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import signal
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import run_cea14_cart_transport as c14
import run_cea18_handcart as c18
from run_cea12_help_harvest import level_setup as help_setup
from src.config.loader import load_setup, load_training_specs
from src.config.schema import TrafficParams
from src.domain.condition import BlocksSpec, Condition, CropSpec, DepotSpec
from src.domain.models.field import Field
from src.experiment.kappa_sweep import tree_setup
from src.sim_rt import engine, runner
from src.sim_rt.policy import get_policy

OUT = Path(__file__).resolve().parent / "results" / "final_a"
CHUNK_S, CHUNK_N, WALL_S = 600.0, 200, 10800          # かたまりの見込みの秒と本数の上限、1 本の計算の上限 [s]
FIT = sorted(((w, h) for w in (40.0, 100.0, 200.0) for h in (25.0, 50.0, 100.0, 150.0)), key=lambda p: (p[0] * p[1], p))
CHECK = ((60.0, 40.0), (50.0, 60.0), (150.0, 200.0), (250.0, 200.0))   # 会議版の S1・S2・L と、5 ha（垣根だけ）
SPACING = {"fit": {"overhead": (2.5, 4.0, 6.0), "overhead_nocross": (2.5, 4.0, 6.0), "vsp": (2.0, 2.5, 3.5)},
           "check": {"overhead": (3.0,), "overhead_nocross": (3.0,), "vsp": (3.0,)}}
YIELD = {"fit": (0.6, 1.0, 1.6), "check": (0.8, 1.2)}             # 基準の反収（棚 1.6・垣根 1.3 kg/m2）に掛ける倍率
RATE = {"fit": (1.5, 3.5, 8.5), "check": (2.5, 6.0)}              # 箱/h（20 kg の箱に換算）
PEOPLE = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
ROBOTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
KG = {"kg10": 10.0, "kg20": 20.0}
SPEED, U, KAPPA = 0.5, 0.10, 2
BIG = {"kg10": 9, "kg20": 5}                         # 約 100 kg を積むロボット（運転する運搬車は 10 箱・5 箱）
BIG_BODY = {"width": 0.58, "length": 1.40}           # その機体 [m]（DONKEY CP200。最大積載 200 kg）。荷台 1.12 × 0.532 m に、どちらの箱も 1 段 3 箱。10 kg は 3 段で 9 箱、20 kg は 2 段で 5 箱
BIG_ROBOTS = 10                                      # 100 kg を積む自律は、この台数まで（1 台で多く運ぶので）
HAND_S, MECH_S = 10.0, 20.0                          # 1 箱の荷役 [s]: 人、機構（16 の中心の値。仮定）
PICK_LIMIT_H = 80.0                                  # 摘むだけでこの時間を超える組は回さない（8 h × 10 日）
HAUL_LIMIT_H = 160.0                                 # 機構の台が運ぶだけでこの時間（期限の 2 倍）を超える組は回さない
MOVE_FROM_M2, MOVE_BLOCK_M2 = 10000.0, 5000.0        # 拠点を移す形を回す区画の下限、1 か所で受け持つ面積
CART_MIN_M = 2.63                                    # 運搬車が入れる棚の畝間の下限（決まりの (x4)）
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"
REPS = {"compare": 1, "screen": 3, "machine": 3, "system": 3, "check": 3, "check_jam": 3, "check_spec": 3,
        "fine": 1, "worker": 1, "narrow": 3, "check_worker": 3}
FULL, FULL2 = (100.0, 50.0), (200.0, 100.0)          # 27 通りの総当たりを残す区画（0.5 ha）と、fine で総当たりにする区画（2 ha）
MID_RATE = (2.2, 5.0)                                # fine の、間の収穫速度（確かめ用の 2.5・6.0 とは別の値）
WALK, SPREAD = (0.5, 1.2), (0.0, 0.2)                # worker の歩く速さ [m/s] と、摘む速さの個人差
BODY_KAPPA = (("w038", 1), ("w060", 2), ("w132", 2), ("w132", 8))    # 機体の幅と積める数（15-4）。1.32 m は、幅だけの効きを見る 2 箱も
HANDCART_W = 0.75                                    # 手押しの運搬車の全幅 [m]（F26-1。混雑ありの世界だけが読む。仮定）
SLOPE_WALK, SLOPE_LOAD = 0.42, 0.4                   # 傾斜 15 度の歩く速さ [m/s] と、積める数の倍率（21）


@dataclass(frozen=True)
class Farm:
    split: str        # fit（式を作る）・check（確かめる）
    W: float
    H: float
    training: str
    spacing: float
    yield_x: float
    rate: float


@dataclass(frozen=True)
class Design:
    way: str          # self1・self2・handcart・cart_wait・cart_near・follow_f1・follow_f2・hand（自律・人が積む）・mech（自律・機構が積む）
    crate: str
    N: int            # 摘む人（運転する人は入れない）
    R: int            # 台数（自分で運ぶ・手押しは 0）
    depot: str        # corner（隅に固定）・move（0.5 ha ごとに移す）


CARTS = {"cart_wait": "A_base", "cart_near": "B_base"}   # 14 の、置き場で待つ形・近くに止まる形


@dataclass(frozen=True)
class Var:
    """実験ごとに変える所。書かない物は、比べの実験（compare）と同じ。"""
    exp: str
    rep: int = 0
    body: str = ""            # 混雑ありの機体（w038・w060・w132）。空は混雑なし（運搬車はいつも混雑あり）
    kappa: int = KAPPA        # 1 回に運ぶ箱
    speed: float = SPEED      # 走る速さ [m/s]
    mech_s: float = MECH_S    # 機構が 1 箱を扱う時間 [s]
    walk: float = 0.0         # 歩く速さ [m/s]。0 は、もとの設定（0.79）のまま
    u: float = U              # 摘む速さの個人差（変動係数）
    case: str = ""            # system だけ: base・shared（共有。自分では運ばない）・zone・patrol・aisle・slope・loss・block_robot・block_both・slope_block・aisle_block


def farms() -> list[Farm]:
    """27 通り（畝間 × 反収 × 速度）は、区画と仕立てごとにずらした 9 通りにする（L9 直交表の 3 列。どの 2 項目の
    組も 1 回ずつ出る）。0.5 ha の 1 区画だけは、27 通りを全部残す（9 通りで足りるかを確かめる）。"""
    return [f for f in all_farms() if f.split == "check" or keep(f)]


def keep(f: Farm) -> bool:
    if (f.W, f.H) == FULL:
        return True
    k = SPACING["fit"][f.training].index(f.spacing) + YIELD["fit"].index(f.yield_x) + RATE["fit"].index(f.rate)
    return k % 3 == (FIT.index((f.W, f.H)) + list(SPACING["fit"]).index(f.training)) % 3


def all_farms() -> list[Farm]:
    return [Farm(sp, w, h, tr, s, y, p) for sp, plots in (("fit", FIT), ("check", CHECK)) for w, h in plots
            for tr, gaps in SPACING[sp].items() if (w, h) != CHECK[3] or tr == "vsp"
            for s in gaps for y in YIELD[sp] for p in RATE[sp]]


def designs() -> list[Design]:
    out = []
    for depot in ("corner", "move"):
        for crate in KG:
            for n in PEOPLE:
                one = ["self1", *(["self2"] if crate == "kg10" else []), "handcart"]
                out += [Design(w, crate, n, 0, depot) for w in one]
                out += [Design(w, crate, n, 1, depot) for w in CARTS if depot == "corner"]
                out += [Design(w, crate, n, n, depot) for w in ("follow_f1", "follow_f2")]
                out += [Design(w, crate, n, r, depot) for w in ("hand", "mech") for r in ROBOTS if r <= n]
    return out


def loads(d: Design, v: Var) -> list[Var]:
    """ロボットの積載: 2 箱と 100 kg の両方。ほかの運び方は、もとの積載のまま。"""
    if d.way not in ("follow_f1", "follow_f2", "hand", "mech"):
        return [v]
    big = [dataclasses.replace(v, kappa=BIG[d.crate], body=v.body and "big")] if d.way.startswith("follow") or d.R <= BIG_ROBOTS else []
    return [v, *big]


def pick_hours(f: Farm, d: Design) -> float:
    """歩きと運搬を入れない、摘むだけの時間 [h]（全員が休まず摘んだ時）。"""
    kg = f.W * f.H * load_training(f.training).crop_yield * f.yield_x
    return kg / (d.N * f.rate * 20.0)


def haul_hours(f: Farm, d: Design, v: Var) -> float:
    """機構が全部の箱を運ぶ時に、台数だけで決まる時間の見込み [h]（いつも満載・待ちなし・平均の距離）。"""
    boxes = f.W * f.H * load_training(f.training).crop_yield * f.yield_x / KG[d.crate]
    trip = 2.0 * ((f.W / 4.0 if d.depot == "corner" else 25.0) + f.H / 4.0) / v.speed
    return boxes * (2.0 * v.mech_s + trip / load(v.kappa, v)) / d.R / 3600.0


def runs(f: Farm, d: Design, v: Var) -> bool:
    """回す組か（計画 §3.8）。"""
    if d.depot == "move" and f.W * f.H < MOVE_FROM_M2:
        return False                                 # 小さい区画は、移す先が無い
    if d.way in CARTS and f.training != "vsp" and f.spacing < CART_MIN_M:
        return False                                 # 両側の摘む人の横を通れない
    if d.way == "mech" and haul_hours(f, d, v) > HAUL_LIMIT_H:
        return False                                 # 台が足りず、期限に遠く届かない
    return pick_hours(f, d) <= PICK_LIMIT_H + 1e-9


@lru_cache(maxsize=None)
def load_training(tr: str):
    return load_training_specs("cea09_pair")[tr]


@lru_cache(maxsize=None)
def base(exp: str):
    return load_setup(exp)


@lru_cache(maxsize=None)
def training(tr: str, spacing: float, yield_x: float):
    """仕立て。摘む手の速さは、同じ仕立ての基準の畑（反収 1.0 倍・棚 4.0 m・垣根 2.5 m）で 1 回だけ決める（15-3）。"""
    ref = load_training(tr)
    if ref.crop_yield * yield_x == ref.crop_yield and spacing == ref.row_spacing:
        return ref
    return dataclasses.replace(ref, name=f"{tr}_r{spacing}_y{yield_x}", row_spacing=spacing,
                               crop_yield=ref.crop_yield * yield_x, rate_ref=ref)


def _picker(s, rate: float, crate: str, **more):
    return s.picker.model_copy(update={"harvest_rate": rate * 20.0 / KG[crate], **more})


@lru_cache(maxsize=None)
def physics(way: str, crate: str, rate: float, v: Var = Var("compare")):
    """運び方ごとの物理。どれも終盤の手伝いあり。値は、もとの実験（12・14・18）の設定のまま。"""
    s12 = base("cea12_help_harvest")
    (on,) = [lv for lv in s12.help_sweep.levels if lv.enabled]
    s = help_setup(s12, on)
    if way in CARTS:
        s14 = base(c14.EXP)
        (lv,) = [x for x in s14.cart.levels if x.name == CARTS[way]]
        one = c14.level_setup(s14, lv, crate)
        one = one.model_copy(update={"picker": _picker(one, rate, crate, help=s.picker.help)})
        return tree_setup(slope(one, v), "adjacent", v.speed, v.u, load(one.kappa.levels[0], v))
    if way == "handcart":
        s18 = base(c18.EXP)
        one = c18._base(s18, KG[crate], rate * 20.0 / KG[crate], "handcart", [1],
                        {"enabled": True, "team_size": 1, "crates": load({"kg10": 5, "kg20": 4}[crate], v), "push_speed_cv": 0.0,
                         **({"width": HANDCART_W} if v.body else {})})
        phys = tree_setup(slope(one, v), "adjacent", SPEED, v.u, 1)
        return phys.model_copy(update={"traffic": traffic_of(v.body, crate)}) if v.body else phys   # 機体は、動かない 1 台の物
    load_s = v.mech_s if way in ("mech", "follow_f2") else HAND_S
    robot = s.robot.model_copy(update={"exchange_time": HAND_S, "ground_load_time": load_s, "unload_time_per_crate": load_s})
    one = s.model_copy(update={"crate": s.crate.model_copy(update={"capacity": KG[crate]}), "robot": robot,
                               "picker": _picker(s, rate, crate, self_carry_crates=2 if way == "self2" or (way == "hand" and crate == "kg10") else 1)})
    phys = tree_setup(slope(one, v), "adjacent", v.speed, v.u, 1 if way.startswith("self") else load(v.kappa, v))
    return phys.model_copy(update={"traffic": traffic_of(v.body, crate)}) if v.body else phys


def load(boxes: int, v: Var) -> int:
    """1 回に運ぶ箱。傾斜では 0.4 倍（切り捨て、少なくとも 1 箱）。"""
    return max(1, int(boxes * SLOPE_LOAD + 1e-9)) if "slope" in v.case else boxes


def slope(s, v: Var):
    """歩く速さ（手押しを押す速さも）を変える。傾斜か、作業者の値を変える時だけ。摘む手の速さの基準（rate_walk_ref）は、もとの歩く速さのまま（13・21）。"""
    walk = SLOPE_WALK if "slope" in v.case else v.walk
    if not walk:
        return s
    p = s.picker
    return s.model_copy(update={"picker": p.model_copy(update={"walk_speed_mean": walk,
                                                              "rate_walk_ref": p.rate_walk_ref or p.walk_speed_mean,
                                                              "handcart": p.handcart.model_copy(update={"push_speed_mean": walk})})})


def traffic_of(body: str, crate: str) -> TrafficParams:
    """混雑。機体は 15-4、箱・人・枕地の値は 14（運搬車とそろえる）。"""
    c, bodies = base(c14.EXP).cart, base("cea15_traffic").passing.bodies
    b = bodies["w060"].model_copy(update=BIG_BODY) if body == "big" else bodies[body]
    box = c.crates[crate]
    return TrafficParams(vehicle={"width": b.width, "length": b.length, "turn": b.turn},
                         crate={"length": box.length, "width": box.width, "height": box.height}, **c.common.model_dump())


METHOD = {"self1": "self_transport", "self2": "self_transport", "handcart": "handcart", "cart_wait": "haul",
          "cart_near": "haul", "follow_f1": "follow_f1", "follow_f2": "follow_f2", "hand": GATE, "mech": GROUND}


def method(d: Design, v: Var) -> str:
    return {"shared": "predictive_adaptive", "zone": "zone_predictive_adaptive", "patrol": "round_robin"}.get(v.case, METHOD[d.way])


def seed_of(f: Farm, v: Var) -> int:
    """人の速さの引き。圃場と回ごとに違い、同じ圃場・同じ回の設計どうしでは同じ。"""
    return zlib.crc32(f"{f}|{v.rep}".encode())


def condition(f: Farm, d: Design, v: Var = Var("compare")) -> Condition:
    """自分で運ぶ・手押しは、動かないロボットを 1 台置く（もとの実験と同じ。18 の sweeps）。"""
    field = Field(f.W, f.H, aisles=(f.H / 2.0,), aisle_width=2.0) if "aisle" in v.case else Field(f.W, f.H)
    kind = {"block_both": "both"}.get(v.case, "robot" if "block" in v.case else None)
    return Condition(name=f"{f.W:g}x{f.H:g}", scale="", field=field, N=d.N, R=max(d.R, 1),
                     training=training(f.training, f.spacing, f.yield_x),
                     depot=DepotSpec("subblock", MOVE_BLOCK_M2) if d.depot == "move" else None,
                     crop=CropSpec(loss=0.3, row_spread=0.5, vine_spread=0.5) if v.case == "loss" else None,
                     blocks=BlocksSpec(kind, per_ha=5.0, seed=v.rep + 1) if kind else None)


class TooLong(Exception):
    pass


def _alarm(*_):
    raise TooLong


def run_one(i: int, f: Farm, d: Design, v: Var) -> dict:
    """1 本。落ちても、わけを書いて残りを続ける。ok は、終わりまで回り、畑の全部の量が拠点に届いた時だけ 1。"""
    row = {"i": i, **dataclasses.asdict(f), **dataclasses.asdict(d), **dataclasses.asdict(v),
           "seed": seed_of(f, v), "ok": 0, "error": ""}
    t0 = time.process_time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(WALL_S)
    try:
        phys = physics(d.way, d.crate, f.rate, v)
        m, w = runner.run_condition_world(condition(f, d, v), phys, get_policy(method(d, v)), phys.rt.dt, phys.rt.max_time,
                                          u=v.u, seed=row["seed"], harvest_mode="adjacent")
        total = sum(b.mass for unit in w.board.units for b in unit.bunches)
        row |= dataclasses.asdict(m)
        row["total_kg"] = total
        row["ok"] = int(engine.done(w) and not m.stalled and abs(m.delivered_kg - total) < 1e-6)
    except TooLong:
        row["error"] = "too long"
    except Exception as e:                           # 1 本の誤りで、ほかを止めない。わけは表に残す
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        signal.alarm(0)
        row["cpu_s"] = round(time.process_time() - t0, 2)
    return row


Trial = tuple[int, Farm, Design, Var]
SMALL = ((100.0, 50.0), (100.0, 100.0), (200.0, 100.0))              # machine・system の代表の区画（0.5・1・2 ha）
TWO = (("overhead", 4.0), ("vsp", 2.5))                              # 代表の仕立てと畝間


def rep_farms(plots, kinds) -> list[Farm]:
    """代表の圃場（基準の反収・3.5 箱/h）。"""
    return [Farm("fit", w, h, tr, s, 1.0, 3.5) for w, h in plots for tr, s in kinds]


def compare() -> list[tuple[Farm, Design, Var]]:
    return [(f, d, v) for f in farms() if f.split == "fit" for d in designs() for v in loads(d, Var("compare"))]


@lru_cache(maxsize=None)
def ways() -> tuple[tuple[str, str, str], ...]:
    """運び方・箱・拠点の、回す組の全部。"""
    return tuple(dict.fromkeys((d.way, d.crate, d.depot) for d in designs()))


def crew(n: int, robots, depots=("corner", "move")) -> list[Design]:
    """人数 n の全部の運び方。designs() と同じ組で、人数と台数の水準だけを渡す。"""
    return [Design(w, c, n, r, dep) for w, c, dep in ways() if dep in depots
            for r in ((0,) if w.startswith("self") or w == "handcart" else (1,) if w in CARTS else (n,) if w.startswith("follow")
                      else [x for x in robots if x <= n])]


def fine() -> list[tuple[Farm, Design, Var]]:
    """比べの抜けを埋める（混雑なし、1 回。仕立ては TWO の 2 つ）。1 人・1 台刻み、間の収穫速度、2 ha の 27 通り。"""
    basic = [Farm("fit", w, h, tr, ref, 1.0, 3.5) for w, h in FIT for tr, ref in TWO]
    out = [(f, d) for f in basic for n in range(1, max(PEOPLE) + 1) for d in crew(n, range(1, n + 1), ("corner",))]
    out += [(dataclasses.replace(f, rate=p), d) for f in basic for p in MID_RATE for d in designs()]
    out += [(f, d) for f in all_farms() if f.split == "fit" and (f.W, f.H) == FULL2 and f.training in dict(TWO) for d in designs()]
    old, had = set(farms()), set(designs())            # compare で回す組は除く
    return [(f, d, v) for f, d in dict.fromkeys(out) if not (f in old and d in had) for v in loads(d, Var("fine"))]


def few_designs(people, robots, depots) -> list[Design]:
    return [d for n in people for d in crew(n, sorted({*robots, n}), depots) if d.way not in ("cart_wait", "follow_f2")]


def worker() -> list[tuple[Farm, Design, Var]]:
    """作業者の値（混雑なし、1 回）。収穫速度 × 歩く速さ、収穫速度 × 個人差。比べる相手は compare と fine の同じ圃場。"""
    vs = [Var("worker", walk=w) for w in WALK] + [Var("worker", u=u) for u in SPREAD]
    return [(Farm("fit", w, h, tr, ref, 1.0, p), d, x) for w, h in FIT for tr, ref in TWO for p in RATE["fit"]
            for d in few_designs((2, 4, 8, 15), (1, 3, 8), ("corner", "move")) for v in vs for x in loads(d, v)]


def narrow() -> list[tuple[Farm, Design, Var]]:
    """すれ違える畝間の境（幅 0.60 m どうしは 2.3 m）の両側。混雑ありとなし。"""
    return [(Farm("fit", w, h, "vsp", s, 1.0, p), Design(way, "kg20", n, r, "corner"), Var("narrow", body=b))
            for w, h in SMALL[1:] for s in (2.1, 2.4) for p in (3.5, 8.5) for way in ("hand", "mech")
            for n in (6, 10) for r in (2, 6) for b in ("", "w060")]


def check_worker() -> list[tuple[Farm, Design, Var]]:
    """作業者の値の確かめ用（混雑なし）。歩く速さと個人差は、worker で使わない値。"""
    return [(Farm("check", w, h, tr, 3.0, y, p), d, x) for w, h in CHECK[:3] for tr in ("overhead", "vsp") for y, p in ((0.8, 6.0), (1.2, 2.5))
            for d in few_designs((3, 6, 12), (1, 3), ("corner",)) for k in (0.65, 0.95) for u in (0.05, 0.15)
            for x in loads(d, Var("check_worker", walk=k, u=u))]


def check() -> list[tuple[Farm, Design, Var]]:
    return [(f, d, v) for f in farms() if f.split == "check" for d in designs() for v in loads(d, Var("check"))]


def check_jam() -> list[tuple[Farm, Design, Var]]:
    """混雑ありの確かめ用（隅の拠点）。垣根の畝間 2.2 m は、幅 0.60 m の 2 台がすれ違えない（境は 2.3 m）。
    小さい 2 区画は全部の設計、3・5 ha は先に決めた人数と台数だけ。棚（3 m）は小さい 2 区画だけ。"""
    jam = [(d, v) for d in designs() if d.depot == "corner"
           for v in loads(d, Var("check_jam", body="" if d.way in CARTS else "w060"))]
    few = [(d, v) for d, v in jam if d.N in (6, 10, 15, 20) and d.R in (0, 1, 2, 3, 5, 8, 12, 20, d.N)]
    small = [Farm("check", w, h, "vsp", 2.2, y, p) for w, h in CHECK[:2] for y in YIELD["check"] for p in RATE["check"]]
    small += [Farm("check", *CHECK[0], "overhead", 3.0, 0.8, 6.0), Farm("check", *CHECK[1], "overhead", 3.0, 1.2, 2.5)]
    large = [Farm("check", w, h, "vsp", 2.2, 0.8, 6.0) for w, h in CHECK[2:]]
    free = [(d, dataclasses.replace(v, body="")) for d, v in jam if v.body]      # 同じ圃場の混雑なし（混雑の補正だけの外れを見る）
    return [(f, d, v) for f in small for d, v in jam + free] + [(f, d, v) for f in large for d, v in few]


def screen() -> list[tuple[Farm, Design, Var]]:
    """隅の拠点の全部の設計を、混雑ありとなしの両方で回す。運搬車は混雑の世界でしか使えないので、1 回ずつ。"""
    plots = ((100.0, 25.0), (100.0, 100.0), (200.0, 100.0))
    return [(f, d, v) for f in rep_farms(plots, (("vsp", 2.0), ("vsp", 2.5))) + rep_farms(plots[:2], TWO[:1])
            + [Farm("fit", *plots[1], tr, s, 1.0, 8.5) for tr, s in (("vsp", 2.0), ("overhead", 4.0))]
            for d in designs() if d.depot == "corner" for b in ("", "w060")
            if not (b and d.way in CARTS) for v in loads(d, Var("screen", body=b))]


def check_spec() -> list[tuple[Farm, Design, Var]]:
    """機械の性能の確かめ用（混雑なし）。区画・反収・収穫速度・積載・速さ・機構の時間のどれも、machine で使わない値。"""
    out = []
    for w, h in CHECK[:3]:
        for f in (Farm("check", w, h, tr, 3.0, y, p) for tr in ("overhead", "vsp") for y, p in ((0.8, 6.0), (1.2, 2.5))):
            for d in (Design(way, c, n, r, "corner") for way in ("hand", "mech") for c in KG for n, r in ((6, 1), (6, 3), (12, 1), (12, 3), (12, 6))):
                out += [(f, d, Var("check_spec", kappa=k, speed=v, mech_s=s)) for k in (3, 6) for v in (0.4, 0.8)
                        for s in ((15.0, 30.0) if d.way == "mech" else (MECH_S,))]
    return out


def machine() -> list[tuple[Farm, Design, Var]]:
    out = []
    ds = [Design(w, c, n, r, "corner") for w in ("hand", "mech") for c in KG for n in (4, 8, 15) for r in (1, 2, 3, 5, 8) if r <= n]
    for f in rep_farms(SMALL, TWO):                  # 積載・速さ・機構の時間（混雑なし）
        for d in ds:
            grid = [(k, v, MECH_S) for k in (1, 2, 4, 8) for v in (0.3, 0.5, 1.0)]
            grid += [(k, SPEED, s) for k in (1, 2, 4, 8) for s in (10.0, 40.0)] if d.way == "mech" else []
            out += [(f, d, Var("machine", kappa=k, speed=v, mech_s=s)) for k, v, s in grid]
    for f in rep_farms(SMALL[:2], (("vsp", 2.0), ("vsp", 2.5), ("vsp", 3.5))):     # 幅（混雑あり）
        out += [(f, d, Var("machine", body=b, kappa=k)) for d in ds if d.N <= 8 for b, k in BODY_KAPPA
                if not (b == "w132" and d.way == "mech" and f.spacing < 2.5)]      # 畝の箱 1 つの横も通れない
    return out


def system() -> list[tuple[Farm, Design, Var]]:
    out = []
    for f in rep_farms(SMALL, TWO):
        for c in KG:
            for n in (4, 8, 15):
                shared = [Design(w, c, n, r, "corner") for w in ("hand", "mech") for r in (1, 2, 3, 5, 8) if r <= n]
                free = [Design("self1", c, n, 0, "corner"), Design("follow_f1", c, n, n, "corner"), *shared]
                more = [Design("handcart", c, n, 0, "corner"), Design("cart_near", c, n, 1, "corner")]
                for case in ("base", "slope", "loss", "aisle", "block_robot", "block_both", "slope_block", "aisle_block"):
                    if "aisle" not in case or f.H >= 100.0:                            # 50 m の畝は、区切らない
                        out += [(f, d, Var("system", case=case)) for d in free]
                    if case in ("base", "slope", "loss"):                          # ほかとは一緒に使えない
                        out += [(f, d, Var("system", case=case)) for d in more]
                out += [(f, d, Var("system", case=case, u=u)) for case in ("shared", "zone", "patrol") for u in (U, *SPREAD)
                        for d in shared if d.way == "hand"]                        # 割り当て方は、個人差 0・10・20% で比べる
    return out


EXPS = {"compare": compare, "screen": screen, "machine": machine, "system": system, "check": check, "check_jam": check_jam, "check_spec": check_spec,
        "fine": fine, "worker": worker, "narrow": narrow, "check_worker": check_worker}
FIRST = ("compare", "screen", "fine", "worker")       # 先に終わらせる物（実験 6 の候補と、残す数 K を決めるのに要る）


def table(exp: str) -> list[Trial]:
    """番号は、実験ごとに 0 から。反復は、同じ条件を続けて並べる。"""
    one = [(f, d, v) for f, d, v in EXPS[exp]() if runs(f, d, v)]
    return [(i, *x) for i, x in enumerate((f, d, dataclasses.replace(v, rep=k)) for f, d, v in one for k in range(REPS[exp]))]


# 1 刻みの計算 [us]（0.5 ha・人数＋台数が 8 のとき）。試し 318 本の実測から（1 本の外れは、おおむね 0.4〜2.4 倍）。
# かたまりを分け、重い順に並べるためだけに使う。手押しの混雑ありは、自分で運ぶ形の比（2 倍）で置いた。
COST = {"cart": (351.0, 351.0), "follow": (78.0, 2765.0), "handcart": (52.0, 103.0), "hand": (328.0, 1413.0),
        "mech": (61.0, 831.0), "self": (49.0, 100.0)}                     # 混雑なし、混雑あり


def hours(f: Farm, d: Design, v: Var) -> float:
    """完了時間の見込み [h]。機構が全部の箱を運ぶ形は、台数だけで決まる時間のほうが長い事がある。"""
    pick = pick_hours(f, d) * 1.15
    return max(pick, haul_hours(f, d, v)) if d.way == "mech" else pick


def cost_s(f: Farm, d: Design, v: Var = Var("compare")) -> float:
    jam = bool(v.body) or d.way in CARTS
    area, crew = (0.52, 1.06) if jam else (0.12, 0.84)
    unit = next(x for k, x in COST.items() if d.way.startswith(k) and (k != "hand" or d.way == "hand"))[jam]
    n = d.N + d.R
    return hours(f, d, v) * 7200.0 * unit * 1e-6 * (f.W * f.H / 5000.0) ** area * (n / 8.0) ** crew


def chunks(trials: list[Trial]) -> list[tuple[str, list[Trial]]]:
    """区画をまたがず、見込みの秒と本数の上限で切る。"""
    out: list[list[Trial]] = []
    total, key = 0.0, None
    for t in trials:
        now, s = (t[1].W, t[1].H), cost_s(*t[1:])
        if now != key or total + s > CHUNK_S or len(out[-1]) >= CHUNK_N:
            out.append([])
            total, key = 0.0, now
        out[-1].append(t)
        total += s
    return [(f"{c[0][3].exp}_{c[0][0]:06d}", c) for c in out]


def run_chunk(name: str, trials: list[Trial]) -> tuple[int, int]:
    rows = [run_one(*t) for t in trials]
    tmp = OUT / f"{name}.{os.getpid()}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, OUT / f"{name}.jsonl")
    return len(rows), sum(1 - r["ok"] for r in rows)


def queue() -> list[tuple[str, list[Trial]]]:
    """全部の実験を 1 つの列にする。実験 6 の準備に要る物（FIRST）が先で、それぞれの中は見込みの重いかたまりから。"""
    todo = [c for exp in EXPS for c in chunks(table(exp))]
    return sorted(todo, key=lambda c: (c[1][0][3].exp not in FIRST, -sum(cost_s(*t[1:]) for t in c[1]), c[0]))


def heavy_trials() -> list[Trial]:
    """計算時間の測り: 混雑ありの screen と check_jam で、仕立てと運び方ごとに、見込みがいちばん重い 1 本ずつ。"""
    out = []
    for exp in ("screen", "check_jam"):
        best: dict = {}
        for t in table(exp):
            key = (t[1].training, t[2].way)
            if (t[3].body or t[2].way in CARTS) and (key not in best or cost_s(*t[1:]) > cost_s(*best[key][1:])):
                best[key] = t
        out += best.values()
    return sorted(out, key=lambda t: -cost_s(*t[1:]))


def try_trials(trials: list[Trial]) -> list[Trial]:
    """試し: 運び方 × 箱 × 変える所の、どの値も 1 回は出るまで、軽い物から選ぶ（結果では選ばない）。"""
    seen: set = set()
    out = []
    for t in sorted(trials, key=lambda t: (cost_s(*t[1:]), t[0])):
        _, f, d, v = t
        if d.N == 1:                                 # 1 人の組は別に数える（軽いので、混ぜると、重い組の試しが減る）
            if (one := (d.way, d.crate, d.depot, bool(v.body), v.kappa, v.exp)) not in seen:
                seen.add(one)
                out.append(t)
            continue
        key = {(d.way, d.crate, bool(v.body), v.case), (d.way, d.depot), (d.way, v.body, v.kappa, f.spacing if v.body else 0),
               (d.way, v.speed), (d.way, v.mech_s), (d.way, v.walk), (d.way, v.u, v.case), (d.way, v.case, f.training), (f.W, f.H)}
        if key - seen and (d.N >= 8 or d.N == 4):
            seen |= key
            out.append(t)
    return out


def go(workers: int, todo: list[tuple[str, list[Trial]]]) -> None:
    """記録には、本数と、だめだった本数だけを出す（確かめ用の中身が目に入らないように）。"""
    OUT.mkdir(parents=True, exist_ok=True)
    left = [c for c in todo if not (OUT / f"{c[0]}.jsonl").exists()]
    logging.info("chunks: %d (left %d)", len(todo), len(left))
    n = bad = 0
    with ProcessPoolExecutor(workers) as ex:
        for k, job in enumerate(as_completed([ex.submit(run_chunk, *c) for c in left]), 1):
            a, b = job.result()
            n, bad = n + a, bad + b
            if k % 20 == 0 or k == len(left):
                logging.info("%s chunks %d/%d trials %d not_ok %d", time.strftime("%H:%M:%S"), k, len(left), n, bad)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1]
    if mode == "count":
        for exp in EXPS:
            mine = table(exp)
            logging.info("%s farms %d trials %d cost_h %.0f chunks %d try %d", exp, len({t[1] for t in mine}), len(mine),
                         sum(cost_s(*t[1:]) for t in mine) / 3600.0, len(chunks(mine)), len(try_trials(mine)))
            logging.info("  %s", dict(sorted(Counter(t[2].way for t in mine).items())))
        return
    if mode == "heavy":
        go(int(sys.argv[2]), [(f"heavy_{t[3].exp}_{t[0]:06d}", [t]) for t in heavy_trials()])
        return
    exp, workers = sys.argv[2], int(sys.argv[3])
    if mode == "run":
        me, groups = map(int, sys.argv[4:6])
        go(workers, (queue() if exp == "all" else chunks(table(exp)))[me::groups])
    elif mode == "try":
        go(workers, [(f"try_{exp}_{t[0]:06d}", [t]) for t in try_trials(table(exp))])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
