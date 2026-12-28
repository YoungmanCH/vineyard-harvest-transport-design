"""最終実験 6・7（混雑ありの選び直しと、境界の近くの追加）。計画書 22-final の 3.10。1 本の回し方は run_final_a.run_one のまま。

段ごとに、済んだ結果から候補の json（圃場・設計・積載の一覧）を作り（make）、回す（run）。check で始まる表は読まない。

  size    実験 7 の順 1。大きさの並びの圃場のうち compare に無い 24 の、混雑なしの探索（回 0）
  select  選定（混雑あり、回 1・2）。compare・fine から残した候補。圃場が size の物は select_size（中身は同じ）
  fill0   順 4。最安の設計の、両隣の人数の水準までの間を、混雑なしの回 0 で
  fill    順 4 の、良い 2 つずつを、混雑ありの回 1・2 で
  need    順 3。必要台数の境の両側を、混雑ありの 3 回で
  need2   順 3 の続き。回した端でも足りない時は上限まで、足りた時は下へ
  need3   順 3 の続き。足りる最小の台数の、すぐ下の間を 1 台刻みで埋める
  final   評価（混雑あり、回 3〜7）。選定（と fill）の 2 回で決めた設計と、必要台数の設計。need で済んだ回は回さない
  cart0   順 7。速い運搬車（0.8・1.4 m/s）の探索（回 0）
  cart    順 7。速さごとの上位を、回 1〜7 で（選ぶのは 1・2、測るのは 3〜7）
  crew    順 5。作業者の値と、拠点の降ろす場所を変えて、段階ごとの最安と次点を回 3〜7 で
  place   順 6。傾斜・被害・中間通路・通れない所で最安の段階が変わった組を、混雑ありの回 3〜7 で
  more    順 2。差が決まらない組を、回 8〜12 で

  python run_final_b.py make <段> <結果のフォルダ> <書き出す json> [k.json]
  python run_final_b.py count <候補の json>
  python run_final_b.py run   <候補の json> <同時に回す本数> <機体の番号> <機体の数>
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

import choose_k as K
import pick6 as P
import run_final_a as A

STAGES = {"size": (0,), "select": (1, 2), "select_size": (1, 2), "fill0": (0,), "fill": (1, 2), "need": (3, 4, 5), "need2": (3, 4, 5), "need3": (3, 4, 5), "final": (3, 4, 5, 6, 7), "more": (8, 9, 10, 11, 12), "cart0": (0,), "cart": (1, 2, 3, 4, 5, 6, 7), "crew": (3, 4, 5, 6, 7), "place": (3, 4, 5, 6, 7)}
FAST = (0.8, 1.4)                                             # 速い運搬車 [m/s]
FREE = ("size", "fill0")                                      # 混雑なしで回す段
SELECT = ("select", "select_size")
NEED = ("need", "need2", "need3")
SIZES = (25.0, 50.0, 75.0, 100.0, 125.0, 150.0)               # 順 1 の、畝の長さ [m]（幅は 100 m）
NEAR = 0.01                                                   # 「合わせて設計する得」の相手: 人力の最安から 1% 以内
FIXED_CREW = (4, 8)                                           # 人数を固定した相手
LIVES = 3                                                     # 機械を買った後: 選定に残す機械の数（値段の点ごと）
AREA = 5.0                                                    # 必要台数を決める設計を選ぶ時の、年の収穫面積 [ha]
CALL_S = 30.0                                                 # 必要台数の線: 頼んだ箱の平均の待ち [s]。畝に置く形は、中心の線の置く時間
MACHINES = P.KINDS[2:]                                        # 機械の 5 種類
SCENES = [(yen, area) for yen in P.PRICES for area in P.AREAS]  # 段階どうしを比べる、ロボットの値段と年の収穫面積
MAIN = P.Mode()                                               # 本文の数字に使う費用の形
Key = tuple[A.Design, int]                                    # 設計と積載
FASTER = 1.4                                                  # 順 5 の、収穫速度の倍率
VALUES = [(1.0, {"walk": w}) for w in A.WALK] + [(1.0, {"case": c}) for c in ("hand5", "hand15", "spots2")] + [(1.0, {"u": u}) for u in A.SPREAD] \
    + [(FASTER, v) for v in ({}, *({"walk": w} for w in A.WALK))]                 # 順 5 で変える値: (収穫速度の倍率, Var の値)
PLACES = ("slope", "loss", "aisle", "block_robot", "block_both", "slope_block", "aisle_block")   # 順 6 の場面


# ===== 順 5 で変える値のうち、Var に無い物（人が箱を扱う時間・拠点の降ろす場所） =====
_physics = A.physics


@lru_cache(maxsize=None)
def physics(way: str, crate: str, rate: float, v: A.Var = A.Var("compare")):
    """case が hand5・hand15 なら、人が箱を 1 回扱う時間（もとは 10 s）の全部をその秒に、spots2 なら、拠点で同時に降ろせる台数を 2 に。
    機構が積む・降ろす時間（mech・追従 F2）は変えない。ほかの case は、もとのまま。"""
    if v.case not in ("hand5", "hand15", "spots2"):
        return _physics(way, crate, rate, v)
    phys = _physics(way, crate, rate, dataclasses.replace(v, case=""))
    if v.case == "spots2":
        return phys.model_copy(update={"traffic": phys.traffic.model_copy(update={"depot_spots": 2})}) if phys.traffic else phys
    s, r, p = float(v.case[4:]), phys.robot, phys.picker
    robot = {"exchange_time": s} | ({} if way in ("mech", "follow_f2") else {"ground_load_time": s, "unload_time_per_crate": s})
    cart = p.handcart.model_copy(update={"swap_time": s}) if way == "handcart" else p.handcart
    new = {"robot": r.model_copy(update=robot), "picker": p.model_copy(update={"self_unload_time": s, "drop_time": s, "handcart": cart})}
    if phys.haul is not None and phys.haul.cross_time:
        new["haul"] = phys.haul.model_copy(update={"cross_time": s})
    return phys.model_copy(update=new)


A.physics = physics                                           # run_one が読む。子のプロセスも、この台本を読み込んでから回す


# ===== 回す本 =====
def body_of(stage: str, f: A.Farm, d: A.Design, kappa: int) -> str:
    """回す世界。運搬車はいつも混雑あり、混雑ありで回せない手押しは混雑なし、ほかは混雑ありの機体。"""
    if stage in FREE or d.way in A.CARTS or not K.can_jam(f, d):
        return ""
    return "big" if kappa > A.KAPPA else "w060"


def trials(plan: dict) -> list[A.Trial]:
    stage, out = plan["stage"], []
    for one in plan["designs"]:
        f, d, k = A.Farm(**one["farm"]), A.Design(**one["design"]), one["kappa"]
        out += [(f, d, A.Var(stage, rep=rep, body=body_of(stage, f, d, k), kappa=k, speed=one.get("speed", A.SPEED), **one.get("var", {}))) for rep in one["reps"]]
    return [(i, *x) for i, x in enumerate(out)]


def rank(f: A.Farm) -> int:
    """時間か費用が足りない時の順: 373 圃場（compare と、大きさの並び）、2 ha の総当たり、間の収穫速度。"""
    return 2 if f.rate in A.MID_RATE else 0 if (f.W, f.H) != A.FULL2 or f.rate not in A.RATE["fit"] or A.keep(f) else 1   # 順 5 の 1.4 倍の速度は、先に回す


def order(plan: dict) -> list:
    todo = A.chunks(trials(plan))
    return sorted(todo, key=lambda c: (rank(c[1][0][1]), -sum(A.cost_s(*t[1:]) for t in c[1]), c[0]))


def dump(stage: str, keep: dict, path: str, done=None, **note) -> None:
    """done は（圃場, 設計, 積載）→ 済んだ回。同じ種の同じ世界なので、もう回さない。"""
    rows = [{"farm": dataclasses.asdict(f), "design": dataclasses.asdict(d), "kappa": k, "reps": [r for r in STAGES[stage] if r not in (done or {}).get((f, d, k), ())]}
            for f in sorted(keep, key=str) for d, k in sorted(keep[f], key=str)]
    Path(path).write_text(json.dumps({"stage": stage, **note, "designs": rows}, ensure_ascii=False))
    logging.info("%s 圃場 %d 設計 %d 本 %d", stage, len({str(r["farm"]) for r in rows}), len(rows), sum(len(r["reps"]) for r in rows))


# ===== 1 つの圃場の記録 =====
class Field:
    """1 つの圃場の記録を、設計ごとに持つ。rows は、設計 → 回の並び（全部の回がそろった物だけ）。"""

    def __init__(self, farm: A.Farm, got: dict[Key, list[P.Row]], fair: bool, factor=None):
        self.farm, self.got, self.fair, self.factor = farm, got, fair, factor

    @lru_cache(maxsize=None)
    def pool(self, kind: str, big: bool | None) -> list[Key]:
        return [k for k in self.got if kind in P.kinds(k[0].way) and big in (None, k[1] > A.KAPPA)]

    @lru_cache(maxsize=None)
    def real(self, k: Key) -> tuple[float, float, float]:
        """(完了時間の最大 [h]、箱が待つ時間の最大 [h]、順位に使う完了時間の平均 [h])。探索では、混雑の倍率を掛ける。"""
        v = self.got[k]
        x = self.factor(v[0]) if self.factor else 1.0
        return max(r.hours for r in v) * x, max(r.wait_h for r in v), float(np.mean([P.fair_hours(r) if self.fair else r.hours for r in v])) * x

    @lru_cache(maxsize=None)
    def keeps(self, k: Key, line: tuple) -> bool:
        t, w, _ = self.real(k)
        return t <= line[0] and w <= line[1]

    @lru_cache(maxsize=None)
    def ab(self, kind: str, k: Key, mode: P.Mode) -> tuple[float, float]:
        return P.cost(kind, self.got[k][0], mode, self.real(k)[2])

    def cheap(self, kind: str, keys: list[Key], mode: P.Mode, line: tuple, q: float, cap: float = math.inf, top: int = 1, pick: bool = False) -> list[tuple[float, Key]]:
        """線を守る設計のうち、値段 q で安い順に top 個の（費用, 設計）。cap は人数の上限（pick なら、摘む人だけを数える）。"""
        ok = [(a + q * b, str(k), k) for k in keys if self.keeps(k, line) and (k[0].N if pick else P.people(kind, k[0], mode.stay)) <= cap for a, b in (self.ab(kind, k, mode),)]
        return [(c, k) for c, _, k in sorted(ok)[:top]]

    def between(self, kind: str, keys: list[Key], mode: P.Mode, line: tuple) -> set[Key]:
        """値段の点の間も含めて、どこかの値段で最安になる設計。"""
        ok = [k for k in keys if self.keeps(k, line)]
        if not ok:
            return set()
        ab = np.array([self.ab(kind, k, mode) for k in ok])
        return {ok[i] for i in P.envelope(ab[:, 0], ab[:, 1], *P.span(kind, mode))}


def fields(folder: Path, exps: tuple[str, ...], reps: tuple[int, ...], fair: bool, factor=None) -> dict[A.Farm, Field]:
    """reps の回が全部そろった設計だけ。同じ設計の同じ回が 2 つの段にあれば、結果は同じなので 1 つにする。"""
    by: dict = defaultdict(lambda: defaultdict(dict))
    for r in P.read(folder, exps):
        if r["ok"] and r["rep"] in reps:
            row = P.of_record(r)
            by[row.farm][(row.design, row.kappa)][row.rep] = row
    return {f: Field(f, {k: [v[r] for r in reps] for k, v in g.items() if len(v) == len(reps)}, fair, factor) for f, g in by.items()}


# ===== 合わせて設計する得の相手 =====
def humans(x: Field, near: float | None, top: int, line: tuple = P.CENTER) -> set[Key]:
    """人力の設計: 最安から near 以内の全部（near が無ければ安い順に top 個）と、人数を 4 人・8 人に固定した最安。中心の線、本文の費用の形。"""
    got = sorted((c, str(k), k) for kind in P.KINDS[:2] for c, k in x.cheap(kind, x.pool(kind, None), MAIN, line, 0.0, top=len(x.got)))
    if not got:
        return set()
    out = {k for c, _, k in got if c <= got[0][0] * (1.0 + near)} if near is not None else {k for _, _, k in got[:top]}
    for n in FIXED_CREW:
        out |= {k for _, _, k in [g for g in got if g[2][0].N == n][:1]}
    return out


def add_machine(human: A.Design, keys: list[Key]) -> list[Key]:
    """人力の人数・箱・拠点のまま、機械だけを足した設計。運搬車は、いつも隅。"""
    return [k for k in keys if k[0].N == human.N and k[0].crate == human.crate and k[0].depot == ("corner" if k[0].way in A.CARTS else human.depot)]


def rivals(x: Field, near: float | None, top: int, line: tuple = P.CENTER) -> set[Key]:
    out = humans(x, near, top, line)
    for h, _ in list(out):
        for kind in MACHINES:
            for big in (False, True):
                keys = add_machine(h, x.pool(kind, big))
                for q in P.points(kind, MAIN):
                    out |= {k for _, k in x.cheap(kind, keys, MAIN, line, q)}
    return out


# ===== 機械を買った後に、条件が変わる場合 =====
def years(all_farms: dict[A.Farm, Field]) -> list[list[Field]]:
    """27 通りを総当たりした 0.5 ha と 2 ha の、基準の畝間の 9 つ（反収 3 × 収穫速度 3）の組。9 つがそろう物だけ。"""
    out = []
    for w, h in (A.FULL, A.FULL2):
        for tr in A.SPACING["fit"]:
            nine = [A.Farm("fit", w, h, tr, A.load_training(tr).row_spacing, y, p) for y in A.YIELD["fit"] for p in A.RATE["fit"]]
            if all(f in all_farms for f in nine):
                out.append([all_farms[f] for f in nine])
    return out


def owned(nine: list[Field], yen: float, area: float) -> list[tuple[int, float, tuple, dict]]:
    """機械（種類・積載・台数）を 1 つに決めた時の、守れない年の数・最大の損・機械・年ごとの設計。良い順。機械の年の費用は、
    どの年も、買った数だけ掛かる（ロボットは yen 円、運搬車と手押しの台は自分の値段。年の収穫面積は area ha）。使う台数は、買った台数まで選べる。"""
    best: dict = {}                                            # (種類, 積載, 台数) → 年 → (人の費用, 設計)
    for i, x in [*enumerate(nine)] * 2:                        # 2 周めで、ほかの年にだけ出た台数も、全部の年に当てる
        for kind in P.KINDS:
            for big in (False, True):
                keys = [k for k in x.pool(kind, big) if x.keeps(k, P.CENTER)]
                ab = {k: x.ab(kind, k, MAIN) for k in keys}            # b は、買った物の数（手押しの台は人数）
                for r in {b for _, b in ab.values()} | {r for (kd, bg, r) in best if (kd, bg) == (kind, big)}:
                    can = [(ab[k][0], str(k), k) for k in keys if ab[k][1] <= r]
                    if can:
                        a, _, k = min(can)
                        best.setdefault((kind, big, r), {})[i] = (a + P.price_of(kind, yen, x.farm, area) * r, k)
    if not best:
        return []
    low = {i: min(m[i][0] for m in best.values() if i in m) for i in range(9) if any(i in m for m in best.values())}
    return sorted(((len(low) - len(m), max(c / low[i] - 1.0 for i, (c, _) in m.items()), name, {i: k for i, (_, k) in m.items()}) for name, m in best.items()),
                  key=lambda t: (t[0], t[1], str(t[2])))


# ===== 段ごとの候補 =====
@lru_cache(maxsize=None)
def late() -> frozenset[A.Farm]:
    """大きさの並びの 36 圃場のうち、compare に無い物。探索（size）が済んでから、別に選ぶ。"""
    return frozenset({A.Farm("fit", 100.0, h, tr, s, 1.0, p) for tr, s in A.TWO for h in SIZES for p in A.RATE["fit"]} - set(A.farms()))


def make_size(folder: Path, out: str, *_) -> None:
    """compare と同じ設計の全部。fine で済んだ物（隅の拠点の、1 人・1 台刻み）は除く。"""
    had = {(f, d, v.kappa) for f, d, v in A.fine()}
    dump("size", {f: {(d, v.kappa) for d in A.designs() for v in A.loads(d, A.Var("size")) if A.runs(f, d, v) and (f, d, v.kappa) not in had} for f in late()}, out)


def make_select(folder: Path, out: str, kfile: str, stage: str = "select") -> None:
    """探索（回 0）から、K の決まりのとおりに候補を残す。"""
    choice = json.loads(Path(kfile).read_text())
    if not choice["決定"]:
        raise SystemExit("K が決まっていない。回す前に伝える")
    k, factor = choice["決定"]["K"], None
    if choice["決定"]["倍率"]:
        factor = K.use(K.factors([P.of_record(r) for r in P.read(folder, ("screen", "screen_move")) if r["ok"]]))
    exps = ("compare", "fine", "size") if stage == "select_size" else ("compare", "fine")
    got = {f: x for f, x in fields(folder, exps, (0,), True, factor).items() if (f in late()) == (stage == "select_size")}
    rows = [v[0] for x in got.values() for v in x.got.values()]
    wide = tuple(x for x in P.LINES if str(x) in choice["K を大きくする線"])
    rest = tuple(x for x in P.LINES if x not in wide)
    keep: dict = defaultdict(set)
    for n, lines in ((k, rest), (max(k, K.WIDE), wide)):
        for f, s in (P.shortlist(rows, n, P.MODES, factor, lines) if lines else {}).items():
            keep[f] |= s
    a = sum(map(len, keep.values()))
    for f, x in got.items():
        for late_, long in P.SLACK:                            # 探索の 1 回だけで、相手を落とさない（候補と同じ余裕）
            keep[f] |= rivals(x, None, k, (P.CENTER[0] * (1 + late_), P.CENTER[1] * (1 + long)))
    b = sum(map(len, keep.values()))
    for nine in years(got):
        for yen, area in SCENES:
            for _, _, _, plan in owned(nine, yen, area)[:LIVES]:
                for i, key in plan.items():
                    keep[nine[i].farm].add(key)
    logging.info("候補 %d、得の相手で増えた %d、買った後で増えた %d", a, b - a, sum(map(len, keep.values())) - b)
    dump(stage, keep, out, K=choice["決定"])


def make_select_size(folder: Path, out: str, kfile: str) -> None:
    make_select(folder, out, kfile, "select_size")


def between(levels: tuple[int, ...], n: int) -> range:
    """n の 1 つ下の水準と 1 つ上の水準の間（両端は入れない）。"""
    return range(max((x for x in levels if x < n), default=0) + 1, min((x for x in levels if x > n), default=n + 1))


def make_fill0(folder: Path, out: str, *_) -> None:
    """中心の線・本文の費用の形で、運び方と値段の点ごとに最安の設計の、両隣の水準までの人数を全部足す。"""
    had = {(r.farm, r.design, r.kappa) for r in (P.of_record(x) for x in P.read(folder, ("compare", "fine", "size")))}
    keep: dict = defaultdict(set)
    for f, x in chosen(folder).items():
        for kind in P.KINDS:
            for q in P.points(kind, MAIN):
                for _, (d, k) in x.cheap(kind, x.pool(kind, None), MAIN, P.CENTER, q):
                    for n in between(A.PEOPLE, d.N):
                        base = round(d.R * n / d.N)
                        robots = {n} if d.way.startswith("follow") else {base - 1, base, base + 1} if d.way in ("hand", "mech") else {d.R}
                        for r in robots:
                            if d.way in ("hand", "mech") and not 1 <= r <= min(n, A.BIG_ROBOTS if k > A.KAPPA else n):
                                continue
                            new = dataclasses.replace(d, N=n, R=r)
                            if (f, new, k) not in had and A.runs(f, new, A.Var("fill0", kappa=k)):
                                keep[f].add((new, k))
    dump("fill0", keep, out)


def make_fill(folder: Path, out: str, *_) -> None:
    keep: dict = defaultdict(set)
    for f, x in fields(folder, ("fill0",), (0,), True).items():
        for kind in P.KINDS:
            for q in P.points(kind, MAIN):
                keep[f] |= {k for _, k in x.cheap(kind, x.pool(kind, None), MAIN, P.CENTER, q, top=2)}
    dump("fill", keep, out)


def chosen(folder: Path) -> dict[A.Farm, Field]:
    return fields(folder, SELECT, (1, 2), True)


def make_final(folder: Path, out: str, *_) -> None:
    """選定の 2 回の平均から、評価する設計を決める。"""
    got = chosen(folder)
    more, need = fields(folder, ("fill",), (1, 2), True), fleets(folder)
    keep: dict = defaultdict(set)
    for f, x in got.items():
        for kind in P.KINDS:
            for big in (False, True):
                keys = x.pool(kind, big)
                for mode in P.MODES:
                    for line in P.LINES:
                        for q in P.points(kind, mode):
                            keep[f] |= {k for _, k in x.cheap(kind, keys, mode, line, q)}
                            if mode == MAIN and line[1] == P.CENTER[1]:
                                keep[f] |= {k for cap in P.CAPS[1:] for pick in (False, True) for _, k in x.cheap(kind, keys, mode, line, q, cap, pick=pick)}
                        if mode == MAIN:
                            keep[f] |= x.between(kind, keys, mode, line)
            for q in P.points(kind, MAIN):                     # 間の人数が、元の設計より安ければ、それも測る
                old = x.cheap(kind, x.pool(kind, None), MAIN, P.CENTER, q)
                new = more[f].cheap(kind, more[f].pool(kind, None), MAIN, P.CENTER, q) if f in more else []
                keep[f] |= {k for c, k in new if not old or c < old[0][0]}
        keep[f] |= rivals(x, NEAR, 0)
        keep[f] |= {(dataclasses.replace(d, R=r), k) for (d, k), (_, r, _) in need[f].items() if r}
    for nine in years(got):
        for yen, area in SCENES:
            for _, _, _, plan in owned(nine, yen, area)[:1]:
                for i, key in plan.items():
                    keep[nine[i].farm].add(key)
    done: dict = defaultdict(set)
    for r in P.read(folder, NEED):
        w = P.of_record(r)
        done[(w.farm, w.design, w.kappa)].add(w.rep)
    dump("final", keep, out, done)


def enough(way: str, v: list[P.Row]) -> bool:
    """この台数で足りるか: 中心の線を全部の回で守り、人が積む形は、頼んだ箱の平均の待ち（回ごとの平均の、平均）も線以内。"""
    return all(r.hours <= P.CENTER[0] and r.wait_h <= P.CENTER[1] for r in v) and (way == "mech" or float(np.mean([r.call_s for r in v])) <= CALL_S)


def most(n: int, way: str, big: bool) -> int:
    """試す台数の上限: 人が積む形は人数まで、畝に置く形は人数の 2 倍まで。約 100 kg は 10 台、ほかは 20 台まで。"""
    return min(n if way == "hand" else 2 * n, A.BIG_ROBOTS if big else max(A.ROBOTS))


def ladder(sat: dict[int, bool], n: int, way: str, big: bool) -> set[int]:
    """混雑なしで見た足りる・足りない（台数 → 真偽）から、混雑ありで回す台数: 足りなかった最大の水準から、足りる最小の台数の 2 台上まで。
    どの台数でも足りない時は、最大の 2 つと、畝に置く形だけ人数の 2 倍まで。"""
    top = most(n, way, big)
    good = [r for r in sorted(sat) if all(sat[q] for q in sat if q >= r)]
    if not good:
        more = {math.ceil(1.25 * n), math.ceil(1.5 * n), 2 * n} if way == "mech" else set()
        return {r for r in {*sorted(sat)[-2:], *more} if r <= top}
    low = max((r for r in sat if r < good[0]), default=1)
    return {r for r in range(low, good[0] + 3) if r <= top}


def same_but_fleet(x: Field, d: A.Design, k: int) -> dict[int, bool]:
    """d と台数だけが違う設計の、台数 → 足りるか。"""
    return {e.R: enough(d.way, v) for (e, kap), v in x.got.items() if kap == k and dataclasses.replace(e, R=d.R) == d}


def needy(folder: Path) -> dict[A.Farm, set[Key]]:
    """必要台数を決める設計: 中心の線・本文の費用の形・代表の値段で最安の、自律の 2 つの運び方 × 積載ごとに 1 つ。"""
    return {f: {k for way in ("hand", "mech") for big in (False, True) for _, k in x.cheap(way, x.pool(way, big), MAIN, P.CENTER, P.price_of(way, P.PRICE, f, AREA))}
            for f, x in chosen(folder).items()}


def make_need(folder: Path, out: str, *_) -> None:
    free = fields(folder, ("compare", "fine", "size"), (0,), False)
    keep = {f: {(new, k) for d, k in s for r in ladder(same_but_fleet(free[f], d, k), d.N, d.way, k > A.KAPPA)
                for new in (dataclasses.replace(d, R=r),) if A.runs(f, new, A.Var("need", kappa=k))} for f, s in needy(folder).items()}
    dump("need", keep, out)


def make_need2(folder: Path, out: str, *_) -> None:
    """回した端で決まらない組の続き: いちばん多い台数でも足りなければ、上限まで 2 台おき。いちばん少ない台数でも足りれば、その下の全部。"""
    got, keep = fields(folder, ("need",), STAGES["need"], False), defaultdict(set)
    for f, s in needy(folder).items():
        for d, k in s if f in got else ():
            sat, top = same_but_fleet(got[f], d, k), most(d.N, d.way, k > A.KAPPA)
            if not sat:
                continue
            hi, lo = max(sat), min(sat)
            more = {*range(hi + 2, top + 1, 2), top} - set(sat) if not sat[hi] and hi < top else set(range(1, lo)) if all(sat.values()) else set()
            keep[f] |= {(dataclasses.replace(d, R=r), k) for r in more if r >= 1}
    dump("need2", keep, out)


def edge(sat: dict[int, bool]) -> tuple[int, int | None]:
    """(足りなかった最大の台数〈無ければ 0〉, それより多い台数でも足りる、最小の台数〈無ければ None〉)。"""
    low = max((r for r in sat if not sat[r]), default=0)
    return low, min((r for r in sat if r > low), default=None)


def make_need3(folder: Path, out: str, *_) -> None:
    got, keep = fields(folder, ("need", "need2"), STAGES["need"], False), defaultdict(set)
    for f, s in needy(folder).items():
        for d, k in s if f in got else ():
            low, high = edge(same_but_fleet(got[f], d, k))
            keep[f] |= {(dataclasses.replace(d, R=r), k) for r in range(low + 1, high or 0)}
    dump("need3", keep, out)


def fleets(folder: Path) -> dict[A.Farm, dict[Key, tuple[int, int | None, str]]]:
    """必要台数: (足りなかった最大, 足りる最小, 言い方)。すぐ下が足りないと分かった時だけ「決まった」。"""
    got = fields(folder, NEED, STAGES["need"], False)
    out: dict = defaultdict(dict)
    for f, s in needy(folder).items():
        for d, k in s:
            sat = same_but_fleet(got[f], d, k) if f in got else {}
            low, high = edge(sat)
            say = "幅" if high and high > low + 1 else "決まった" if high else "上限でも足りない" if low == most(d.N, d.way, k > A.KAPPA) else "未決"
            out[f][(d, k)] = (low, high, say)
    return out


def dump_carts(stage: str, keep: list, out: str) -> None:
    rows = [{"farm": dataclasses.asdict(f), "design": dataclasses.asdict(d), "kappa": k, "speed": v, "reps": STAGES[stage]} for f, d, k, v in sorted(keep, key=str)]
    Path(out).write_text(json.dumps({"stage": stage, "designs": rows}, ensure_ascii=False))
    logging.info("%s 設計 %d 本 %d", stage, len(rows), len(rows) * len(STAGES[stage]))


def make_cart0(folder: Path, out: str, *_) -> None:
    dump_carts("cart0", [(f, d, v.kappa, s) for _, f, d, v in A.table("compare") if d.way in A.CARTS for s in FAST], out)


def make_cart(folder: Path, out: str, *_) -> None:
    keep = set()
    for s in FAST:
        by: dict = defaultdict(dict)
        for r in P.read(folder, ("cart0",)):
            if r["ok"] and r["speed"] == s:
                w = P.of_record(r)
                by[w.farm][(w.design, w.kappa)] = [w]
        for f, g in by.items():
            x = Field(f, g, True)
            keep |= {(f, *k, s) for q in P.points("cart", MAIN) for _, k in x.cheap("cart", x.pool("cart", None), MAIN, P.CENTER, q, top=3)}
    dump_carts("cart", list(keep), out)


T_975 = {4: 3.4954, 9: 2.6850}                                # t 分布の上側 1.25% 点（自由度 4 と 9）。区間は 97.5%


def make_more(folder: Path, out: str, *_) -> None:
    """選定の 2 回で決めた「最安の段階の最安」と「ほかの段階の最安」の差が、評価の 5 回で 0 をまたぐ組を、もう 5 回。"""
    last = fields(folder, (*NEED, "final"), STAGES["final"], False)
    keep: dict = defaultdict(set)
    n = tie = 0
    for f, x in chosen(folder).items():
        for yen, area in SCENES:
            best = sorted((c, str(k), kind, k) for kind in P.KINDS for c, k in x.cheap(kind, x.pool(kind, None), MAIN, P.CENTER, P.price_of(kind, yen, f, area)))
            rest = [b for b in best if P.STAGE[b[2]] != P.STAGE[best[0][2]]]
            if not rest or f not in last or not {best[0][3], rest[0][3]} <= set(last[f].got):
                continue
            n += 1
            money = [np.array([np.dot(P.cost(kind, r, MAIN), (1.0, P.price_of(kind, yen, f, area))) for r in sorted(last[f].got[k], key=lambda r: r.rep)]) for _, _, kind, k in (best[0], rest[0])]
            d = money[1] / money[0].mean() - money[0] / money[0].mean()
            if abs(d.mean()) <= T_975[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d)):
                tie += 1
                keep[f] |= {best[0][3], rest[0][3]}
    logging.info("比べた組 %d、差が決まらない組 %d", n, tie)
    dump("more", keep, out)


# ===== 順 5・6 =====
def stages(x: Field, keys: list[Key] | None = None, top: int = 1) -> dict[str, list[tuple[float, Key]]]:
    """段階 → 中心の線を守る安い順の（費用, 設計）top 個。ロボットは代表の値段、運搬車と手押しの台は自分の値段、年 5 ha。"""
    out: dict = defaultdict(list)
    for kind in P.KINDS:
        pool = [k for k in x.pool(kind, None) if keys is None or k in keys]
        out[P.STAGE[kind]] += x.cheap(kind, pool, MAIN, P.CENTER, P.price_of(kind, P.PRICE, x.farm, AREA), top=2 * top)
    for s, got in out.items():
        first: dict = {}
        for c, k in sorted(got, key=lambda g: (g[0], str(g[1]))):
            first.setdefault(k, c)                             # 同じ動きの設計（遠隔と hand）は、安い方の 1 つ
        out[s] = [(c, k) for k, c in first.items()][:top]
    return {s: v for s, v in out.items() if v}


def finished(folder: Path) -> dict:
    """評価と同じ世界で済んだ回。"""
    done: dict = defaultdict(set)
    for r in P.read(folder, (*NEED, "final")):
        if r["ok"]:
            w = P.of_record(r)
            done[(w.farm, w.design, w.kappa)].add(w.rep)
    return done


def dump_var(stage: str, keep: set, folder: Path, out: str) -> None:
    """keep は（圃場, 設計, 積載, 変える値の並び）。変える値が無い物は基準で、評価で済んだ回を除く。"""
    done = finished(folder)
    rows = [{"farm": dataclasses.asdict(f), "design": dataclasses.asdict(d), "kappa": k, "var": dict(v), "reps": reps} for f, d, k, v in sorted(keep, key=str)
            for reps in ([r for r in STAGES[stage] if v or r not in done.get((f, d, k), ())],) if reps]
    Path(out).write_text(json.dumps({"stage": stage, "designs": rows}, ensure_ascii=False))
    logging.info("%s 圃場 %d 設計 × 値 %d 本 %d", stage, len({str(r["farm"]) for r in rows}), len(rows), sum(len(r["reps"]) for r in rows))


def make_crew(folder: Path, out: str, *_) -> None:
    keep: set = set()
    got = chosen(folder)
    for tr, _ in A.TWO:
        gap = []
        for f, x in got.items():
            low = sorted(v[0][0] for v in stages(x).values()) if f.training == tr else []
            if len(low) > 1:
                gap.append((low[1] / low[0] - 1.0, str(f), f))
        gap.sort()
        rest = gap[6:]
        mid = max(0, min(len(gap) // 2 - 9, len(rest) - 6))    # 全体の真ん中の 6 つ（はじめの 6 つを除いた並びでの始まり）
        for _, _, f in gap[:6] + rest[mid:mid + 6]:
            for best in stages(got[f], top=2).values():
                for _, (d, k) in best:
                    keep.add((f, d, k, ()))
                    keep |= {(dataclasses.replace(f, rate=round(f.rate * m, 6)), d, k, tuple(v.items())) for m, v in VALUES}
    dump_var("crew", keep, folder, out)


def can_place(f: A.Farm, d: A.Design, case: str) -> bool:
    """混雑ありで、その場面を回せる設計か。横断用の通路は混雑ありの世界に無い。通れない所は、手押しと運搬車とは一緒に使えない。"""
    return "aisle" not in case and not ("block" in case and (d.way == "handcart" or d.way in A.CARTS)) and K.can_jam(f, d)


def make_place(folder: Path, out: str, *_) -> None:
    by: dict = defaultdict(lambda: defaultdict(dict))
    for r in P.read(folder, ("system",)):
        if r["ok"] and r["u"] == A.U:
            w = P.of_record(r)
            by[(w.farm, r["case"])][(w.design, w.kappa)][w.rep] = w
    x = {fc: Field(fc[0], {k: [v[i] for i in range(3)] for k, v in g.items() if len(v) == 3}, True) for fc, g in by.items()}
    keep: set = set()
    n = turn = 0
    for f in sorted({f for f, _ in x}, key=str):
        for case in PLACES:
            if (f, case) not in x or (f, "base") not in x:
                continue
            both = set(x[f, case].got) & set(x[f, "base"].got)
            now, was = stages(x[f, case], both), stages(x[f, "base"], both)
            n += 1
            first = [min(s, key=lambda k: s[k][0][0]) if s else None for s in (now, was)]
            if first[0] == first[1]:
                continue
            turn += 1
            for s in (now, was):
                for ((_, (d, k)),) in s.values():
                    if can_place(f, d, case):
                        keep |= {(f, d, k, ()), (f, d, k, (("case", case),))}
    logging.info("場面 %d、最安の段階が違った場面 %d", n, turn)
    dump_var("place", keep, folder, out)


MAKE = {"size": make_size, "select": make_select, "select_size": make_select_size, "fill0": make_fill0, "fill": make_fill, "need": make_need, "need2": make_need2, "need3": make_need3, "final": make_final, "more": make_more, "cart0": make_cart0, "cart": make_cart, "crew": make_crew, "place": make_place}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1]
    if mode == "make":
        MAKE[sys.argv[2]](Path(sys.argv[3]), *sys.argv[4:])
        return
    plan = json.loads(Path(sys.argv[2]).read_text())
    if mode == "count":
        t = trials(plan)
        logging.info("%s 本 %d 見込み %.0f h（式の値）かたまり %d", plan["stage"], len(t), sum(A.cost_s(*x[1:]) for x in t) / 3600.0, len(order(plan)))
    elif mode == "run":
        me, groups = map(int, sys.argv[4:6])
        A.go(int(sys.argv[3]), order(plan)[me::groups])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
