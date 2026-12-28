"""実験 6 の候補を選ぶ計算（計画書 22-final の 3.10）。シミュレーションは回さない。

1 本の記録（または見込み）から、費用と「線を守ったか」を計算し、圃場・運び方の 7 種類・積載・費用の形・線ごとに、上位 K の設計を残す。
check で始まる表の記録は、読もうとすると止まる（式を固定するまで開かない決まり）。
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

import run_final_a as A
from src.sim_rt.runner import _lognormal_rates

KINDS = ("self", "handcart", "cart", "remote", "follow", "hand", "mech")          # 値段の違う 7 種類
STAGE = {"self": "人力", "handcart": "人力", "cart": "機械化", "remote": "機械化", "follow": "自動化", "hand": "自動化", "mech": "自動化"}
PRICES = (76e4, 150e4, 250e4, 600e4)                                              # ロボット 1 台の本体価格 [円]
AREAS = (1.0, 5.0, 20.0)                                                          # 年の収穫面積 [ha]
SHARE = (5e4, 15e4, 40e4, 100e4, 250e4, 600e4)                                    # 候補を残す点: ロボットの本体価格 ÷ 枚数 [円]
CART_SHARE = (5e4, 20e4, 76e4, 110e4)                                             # 同じく運搬車。110 万円は、76 万円を 4 年で割った場合に当たる
PRICE = 250e4                                                                     # 代表の数字に使う値段
CART_YEN, HANDCART_YEN, WAGE = 76e4, 10e4, 1177.0                                 # 運転する運搬車・手押しの台 [円]、賃金 [円/h]
RATIOS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)                                         # 「借りる」: 機械 1 台の 1 時間の費用 ÷ 賃金
LINES = ((80.0, 4.0), (40.0, 4.0), (20.0, 4.0), (10.0, 4.0), (80.0, 2.0), (80.0, 6.0))   # 期限 [h]・箱が待つ時間 [h]
CENTER = LINES[0]
CAPS = (math.inf, 8, 4)                                                           # 来られる人の上限（摘む・運転する・操作する人の計）
HAND_H = A.HAND_S / 3600.0


def year_h(yen: float, life: float = 7.0) -> float:
    """1 台の年の費用 ÷ 賃金 [h]: 使える年数で割った分と、修理・車庫・税と保険の 10%（計画 3.10「値段と年の費用」）。"""
    return yen * (1.0 / life + 0.10) / WAGE


@dataclasses.dataclass(frozen=True)
class Row:
    """費用の計算に要る値だけ。1 本（1 回）につき 1 つ。"""
    farm: A.Farm
    design: A.Design
    kappa: int
    body: str
    rep: int
    hours: float          # 完了時間 [h]
    crates: int           # 箱の数
    wait_h: float         # 箱が拠点に着くまでの最大の時間 [h]（3.10 のそろえ方）
    guess: bool           # wait_h が見積もりか
    call_s: float         # ロボットに頼んだ箱（載せた箱と、待ってから自分で運んだ箱）の平均の待ち [s]。1 つも頼まなければ ∞（必要台数に使う）
    by_robot: int         # ロボットに載せた箱の数（人が自分で運んだ箱を除く）


def kinds(way: str) -> tuple[str, ...]:
    """記録の運び方 → 7 種類。自律 hand は、操作者の費用を足して遠隔としても使う。"""
    if way.startswith("self"):
        return ("self",)
    if way in A.CARTS:
        return ("cart",)
    if way.startswith("follow"):
        return ("follow",)
    return ("hand", "remote") if way == "hand" else (way,)


@lru_cache(maxsize=None)
def speeds(farm: A.Farm, rep: int, n: int, u: float = A.U) -> tuple[float, float]:
    """この圃場・この回の n 人の、摘む速さの引き（平均を 1 とした、平均と最小）。"""
    got = _lognormal_rates(n, 1.0, u, A.seed_of(farm, A.Var("compare", rep=rep)))
    return sum(got) / n, min(got)


def road_h(f: A.Farm, d: A.Design, speed: float) -> float:
    """拠点までのいちばん長い道の時間 [h]。移す形は、0.5 ha の受け持ちの中。"""
    far = f.W + f.H if d.depot == "corner" else 50.0 + f.H
    return far / speed / 3600.0


def waiting(f: A.Farm, d: A.Design, kappa: int, rep: int, hours: float, crates: int, by_robot: int, dwell_h: float, depot_h: float, max_wait_h: float) -> tuple[float, bool]:
    """箱が拠点に着くまでの最大の時間 [h] と、見積もりか（3.10「箱が待つ時間のそろえ方」）。"""
    mean, low = speeds(f, rep, d.N)
    one = hours * d.N / max(crates, 1) * mean / low                               # いちばん遅い人が 1 箱を満たす時間
    walk, run = road_h(f, d, 0.79), road_h(f, d, A.SPEED)
    if d.way in A.CARTS or d.way == "mech":
        return dwell_h, False
    if d.way == "self1":
        return walk, True
    if d.way == "self2":
        return walk + one, True
    if d.way == "handcart":
        return (A.load({"kg10": 5, "kg20": 4}[d.crate], A.Var("compare")) - 1) * one + depot_h + walk, True
    if d.way.startswith("follow"):
        guess = (kappa - 1) * one + depot_h + run
        return (max(guess, dwell_h), guess >= dwell_h) if d.way == "follow_f2" else (guess, True)
    two = one if d.crate == "kg10" else 0.0                                       # 10 kg の hand は、人が 2 箱を持つ
    ride = (kappa - 1) * hours * d.R / by_robot + max_wait_h + run + two if by_robot else 0.0
    return max(ride, walk + two if by_robot < crates else 0.0), True               # 自分で運んだ箱は、歩く道の時間


def of_record(r: dict) -> Row:
    f, d = (c(**{x.name: r[x.name] for x in dataclasses.fields(c)}) for c in (A.Farm, A.Design))
    hours = r["makespan_s"] / 3600.0
    crates = r["total_crates"]
    depot = r["depot_wait_s"] / max(r["n_depot_waits"], 1) / 3600.0
    by_robot = crates - r["n_self"]
    asked = by_robot + r["n_self_waited"]
    call = (r["wait_robot_s"] + r["wait_self_s"]) / asked if asked else math.inf
    w, g = waiting(f, d, r["kappa"], r["rep"], hours, crates, by_robot, r["dwell_max_s"] / 3600.0, depot, r["max_wait_s"] / 3600.0)
    return Row(f, d, r["kappa"], r["body"], r["rep"], hours, crates, w, g, call, by_robot)


def read(folder: Path, exps: tuple[str, ...]) -> list[dict]:
    """記録を読む。同じ番号が 2 回出たら止まる。ok でない本は除いて数を返す側で伝える。"""
    if any(e.startswith("check") for e in exps):
        raise SystemExit("check で始まる表は、式を固定するまで開かない")
    seen, out = set(), []
    for e in exps:
        for p in sorted(folder.glob(f"{e}_[0-9]*.jsonl")):
            for line in p.open():
                r = json.loads(line)
                if r["exp"] != e:
                    continue
                if (e, r["i"]) in seen:
                    raise SystemExit(f"同じ番号が 2 回: {e} {r['i']}")
                seen.add((e, r["i"]))
                out.append(r)
    return out


def people(kind: str, d: A.Design, stay: bool) -> int:
    """来てもらう人の数: 摘む人 + 運転・操作する人 + 常駐の荷降ろしの人。"""
    more = 1 if kind == "cart" else d.R if kind == "remote" else 0
    return d.N + more + (1 if stay and unloader(kind, d) else 0)


def unloader(kind: str, d: A.Design) -> bool:
    """拠点で荷降ろしだけをする人が要るか（自律の hand と追従 F1）。"""
    return kind in ("hand",) or d.way == "follow_f1"


@dataclasses.dataclass(frozen=True)
class Mode:
    """費用の形: 買う・借りる、荷降ろしの人が常駐か。"""
    buy: bool = True
    stay: bool = False


MODES = (Mode(), Mode(buy=False), Mode(stay=True))                                  # 初めが、本文の数字に使う形


def points(kind: str, mode: Mode) -> tuple[float, ...]:
    """値段の点を、cost の b に掛ける数にした物。「買う」は 1 台の年の費用 ÷ 枚数 [賃金の時間]、「借りる」は比。自分で運ぶ形は 0 だけ。"""
    if kind == "self" or (kind == "handcart" and not mode.buy):
        return (0.0,)
    if not mode.buy:
        return RATIOS
    return tuple(map(year_h, {"handcart": (0.0, HANDCART_YEN), "cart": CART_SHARE}.get(kind, SHARE)))


def price_of(kind: str, yen: float, farm: A.Farm, area: float) -> float:
    """段階どうしを比べる時に b に掛ける数: ロボットは yen 円、運搬車と手押しの台はいつも自分の値段（7 年）。年の収穫面積 area [ha] の枚数で割る。"""
    own = {"self": 0.0, "handcart": HANDCART_YEN, "cart": CART_YEN}.get(kind, yen)
    return year_h(own) / max(1.0, area * 1e4 / (farm.W * farm.H))


def cost(kind: str, row: Row, mode: Mode, hours: np.ndarray | float | None = None) -> tuple[float, float]:
    """費用 = a + b × 値段（points・price_of の数。賃金を 1 と置く）。(a, b) を返す。"""
    d, t = row.design, row.hours if hours is None else hours
    a = people(kind, d, mode.stay) * t
    if unloader(kind, d) and not mode.stay:
        a += row.by_robot * HAND_H
    own = d.N if kind == "handcart" else 0 if kind == "self" else d.R              # 買った物の数
    return a, own * (1.0 if mode.buy else t)


def fair_hours(row: Row) -> float:
    """順位に使う完了時間。8 人以下は、引いた速さの平均で割り戻す（計画 3.10「順位の付け方」）。"""
    return row.hours * speeds(row.farm, row.rep, row.design.N)[0] if row.design.N <= 8 else row.hours


def envelope(a: np.ndarray, b: np.ndarray, lo: float, hi: float) -> set[int]:
    """a + b × 値段 が、lo〜hi のどこかで最小になる物の番号（下側の包絡線）。"""
    out, x = set(), lo
    i = int(np.lexsort((b, a + b * x))[0])
    while True:
        out.add(i)
        less = b < b[i] - 1e-12
        if not less.any():
            return out
        cross = np.full(len(a), math.inf)
        cross[less] = (a[less] - a[i]) / (b[i] - b[less])
        cross[less] = np.maximum(cross[less], x)
        x = float(cross.min())
        if x >= hi:
            return out
        same = np.flatnonzero(cross <= x + 1e-12)
        i = int(same[np.argmin(b[same])])


def span(kind: str, mode: Mode) -> tuple[float, float]:
    """点の間で最安になる設計を探す範囲。「買う」のロボットと運搬車は、枚数で割って 1 万円から。"""
    q = points(kind, mode)
    return (year_h(1e4) if mode.buy and kind not in ("self", "handcart") else q[0]), q[-1]


SLACK = ((0.0, 0.0), (0.06, 0.1), (0.1, 0.35), (0.2, 1.0))      # 候補を残す時の線の余裕: 完了の期限と、箱が待つ時間（3.10）


def shortlist(rows: list[Row], k: int, modes: tuple[Mode, ...], factor=None, lines=LINES, caps=CAPS) -> dict[A.Farm, set[tuple[A.Design, int]]]:
    """圃場ごとに残す（設計, 積載）。factor(row) は、混雑の見込みの倍率（無ければ 1）。"""
    by: dict = defaultdict(list)
    for r in rows:
        for kind in kinds(r.design.way):
            by[(r.farm, kind, r.kappa > A.KAPPA)].append(r)            # 積載は、2 箱と約 100 kg の 2 つに分ける
    out: dict = defaultdict(set)
    for (farm, kind, _), group in by.items():
        x = np.array([(factor(r) if factor else 1.0) for r in group])
        real = np.array([r.hours for r in group]) * x
        fair = np.array([fair_hours(r) for r in group]) * x
        wait = np.array([r.wait_h for r in group])
        name = [(r.design, r.kappa) for r in group]
        for mode in modes:
            ab = np.array([cost(kind, r, mode, t) for r, t in zip(group, fair)])
            crew = np.array([people(kind, r.design, mode.stay) for r in group])
            pick = np.array([r.design.N for r in group])
            main = mode == MODES[0]
            for due, hold in lines:
                limits = [(crew, cap) for cap in caps if cap == math.inf or (main and hold == CENTER[1])]
                ways = limits + [(pick, cap) for _, cap in limits if cap < math.inf]                # 上限は、全部の人を数えた形と、摘む人だけの形
                for (who, cap), (late, long) in product(ways, SLACK):                               # 線のままと、余裕の 3 段
                    ok = np.flatnonzero((real <= due * (1 + late)) & (wait <= hold * (1 + long)) & (who <= cap))
                    if not len(ok):
                        continue
                    a, b = ab[ok, 0], ab[ok, 1]
                    keep: set[int] = {int(np.argmin(real[ok]))}                   # いちばん早い設計も 1 つ
                    top = k if cap == CAPS[0] else 1                              # 人数の上限つきは、最安だけ
                    for q in points(kind, mode):
                        keep |= set(np.argsort(a + b * q, kind="stable")[:top].tolist())
                    keep |= envelope(a, b, *span(kind, mode))
                    out[farm] |= {name[ok[i]] for i in keep}
    return out
