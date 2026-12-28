"""実験 6 で残す候補の数 K と、混雑の見込みの使い方を決める（計画書 22-final の 3.10「K の決め方」）。

候補を残す回 a（混雑なし）・残した中から選ぶ回 b（混雑あり）・損を測る回 c（混雑あり）を、別の回にする。同じ回で選んで測ると、たまたま安く出た
設計が基準になり、残し方が完全でも損が出る。回 0〜2 の並べ替えの全部（screen_move は、混雑なしが回 0 だけなので 2 通り）の平均を、損とする。
守れる設計が残ったかは、回 a = 0 で残し、混雑ありの回 1・2 の両方で見る（実験 6 の選定と同じ）。運転する運搬車は、いつも混雑ありの世界。
圃場は screen の 10 と、拠点を移す形の screen_move の 4。check で始まる表は使わない。

  python choose_k.py <結果のフォルダ> <書き出す json>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

import pick6 as P
import run_final_a as A

KS = (3, 5, 8, 12, 20)
MEAN_MAX, WORST_MAX = 0.005, 0.03               # 損の平均（運び方の種類 × 積載 × 値段の点ごと）と、最大の線
FEW = 5                                         # 確かめに使えた圃場がこれより少ない線では、K を WIDE にする
WIDE = 8
MODES = P.MODES


def can_jam(f: A.Farm, d: A.Design) -> bool:
    """混雑ありで回せる組か。手押しは、拠点を移す形と、棚の畝間 2.5 m では回せない。"""
    return not (d.way == "handcart" and (d.depot == "move" or (f.training != "vsp" and f.spacing < A.CART_MIN_M)))


def jam_key(f: A.Farm, d: A.Design, big: bool) -> tuple:
    return (f.training[:4], d.depot, d.way, d.N, d.R, big)


def factors(rows: list[P.Row], skip: A.Farm | None = None) -> dict:
    """混雑あり ÷ なし の完了時間（引いた速さで割り戻してから割る）の、圃場の平均。skip の圃場は使わない。"""
    t: dict = defaultdict(lambda: ([], []))
    for r in rows:
        if r.farm != skip and r.design.way not in A.CARTS:
            t[(r.farm, *jam_key(r.farm, r.design, r.kappa > A.KAPPA), r.design.crate)][bool(r.body)].append(r.hours * P.speeds(r.farm, r.rep, r.design.N)[0])
    got = defaultdict(list)
    for k, (free, jam) in t.items():
        if free and jam:
            got[k[1:-1]].append(np.mean(jam) / np.mean(free))
    return {k: float(np.mean(v)) for k, v in got.items()}


def use(table: dict):
    """倍率を引く関数。同じ台数が無ければ、いちばん近い人数と台数の値を使う。"""
    near: dict = defaultdict(list)
    for (tr, dep, way, n, r, big), x in table.items():
        near[(tr, dep, way, big)].append((n, r, x))

    def factor(row: P.Row) -> float:
        d, big = row.design, row.kappa > A.KAPPA
        k = jam_key(row.farm, d, big)
        if k in table:
            return table[k]
        same = near.get((k[0], k[1], k[2], big)) or near.get((k[0], "corner", k[2], big))
        return min(same, key=lambda s: (abs(s[0] - d.N) + abs(s[1] - d.R), s[0]))[2] if same else 1.0
    return factor


def pools(rows: list[P.Row]) -> list[tuple]:
    """1 つの圃場の混雑ありの記録を、運び方の 7 種類 × 積載ごとに: (種類, 約 100 kg か, 設計の並び, 回 → 設計の番号順の記録〈無ければ None〉)。"""
    by: dict = defaultdict(dict)
    for r in rows:
        if r.body or r.design.way in A.CARTS:
            by[(r.design, r.kappa)][r.rep] = r
    out = []
    for kind in P.KINDS:
        for big in (False, True):
            names = [k for k in by if kind in P.kinds(k[0].way) and (k[1] > A.KAPPA) == big]
            if names:
                out.append((kind, big, names, {c: [by[k].get(c) for k in names] for c in (0, 1, 2)}))
    return out


def inside(rows: list, line) -> np.ndarray:
    return np.array([r is not None and r.hours <= line[0] and r.wait_h <= line[1] for r in rows])


def money(kind: str, rows: list, mode: P.Mode) -> np.ndarray:
    """順位と同じく、8 人以下は引いた速さで割り戻した時間を使う（計画 3.10「順位の付け方」）。"""
    return np.array([P.cost(kind, r, mode, P.fair_hours(r)) if r else (np.inf, 0.0) for r in rows])


def losses(kind: str, big: bool, names: list, rep: dict, shorts: dict) -> dict:
    """(費用の形, 線, 値段) → 回の並べ替えごとの損。shorts は 回 a → 残した設計。"""
    out: dict = defaultdict(list)
    kept = {a: np.array([n in s for n in names]) for a, s in shorts.items()}
    for mode in P.MODES:
        ab = {c: money(kind, rep[c], mode) for c in rep}
        for line in P.LINES:
            ok = {c: inside(rep[c], line) for c in rep}
            for a, b, c in permutations((0, 1, 2)):
                keeps = ok[b] & ok[c]                                             # 線は、実験 6 と同じく、見る 2 回の両方で守る物だけ
                if a not in kept or not (keeps & kept[a]).any():
                    continue
                for q in P.points(kind, mode):
                    x, y = ab[b][:, 0] + q * ab[b][:, 1], ab[c][:, 0] + q * ab[c][:, 1]
                    full, few = (int(np.argmin(np.where(m, x, np.inf))) for m in (keeps, keeps & kept[a]))
                    out[(kind, big, str(mode), line, q)].append(float(y[few] / y[full] - 1.0))
    return out


def try_k(rows: list[P.Row], k: int, with_factor: bool) -> tuple[list[dict], int, dict]:
    """(損の並び, 守れる設計が残らない組の数, 線ごとの、確かめに使えた圃場)。"""
    out, none, seen = [], 0, defaultdict(set)
    for f in dict.fromkeys(r.farm for r in rows):
        mine = [r for r in rows if r.farm == f and can_jam(f, r.design)]
        factor = use(factors(rows, f)) if with_factor else None
        firsts = {a: [r for r in mine if r.rep == a and not r.body] for a in (0, 1, 2)}
        shorts = {a: P.shortlist(x, k, MODES, factor)[f] for a, x in firsts.items() if any(r.design.way not in A.CARTS for r in x)}
        for kind, big, names, rep in pools(mine):
            for (*key, line, q), v in losses(kind, big, names, rep, shorts).items():
                out.append({"farm": str(f), "key": key, "line": line, "price": q, "loss": float(np.mean(v)), "n": len(v)})
            kept = np.array([n in shorts[0] for n in names])
            for line in P.LINES:
                both = inside(rep[1], line) & inside(rep[2], line)
                if both.any():
                    seen[str(line)].add(f)
                    none += not (both & kept).any()
    return out, none, seen


def main() -> None:
    raw = P.read(Path(sys.argv[1]), ("screen", "screen_move"))
    bad = [r for r in raw if not r["ok"]]
    rows = [P.of_record(r) for r in raw if r["ok"]]
    print("本", len(raw), "使わない本", len(bad), "圃場", len({r.farm for r in rows}))
    table, best = [], None
    for k in KS:
        for w in (False, True):
            got, none, seen = try_k(rows, k, w)
            loss = np.array([x["loss"] for x in got])
            group = defaultdict(list)
            for x in got:
                group[f"{x['key'][0]}{' 約 100 kg' if x['key'][1] else ''} {'買う' if 'buy=True' in x['key'][2] else '借りる'} {x['price']:.3g}"].append(x["loss"])
            mean = {g: float(np.mean(v)) for g, v in group.items()}
            ok = bool(max(mean.values()) <= MEAN_MAX and loss.max() <= WORST_MAX and none == 0)
            table.append({"K": k, "倍率": w, "組": len(loss), "平均": float(loss.mean()), "種類ごとの平均の最大": max(mean.values()), "種類ごとの平均": mean, "最大": float(loss.max()), "守れる設計が残らない組": none, "合格": ok})
            print({k: v for k, v in table[-1].items() if k != "種類ごとの平均"})
        good = [t for t in table if t["K"] == k and t["合格"]]
        if good and best is None:
            best = min(good, key=lambda t: t["平均"])
    fields = {str(k): len(seen[str(k)]) for k in P.LINES}
    print("線ごとの、確かめに使えた圃場", fields)
    Path(sys.argv[2]).write_text(json.dumps({"表": table, "決定": best, "線ごとの圃場": fields, "K を大きくする線": [k for k, n in fields.items() if n < FEW]}, ensure_ascii=False, indent=1))
    print("決定:", best or f"{KS[-1]} でも足りない。回す前に伝える")


if __name__ == "__main__":
    main()
