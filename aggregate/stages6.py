"""実験 6 の集計: 段階の地図・許容導入価格・必要台数・差の区間。決まりは計画書 3.10。tree8 の中で動かす。
usage: stages6.py <記録のフォルダ> <出力 pkl> [--try]      --try は、評価の代わりに選定の 2 回を使う（台本の確かめだけ。値は論文に使わない）
 選ぶのは回 1・2、費用を測るのは回 3〜7。評価で 1 回でも線を外れた設計は差し替えず、その圃場の答えは「未決」とする。"""
import sys, dataclasses, logging, math, pickle
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "."); sys.dont_write_bytecode = True
import numpy as np, pandas as pd
import run_final_b as B
P, A = B.P, B.A
NEW = Path("../f35/in")                                                        # 運搬車の直し（15 の F34）の後の記録。畝間 2.3 m 未満の垣根の cart_near は、こちらだけを使う
near = lambda r: r["way"] == "cart_near" and r["training"] == "vsp" and r["spacing"] < 2.3
_read = P.read


def read(folder, exps):
    new = _read(NEW, exps); assert all(near(r) for r in new)
    return [r for r in _read(folder, exps) if not near(r)] + new


P.read = read
TRY = "--try" in sys.argv
KEEP = [l for l in P.LINES if l[0] > 10]                                       # 期限 10 時間は、計画の減らす順 ② で候補を別に残していない
T975 = {4: 3.4954, 9: 2.6850, 1: 25.452}                                       # 97.5% 区間の t（自由度 4・9。1 は --try 用）
SPLIT = {"全部": lambda k, kind: True, "ロボットは 5 箱以上": lambda k, kind: P.STAGE[kind] != "自動化" and kind != "remote" or k[1] >= 5}


def one(f, x, ev, area, yen, line, only, cap=math.inf, pick=False):
    """1 つの圃場・場面: 種類 → （選んだ設計, 評価の費用の並び, 全部の回で線を守ったか）。"""
    out = {}
    for kind in P.KINDS:
        q = P.price_of(kind, yen, f, area); pool = [k for k in x.pool(kind, None) if only(k, kind)]
        c = x.cheap(kind, pool, B.MAIN, line, q, cap, pick=pick)
        if not c: continue
        k = c[0][1]; rows = ev.get(k)
        if rows is None: out[kind] = (k, None, None); continue
        out[kind] = (k, np.array([np.dot(P.cost(kind, r, B.MAIN), (1.0, q)) for r in rows]), all(r.hours <= line[0] and r.wait_h <= line[1] for r in rows))
    return out


def main():
    logging.basicConfig(level=logging.WARNING); src = Path(sys.argv[1])
    sel = B.chosen(src); more = B.fields(src, ("fill",), (1, 2), True); need = B.fleets(src)
    ev = sel if TRY else B.fields(src, (*B.NEED, "final"), B.STAGES["final"], False)
    pool = {}
    for f, x in sel.items():                                                    # 間の人数の設計も、選ぶ範囲に入れる
        got = dict(x.got); got.update(more[f].got if f in more else {}); pool[f] = B.Field(f, got, True)
    E = {f: ({**ev[f].got, **(more[f].got if TRY and f in more else {})} if f in ev else {}) for f in sel}
    rows, price = [], []
    for f, x in pool.items():
        base = dict(W=f.W, H=f.H, 仕立て=f.training, 畝間=f.spacing, 反収=f.yield_x, 速度=f.rate, 順=B.rank(f))
        for name, only in SPLIT.items():
            for area in P.AREAS:
                for line in KEEP:
                    for yen in P.PRICES:
                        r = one(f, x, E[f], area, yen, line, only); lack = [k for k, v in r.items() if v[1] is None]; ok = {k: v for k, v in r.items() if v[1] is not None}
                        d = dict(base, 積載=name, 面積=area, 期限=line[0], 待ち=line[1], 円=yen, 評価なし=len(lack))
                        if not ok: rows.append(dict(d, 段階="守れない" if not r else "評価なし")); continue
                        by = sorted(ok, key=lambda k: ok[k][1].mean()); w = by[0]; st = P.STAGE[w]; other = [k for k in by if P.STAGE[k] != st]
                        d.update(種類=w, 設計=ok[w][0], 費用=ok[w][1].mean(), 段階=st if ok[w][2] else "未決", 元の段階=st)
                        for s in ("人力", "機械化", "自動化"):
                            c = [ok[k][1].mean() for k in by if P.STAGE[k] == s and ok[k][2]]; d["費用_" + s] = min(c) if c else np.nan
                        if other:
                            g = ok[other[0]][1] - ok[w][1]; n = len(g); d.update(差=g.mean() / ok[w][1].mean(), 決まる=abs(g.mean()) > T975.get(n - 1, 3) * g.std(ddof=1) / math.sqrt(n))
                        rows.append(d)
            # 許容導入価格: 人力と運転する運搬車の最安（評価の費用）から、その機械のほかの費用を引いて逆に解く
            for area in P.AREAS:
                for line in KEEP:
                    r = one(f, x, E[f], area, P.PRICE, line, only); b = [v[1].mean() for k, v in r.items() if k in ("self", "handcart", "cart") and v[1] is not None and v[2]]
                    ref = min(b) if b else None; m = max(1.0, area * 1e4 / (f.W * f.H))
                    for kind in ("remote", "follow", "hand", "mech"):
                        best = None; at = None
                        for k, rs in E[f].items():
                            if kind not in P.kinds(k[0].way) or not only(k, kind) or not all(z.hours <= line[0] and z.wait_h <= line[1] for z in rs): continue
                            ab = np.mean([P.cost(kind, z, B.MAIN) for z in rs], axis=0); p = None if ref is None else (ref - ab[0]) / ab[1] * m * P.WAGE / (1 / 7 + .1)
                            if p is not None and (best is None or p > best[0]): best = (p, k)
                            if p is not None and any((dataclasses.replace(d0, R=n[1]), k0) == k for (d0, k0), n in need.get(f, {}).items() if n[1]) and (at is None or p > at[0]): at = (p, k)
                        price.append(dict(base, 積載=name, 面積=area, 期限=line[0], 待ち=line[1], 種類=kind, 相手=ref, 最大=best and best[0], 設計=best and best[1], 必要台数で=at and at[0], 必要台数の設計=at and at[1]))
    # 来られる人に上限がある時: 段階ごとに、線を守れる設計があるか（評価の全部の回で）と、その費用。年 5 ha・250 万円
    capped = []
    for f, x in pool.items():
        for line in [l for l in KEEP if l[1] == P.CENTER[1]]:
            for cap in P.CAPS:
                for pick in ((False,) if cap == math.inf else (False, True)):
                    r = one(f, x, E[f], B.AREA, P.PRICE, line, SPLIT["全部"], cap, pick); d = dict(W=f.W, H=f.H, 仕立て=f.training, 畝間=f.spacing, 反収=f.yield_x, 速度=f.rate, 順=B.rank(f), 期限=line[0], 上限=cap, 数え方="摘む人だけ" if pick else "全部の人")
                    for st in ("人力", "機械化", "自動化"):
                        c = [v[1].mean() for k, v in r.items() if P.STAGE[k] == st and v[1] is not None and v[2]]; d[st] = min(c) if c else np.nan
                    capped.append(d)
    fl = [dict(W=f.W, H=f.H, 仕立て=f.training, 畝間=f.spacing, 反収=f.yield_x, 速度=f.rate, 順=B.rank(f), 運び方=d.way, 箱=d.crate, 人=d.N, 拠点=d.depot, 積載=k, 足りない最大=lo, 必要=hi, 言い方=say) for f, g in need.items() for (d, k), (lo, hi, say) in g.items()]
    out = dict(段階=pd.DataFrame(rows), 価格=pd.DataFrame(price), 台数=pd.DataFrame(fl), 上限=pd.DataFrame(capped)); pickle.dump(out, open(sys.argv[2], "wb"))
    t = out["段階"]; c = t[(t.期限 == 80) & (t.待ち == 4)]
    print("圃場", len(pool), "--try（論文に使わない）" if TRY else ""); print(c.groupby(["順", "積載", "面積", "円"]).段階.value_counts(normalize=True).unstack().round(3).fillna(0).to_string())
    print("\n差が区間で決まる割合（段階が付いた圃場のうち）\n", c.groupby(["積載", "面積", "円"]).決まる.apply(lambda s: s.dropna().astype(float).mean()).unstack().round(2).to_string())
    p = out["価格"]; q = p[(p.期限 == 80) & (p.待ち == 4)]; print("\n許容導入価格の中央 [万円]（必要台数で買う時 / いちばん高い設計）")
    print((q.groupby(["積載", "面積", "種類"])[["必要台数で", "最大"]].median() / 1e4).round(0).unstack().to_string())
    z = out["上限"]; z = z.assign(人力だけで守れる=z.人力.notna(), 機械化で初めて=z.人力.isna() & z.機械化.notna() & z.自動化.isna(), 自動化で初めて=z.人力.isna() & z.機械化.isna() & z.自動化.notna(), どちらかの機械で初めて=z.人力.isna() & z.機械化.notna() & z.自動化.notna(), 守れない=z[["人力", "機械化", "自動化"]].isna().all(axis=1))
    print("\n来られる人の上限ごとの、線を守れる圃場の割合（年 5 ha・250 万円、順 0 の圃場）\n", z[z.順 == 0].groupby(["数え方", "上限", "期限"])[["人力だけで守れる", "機械化で初めて", "自動化で初めて", "どちらかの機械で初めて", "守れない"]].mean().round(3).to_string())
    print("\n必要台数の言い方\n", out["台数"].groupby(["運び方", "言い方"]).size().unstack().to_string())


if __name__ == "__main__": main()
