"""前の版の式（model/fitted.py。4 つの係数）の確かめ: 設計の選び方どうしの比べ（A〜F と、待ち行列の Q）。論文では使っていない。リポジトリの頭のフォルダで動かす。

  python archive/score.py pick <json>          C・D・Q が選ぶ設計を、記録を開かずに書き出す（圃場の条件と設計の一覧だけから）
  python archive/score.py score <記録のフォルダ> <表の名前,…>  A〜F・Q の選んだ設計を、混雑ありの 3 回の平均で比べる

check で始まる表は、固定した式の記録（FIXED）がある時だけ読める。
"""
import dataclasses, glob, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path[:0] = [str(HERE), str(HERE.parent / "model"), str(HERE.parent)]
import fitted as M, pick6 as P, run_final_a as A
FIXED = HERE / "fixed.json"; AREA = 5.0; DUE, HOLD = P.CENTER; K = 3; Z = float(os.environ.get("Z", 2)); MAIN = P.MODES[0]
STAGE = P.STAGE


def price(kind, share, farm):
    """b に掛ける数: ロボットは「本体価格 ÷ 枚数」の 6 点、運搬車と手押しの台は自分の値段を年 5 ha の枚数で割る。"""
    return P.price_of(kind, 0.0, farm, AREA) if kind in ("self", "handcart", "cart") else P.year_h(share)


def table(keys):
    """（圃場, 設計, 積載, 機体）→ 式に渡す表。"""
    r = [dict(dataclasses.asdict(f), **dataclasses.asdict(d), kappa=k, body=b, speed=A.SPEED, mech_s=A.MECH_S, walk=0.0, u=A.U) for f, d, k, b in keys]
    return M.geo(pd.DataFrame(r))


def predict(keys, kind):
    """式の値から、費用の計算に要る行を作る。"""
    d = table(keys); o = M.model(d, parts=True, kind=kind); s = M.dwell(d, o); ins = M.inside(d, o)
    return {(f, x, k): (P.Row(f, x, k, b, 0, o[0][i] / 3600, int(round(d.C[i])), s[i] / 3600, True, o[4][i], int(round(o[1][i] * d.C[i]))), bool(ins[i])) for i, (f, x, k, b) in enumerate(keys)}


def options(rows, hours, formula=False):
    """（種類, 設計, 積載）→（守るか, a, b）。rows は同じ設計の回の並び。式の値（回が 1 つだけ）では、収穫速度の個人差で完了時間がばらつく分の Z 倍を、期限に足りる余裕として見る。"""
    out = {}
    for (f, d, k), rs in rows.items():
        late = 1 + Z * A.U / math.sqrt(d.N) if formula else 1.0; ok = all(r.hours * late <= DUE and r.wait_h <= HOLD for r in rs)
        for kind in P.kinds(d.way):
            ab = [P.cost(kind, r, MAIN, hours(r)) for r in rs]; out[f, kind, d, k] = ok, float(np.mean([a for a, _ in ab])), ab[0][1]
    return out


def best(opt, f, share, test=lambda kind, d, k: True):
    c = [(a + b * price(kind, share, f), str(d), kind, d, k) for (g, kind, d, k), (ok, a, b) in opt.items() if g == f and ok and test(kind, d, k)]
    return min(c)[2:] if c else None


def load(folder, exps):
    if any(e.startswith("check") for e in exps) and not FIXED.exists(): raise SystemExit("式を固定するまで、check で始まる表は開かない")
    got = {}
    for e in exps:
        for p in sorted(glob.glob(f"{folder}/{e}_[0-9]*.jsonl")):
            for l in open(p):
                r = json.loads(l)
                if r["exp"] == e and (r["body"] or r["way"] in A.CARTS): got[e, r["i"]] = r
    bad = [k for k, r in got.items() if not r["ok"]]; print("読んだ本", len(got), "だめ", len(bad))
    return [P.of_record(r) for r in got.values() if r["ok"]]


GROUPS = {"全部": None, "追従": "follow", "人が積む": "hand", "機構が積む": "mech"}      # 選ぶ範囲: 全部の段階から、または、ロボットの 1 種類の中から


def choices(opt, preds, short, farms):
    """方法 → （圃場, 値段の点, 範囲）→ 選んだ（種類, 設計, 積載）。"""
    by = defaultdict(dict)
    for x, v in opt.items(): by[x[0]][x] = v
    out = defaultdict(dict)
    for f in farms:
        o = by[f]
        for s in P.SHARE:
            for g, only in GROUPS.items():
                inn = (lambda kind, d, k: True) if only is None else (lambda kind, d, k: kind == only)
                out["E"][f, s, g] = best(o, f, s, inn); out["F"][f, s, g] = best(o, f, s, lambda kind, d, k: inn(kind, d, k) and (d, k) in short.get(f, ()))
                for n, p in preds.items(): out[n][f, s, g] = best(p[f], f, s, inn)
                h = best(o, f, s, lambda kind, d, k: STAGE[kind] == "人力")                 # A: 人力の最安の人数と箱を変えず、機械だけを足す
                a = best(o, f, s, lambda kind, d, k: inn(kind, d, k) and (d.N, d.crate) == (h[1].N, h[1].crate) and (d.depot == h[1].depot or kind == "cart")) if h else None
                out["A"][f, s, g] = a
                if only is None: out["B"][f, s, g] = best(o, f, s, lambda kind, d, k: STAGE[kind] == STAGE[a[0]]) if a else None
    return out


def formulas(keys):
    """C・D・Q の、式だけの選択肢。Di は、適用範囲の外の設計を候補から外した物。"""
    out = {}
    for n, kind, only in (("C", "C", False), ("D", "D", False), ("Di", "D", True), ("Q", "Q", False)):
        p = predict(keys, kind); o = options({k: [r] for k, (r, ins) in p.items() if ins or not only}, lambda r: r.hours, True); g = defaultdict(dict)
        for x, v in o.items(): g[x[0]][x] = v
        out[n] = g
    return out


def score(folder, exps, need=3):
    rows = defaultdict(list)
    for r in load(folder, exps): rows[r.farm, r.design, r.kappa].append(r)
    keys = [(f, d, k, rs[0].body) for (f, d, k), rs in rows.items() if len(rs) >= need]; full = {(f, d, k): sorted(rows[f, d, k], key=lambda r: r.rep) for f, d, k, _ in keys}
    print("設計", len(keys), "回が足りない設計", len(rows) - len(keys)); opt = options(full, P.fair_hours); farms = sorted({f for f, *_ in keys}, key=str)
    short = P.shortlist([rs[0] for rs in full.values()], K, (MAIN,), lines=(P.CENTER,)); ch = choices(opt, formulas(keys), short, farms); val = {x: v for x, v in opt.items()}; out = []
    for n, c in ch.items():
        for (f, s, g), x in c.items():
            e = ch["E"][f, s, g]; co = lambda y: val[f, *y][1] + val[f, *y][2] * price(y[0], s, f)
            out.append(dict(方法=n, 範囲=g, 圃場=f"{f.training[:4]}{'x' if 'no' in f.training else ''} {f.W:g}x{f.H:g} s{f.spacing:g} y{f.yield_x:g} p{f.rate:g}", 値段=s / 1e4, 選んだ=x is not None, 破り=bool(x) and not val[f, *x][0], 損=(co(x) / co(e) - 1) if x and e else np.nan, 選び=str(x and (x[1].way, x[1].crate, x[1].N, x[1].R, x[1].depot, x[2])), 種類=x and x[0], N=x and x[1].N, R=x and x[1].R, 台数差=(x[1].R - e[1].R) if x and e else np.nan, 段階一致=bool(x and e) and STAGE[x[0]] == STAGE[e[0]], 種類E=e and e[0]))
    return pd.DataFrame(out), ch


if __name__ == "__main__":
    if sys.argv[1] == "score":
        t, _ = score(sys.argv[2], sys.argv[3].split(","), int(os.environ.get("NEED", 3))); by = ["範囲", "方法"]; g = t.groupby(by); good = t[~t.破り].groupby(by)
        print(pd.DataFrame({"数": g.size(), "無いと言った": g.選んだ.apply(lambda x: int((~x.astype(bool)).sum())), "破り": g.破り.sum(), "破りがある圃場": t[t.破り].groupby(by).圃場.nunique(), "損 平均%": 100 * good.損.mean(), "損 中央%": 100 * good.損.median(), "損 最大%": 100 * good.損.max(), "段階一致": g.段階一致.mean(), "台数差 0": g.台数差.apply(lambda x: (x == 0).mean())}).round(3).to_string())
        t.to_pickle(os.environ.get("OUT", "/dev/null")) if os.environ.get("OUT") else None
    elif sys.argv[1] == "pick":
        import run_final_extra as X
        keys = list(dict.fromkeys((f, d, v.kappa, v.body) for t in (A.check_jam(), X.check_jam_mid()) for f, d, v in t if v.body or d.way in A.CARTS)); farms = sorted({k[0] for k in keys}, key=str); fm = formulas(keys)
        out = [dict(method=n, farm=dataclasses.asdict(f), share=s, group=g, pick=(lambda x: x and dict(kind=x[0], design=dataclasses.asdict(x[1]), kappa=x[2]))(best(fm[n][f], f, s, (lambda kind, d, k: True) if only is None else (lambda kind, d, k: kind == only)))) for n in fm for f in farms for s in P.SHARE for g, only in GROUPS.items()]
        Path(sys.argv[2]).write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), coef=M.COEF, picks=out), ensure_ascii=False, indent=0)); print(len(out), "圃場", len(farms), "選べない", sum(x["pick"] is None for x in out))
