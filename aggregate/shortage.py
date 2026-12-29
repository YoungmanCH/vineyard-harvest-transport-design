"""人が足りない時に、期間内に終えられるか（計画書 3.10）。compare（混雑なし・1 回）。tree8 で動かす。usage: shortage.py <compare の jsonl>  → tab_shortage.csv"""
import sys, json, math; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
Q = Path(__file__).resolve().parent; sys.path[:0] = [str(Q), str(Q.parent), "."]; OUT = Q / "out"; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, pick6 as P
KEY = ["W", "H", "training", "spacing", "yield_x", "rate"]; FORM = {"self1": "self", "self2": "self", "handcart": "handcart", "cart_wait": "cart", "cart_near": "cart", "mech": "auto", "follow_f2": "auto"}


def part(job):
    path, i, n = job; best = {}
    for j, l in enumerate(open(path)):
        if j % n != i: continue
        r = json.loads(l)
        if r["exp"] != "compare" or not r["ok"] or r["way"] not in FORM or r["body"]: continue
        w = P.of_record(r)
        if w.wait_h > 4: continue
        form = FORM[r["way"]]; k = (tuple(r[x] for x in KEY), form, P.people(P.kinds(r["way"])[0], w.design, False), r["R"] if form == "auto" else 0, w.crates); best[k] = min(best.get(k, 1e9), P.fair_hours(w))
    return best


def main():
    B = {}
    with ProcessPoolExecutor(5) as ex:
        for b in ex.map(part, [(sys.argv[1], i, 5) for i in range(5)]):
            for k, v in b.items(): B[k] = min(B.get(k, 1e9), v)
    H, A, kg = {}, {}, {}                                          # 圃場 → 形 → 全員の人数 → 時間、圃場 → 人数 → 台数 → 時間
    for (f, form, n, R, c), h in B.items():
        m = H.setdefault(f, {}).setdefault(form, {}); m[n] = min(m.get(n, 1e9), h)
        if form == "auto": A.setdefault(f, {}).setdefault(n, {})[R] = min(A.get(f, {}).get(n, {}).get(R, 1e9), h)
    rows, one = [], []
    for f, m in H.items():
        for rival in ("self", "handcart"):
            for form in ("auto", "cart", *(("handcart",) if rival == "self" else ())):
                if form not in m: continue
                x = sorted(m[form]); y = np.minimum.accumulate([m[form][n] for n in x]); lx, ly = np.log(x), np.log(y)
                for n, T in m[rival].items():
                    if n >= 2: need = x[0] if T >= y[0] else math.exp(np.interp(-math.log(T), -ly, lx)) if T >= y[-1] else np.nan; rows.append(dict(zip(KEY, f), rival=rival, form=form, P=n, T=T, need=need, cover=1 - need / n))
                    if n >= 2 and n - 1 in m[rival] and n - 1 in m[form]:
                        ok = m[form][n - 1] <= T; d = dict(zip(KEY, f), rival=rival, form=form, P=n, T=T, ok=ok, left=1 - T / m[rival][n - 1], ha=f[0] * f[1] / 1e4)
                        if form == "auto" and ok: R = min(R for R, h in A[f][n - 1].items() if h <= T); d.update(R=R, fee100=d["left"] * QTY(f) * 100 / (R * T))
                        one.append(d)
    d, o = pd.DataFrame(rows), pd.DataFrame(one); d.to_pickle(sys.argv[2] + "_cover.pkl"); o.to_pickle(sys.argv[2] + "_one.pkl"); print("圃場", len(H))
    q = lambda s: s.quantile([.1, .25, .5, .75, .9]).round(3).tolist(); print("補える不足の割合 [10,25,50,75,90%]"); [print(k, len(g), "出ない", int(g.need.isna().sum()), q(g.cover.dropna())) for k, g in d.groupby(["rival", "form"])]
    a = d[d.form == "auto"].assign(ha=lambda z: z.W * z.H / 1e4); [print(c, a.pivot_table(index=c, columns="rival", values="cover", aggfunc="median").round(3).T.to_string()) for c in ("H", "W", "rate", "training", "yield_x", "P")]
    print("1 人足りない時に、同じ時間に終えられる圃場の割合"); print(o.groupby(["rival", "form", "P"]).ok.agg(["mean", "sum", "size"]).round(3).to_string())
    print("摘み残す割合（人力）と、手取り 100 円/kg 当たりに払える料金 [円/台・h]"); print(o[(o.form == "auto")].groupby(["rival", "P"]).agg(残り=("left", "median"), 圃場=("fee100", "count"), p25=("fee100", lambda s: s.quantile(.25)), 中央=("fee100", "median"), p75=("fee100", lambda s: s.quantile(.75)), 台数=("R", "median")).round(2).to_string())
    print("来られる人数 × 期間ごとの、終えられる圃場"); t = pd.DataFrame([dict(P=n, T=T, **{s: sum(min([h for k, h in m.get(s, {}).items() if k <= n], default=1e9) <= T for m in H.values()) for s in ("self", "handcart", "cart", "auto")}) for T in (80, 40, 20) for n in (2, 3, 4, 5, 6, 8, 10)]); print(t.to_string())
    out = o.groupby(["rival", "form", "P"]).agg(fields=("ok", "size"), covered=("ok", "sum"), left_unpicked=("left", "median"), fee_per_100yen_kg=("fee100", "median")).reset_index().round(3); OUT.mkdir(exist_ok=True); out.to_csv(OUT / "tab_shortage.csv", index=False); t.to_csv(OUT / "tab_crew_window.csv", index=False)


def QTY(f):
    """区画の収穫量 [kg]"""
    return (1.3 if f[2] == "vsp" else 1.6) * f[4] * f[0] * f[1]


if __name__ == "__main__": main()
