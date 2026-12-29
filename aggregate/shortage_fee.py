"""人を雇えない時に、1 台 1 時間に払える料金（計画書 3.10 の (4)）。葡萄 1 kg の手取り 100 円当たり。tree8 で動かす。usage: shortage_fee.py <compare の jsonl>"""
import sys; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
Q = Path(__file__).resolve().parent; sys.path[:0] = [str(Q), str(Q.parent), "."]; sys.dont_write_bytecode = True
import pandas as pd; from shortage import part, KEY, QTY


def main():
    B = {}
    with ProcessPoolExecutor(5) as ex:
        for b in ex.map(part, [(sys.argv[1], i, 5) for i in range(5)]):
            for k, v in b.items(): B[k] = min(B.get(k, 1e9), v)
    hand, auto = {}, {}
    for (f, form, n, R, c), h in B.items():
        if form in ("self", "handcart"): hand[f, form, n] = min(hand.get((f, form, n), 1e9), h)
        if form == "auto": auto[f, n, R] = min(auto.get((f, n, R), 1e9), h)
    d = pd.DataFrame([dict(zip(KEY, f), rival=r, N=n, R=R, more=QTY(f) * (1 / h - 1 / hand[f, r, n]) / R, gain=hand[f, r, n] / h - 1) for (f, n, R), h in auto.items() for r in ("self", "handcart") if (f, r, n) in hand])
    d["fee100"] = d.more * 100; d["per"] = (d.N / d.R).round(1); d.to_pickle(sys.argv[2]); q = lambda s: s.quantile([.25, .5, .75]).round(0).tolist()
    best = d.sort_values("fee100").groupby([*KEY, "rival", "N"]).tail(1); most = d.sort_values("gain").groupby([*KEY, "rival", "N"]).tail(1)
    for name, x in (("1 台当たりが最大の台数", best), ("最も早く終わる台数", most)):
        print(name); print(x.groupby("rival").agg(場面=("R", "size"), 中央=("fee100", "median"), q=("fee100", q), 摘む量の増え=("gain", "median"), 負=("fee100", lambda s: (s <= 0).mean())).round(3).to_string())
        print(x[x.N.isin([2, 4, 6, 8, 10, 20])].pivot_table(index="N", columns="rival", values=["fee100", "R", "gain"], aggfunc="median").round(2).to_string()); print(x.pivot_table(index="rate", columns="rival", values="fee100", aggfunc="median").round(0).to_string())
    print("人 ÷ 台ごと"); print(d[d.per.isin([1, 2, 3, 4, 5, 6])].pivot_table(index="per", columns="rival", values=["fee100", "gain"], aggfunc="median").round(2).to_string())


if __name__ == "__main__": main()
