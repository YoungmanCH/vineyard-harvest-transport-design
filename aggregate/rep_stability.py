"""実験 2 の指標が、反復によってどれだけ変わるかを、検証用の 72 圃場 × 3 回の記録で数える。
新しいシミュレーションなし。読むだけ: records/theory66/new_out/time_new_BT.csv
指標の作り方は原稿の表 tab:time・6.2.3 節に合わせる（専従の担当者なしの行だけ）:
圃場・運搬手段・人数の上限 P ごとに、N<=P で滞留 4 h 以内の設計のうち完了時間が最短の物。"""
import sys, warnings
import pandas as pd, numpy as np
warnings.simplefilter("ignore")
d = pd.read_csv(sys.argv[1])
assert d.ok.all() if d.ok.dtype == bool else True
fk = ['W', 'H', 'training', 'spacing', 'yield_x', 'rate']
d['fid'] = d[fk].astype(str).agg('|'.join, axis=1)
assert d.fid.nunique() == 72
grp = {'self1': 'self', 'self2': 'self', 'handcart': 'handcart', 'follow_f1': 'f1', 'follow_f2': 'f2',
       'hand': 'hand', 'mech': 'mech', 'cart_wait': 'cart', 'cart_near': 'cart'}
d['g'] = d.way.map(grp)
print("N の水準", sorted(d.N.unique()), " dwell の欠け", d.dwell_max_s.isna().sum())
d = d[d.dwell_max_s.fillna(0) <= 4 * 3600]
CAPS = [2, 3, 4, 5, 6]
rows = []
for P in CAPS + [8, 10]:
    s = d[d.N <= P].groupby(['fid', 'rate', 'g', 'rep']).makespan_s.min().rename('T').reset_index()
    s['P'] = P
    rows.append(s)
b = pd.concat(rows)
w = b.pivot_table(index=['fid', 'rate', 'P', 'rep'], columns='g', values='T').reset_index()
w['robot'] = w[['mech', 'f2']].min(axis=1)
print("\n== 1. 自己運搬に対する完了時間の変化（%）。圃場ごとに P=2..6 の中央値、圃場の間の中央値 ==")
c = w[w.P.isin(CAPS)].copy()
out = {}
for g in ['handcart', 'f1', 'hand', 'f2', 'mech']:
    c['ch'] = (c[g] / c['self'] - 1) * 100
    f = c.groupby(['fid', 'rep']).ch.median().unstack()
    out[g] = f
    med = f.median()
    sp = (f.max(axis=1) - f.min(axis=1))
    print(f"{g:9s} 回 0・1・2 の中央値 {med[0]:6.2f} {med[1]:6.2f} {med[2]:6.2f} | 圃場ごとの 3 回の幅（%ポイント） 中央 {sp.median():.2f} 95% {sp.quantile(.95):.2f} 最大 {sp.max():.2f} | 圃場 {f.notna().all(axis=1).sum()}")
print("\n== 2. 順位: 荷役機構つきの運搬ロボット（mech）が手押しより速い圃場（P=2..6 の中央値で） ==")
c['d'] = (c['mech'] / c['handcart'] - 1) * 100
f = c.groupby(['fid', 'rep']).d.median().unstack()
print("回ごとの「mech の方が速い」圃場", (f < 0).sum().tolist(), "／", len(f), " 3 回とも同じ向き", ((f < 0).all(axis=1) | (f >= 0).all(axis=1)).sum())
c['d'] = (c['handcart'] / c['self'] - 1) * 100
f = c.groupby(['fid', 'rep']).d.median().unstack()
print("回ごとの「手押しが自己運搬より速い」圃場", (f < 0).sum().tolist(), " 3 回とも同じ向き", ((f < 0).all(axis=1) | (f >= 0).all(axis=1)).sum())
c['d'] = (c['mech'] / c['hand'] - 1) * 100
f = c.groupby(['fid', 'rep']).d.median().unstack()
print("mech ÷ hand − 1 の圃場の間の中央値（回 0・1・2）", f.median().round(2).tolist())
print("\n== 3. 収穫速度ごとの短縮（mech。圃場の間の中央値、回 0・1・2） ==")
c['ch'] = (c['mech'] / c['self'] - 1) * 100
f = c.groupby(['fid', 'rate', 'rep']).ch.median().unstack()
print(f.groupby('rate').median().round(2))
print("\n== 4. 期限内に完了するかの判断（圃場 × P 7 水準 × 期限 20・40・80 h） ==")
for g in ['self', 'handcart', 'robot']:
    tot = flip = 0; cnt = np.zeros(3)
    for D in [20, 40, 80]:
        p = w.pivot_table(index=['fid', 'P'], columns='rep', values=g)
        p = p.reindex(pd.MultiIndex.from_product([w.fid.unique(), CAPS + [8, 10]]))
        okm = (p <= D * 3600)  # 設計が無い（NaN）は完了しない
        tot += len(okm); cnt += okm.sum().values
        flip += (okm.nunique(axis=1) > 1).sum()
    print(f"{g:9s} 通り {tot} 完了する通り（回 0・1・2） {cnt.astype(int).tolist()} 回によって判断が変わる通り {flip}（{flip/tot*100:.2f}%）")
print("\n== 5. 最も速い設計の人数（上限 P=6。3 回とも同じ人数の圃場） ==")
for g0 in ['self', 'handcart', 'mech']:
    s = d[(d.N <= 6) & (d.g == g0)]
    i = s.loc[s.groupby(['fid', 'rep']).makespan_s.idxmin()].pivot_table(index='fid', columns='rep', values='N')
    print(g0, "同じ", (i.nunique(axis=1) == 1).sum(), "／", len(i))
print("\n== 6. 1 回だけの値と 3 回の平均の差（圃場ごとの変化 %、mech） ==")
f = out['mech']; m = f.mean(axis=1)
print("回 0 と 3 回平均の差の絶対値: 中央", (f[0] - m).abs().median().round(3), "最大", (f[0] - m).abs().max().round(3))
