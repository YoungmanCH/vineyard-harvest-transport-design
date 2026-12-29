"""6 章の表 2 つの値。新しい計算はしない。usage: tabresult.py  → tab_time.csv（同じ人数での完了時間の増減）・tab_guide.csv（区画の広さごとの、段階・人数・台数・許容利用料金）"""
import sys; from pathlib import Path; O_=Path(__file__).resolve().parent/'out'; O_.mkdir(exist_ok=True); Q=O_.parent.parent/'figures_data'; sys.dont_write_bytecode=True
import pandas as pd
K=['W','H','training','spacing','yield_x','rate']; L=['0.1-0.25','0.4-0.6','0.75-1.25','1.5-3']; W=['handcart','cart','follow','hand','follow_mech','mech']
A=lambda d: pd.cut(d.W*d.H/1e4,[0,.3,.7,1.3,4],labels=L)
# (1) 全員 2〜6 人、滞留 4 h 以内。圃場ごとの人数の間の中央値 → 圃場の間の中央値
i=pd.read_csv(Q/'fig_intime.csv'); i=i[i.n.between(2,6)].copy()
for w in W: i[w]=100*(i[w]/i.self-1)
m=i.groupby(K)[W].median().reset_index(); t=pd.concat([m.groupby('rate')[W].median(),m[W].median().rename('全体').to_frame().T,m[W].quantile(.25).rename('q1').to_frame().T,m[W].quantile(.75).rename('q3').to_frame().T,m[W].count().rename('圃場').to_frame().T]).T; t.round(2).to_csv(O_/'tab_time.csv'); print(t.round(2).to_string())
print('人数ごと\n',i.groupby('n')[W].median().round(1).T.to_string())
# (2) 407 圃場、80 h・4 h、手押しの台 0 円。評価の 5 回で制約を外れた設計（undecided）は数えない
d=pd.read_csv(Q/'tab_design.csv'); d=d[(d.fee_handcart==0)&(d.state!='undecided')].copy(); d['a']=A(d); f=pd.read_csv(Q/'fig_payable.csv'); f['a']=A(f); d['auto']=d.state=='automated'; rows=[]
for a in [*L,'全体']:
    z=d if a=='全体' else d[d.a==a]; g=f if a=='全体' else f[f.a==a]; r={'区画':a}
    for fee in (50,100,200,300): x=z[z.fee_robot==fee]; r[f'自動{fee}']=f'{x.auto.sum()}/{len(x)} {100*x.auto.mean():.0f}%'
    q=g.fee_need.quantile([.25,.5,.75]); r['φ*']=f'{q[.5]:.0f}（{q[.25]:.0f}〜{q[.75]:.0f}）n{g.fee_need.count()}'
    for p in (1.5,3.5,8.5): x=z[(z.fee_robot==100)&z.auto&(z.rate==p)]; r[f'人/台 {p}']=f'{x.N.median():g}/{x.R.median():g} n{len(x)}'
    rows.append(r)
g=pd.DataFrame(rows); g.to_csv(O_/'tab_guide.csv',index=False); print(g.to_string())
x=d[d.fee_robot.isin([50,100,200,300,500])]; print('人力が最小の圃場の運搬手段',x[x.state=='manual'].groupby(['fee_robot','kind']).size().to_dict()); u=x[(x.fee_robot==100)&x.auto]; print('100 円の自動化',len(u),'1 台',int((u.R==1).sum()),'20 kg',int((u.crate=='kg20').sum()),'機構あり',u.kind.value_counts().to_dict())
print('収穫速度ごと',{(int(a),b):f'{c.auto.sum()}/{len(c)} {100*c.auto.mean():.0f}%' for (a,b),c in x.groupby(['fee_robot','rate']) if a<400})
