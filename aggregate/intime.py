"""集まった人数と期限に対して、どの運び方なら間に合うか。compare（373 圃場・混雑なし・1 回・滞留 4 h 以内）。tree8 で動かす。usage: intime.py <compare の jsonl> <出力 csv>
人数は全員（運転・操作・荷降ろしの人も入れる）。運び方ごとに、来た人数以下で最も短い完了時間を取る。"""
import sys; from pathlib import Path; Q=str(Path(__file__).resolve().parent); sys.path[:0]=[Q,str(Path(Q).parent),'.']; sys.dont_write_bytecode=True
import shortage as Z,pandas as pd; from concurrent.futures import ProcessPoolExecutor
Z.FORM={"self1":"self","self2":"self","handcart":"handcart","cart_wait":"cart","cart_near":"cart","hand":"hand","follow_f1":"follow","mech":"mech","follow_f2":"follow_mech"}
ppl=Z.P.people; Z.P.people=lambda k,d,stay: ppl(k,d,True)      # 荷降ろしの人が要る形（追従・自律の機構なし）では、その 1 人も数える（図 12 と同じ）
def go(j): return Z.part(j)
W=["self","handcart","cart","follow","hand","follow_mech","mech"]
if __name__=='__main__':
    B={}
    with ProcessPoolExecutor(5) as ex:
        for b in ex.map(go,[(sys.argv[1],i,5) for i in range(5)]):
            for k,v in b.items(): B[k]=min(B.get(k,1e9),v)
    H={}
    for (f,form,n,R,c),h in B.items(): H.setdefault(f,{}).setdefault(form,{}); H[f][form][n]=min(H[f][form].get(n,1e9),h)
    rows=[dict(zip(Z.KEY,f),n=n,**{w:min([h for k,h in m.get(w,{}).items() if k<=n],default=float('nan')) for w in W}) for f,m in H.items() for n in (2,3,4,5,6,8,10)]
    d=pd.DataFrame(rows); d.round(3).to_csv(sys.argv[2],index=False); print('圃場',len(H))
    for T in (20,40,80): print('期限',T); print(d.groupby('n')[W].agg(lambda s:(s<=T).sum()).assign(どれか=d.assign(z=d[W].min(axis=1)<=T).groupby('n').z.sum()).to_string())
    d['ha']=(d.W*d.H/1e4).round(2)
    for T in (40,):
        x=d[d.n==4].copy(); x['g']=pd.cut(x.ha,[0,.3,.7,1.3,3.1],labels=['0.1-0.25','0.4-0.6','0.75-1.25','1.5-3']); x['auto']=x[['mech','follow_mech']].min(axis=1)
        x['c']=['self' if r.self<=T else 'handcart' if r.handcart<=T else 'robot' if r.auto<=T else 'other' if min([r.cart,r.follow,r.hand])<=T else 'none' for r in x.itertuples()]
        print('4 人・40 h、いちばん簡単な運び方'); print(x.groupby(['rate','g','c'],observed=True).size().unstack(fill_value=0).to_string())
