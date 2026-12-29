import sys; sys.dont_write_bytecode=True
import os; P=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[P,P+"/model"]
import numpy as np, pandas as pd
import importlib
try: M=importlib.import_module("model.model")
except Exception as ex: print("import model.model failed",ex); M=importlib.import_module("model")
d=pd.read_csv(sys.argv[1])
T=d.makespan_s.to_numpy(float)
e0=np.asarray(M.model(d,parts=True)[0],float)/T-1
print("再現: 保存の e との最大の差",np.abs(e0-d.e).max())
q=np.where(d.crate=="kg10",10.,20.); Cp=np.floor(d.W/d.spacing+1e-9)*d.spacing*d.H*d.y/q
r=d.C/Cp; print("記録の箱数 ÷ 式の箱数: 中央値",round(np.median(r),4),"範囲",round(r.min(),4),round(r.max(),4),"四分位",np.quantile(r,[.25,.75]).round(4))
g=d.copy(); g["C"]=Cp; e1=np.asarray(M.model(g,parts=True)[0],float)/T-1
def s(e,nm,mask=None):
    e=e if mask is None else e[mask]; print(nm,"n",len(e),"|e|中央値",round(100*np.median(np.abs(e)),2),"10%以内",round(100*np.mean(np.abs(e)<=.1),2),"5%以内",round(100*np.mean(np.abs(e)<=.05),2),"e の中央値",round(100*np.median(e),2))
s(e0,"記録の収穫量（今の評価）"); s(e1,"式の箱数 C=floor(W/s) s L y/q")
ins=d.ins.to_numpy(bool); s(e0,"  適用範囲の中: 記録",ins); s(e1,"  適用範囲の中: 式",ins)
# headland: rows*s*(H-2)*y ?
for hh in (1.0,2.0,3.0):
    Ck=np.floor(d.W/d.spacing+1e-9)*d.spacing*(d.H-hh)*d.y/q; print("H-",hh, "比の範囲",round((d.C/Ck).min(),4),round((d.C/Ck).max(),4))
print(d.groupby("training").apply(lambda z:(z.C/(np.floor(z.W/z.spacing+1e-9)*z.spacing*z.H*z.y/np.where(z.crate=="kg10",10.,20.))).agg(["min","median","max"]).round(4)).to_string())
