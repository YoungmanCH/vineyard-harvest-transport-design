"""損益分岐料金と設計の選択の集計で共通に使う読み込み。残っている表を読むだけ。シミュレーションは回さない。既存のファイルは書き換えない。
 lease6.pkl は設計（run_final_a.Design）を含むので、公開コード P を import の道に足して読む（engine は呼ばない）。"""
import sys, pickle
from pathlib import Path
sys.dont_write_bytecode = True
O_ = Path(__file__).resolve().parent / "out"; O_.mkdir(exist_ok=True); P = O_.parent.parent; Q = P / "figures_data"; sys.path[:0] = [str(P)]
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
F = ["W", "H", "仕立て", "畝間", "反収", "速度"]; K = ["W", "H", "training", "spacing", "yield_x", "rate"]; E = dict(zip(F, K))
BINS = [0, .3, .7, 1.3, 9]; LAB = ["0.1-0.25", "0.4-0.6", "0.75-1.25", "1.5-3"]


def lease6():
    o = pickle.load(open(Q / "lease6.pkl", "rb")); return o["段階"], o["料金"]


def q3(s):
    s = pd.Series(s).dropna(); return dict(n=len(s), median=round(float(s.median()), 1), q25=round(float(s.quantile(.25)), 1), q75=round(float(s.quantile(.75)), 1)) if len(s) else dict(n=0)


def area(d, w="W", h="H"):
    return pd.cut(d[w] * d[h] / 1e4, BINS, labels=LAB)
