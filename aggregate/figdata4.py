"""結果の図の csv を作る（新しい計算はしない）。usage: figdata4.py <figdata3.py の出力 pkl> <shortage_fee.py の出力 pkl>
 fig_limit.csv  圃場 × 運び方: 期限に間に合う限界 ＝ 収穫だけに要する時間 ÷ 完了時間（全員 4・5・6・8・10 人の中央値。各人数で、来た人数以下・箱の滞留 4 h 以内のいちばん速い設計）。limit_model は同じ決まりを数理モデルの値だけで出した物。burden ＝ 自己運搬で 1 箱（20 kg）を運ぶ時間 ÷ 1 箱を満たす時間。
 fig_ratio.csv  設計ごとの負荷の比 ρ と、完了時間 ÷ 同じ人数・箱・拠点の自己運搬（r はシミュレーション、rm は数理モデル。図の点は無作為の 16,000 本）。fig_ratio_bins.csv は全部の本の、ρ の区間ごとの中央値。
 fig_need.csv   必要台数（fig_fleet.csv）と、箱がたまる速さ ÷ 1 台が運ぶ速さ（load ＝ N b/a）。
 fig_payable.csv 圃場ごとの払える料金: 人が足りる場合（fee_need）、足りない場合（short_*。手取り 100 円/kg、1 台当たりの増えが最大の台数、人数の中央値）。"""
import sys; from pathlib import Path; Q = Path(__file__).resolve().parent; sys.path[:0] = [str(Q.parent), str(Q.parent / "model")]; DATA = Q.parent / "figures_data"; OUT = Q / "out"; OUT.mkdir(exist_ok=True); sys.dont_write_bytecode = True
import numpy as np, pandas as pd, fitted as M
K = ["W", "H", "training", "spacing", "yield_x", "rate"]; FIX = dict(speed=.5, mech_s=20., walk=0., u=.1, body="")
FORM = dict(self1="self", self2="self", handcart="handcart", cart_wait="cart", cart_near="cart", follow_f1="follow", hand="hand", follow_f2="follow_mech", mech="mech")


def load(d, g, o): N = d.N.to_numpy(float); a = (o[2] - M.COEF["theta"] * (N - 1) / N * (d.W + d.H).to_numpy(float) / M.U0) * N / g.C.to_numpy(float); return N * o[5] / a     # N b/a


def main():
    d = pd.read_pickle(sys.argv[1]).assign(**FIX); g = M.geo(d); o = M.model(g, parts=True); d["mh"], d["mw"] = o[0] / 3600, M.dwell(g, o) / 3600; d["load"] = load(d, g, o)
    # 限界
    d["C20"] = g.C * g.q / 20; d["tau"] = 20 * g.om / M.U0 + 20 * (3600 / (d.rate * 20) - g.om0 / M.U0); f = d.groupby(K, as_index=False).agg(C20=("C20", "median"), tau=("tau", "first"))
    D = np.minimum((f.W + f.H) / 2, np.where(f.W * f.H >= 1e4, np.minimum(5000 / f.H, f.W) / 4 + f.H / 2, np.inf)); f["pick"] = f.C20 * f.tau / 3600; f["burden"] = (2 * D / M.U0 + M.TH) / f.tau
    d["form"] = d.way.map(FORM); a = pd.concat([d, d[d.way == "hand"].assign(form="remote", people=lambda z: z.people_remote)]); out = []
    for P in (4, 5, 6, 8, 10):
        x = a[a.people <= P]; out.append(pd.concat([x[x.wait_h <= 4].groupby([*K, "form"]).hours.min(), x[x.mw <= 4].groupby([*K, "form"]).mh.min()], axis=1).reset_index().assign(P=P))
    t = pd.concat(out).merge(f, on=K); t["limit"], t["limit_model"] = t.pick / t.P / t.hours, t.pick / t.P / t.mh
    m = t.groupby([*K, "form"]).agg(limit=("limit", "median"), limit_model=("limit_model", "median"), burden=("burden", "first"), n=("limit", "count")).reset_index(); m.round(4).to_csv(OUT / "fig_limit.csv", index=False)
    e = (m.limit - m.limit_model).abs(); print("限界（圃場ごと）"); print(m.groupby("form").agg(圃場=("limit", "count"), 中央=("limit", "median"), q1=("limit", lambda s: s.quantile(.25)), q3=("limit", lambda s: s.quantile(.75)), 式=("limit_model", "median")).assign(差の中央=e.groupby(m.form).median(), 差95=e.groupby(m.form).quantile(.95)).round(3).to_string())
    for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, 1)): z = m[m.burden.between(lo, hi)]; print(lo, hi, "圃場", z.groupby(K).ngroups, z.groupby("form").limit.median().round(2).to_dict())
    # 負荷の比
    s = d[d.way == "self1"].groupby([*K, "crate", "N", "depot"]).hours.min().rename("h0").reset_index(); x = d[d.way.isin(["hand", "mech"])].merge(s, on=[*K, "crate", "N", "depot"]); x["rho"] = x.load / x.R; x["r"], x["rm"] = x.hours / x.h0, x.mh / x.h0
    x.sample(16000, random_state=0)[[*K, "way", "crate", "N", "R", "depot", "kappa", "rho", "r", "rm"]].round(4).to_csv(OUT / "fig_ratio.csv", index=False)
    c = pd.cut(x.rho, np.geomspace(.08, 8, 19), labels=False); b = x.assign(bin=c).dropna(subset=["bin"]).groupby(["bin", "way"]).agg(rho=("rho", "median"), sim=("r", "median"), model=("rm", "median"), slower=("r", lambda v: (v > 1).mean()), n=("r", "size")).reset_index(); b.round(4).to_csv(OUT / "fig_ratio_bins.csv", index=False)
    print("設計", x.groupby("way").size().to_dict(), "自己運搬より遅い割合"); print(x.assign(b=pd.cut(x.rho, [0, 1, 1.5, 2, 99])).groupby(["way", "b"], observed=True).r.agg(n="size", 遅い=lambda v: (v > 1).mean(), 中央="median").round(3).to_string())
    # 必要台数
    n = pd.read_csv(DATA / "fig_fleet.csv"); n = n[n.R_sim > 0].assign(**FIX); g = M.geo(n.assign(R=n.R_sim)); n["load"] = load(n, g, M.model(g, parts=True)); n[[*K, "way", "crate", "depot", "kappa", "N", "R_sim", "R_model", "load"]].round(4).to_csv(OUT / "fig_need.csv", index=False)
    u = np.ceil(n.load); print("必要台数 = 切り上げ"); print(n.assign(同=u == n.R_sim, 近=(u - n.R_sim).abs() <= 1, 式=n.R_model == n.R_sim, 多=np.where(n.R_sim >= 2, u == n.R_sim, np.nan)).groupby("way")[["同", "近", "式", "多"]].mean().astype(float).round(3).assign(n=n.groupby("way").size()).to_string())
    # 払える料金
    w = pd.read_pickle(sys.argv[2]); w = w.sort_values("fee100").groupby([*K, "rival", "N"]).tail(1).groupby([*K, "rival"]).fee100.median().unstack().add_prefix("short_").reset_index(); e = pd.read_csv(DATA / "fig_fee.csv"); e = e[(e.due_h == 80) & (e.hold_h == 4) & (e.fee_handcart == 0)]
    y = e.merge(w, on=K, how="outer"); y["area_ha"] = y.W * y.H / 1e4; y[[*K, "area_ha", "fee_max", "fee_need", "short_self", "short_handcart"]].round(2).to_csv(OUT / "fig_payable.csv", index=False); print("料金"); print(y[["fee_need", "fee_max", "short_self", "short_handcart"]].describe(percentiles=[.25, .5, .75]).round(0).to_string())


if __name__ == "__main__": main()
