"""運搬ロボットを導入するかどうかの判断の図（W_codesign。計画書 3.31）。records/review/codesign_table_fields.csv（3.29 の codesign_table.py の出力）から描く。シミュレーションは回さない。
usage: fig_codesign.py → W_codesign{,_en}.pdf/.png・W_codesign.csv
 点 1 つ ＝ 圃場条件 1 つ。横軸 ＝ 追加設計（変えずに加えた設計）の費用の下限 b_low、縦軸 ＝ 再選定設計（選び直した設計。自動化で最小）の費用 cost_auto。どちらも人力の最小の費用 cost_manual との差（%）。0 の線が境界。
 色と印 ＝ codesign_table.py の区分（どちらでも自動化／再選定設計でのみ自動化／どちらでも人力）。分類できない圃場条件は描かない。領域の数字は区分の数（表と同じ）で、値の欠ける圃場条件は点が無い。区分の名は上の凡例に書く。3 つの領域の背景は、点と同じ系統の色で薄く塗る（左上は白）。"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, fig_ch6 as F; plt = F.plt; O_ = F.O_; Q = F.Q
d = pd.read_csv(Q / "codesign_table_fields.csv"); FEE = [200, 300]; LIM = 15.0
G = dict(both=["both_same", "both_differ"], only=["only_sure", "only_nofeasible"], neither=["manual_sure", "manual_nofeasible"]); STY = dict(both=("#2a6fc2", "o"), only=("#e8590c", "D"), neither=("#9a9a9a", "s"))
d["grp"] = d.cat.map({c: g for g, cs in G.items() for c in cs}).fillna("unclass"); d["x"] = (d.b_low / d.cost_manual - 1) * 100; d["y"] = (d.cost_auto / d.cost_manual - 1) * 100
N = d[d.fee_robot.isin(FEE)].groupby(["fee_robot", "grp"]).size().unstack(fill_value=0); assert (N.sum(axis=1) == 407).all(), N
assert N.loc[200].to_dict() == dict(both=184, neither=174, only=31, unclass=18) and N.loc[300].to_dict() == dict(both=56, neither=305, only=22, unclass=24), N   # 原稿の表 tab:codesign と同じ数
p = d[d.fee_robot.isin(FEE) & (d.grp != "unclass")].dropna(subset=["x", "y"]); p[["W", "H", "training", "spacing", "yield_x", "rate", "fee_robot", "grp", "x", "y"]].round(3).to_csv(O_ / "W_codesign.csv", index=False)
assert ((p.grp == "both") <= ((p.x <= 0) & (p.y < 0))).all() and ((p.grp == "only") <= ((p.x > 0) & (p.y < 0))).all() and ((p.grp == "neither") <= ((p.x >= 0) & (p.y >= 0))).all()   # 区分と領域が合う
print(N.to_string()); print("描いた点", p.groupby(["fee_robot", "grp"]).size().unstack().to_string()); print("枠に寄せた点", ((p.x.abs() > LIM) | (p.y.abs() > LIM)).groupby(p.fee_robot).sum().to_dict())
T = dict(ja=dict(font="Hiragino Sans", x="追加設計の費用（人力の最小との差、%）", y="再選定設計の費用\n（人力の最小との差、%）", t="({}) 料金 {} 円/h", both="どちらの設計でも自動化が最小", only="再選定設計でのみ自動化が最小", neither="どちらの設計でも人力が最小"),
         en=dict(font="Arial", x="Cost of the added design (% vs. manual minimum)", y="Cost of the reselected design\n(% vs. manual minimum)", t="({}) Fee of {} yen/h", both="Automation lowest in both designs", only="Automation lowest only in the reselected design", neither="Manual lowest in both designs"))
for lang, s in T.items():
    plt.rcParams.update({"font.family": s["font"], "font.size": F.SZ, "axes.unicode_minus": False, "pdf.fonttype": 42})
    f, ax = plt.subplots(1, 2, figsize=(88 * F.MM, 64 * F.MM), sharey=True); f.subplots_adjust(left=.15, right=.985, top=.74, bottom=.175, wspace=.07)
    for a, fee, ab in zip(ax, FEE, "ab"):
        a.axhline(0, color="#444444", lw=.6, zorder=1); a.axvline(0, color="#444444", lw=.6, zorder=1); z = p[p.fee_robot == fee]
        for g, (x0, y0) in dict(both=(-LIM, -LIM), only=(0, -LIM), neither=(0, 0)).items(): a.add_patch(plt.Rectangle((x0, y0), LIM, LIM, fc=STY[g][0], ec="none", alpha=.09, zorder=0))   # 領域の背景（点と同じ系統の色を薄く。左上は点が来ないので白）
        for g in ("neither", "both", "only"):
            c, m = STY[g]; w = z[z.grp == g]; a.scatter(w.x.clip(-LIM, LIM), w.y.clip(-LIM, LIM), s=5 if g != "only" else 8, marker=m, color=c, alpha=.55 if g != "only" else .9, lw=0, zorder=3 if g == "only" else 2, label=s[g])
        kw = dict(fontsize=F.SZ + .5, weight="bold", zorder=4)   # 領域ごとの圃場条件の数（区分の数）
        a.text(-LIM + .8, -5.5, N.loc[fee, "both"], color=STY["both"][0], va="center", ha="left", **kw); a.text(LIM - .8, -LIM + .8, N.loc[fee, "only"], color=STY["only"][0], va="bottom", ha="right", **kw); a.text(-LIM + .8, LIM - .8, N.loc[fee, "neither"], color="#5a5a5a", va="top", ha="left", **kw)
        a.set_title(s["t"].format(ab, fee), loc="left", fontsize=F.SZ, pad=3); a.set_xlim(-LIM, LIM); a.set_ylim(-LIM, LIM); a.set_xticks([-10, 0, 10]); a.set_yticks([-10, 0, 10]); F.tidy(a, grid=None)
    ax[0].set_ylabel(s["y"]); f.text(.57, .02, s["x"], ha="center", va="bottom", fontsize=F.SZ); h, l = ax[0].get_legend_handles_labels(); o = [1, 2, 0]
    f.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", bbox_to_anchor=(.13, 1.0), ncol=1, frameon=False, fontsize=F.SZ - .5, handletextpad=.3, labelspacing=.25, markerscale=1.6, borderaxespad=.2)
    for e in ("pdf", "png"): f.savefig(O_ / f"W_codesign{'' if lang == 'ja' else '_en'}.{e}", dpi=300)
    plt.close(f)
