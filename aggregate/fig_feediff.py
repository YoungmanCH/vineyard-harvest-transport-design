"""6.1 節の図: 損益分岐料金の差（数理モデル − シミュレーション）の圃場ごとの分布（日英）。残っている表だけから作る。シミュレーションは回さない。作りは fig_ch6.py に合わせた。
usage: fig_feediff.py   → このフォルダに P_feediff{,_en}.pdf/.png と P_feediff.csv
 元は figures_data/validation_fee.csv（検証用の 72 圃場・3 回まとめ。式 − 記録）。
 横軸は −150〜＋150 円/h を 12.5 円刻み（72 圃場の全部がこの範囲の中。外が 1 つでも在れば止まる）。縦の線は引かない。"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, fig_ch6 as F; plt = F.plt; O_, Q = F.O_, F.Q
LIM, STEP = 150, 12.5; E = np.arange(-LIM, LIM + 1e-9, STEP)
T = dict(ja=dict(font="Hiragino Sans", x="損益分岐料金の差（数理モデル − シミュレーション）（円/h）", y="圃場の割合（%）"),
         en=dict(font="Arial", x="Difference in break-even rental fee (model − simulation) (yen/h)", y="Share of fields (%)"))


def data():
    a = pd.read_csv(Q / "validation_fee.csv"); e = (a["式"] - a["記録"]).dropna().to_numpy(); assert len(e) == 72 and np.abs(e).max() < LIM
    h = np.histogram(e, E)[0]; assert h.sum() == len(e); ab = np.abs(e)
    print("圃場", len(e), "30・50・100 円以内", [round(100 * (ab <= t).mean(), 1) for t in (30, 50, 100)], "中央", round(float(np.median(e)), 1), "最小・最大", round(e.min(), 1), round(e.max(), 1))
    pd.DataFrame([dict(lo=E[i], hi=E[i + 1], fields=int(h[i]), share_pct=round(100 * h[i] / len(e), 2), n=len(e)) for i in range(len(h))]).to_csv(O_ / "P_feediff.csv", index=False)
    return 100 * h / len(e)


def draw(lang, h):
    t = T[lang]; plt.rcParams.update({"font.family": t["font"], "font.size": F.SZ, "axes.unicode_minus": False, "pdf.fonttype": 42})
    f, a = plt.subplots(figsize=(88 * F.MM, 46 * F.MM)); a.bar(E[:-1], h, STEP, align="edge", color=F.B, edgecolor="white", linewidth=.4); F.tidy(a)
    k = np.arange(-100, 101, 50); a.set_xlim(-LIM, LIM); a.set_xticks(k); a.set_xticklabels([("±" if v == 0 else "+" if v > 0 else "−") + f"{abs(v)}" for v in k]); a.set_xlabel(t["x"]); a.set_ylabel(t["y"]); a.set_yticks(np.arange(0, h.max() + 5, 5))
    f.tight_layout(pad=.4); return f


if __name__ == "__main__":
    h = data()
    for lang in ("ja", "en"):
        f = draw(lang, h); e = "" if lang == "ja" else "_en"; f.savefig(O_ / f"P_feediff{e}.pdf"); f.savefig(O_ / f"P_feediff{e}.png", dpi=190); plt.close(f)
