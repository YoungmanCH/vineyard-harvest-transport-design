"""6.2.1 節の図（O_timechange）: 自己運搬に対する完了時間の変化を、(a) 人数、(b) 収穫速度 で並べる（日英）。計画書 3.22。シミュレーションは回さない。
usage: fig_timechange.py   → O_timechange{,_en}.pdf/.png と O_timechange_panels.csv
 元は fig_intime.csv（実験 2 の 373 圃場。圃場 × 人数 n ごとに、全員の人数が n 以下・箱の滞留 4 h 以内で最も速い設計の完了時間）。
 主の線（6 本）: 荷降ろしを行う人を人数に数えない。荷役機構を備えない追従・自律走行では「収穫を行う作業者 n 人以下」＝「全員 n＋1 人以下」なので、n ＝ 2〜5 は n＋1 の列、n ＝ 6 は 8 の列（作業者の水準に 7 人が無い）。
 併記の線（2 本、薄い破線）: 荷降ろしに 1 人が専従するものとして人数に数えた、機構なしの追従・自律走行（前の版の値）。人が運転する運搬車は、どちらでも運転者 1 人を数える。
 (a) その線と自己運搬の両方に、2〜6 人の全部で値が在る同じ圃場だけの、圃場の間の中央値。(b) 圃場ごとに 2〜6 人の間の中央値 → 収穫速度ごとの圃場の間の中央値（表 tab:time と同じ出し方。全体の値を records/review/unloader_a_table7.csv と照らす）。"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, fig_ch6 as F; plt = F.plt; O_ = F.O_; Q = F.Q
K = ["W", "H", "training", "spacing", "yield_x", "rate"]; MAIN = [2, 3, 4, 5, 6]; SHIFT = {2: 3, 3: 4, 4: 5, 5: 6, 6: 8}
CART, NOM, MECH, HC, OLD = "#d9601a", "#1a9a6c", "#257de0", "#4a4a4a", "#c9a48f"
STY = dict(cart=(CART, "X", "-", CART), handcart=(HC, "s", "-", HC), follow=(NOM, "v", "-", "white"), hand=(NOM, "^", "-", NOM), follow_mech=(MECH, "D", "-", "white"), mech=(MECH, "o", "-", MECH),
           follow_stay=(OLD, "v", (0, (3, 1.5)), "white"), hand_stay=(OLD, "^", (0, (3, 1.5)), OLD))
ORDER = ["cart", "handcart", "follow", "hand", "follow_mech", "mech", "follow_stay", "hand_stay"]; YL = (-36, 74)
T = dict(
 ja=dict(font="Hiragino Sans", name=dict(cart="人が運転する運搬車", handcart="手押しの運搬車", follow="追従（機構なし）", hand="自律走行（機構なし）", follow_mech="追従（機構あり）", mech="自律走行（機構あり）", follow_stay="追従（機構なし）、荷降ろしに 1 人が専従", hand_stay="自律走行（機構なし）、荷降ろしに 1 人が専従"),
         xa="人数（人）", xb="収穫速度（箱/h）", y="完了時間の変化（%）", self="自己運搬", slow="遅い", fast="速い"),
 en=dict(font="Arial", name=dict(cart="Operator-driven cart", handcart="Hand cart", follow="Following (no mech.)", hand="Autonomous (no mech.)", follow_mech="Following (mech.)", mech="Autonomous (mech.)", follow_stay="Following (no mech.), one dedicated unloader", hand_stay="Autonomous (no mech.), one dedicated unloader"),
         xa="Number of people", xb="Picking rate (crates/h)", y="Change in completion time (%)", self="Self-transport", slow="Slower", fast="Faster"))


def data():
    a = pd.read_csv(Q / "fig_intime.csv"); m = a[a.n.isin(MAIN)].rename(columns={"follow": "follow_stay", "hand": "hand_stay"})
    sh = a[a.n.isin(SHIFT.values())][K + ["n", "follow", "hand"]].copy(); sh["n"] = sh.n.map({v: k for k, v in SHIFT.items()}); m = m.merge(sh, on=K + ["n"], how="left")
    rows = []
    for w in ORDER:
        z = m[K + ["n", "self", w]].dropna().copy(); z["pct"] = 100 * (z[w] / z.self - 1)
        full = z.groupby(K).n.nunique(); zf = z.set_index(K).loc[full[full == 5].index].reset_index()                # (a) 2〜6 人の全部に値が在る同じ圃場
        rows += [dict(panel="a", level=n, way=w, median_pct=g.pct.median(), q25_pct=g.pct.quantile(.25), q75_pct=g.pct.quantile(.75), n_fields=len(g)) for n, g in zf.groupby("n")]
        f = z.groupby(K, as_index=False).pct.median()                                                              # (b) 圃場ごとに 2〜6 人の間の中央値
        rows += [dict(panel="b", level=r, way=w, median_pct=g.pct.median(), q25_pct=g.pct.quantile(.25), q75_pct=g.pct.quantile(.75), n_fields=len(g)) for r, g in f.groupby("rate")]
        rows.append(dict(panel="all", level=0, way=w, median_pct=f.pct.median(), q25_pct=f.pct.quantile(.25), q75_pct=f.pct.quantile(.75), n_fields=len(f)))
    d = pd.DataFrame(rows); d.round(3).to_csv(O_ / "O_timechange_panels.csv", index=False)
    t7 = pd.read_csv(Q / "unloader_a_table7.csv"); new = t7[t7["版"].str.startswith("摘む人")].set_index("way")["全体"]; cur = t7[t7["版"].str.startswith("今")].set_index("way")["全体"]
    al = d[d.panel == "all"].set_index("way").median_pct
    for w in ("cart", "handcart", "follow", "hand", "follow_mech", "mech"): assert abs(al[w] - new[w]) < 2e-3, (w, al[w], new[w])
    for w in ("follow", "hand"): assert abs(al[w + "_stay"] - cur[w]) < 2e-3
    assert d[d.panel != "all"].median_pct.between(*YL).all()
    print(d[d.panel != "all"].pivot_table(index=["panel", "level"], columns="way", values="median_pct")[ORDER].round(1).to_string()); print(d.groupby(["panel", "way"]).n_fields.agg(["min", "max", "sum"]).to_string()); return d


def draw(lang, d):
    t = T[lang]; plt.rcParams.update({"font.family": t["font"], "font.size": F.SZ, "axes.unicode_minus": False, "pdf.fonttype": 42})
    f, ax = plt.subplots(1, 2, figsize=(88 * F.MM, 80 * F.MM), sharey=True, gridspec_kw=dict(width_ratios=[5, 3.4])); f.subplots_adjust(left=.135, right=.995, top=.95, bottom=.385, wspace=.07)
    for a, p, xs in ((ax[0], "a", MAIN), (ax[1], "b", [1.5, 3.5, 8.5])):
        pos = dict(zip(xs, range(len(xs))))
        for w in ORDER[::-1]:
            z = d[(d.panel == p) & (d.way == w)].sort_values("level"); c, m, ls, mf = STY[w]; old = w.endswith("_stay")
            a.plot([pos[v] for v in z.level], z.median_pct, color=c, marker=m, ms=3.4 if old else 3.8, lw=.9 if old else 1.1, ls=ls, mfc=mf, mec=c, mew=.8, label=t["name"][w], clip_on=False, zorder=2 if old else 3)
        a.axhline(0, color=F.INK, lw=.8); a.set_xticks(range(len(xs))); a.set_xticklabels([f"{v:g}" for v in xs]); a.set_xlim(-.3, len(xs) - .7); a.set_ylim(*YL); a.set_yticks(range(-20, 61, 20)); a.set_yticklabels(["−20", "0", "+20", "+40", "+60"]); F.tidy(a, grid=None)
        a.set_xlabel(t["xa"] if p == "a" else t["xb"]); a.set_title(f"({p})", loc="left", fontsize=F.SZ, pad=2)
    ax[0].set_ylabel(t["y"]); ax[1].tick_params(left=False); ax[0].text(-.2, -1.5, t["self"], ha="left", va="top", color=F.INK, fontsize=F.SZ)
    ax[0].text(-.185, 1.0, t["slow"], transform=ax[0].transAxes, ha="center", va="top", fontsize=F.SZ - .5, color="#6b6b6b"); ax[0].text(-.185, 0, t["fast"], transform=ax[0].transAxes, ha="center", va="bottom", fontsize=F.SZ - .5, color="#6b6b6b")
    h, l = ax[0].get_legend_handles_labels(); k = {x: y for y, x in zip(h, l)}; six = [t["name"][w] for w in ORDER[:6]]; two = [t["name"][w] for w in ORDER[6:]]
    f.legend([k[x] for x in six], six, loc="lower center", ncol=2, frameon=False, fontsize=F.SZ - .5, handlelength=2.6, columnspacing=1.2, labelspacing=.35, bbox_to_anchor=(.53, .095))
    f.legend([k[x] for x in two], two, loc="lower center", ncol=1, frameon=False, fontsize=F.SZ - .5, handlelength=2.6, labelspacing=.35, bbox_to_anchor=(.53, -.005))
    return f


if __name__ == "__main__":
    d = data()
    for lang in ("ja", "en"):
        f = draw(lang, d); e = "" if lang == "ja" else "_en"; f.savefig(O_ / f"O_timechange{e}.pdf"); f.savefig(O_ / f"O_timechange{e}.png", dpi=190); plt.close(f)
