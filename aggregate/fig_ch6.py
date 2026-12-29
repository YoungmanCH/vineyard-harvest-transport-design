"""6 章の図 2 枚（日英）。残っている集計の表だけから作る。シミュレーションは回さない。作りと字体は ../figresult.py に合わせた。
usage: fig_ch6.py   → このフォルダに M_intime{,_en}.pdf/.png・N_autoshare{,_en}.pdf/.png・O_timechange{,_en}.pdf/.png と、図の元の csv 4 つ
 M_intime     元は ../fig_intime.csv（373 圃場 × 全員の人数 7 水準。運搬手段ごとの、その人数以下・箱の滞留 4 h 以内で最も短い完了時間。混雑を扱わない 1 回の試行）。
              期限 20・40・80 h と合わせた 7,833 通りを、原稿 6.2 節と同じ決まりで 4 つに分ける（自己運搬 → 手押しの運搬車 → 荷役機構を備えた運搬ロボット（追従・自律走行の速い方）→ どれでも完了しない。値が無い（その人数以下で滞留 4 h 以内の設計が無い）は、完了しないと数える）。
 N_autoshare  (a) 元は ../tab_design.csv（407 圃場のうち制約を満たす設計がある 406 圃場 × 料金 10 点。完了期限 80 h・滞留 4 h・手押しの運搬車 0 円。選定 2 回、評価 5 回の反復、混雑を扱う）。
              割合の分母は、評価の 5 回のいずれかで制約を満たさなかった圃場（undecided）を除いた圃場（原稿の表 tab:guide と同じ）。
              (b) 元は ../fig_payable.csv の fee_need（必要台数を用いる場合の損益分岐料金。383 圃場）。
 O_timechange 元は ../fig_intime.csv の全員 2〜6 人の行。表 tab:time（../tabresult.py の (1)）と同じ集計（箱の滞留 4 h 以内の最も速い設計、自己運搬に対する完了時間の増減）を、人数ごとに圃場の間の中央値で示す。
              人数ごとに、その運搬手段と自己運搬の両方に値がある圃場だけを使う（圃場の数は O_timechange.csv の fields）。
 区画の広さの区分は ../tabresult.py と同じ（0.3・0.7・1.3 ha で切る）。"""
import sys; from pathlib import Path; O_ = Path(__file__).resolve().parent / "out"; O_.mkdir(exist_ok=True); Q = O_.parent.parent / "figures_data"; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Patch; from matplotlib.lines import Line2D
B, O, G, GY, INK, AX, PU, DG = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#9a9a9a", "#8e5bd0", "#0b4f40"; SZ = 7; MM = 1 / 25.4
K = ["W", "H", "training", "spacing", "yield_x", "rate"]; CUT = [0, .3, .7, 1.3, 4]; CLS = ["self", "handcart", "robot", "none"]; DUE = (20, 40, 80); FEES = [50, 100, 150, 200, 300, 500, 750, 1000, 1500, 3000]
T = dict(
 ja=dict(font="Hiragino Sans", cls=["自己運搬で完了", "手押しの運搬車で完了", "荷役機構を備えた運搬ロボットで初めて完了", "いずれの運搬手段でも完了しない"], due="完了期限 {} h", ha="{} ha", nf="{} 圃場", share="圃場の割合（%）", share1="割合（%）", ppl="人数（運転・荷降ろしの担当者を含む）（人）", cases="{:,} 通り",
  noteA="373 圃場（条件の組み合わせから作成した仮想の圃場）× 人数 7 水準 × 完了期限 3 水準 ＝ 7,833 通り。棚仕立て（畝を横断できる場合・できない場合）と垣根仕立て、\n畝間 2〜6 m、収量は基準の 0.6・1・1.6 倍、収穫速度 1.5・3.5・8.5 箱/h。容器（10・20 kg の箱）、集荷拠点の位置、および台数は、箱の滞留時間が 4 h 以内で\n最も速い設計を選ぶ。混雑を扱わない 1 回の試行。",
  a="(a) 自動化の費用が最小となる圃場の割合", b="(b) 損益分岐料金 $\\phi^{*}$ の圃場ごとの分布", fee="運搬ロボットの料金（円/h）", area="区画の広さ（ha）", phi="損益分岐料金 $\\phi^{*}$（円/h）", all="全体", sig="全体のうち、次に費用の\n低い段階との差を 0 と\n区別できた圃場", med="◆ 中央値、縦線は四分位範囲", n="n = {}",
  noteB="407 圃場（条件の組み合わせから作成した仮想の圃場。棚仕立て 2 種類と垣根仕立て、畝間 2〜6 m、収量は基準の 0.6・1・1.6 倍、収穫速度 1.5・3.5・8.5 箱/h、\n容器は 10・20 kg の箱から選ぶ）。完了期限 80 h、箱の滞留時間 4 h 以内、手押しの運搬車は 0 円/h。混雑を扱う 5 回の反復で評価（設計の選定は別の 2 回）。\n(a) 5 回のいずれかで制約を満たさなかった圃場と、制約を満たす設計がない 1 圃場を除く（料金ごとに 392〜404 圃場）。\n(b) 必要台数で制約を満たす設計がある 383 圃場。"),
 en=dict(font="Arial", cls=["Completed with self-transport", "Completed with hand carts", "Completed only with transport robots with a\nloading and unloading mechanism", "Not completed with any means of transport"], due="Deadline {} h", ha="{} ha", nf="{} fields", share="Share of fields (%)", share1="Share of cases (%)", ppl="Number of people (including crate carriers and vehicle operators)", cases="{:,} cases",
  noteA="373 fields (hypothetical fields generated from combinations of conditions) × 7 numbers of people × 3 deadlines = 7,833 cases. Overhead trellis (rows that can and\ncannot be crossed) and hedgerow; row spacing 2–6 m; yield 0.6, 1 and 1.6 times the baseline; picking rate 1.5, 3.5 and 8.5 crates/h. The container (10 or 20 kg crates),\ndepot position and number of machines are those of the fastest design with a crate dwell time within 4 h. One trial without congestion.",
  a="(a) Share of fields with automation at lowest cost", b="(b) Break-even rental fee $\\phi^{*}$ of each field", fee="Rental fee of a transport robot (yen/h)", area="Block size (ha)", phi="Break-even rental fee $\\phi^{*}$ (yen/h)", all="All", sig="All: difference from\nthe next lowest-cost level\ndistinguished from 0", med="Diamond: median; bar: interquartile range", n="n = {}",
  noteB="407 fields (hypothetical fields generated from combinations of conditions; two overhead-trellis types and hedgerow, row spacing 2–6 m, yield 0.6, 1 and 1.6 times\nthe baseline, picking rate 1.5, 3.5 and 8.5 crates/h, 10 or 20 kg crates selected in the design). Deadline 80 h, crate dwell time within 4 h, hand carts at 0 yen/h.\nEvaluated with five replicates with congestion (designs selected with two other replicates). (a) Fields in which a constraint was not satisfied in at least one of the five\nreplicates, and one field with no feasible design, are excluded (392–404 fields per fee).\n(b) The 383 fields with a design that satisfies the constraints with the required number of robots."))
STY = dict(self=dict(fc=B, ec=B, hatch=None), handcart=dict(fc="#fbd3bd", ec=O, hatch="/////"), robot=dict(fc=DG, ec=DG, hatch=None), none=dict(fc="white", ec="#b5b5b5", hatch="..."))
LINE = [(B, "o", "-"), (O, "s", (0, (5, 1.5))), (G, "^", (0, (1, 1))), (PU, "D", (0, (4, 1, 1, 1)))]


def tidy(a, grid="y"):
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set(linewidth=.5, color=AX)
    a.tick_params(length=2, width=.5, color=AX, pad=2); a.set_axisbelow(True)
    if grid: a.grid(axis=grid, color="#e9e9e9", lw=.5)


def label(v): v = sorted(set(v)); return f"{v[0]:g}" if len(v) == 1 else f"{v[0]:g}–{v[-1]:g}"


def data_intime():
    d = pd.read_csv(Q / "fig_intime.csv"); d["ha"] = d.W * d.H / 1e4; d["g"] = pd.cut(d.ha, CUT, labels=False); d["auto"] = d[["mech", "follow_mech"]].min(axis=1); out = []
    for T_ in DUE:
        c = np.where(d.self <= T_, "self", np.where(d.handcart <= T_, "handcart", np.where(d.auto <= T_, "robot", "none"))); assert not ((d.handcart <= T_) & ~(d.auto <= T_)).any()
        out.append(d[[*K, "ha", "g", "n"]].assign(due_h=T_, cls=c))
    x = pd.concat(out); lab = x.groupby("g").ha.agg(label); x["area"] = x.g.map(lab)
    t = x.groupby(["due_h", "g", "area", "n", "cls"]).size().unstack(fill_value=0).reindex(columns=CLS, fill_value=0).reset_index(); t["fields"] = t[CLS].sum(axis=1); t.to_csv(O_ / "M_intime.csv", index=False)
    tot = x.cls.value_counts(); print("M 図: 行", len(x), "圃場", x.groupby(K).ngroups, {k: int(tot[k]) for k in CLS}, "8.5 箱/h のロボット", int(((x.cls == "robot") & (x.rate == 8.5)).sum()), "ロボットだけの圃場", x[x.cls == "robot"].groupby(K).ngroups)
    print(t.groupby(["due_h", "n"])[CLS].sum().to_string()); return t, {k: int(tot[k]) for k in CLS}


def intime(t, d, tot):
    """1 枚・1 段の幅。全 373 圃場 × 期限 3 つをまとめ、人数ごとの 1,119 通りを分母にする。"""
    z = d.groupby("n")[[*CLS, "fields"]].sum(); ns = list(z.index); assert (z.fields == 1119).all() and int(z[CLS].to_numpy().sum()) == 7833
    f, a = plt.subplots(figsize=(88 * MM, 66 * MM)); f.subplots_adjust(left=.135, right=.99, top=.86, bottom=.165); base = np.zeros(len(ns))
    for k in CLS: v = 100 * z[k].to_numpy() / z.fields.to_numpy(); a.bar(range(len(ns)), v, .74, bottom=base, facecolor=STY[k]["fc"], edgecolor=STY[k]["ec"], hatch=STY[k]["hatch"], lw=.3); base += v
    tidy(a); a.set(ylim=(0, 100), xlim=(-.6, len(ns) - .4), xlabel=t["ppl"], ylabel=t["share1"]); a.set_yticks(range(0, 101, 20)); a.set_xticks(range(len(ns)), [str(n) for n in ns])
    short = ("自己運搬", "手押しの運搬車", "運搬ロボット", "完了しない") if t["font"] != "Arial" else ("Self-transport", "Hand cart", "Transport robot", "Not completed")
    h = [Patch(facecolor=STY[k]["fc"], edgecolor=STY[k]["ec"], hatch=STY[k]["hatch"], lw=.4, label=l) for k, l in zip(CLS, short)]
    f.legend(handles=h, loc="upper center", bbox_to_anchor=(.56, 1.0), ncol=2, frameon=False, fontsize=SZ, handlelength=2.2, handleheight=1.0, labelspacing=.45); print(t["font"], (100 * z[CLS].div(z.fields, axis=0)).round(1).to_string()); return f


def data_auto():
    d = pd.read_csv(Q / "tab_design.csv"); d = d[d.fee_handcart == 0].copy(); d["ha"] = d.W * d.H / 1e4; d["g"] = pd.cut(d.ha, CUT, labels=False); d["area"] = d.g.map(d.groupby("g").ha.agg(label)); d["auto"] = d.state == "automated"; d["sig"] = d.auto & (d.gap_significant.astype(str) == "True"); d["und"] = d.state == "undecided"
    agg = lambda x: x.agg(fields=("auto", "size"), undecided=("und", "sum"), automated=("auto", "sum"), automated_significant=("sig", "sum"))
    s = pd.concat([agg(d.groupby(["fee_robot", "g", "area"])).reset_index(), agg(d.groupby("fee_robot")).reset_index().assign(g=-1, area="all")]); s["base"] = s.fields - s.undecided; s["share_pct"] = (100 * s.automated / s.base).round(2); s["share_significant_pct"] = (100 * s.automated_significant / s.base).round(2); s["significant_of_automated_pct"] = (100 * s.automated_significant / s.automated).round(1)
    s.sort_values(["g", "fee_robot"]).to_csv(O_ / "N_autoshare_a.csv", index=False)
    p = pd.read_csv(Q / "fig_payable.csv").dropna(subset=["fee_need"]); p["g"] = pd.cut(p.area_ha, CUT, labels=False); p["area"] = p.g.map(p.groupby("g").area_ha.agg(label)); p[[*K, "area_ha", "g", "area", "fee_need"]].to_csv(O_ / "N_autoshare_b.csv", index=False)
    a = s[s.g == -1].set_index("fee_robot"); print("N 図 (a): 行", len(d), "圃場", d.groupby(K).ngroups); print(a[["fields", "undecided", "base", "automated", "automated_significant", "share_pct", "significant_of_automated_pct"]].to_string())
    print(s[s.fee_robot.isin([100, 200, 300])].pivot(index="area", columns="fee_robot", values="share_pct").round(0).to_string()); q = p.groupby("area").fee_need.quantile([.25, .5, .75]).unstack().round(0); q["n"] = p.groupby("area").size(); print("N 図 (b): 圃場", len(p)); print(q.to_string(), "\n全体", p.fee_need.quantile([.25, .5, .75]).round(0).to_dict()); return s, p


def autoshare(t, s, p, note=True):
    """note ＝ False: 図の下の説明を描かない版（N_autoshare_plain。説明は原稿の注に書く。2026-12-29）。"""
    rng = np.random.default_rng(0); f, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, (92 if note else 74) * MM), gridspec_kw=dict(width_ratios=[1.18, 1])); f.subplots_adjust(left=.062, right=.995, top=.94 if note else .925, bottom=.3 if note else .16, wspace=.19); gs = sorted(x for x in s.g.unique() if x >= 0); s = s[s.fee_robot.isin(FEES)]
    for g, (c, m, ls) in zip(gs, LINE): z = s[s.g == g]; a.plot(z.fee_robot, z.share_pct, color=c, marker=m, ms=3.6, lw=1.1, ls=ls, mec="white", mew=.4, label=t["ha"].format(z.area.iloc[0]))
    z = s[s.g == -1]; a.plot(z.fee_robot, z.share_pct, color=INK, marker="o", ms=3.2, lw=1.8, label=t["all"], zorder=5)
    a.set(xscale="log", xlim=(43, 3500), ylim=(-3, 103), xlabel=t["fee"], ylabel=t["share"]); a.set_xticks(FEES, ["" if x == 750 else f"{x:,}" for x in FEES]); a.set_xticks([], minor=True); a.set_yticks(range(0, 101, 20)); tidy(a); a.set_title(t["a"], loc="left", fontsize=SZ + .5)
    a.legend(loc="upper right", frameon=False, fontsize=SZ - .3, handlelength=3.2, title=t["area"], title_fontsize=SZ - .3, alignment="left", borderaxespad=.1, labelspacing=.45)
    gp = sorted(p.g.unique()); lab = []
    for i, (g, (c, m, _)) in enumerate([*zip(gp, LINE), (-1, (GY, "o", 0))]):
        v = p.fee_need if g == -1 else p[p.g == g].fee_need; q = v.quantile([.25, .5, .75]).to_numpy(); b.scatter(i + rng.uniform(-.27, .27, len(v)), v, s=4.5, marker=m, color=c, alpha=.5, lw=0); b.plot([i, i], [q[0], q[2]], color=INK, lw=1.4); b.plot(i, q[1], "D", ms=4, mfc=INK, mec="white", mew=.6)
        b.text(i + .33, q[1], f"{q[1]:.0f}", va="center", ha="left", fontsize=SZ, weight="bold"); lab.append((t["all"] if g == -1 else p[p.g == g].area.iloc[0]) + "\n" + t["n"].format(len(v)))
    b.axhline(0, color=AX, lw=.5); b.set(xlim=(-.55, len(lab) - .3), ylim=(-60, 940), xlabel=t["area"], ylabel=t["phi"]); b.set_xticks(range(len(lab)), lab, linespacing=1.3); b.set_yticks(range(0, 901, 100)); tidy(b); b.set_title(t["b"], loc="left", fontsize=SZ + .5); b.text(.02, .97, t["med"], transform=b.transAxes, va="top", fontsize=SZ - .3)
    if note: f.text(.012, .012, t["noteB"], fontsize=SZ - 1, va="bottom", ha="left", linespacing=1.35, color="#333333")
    return f


WAYS = ["handcart", "cart", "follow", "hand", "follow_mech", "mech"]; WSTY = dict(handcart=(O, "s", "-", O), cart=("#5a5a5a", "X", (0, (4, 1, 1, 1)), "#5a5a5a"), follow=(PU, "v", (0, (4, 1.5)), "white"), hand=(B, "^", (0, (1, 1)), "white"), follow_mech=(PU, "D", "-", PU), mech=(B, "o", "-", B))
WNAME = dict(ja=["手押しの運搬車", "人が運転する運搬車", "追従（機構なし）", "自律走行（機構なし）", "追従（機構あり）", "自律走行（機構あり）"], en=["Hand cart", "Operator-driven cart", "Following (no mech.)", "Autonomous (no mech.)", "Following (mech.)", "Autonomous (mech.)"])
WLAB = dict(ja=("担当者を含む人数（人）", "自己運搬に対する完了時間の変化（%）"), en=("Number of people (including crate carriers\nand vehicle operators)", "Change in completion time relative\nto manual carrying (%)"))


def data_time():
    i = pd.read_csv(Q / "fig_intime.csv"); i = i[i.n.between(2, 6)].copy()
    for w in WAYS: i[w] = 100 * (i[w] / i.self - 1)
    m = i.groupby(K)[WAYS].median(); print("O 図: 表 tab:time の再現（圃場ごとに人数の間の中央値 → 圃場の間の中央値）"); print(pd.concat([m.groupby("rate").median().T, m.median().rename("全体"), m.quantile(.25).rename("q1"), m.quantile(.75).rename("q3"), m.count().rename("圃場")], axis=1).round(2).to_string())
    g = i.groupby("n")[WAYS]; t = pd.concat([g.median().stack().rename("median_pct"), g.quantile(.25).stack().rename("q1_pct"), g.quantile(.75).stack().rename("q3_pct"), g.count().stack().rename("fields")], axis=1).rename_axis(["n", "form"]).reset_index(); t.round(3).to_csv(O_ / "O_timechange.csv", index=False)
    print(t.pivot(index="n", columns="form", values="median_pct")[WAYS].round(1).to_string()); print(t.pivot(index="n", columns="form", values="fields")[WAYS].to_string()); return t


def timechange(lang, d):
    f, a = plt.subplots(figsize=(88 * MM, 70 * MM)); f.subplots_adjust(left=.15, right=.99, top=.98, bottom=.15 if lang == "ja" else .19)
    for w, l in zip(WAYS, WNAME[lang]): z = d[d.form == w]; c, m, ls, mf = WSTY[w]; a.plot(z.n, z.median_pct, color=c, marker=m, ms=4.2, lw=1.2, ls=ls, mfc=mf, mec=c, mew=.8, label=l, clip_on=False)
    a.axhline(0, color=INK, lw=.7); a.set(xlim=(1.8, 6.2), ylim=(-25, 72), xlabel=WLAB[lang][0], ylabel=WLAB[lang][1]); a.set_xticks(range(2, 7)); a.set_yticks(range(-20, 71, 10)); tidy(a)
    a.legend(loc="upper right", frameon=False, fontsize=SZ, handlelength=3.4, borderaxespad=.1, labelspacing=.45); return f


if __name__ == "__main__":
    dA, tot = data_intime(); sB, pB = data_auto()
    for lang, t in T.items():
        plt.rcParams.update({"font.family": t["font"], "font.size": SZ, "pdf.fonttype": 42, "mathtext.fontset": "cm", "savefig.dpi": 400, "hatch.linewidth": .5})
        for name, f in (("M_intime", intime(t, dA, tot)), ("N_autoshare", autoshare(t, sB, pB)), ("N_autoshare_plain", autoshare(t, sB, pB, note=False))):
            e = "" if lang == "ja" else "_en"; f.savefig(O_ / f"{name}{e}.pdf"); f.savefig(O_ / f"{name}{e}.png", dpi=190); plt.close(f)
    dT = data_time()
    for lang, t in T.items():
        plt.rcParams.update({"font.family": t["font"], "font.size": SZ, "pdf.fonttype": 42, "mathtext.fontset": "cm", "savefig.dpi": 400})
        pass                                                    # O_timechange の図は fig_timechange.py が書く（2026-12-29。(a) 人数・(b) 収穫速度の 2 枚組に替えた）。ここは csv だけ
