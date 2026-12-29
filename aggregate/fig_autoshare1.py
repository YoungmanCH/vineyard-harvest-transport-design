"""自動化の費用が最小となる圃場の割合の図の、1 段幅・1 枚の版（N_autoshare1。計画書 3.30）。fig_ch6.py の N_autoshare の (a) と同じ値・線・凡例。(b) は描かない。シミュレーションは回さない。
usage: fig_autoshare1.py → N_autoshare1{,_en}.pdf/.png"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ch6 as F; plt = F.plt
s, _ = F.data_auto(); gs = sorted(x for x in s.g.unique() if x >= 0); s = s[s.fee_robot.isin(F.FEES)]
for lang, t in F.T.items():
    plt.rcParams.update({"font.family": t["font"], "font.size": F.SZ, "pdf.fonttype": 42, "mathtext.fontset": "cm", "savefig.dpi": 400})
    f, a = plt.subplots(figsize=(88 * F.MM, 58 * F.MM)); f.subplots_adjust(left=.125, right=.975, top=.97, bottom=.2)
    for g, (c, m, ls) in zip(gs, F.LINE): z = s[s.g == g]; a.plot(z.fee_robot, z.share_pct, color=c, marker=m, ms=3.4, lw=1.1, ls=ls, mec="white", mew=.4, label=t["ha"].format(z.area.iloc[0]))
    z = s[s.g == -1]; a.plot(z.fee_robot, z.share_pct, color=F.INK, marker="o", ms=3, lw=1.8, label=t["all"], zorder=5)
    a.set(xscale="log", xlim=(43, 3500), ylim=(-3, 103), xlabel=t["fee"], ylabel=dict(ja="圃場条件の割合（%）", en="Share of field scenarios (%)")[lang]); a.set_xticks(F.FEES, ["" if x in (150, 750, 1500) else f"{x:,}" for x in F.FEES]); a.set_xticks([], minor=True); a.set_yticks(range(0, 101, 20)); F.tidy(a)
    a.legend(loc="upper right", frameon=False, fontsize=F.SZ - .3, handlelength=3.2, title=t["area"], title_fontsize=F.SZ - .3, alignment="left", borderaxespad=.1, labelspacing=.4)
    e = "" if lang == "ja" else "_en"; f.savefig(F.O_ / f"N_autoshare1{e}.pdf"); f.savefig(F.O_ / f"N_autoshare1{e}.png", dpi=220); plt.close(f)
