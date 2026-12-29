"""Figure "times at which crates are placed and arrive at the collection depot" (Eq. (2) of the paper), computed with the mathematical model only. No simulation.
usage: uv run python figures/fig_balance.py [values]
  (no argument)  print the values, compare them with figures_data/Q_balance.csv and draw figures/fig_balance_ja.pdf and figures/fig_balance_en.pdf (not kept in the repository)
  values         print the values and compare only (no drawing)
Field: 100 x 100 m hedgerow (row spacing 2.5 m, reference yield, picking rate 3.5 crates/h), 8 pickers, 20-kg crates, crates left in the row (autonomous robot with a loading mechanism),
load 2 crates, 0.5 m/s, 20 s per crate handled by the mechanism, collection depot at the corner. Number of machines: 3 and 1.
t_d(c) below is the same recursion as machine.haul (corner depot), written so that the intermediate values are kept; the last value is checked against the completion time of the model (Eq. (3), T = t_d(1))."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "model")]
import numpy as np, pandas as pd, model as L, machine as K

BASE = dict(W=100., H=100., training="vsp", spacing=2.5, yield_x=1., rate=3.5, way="mech", crate="kg20", N=8, depot="corner", kappa=2, speed=.5, mech_s=20., walk=0., u=.1, body="")
RS = (3, 1); CP, CD, INK, AX = "#257de0", "#d9601a", "#191919", "#9a9a9a"; SZ = 7; MM = 1 / 25.4
T = dict(ja=dict(font=["Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic"], x="時刻（h）", y="箱の位置 $c$（置かれた順）", put="箱が置かれる $t_{\\mathrm{p}}(c)$", got="集荷拠点に着く $t_{\\mathrm{d}}(c)$", ttl="({}) 機械 {} 台、$\\rho$ = {:.1f}", dwell="箱の滞留", late="完了時間の延び"),
         en=dict(font=["Arial", "DejaVu Sans"], x="Time (h)", y="Crate position $c$ (order placed)", put="Crate placed, $t_{\\mathrm{p}}(c)$", got="Arrives at collection depot, $t_{\\mathrm{d}}(c)$", ttl="({}) {} machine{}, $\\rho$ = {:.1f}", dwell="Crate dwell", late="Delay in completion"))


def curve(R):
    """t_p(c) and t_d(c) for R machines [h], and the values quoted in the note of the figure."""
    d = L.geo(pd.DataFrame([dict(BASE, R=R)])); Tm, _, Th, _, _, b0 = L.model(d, parts=True); g = d.iloc[0]; Th, Tm, b0 = float(Th[0]), float(Tm[0]), float(b0[0])
    a = float(g.q * g.om / g.uw + g.q * (3600 / (g.rate * 20) - g.om0 / L.U0) + L.TH)      # a = tau + t_h for crates left in the row; b0 is b at the mean distance D, the value used in the load ratio rho (Eq. (1))
    gp = float(K.gap(d)[0][0]); k, v, tm, per = float(g.k), float(g.speed), float(g.mech_s), float(g.C) / R / K.NC; c = (np.arange(K.NC) + .5) / K.NC; td = 0.; out = []
    for j in range(K.NC):                                      # Eq. (2), corner depot: D(c) = W c + L/2
        D = g.W * c[j] + g.H / 2; b = (2 * D + (k - 1) * gp) / (v * k) + 2 * tm; soon = c[j] * Th + 2 * D / v + 2 * tm; late = td + b * per; td = max(soon, late); out.append((R, c[j], c[j] * Th / 3600, td / 3600, int(late > soon)))
    td = max(td, Th + 2 * (g.W + g.H / 2) / v + 2 * tm)        # the last crate (c = 1), first term of Eq. (2)
    assert abs(td - Tm) < 1e-6 * Tm, (td, Tm)                  # same as the completion time of the model
    return pd.DataFrame(out, columns=["R", "c", "tp_h", "td_h", "waits"]), dict(R=R, C=float(g.C), a_s=a, b_s=b0, Th_h=Th / 3600, T_h=Tm / 3600, rho=g.N * b0 / (R * a), S_h=float(L.dwell(d, L.model(d, parts=True), spread=False)[0]) / 3600)


def draw(lang, cs, info):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = T[lang]; plt.rcParams.update({"font.family": t["font"], "font.size": SZ, "axes.unicode_minus": False, "pdf.fonttype": 42, "mathtext.fontset": "cm"})
    xmax = max(i["T_h"] for i in info) * 1.04; f, ax = plt.subplots(1, 2, figsize=(88 * MM, 52 * MM), sharey=True, sharex=True); f.subplots_adjust(left=.125, right=.985, top=.9, bottom=.2, wspace=.08)
    for n, (a, z, i) in enumerate(zip(ax, cs, info)):
        a.fill_betweenx(z.c, z.tp_h, z.td_h, color=CD, alpha=.13, lw=0); a.plot(z.tp_h, z.c, color=CP, lw=1.6); a.plot(z.td_h, z.c, color=CD, lw=1.4, ls=(0, (4, 1.5)))
        a.set(xlim=(0, xmax), ylim=(0, 1.12), xlabel=t["x"]); a.set_yticks([0, .5, 1]); a.set_axisbelow(True); a.tick_params(length=2, width=.5, color=AX, pad=2)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        for s in ("left", "bottom"): a.spines[s].set(linewidth=.5, color=AX)
        a.set_title(t["ttl"].format("ab"[n], i["R"], i["rho"]) if lang == "ja" else t["ttl"].format("ab"[n], i["R"], "s" if i["R"] > 1 else "", i["rho"]), loc="left", fontsize=SZ, pad=4)
    ax[0].set_ylabel(t["y"]); ax[1].tick_params(left=False); z, i = cs[1], info[1]; m = z.iloc[int(len(z) * .62)]; arrow = dict(arrowstyle="<->", color=INK, lw=.7, shrinkA=0, shrinkB=0)
    ax[1].annotate("", xy=(m.td_h, m.c), xytext=(m.tp_h, m.c), arrowprops=arrow); ax[1].text((m.tp_h + m.td_h) / 2, m.c + .03, t["dwell"], ha="center", va="bottom", fontsize=SZ - .5)
    ax[1].annotate("", xy=(i["T_h"], 1.0), xytext=(i["Th_h"], 1.0), arrowprops=arrow, annotation_clip=False); ax[1].text((i["Th_h"] + i["T_h"]) / 2, 1.03, t["late"], ha="center", va="bottom", fontsize=SZ - .5)
    h = [plt.Line2D([], [], color=CP, lw=1.4, label=t["put"]), plt.Line2D([], [], color=CD, lw=1.4, ls=(0, (4, 1.5)), label=t["got"])]; ax[0].legend(handles=h, loc="lower right", frameon=False, fontsize=SZ - .5, handlelength=2.6, borderaxespad=.2)
    return f, plt


if __name__ == "__main__":
    res = [curve(R) for R in RS]; cs = [r[0] for r in res]; info = [r[1] for r in res]
    with pd.option_context("display.precision", 10, "display.width", 200): print(pd.DataFrame(info).to_string(index=False))
    data = ROOT / "figures_data" / "Q_balance.csv"
    if data.exists():
        new, old = pd.concat(cs).round(4).reset_index(drop=True), pd.read_csv(data); same = new.shape == old.shape
        print(f"figures_data/Q_balance.csv: rows {len(old)}, computed {len(new)}, largest difference", float((new - old).abs().to_numpy().max()) if same else "shape differs")
    if sys.argv[1:] != ["values"]:
        for lang in ("ja", "en"):
            f, plt = draw(lang, cs, info); f.savefig(Path(__file__).resolve().parent / f"fig_balance_{lang}.pdf"); plt.close(f)
