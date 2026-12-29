"""Figure "relation between the load ratio and the completion time" (procedure in which crates are placed in the row), drawn from the aggregated table figures_data/V_rho.csv. No simulation.
usage: uv run python figures/fig_rho.py [values | OUTDIR]
  (no argument)  print the values and draw figures/fig_rho_ja.pdf and figures/fig_rho_en.pdf (not kept in the repository)
  values         print the values only (no drawing)
  OUTDIR         print the values and draw the two files into the directory OUTDIR
figures_data/V_rho.csv: one row per condition (mean of three replicates) of the procedure in which crates are placed in the row in the 72 validation fields of Experiment 1.
  W, H, training, spacing, yield_x, rate, crate, N, R, depot, kappa, speed, mech_s   the condition (field, pickers, machines, collection depot, load, travel speed, time of the mechanism per crate)
  rho        load ratio obtained with the mathematical model
  y          simulated completion time / T_h (T_h obtained with the mathematical model)
  approx     max{1, rho}
  e_approx   error of the approximation max{1, rho} T_h [%] = 100 x (prediction / simulated completion time - 1)
  e_model    error of the mathematical model [%], same definition
(a) y against rho, with the line max{1, rho}.  (b) the two errors against rho; points are conditions, lines are the median and the quartiles in each band of rho
(NB bands of equal width on the logarithmic scale; bands with at least MIN conditions). The vertical axis of (b) is cut at YLO and YHI %; the number of points outside is printed."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.dont_write_bytecode = True
import numpy as np, pandas as pd

K = ["W", "H", "training", "spacing", "yield_x", "rate", "crate", "N", "R", "depot", "kappa", "speed", "mech_s"]; E = ("e_approx", "e_model")
B, GY, INK, AX, GD, BD = "#257de0", "#8c8c8c", "#191919", "#9a9a9a", "#4a4a4a", "#0b3f8a"; SZ = 7; MM = 1 / 25.4      # GD, BD: colours of the lines of the bands, dark enough on the grey and blue points
XR = (.08, 40); YLO, YHI = -30, 52; NB = 52; MIN = 50
T = dict(ja=dict(font=["Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic"], x="負荷の比 ρ", y="シミュレーションの完了時間 ÷ T$_h$", sim="シミュレーション（1 点が 1 条件）", ln="max{1, ρ}", e="予測の誤差（%）", ap="簡単な近似式  max{1, ρ} T$_h$", mo="数理モデル", med="線：ρ の帯ごとの中央値（太）と四分位（細）"),
         en=dict(font=["Arial", "DejaVu Sans"], x="Load ratio ρ", y="Simulated completion time / T$_h$", sim="Simulation (one point per condition)", ln="max{1, ρ}", e="Prediction error (%)", ap="Simple approximation  max{1, ρ} T$_h$", mo="Mathematical model", med="Lines: median (thick) and quartiles (thin) in each band of ρ"))


def values(g):
    """Print the values quoted in the paper and return the bands of rho used for the lines of (b)."""
    print("conditions", len(g), "fields", g.groupby(["W", "H", "training", "spacing", "yield_x", "rate"]).ngroups, "range of rho", round(g.rho.min(), 2), round(g.rho.max(), 2))
    print("prediction error (prediction / simulation - 1). for each range of rho: conditions, then for each prediction: share within 10% [%], median of the absolute error [%], median of the error [%]")
    for lo, hi in ((0, 99), (0, .9), (.9, 1.1), (1.1, 99)):
        s = (g.rho >= lo) & (g.rho < hi); print(" rho", lo, hi, "conditions", int(s.sum()), *[f"{k} {100 * (g.loc[s, k].abs() < 10).mean():.1f} {g.loc[s, k].abs().median():.2f} {g.loc[s, k].median():+.2f}" for k in E])
    print(" points outside %d to %d%% (above, below)" % (YLO, YHI), {k: (int((g[k] > YHI).sum()), int((g[k] < YLO).sum())) for k in E}, " range of the error", {k: (round(float(g[k].min()), 1), round(float(g[k].max()), 1)) for k in E})
    eb = np.geomspace(*XR, NB + 1); b = pd.Series(np.digitize(g.rho, eb) - 1, index=g.index); assert b.between(0, NB - 1).all()
    q = g.groupby(b)[list(E)].quantile([.25, .5, .75]).unstack(); nb = g.groupby(b).size(); q = q[nb >= MIN]; xb = np.sqrt(eb[:-1] * eb[1:])[q.index]
    print(" bands used for the lines", len(q), "/", NB, " bands left out (fewer than", MIN, "conditions)", int((nb < MIN).sum()) + NB - len(nb))
    return xb, q


def draw(lang, g, xb, q):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import patheffects as PE
    s = T[lang]; plt.rcParams.update({"font.family": s["font"], "font.size": SZ, "axes.unicode_minus": False, "pdf.fonttype": 42}); HALO = [PE.Stroke(linewidth=2.2, foreground="white"), PE.Normal()]

    def tidy(a):
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): a.spines[sp].set(linewidth=.5, color=AX)
        a.tick_params(length=2, width=.5, color=AX, pad=2); a.set_axisbelow(True); a.grid(axis="y", color="#e9e9e9", lw=.5)
    f, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(88 * MM, 108 * MM), gridspec_kw=dict(height_ratios=[1, 1.05])); f.subplots_adjust(left=.15, right=.97, top=.985, bottom=.09, hspace=.09)
    a.scatter(g.rho, g.y, s=1.2, color=B, alpha=.18, lw=0, rasterized=True, label=s["sim"]); x = np.geomspace(*XR, 200); a.plot(x, np.maximum(1, x), color=INK, lw=1.0, label=s["ln"])
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*XR); a.set_ylim(.7, 40); a.set_yticks([1, 3, 10, 30]); a.set_yticklabels(["1", "3", "10", "30"]); a.minorticks_off(); a.set_ylabel(s["y"]); tidy(a)
    h = a.legend(loc="upper left", bbox_to_anchor=(.07, 1.0), frameon=False, fontsize=SZ - .5, handlelength=1.6, markerscale=5)
    for lh in h.legend_handles: lh.set_alpha(1)
    for y0 in (-10, 10): b.axhline(y0, color=INK, lw=.4, ls=(0, (4, 2)), zorder=3)
    b.axhline(0, color=AX, lw=.5, zorder=1); b.axvline(1, color=AX, lw=.5, zorder=1); a.axvline(1, color=AX, lw=.5, zorder=1)
    for k, c, cd, z, lab in (("e_approx", GY, GD, 2, s["ap"]), ("e_model", B, BD, 2.5, s["mo"])):
        b.scatter(g.rho, g[k], s=1.2, color=c, alpha=.22, lw=0, rasterized=True, zorder=z, label=lab); b.plot(xb, q[(k, .5)], color=cd, lw=1.1, zorder=6, path_effects=HALO)
        for v in (.25, .75): b.plot(xb, q[(k, v)], color=cd, lw=.5, zorder=5, path_effects=[PE.Stroke(linewidth=1.3, foreground="white"), PE.Normal()])
    b.set_ylim(YLO, YHI); b.set_yticks(range(-30, 41, 10)); b.set_xticks([.1, .3, 1, 3, 10, 30]); b.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30"]); b.minorticks_off(); b.set_xlabel(s["x"]); b.set_ylabel(s["e"]); tidy(b)
    h = b.legend(loc="upper left", bbox_to_anchor=(.07, 1.0), frameon=False, fontsize=SZ - .5, handlelength=1.6, markerscale=5, title=s["med"], title_fontsize=SZ - .5, alignment="left")
    for lh in h.legend_handles: lh.set_alpha(1)
    for ax_, t in ((a, "(a)"), (b, "(b)")): ax_.text(.012, .975, t, transform=ax_.transAxes, ha="left", va="top", fontsize=SZ)
    f.align_ylabels([a, b]); return f, plt


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "figures_data" / "V_rho.csv"); assert not g.duplicated(K).any() and np.allclose(g.approx, np.maximum(1, g.rho))
    xb, q = values(g)
    if sys.argv[1:] != ["values"]:
        out = Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).resolve().parent
        for lang in ("ja", "en"):
            f, plt = draw(lang, g, xb, q); f.savefig(out / f"fig_rho_{lang}.pdf", dpi=300); plt.close(f)
