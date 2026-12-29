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
The figure shows y against rho (one point per condition), with the line max{1, rho}. The errors are printed only."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.dont_write_bytecode = True
import numpy as np, pandas as pd

K = ["W", "H", "training", "spacing", "yield_x", "rate", "crate", "N", "R", "depot", "kappa", "speed", "mech_s"]; E = ("e_approx", "e_model")
B, GY, INK, AX = "#257de0", "#8c8c8c", "#191919", "#9a9a9a"; SZ = 7; MM = 1 / 25.4
XR = (.08, 40)
T = dict(ja=dict(font=["Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "IPAexGothic"], x="負荷比 ρ", y="シミュレーションの完了時間 ÷ T$_h$", sim="シミュレーション（1 点が 1 条件）", ln="max{1, ρ}"),
         en=dict(font=["Arial", "DejaVu Sans"], x="Load ratio ρ", y="Simulated completion time / T$_h$", sim="Simulation (one point per condition)", ln="max{1, ρ}"))


def values(g):
    """Print the values quoted in the paper."""
    print("conditions", len(g), "fields", g.groupby(["W", "H", "training", "spacing", "yield_x", "rate"]).ngroups, "range of rho", round(g.rho.min(), 2), round(g.rho.max(), 2))
    print("prediction error (prediction / simulation - 1). for each range of rho: conditions, then for each prediction: share within 10% [%], median of the absolute error [%], median of the error [%]")
    for lo, hi in ((0, 99), (0, .9), (.9, 1.1), (1.1, 99)):
        s = (g.rho >= lo) & (g.rho < hi); print(" rho", lo, hi, "conditions", int(s.sum()), *[f"{k} {100 * (g.loc[s, k].abs() < 10).mean():.1f} {g.loc[s, k].abs().median():.2f} {g.loc[s, k].median():+.2f}" for k in E])
    print(" range of the error", {k: (round(float(g[k].min()), 1), round(float(g[k].max()), 1)) for k in E})


def draw(lang, g):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    s = T[lang]; plt.rcParams.update({"font.family": s["font"], "font.size": SZ, "axes.unicode_minus": False, "pdf.fonttype": 42})

    def tidy(a):
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): a.spines[sp].set(linewidth=.5, color=AX)
        a.tick_params(length=2, width=.5, color=AX, pad=2); a.set_axisbelow(True); a.grid(axis="y", color="#e9e9e9", lw=.5)
    f, a = plt.subplots(figsize=(88 * MM, 59 * MM)); f.subplots_adjust(left=.15, right=.97, top=.975, bottom=.165)
    a.scatter(g.rho, g.y, s=1.2, color=B, alpha=.18, lw=0, rasterized=True, label=s["sim"]); x = np.geomspace(*XR, 200); a.plot(x, np.maximum(1, x), color=INK, lw=1.0, label=s["ln"])
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*XR); a.set_ylim(.7, 40); a.set_yticks([1, 3, 10, 30]); a.set_yticklabels(["1", "3", "10", "30"]); a.set_xticks([.1, .3, 1, 3, 10, 30]); a.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30"]); a.minorticks_off(); a.set_xlabel(s["x"]); a.set_ylabel(s["y"]); tidy(a); a.axvline(1, color=AX, lw=.5, zorder=1)
    h = a.legend(loc="upper left", bbox_to_anchor=(.0, 1.0), frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=.1, fontsize=SZ - .5, handlelength=1.6, markerscale=5)
    for lh in h.legend_handles: lh.set_alpha(1)
    return f, plt


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "figures_data" / "V_rho.csv"); assert not g.duplicated(K).any() and np.allclose(g.approx, np.maximum(1, g.rho))
    values(g)
    if sys.argv[1:] != ["values"]:
        out = Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).resolve().parent
        for lang in ("ja", "en"):
            f, plt = draw(lang, g); f.savefig(out / f"fig_rho_{lang}.pdf", dpi=300); plt.close(f)
