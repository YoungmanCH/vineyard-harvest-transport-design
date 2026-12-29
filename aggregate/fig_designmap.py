"""運搬ロボットの性能と必要台数の図（T_designmap。計画書 3.24）。records/exp4_rerun/sim_map_speed_load.csv（実験 4 の回し直しの記録から score_exp4.py が出したシミュレーションの必要台数）から描く。シミュレーションは回さない。
usage: fig_designmap.py → T_designmap{,_en}.pdf/.png
 折れ線 1 枚（荷役機構を備える場合 ＝ mech、箱を畝に置く手順）。横軸 積載量（1〜10 箱）、縦軸 1 圃場当たりの必要台数（6 圃場の平均。水準 1・2・3・5・8 台）、線 走行速度（0.3・0.5・1.0・1.5 m/s）。8 人・20 kg・隅・混雑を扱わない。
 8 台でも制約を満たせない圃場が在る条件（sim_need ＝ 0）は、点を描かない。hand（荷役機構なし）の値は print だけ（図にしない）。"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, fig_ch6 as F; plt = F.plt; O_ = F.O_; Q = F.Q
m = pd.read_csv(Q / "sim_map_speed_load.csv"); V = sorted(m.speed.unique()); L = sorted(m.load.unique())
assert len(m) == 480 and m.sim_need.notna().all() and m.groupby(["way", "speed", "load"]).farm.nunique().eq(6).all() and V == [.3, .5, 1., 1.5] and L == list(range(1, 11))
COL = ["#8fb0d8", "#5b93d6", "#2a6fc2", "#123f7a"]; MK = ["o", "s", "^", "D"]   # 走行速度の順に 1 色の濃淡。印でも区別する
def mean(w, v):
    g = m[(m.way == w) & (m.speed == v)].groupby("load").sim_need; return (g.sum() / 6).where(g.apply(lambda z: (z == 0).sum()) == 0).loc[L]   # sim_need ＝ 0 の圃場が在る条件は出さない
for v in V: print("hand", v, mean("hand", v).round(2).tolist())
T = dict(ja=dict(font="Hiragino Sans", x="積載量（箱）", y="必要台数（台／圃場）", lg="走行速度"),
         en=dict(font="Arial", x="Load capacity (crates)", y="Required machines per field", lg="Travel speed"))
for lang in ("ja", "en"):
    s = T[lang]; plt.rcParams.update({"font.family": s["font"], "font.size": F.SZ, "axes.unicode_minus": False, "pdf.fonttype": 42})
    f, a = plt.subplots(figsize=(88 * F.MM, 52 * F.MM)); f.subplots_adjust(left=.115, right=.985, top=.97, bottom=.2)
    for v, c, k in zip(V, COL, MK):
        y = mean("mech", v); a.plot(L, y, "-", color=c, lw=1.3, marker=k, ms=3, label=f"{v:g} m/s")
        if lang == "ja": print("mech", v, y.round(2).tolist())
    a.set_xticks(L); a.set_xlim(.5, 10.5); a.set_ylim(0, 6); a.set_yticks(range(0, 7)); a.set_xlabel(s["x"]); a.set_ylabel(s["y"]); F.tidy(a)
    a.legend(title=s["lg"], loc="upper right", ncol=2, frameon=False, fontsize=F.SZ - .5, title_fontsize=F.SZ - .5, columnspacing=1.2, handlelength=1.8, alignment="left")
    for e in ("pdf", "png"): f.savefig(O_ / f"T_designmap{'' if lang == 'ja' else '_en'}.{e}", dpi=300)
    plt.close(f)
