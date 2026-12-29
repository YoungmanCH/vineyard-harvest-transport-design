"""人・機械負荷比に基づく運搬設計モデル。圃場の条件と設計から、収穫の完了時間 T、箱の滞留時間の最大値 S、必要台数 R* を出す。シミュレーションの結果に合わせて定めた係数は無い。
論文の式の番号: (1) 負荷の比 ρ ＝ N b/(R a)、(2) 箱が集荷拠点に着く時刻 t_d(c)・(3) 完了時間 T ＝ t_d(1)・(4) 滞留時間 S（machine.py）、(5) 必要台数 R*（下の need）、(6) 損益分岐料金 φ*（fee.py）。番号の無い式: τ（下の model）・T_h（human.py）、b(c)・b_h（machine.py）。式と関数の対応は EQUATIONS.md。

入力の列: W・H（区画の幅・畝の長さ [m]）、training、spacing（畝間 [m]）、yield_x（収量の倍率）、rate（収穫速度 [箱/h]、20 kg の箱に換算）、way（運搬手段）、crate、
N（人数）、R（台数）、depot、kappa（積載量 [箱]）、speed（走行速度 [m/s]）、mech_s（機構が 1 箱を 1 回扱う時間 [s]）、walk（歩行速度 [m/s]。0 は 0.79）、body（混雑ありの機体。空は混雑なし）、u（収穫速度の変動係数）。

  import sys; sys.path.insert(0, "model"); import model as M
  d = M.geo(表); T, f, Th, Tm, w, b = M.model(d, parts=True); S = M.dwell(d, (T, f, Th, Tm, w, b)); R = M.need(d)
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np, fitted as M, human as HU, machine as K
from fitted import U0, TH, OWN, CART, tr_, way_, geo, queue, slowest     # 圃場と設計から決まる量・定数は、前の版（fitted.py）と共通

ZD = 2.0                                                         # 滞留時間を上限と比べる時に見込む、収穫速度の平均のばらつき c_v/√N の倍率


def model(d, c=None, m=None, parts=False, kind="D"):
    """完了時間 T [s]。d は geo を通した表。m は、収穫速度の平均（平均を 1 とした値。無ければ 1）。kind が "D" でない時（比較用の式 C・Q）は fitted.py の式。
    parts=True は (T, f, Th, Tm, w, b): 完了時間、機械が運ぶ箱の割合 f（機械に箱を渡す手順）、作業者がすべての箱を満たし終える時間 T_h、機械の側の時間 C b/R、作業者が機械を待つ時間 t_w、距離の平均 D における b。"""
    if kind != "D": return M.model(d, c, m, parts, kind)
    g = d; way = M.way_(g); m = 1. if m is None else np.asarray(m, float); v = lambda k: g[k].to_numpy(float)
    C, N, k, u, sp, D, q, ks = (v(x) for x in ('C', 'N', 'k', 'uw', 'speed', 'D', 'q', 'ks')); R = np.maximum(v('R'), 1)
    tm = np.where(g.mech_s.fillna(20) > 0, g.mech_s.fillna(20), 20.).astype(float)
    tau = q * v('om') / u + q * (3600 / (v('rate') * 20) - v('om0') / M.U0) / m; base = tau + M.TH; a = base.copy(); gp = K.gap(g)[0]       # τ の式
    i = np.isin(way, ['self1', 'self2', 'handcart']); a[i] += (2 * D / (u * np.where(way == 'handcart', k, ks)))[i]
    i = way == 'follow_f1'; a[i] += (2 * D / (sp * k))[i]
    i = way == 'follow_f2'; ng = np.where(base <= tm, k, np.minimum((2 * D / sp + tm * k) / np.maximum(base - tm, 1e-9), k)); a[i] = (tau + ng / k * M.TH)[i]
    i = np.char.startswith(way, 'cart'); a[i] += (2 * v('dc') / u)[i]
    hand = way == 'hand'; f, w, b, Tm = (np.zeros(len(g)) for _ in range(4))
    if hand.any():
        a[hand], f[hand], w[hand] = K.hand(g[hand], np.broadcast_to(tau, (len(g),))[hand], gp[hand])       # b_h の式
    ex, tail = HU.extra(g, a); Th = C * a / N + ex; T = Th.copy()                                          # T_h の式
    for sel, Rr, gg, t1 in ((way == 'mech', None, gp, None), (way == 'follow_f2', N, 0 * gp, None), (np.char.startswith(way, 'cart'), 1 + 0 * N, 0 * gp, M.TH + 0 * tm)):
        if sel.any():                                                                                      # 式 (2)・(3)。追従（機構あり）は R = N・g = 0、運搬車は R = 1・g = 0・t_m → t_h
            s = g[sel]
            if Rr is not None: s = s.assign(R=Rr[sel])
            if t1 is not None: s = s.assign(mech_s=t1[sel])
            T[sel] = K.haul(s, Th[sel], gg[sel])[0]
    T = T + tail                                                                                           # 最後の箱を運ぶ時間
    if not parts: return T
    i = way == "mech"; b[i] = ((2 * D + (k - 1) * gp) / (sp * k) + 2 * tm)[i]; Tm[i] = (C * b / R)[i]       # b(c) の式の、距離の平均 D における値（式 (1) の ρ に使う b）
    i = way == "follow_f2"; b[i] = (2 * D / (sp * k) + 2 * tm)[i]; Tm[i] = (C * b / N)[i]
    i = np.char.startswith(way, "cart"); b[i] = (2 * D / (sp * k) + 2 * M.TH)[i]; Tm[i] = (C * b)[i]
    if hand.any(): bb = (2 * D + (k - 1) * gp) / (sp * k) + 2 * M.TH; b[hand] = bb[hand]
    return T, f, Th, Tm, w, b


def dwell(d, out, spread=True):
    """箱の滞留時間の最大値 S [s]。out は model(d, parts=True)。箱を畝に置く手順は式 (4)、ほかの運搬手段は fitted.dwell の見積もり。
    spread=True（上限と比べる時の値）は、箱を畝に置く手順で、収穫速度のばらつきを見込む:
    ① N 人の収穫速度の平均は、c_v/√N だけばらつく（c_v は果房を摘む時間にだけ掛かるので、τ ＋ t_h のうち摘む時間の割合 φ を掛ける）。その ZD 倍だけ速い場合の T_h/(1 ＋ ZD c_v φ/√N) を、式 (2) に入れる。
    ② g の畝に沿う方向の分を、作業者の位置のずれが一様の時の値にする。畝を横断できる棚仕立ては E[δ − δ²/2] ＝ 1/3、それ以外は E[(1 ＋ δ²)/2] ＝ 2/3 に、畝の長さ L を掛ける（作業者が 2 人以上の場合）。
    spread=False は、式 (4) そのまま。"""
    s = np.asarray(M.dwell(d, out), float).copy(); i = M.way_(d) == "mech"
    if i.any():
        g = d[i].copy(); N = g.N.to_numpy(float); Th = np.asarray(out[2], float)[i]
        if not spread: s[i] = K.mech_dwell(g, Th)
        else:
            pick = g.q * (3600 / (g.rate * 20) - g.om0 / M.U0); a = g.q * g.om / g.uw + pick + M.TH; ue = g.u.fillna(M.OWN).to_numpy(float) * (pick / a).to_numpy(float)
            gp = K.gap(g); alu = np.where(M.tr_(g) == "overhead", 1 / 3, 2 / 3) * g.H.to_numpy(float)
            s[i] = K.mech_dwell(g, Th / (1 + ZD * ue / np.sqrt(N)), np.where(N > 1, gp[1] + alu, gp[0]))
    return s


def inside(d, out=None):
    """適用範囲: 作業者の人数が、収穫する畝（垣根仕立てでは畝の片面）の数以下。"""
    return (d.rows >= d.N).to_numpy()


def need(d, c=None, tmax=80., smax=4., wmax=30., kind="D", top=20):
    """式 (5) の必要台数 R*: 1 台から順に試し、その台数以上のすべての台数で制約（完了時間 tmax [h]・滞留時間 smax [h]）を満たす、最小の台数。機械に箱を渡す手順は、作業者が機械を待つ時間も wmax [s] 以下。無ければ 0。"""
    ok = []
    for r in range(1, top + 1):
        x = d.assign(R=r); o = model(x, c, parts=True, kind=kind); ok.append((o[0] <= tmax * 3600) & (dwell(x, o) <= smax * 3600) & ((way_(x) != "hand") | (o[4] <= wmax)) | (r > d.N.to_numpy()))
    ok = np.array(ok); all_up = np.logical_and.accumulate(ok[::-1])[::-1]; r = np.where(all_up.any(0), all_up.argmax(0) + 1, 0); return np.where(r <= d.N, r, 0)
