"""Earlier version of the model, with four coefficients fitted to simulation results. The equations of the paper are in model.py; this file is used for comparison and for the parts shared with model.py (field geometry, constants, dwell-time estimates of the other means of transport).

入力の列: W・H（区画の幅・畝の長さ [m]）、training、spacing（畝間 [m]）、yield_x（反収の倍率）、rate（収穫速度 [箱/h]、20 kg の箱に換算）、way（運び方）、crate、
N（人数）、R（台数）、depot、kappa（ロボットの積載 [箱]）、speed（走行速度 [m/s]）、mech_s（機構が 1 箱を 1 回扱う時間 [s]）、walk（歩行速度 [m/s]。0 は 0.79）、body（混雑ありの機体。空は混雑なし）、u（収穫速度の個人差）。
C（箱の総数）が無ければ、圃場の条件から出す。
"""
import numpy as np, pandas as pd
U0, TH, OWN = .79, 10., .10                                  # 基準の歩行速度 [m/s]、人が 1 箱を 1 回扱う時間 [s]、収穫速度の個人差
COEF = dict(gamma=.84, theta=4.9, eta=1.9, beta=7.3)          # 係数は 4 つだけ
CART = {"overhead": 1 / 6, "overhead_nocross": 1 / 2, "vsp": 1 / 3}   # 運搬車の止まる所までの道の、畝の向きの分（畝の長さに掛ける。幾何の値で、合わせていない）
tr_ = lambda d: d.training.astype(str).to_numpy()
way_ = lambda d: np.array(d.way.astype(str).to_numpy(), dtype=str)


def geo(d):
    """圃場と設計から決まる量を足す。"""
    d = d.copy(); tr = tr_(d); over = tr != "vsp"
    d["q"] = np.where(d.crate.astype(str) == "kg10", 10., 20.); d["y"] = np.where(over, 1.6, 1.3) * d.yield_x
    d["rows"] = np.floor(d.W / d.spacing + 1e-9) * np.where(over, 1, 2)                 # 収穫の単位の数（棚は畝、垣根は片面）
    if "C" not in d: d["C"] = np.floor(d.W / d.spacing + 1e-9) * d.spacing * d.H * d.y / d.q
    corner = (d.depot.astype(str) == "corner").to_numpy()
    d["A"] = np.where(corner, d.W, np.minimum(5000 / d.H, d.W) / 2); d["far"] = d.A + d.H   # 道のり x+y の、x の上限（移す形は帯の半分）と、いちばん遠い道
    d["D"] = d.far / 2
    d["uw"] = np.where(d.walk > 0, d.walk, U0)
    d["om"] = np.where(over, 1, 2) / (d.y * d.spacing); d["om0"] = np.where(over, 1 / (1.6 * 4), 2 / (1.3 * 2.5))
    d["g"] = np.minimum(d.N * d.spacing, np.where(corner, d.W, 2 * d.A)) / 3 + np.where(tr == "overhead", d.H / 3, 2 * d.H / 3)
    d["dc"] = np.array([CART[t] for t in tr]) * d.H + np.minimum(d.N * d.spacing, d.W) / 4
    k = np.where(way_(d) == "handcart", np.where(d.q == 10, 5, 4), np.where(np.char.startswith(way_(d), "cart"), np.where(d.q == 10, 10, 5), d.kappa))
    d["k"] = k.astype(float); d["ks"] = np.where((way_(d) == "self2") | ((way_(d) == "hand") & (d.q == 10)), 2., 1.)
    return d


def model(d, c=None, m=None, parts=False, kind="D"):
    """完了時間 [s]。m は収穫速度の平均の引き（無ければ 1 ＝ 予測）。kind: D 前の版の式（4 つの係数）、C 単純な式、Q 有限の客の待ち行列（人は必ずロボットを待つ）。
    parts=True は、時間 T・ロボットの割合 f・人の側 Th・機械の側 Tm・ロボットが運んだ箱の平均の待ち w [s]・1 箱の機械の時間 b。"""
    c = c or COEF; way = way_(d); m = 1. if m is None else np.asarray(m, float); C, N, k, u, v, D, q, ks = (d[x].to_numpy(float) for x in ("C", "N", "k", "uw", "speed", "D", "q", "ks")); R = np.maximum(d.R.to_numpy(float), 1)
    gam, th = (0., 0.) if kind == "C" else (c["gamma"], c["theta"]); g = d.g.to_numpy(float); tm = np.where(d.mech_s.fillna(20) > 0, d.mech_s.fillna(20), 20.)
    tau = q * d.om.to_numpy() / u + q * (3600 / (d.rate.to_numpy(float) * 20) - d.om0.to_numpy() / U0) / m; base = tau + TH; n = len(d)
    a, b, Tm, f, w = base.copy(), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    i = np.isin(way, ["self1", "self2", "handcart"]); a[i] += (2 * D / (u * np.where(way == "handcart", k, ks)))[i]
    i = way == "follow_f1"; a[i] += (2 * D / (v * k))[i]
    i = way == "follow_f2"; ng = np.where(base <= tm, k, np.minimum((2 * D / v + tm * k) / np.maximum(base - tm, 1e-9), k)); b2 = 2 * D / (v * k) + 2 * tm; a[i] = (tau + ng / k * TH)[i]; b[i] = b2[i]; Tm[i] = (C * b2 / N)[i]
    i = way == "mech"; bm = (2 * D + (k - 1) * gam * g) / (v * k) + 2 * tm; b[i] = bm[i]; Tm[i] = (C * bm / R)[i]
    i = np.char.startswith(way, "cart"); a[i] += (2 * d.dc.to_numpy() / u)[i]; bc = 2 * D / (v * k) + 2 * TH; b[i] = bc[i]; Tm[i] = (C * bc)[i]
    i = way == "hand"
    if i.any():
        s = lambda x: np.asarray(x)[i]; bh = lambda far: (2 * far + (s(k) - 1) * gam * s(g)) / (s(v) * s(k)) + 2 * TH
        if kind == "D":                                        # 前の版の式: 待つより速ければ自分で運ぶ。節約の割合 S は、負荷の比 ρ ＝ N b/(R a) だけで決まる
            own = 2 * s(D) / (s(u) * s(ks)); bb = bh(s(D)); e = c["eta"] * np.sqrt(s(R)); lo, hi = s(base), s(base) + own
            for _ in range(50):
                ah = (lo + hi) / 2; rho = s(N) * bb / (s(R) * ah); up = s(base) + own * (1 - 1 / (1 + rho**e)) > ah; lo = np.where(up, ah, lo); hi = np.where(up, hi, ah)
            S = 1 / (1 + rho**e); F = (1 + rho**e)**(-1 / e); a[i] = ah; f[i] = F; w[i] = own * np.maximum(1 - S / F, 0); b[i] = bb
        else:
            f[i] = 1.; b[i] = bh(s(D))
            if kind == "C": Tm[i] = s(C) * b[i] / s(R)
            else: L = queue(s(N), s(R), s(base) / b[i]); a[i] = s(N) * b[i] / L; w[i] = a[i] - s(base)       # L は動いている台の数
    Th = C * a / N + th * (N - 1) / N * (d.W + d.H).to_numpy(float) / u; hi = np.maximum(Th, Tm); e = c["beta"]
    T = np.where(Tm > 0, hi if kind == "C" else hi * ((Th / hi)**e + (Tm / hi)**e)**(1 / e), Th)
    return (T, f, Th, Tm, w, b) if parts else T


def queue(N, R, x):
    """有限の客の待ち行列（M/M/R//N）で、動いている台の平均の数。x = 考える時間 ÷ 仕える時間。"""
    N, R = N.astype(int), R.astype(int); top = N.max(); lp = np.zeros((len(N), top + 1))
    for j in range(1, top + 1): lp[:, j] = np.where(j <= N, lp[:, j - 1] + np.log(np.maximum(N - j + 1, 1) / (np.minimum(j, R) * x)), -np.inf)
    p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return (p * np.minimum(np.arange(top + 1)[None], R[:, None])).sum(1)


def slowest(N, u=OWN, _s={}):
    """N 人の速さの平均 ÷ いちばん遅い人の速さの、平均的な値（対数正規。種は固定）。"""
    for n in np.unique(N):
        if (n, u) not in _s: s = np.sqrt(np.log(1 + u * u)); x = np.exp(np.random.default_rng(0).normal(0, s, (20000, int(n)))); _s[n, u] = (x.mean(1) / x.min(1)).mean() if u > 0 else 1.
    return np.array([_s[n, u] for n in N])


def dwell(d, out):
    """箱が拠点に着くまでの最大の時間 [s]。畝に置く形と運搬車は前の版の式、ほかは、移動の時間・積載量の分の箱が満杯になる時間・T と T_h の差からの見積もり。"""
    T, f, Th, Tm, w, b = out; way = way_(d); k = d.k.to_numpy(); N, R, C = (d[x].to_numpy(float) for x in ("N", "R", "C")); far = np.where(d.depot.astype(str) == "corner", d.W + d.H, 50 + d.H); walk, run = far / U0, far / .5
    one = T * N / C * slowest(d.N.to_numpy()); two = np.where(d.q == 10, one, 0); pile = np.maximum(T - Th, 0) + 2 * k * b
    ride = (k - 1) * T * R / np.maximum(f * C, 1) + w + run + two
    return np.select([way == "self1", way == "self2", way == "handcart", way == "follow_f1", way == "follow_f2", way == "hand"], [walk, walk + one, (k - 1) * one + walk, (k - 1) * one + run, np.maximum((k - 1) * one + run, pile), np.maximum(ride, walk + two)], pile)


def inside(d, out):
    """適用範囲。入力と式の値だけで決まる: ①人数が収穫の単位の数以下 ②拠点を移し機構が積む形は、機械の側の時間が人の側の 1.1 倍以下 ③混雑を入れる時、畝間 2.3 m 未満の垣根の追従 F1 と機構は外 ④個人差 0 の機構は外。"""
    T, f, Th, Tm, w, b = out; way = way_(d); mech = way == "mech"; body = (d.body.fillna("").astype(str) != "").to_numpy()
    return (d.rows >= d.N).to_numpy() & ~(mech & (d.depot.astype(str) == "move").to_numpy() & (Tm > 1.1 * Th)) & ~(body & (tr_(d) == "vsp") & (d.spacing < 2.3).to_numpy() & np.isin(way, ["mech", "follow_f1"])) & ~(mech & (d.u.fillna(OWN) == 0).to_numpy())


def need(d, c=None, tmax=80., smax=4., wmax=30., kind="D", top=20):
    """必要台数 R*: 1 台から順に試し、それより多い台数でも線を守る、いちばん少ない台数。人に渡す形は、頼んだ箱の待ちの上限も wmax [s] 以下。無ければ 0。"""
    ok = []
    for r in range(1, top + 1):
        x = d.assign(R=r); o = model(x, c, parts=True, kind=kind); ok.append((o[0] <= tmax * 3600) & (dwell(x, o) <= smax * 3600) & ((way_(x) != "hand") | (o[4] <= wmax)) | (r > d.N.to_numpy()))
    ok = np.array(ok); all_up = np.logical_and.accumulate(ok[::-1])[::-1]; r = np.where(all_up.any(0), all_up.argmax(0) + 1, 0); return np.where(r <= d.N, r, 0)
