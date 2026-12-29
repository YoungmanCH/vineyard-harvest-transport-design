"""機械の側の式。シミュレーションの結果に合わせて定めた係数は無い（数値は、配車の規則と圃場の寸法から出した物だけ）。
gap: 1 往復の中で続けて積む 2 つの箱の間の距離 g（b(c) の式）。haul・mech_dwell: 箱を畝に置く手順（と追従〔機構あり〕・運搬車）の、箱が集荷拠点に着く時刻 t_d(c)（式 (2)）と、箱の滞留時間の最大値 S（式 (4)）。
hand（trip・kernel・kernel2・kernel_fl・kernel3・nodes・share）: 機械に箱を渡す手順の、作業者が 1 箱に費やす時間 a・機械が運ぶ箱の割合 f・作業者が機械を待つ時間 t_w（b_h の式）。"""
import hashlib, math, sys
from pathlib import Path
from statistics import NormalDist
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np, fitted as M

_Q = np.linspace(.0005, .9995, 400); _Z = np.array([NormalDist().inv_cdf(float(x)) for x in _Q])         # 正規分布の分位点（積分用）
_NQ = (np.arange(24) + .5) / 24                                 # 畝の進みの積分点


def fold(d):
    """位相のずれ（畝の本数で数える）を 0〜1 に折る。蛇行なので周期は 2、対称。"""
    d = np.abs(d) % 2.; return np.where(d > 1, 2 - d, d)


def along(sig_max, cross):
    """2 人の作業者が同じ時刻にいる所の間を、機械が畝に沿って走る距離の期待値 ÷ 畝の長さ。
    仮定: 全員が同じ端から同時に始め、蛇行して進む。2 人の位相のずれ δ は平均 0・標準偏差 σ の正規分布で、σ は進んだ畝の数に比例して 0 から sig_max まで増える（時間で平均）。
    ずれ δ（0〜1 に折った値）の時の距離は、畝を横断できる時 δ − δ²/2、横断できない時（端を回る）(1 ＋ δ²)/2。"""
    sm = np.atleast_1d(np.asarray(sig_max, float)).ravel(); cr = np.broadcast_to(np.atleast_1d(np.asarray(cross, bool)).ravel(), sm.shape)
    key, inv = np.unique(np.stack([sm, cr.astype(float)], 1), axis=0, return_inverse=True); out = np.zeros(len(key))        # 同じ値の行は 1 度だけ数える（結果は変わらない。配列を小さく保つ）
    for i in range(0, len(key), 512):
        s = key[i:i + 512, 0][:, None, None] * _NQ[:, None]; d = fold(s * _Z); out[i:i + 512] = np.where(key[i:i + 512, 1][:, None, None] > 0, d - d * d / 2, (1 + d * d) / 2).mean((-1, -2))
    return out[np.asarray(inv).ravel()].reshape(np.shape(sig_max))


def gap(g):
    """b(c) の式の g: 1 往復の中で続けて積む 2 つの箱の間の距離 [m]（箱を畝に置く手順）。箱は置かれた順に運ぶので、続く 2 箱は別の作業者の箱。返す物: g、区画の幅の方向の分、畝に沿う方向の分。
    幅の方向: N 人が隣り合う N 個の収穫の単位（棚仕立ては畝、垣根仕立ては片面＝畝間の半分 s'）に並ぶ時の、2 人の間の距離の平均 (N＋1) s'/3。区画の幅 W で頭を打つ（集荷拠点を移す場合も同じ）。
    畝に沿う方向: along。進み具合の差は、収穫速度の変動係数 c_v ×（1 箱の時間のうち果房を摘む時間の割合）。1 人が摘む畝の数は rows/N。作業者が 1 人の場合は、同じ畝の次の箱までの距離 q ω。"""
    N = g.N.to_numpy(float); over = (M.tr_(g) != 'vsp'); cross = M.tr_(g) == 'overhead'; H = g.H.to_numpy(float); s = g.spacing.to_numpy(float)
    p = np.where(over, s, s / 2); lat = np.minimum((N + 1) * p, g.W.to_numpy(float)) / 3 * (N > 1)
    pick = g.q * (3600 / (g.rate * 20) - g.om0 / M.U0); a = g.q * g.om / g.uw + pick + M.TH; ue = g.u.fillna(M.OWN).to_numpy(float) * (pick / a).to_numpy(float)
    sig = np.sqrt(2) * ue * (g.rows / g.N).to_numpy(float)
    al = along(sig, cross) * H
    one = (g.q * g.om).to_numpy(float)
    return np.where(N > 1, lat + al, one), lat, al


_SP = (np.arange(5) + .5) / 5                                   # 作業者の組の幅の中の、箱の位置の積分点
NC = 96                                                        # 式 (2) の c の区間の数


def haul(g, tp_end, gp=None):
    """式 (2): 箱を畝に置く手順の、箱が集荷拠点に着く時刻 [s]。返す物: 最後の箱が着く時刻 t_d(1)（式 (3) の完了時間 T）、b(c) の平均、t_d(c) − t_p(c) の最大。
    箱 c（0〜1。置かれた順）が置かれる時刻 t_p(c) ＝ c × tp_end（一定の速さ）。箱 c の運搬に要る機械の時間は、b(c) ＝ (2D(c) ＋ (k−1) g)/(v k) ＋ 2 t_m。
    t_d(c) ＝ max( t_p(c) ＋ 2D(c)/v ＋ 2 t_m,  t_d(c−Δc) ＋ b(c) C Δc/R )。
    D(c) は、箱の場所から「運ぶ時点の集荷拠点」までの距離。箱の場所は、幅の方向に 0 から W へ進み、畝の中は平均 L/2。集荷拠点が隅の場合は、幅の方向の位置 ＋ L/2。
    移す場合は、集荷拠点が、作業者が今いる帯の真ん中の前に在る。運ぶのが遅れると、箱は後ろの帯に残り、集荷拠点は先へ進むので、距離が増える。箱は、作業者の組の幅 S の中に一様に在るとする。"""
    c = (np.arange(NC) + .5) / NC; W, H = g.W.to_numpy(float), g.H.to_numpy(float); corner = (g.depot.astype(str) == 'corner').to_numpy()
    B = np.minimum(5000 / H, W); nb = np.maximum(np.round(W / B), 1); k = g.k.to_numpy(float); v = g.speed.to_numpy(float)
    tm = np.where(g.mech_s.fillna(20) > 0, g.mech_s.fillna(20), 20.); gp = gap(g)[0] if gp is None else np.asarray(gp, float)
    S = np.minimum((g.N.to_numpy(float) - 1) * np.where(M.tr_(g) != 'vsp', g.spacing, g.spacing / 2).astype(float), W)
    per = (g.C / g.R).to_numpy(float) / NC; te = np.asarray(tp_end, float); td = np.zeros(len(g)); bs = np.zeros(len(g)); dw = np.zeros(len(g))
    for j in range(NC):
        def dist(now):                                          # 時刻 now に運ぶ時の、集荷拠点までの距離
            front = np.minimum(np.maximum(now, c[j] * te) / te, 1 - 1e-9); xd = (np.floor(front * nb) + .5) * W / nb
            lat = sum(np.abs(W * c[j] + S * s - xd) for s in _SP) / len(_SP)            # 集荷拠点は、最も手前の作業者がいる帯の真ん中
            return np.where(corner, W * c[j], lat) + H / 2
        D0 = dist(c[j] * te); soon = c[j] * te + 2 * D0 / v + 2 * tm       # 直ちに運ぶ場合（式 (2) の第 1 項）
        D1 = dist(td); late = td + ((2 * D1 + (k - 1) * gp) / (v * k) + 2 * tm) * per       # 運搬を待つ場合（式 (2) の第 2 項）
        bs += np.where(late > soon, (2 * D1 + (k - 1) * gp) / (v * k) + 2 * tm, (2 * D0 + (k - 1) * gp) / (v * k) + 2 * tm) / NC; td = np.maximum(soon, late); dw = np.maximum(dw, td - c[j] * te)
    lat1 = sum(np.abs(W + S * s - (nb - .5) * W / nb) for s in _SP) / len(_SP); D_last = np.where(corner, W, lat1) + H / 2           # 最後の箱（c = 1）の D。集荷拠点を移す場合は、最後の帯の真ん中の前から
    td = np.maximum(td, te + 2 * D_last / v + 2 * tm)                   # t_d(1) は、c = 1 の式 (2) の第 1 項より早くならない（上の繰り返しは区間の中央の c までなので、最後の箱を足す）
    return td, bs, dw


CHUNK = 4096                                                    # 1 度に解く行の数（計算の都合。結果は変わらない）
NX, NY = 12, 8                                                  # 集荷拠点までの距離の点: 進み 12 点 × 畝の中の位置 8 点


def _emax(lo, hi, d):
    """Y が lo〜hi の一様の時の、max(Y, d) の平均と、(d − Y)^+ の平均。"""
    w = np.maximum(hi - lo, 1e-9); a = np.clip(d, lo, hi)
    return (d * (a - lo) + (hi * hi - a * a) / 2) / w, (a - lo) * (d - (lo + a) / 2) / w


def trip(V, To, d, t, eps, kap, one, own):
    """b_h の式の 1 往復。集荷拠点を出るのが V 秒遅れている時の、(1 往復で運ぶ箱の数 m, 機械の時間, 待つ時間の合計)。
    箱の受け渡しが済んでから次の作業者の満杯までの秒を Y とする。Y が 2 To ＋ t 以下なら、集荷拠点に戻らず、次の作業者へ向かう（確率 π。下の p）。
    集荷拠点から出る機械がほかにある時（one が偽）: Y ＝ To − V ＋ U ε（U は 0〜1 の一様。ε ＝ a/N は満杯の間隔。先の To 秒の分は、集荷拠点の機械がもう向かっている）。
    ほかに無い時（one が真。1 台の時と、集荷拠点に空きの機械が無い間）: 次の作業者は「次に満杯になる人」そのもの。満杯の間隔を 0〜2ε の一様と置き（2 人で位相が独立なら厳密。平均は ε）、Y ＝ 間隔 − V − t。
    m ＝ (1 − π^k)/(1 − π)。機械の時間 ＝ 2 To ＋ 2 t m ＋ (m − 1) E[max(Y, d)]。待つ時間の合計 ＝ V ＋ (m − 1) E[(d − Y)^+]。戻らずに来た機械を待つ時間も、自ら運ぶ時間 own まで。
    To: 集荷拠点から作業者までの走行時間 t_o、d: 作業者から次の作業者へ移る秒、t: 箱を扱う時間 t_h、kap: 積載量 k。"""
    lo = np.where(one, -V - t, To - V); wd = np.where(one, 2 * eps, eps); p = np.clip((2 * To + t - lo) / np.maximum(wd, 1e-9), 0, 1); lead, late = _emax(lo, lo + p * wd, d)
    m = np.where(p < 1 - 1e-9, (1 - p**kap) / np.maximum(1 - p, 1e-9), kap); ww = V + (m - 1) * late
    return m, 2 * To + 2 * t * m + (m - 1) * lead, V + np.minimum(ww - V, (m - 1) * own)


def kernel(N, R, kap, To, d, t, base, own, one, it=20):
    """機械に箱を渡す手順の、集荷拠点までの距離が一定の時の釣り合い。返す物: 作業者が 1 箱に費やす時間 a・機械が運ぶ箱の割合 f・待つ時間の平均 t_w・遅れ V・機械が 1 箱の運搬に要する時間 b_h。
    配車の規則（src/sim_rt/policy.py の _early_plan・_match と transport_choice.py）から:
     (1) 集荷拠点で待つ機械は、相手が満杯になる時刻にちょうど着くように出る（集荷拠点から作業者まで To 秒）。
     (2) 配車は、最も早く着ける空きの機械を選ぶ。1 箱を受け取って荷台に空きのある機械が選ばれ、次に満杯になる作業者が「集荷拠点に寄ってからでは間に合わない」なら、集荷拠点に戻らず、その作業者の所へ向かって待つ。
     (3) 満杯で機械が割り当てられていない作業者は、受け渡しが終わる見込みが、自ら運ぶ時間 own より遅ければ、自ら運ぶ。
    釣り合い: 機械が 1 箱に使える時間 x ＝ R a/N。遅れ V ＝ 0 で b_h ≤ x なら、作業者は機械を待たない。足りなければ b_h ＝ x となる V を解く（V が増えると、機械が次の作業者の所で待つ時間が減る。2 分法）。
    V を own まで伸ばしても足りなければ、自ら運ぶ作業者が出る。機械が運ぶ箱の割合 f ＝ x ÷ b_h。この時の 1 箱めの待つ時間は、own から次の満杯までの秒（平均 a/N の指数分布で近似）を引いた値。
    a ＝ base ＋ f t_w ＋ (1 − f) own（base ＝ τ ＋ t_h）。a は ε と x に入るので、反復で解く。one は trip の説明のとおり（1 人の時は、次の満杯は自分の次の箱なので、偽にする）。"""
    one = one & (N > 1); a = base.copy(); f = np.ones_like(a); w = np.zeros_like(a); V = np.zeros_like(a); bb = np.zeros_like(a)
    for _ in range(it):
        eps = a / N; x = R * a / N
        lo, hi = np.zeros_like(a), own.copy()                       # 遅れは、自ら運ぶ時間 own まで
        for _ in range(30):
            mid = (lo + hi) / 2; m, tt, ww = trip(mid, To, d, t, eps, kap, one, own); up = tt / m > x; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        V = (lo + hi) / 2; m, tt, ww = trip(V, To, d, t, eps, kap, one, own); bb = tt / m
        m0, t0, w0 = trip(np.zeros_like(a), To, d, t, eps, kap, one, own); ok = t0 / m0 <= x; V = np.where(ok, 0., V); ww = np.where(ok, 0., ww); m = np.where(ok, m0, m); bb = np.where(ok, t0 / m0, bb)
        over = bb > x * (1 + 1e-6)                                  # 遅れを own まで伸ばしても足りない: 自ら運ぶ作業者が出る
        f = np.where(over, x / bb, 1.); lam = N / a
        first = np.where(over, own - (1 - np.exp(-lam * own)) / lam, V); w = np.where(over, (first + (ww - V)) / m, ww / m)
        a_new = base + f * w + (1 - f) * own; a = .5 * a + .5 * a_new
    return a, f, w, V, bb


def kernel2(N, R, kap, To, d, t, base, own):
    """作業者から次の作業者への移動 d が、集荷拠点からの To より長く、機械が 2 台以上（積載量 2 以上）の時を分ける。次の作業者へは、荷台に空きのある機械（d 秒）より、集荷拠点の機械（To 秒）の方が早く着く。
    配車は早く着く機械を選ぶので、集荷拠点に空きの機械がある間は 1 箱ずつの往復になる（1 箱の機械の時間 bs ＝ 2 To ＋ 2 t）。これで足りれば待つ時間は 0。
    足りない分だけ、集荷拠点に空きの機械が無い時間ができ、その間は作業者から作業者へ続けて回る（1 箱の機械の時間 bc、待つ時間 wc。kernel の one を真にした解）。
    2 つの時間の割合 θ は、機械の時間の収支 θ bc ＋ (1 − θ) bs ＝ R a/N から決まる。待つ時間 ＝ θ wc。続けて回っても足りない時（θ ＝ 1）は、その解をそのまま使う。"""
    one = R <= 1; a1, f1, w1, V1, b1 = kernel(N, R, kap, To, d, t, base, own, one); far = (d > To) & (R > 1) & (kap > 1)
    if not far.any(): return a1, f1, w1, V1, b1
    ac, fc, wc, Vc, bc = kernel(N, R, kap, To, d, t, base, own, np.ones_like(one)); bs = 2 * To + 2 * t; a = base.copy(); th = np.zeros_like(a)
    for _ in range(30): th = np.clip((bs - R * a / N) / np.maximum(bs - bc, 1e-9), 0, 1); a = .5 * a + .5 * (base + th * wc)
    full = th >= 1 - 1e-6; pick = lambda mixv, cv, v1: np.where(far, np.where(full, cv, mixv), v1)
    return pick(base + th * wc, ac, a1), pick(np.ones_like(a), fc, f1), pick(th * wc, wc, w1), pick(np.zeros_like(a), Vc, V1), pick(th * bc + (1 - th) * bs, bc, b1)


_LG = np.array([math.lgamma(i) if i > 0 else np.inf for i in range(4096)])   # lgamma の表（整数の所）。人数・台数は整数なので、表を引く（値は math.lgamma と同じ。速くするためだけ）
_lg = lambda x: _LG[np.asarray(x).astype(int)] if np.all(np.asarray(x) == np.floor(x)) and np.max(x) < len(_LG) and np.min(x) > 0 else np.vectorize(math.lgamma)(x)


def tailbin(n, p, k):
    """P(Bin(n, p) ≥ k)。n・k は行ごと、p は (行, 点)。k が整数でない時は、前後の整数の間を線形に補う（箱の数の違う往復が混ざる分）。"""
    n = np.asarray(n, float); kf = np.floor(k); th = (k - kf)[:, None]; p = np.clip(p, 1e-12, 1 - 1e-12); lp, lq = np.log(p), np.log1p(-p)
    cdf = np.zeros_like(p); lo = np.ones_like(p); hi = np.ones_like(p)
    for j in range(int(n.max()) + 1):
        logc = _lg(n + 1) - math.lgamma(j + 1) - _lg(np.maximum(n - j, 0) + 1); cdf = cdf + np.where((j <= n)[:, None], np.exp(logc[:, None] + j * lp + (n[:, None] - j) * lq), 0.)
        lo = np.where((kf == j + 1)[:, None], 1 - cdf, lo); hi = np.where((kf == j)[:, None], 1 - cdf, hi)
    lo = np.where((kf > n)[:, None], 0., lo); hi = np.where((kf + 1 > n)[:, None], 0., hi); hi = np.where((kf + 1 <= 0)[:, None], 1., hi)
    return np.clip((1 - th) * lo + th * hi, 0, 1)


def kernel_fl(N, R, kap, To, d, t, base, own, it=8, ns=12):
    """箱が満杯になる時刻のばらつきによる遅れ（集荷拠点までの距離が一定の時）。kernel は、満杯の間隔が揃っている時の式。作業者ごとに速さが違うので、長い間には満杯の時刻は互いにずれる。
    位相が独立で一様と置くと、長さ s の間の、ほかの N − 1 人の満杯の数は 2 項分布 Bin(N − 1, s/a)。
    機械は、満載の往復の最後の箱を受け取ってから c0 ＝ 2 To ＋ (k ＋ 1) t 秒の間、次の作業者の所に居られない。ある作業者の満杯に機械が x 秒より遅れるのは、その前の c0 − x 秒の間に、ほかの作業者の満杯が k1 ＝ k (R − 1) ＋ 1 回以上あり、その前の往復も満載だった時。
    遅れの平均 ＝ ∫_0^{c0} P(Bin(N − 1, s/a) ≥ k1) × P(前の往復が満載) ds。上限は own。d が To より長い時は、往復は 1 箱ずつ（c0 ＝ 2 To ＋ 2 t、k1 ＝ R）で、遅れは d ＋ t まで（前の作業者の所から機械が来る）。
    near ＝ 作業者から次の作業者への移動 d が、集荷拠点からの To 以下（荷台に空きのある機械が、次の作業者へ向かう）。"""
    u = (np.arange(ns) + .5) / ns; a = base.copy(); n1 = N - 1; near = (d <= To) | (R <= 1) | (kap < 2); om = 2 * To + t                 # 1 台だけの時は、集荷拠点に空きの機械が無いので、いつも次の作業者へ向かう
    c0 = 2 * To + (np.where(near, kap, 1.) + 1) * t; k1 = np.where(near, kap * (R - 1) + 1, R); top = np.minimum(np.minimum(c0, own), np.where(near, np.inf, d + t))
    for _ in range(it):
        pg = 1 - (1 - np.clip(om / a, 0, 1)) ** n1; m = np.where(near, np.where(pg < 1 - 1e-9, (1 - pg**kap) / np.maximum(1 - pg, 1e-9), kap), 1.)
        s = c0[:, None] - top[:, None] * u[None]; T1 = tailbin(n1, s / a[:, None], k1)                     # 前の c0 − x 秒に、ほかの作業者の満杯が k1 回以上
        q = np.clip((kap - 1)[:, None] * om[:, None] / np.maximum(a[:, None] - s, 1e-9), 0, 1)
        s2 = np.clip((d + t)[:, None] - top[:, None] * u[None], 0, None)                                        # 遠い時: 前の作業者の所から来る機械（d ＋ t 秒）も間に合わない ＝ 前の d ＋ t − x 秒にも満杯がある
        far2 = T1 - (1 - np.clip(s2 / a[:, None], 0, 1)) ** n1[:, None] * tailbin(n1, (s - s2) / np.maximum(a[:, None] - s2, 1e-9), k1)
        T1 = np.where(near[:, None], T1, np.clip(far2, 0, 1))
        T2 = np.where(near[:, None], tailbin(np.maximum(n1 - k1, 0), q, kap - 1), 1.)                      # その前の往復が満載だった（残りの作業者のうち k−1 人の満杯が、その前の (k−1)(2 To ＋ t) 秒にある）
        V = (T1 * T2).mean(1) * top; busy = tailbin(n1, (c0 / a)[:, None], np.where(near, kap * (R - 2) + 1, R - 1))[:, 0]
        D1 = np.minimum(t + d, a); E2 = D1 - (a / N) * (1 - (1 - D1 / a) ** N); W = V / m + (m - 1) / m * busy * np.minimum(E2 / np.maximum(pg, 1e-9), own); a = .5 * a + .5 * (base + W)
    return a, W, V, m, busy


def kernel3(N, R, kap, To, d, t, base, own):
    """収支の式（kernel2）と、ばらつきの式（kernel_fl）の、待つ時間の大きい方。1 台の時は、kernel が間隔のばらつきをもう含むので、ばらつきの式は 2 台以上だけ。"""
    a, f, w, V, bb = kernel2(N, R, kap, To, d, t, base, own); w2 = np.where(R > 1, kernel_fl(N, R, kap, To, d, t, base, own)[1], 0.); up = w2 > w
    return np.where(up, base + f * w2 + (1 - f) * own, a), f, np.maximum(w, w2), V, bb


def nodes(g, nx=NX, ny=NY):
    """機械に箱を渡す手順の、集荷拠点までの距離 D ＝ 幅の方向の距離 ＋ 畝の中の位置 の点（nx × ny 個、重みは等しい）[m]。
    作業者の組の幅: N 人は隣り合う畝（垣根仕立ては片面）に 1 人ずつ入る。幅 S ＝ (N − 1) s'（s' は棚仕立てで畝間、垣根仕立てで畝間の半分。W まで）。最も手前の作業者は、進み c（0〜1）とともに 0 から W − S へ進む。
    集荷拠点の幅の方向の位置: 隅は 0。移す場合は、最も手前の作業者がいる帯の真ん中（帯の数 ＝ 面積 ÷ 0.5 ha の四捨五入。src/sim_rt/depot.py の target_x）。
    幅の方向の距離は、組の中の平均（機械は全員の所を回るので）。畝の中の位置は 0〜L の一様。"""
    c = (np.arange(nx) + .5) / nx; W, H, N = (g[k].to_numpy(float)[:, None] for k in ('W', 'H', 'N')); p = np.where(M.tr_(g) != 'vsp', g.spacing, g.spacing / 2).astype(float)[:, None]
    S = np.minimum((N - 1) * p, W); lowx = c[None] * (W - S); nb = np.clip(np.round(W * H / 5000), 1, None); B = W / nb; corner = (g.depot.astype(str) == 'corner').to_numpy()[:, None]
    dep = np.where(corner, 0., (np.floor(lowx / B) + .5) * B); X = np.zeros_like(lowx); nmax = int(N.max())
    for j in range(nmax): X += np.where(j < N, np.abs(lowx + j * S / np.maximum(N - 1, 1) - dep), 0.)
    X /= N; y = (np.arange(ny) + .5) / ny
    return (X[:, :, None] + H[:, :, None] * y[None, None, :]).reshape(len(g), -1)


_LAST = {}                                                      # hand の、最も新しい 1 回の入力の鍵と答え（速くするためだけ）


def hand(g, tau, gp):
    """機械に箱を渡す手順の、作業者が 1 箱に費やす時間 a・機械が運ぶ箱の割合 f・作業者が機械を待つ時間の平均 t_w [s]。
    作業者の組は、1 本の畝に何十分〜何時間もかけて進むので、集荷拠点からの距離 D は、機械の 1 往復（数分）に比べてゆっくり変わる。そこで、D ごとに釣り合い（kernel3）を解き、圃場の中の D の分布（nodes）で平均する。a と f は単純な平均、t_w は f の重みで平均。
    作業者から次の作業者への移動 d: 幅の方向の分 lat と、畝に沿う方向の分 al ＝ gp − lat。畝を横断できない圃場（横断できない棚仕立て・垣根仕立て）では、隣の畝の作業者へ行くのに畝の端を回るので、
    畝の中の位置 y（0〜1）の所では、近い方の端まで往復 2 min(y, 1 − y) L。畝に沿う方向の分（平均）に、この形 4 min(y, 1 − y)（平均 1）を掛ける。横断できる棚仕立ては、位置によらない。
    最後に、有限の客の待ち行列による順番待ち（share）と比べ、待つ時間の大きい方を使う。tau: 1 箱を満たす時間 τ [s]、gp: 続けて積む 2 つの箱の間の距離 g [m]（gap）。"""
    v = lambda c: g[c].to_numpy(float); n = len(g); a, f, W = (np.zeros(n) for _ in range(3)); tau = np.broadcast_to(np.asarray(tau, float), (n,)); gp = np.broadcast_to(np.asarray(gp, float), (n,))
    N, R, k, sp, own1 = v('N'), np.maximum(v('R'), 1), v('k'), v('speed'), v('uw') * v('ks'); tr = M.tr_(g); cross = np.asarray(tr == 'overhead')
    wide = np.where((g.depot.astype(str) == 'corner').to_numpy(), g.W, 2 * g.A).astype(float); p = np.where(np.asarray(tr != 'vsp'), g.spacing, g.spacing / 2).astype(float)
    lat = np.minimum((N + 1) * p, wide) / 3 * (N > 1); al = np.maximum(gp - lat, 0); y = (np.arange(NY) + .5) / NY; sy = np.tile(4 * np.minimum(y, 1 - y), NX)[None]
    key = hashlib.sha1(b''.join(np.ascontiguousarray(z, dtype=float).tobytes() for z in (N, R, k, sp, own1, tau, gp, cross, wide, p, v('W'), v('H'), g.depot.astype(str) == 'corner'))).digest()
    if _LAST.get('key') == key: return tuple(z.copy() for z in _LAST['out'])   # 同じ行をもう 1 度聞かれた時は、前の答えを返す。値は変わらない
    for i in range(0, n, CHUNK):
        s = slice(i, i + CHUNK); D = nodes(g.iloc[s]); col = lambda z: z[s][:, None] * np.ones_like(D); d = (lat[s][:, None] + al[s][:, None] * np.where(cross[s][:, None], 1., sy)) / sp[s][:, None]
        o = kernel3(col(N).ravel(), col(R).ravel(), col(k).ravel(), (D / sp[s][:, None]).ravel(), d.ravel(), M.TH, col(tau + M.TH).ravel(), (2 * D / own1[s][:, None]).ravel())
        aa, ff, ww = (z.reshape(D.shape) for z in o[:3]); a[s] = aa.mean(1); f[s] = ff.mean(1); W[s] = (ff * ww).sum(1) / np.maximum(ff.sum(1), 1e-9)
    bq = (2 * v('D') + (k - 1) * gp) / (sp * k) + 2 * M.TH; own = 2 * v('D') / own1; aq, fq, wq = share(N, R, tau + M.TH, own, bq); up = wq > W       # 順番待ちとの大きい方
    W = np.where(up, wq, W); a = np.where(up, tau + M.TH + f * W + (1 - f) * own, a)
    _LAST.update(key=key, out=(a.copy(), f.copy(), W.copy())); return a, f, W


def share(N, R, base, own, b):
    """有限の客の待ち行列による順番待ち。kernel は、機械の時間の収支が揃っている時の式で、遅れを 1 往復の最初の 1 箱だけに付ける。実際には、空いた機械は最も急ぐ作業者へ行くので、機械が出払っている間の遅れは、その間に満杯になる全員に広がる。
    これを、N 人・R 台の待ち行列（客は有限。機械が 1 箱に使う時間は平均 b の指数分布、作業者が箱を満たす時間は平均 base の指数分布）で数える。待つ作業者が R ＋ own R / b 人を超える時（待つ時間の見込みが、自ら運ぶ時間 own を超える時）は、自ら運ぶ。
    b は、満載の往復の 1 箱当たりの機械の時間 (2 D ＋ (k − 1) g) ÷ (v k) ＋ 2 t_h。返す物: 作業者が 1 箱に費やす時間 a、機械が運ぶ箱の割合 f、機械が運んだ箱の平均の待つ時間 w。"""
    N, R = N.astype(int), R.astype(int); top = np.minimum(N, R + np.floor(own * R / b).astype(int)); m = int(top.max()); n = np.arange(m + 1)[None]
    act = N[:, None] - np.maximum(n - R[:, None], 0); live = n <= top[:, None]; bal = np.zeros(len(N))
    for _ in range(80):
        cyc = base + bal * own; lp = np.zeros((len(N), m + 1))
        for j in range(1, m + 1): lp[:, j] = lp[:, j - 1] + np.log(np.maximum(act[:, j - 1], 1) / cyc * b / np.minimum(j, R))
        lp = np.where(live, lp, -np.inf); p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); arr = (p * act)
        new = np.where(top < N, arr[np.arange(len(N)), top] / arr.sum(1), 0.); bal = .5 * (bal + new)
    a = N * (base + bal * own) / arr.sum(1); q = (p * np.maximum(n - R[:, None], 0)).sum(1); return a, 1 - bal, q * a / (N * np.maximum(1 - bal, 1e-9))


def mech_dwell(g, Th, gp=None):
    """式 (4): 箱を畝に置く手順の、箱の滞留時間の最大値 S [s] ＝ max_c[t_d(c) − t_p(c)] ＋ k × b(c) の平均（1 往復の初めに積んだ箱は、その往復の終わりまで集荷拠点に着かない）。"""
    td, bb, dw = haul(g, Th, gp); return dw + g.k.to_numpy(float) * bb
