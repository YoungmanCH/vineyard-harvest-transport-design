"""人の側の時間（作業者がすべての箱を満たし終える時間 T_h = C a/N + t_r + t_e の t_r・t_e と、最後の箱を運ぶ時間）。シミュレーションの結果に合わせて定めた係数は無い。
sharing・kappa: 終盤に生じる待つ時間 t_e を、作業者どうしが手伝う規則だけを取り出した過程の期待値として出す。extra: t_r + t_e と、最後の箱を運ぶ時間。"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np, fitted as M

HELPS = .7                                   # 1 人当たりの手伝いの回数（下の sharing の期待値。0.66〜0.75）


def sharing(N, U, tv, w, rng):
    """終盤の手伝いの規則だけを取り出した過程（圃場のシミュレーターは使わない）。
    N 人の残りの仕事 x ~ U(0,U)。自分の畝を終えた人は、残りの最も多い人を手伝う。取り分は 2 人が同時に終わる量 (x−w)/2。
    取り分が max(tv, w) より短ければ手伝わず、待つ。tv: 1 株を摘む時間、w: 歩く時間。返す物: 1 人当たりの待つ時間、手伝いの回数。"""
    r = rng.uniform(0, U, N); r[rng.integers(N)] = U; t = 0.; done = np.zeros(N, bool); fin = np.zeros(N); helps = 0
    while True:
        live = ~done
        if not live.any(): break
        i = np.where(live)[0][np.argmin(r[live])]; dt = r[i]; t += dt; r[live] -= dt; r[i] = 0
        others = live.copy(); others[i] = False
        j = np.where(others)[0][np.argmax(r[others])] if others.any() else -1
        if j >= 0 and (r[j] - w) / 2 >= max(tv, w): r[i] = r[j] = (r[j] + w) / 2; helps += 1
        else: done[i] = True; fin[i] = t
    return (t - fin).mean(), helps / N


def kappa(N, Ur, wr, _k={}):
    """終盤に生じる待つ時間 ÷ 1 株の時間（sharing の期待値。300 回の平均、乱数の種は固定）。Ur: 1 本の畝の株の数、wr: 歩く時間 ÷ 1 株の時間。"""
    key = (int(N), int(min(max(round(Ur / 8) * 8, 8), 200)), round(min(wr, 2.), 1))
    if key not in _k: rng = np.random.default_rng(1); _k[key] = np.mean([sharing(key[0], key[1], 1., key[2], rng)[0] for _ in range(300)]) if key[0] > 1 else 0.
    return _k[key]


def extra(g, a):
    """T_h の式の t_r + t_e [s] と、最後の箱を運ぶ時間 [s]。g は model.geo を通した表、a は作業者が 1 箱に費やす時間 [s]。
    t_r = (W + N s/2)/u + 0.7 t_a、t_a = (N s/3 + L/3)/u（1 人は 0）。t_e = kappa × 1 株の時間。"""
    v = lambda c: g[c].to_numpy(float); N, q, H, W, u = v("N"), v("q"), v("H"), v("W"), v("uw"); way = M.way_(g); over = M.tr_(g) != "vsp"
    gapv = np.where(over, 3., 1.5); vine = np.where(over, 3. * v("y") * v("spacing"), 1.5 * v("y") * v("spacing") / 2); tv = vine * a / q; w = (N * v("spacing") / 3 + H / 3) / u   # 株間 [m]、1 株（垣根は片面）の量 [kg]、1 株の時間、t_a
    walk = (W + N * v("spacing") / 2) / u + np.where(N > 1, HELPS * w, 0); idle = np.array([kappa(n, h / s, x) for n, h, s, x in zip(N, H, gapv, w / np.maximum(tv, 1e-9))]) * tv
    far = np.where(g.depot.astype(str) == "corner", W + H / 2, v("D")); sp = v("speed")                                                # 最後の畝は、隅の集荷拠点から最も遠い
    tail = np.select([np.isin(way, ["self1", "self2", "handcart"]), way == "hand", way == "follow_f1"], [(N - 1) / N * (far / u + M.TH), far / sp + 2 * M.TH, far / sp + M.TH], 0.)   # 箱を畝に置く手順・追従（機構あり）・運搬車は、式 (2) が最後の往復を含む
    return walk + idle, tail
