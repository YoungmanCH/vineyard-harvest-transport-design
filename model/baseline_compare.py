"""論文の表「提案するモデルと 3 つの式の予測が、シミュレーションと一致する割合」（figures_data/tab_baseline.csv）の、単純な容量の計算・有限の客の待ち行列・会議論文の式の行を出す。
リポジトリの最上位のフォルダで動かす。シミュレーションは実行しない。実験 1 の 1 試行ごとの記録（run_validation.py run が書く jsonl。このリポジトリには入っていない）が要る。

  python model/validate.py score <記録のフォルダ> <採点の出力のフォルダ>            先に動かす（提案するモデルの need.csv・time.csv を書く）
  python model/baseline_compare.py <記録のフォルダ> <採点の出力のフォルダ> <出力のフォルダ>

出力: baseline_table.csv（下の「表」。見出しは日本語）、baseline_need.csv（組ごとの必要台数と水準の差）、tab_baseline.csv（figures_data/tab_baseline.csv と同じ形）。

この台本は、表の値を出した時の台本の写しである。変えたのは、記録を読む所（model/validate.py の read_all を呼ぶ）、採点の関数を読む所（validate・fee・model）、提案するモデルの値を読む所
（model/validate.py score の出力の need.csv・time.csv）、出力の場所、の行だけで、(1)〜(3) の式と採点の行は変えていない。このリポジトリに無いファイルを読む 2 つの部分
（(3) を別の台本の同じ式と照らす確かめ、提案するモデルの 1 つ前の版の行）は外した。末尾に、tab_baseline.csv の形に並べ直す行を足した。
下の説明は、表の値を出した時のままで、当時の記録の場所とファイルの名前を含む。「候補 BT」は、このリポジトリの数理モデル（model/model.py）、「(4)」の値は need.csv・time.csv である。

計画書 3.22 の集計 C: 単純な容量の計算・有限の客の待ち行列・会議論文（SCIS 2026）の式・提案の式（候補 B）を、同じ採点で比べる。
新しいシミュレーションはしない。合否には使わない。3.17 の 72 圃場・3 回の記録（records/fresh_run/out3。もう採点した表）を読み直す。
  python -B baseline_compare.py     （cwd は公開リポジトリ）
記録の読み方は b407/nowait.py と同じ（cand3_run.py の、記録を読む行までをそのまま動かす）。採点は score_theory の sim_need・model_need・needs・steps をそのまま呼ぶ。

== 比べる式（2026-12-29 11:40。計算の前に、ここに書いて決めた。記録を見て係数を合わせない。結果を見てから選び直さない。出すのは 1 度だけ） ==
入力は候補 B と同じ（model.geo。model_summary 12.1・12.8）: 拠点までの道のりの平均 D ＝ (A ＋ H)/2、箱の総数 C、積載 κ、走行速度 v、歩行速度 u_w、
人が 1 箱を 1 回扱う時間 t_h ＝ 10 s、機構が 1 箱を 1 回扱う時間 t_m、作業者が自分で 1 度に運ぶ箱 k_s。
  1 箱を満たす時間   τ ＝ q ω/u_w ＋ q(3600/(20 p) − ω0/U0)          （候補 B の τ と同じ。m ＝ 1）
  1 箱の機械の時間   b ＝ 2D/(v κ) ＋ 2 t_L                         （1 往復 2D/v ＋ 積み降ろし 2 t_L κ を、積載 κ で割る。t_L は hand で t_h、mech で t_m）
  必要台数の決め方は model.need と同じ: R ＝ 1…20 の順に線を調べ、「それより多い台数でも全部守る」いちばん少ない台数。N を超える時は「無い」（0）。

 (1) 単純な容量の計算（hand・mech の両方）
     R1 ＝ ⌈ (N/τ) × (2D/v ＋ 2 t_L κ) ÷ κ ⌉ ＝ ⌈ N b/τ ⌉。完了時間 T1 ＝ C(τ ＋ t_h)/N（R によらない。運搬の待ちは入れない）。
     線: T1 ≤ 80 h（超えれば「無い」）。待ち 30 s と滞留 4 h の線は、この計算に量が無いので見ない（「運ぶ速さが箱の出る速さ以上なら、待ちも積み残しも無い」と見る計算）。N を超える時も R1 のまま。
 (2) 有限の客の待ち行列 M/M/R//N（hand だけ。作業者 N 人が客、機械 R 台が窓口。人は必ず機械を待つ）
     考える時間 τ（指数分布）、仕える時間 b（指数分布）。未完了の要求の数 k の出生死滅: λ_k ＝ (N − k)/τ、μ_k ＝ min(k, R)/b。動いている台の平均 L_b（model.queue）。
     待ち W_q ＝ N b/L_b − τ − b。完了時間 T2 ＝ C(τ ＋ t_h ＋ W_q)/N。線: W_q ≤ 30 s かつ T2 ≤ 80 h。滞留の線は量が無いので見ない。
     mech には当てられない（mech では作業者は機械を待たないので、客が窓口を待つ間は箱を出さない、というこの式の骨組みが無い）。
 (2') 参考: 開いた待ち行列 M/M/R（mech だけ。箱が客、機械が窓口。Erlang C）。(2) を mech に移す時の素直な形として 1 つだけ決めた物
     箱の到着 λ ＝ N/(τ ＋ t_h)、仕える時間 b（t_L ＝ t_m）、A ＝ λ b、ρ ＝ A/R。待ち W_q ＝ C_Erl(R, A) b/(R − A)。箱が拠点に着くまでの平均 S ＝ W_q ＋ b。
     完了時間 T2' ＝ C(τ ＋ t_h)/N ＋ S。線: ρ < 1 かつ S ≤ 4 h（滞留の線に平均を当てる）かつ T2' ≤ 80 h。
 (3) 会議論文（SCIS 2026。scis/latest/scis_ja.md の式 (1)・(4)・s(ρ)・Êff。hand だけ。予測型の配車 δ_go ＝ 0）
     T_cyc ＝ 2 d̄/v ＋ t_ex ＋ t_ul、ρ ＝ λ T_cyc/R、λ ＝ N p̂。W_q は式 (4)（(2) と同じ出生死滅）。自分で運ぶ割合 s ＝ max(0, 1 − 1/ρ)/(1 ＋ R μ_R T_carry/N)、T_carry ＝ 2 d̄/(u_w k_s) ＋ t_h。
     1 箱の収穫以外の時間 τ_np ＝ (1 − s)(W_q ＋ t_ex) ＋ s T_carry。完了時間 T3 ＝ C(τ ＋ τ_np)/N。必要台数は R*(W_max) ＝ min{R: W_q ≤ 30 s}（＋ T3 ≤ 80 h）。
     ここでの置き方: d̄ ＝ D、p̂ ＝ 1/τ、t_ex ＝ t_ul ＝ t_h、1/μ_R ＝ b。会議論文は 1 回 1 箱（κ ＝ 1）だけなので、κ ≥ 2 は往復を κ で割る（b の式）。これは Q/prior.py（12-28）の当て方と同じで、prior.scis と値が合う事を確かめる。
     mech には当てられない（会議論文は人に渡す形だけ）。
 (4) 提案の式（候補 B）: 計算し直さない。必要台数は b407/nowait_need_30.csv の model 列、完了時間は theory66/final_out/time_fresh_B.csv の e 列を読む。
採点: 必要台数は、回した台数が 3 段以上ある組で、段の差（式 − 記録）が 0（同じ水準）・絶対値 1 以下（同じか隣）・−2 以下（2 段以上少ない）・＋2 以上（2 段以上多い）。記録の必要台数は 3 回まとめ（sim_need）。
     完了時間は、hand・mech の全部の本（3 回分。台数は記録の台数）で、|式 ÷ 記録 − 1| < 0.1 の割合（score_theory.times の e と同じ。箱の数は記録の量から）。
"""
import sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path[:0] = [str(HERE.parent), str(HERE)]
if len(sys.argv) != 4: raise SystemExit(__doc__)
REC, VOUT, OUT = (Path(x) for x in sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import validate as ST, model as M
d, rows, full, tb = ST.read_all(REC); trials = [t for ts in tb.values() for t in ts]; DUE = 80 * 3600.; HOLD = 4 * 3600.; CALL = 30.


# ---------- 式 ----------
def base(g):
    x = lambda c: g[c].to_numpy(float); hand = M.way_(g) == "hand"
    tm = np.where(g.mech_s.fillna(20) > 0, g.mech_s.fillna(20), 20.).astype(float); tL = np.where(hand, M.TH, tm)
    tau = x("q") * x("om") / x("uw") + x("q") * (3600 / (x("rate") * 20) - x("om0") / M.U0)
    return dict(hand=hand, N=x("N"), C=x("C"), tau=tau, b=2 * x("D") / (x("speed") * x("k")) + 2 * tL, carry=2 * x("D") / (x("uw") * x("ks")) + M.TH)


def wq_finite(z, R):
    Lb = M.queue(z["N"], R, z["tau"] / z["b"]); return np.maximum(z["N"] * z["b"] / Lb - z["tau"] - z["b"], 0)


def erlang_c(R, A):
    """Erlang C（待つ確率）。Erlang B の漸化式から。ρ ≥ 1 は 1。"""
    R = R.astype(int); B = np.ones(len(A)); out = np.ones(len(A))
    for r in range(1, R.max() + 1):
        B = A * B / (r + A * B); rho = A / r; c = np.where(rho < 1, B / np.maximum(1 - rho * (1 - B), 1e-300), 1.); out = np.where(R == r, c, out)
    return out


def calc(g, name):
    """(完了時間 T [s], 線を守るか) を、g の R で出す。"""
    z = base(g); N, C, tau, b = z["N"], z["C"], z["tau"], z["b"]; R = np.maximum(g.R.to_numpy(float), 1)
    if name == "cap":
        T = C * (tau + M.TH) / N; return T, (R >= np.ceil(N * b / tau - 1e-9)) & (T <= DUE)
    if name == "mmrn":
        w = wq_finite(z, R); T = C * (tau + M.TH + w) / N; return T, (w <= CALL) & (T <= DUE)
    if name == "mmr":
        A = N * b / (tau + M.TH); rho = A / R; w = np.where(rho < 1, erlang_c(R, A) * b / np.maximum(R - A, 1e-12), np.inf); S = w + b; T = C * (tau + M.TH) / N + S
        return T, (rho < 1) & (S <= HOLD) & (T <= DUE)
    if name == "scis":
        w = wq_finite(z, R); rho = N * b / (R * tau); s = np.maximum(0, 1 - 1 / rho) / (1 + R * z["carry"] / (b * N)); T = C * (tau + (1 - s) * (w + M.TH) + s * z["carry"]) / N
        return T, (w <= CALL) & (T <= DUE)
    raise KeyError(name)


def need(g, name, top=20):
    N = g.N.to_numpy()
    if name == "cap":                                           # 式のまま（N を超えても R1）。期限を守れなければ「無い」
        z = base(g); T = z["C"] * (z["tau"] + M.TH) / z["N"]; return np.where(T <= DUE, np.ceil(z["N"] * z["b"] / z["tau"] - 1e-9), 0).astype(int)
    ok = np.array([calc(g.assign(R=r), name)[1] | (r > N) for r in range(1, top + 1)])
    up = np.logical_and.accumulate(ok[::-1])[::-1]; r = np.where(up.any(0), up.argmax(0) + 1, 0); return np.where(r <= N, r, 0)


WAYS = {"cap": ("hand", "mech"), "mmrn": ("hand",), "mmr": ("mech",), "scis": ("hand",)}
LABEL = {"cap": "(1) 単純な容量の計算", "mmrn": "(2) 有限の客の待ち行列 M/M/R//N", "mmr": "(2') 参考: 開いた待ち行列 M/M/R", "scis": "(3) 会議論文（SCIS 2026）", "B": "(4) 提案の式（候補 B）", "BT": "(4) 提案の式（候補 BT）"}

# ---------- 確かめ（記録を使わない） ----------
# M.queue を、出生死滅の式を別に組んだ計算と比べる（N ＝ 3・R ＝ 1・τ ＝ 600・b ＝ 200。手の計算: 重み 1, 1, 2/3, 2/9 → 和 26/9 → 動いている台 1 − 9/26 ＝ 17/26）
assert abs(M.queue(np.array([3.]), np.array([1.]), np.array([3.]))[0] - 17 / 26) < 1e-12
# Erlang C: R ＝ 1 は ρ（A ＝ 0.5 → 0.5）、R ＝ 2・A ＝ 1 は 1/3（手の計算: B(1) ＝ 1/2、B(2) ＝ 1/5、C ＝ (1/5)/(1 − 0.5 × 4/5) ＝ 1/3）
assert abs(erlang_c(np.array([1., 2.]), np.array([.5, 1.])) - np.array([.5, 1 / 3])).max() < 1e-12
# 手の計算（1 行）: 棚 100×100・畝間 4・倍率 1・収穫速度 4・hand・20 kg・N ＝ 6・隅・κ ＝ 2・v ＝ 0.5: D ＝ 100、ω ＝ ω0 → τ ＝ 900 s、b ＝ 200/1 ＋ 20 ＝ 220 s、R1 ＝ ⌈6 × 220/900⌉ ＝ ⌈1.467⌉ ＝ 2
t0 = M.geo(pd.DataFrame([dict(W=100., H=100., training="overhead", spacing=4., yield_x=1., rate=4., way="hand", crate="kg20", N=6, R=1, depot="corner", kappa=2, speed=.5, mech_s=20., walk=0., u=.1, body="")]))
z0 = base(t0); assert abs(z0["tau"][0] - 900) < 1e-9 and abs(z0["b"][0] - 220) < 1e-9 and need(t0, "cap")[0] == 2, (z0, need(t0, "cap"))
# 同じ行の (2): N ＝ 6、τ/b ＝ 900/220。R ＝ 6 では待ち 0（窓口が客の数だけ在る）
assert abs(wq_finite(z0, np.array([6.]))[0]) < 1e-6
print("確かめ: M.queue（手の計算 17/26）・Erlang C（1/2、1/3）・容量の計算（τ 900 s、b 220 s、2 台）・R ＝ N で待ち 0 が合った")

# ---------- 必要台数 ----------
q0 = ST.sim_need(d); need0 = M.need; res = {}; keep = {}
for name in WAYS:
    M.need = lambda g, c=None, _n=name, **k: need(g, _n)
    try: mneed = ST.F.need_table(trials)
    finally: M.need = need0
    q = q0.copy(); q["model"] = [mneed[ST.gkey(r)] for r in q.to_dict("records")]; q["st"] = [ST.steps(r, v, a) for r, v, a in zip(q.Rs, q.model, q.sim)]; keep[name] = q
b = pd.read_csv(VOUT / "need.csv"); assert len(b) == len(q0) and all((b[c].astype(str).values == q0[c].astype(str).values).all() for c in ("way", "crate", "depot")) and (b.N.values == q0.N.values).all() and (b.kappa.values == q0.kappa.values).all() and np.allclose(b[["W", "H", "spacing", "yield_x", "rate"]].values, q0[["W", "H", "spacing", "yield_x", "rate"]].values)
qb = q0.copy(); qb["model"] = b.model.values; qb["st"] = [ST.steps(r, v, a) for r, v, a in zip(qb.Rs, qb.model, qb.sim)]
print("確かめ: 候補 BT の段の差を数え直した値と need.csv の st の違う組", int((qb.st.values != b.st.values).sum()), "・記録の必要台数の違う組", int((qb.sim.fillna(-1).values != b.sim.fillna(-1).values).sum()))
keep["BT"] = qb; WAYS["BT"] = ("hand", "mech")

# ---------- 完了時間 ----------
h = d[d.way.isin(["hand", "mech"])].copy(); h["C"] = h.total_kg / np.where(h.crate == "kg10", 10., 20.); g = M.geo(h); Tsim = g.makespan_s.to_numpy(float); te = {}
for name in ("cap", "mmrn", "mmr", "scis"): te[name] = pd.Series(calc(g, name)[0] / Tsim - 1, index=g.index)
tbc = pd.read_csv(VOUT / "time.csv", usecols=["way", "exp", "i", "e"]); tbc = tbc[tbc.way.isin(["hand", "mech"])]
kb = g[["exp", "i"]].merge(tbc, on=["exp", "i"], how="left", validate="1:1"); assert kb.e.notna().all() and len(kb) == len(g); te["BT"] = pd.Series(kb.e.values, index=g.index)

# ---------- 表 ----------
out = []; allq = []
for name in ("cap", "mmrn", "mmr", "scis", "BT"):
    q = keep[name]; z = q[q.Rs.map(len) >= 3]
    for way in ("hand", "mech", "合わせて"):
        ws = ("hand", "mech") if way == "合わせて" else (way,)
        if not all(w in WAYS[name] for w in ws): out.append(dict(式=LABEL[name], 運び方=way, 組="当てられない")); continue
        x = z[z.way.isin(ws)]; e = te[name][g.way.isin(ws).to_numpy()]
        out.append(dict(式=LABEL[name], 運び方=way, 組=len(x), 同じ水準=(x.st == 0).mean(), 同じか隣=(x.st.abs() <= 1).mean(), 少なく2段以上=(x.st <= -2).mean(), 多く2段以上=(x.st >= 2).mean(), 少なく言う=(x.st < 0).mean(), 多く言う=(x.st > 0).mean(), **ST.machine_error(x),
                        本=len(e), 完了時間10pct以内=(e.abs() < .1).mean(), 完了時間の符号つき中央pct=100 * e.median(), 完了時間の絶対の中央pct=100 * e.abs().median()))
    allq.append(q[["model", "st"]].rename(columns={"model": f"model_{name}", "st": f"st_{name}"}))
t = pd.DataFrame(out); pd.set_option("display.width", 250); print("\n== 表（3.19 の新しい 72 圃場・3 回まとめ）\n" + t.round(3).to_string(index=False))
t.to_csv(OUT / "baseline_table.csv", index=False)
pd.concat([q0.assign(n_levels=q0.Rs.map(len))] + allq, axis=1).to_csv(OUT / "baseline_need.csv", index=False)
print("\n== 内訳（必要台数。同じ水準・同じか隣・2 段以上少ない）")
for name in ("cap", "mmrn", "mmr", "scis", "BT"):
    z = keep[name]; z = z[(z.Rs.map(len) >= 3) & z.way.isin(WAYS[name])]
    for col in ("crate", "depot", "kappa"):
        print(f"\n{LABEL[name]} × {col}\n" + z.groupby(["way", col]).st.agg(組="size", 同じ=lambda s: (s == 0).mean(), 隣まで=lambda s: (s.abs() <= 1).mean(), 少なく2段=lambda s: (s <= -2).mean(), 多く2段=lambda s: (s >= 2).mean()).round(3).to_string())

# ---------- figures_data/tab_baseline.csv と同じ形（このリポジトリで足した。上の表 t から行と列を選び、名前を英語にするだけ。値は変えない。台数の誤差の 6 列は validate.machine_error） ----------
EQ = {LABEL["cap"]: "Capacity calculation", LABEL["mmrn"]: "Finite-source queue (M/M/R//N)", LABEL["scis"]: "Conference-paper equation", LABEL["BT"]: "Proposed model"}; PR = {"hand": "handed", "mech": "placed", "合わせて": "both"}
p = t[t.式.isin(list(EQ)) & (t.組.astype(str) != "当てられない") & ((t.運び方 != "合わせて") | (t.式 == LABEL["BT"]))]
pd.DataFrame(dict(equation=p.式.map(EQ), procedure=p.運び方.map(PR), sets=p.組, same=p.同じ水準, same_or_adjacent=p.同じか隣, fewer_by_2_or_more=p.少なく2段以上, fewer=p.少なく言う, more=p.多く言う, sets_with_both=p.両方に在る組, mean_abs_error=p.平均絶対誤差, within_1_machine=p.一台以内, feasibility_agrees=p.有無の一致, sets_with_model=p.式に在る組, constraints_met=p.制約を満たす, trials=p.本, time_within_10pct=p.完了時間10pct以内)).to_csv(OUT / "tab_baseline.csv", index=False)
