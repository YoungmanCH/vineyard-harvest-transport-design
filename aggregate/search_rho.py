"""2 つの追加の集計（A 必要台数の探し方、B 負荷の比と滞留）。新しいシミュレーションはしない。既存の記録を読むだけ。

読む物（どれも書き換えない）
  records/theory66/new_out/time_new_BT.csv   検証用の 72 圃場の 1 試行 1 行（177,744 行）。シミュレーションの値と、数理モデル（式 BT）の mT・mTh・mTm・mb
  records/theory66/new_out/need_new_BT.csv   採点が出した必要台数の表（Rs・ok・sim・model・st）。model（式の必要台数）はここから取る
  records/theory_run/score_theory.py         sim_need・need_level・steps を import して、そのまま使う（必要台数の数え方の正本）
  公開リポジトリの run_final_a.py             ROBOTS・BIG_ROBOTS（計画した台数の水準）を読むだけ
  model.py（records/theory66/v2/common.py 経由）  定数 TH・U0 を読むだけ（a ＝ τ ＋ t_h を出すため）

出す物（records/review/ の下）
  search_rho_A_groups.csv      A: 組ごとの 1 行（水準・守るか・式の水準・手順の答え・全探索の答え・調べた水準・逆転の有無）
  search_rho_A_inversion.csv   A1: 母集団 × 手順ごとの逆転の数
  search_rho_A_summary.csv     A2〜A4: 母集団 × 手順ごとの値（一致率、調べた水準の数、cpu_s の比）
  search_rho_B_bands.csv       B1: ρ の帯ごと（全部・拠点別）
  search_rho_B_under1.csv      B2: ρ < 1 なのに滞留の最大（3 回の平均）が 4 h を超えた条件の一覧
  search_rho_B_local.csv       B3: 平均の ρ と、局所の ρ(c) の最大の組み合わせごとの超過の割合
  画面に、報告（search_rho_report.md）に写す値を全部出す。

動かし方（cwd は公開リポジトリ）
  cd <リポジトリの最上位のフォルダ> && <python> -B aggregate/search_rho.py <model/validate.py score の出力のフォルダ（time.csv・need.csv）>
"""
import ast, os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent / "out"; HERE.mkdir(exist_ok=True)
sys.path[:0] = [os.path.join(os.getcwd(), "model"), os.getcwd()]
import validate as ST
ST.np = np                                                       # sim_need が読む名前（ST.boot は score_lease なども読み込むので呼ばない。ファイルは変えない）
import model as M                                                # 定数 TH・U0 を読むだけ
import run_final_a as A                                          # 公開リポジトリ（cwd）。計画した台数の水準を読むだけ

TIME = Path(sys.argv[1]) / "time.csv"
NEED = Path(sys.argv[1]) / "need.csv"
G = ST.GROUP
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

d = pd.read_csv(TIME, low_memory=False)
assert len(d) == 177744 and (d.ok == 1).all() and sorted(d.rep.unique()) == [0, 1, 2]
print(f"記録 {len(d)} 行  圃場 {d[ST.KEY].drop_duplicates().shape[0]}  hand {int((d.way == 'hand').sum())} 行  mech {int((d.way == 'mech').sum())} 行")


# =====================================================================================================
# A. 必要台数の定義と探し方
# =====================================================================================================
def invert(ok):
    """逆転: 守る水準の上に、守らない水準が在る。"""
    return any(ok[i] and not all(ok[i:]) for i in range(len(ok)))


def start(Rs, model):
    """式の水準 L0 の番号。式の台数が水準に在ればその水準。水準の間なら、すぐ上の水準。式が「無い」（0）か、回した水準より多い時は、いちばん上の水準。（screen.py と同じ）"""
    m = int(model) if model == model else 0
    if m in Rs: return Rs.index(m)
    return len(Rs) - 1 if m == 0 or m > Rs[-1] else int(np.searchsorted(Rs, m))


def search(Rs, ok, i0):
    """探し方の規則。(i) L0 から始める。(ii) 守れば 1 つ下へ、守らなければ 1 つ上へ。(iii)「守る水準と、その 1 つ下の守らない水準」が見つかったら終わり。
    下が無ければ最小の水準が答え。上が無ければ「無い」（0）。返す物: 答え（台数。無いは 0）、調べた水準の番号（調べた順）。"""
    i = i0; seen = [i]
    if ok[i]:
        while i > 0:
            seen.append(i - 1)                                   # 1 つ下を調べる
            if not ok[i - 1]: break                              # 下が守らない → i が答え
            i -= 1
        return Rs[i], seen
    while i < len(Rs) - 1:
        i += 1; seen.append(i)                                   # 1 つ上を調べる
        if ok[i]: return Rs[i], seen                             # 上が守る（その 1 つ下は、今見た守らない水準）→ 答え
    return 0, seen


def window(Rs, ok, model):
    """式の水準と前後 1 水準だけを調べ、その中で定義を当てる（広げない）。式が「無い」時は、いちばん上の水準だけ（window.py と同じ窓）。答え（無いは 0）と窓の水準の数。"""
    m = int(model) if model == model else 0; L = len(Rs)
    idx = Rs.index(m) if m in Rs else (L if m == 0 or m > Rs[-1] else int(np.searchsorted(Rs, m)))
    lo, hi = max(idx - 1, 0), min(idx + 1, L - 1)
    return ST.need_level(Rs[lo:hi + 1], ok[lo:hi + 1]) or 0, hi - lo + 1


# --- A0 母集団: 記録から sim_need で数え直し、採点の csv と同じである事を確かめる -----------------------
q = ST.sim_need(d)
n = pd.read_csv(NEED); n["Rs"] = n.Rs.map(ast.literal_eval); n["ok"] = n.ok.map(ast.literal_eval)
q = q.merge(n[G + ["Rs", "ok", "sim", "model", "st"]], on=G, how="outer", suffixes=("", "_csv"), indicator=True)
assert (q._merge == "both").all() and len(q) == len(n)
assert all(a == b for a, b in zip(q.Rs, q.Rs_csv)) and all(a == b for a, b in zip(q.ok, q.ok_csv))
assert all(((a is None or a != a) and b != b) or a == b for a, b in zip(q.sim, q.sim_csv))   # 「無い」は None・NaN
q = q.drop(columns=["Rs_csv", "ok_csv", "sim_csv", "_merge"])
q["L"] = q.Rs.map(len); q["true"] = [int(s) if s is not None and s == s else 0 for s in q.sim]
print(f"\n[A0] 記録から数え直した組 {len(q)}（hand {int((q.way == 'hand').sum())}・mech {int((q.way == 'mech').sum())}）。採点の csv（need_new_BT.csv）の Rs・ok・sim と全部同じ")
print("[A0] 回した水準の数ごとの組\n" + q.groupby(["way", "L"]).size().unstack(fill_value=0).to_string())

# 計画した水準（run_final_a.designs・loads: R ≤ N。大きい積載は R ≤ BIG_ROBOTS）と、回していない水準（run_final_a.runs で落ちた台数。mech だけ）
LV = [int(r) for r in A.ROBOTS]; assert LV == [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20], LV
q["plan"] = [[r for r in LV if r <= N and (k == 2 or r <= A.BIG_ROBOTS)] for N, k in zip(q.N, q.kappa)]
q["skip"] = [[r for r in p if r not in rs] for p, rs in zip(q.plan, q.Rs)]
assert all(set(rs) <= set(p) for p, rs in zip(q.plan, q.Rs))
q["skip_low"] = [all(r < rs[0] for r in s) for s, rs in zip(q["skip"], q.Rs)]     # 落ちた台数は、回した水準より全部少ないか
print(f"[A0] 計画した水準 {LV}、大きい積載は {A.BIG_ROBOTS} 台まで")
print("[A0] 回していない水準が在る組\n" + q[q["skip"].map(len) > 0].groupby("way").agg(組=("L", "size"), 落ちた台数が全部回した水準より少ない=("skip_low", "sum"), 落ちた水準の数の最大=("skip", lambda s: max(map(len, s)))).to_string())
z = q[q["skip"].map(len) > 0]; print(f"[A0] 回していない水準が在る {len(z)} 組のうち、回したいちばん少ない水準（2 台）が守る組 {int(sum(o[0] for o in z.ok))}（全探索の答えが 2 台。落ちた 1 台は調べていない）")
print("[A0] 落ちた台数の中身（mech）", q[q["skip"].map(len) > 0]["skip"].map(tuple).value_counts().to_dict())

# --- A1 逆転 ---------------------------------------------------------------------------------------------
q["inv"] = q.ok.map(invert)
h = d[d.way.isin(["hand", "mech"])].copy()
asked = h.total_crates - h.n_self + h.n_self_waited.fillna(0); h["wt"] = ((h.wait_robot_s + h.wait_self_s) / asked.where(asked > 0)).fillna(np.inf)
h["due"] = h.makespan_s <= ST.DUE_S; h["hold"] = h.dwell_max_s <= ST.HOLD_S; h["line"] = h.due & h.hold; h["call"] = (h.way != "hand") | (h.wt <= ST.CALL_S)
h["line_call"] = h.line & h.call
# 1 本ごと（回ごと）の逆転: 同じ組・同じ回の中で、台数の小さい順に並べ、守る本の上に守らない本が在るか
per = h.sort_values("R").groupby(G + ["rep"]).agg(line=("line", list), due=("due", list), hold=("hold", list), line_call=("line_call", list)).reset_index()
for c in ("line", "due", "hold", "line_call"): per["inv_" + c] = per[c].map(invert)
pg = per.groupby(G)[["inv_line", "inv_due", "inv_hold", "inv_line_call"]].any().reset_index()
q = q.merge(pg, on=G, how="left"); assert q.inv_line.notna().all()
# 組の水準ごとの、線の部品ごとの逆転（3 回とも守るか）
lv = h.groupby(G + ["R"]).agg(due=("due", "all"), hold=("hold", "all"), wt=("wt", "mean")).reset_index(); lv["call"] = (lv.way != "hand") | (lv.wt <= ST.CALL_S)
part = lv.sort_values("R").groupby(G).agg(due=("due", list), hold=("hold", list), call=("call", list)).reset_index()
for c in ("due", "hold", "call"): part["ginv_" + c] = part[c].map(invert)
q = q.merge(part[G + ["ginv_due", "ginv_hold", "ginv_call"]], on=G, how="left")
print("\n[A1] 逆転（守る水準の上に守らない水準が在る組）。母集団ごと")
rows = []
for name, sel in (("全部", q.L >= 1), ("水準 2 以上", q.L >= 2), ("水準 3 以上（採点の母集団）", q.L >= 3)):
    for way, x in q[sel].groupby("way"):
        rows.append(dict(母集団=name, 手順=way, 組=len(x), 逆転=int(x.inv.sum()), 逆転の割合=x.inv.mean(), 完了だけの逆転=int(x.ginv_due.sum()), 滞留だけの逆転=int(x.ginv_hold.sum()), 待ちだけの逆転=int(x.ginv_call.sum()),
                         回ごとの逆転_完了と滞留=int(x.inv_line.sum()), 回ごと_完了=int(x.inv_due.sum()), 回ごと_滞留=int(x.inv_hold.sum()), 回ごとの逆転_待ちも回ごと=int(x.inv_line_call.sum())))
A1 = pd.DataFrame(rows); print(A1.to_string(index=False))
print(f"[A1] 回ごとの列（組 × 回）: {len(per)} 本の列のうち、完了と滞留の線の逆転 {int(per.inv_line.sum())}、待ちも回ごとに見た時の逆転 {int(per.inv_line_call.sum())}")
if per.inv_line_call.any():
    z = per[per.inv_line_call]; print("[A1] 回ごとの逆転（待ちも回ごと）の中身\n" + z[G + ["rep", "line", "line_call"]].head(40).to_string(index=False))
    zz = h.merge(z[G + ["rep"]], on=G + ["rep"]).sort_values(G + ["rep", "R"]); print(zz[G + ["rep", "R", "makespan_s", "dwell_max_s", "wt", "line", "call"]].head(80).round(1).to_string(index=False))

# --- A2〜A4 探し方の規則を記録の上でたどる -------------------------------------------------------------
cpu = h.groupby(G + ["R"]).cpu_s.sum().to_dict()                 # 水準ごとの cpu_s（3 回の合計）
out = []
for r in q.to_dict("records"):
    Rs, ok = r["Rs"], r["ok"]; i0 = start(Rs, r["model"]); ans, seen = search(Rs, ok, i0); wans, wn = window(Rs, ok, r["model"])
    key = tuple(r[c] for c in G); c_all = sum(cpu[(*key, R)] for R in Rs); c_seen = sum(cpu[(*key, Rs[i])] for i in seen)
    out.append(dict(L0=Rs[i0], ans=ans, n_seen=len(seen), seen=[Rs[i] for i in seen], far=max(abs(i - i0) for i in seen), win_ans=wans, win_n=wn, cpu_all=c_all, cpu_seen=c_seen))
q = pd.concat([q.reset_index(drop=True), pd.DataFrame(out)], axis=1)
q["same"] = q.ans == q.true; q["win_same"] = q.win_ans == q.true; q["widen"] = (q.far - 1).clip(lower=0)      # 広げた段数 ＝ 式の水準から 2 段以上離れた所まで調べた分
rows = []
for name, sel in (("全部", q.L >= 1), ("水準 2 以上", q.L >= 2), ("水準 3 以上（採点の母集団）", q.L >= 3)):
    for way, x in list(q[sel].groupby("way")) + [("合わせて", q[sel])]:
        rows.append(dict(母集団=name, 手順=way, 組=len(x), 規則と全探索が同じ=x.same.mean(), 違う組=int((~x.same).sum()), 誤決定率=1 - x.same.mean(),
                         調べた水準_平均=x.n_seen.mean(), 中央=x.n_seen.median(), 最大=int(x.n_seen.max()), 全探索の水準_平均=x.L.mean(), 水準の数の比=x.n_seen.sum() / x.L.sum(), 削減率_水準=1 - x.n_seen.sum() / x.L.sum(),
                         cpu_s_全探索=x.cpu_all.sum(), cpu_s_規則=x.cpu_seen.sum(), 削減率_cpu=1 - x.cpu_seen.sum() / x.cpu_all.sum(),
                         調べた水準が2以下=(x.n_seen <= 2).mean(), 調べた水準が3以下=(x.n_seen <= 3).mean(), 前後1水準の中で終わった=(x.far <= 1).mean(), 広げた=(x.far >= 2).mean(),
                         広げた段数1=int((x.widen == 1).sum()), 広げた段数2=int((x.widen == 2).sum()), 広げた段数3以上=int((x.widen >= 3).sum()), 広げた段数の最大=int(x.widen.max()),
                         窓に全探索の答えが入る_段の差1以内=(x.st.abs() <= 1).mean(), 窓に入らない組=int((x.st.abs() > 1).sum()), 窓だけの答えが同じ=x.win_same.mean(), 窓だけで違う組=int((~x.win_same).sum()), 窓の水準_平均=x.win_n.mean(), 窓の水準の比=x.win_n.sum() / x.L.sum(),
                         式が無い=int((x.model.fillna(0) == 0).sum()), 全探索が無い=int((x.true == 0).sum())))
A2 = pd.DataFrame(rows); print("\n[A2〜A4] 探し方の規則と全探索\n" + A2.set_index(["母集団", "手順"]).T.to_string(float_format=lambda v: f"{v:.4f}"))
print("[A3] 広げた段数の分布（水準 3 以上）\n" + q[q.L >= 3].groupby(["way", "widen"]).size().unstack(fill_value=0).to_string())
print("[A3] 調べた水準の数の分布（水準 3 以上）\n" + q[q.L >= 3].groupby(["way", "n_seen"]).size().unstack(fill_value=0).to_string())
if (~q.same).any(): print("[A2] 規則の答えが全探索と違う組\n" + q[~q.same][G + ["Rs", "ok", "model", "L0", "ans", "true", "seen"]].to_string(index=False))
print("[A2] 窓だけ（広げない）で全探索と違う組の内訳（水準 3 以上）: 段の差 st の分布\n" + q[(q.L >= 3) & ~q.win_same].groupby(["way", "st"]).size().unstack(fill_value=0).to_string())
A2.to_csv(HERE / "search_rho_A_summary.csv", index=False)
A1.to_csv(HERE / "search_rho_A_inversion.csv", index=False)
q[G + ["L", "Rs", "ok", "plan", "skip", "model", "L0", "seen", "n_seen", "far", "widen", "ans", "true", "same", "win_ans", "win_n", "win_same", "st", "inv", "inv_line", "inv_line_call", "cpu_all", "cpu_seen"]].to_csv(HERE / "search_rho_A_groups.csv", index=False)

# --- 手で確かめる小さい例（2 組）。記録の生の値と、規則のたどり方を出す ---------------------------------
print("\n[A 例] 手で確かめる例")
pick = [q[(q.way == "mech") & (q.L >= 6) & (q.n_seen >= 4) & (q.ans > q.L0)].iloc[0],          # 上へ進んだ例
        q[(q.way == "hand") & (q.L >= 6) & (q.n_seen >= 3) & (q.ans < q.L0) & (q.ans > 0)].iloc[0]]   # 下へ進んだ例
for r in pick:
    key = {c: r[c] for c in G}; z = h[np.logical_and.reduce([h[c] == v for c, v in key.items()])].sort_values(["R", "rep"])
    print("組", key); print("  水準", r.Rs, "\n  守るか", r.ok, f"\n  式の必要台数 {r.model} → 式の水準 L0 {r.L0}  調べた順 {r.seen}  規則の答え {r.ans}  全探索 {r.true}")
    print(z.assign(完了_h=z.makespan_s / 3600, 滞留_h=z.dwell_max_s / 3600)[["R", "rep", "完了_h", "滞留_h", "wt", "line"]].round(2).to_string(index=False))


# =====================================================================================================
# B. 負荷の比 ρ ＝ mTm ÷ mTh と滞留（mech）
# =====================================================================================================
m = d[d.way == "mech"].copy()
assert ((m.mTm - m.C * m.mb / m.R).abs() < 1e-6 * m.mTm).all()                       # mTm ＝ C b / R（tplug2.model の mech の行）
m["rho"] = m.mTm / m.mTh
tm = np.where(m.mech_s.fillna(20) > 0, m.mech_s.fillna(20), 20.); corner = (m.depot == "corner").to_numpy()
# 拠点までの道のりの最大（mtheory2.depot_dist）: 隅 W c ＋ H/2 の c ＝ 1 → W ＋ H/2。移す拠点 B'|x − 0.5| ＋ H/2 の最大 → B'/2 ＋ H/2（B' ＝ min(5000/H, W)）
Bw = np.minimum(5000 / m.H, m.W); Dmax = np.where(corner, m.W + m.H / 2, Bw / 2 + m.H / 2); Dmean = np.where(corner, m.W / 2 + m.H / 2, Bw / 4 + m.H / 2)
assert np.allclose(Dmean, m.D)                                                      # 記録の D（model.geo）は、この平均の道のり
m["b_max"] = m.mb + 2 * (Dmax - m.D) / (m.speed * m.k)                              # b(c) ＝ (2D(c) ＋ (k−1)g)/(v k) ＋ 2 t_m。g と t_m は c によらないので、差は 2(Dmax − D)/(v k)
gp = ((m.mb - 2 * tm) * m.speed * m.k - 2 * m.D) / (m.k - 1); assert (gp > -1e-6).all()   # 逆算した箱の間 g が負でない（b の形の確かめ）
m["rho_max"] = m.rho * m.b_max / m.mb                                               # 局所の負荷の比の最大 ρ(c)max ＝ ρ × b_max ÷ b（a・N・R は c によらない）
m["a"] = m.q * m.om / m.uw + m.q * (3600 / (m.rate * 20) - m.om0 / M.U0) + M.TH      # a ＝ τ ＋ t_h（mtheory2.model と同じ式）
m["rho_ab"] = m.N * m.mb / (m.R * m.a)                                              # 原稿の図（fig_balance.py）の形 ρ ＝ N b/(R a)。mTh は歩き・終盤の手すきを含むので、mTm ÷ mTh はこれより少し小さい
print(f"\n[B0] mech {len(m)} 試行。ρ ＝ mTm ÷ mTh と N b/(R a) の比（前 ÷ 後）: 中央 {(m.rho / m.rho_ab).median():.4f}・最小 {(m.rho / m.rho_ab).min():.4f}・最大 {(m.rho / m.rho_ab).max():.4f}")
m["over"] = m.dwell_max_s > ST.HOLD_S; m["rT"] = m.makespan_s / m.mTh
c = m.groupby(G + ["R"]).agg(reps=("rep", "size"), rho=("rho", "mean"), rho_max=("rho_max", "mean"), rho_ab=("rho_ab", "mean"), dwell=("dwell_max_s", "mean"), any_over=("over", "any"), all_over=("over", "all"), n_over=("over", "sum"), rT=("rT", "mean"),
                              T=("makespan_s", "mean"), C=("C", "mean")).reset_index()
assert (c.reps == 3).all()
c["over"] = c.dwell > ST.HOLD_S; c["area"] = c.W * c.H / 1e4
BINS = [0, .5, .8, .9, 1.0, 1.1, 1.2, np.inf]; LAB = ["0.5 未満", "0.5〜0.8", "0.8〜0.9", "0.9〜1.0", "1.0〜1.1", "1.1〜1.2", "1.2 以上"]
c["band"] = pd.cut(c.rho, BINS, right=False, labels=LAB); m["band"] = pd.cut(m.rho, BINS, right=False, labels=LAB)


def bands(x, t):
    """帯ごと: 条件の数、滞留の最大（3 回の平均）が 4 h を超える割合、3 回のどれかが超える割合、試行ごとの割合、滞留の最大の中央 [h]、完了時間 ÷ mTh の中央・90% 点。"""
    a = x.groupby("band", observed=False).agg(条件=("rho", "size"), 超過_3回の平均=("over", "mean"), 超過_どれかの回=("any_over", "mean"), 滞留の最大の中央_h=("dwell", lambda s: s.median() / 3600), 完了時間_mTh_中央=("rT", "median"),
                                              完了時間_mTh_90点=("rT", lambda s: s.quantile(.9) if len(s) else np.nan))
    b = t.groupby("band", observed=False).agg(試行=("over", "size"), 超過_試行ごと=("over", "mean"))
    return a.join(b)


B1 = pd.concat({"全部": bands(c, m), "corner": bands(c[c.depot == "corner"], m[m.depot == "corner"]), "move": bands(c[c.depot == "move"], m[m.depot == "move"])}, names=["拠点"])
print("\n[B1] ρ の帯ごと（条件 ＝ 組 × 台数。3 回の平均）\n" + B1.to_string(float_format=lambda v: f"{v:.4f}")); B1.to_csv(HERE / "search_rho_B_bands.csv")
t4 = pd.cut(m.rho, [0, .8, 1.0, 1.2, np.inf], right=False, labels=["0.8 未満", "0.8〜1.0", "1.0〜1.2", "1.2 以上"])
print("[B1] 速報との照らし（試行ごと、4 つの帯）\n" + m.groupby(t4, observed=False).over.agg(試行="size", 超過="mean").to_string(float_format=lambda v: f"{v:.4f}"))
print(f"[B1] ρ < 1 の条件 {int((c.rho < 1).sum())}・超過 {int(((c.rho < 1) & c.over).sum())}（{((c.rho < 1) & c.over).sum() / (c.rho < 1).sum():.4f}）  ρ ≥ 1 の条件 {int((c.rho >= 1).sum())}・超過 {int(((c.rho >= 1) & c.over).sum())}（{((c.rho >= 1) & c.over).sum() / (c.rho >= 1).sum():.4f}）")
print(f"[B1] ρ < 1 の条件の 完了時間 ÷ mTh: 中央 {c[c.rho < 1].rT.median():.4f}・1.05 を超える割合 {(c[c.rho < 1].rT > 1.05).mean():.4f}・1.10 を超える割合 {(c[c.rho < 1].rT > 1.10).mean():.4f}")

# --- B2 ρ < 1 なのに超過 -------------------------------------------------------------------------------------
u = c[(c.rho < 1) & c.over].copy(); base = c[c.rho < 1]
print(f"\n[B2] ρ < 1 なのに滞留の最大（3 回の平均）が 4 h を超えた条件 {len(u)}（ρ < 1 の条件 {len(base)} のうち）。ρ の最小 {u.rho.min():.3f}・中央 {u.rho.median():.3f}  滞留の最大の中央 {u.dwell.median() / 3600:.2f} h・最大 {u.dwell.max() / 3600:.2f} h")
for col in (["W", "H"], ["depot"], ["kappa"], ["crate"], ["R"], ["N"], ["training"], ["rate"]):
    t = pd.DataFrame({"ρ<1 の条件": base.groupby(col).size(), "うち超過": u.groupby(col).size()}).fillna(0).astype(int); t["割合"] = t["うち超過"] / t["ρ<1 の条件"]
    print(f"[B2] {'・'.join(col)} ごと\n" + t.to_string(float_format=lambda v: f"{v:.4f}"))
print("[B2] ρ の帯 × 拠点（超過の数）\n" + u.groupby(["band", "depot"], observed=True).size().unstack(fill_value=0).to_string())
u.sort_values("rho")[G + ["R", "area", "rho", "rho_max", "rho_ab", "dwell", "n_over", "rT", "T"]].to_csv(HERE / "search_rho_B_under1.csv", index=False)
print("[B2] ρ の小さい順の 15 条件\n" + u.sort_values("rho")[["W", "H", "training", "rate", "crate", "N", "R", "depot", "kappa", "rho", "rho_max", "dwell", "n_over", "rT"]].head(15).assign(dwell=lambda x: x.dwell / 3600).round(3).to_string(index=False))

# --- B3 局所の負荷の比の最大 --------------------------------------------------------------------------------
c["cls"] = np.select([(c.rho < 1) & (c.rho_max <= 1), (c.rho < 1) & (c.rho_max > 1)], ["平均 ρ<1・最大 ρ(c)≤1", "平均 ρ<1・最大 ρ(c)>1"], "平均 ρ≥1")
f3 = lambda x: x.groupby("cls").agg(条件=("over", "size"), 超過=("over", "sum"), 超過の割合=("over", "mean"), どれかの回が超過=("any_over", "mean"), 滞留の最大の中央_h=("dwell", lambda s: s.median() / 3600), 完了時間_mTh_中央=("rT", "median"))
B3 = pd.concat({"全部": f3(c), "corner": f3(c[c.depot == "corner"]), "move": f3(c[c.depot == "move"]), "全部（ρ 0.8〜1.0 だけ）": f3(c[(c.rho >= .8) & (c.rho < 1)]), "corner（ρ 0.8〜1.0 だけ）": f3(c[(c.rho >= .8) & (c.rho < 1) & (c.depot == "corner")])}, names=["範囲"])
print("\n[B3] 平均の ρ と、局所の ρ(c) の最大\n" + B3.to_string(float_format=lambda v: f"{v:.4f}")); B3.to_csv(HERE / "search_rho_B_local.csv")
print("[B3] ρ(c) の最大 ÷ 平均の ρ（b_max ÷ b）: 拠点ごとの中央・最小・最大\n" + (c.rho_max / c.rho).groupby(c.depot).agg(["median", "min", "max"]).round(3).to_string())
u3 = c[(c.rho < 1) & c.over]; print(f"[B3] ρ < 1 で超過した {len(u3)} 条件のうち、最大 ρ(c) > 1 は {int((u3.rho_max > 1).sum())}（{(u3.rho_max > 1).mean():.4f}）。拠点ごと: " + str(u3.groupby("depot").apply(lambda x: f"{int((x.rho_max > 1).sum())}/{len(x)}", include_groups=False).to_dict()))
rb = pd.cut(c.rho_max, BINS, right=False, labels=LAB)
print("[B3] 最大 ρ(c) の帯ごとの超過（全部の条件）\n" + c.groupby(rb, observed=False).agg(条件=("over", "size"), 超過の割合=("over", "mean")).to_string(float_format=lambda v: f"{v:.4f}"))
print("[B3] 最大 ρ(c) の帯ごとの超過（corner）\n" + c[c.depot == "corner"].groupby(rb[c.depot == "corner"], observed=False).agg(条件=("over", "size"), 超過の割合=("over", "mean")).to_string(float_format=lambda v: f"{v:.4f}"))
