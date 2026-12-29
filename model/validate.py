"""論文の実験 1（数理モデルの検証）の採点。検証用の 72 圃場（run_validation.py）で、数理モデルの値を、シミュレーションの記録と比べる。リポジトリの頭のフォルダで動かす。

  python model/validate.py selftest                    採点の決まりを、手で計算した値と比べる（記録は要らない）
  python model/validate.py model <出力のフォルダ>       式の側だけ（記録は要らない）: 式の必要台数 need_model.csv、式が選ぶ設計 choice_model.csv、式の損益分岐料金 fee_model.csv
  python model/validate.py score <記録のフォルダ> <出力のフォルダ>   記録と比べる: time.csv・need.csv・choice.csv・fee.csv と、まとめの表示

記録のフォルダ: run_validation.py run が書く new0_NNNNNN.jsonl・new1_…・new2_…（1 条件 1 行の JSON。このリポジトリには入っていない）。読む欄:
  圃場 split・W・H・training・spacing・yield_x・rate、設計 way・crate・N・R・depot、条件 exp・i・rep・kappa・body・seed・speed・mech_s・walk・u・case、
  結果 ok・error・makespan_s・total_crates・total_kg・n_self・n_self_waited・wait_robot_s・wait_self_s・dwell_max_s・max_wait_s・depot_wait_s・n_depot_waits
3 回とも全部の条件がそろった圃場だけを採点する。ok でない条件は落とす。

採点する物:
  1 完了時間   式 ÷ 記録 − 1（箱の数は記録の収穫量から）
  2 必要台数   機械に箱を渡す手順（hand）と箱を畝に置く手順（mech）の組（圃場・運搬手段・箱・人数・集荷拠点・積載量）ごと。評価した台数の水準が 3 つ以上ある組で、式の水準と記録の水準の差を数える。
              記録の必要台数は、その水準以上のすべての水準が、3 回とも制約（完了 80 h・滞留時間の最大 4 h。hand は作業者が機械を待つ時間の平均 30 s 以下も）を満たす、最小の水準
  3 設計の選択 圃場 × 運搬ロボットの料金 6 水準ごとに、費用が最小の設計を式で選び、記録で選んだ設計と比べる（記録の費用の増加、制約を超えた組み合わせ、段階の一致）
  4 損益分岐料金 圃場ごとに、式の値と記録の値の差
"""
import dataclasses, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, pandas as pd
import model as M, fee as F, pick6 as P, run_final_a as A, run_validation as RV

KEY = ["W", "H", "training", "spacing", "yield_x", "rate"]
GROUP = KEY + ["way", "crate", "N", "depot", "kappa"]                       # 必要台数を数える組
KEEP = ("split W H training spacing yield_x rate way crate N R depot exp i rep body kappa speed mech_s walk u case ok error seed cpu_s "
        "total_crates n_self n_self_waited total_kg makespan_s dwell_max_s wait_robot_s wait_self_s harvest_end_s").split()
DUE_S, HOLD_S, CALL_S = 288000.0, 14400.0, 30.0                             # 必要台数の制約: 完了 80 h、滞留時間の最大 4 h、作業者が機械を待つ時間の平均 30 s
FEES = (50.0, 100.0, 200.0, 300.0, 500.0, 1000.0)                           # 設計の選択に使う、運搬ロボット 1 台 1 時間の料金 [円]


# ---------- 決まり（記録にも式にもよらない部分。selftest で手の計算と比べる） ----------
def need_level(Rs, oks):
    """記録の必要台数: 評価した台数の水準 Rs（小さい順）のうち、それ以上の水準が全部制約を満たす、最小の台数。無ければ None。"""
    return next((Rs[i] for i in range(len(Rs)) if all(oks[i:])), None)


def steps(Rs, model, sim):
    """水準の差（式 − 記録）。式の必要台数（0 は「無い」）は、評価した水準のうち、それ以上で最小の水準に直す。「無い」は、最も上の水準の 1 つ上。負は、式が少なく言う。"""
    ix = lambda v: Rs.index(v) if v in Rs else len(Rs)
    return ix(next((z for z in Rs if model and z >= model), None)) - ix(sim)


def name(f):
    return f"{f.training[:4]}{'x' if 'no' in f.training else ''} {f.W:g}x{f.H:g} s{f.spacing:g} y{f.yield_x:g} p{f.rate:g}"


def gkey(r):
    return (float(r["W"]), float(r["H"]), str(r["training"]), float(r["spacing"]), float(r["yield_x"]), float(r["rate"]), str(r["way"]), str(r["crate"]), int(r["N"]), str(r["depot"]), int(r["kappa"]))


def price(kind, fee):
    """費用 ＝ a ＋ b × price（賃金を 1 と置く）。自己運搬・手押しの運搬車・人が運転する運搬車の料金は 0。"""
    return 0.0 if kind in ("self", "handcart", "cart") else fee / P.WAGE


def best(opt, f, fee):
    """圃場 f で、制約を満たす設計のうち、費用が最小の（種類, 設計, 積載量）。無ければ None。"""
    c = [(a + b * price(kind, fee), str(d), kind, d, k) for (g, kind, d, k), (ok, a, b) in opt.items() if g == f and ok]
    return min(c)[2:] if c else None


# ---------- 式の側（記録は要らない） ----------
def by_farm(trials):
    out = defaultdict(list)
    for t in trials: out[t[1]].append(t)
    return dict(out)


def model_options(keys):
    """（圃場, 設計, 積載量, 機体）の並び → 式の値から出した（制約を満たすか, a, b）。"""
    return F.options(F.rows(keys), lambda r: r.hours, True) if keys else {}


def model_choice(keys):
    """式が選ぶ設計: （圃場, 料金）→（種類, 設計, 積載量）または None。"""
    opt = model_options(keys); by = defaultdict(dict)
    for x, v in opt.items(): by[x[0]][x] = v
    return {(f, s): best(by[f], f, s) for f in dict.fromkeys(k[0] for k in keys) for s in FEES}


def model_side(trials):
    """式の必要台数（組 → 台数）、式が選ぶ設計、式の損益分岐料金（圃場 →（φ*, 設計））と、比べる相手の費用。"""
    tb = by_farm(trials); need = F.need_table(trials); ref, fee = F.break_even(tb, need)
    pick = model_choice(list(dict.fromkeys((f, d, v.kappa, v.body) for i, f, d, v in trials)))
    return need, pick, ref, fee


def write_model(trials, out):
    need, pick, ref, fee = model_side(trials); out.mkdir(parents=True, exist_ok=True); show = lambda x: str(x and (x[1].way, x[1].crate, x[1].N, x[1].R, x[1].depot, x[2]))
    pd.DataFrame([dict(zip(GROUP, k), model=v) for k, v in need.items()]).to_csv(out / "need_model.csv", index=False)
    pd.DataFrame([dict(圃場=name(f), 料金=s, 種類=x and x[0], 選び=show(x)) for (f, s), x in pick.items()]).to_csv(out / "choice_model.csv", index=False)
    fs = list(by_farm(trials)); pd.DataFrame([dict(圃場=name(f), **{k: getattr(f, k) for k in KEY}, 式=fee.get(f, (np.nan,))[0], 相手_式=ref.get(f, (np.nan,))[0], 設計_式=fee.get(f, (0, None))[1]) for f in fs]).to_csv(out / "fee_model.csv", index=False)
    print(f"圃場 {len(fs)}  条件 {len(trials)}  必要台数の組 {len(need)}  設計の選択 {len(pick)}（選べない {sum(x is None for x in pick.values())}）  損益分岐料金が出た圃場 {len(fee)}")


# ---------- 記録を読む ----------
def read(folder, rep):
    """rep 回めの記録を読む。番号と中身（圃場・設計・積載量・回・種）が計画と合う行だけを取り、計画の条件が全部在る圃場だけを返す。"""
    trials = RV.trials(rep); exp = f"new{rep}"; want = {t[0]: t for t in trials}; got = {}; twice = other = 0; wrong = []
    files = sorted(p for p in folder.glob(f"{exp}_[0-9]*.jsonl") if p.suffix == ".jsonl")
    for p in files:
        for line in p.open():
            r = json.loads(line)
            if r.get("exp") != exp or r["i"] not in want: other += 1; continue
            i, f, d, v = want[r["i"]]
            same = (all(r[x.name] == getattr(f, x.name) for x in dataclasses.fields(A.Farm)) and all(r[x.name] == getattr(d, x.name) for x in dataclasses.fields(A.Design))
                    and (r["kappa"], r["rep"], r["body"], r["seed"]) == (v.kappa, v.rep, v.body, A.seed_of(f, v)))
            if not same: wrong.append(i); continue
            twice += i in got
            got[i] = ({k: r.get(k) for k in KEEP}, P.of_record(r) if r["ok"] else None, f)
    if wrong: raise SystemExit(f"番号と中身が計画と合わない行が {len(wrong)}（例 {wrong[:5]}）。採点しない")
    by = defaultdict(list)
    for i, f, d, v in trials: by[f].append(i)
    lack = {f: sum(i not in got for i in ids) for f, ids in by.items()}; full = [f for f in by if not lack[f]]
    print(f"{exp}: ファイル {len(files)}  計画の条件 {len(want)}  読んだ条件 {len(got)}  同じ番号が 2 回 {twice}  計画に無い行 {other}  全部在る圃場 {len(full)}/{len(by)}")
    keep = [got[i] for f in full for i in by[f]]; bad = [x[0] for x in keep if x[0]["ok"] != 1]
    if bad: print(f"  ok でない条件 {len(bad)}（採点から落とす） {dict(Counter((b['error'] or '終わらない・届かない')[:40] for b in bad))}")
    ok = [x for x in keep if x[0]["ok"] == 1]
    return pd.DataFrame([x[0] for x in ok]), [x[1] for x in ok], full, {f: [want[i] for i in by[f]] for f in full}


def read_all(folder):
    """3 回を続けて読み、3 回とも条件がそろった圃場だけを残す。式の側が使う条件の並びは 1 回めの物。"""
    parts = [read(folder, r) for r in range(RV.REPS)]
    full = [f for f in parts[0][2] if all(f in p[2] for p in parts)]; ok = set(full); ds, rows = [], []
    for d, rs, _, _ in parts:
        keep = np.array([r.farm in ok for r in rs], bool); ds.append(d[keep]); rows += [r for r, k in zip(rs, keep) if k]
    print(f"3 回とも条件がそろった圃場 {len(full)}  条件 {len(rows)}")
    return pd.concat(ds, ignore_index=True), rows, full, {f: parts[0][3][f] for f in full}


# ---------- 1 完了時間 ----------
def summ(x, e="e", ed="ed"):
    if not len(x): return {"条件": 0}
    return {"条件": len(x), "10%内": (x[e].abs() < .1).mean(), "符号つき中央%": 100 * x[e].median(), "絶対の中央%": 100 * x[e].abs().median(),
            "引いた速さ 10%内": (x[ed].abs() < .1).mean(), "引いた速さ 絶対の中央%": 100 * x[ed].abs().median()}


def times(d, rows):
    """式の完了時間 ÷ 記録 − 1（列 e）。箱の数は記録の収穫量から。ed は、その回で引いた収穫速度の平均 m を式に入れた時の値。ins は適用範囲の中か。"""
    d = d.copy(); d["C"] = d.total_kg / np.where(d.crate == "kg10", 10., 20.)
    d["m"] = [P.speeds(r.farm, r.rep, r.design.N, u)[0] for r, u in zip(rows, d.u)]
    g = M.geo(d); T = g.makespan_s.to_numpy(float); out = M.model(g, parts=True)
    g["e"] = np.asarray(out[0], float) / T - 1; g["ed"] = np.asarray(M.model(g, m=g.m.values), float) / T - 1; g["ins"] = np.asarray(M.inside(g, out), bool)
    for k, v in zip(("mT", "mf", "mTh", "mTm", "mw", "mb"), out): g[k] = np.asarray(v, float)
    show = lambda t, y: print("\n" + t + "\n" + y.round(3).to_string())
    show("1 完了時間（式 ÷ 記録 − 1）", pd.DataFrame({"全部": summ(g), "適用範囲の中": summ(g[g.ins])}).T)
    show("運搬手段ごと（適用範囲の中）", pd.DataFrame({str(k): summ(v) for k, v in g[g.ins].groupby("way", sort=True)}).T)
    return g


# ---------- 2 必要台数 ----------
def sim_need(d):
    """記録の必要台数。組と台数の水準ごとに、3 回とも制約を満たすか（hand は、機械を待つ時間の平均〔3 回の平均〕も）を見て、need_level で決める。"""
    h = d[d.way.isin(["hand", "mech"]) & d.case.fillna("").isin(["", "base"])].copy()
    asked = h.total_crates - h.n_self + h.n_self_waited.fillna(0); wt = (h.wait_robot_s + h.wait_self_s) / asked.where(asked > 0)
    h["line"] = (h.makespan_s <= DUE_S) & (h.dwell_max_s <= HOLD_S); h["wt"] = wt.fillna(np.inf)
    assert not len(h) or (h[["speed", "mech_s", "walk", "u"]].nunique().max() == 1 and (h.body.fillna("") == "").all()), "組の分け方に入れていない列が動いている"
    q = h.groupby(GROUP + ["R"]).agg(line=("line", "all"), wt=("wt", "mean")).reset_index()
    q["ok1"] = q.line & ((q.way != "hand") | (q.wt <= CALL_S))
    q = q.sort_values("R").groupby(GROUP).agg(Rs=("R", lambda s: [int(x) for x in s]), ok=("ok1", lambda s: [bool(x) for x in s])).reset_index()
    q["sim"] = [need_level(r, o) for r, o in zip(q.Rs, q.ok)]
    return q


def machine_error(z):
    """必要台数の外れを台数で数える。z は、列 Rs・ok（水準ごとに、シミュレーションで制約を満たしたか）・sim・model の在る組。式の台数は、評価した水準のうち、それ以上で最小の水準に直す（steps と同じ）。
    返す物: 式にも記録にも必要台数が在る組の数、その組の平均絶対誤差 [台] と 1 台以内の割合、必要台数の有無の一致、式に必要台数が在る組の数、その台数で制約を満たす割合。"""
    lev = lambda Rs, m: next((i for i, r in enumerate(Rs) if m and r >= m), None); i = [lev(a, m) for a, m in zip(z.Rs, z.model)]
    mod = np.array([a[k] if k is not None else 0 for a, k in zip(z.Rs, i)]); sim = z.sim.fillna(0).astype(int).to_numpy(); met = np.array([bool(o[k]) for o, k in zip(z.ok, i) if k is not None]); f = (mod > 0) & (sim > 0); d = np.abs(mod - sim)[f]
    return dict(両方に在る組=int(f.sum()), 平均絶対誤差=d.mean() if len(d) else np.nan, 一台以内=(d <= 1).mean() if len(d) else np.nan, 有無の一致=((mod > 0) == (sim > 0)).mean(), 式に在る組=len(met), 制約を満たす=met.mean() if len(met) else np.nan)


def needs(q, mneed):
    """組ごとに、式の必要台数（model）と、水準の差（st ＝ 式 − 記録）を足す。数えるのは、水準が 3 つ以上ある組。"""
    q = q.copy(); q["model"] = [mneed[gkey(r)] for r in q.to_dict("records")]
    q["st"] = [steps(r, v, a) for r, v, a in zip(q.Rs, q.model, q.sim)]
    z = q[q.Rs.map(len) >= 3]; out = {}
    for way, x in z.groupby("way"):
        out[way] = dict(組=len(x), 同じ=float((x.st == 0).mean()), 前後1水準まで=float((x.st.abs() <= 1).mean()), 少なく2水準以上=float((x.st <= -2).mean()), 多く2水準以上=float((x.st >= 2).mean()))
    print("\n2 必要台数（水準が 3 つ以上ある組。水準の差 ＝ 式 − 記録）\n" + (pd.DataFrame(out).T.round(3).to_string() if out else "組が無い"))
    if len(z): print("\n必要台数の外れ（台数。同じ組）\n" + pd.DataFrame({**{str(w): machine_error(x) for w, x in z.groupby("way")}, "合わせて": machine_error(z)}).T.round(3).to_string())
    return q


# ---------- 3 設計の選択 ----------
def choice(rows):
    """圃場 × 料金ごとに、式で選んだ設計（D）と、記録で選んだ設計（E）。損 ＝ 式が選んだ設計の記録の費用 ÷ 記録の最小の費用 − 1。破り ＝ 式が選んだ設計が、記録で制約を超える。"""
    by = defaultdict(list)
    for r in rows: by[r.farm, r.design, r.kappa].append(r)
    full = {k: sorted(rs, key=lambda r: r.rep) for k, rs in by.items()}; val = F.options(full, P.fair_hours)
    keys = [(f, d, k, rs[0].body) for (f, d, k), rs in full.items()]; pick = model_choice(keys); rec = defaultdict(dict); out = []
    for x, v in val.items(): rec[x[0]][x] = v
    for (f, s), x in pick.items():
        e = best(rec[f], f, s); co = lambda y: val[f, *y][1] + val[f, *y][2] * price(y[0], s)
        out.append(dict(圃場=name(f), 料金=s, 選んだ=x is not None, 破り=bool(x) and not val[f, *x][0], 損=(co(x) / co(e) - 1) if x and e else np.nan, 選び=str(x and (x[1].way, x[1].crate, x[1].N, x[1].R, x[1].depot, x[2])),
                        種類=x and x[0], 種類E=e and e[0], 台数差=(x[1].R - e[1].R) if x and e else np.nan, 段階一致=bool(x and e) and P.STAGE[x[0]] == P.STAGE[e[0]]))
    t = pd.DataFrame(out); ok = t[~t.破り]
    print(f"\n3 設計の選択: 組み合わせ {len(t)}  式で選べない {int((~t.選んだ).sum())}  記録で制約を超えた {int(t.破り.sum())}（圃場 {t[t.破り].圃場.nunique()}）  費用の増加の平均 {100 * ok.損.mean():.2f}%  段階の一致 {t.段階一致.mean():.3f}")
    return t


# ---------- 4 損益分岐料金 ----------
def sim_fee(rows, q, full):
    """記録の側。運搬ロボットを用いない設計は、記録で制約を満たす物の費用の最小。用いる設計は、hand・mech の組ごとに、記録の必要台数の設計で、記録で制約を満たす物。値は、その最大。"""
    by = defaultdict(list)
    for r in rows: by[r.farm, r.design, r.kappa].append(r)
    opt = F.options(by, P.fair_hours); ref = {}; best_ = {}
    for (f, kind, d, k), (ok, a, b) in opt.items():
        if ok and kind in ("self", "handcart", "cart"): ref[f] = min(ref.get(f, (9e9, None)), (a, str(d)))
    farm = {tuple(dataclasses.astuple(f)[1:]): f for f in full}
    for r in q.to_dict("records"):
        if r["sim"] is None or r["sim"] != r["sim"]: continue
        f = farm[gkey(r)[:6]]; d = A.Design(str(r["way"]), str(r["crate"]), int(r["N"]), int(r["sim"]), str(r["depot"])); x = opt.get((f, str(r["way"]), d, int(r["kappa"])))
        if x and x[0] and f in ref: best_[f] = max(best_.get(f, (-9e9, None)), (F.fee_of(ref[f][0], x[1], x[2], P.WAGE), str((d.way, d.crate, d.N, d.R, d.depot, int(r["kappa"])))))
    return ref, best_


def fees(rows, q, full, trials_by_farm, mneed):
    rs, bs = sim_fee(rows, q, full); rm, bm = F.break_even(trials_by_farm, mneed)
    t = pd.DataFrame([dict(圃場=name(f), **{k: getattr(f, k) for k in KEY}, 記録=bs.get(f, (np.nan,))[0], 式=bm.get(f, (np.nan,))[0], 相手_記録=rs.get(f, (np.nan,))[0], 相手_式=rm.get(f, (np.nan,))[0],
                           設計_記録=bs.get(f, (0, None))[1], 設計_式=bm.get(f, (0, None))[1]) for f in full])
    z = t.dropna(subset=["記録", "式"]); e = z.式 - z.記録
    print(f"\n4 損益分岐料金 [円/h]: 両方ある圃場 {len(z)}/{len(t)}" + (f"  記録の中央 {z.記録.median():.1f}  式の中央 {z.式.median():.1f}  差の中央 {e.median():.1f}  差の絶対値の中央 {e.abs().median():.1f}  30 円以内 {(e.abs() <= 30).mean():.3f}  50 円以内 {(e.abs() <= 50).mean():.3f}" if len(z) else ""))
    return t


def score(folder, out):
    d, rows, full, tb = read_all(folder)
    if not full: raise SystemExit("3 回とも条件がそろった圃場が無い。採点しない")
    out.mkdir(parents=True, exist_ok=True)
    times(d, rows).drop(columns=["error"]).to_csv(out / "time.csv", index=False)
    mneed = F.need_table([t for ts in tb.values() for t in ts]); q = needs(sim_need(d), mneed); q.to_csv(out / "need.csv", index=False)
    choice(rows).to_csv(out / "choice.csv", index=False)
    fees(rows, q, full, tb, mneed).to_csv(out / "fee.csv", index=False)


def selftest():
    """手で計算した値と比べる。初めの 2 つは決まりだけ、3 つめは費用の式（pick6.cost・fee.options）を通す。"""
    Rs = [1, 2, 3, 5]
    # 必要台数（記録）: ① 1 台だけ満たさない → 2。② 1 台は満たすが 2 台が満たさない → それ以上が全部満たすのは 3 から → 3。③ どれも満たさない → 無い。
    assert need_level(Rs, [False, True, True, True]) == 2
    assert need_level(Rs, [True, False, True, True]) == 3
    assert need_level(Rs, [False, False, False, False]) is None and need_level(Rs, [True, True, True, True]) == 1
    # 水準の差: ① 式 4 台 → 評価した水準では 5（4 番め）、記録 2（2 番め）→ ＋2。② 式 1、記録 3 → 1 番め − 3 番め ＝ −2。③ 式も記録も無い → 0。④ 式が無い、記録 5 → 5 番め − 4 番め ＝ ＋1。⑤ 式 2、記録 2 → 0。
    assert steps(Rs, 4, 2) == 2 and steps(Rs, 1, 3) == -2 and steps(Rs, 0, None) == 0 and steps(Rs, 0, 5) == 1 and steps(Rs, 2, 2) == 0
    # 台数の誤差（水準 1・2・3・5）: 式 4 → 5 台、記録 2 → 3 台違い。式 2、記録 3 → 1 台違いで、2 台は制約を満たさない。式 2・記録 2 → 0。式が無い・記録 5 → 有無が不一致。両方無い → 一致。
    x = pd.DataFrame(dict(Rs=[Rs] * 5, model=[4, 2, 2, 0, 0], sim=[2, 3, 2, 5, np.nan], ok=[[False, True, True, True], [False, False, True, True], [False, True, True, True], [False, False, False, True], [False] * 4])); r = machine_error(x)
    assert (r["両方に在る組"], r["式に在る組"]) == (3, 3) and abs(r["平均絶対誤差"] - 4 / 3) < 1e-12 and abs(r["一台以内"] - 2 / 3) < 1e-12 and abs(r["有無の一致"] - .8) < 1e-12 and abs(r["制約を満たす"] - 2 / 3) < 1e-12
    # 料金: 相手 100、用いる設計のほかの費用 70、台数 × 時間 20、賃金 1177 → 30 ÷ 20 × 1177 ＝ 1765.5
    assert abs(F.fee_of(100.0, 70.0, 20.0, 1177.0) - 1765.5) < 1e-9
    print("決まり: 必要台数 4 通り・水準の差 5 通り・台数の誤差 5 組・料金 1 通りが、手の計算と合った")
    f = A.Farm("check", 60.0, 40.0, "overhead", 3.0, 0.8, 6.0); row = lambda way, n, r, h, by=0: P.Row(f, A.Design(way, "kg20", n, r, "corner"), 2, "", 0, h, 100, 1.0, False, 0.0, by)
    # 借りる形の費用（賃金を 1 と置く）: 自己運搬 12 人 × 10 h ＝ 120。機構 6 人・2 台・12 h → a ＝ 72、b ＝ 2 × 12 ＝ 24。人が積む 6 人・2 台・12 h・ロボットの箱 90 → a ＝ 72 ＋ 90 × 10 s ÷ 3600 ＝ 72.25、b ＝ 24。
    o = F.options({(r.farm, r.design, r.kappa): [r] for r in (row("self1", 12, 0, 10.0), row("mech", 6, 2, 12.0), row("hand", 6, 2, 12.0, 90))}, lambda r: r.hours)
    v = {(kind, d.way): (ok, a, b) for (g, kind, d, k), (ok, a, b) in o.items()}
    assert v["self", "self1"] == (True, 120.0, 0.0) and v["mech", "mech"] == (True, 72.0, 24.0), v
    assert v["hand", "hand"][0] and abs(v["hand", "hand"][1] - 72.25) < 1e-9 and v["hand", "hand"][2] == 24.0, v
    # 損益分岐料金: 機構 (120 − 72) ÷ 24 × 賃金、人が積む (120 − 72.25) ÷ 24 × 賃金
    assert abs(F.fee_of(120.0, 72.0, 24.0, 1177.0) - 2354.0) < 1e-6 and abs(F.fee_of(120.0, 72.25, 24.0, 1177.0) - 2341.7396) < 1e-3
    # 制約: 完了 80 h を超える回は満たさない
    late = row("self1", 12, 0, 80.5); assert F.options({(late.farm, late.design, late.kappa): [late]}, lambda r: r.hours)[f, "self", late.design, 2][0] is False
    # 設計の選択: 料金 100 円で、自己運搬 120 と 機構 72 ＋ 24 × 100 ÷ 賃金 を比べる
    assert best(o, f, 100.0)[0] == ("mech" if 72 + 24 * 100 / P.WAGE < 72.25 + 24 * 100 / P.WAGE else "hand") and best(o, f, 1e6)[0] == "self"
    print("費用: 借りる形の a・b、損益分岐料金 2 通り、完了期限 1 通り、設計の選択 2 通りが、手の計算と合った（賃金", P.WAGE, "円/h、人が 1 箱を扱う時間", A.HAND_S, "s）")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "selftest": selftest()
    elif mode == "model": write_model(RV.trials(0), Path(sys.argv[2]))
    elif mode == "score": score(Path(sys.argv[2]), Path(sys.argv[3]))
    else: raise SystemExit(__doc__)
