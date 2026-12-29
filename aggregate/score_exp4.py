"""実験 4 の回し直し（計画書 3.25）の記録を、数理モデル（候補 B）の固定した値と照らす。シミュレーションはしない。式は呼ばない（固定した csv を読むだけ）。
cwd を公開リポジトリにして動かす:
  python -B score_exp4.py                        記録 ＝ このフォルダの out/、出力 ＝ このフォルダ
  python -B score_exp4.py <記録のフォルダ> <出力のフォルダ>   （作り物の行で台本を試す時）

読む物: out/ の machine_NNNNNN・narrow_NNNNNN・grid_NNNNNN の jsonl（try_ は読まない）。1 行 1 本（run_final_a.run_one の dict）。
  計画の表（run_final_a.table("machine")・table("narrow")・run_exp4.grid_table()）の番号と、中身（圃場・設計・変える値・種）が合う事を 1 本ずつ確かめる。合わない本が在れば止まる。
記録の必要台数: score_theory.sim_need をそのまま呼ぶ（線は完了 80 h・滞留の最大 4 h、hand は頼んだ箱の待ちの平均 30 s 以内。3 回の反復は、線は 3 回とも守る事、待ちは 3 回の平均。
  「その台数でも、それより多い全部の台数でも守る、いちばん少ない台数」＝ score_theory.need_level）。sim_need は走行・荷役が 1 つの値の表しか受けないので、走行 × 荷役ごとに分けて呼ぶ。
段の差: score_theory.steps（式 − 記録。水準の並び 1・2・3・5・8・無い。負は、式が少なく言う）。式の値は need_lv（0 は「無い」）。
照らすのは、計画の本が全部在って全部 ok の組だけ（そろわない組・ok でない本が在る組は、数を出して外す）。
出力: score_exp4.log、sim_map_speed_load.csv、sim_map_handling_rate.csv（必要台数の 0 は「無い」、空は「まだ出せない」）。
"""
import dataclasses, hashlib, json, os, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True
sys.path[:0] = [os.getcwd(), str(HERE), os.path.join(os.getcwd(), "model")]
import numpy as np, pandas as pd
import run_final_a as A
import run_exp4 as X
import validate as ST
ST.np, ST.pd = np, pd                                    # sim_need は score_theory の中の np を使う（もとは boot が入れる。boot は式を読み込むので呼ばない）

DM = HERE / "designmap"
SHA = {DM / "map_speed_load.csv": "4c847b0edc6e4b86f5875512f730850df826aa8ff1779177e53aaaf33bbfa271",
       DM / "map_handling_rate.csv": "7fa8aa793cb88a7a33c3ceece118c853bf8ae9feb2b04a146c4358ea260c9690",
       DM / "compare_sim.csv": "003fdfe64dc08ee21f298898c53a9ce6938bf62ea65cc5ad4532f09d3a155c99"}
CODE = {HERE / "run_exp4.py": "3799cf8270e2d005e44c67625d35ecb72a762ad7cab4d3f66323d7b29a34fec2",      # 計画書 3.25 の 2。違っても止まらない（知らせるだけ）
        Path(os.getcwd()) / "run_final_a.py": "4a9b30df36caee9c4e3413dba974aefe2a937cbf695990300f3167e5e18e8bd6"}
PLAN_N = {"machine": 15807, "narrow": 384, "grid": 5970}                 # 計画書 3.25 の 1（①16,191 ＋ grid 5,970 ＝ 22,161）
PLAN_SL, PLAN_HD = 7194, 1200                                            # ②・④の本数（計画書 3.25 の表）
LEVELS = list(X.RS)                                                      # 台数の水準 1・2・3・5・8
F6 = A.rep_farms(A.SMALL, A.TWO)
SHAPES = {(f.W, f.H, f.training, f.spacing) for f in F6}
FCOLS = [x.name for x in dataclasses.fields(A.Farm)]; DCOLS = [x.name for x in dataclasses.fields(A.Design)]; VCOLS = [x.name for x in dataclasses.fields(A.Var)]
NEEDS = "total_crates n_self n_self_waited makespan_s dwell_max_s wait_robot_s wait_self_s delivered_kg total_kg cpu_s".split()
LINE = dict(near=0.90, few=0.05)                    # 計画書 3.13 の線: 同じか隣 90% 以上・2 段以上少ない 5% 以下
CELL_SL, CELL_HD = ["farm", "way", "speed", "kappa"], ["farm", "way", "mech_s", "rate"]


class Log:
    """画面と log の両方に書く。"""
    def __init__(self, path): self.f = open(path, "w")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s); self.f.write(s + "\n"); self.f.flush()


def sha_of(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixed(say):
    """式の csv 3 つの sha256。1 つでも違えば、記録を開かずに止まる。"""
    bad = [p.name for p, h in SHA.items() if not p.is_file() or sha_of(p) != h]
    if bad: say("式の csv が、固定した sha256 と合わない:", bad); raise SystemExit(1)
    say("式の csv 3 つ: sha256 が固定の値と合った（map_speed_load.csv・map_handling_rate.csv・compare_sim.csv）")
    for p, h in CODE.items(): say(f"  {p.name}: sha256 が計画書の値と{'合う' if p.is_file() and sha_of(p) == h else '合わない（数えと中身の照らしは、今のコードで行う）'}")


def plans():
    """計画の表。部ごとに {番号: (圃場, 設計, 変える値)}。"""
    return {"machine": {t[0]: t[1:] for t in A.table("machine")}, "narrow": {t[0]: t[1:] for t in A.table("narrow")}, "grid": {t[0]: t[1:] for t in X.grid_table()}}


def flat(part, i, f, d, v): return dict(part=part, i=i, **dataclasses.asdict(f), **dataclasses.asdict(d), **dataclasses.asdict(v))


def read(folder, plan, say):
    """記録を読む。返すのは、計画と合った本の表（ok でない本も入る）と、全部そろったか。"""
    rows, done = [], True
    say(f"\n1 本数（記録 {folder}）")
    for part, want in plan.items():
        files = sorted(p for p in folder.glob(f"{part}_[0-9]*.jsonl")); got = {}; twice = other = broken = 0; wrong = []
        for p in files:
            for line in p.open():
                try: r = json.loads(line)
                except ValueError: broken += 1; continue
                if r.get("i") not in want: other += 1; continue
                f, d, v = want[r["i"]]
                same = (all(r.get(c) == getattr(f, c) for c in FCOLS) and all(r.get(c) == getattr(d, c) for c in DCOLS) and all(r.get(c) == getattr(v, c) for c in VCOLS) and r.get("seed") == A.seed_of(f, v))
                if not same: wrong.append(r["i"]); continue
                twice += r["i"] in got
                got[r["i"]] = dict(flat(part, r["i"], f, d, v), ok=int(r.get("ok", 0)), error=r.get("error", ""), **{k: r.get(k) for k in NEEDS})
        if wrong: say(f"  {part}: 番号と中身（圃場・設計・変える値・種）が計画と合わない本が {len(wrong)}（例 {wrong[:5]}）。照らさずに止まる"); raise SystemExit(1)
        assert len(want) == PLAN_N[part], f"計画の表の本数が計画書と違う: {part} {len(want)}"
        bad = [x for x in got.values() if x["ok"] != 1]; done &= len(got) == len(want)
        say(f"  {part}: ファイル {len(files)}  計画 {len(want)}  読んだ本 {len(got)}  足りない {len(want) - len(got)}  同じ番号が 2 回 {twice}  計画に無い行 {other}  読めない行 {broken}  ok でない {len(bad)}")
        if bad: say(f"    ok でないわけ: {dict(Counter((x['error'] or '終わらない・届かない')[:60] for x in bad))}")
        if bad: say(f"    ok でない本（運び方・混雑）: {dict(Counter((x['way'], x['body'] or '混雑なし') for x in bad))}")
        rows += list(got.values())
    n = len(rows); total = sum(PLAN_N.values()); one = sum(1 for x in rows if x["part"] != "grid")
    say(f"  合わせて: 読んだ本 {n} / 計画 {total}（① {one} / {PLAN_N['machine'] + PLAN_N['narrow']}、grid {n - one} / {PLAN_N['grid']}）  ok でない {sum(x['ok'] != 1 for x in rows)}")
    say("  → 全部そろった" if done else "  → 途中（在る分だけで続ける。下の値は結論に使わない）")
    cols = ["part", "i", *FCOLS, *DCOLS, *VCOLS, "ok", "error", *NEEDS]
    return pd.DataFrame(rows, columns=cols), done


def pick(df):
    """格子に当たる本を選ぶ。返すのは（走行 × 積載、荷役 × 収穫速度）。計画の表にも記録の表にも同じ関数を使う。"""
    shape = pd.Series([x in SHAPES for x in zip(df.W, df.H, df.training, df.spacing)], index=df.index, dtype=bool)
    base = (df.part.isin(["machine", "grid"]) & df.way.isin(["hand", "mech"]) & (df.crate == "kg20") & (df.N == 8) & (df.depot == "corner") & (df.body == "") & (df.walk == 0.0) & (df.u == A.U) & (df.case == "")
            & df.R.isin(LEVELS) & (df.split == "fit") & (df.yield_x == 1.0) & shape)
    sl = base & (df.rate == 3.5) & (df.mech_s == A.MECH_S) & df.kappa.isin(X.KS) & df.speed.isin(X.VS)
    hd = base & (df.way == "mech") & (df.kappa == A.KAPPA) & (df.speed == A.SPEED) & df.mech_s.isin(X.MS) & df.rate.isin(A.RATE["fit"])
    name = lambda x: x.assign(farm=[ST.name(A.Farm(*t)) for t in zip(*(x[c] for c in FCOLS))])
    return name(df[sl]), name(df[hd])


def cells(pl, rec, cell):
    """組（圃場 × 手順 × 2 つの軸）ごとに、記録の必要台数と各台数の完了時間（ok の本の平均）。pl は計画の本、rec は記録の本。"""
    key = lambda x: x.groupby(cell + ["R"]).size().to_dict()
    ok = rec[rec.ok == 1]; n_plan, n_got, n_ok = key(pl), key(rec), key(ok)
    T = (ok.groupby(cell + ["R"]).makespan_s.mean() / 3600.0).to_dict() if len(ok) else {}
    need = {}
    for (v, s), g in ok.groupby(["speed", "mech_s"]):                     # sim_need は、走行・荷役が 1 つの値の表だけを受ける
        q = ST.sim_need(g)
        for r in q.to_dict("records"):
            f = ST.name(A.Farm("fit", *(r[c] for c in ST.KEY))); k = tuple({"farm": f, "way": r["way"], "speed": v, "kappa": r["kappa"], "mech_s": s, "rate": r["rate"]}[c] for c in cell)
            assert k not in need, f"1 つの組に、必要台数が 2 つ出た: {k}"
            need[k] = (r["Rs"], r["ok"], None if r["sim"] is None or r["sim"] != r["sim"] else int(r["sim"]))
    out = []
    for k in dict.fromkeys(tuple(x) for x in pl[cell].itertuples(index=False, name=None)):
        Rs = [r for r in LEVELS if (*k, r) in n_plan]; a = sum(n_plan[(*k, r)] for r in Rs); b = sum(n_got.get((*k, r), 0) for r in Rs); c = sum(n_ok.get((*k, r), 0) for r in Rs)
        row = dict(zip(cell, k), levels="/".join(map(str, Rs)), n_plan=a, n_got=b, n_ok=c, complete=a == c)
        if row["complete"]:
            rs, oks, sim = need[k]; assert rs == Rs, f"必要台数を数えた段が、計画の段と違う: {k} {rs} {Rs}"
            row.update(sim_need=sim or 0, line_ok="/".join(str(int(x)) for x in oks), sim_T_h_at_need=T[(*k, sim)] if sim else np.nan)
        else:
            row.update(sim_need=np.nan, line_ok="", sim_T_h_at_need=np.nan)
        for r in LEVELS: row[f"sim_T_h_R{r}"] = T.get((*k, r), np.nan); row[f"sim_n_R{r}"] = n_ok.get((*k, r), 0)
        out.append(row)
    return pd.DataFrame(out)


def step_of(sim, lv):
    """段の差（式 − 記録）。記録の 0 は「無い」。まだ出せない組は空。"""
    return [ST.steps(LEVELS, int(m), int(s) or None) if s == s else np.nan for s, m in zip(sim, lv)]


def rate(x):
    if not len(x): return dict(組=0)
    return dict(組=len(x), 同じ=round(float((x.step == 0).mean()), 3), 隣まで=round(float((x.step.abs() <= 1).mean()), 3), 少なく2段=round(float((x.step <= -2).mean()), 3), 多く2段=round(float((x.step >= 2).mean()), 3),
                少なく1段=int((x.step == -1).sum()), 多く1段=int((x.step == 1).sum()))


def report(say, t, title, done, ways=("hand", "mech")):
    """段の差の割合（全体・手順ごと・前に照らした点と外挿の点）と、線との比べ。"""
    z = t[t.complete]; say(f"\n{title}  組 {len(t)}  照らす組（計画の本が全部在って全部 ok）{len(z)}  そろわない組 {int((t.n_got < t.n_plan).sum())}  ok でない本が在る組 {int((t.n_ok < t.n_got).sum())}")
    if not len(z): say("  照らす組が無い"); return
    say(f"  記録の必要台数の数（0 は無い）: {dict(sorted(Counter(z.sim_need.astype(int)).items()))}   式の need_lv の数: {dict(sorted(Counter(z.model_need_lv.astype(int)).items()))}")
    groups = [("全体", z)] + [(f"  {w}", z[z.way == w]) for w in ways] + [("前に照らした点", z[z.seen])] + [(f"  {w}", z[z.seen & (z.way == w)]) for w in ways] + [("外挿の点", z[~z.seen])] + [(f"  {w}", z[~z.seen & (z.way == w)]) for w in ways]
    for label, x in groups: say(f"  {label}: {rate(x)}")
    for w in ways:
        x = rate(z[z.way == w])
        if x["組"]: say(f"  線（同じか隣 {LINE['near']} 以上・2 段以上少ない {LINE['few']} 以下） {w}: {'守る' if x['隣まで'] >= LINE['near'] and x['少なく2段'] <= LINE['few'] else '守らない'}{'' if done else '（途中。結論に使わない）'}")


def times(say, t, pairs, label):
    """完了時間。同じ台数どうしで |式 ÷ 記録 − 1| < 0.1 の割合。pairs は（式の列, 記録の列を出す関数）。"""
    z = t[t.complete]; e = []
    for mcol, scol in pairs:
        for r in z.to_dict("records"):
            s = scol(r)
            if s is not None and r[mcol] == r[mcol] and r.get(s, np.nan) == r.get(s, np.nan): e.append((r["way"], r["seen"], r[mcol] / r[s] - 1.0))
    e = pd.DataFrame(e, columns=["way", "seen", "e"])
    f = lambda x: f"点 {len(x)}  10% 内 {float((x.e.abs() < 0.1).mean()):.3f}  符号つき中央 {100 * x.e.median():+.1f}%  絶対の中央 {100 * x.e.abs().median():.1f}%" if len(x) else "点 0"
    say(f"  完了時間（{label}。式 ÷ 記録 − 1）: 全体 {f(e)}")
    for w, x in e.groupby("way"): say(f"    {w}: {f(x)}")
    say(f"    前に照らした点: {f(e[e.seen])}"); say(f"    外挿の点: {f(e[~e.seen])}")


def old_table(say, sl, hd, cmp):
    """①の記録の必要台数が、result.md 4.1 の表（compare_sim.csv の sim_need。手で写した値）と同じか。"""
    a = {(r.farm, r.way, int(r.kappa), float(r.speed), 20.0): r.sim_need for r in sl.itertuples() if r.complete}
    a.update({(r.farm, r.way, 2, 0.5, float(r.mech_s)): r.sim_need for r in hd.itertuples() if r.complete and r.rate == 3.5})
    hit = [(k, int(a[k]), int(v)) for k, v in ((((r.farm, r.way, int(r.load), float(r.speed), float(r.mech_s))), r.sim_need) for r in cmp.itertuples()) if k in a]
    diff = [x for x in hit if x[1] != x[2]]
    say(f"\n4 result.md 4.1 の表（84 点）との一致: 比べた点 {len(hit)} / {len(cmp)}  同じ {len(hit) - len(diff)}  違う {len(diff)}")
    for k, new, old in diff: say(f"    違う: {k}  今回 {new}  表 {old}")


def show(say, t, way, col, row_key, col_key, names):
    """必要台数の一覧（行 ＝ row_key、圃場ごとに col_key の並び。X は無い、? はまだ出せない）。"""
    ch = lambda v: "?" if v != v else ("X" if int(v) == 0 else str(int(v)))
    x = t[t.way == way]
    for rk in sorted(x[row_key].unique()):
        y = x[x[row_key] == rk]; say(f"    {way} {row_key}={rk:g}: " + " ".join("".join(ch(v) for v in y[y.farm_shape == fn].sort_values(col_key)[col]) or "-" for fn in names))


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out"; out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
    out.mkdir(parents=True, exist_ok=True); say = Log(out / "score_exp4.log")
    say(f"== score_exp4 {time.strftime('%Y-%m-%d %H:%M:%S')}  記録 {folder}  出力 {out} ==")
    fixed(say)
    plan = plans(); d, done = read(folder, plan, say)
    pl = pd.DataFrame([flat(part, i, *t) for part, want in plan.items() for i, t in want.items()]); psl, phd = pick(pl); rsl, rhd = pick(d)
    assert (len(psl), len(phd)) == (PLAN_SL, PLAN_HD), f"格子に当たる計画の本数が計画書と違う: {len(psl)} {len(phd)}"
    for name, x in (("走行 × 積載", rsl), ("荷役 × 収穫速度", rhd)): assert not x.duplicated(FCOLS + DCOLS + VCOLS).any(), f"{name}: 同じ条件・同じ回の本が 2 つ在る"
    say(f"\n2 格子に当たる本: 走行 × 積載 {len(rsl)} / {PLAN_SL}（machine {int((rsl.part == 'machine').sum())}・grid {int((rsl.part == 'grid').sum())}）  荷役 × 収穫速度 {len(rhd)} / {PLAN_HD}（machine {int((rhd.part == 'machine').sum())}・grid {int((rhd.part == 'grid').sum())}）")
    shape = lambda s: s.str.replace(r" p[\d.]+$", "", regex=True); names = list(dict.fromkeys(shape(pd.Series([ST.name(f) for f in F6]))))
    cmp = pd.read_csv(DM / "compare_sim.csv")

    # ---- 走行速度 × 積載量 ----
    m = pd.read_csv(DM / "map_speed_load.csv"); m = m[m.speed.isin(X.VS) & m["load"].isin(X.KS)].rename(columns={"load": "kappa", "need": "model_need", "need_lv": "model_need_lv", "T_h": "model_T_h_at_need"})
    m = m[["farm", "way", "speed", "kappa", "model_need", "model_need_lv", "model_T_h_at_need", *[f"T_h_R{r}" for r in LEVELS]]].rename(columns={f"T_h_R{r}": f"model_T_h_R{r}" for r in LEVELS})
    assert len(m) == len(F6) * 2 * len(X.VS) * len(X.KS) and not m.duplicated(CELL_SL).any(), "map_speed_load.csv の行の数が合わない"
    sl = cells(psl, rsl, CELL_SL).merge(m, on=CELL_SL, how="left", validate="1:1"); assert sl.model_need_lv.notna().all(), "式の値が無い組が在る"
    seen = {(r.way, int(r.load), float(r.speed)) for r in cmp.itertuples() if r.mech_s == 20.0}
    sl["seen"] = [(w, int(k), float(v)) in seen for w, k, v in zip(sl.way, sl.kappa, sl.speed)]; sl["step"] = step_of(sl.sim_need, sl.model_need_lv); sl["farm_shape"] = shape(sl.farm)
    report(say, sl, "3a 走行速度 × 積載量（段の差 ＝ 式 need_lv − 記録）", done)
    times(say, sl, [(f"model_T_h_R{r}", (lambda row, r=r: f"sim_T_h_R{r}")) for r in LEVELS], "台数 1・2・3・5・8 のそれぞれ")
    say("  計画に無い段（runs() で落ちた台数。回していないので、守らない段として扱う）が在る組:", [(r.farm, r.way, r.speed, r.kappa, r.levels) for r in sl.itertuples() if r.levels != "/".join(map(str, LEVELS))])
    say("  必要台数の一覧（圃場の順 " + " / ".join(names) + "。1 つの圃場の中は積載 1〜10 箱の順）")
    for w in ("hand", "mech"):
        say(f"   記録 {w}"); show(say, sl, w, "sim_need", "speed", "kappa", names); say(f"   式 {w}"); show(say, sl, w, "model_need_lv", "speed", "kappa", names)
    cols = ["farm", "way", "speed", "kappa", "sim_need", "model_need_lv", "step", "model_need", "seen", "complete", "levels", "line_ok", "n_plan", "n_got", "n_ok", "sim_T_h_at_need", "model_T_h_at_need",
            *[f"sim_T_h_R{r}" for r in LEVELS], *[f"sim_n_R{r}" for r in LEVELS], *[f"model_T_h_R{r}" for r in LEVELS]]
    sl[cols].rename(columns={"kappa": "load"}).round(4).to_csv(out / "sim_map_speed_load.csv", index=False)

    # ---- 荷役の時間 × 収穫速度（mech。機構の荷役 mech_s を変えた行） ----
    h = pd.read_csv(DM / "map_handling_rate.csv"); h = h[(h.way == "mech") & (h.varied == "mech_s") & h.handling_s.isin(X.MS) & h.rate.isin(A.RATE["fit"])]
    assert len(h) == len(F6) * len(X.MS) * len(A.RATE["fit"]) and (h.speed == A.SPEED).all() and (h["load"] == A.KAPPA).all() and not h.duplicated(["farm", "handling_s"]).any(), "map_handling_rate.csv の行の数が合わない"
    h = h.rename(columns={"handling_s": "mech_s", "need": "model_need", "need_lv": "model_need_lv", "T_h": "model_T_h_at_need", "R_base": "model_R_base", "T_h_Rbase": "model_T_h_Rbase"})[["farm", "way", "mech_s", "rate", "model_need", "model_need_lv", "model_T_h_at_need", "model_R_base", "model_T_h_Rbase"]]
    hd = cells(phd, rhd, CELL_HD).merge(h, on=CELL_HD, how="left", validate="1:1"); assert hd.model_need_lv.notna().all(), "式の値が無い組が在る"
    seen_s = {float(r.mech_s) for r in cmp.itertuples() if r.way == "mech" and r.load == A.KAPPA and r.speed == A.SPEED}
    hd["seen"] = [(r == 3.5) and (float(s) in seen_s) for s, r in zip(hd.mech_s, hd.rate)]; hd["step"] = step_of(hd.sim_need, hd.model_need_lv); hd["farm_shape"] = shape(hd.farm)
    report(say, hd, "3b 荷役の時間 × 収穫速度（mech。段の差 ＝ 式 need_lv − 記録）", done, ways=("mech",))
    times(say, hd, [("model_T_h_at_need", lambda row: f"sim_T_h_R{int(row['model_need'])}" if row["model_need"] in LEVELS else None), ("model_T_h_Rbase", lambda row: f"sim_T_h_R{int(row['model_R_base'])}" if row["model_R_base"] in LEVELS else None)],
          "式の必要台数の台数と、基準の必要台数 R_base の台数。式の値がその 2 つしか固定の csv に無い。水準 1・2・3・5・8 に当たる時だけ")
    lack = h.merge(hd[CELL_HD], on=CELL_HD, how="left", indicator=True); lack = lack[lack._merge == "left_only"]
    say(f"  式の csv に在って計画に無い組（runs() で全部の台数が落ちた。照らさない）: {len(lack)}  収穫速度ごと {dict(Counter(lack.rate))}  式の need が 0 の数 {int((lack.model_need == 0).sum())}")
    say("  必要台数の一覧（圃場の順 " + " / ".join(names) + "。1 つの圃場の中は荷役 5・10・20・30・40 s の順。- は計画に無い）")
    say("   記録 mech"); show(say, hd, "mech", "sim_need", "rate", "mech_s", names); say("   式 mech"); show(say, hd, "mech", "model_need_lv", "rate", "mech_s", names)
    cols = ["farm", "way", "mech_s", "rate", "sim_need", "model_need_lv", "step", "model_need", "seen", "complete", "levels", "line_ok", "n_plan", "n_got", "n_ok", "sim_T_h_at_need", "model_T_h_at_need", "model_R_base", "model_T_h_Rbase",
            *[f"sim_T_h_R{r}" for r in LEVELS], *[f"sim_n_R{r}" for r in LEVELS]]
    hd[cols].rename(columns={"mech_s": "handling_s"}).round(4).to_csv(out / "sim_map_handling_rate.csv", index=False)

    old_table(say, sl, hd, cmp)
    say(f"\n書いた物: {out / 'score_exp4.log'}  {out / 'sim_map_speed_load.csv'}  {out / 'sim_map_handling_rate.csv'}" + ("" if done else "\n途中の記録で出した値。結論に使わない"))


if __name__ == "__main__":
    main()
