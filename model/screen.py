"""必要台数の候補を数理モデルで絞り、シミュレーションで確定する手順。式 (5) の必要台数は、候補を、求めた水準とその前後 1 水準に絞るために用い、台数は、候補をシミュレーションで評価して確定する。
リポジトリの頭のフォルダで動かす。

  python model/screen.py selftest                                  手順を、手で追った例と比べる（記録は要らない）
  python model/screen.py candidates <need_model.csv> <出力の csv>   記録は要らない。検証用の 72 圃場の組ごとに、評価する台数の水準と、式の水準の前後 1 水準の候補を書く
                                                                   （need_model.csv は python model/validate.py model <フォルダ> が書く）
  python model/screen.py count <need.csv>                          記録が要る。need.csv は python model/validate.py score が書く（列 Rs・ok・sim・model・st を読む）。
                                                                   候補の中にシミュレーションの必要台数が入る割合と、確定に要る水準の数を、水準が 3 つ以上の組と、すべての組で数える

確定の手順（settle）: 式の水準から始める。その水準が制約を満たせば 1 水準ずつ下へ、満たさなければ 1 水準ずつ上へ進み、「満たす水準のすぐ下が満たさない」所で止める（端に着いたら止める）。
式が「無い」と言う時は、最も上の水準から始める。式の台数が水準の間に在る時は、すぐ上の水準から始める。"""
import ast, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, pandas as pd

GROUP = ["W", "H", "training", "spacing", "yield_x", "rate", "way", "crate", "N", "depot", "kappa"]


def start(Rs, model):
    """式の必要台数 model（0 は「無い」）の、水準の番号。Rs は評価する台数の水準（小さい順）。「無い」と水準より上は、水準の数（最も上の 1 つ上）。水準の間は、すぐ上の水準。"""
    model = int(model) if model == model and model else 0
    if model in Rs: return Rs.index(model)
    return len(Rs) if model == 0 or model > Rs[-1] else int(np.searchsorted(Rs, model))


def window(Rs, model, w=1):
    """候補: 式の水準と、その前後 w 水準（水準の端で切れる。式が「無い」の時は、最も上の水準から w 水準）。"""
    i = start(Rs, model); return Rs[max(i - w, 0):min(i + w, len(Rs) - 1) + 1]


def settle(Rs, ok, model):
    """確定の手順。ok は、水準ごとに、シミュレーションで制約を満たしたか。返す物: 確定した台数（無ければ 0）と、評価した水準の数。"""
    L = len(Rs); i = min(start(Rs, model), L - 1); seen = {i}
    if ok[i]:
        while i > 0 and ok[i - 1]: i -= 1; seen.add(i)
        if i > 0: seen.add(i - 1)
        return Rs[i], len(seen)
    while i < L - 1 and not ok[i]: i += 1; seen.add(i)
    return (Rs[i] if ok[i] else 0), len(seen)


def levels(trials):
    """組（圃場・運搬手段・箱・人数・集荷拠点・積載量）→ 評価する台数の水準（小さい順）。hand・mech だけ。"""
    import dataclasses
    out = {}
    for i, f, d, v in trials:
        if d.way in ("hand", "mech"): out.setdefault((*dataclasses.astuple(f)[1:], d.way, d.crate, d.N, d.depot, v.kappa), set()).add(d.R)
    return {k: sorted(v) for k, v in out.items()}


def candidates(need_csv, out):
    import run_validation as RV
    lv = levels(RV.trials(0)); n = pd.read_csv(need_csv); key = lambda r: (float(r["W"]), float(r["H"]), str(r["training"]), float(r["spacing"]), float(r["yield_x"]), float(r["rate"]), str(r["way"]), str(r["crate"]), int(r["N"]), str(r["depot"]), int(r["kappa"]))
    need = {key(r): int(r["model"]) for r in n.to_dict("records")}; miss = [k for k in lv if k not in need]
    if miss: raise SystemExit(f"need_model.csv に無い組が {len(miss)}（例 {miss[0]}）")
    t = pd.DataFrame([dict(zip(GROUP, k), levels=Rs, model=need[k], candidates=window(Rs, need[k])) for k, Rs in lv.items()]); t.to_csv(out, index=False)
    z = t[t.levels.map(len) >= 3]; a, c = z.levels.map(len), z.candidates.map(len)
    print(f"組 {len(t)}（水準が 3 つ以上 {len(z)}）  水準の数 平均 {a.mean():.2f}  候補の水準 平均 {c.mean():.2f}  条件の比 {c.sum() / a.sum():.3f}  式が「無い」 {int((z.model == 0).sum())} 組")


def count(need_csv):
    n = pd.read_csv(need_csv); n["Rs"] = n.Rs.map(ast.literal_eval); n["ok"] = n.ok.map(ast.literal_eval); z = n[n.Rs.map(len) >= 3]
    for way, g in list(z.groupby("way")) + [("合わせて（水準が 3 つ以上の組）", z), ("合わせて（すべての組）", n)]:
        L = g.Rs.map(len).to_numpy(); sim = g.sim.fillna(0).astype(int).to_numpy(); st = g.st.to_numpy(); k = np.array([len(window(rs, m)) for rs, m in zip(g.Rs, g.model)])
        r = np.array([settle(rs, ok, m) for rs, ok, m in zip(g.Rs, g.ok, g.model)])
        print(f"{way}: 組 {len(g)}  水準の数 平均 {L.mean():.2f}  候補（前後 1 水準）に記録の必要台数が入る {np.mean(np.abs(st) <= 1):.4f}  候補の水準 平均 {k.mean():.2f}（全部の水準に対する比 {k.sum() / L.sum():.3f}）")
        print(f"   確定の手順: 答えが記録の必要台数と同じ {np.mean(r[:, 0] == sim):.4f}（違う {int((r[:, 0] != sim).sum())} 組）  評価した水準 平均 {r[:, 1].mean():.2f}（中央 {np.median(r[:, 1]):.0f}・最大 {r[:, 1].max():.0f}）  全部の水準に対する比 {r[:, 1].sum() / L.sum():.3f}")


def selftest():
    Rs = [1, 2, 3, 5, 8]
    # 候補: 式 3 台 → 2・3・5。式 1 台 → 1・2。式 4 台（水準の間）→ すぐ上の 5 を中心に 3・5・8。式が無い → 最も上の 8 だけ。式 9 台（水準より上）→ 8 だけ。
    assert window(Rs, 3) == [2, 3, 5] and window(Rs, 1) == [1, 2] and window(Rs, 4) == [3, 5, 8] and window(Rs, 0) == [8] and window(Rs, 9) == [8]
    # 確定: 記録は 3 台以上で満たす。式 3 台 → 3 を見て満たす、2 を見て満たさない → 3 台・2 水準。式 1 台 → 1・2・3 → 3 台・3 水準。式 8 台 → 8・5・3・2 → 3 台・4 水準。
    ok = [False, False, True, True, True]
    assert settle(Rs, ok, 3) == (3, 2) and settle(Rs, ok, 1) == (3, 3) and settle(Rs, ok, 8) == (3, 4)
    # どの水準も満たさない: 式 2 台 → 2・3・5・8 と上がって 0 台・4 水準。全部満たす: 式 2 台 → 2・1 → 1 台・2 水準。式が無い → 8・5・3・2・1 → 1 台・5 水準。
    assert settle(Rs, [False] * 5, 2) == (0, 4) and settle(Rs, [True] * 5, 2) == (1, 2) and settle(Rs, [True] * 5, 0) == (1, 5)
    print("候補 5 通り・確定の手順 6 通りが、手で追った例と合った")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "selftest": selftest()
    elif mode == "candidates": candidates(sys.argv[2], sys.argv[3])
    elif mode == "count": count(sys.argv[2])
    else: raise SystemExit(__doc__)
