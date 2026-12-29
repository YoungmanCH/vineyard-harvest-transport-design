"""図の元の表を作る（新しい計算はしない）。compare（373 圃場・混雑なし・1 回）を 1 本 1 行に縮める。畝間 2.3 m 未満の垣根の cart_near は、直した後（f35/in）の記録に替える。tree8 で動かす。
usage: figdata3.py <compare の jsonl> <f35/in の compare の jsonl> <出力 pkl>
 列: 圃場、運び方、人数 N、台数 R、積載、箱、拠点、hours（8 人以下は引いた速さで割り戻した完了時間）、wait_h（箱の滞留の最大）、people（運転・操作・荷降ろしの人も入れた全員）、people_remote（同じ動きを遠隔操作で行う時の全員）"""
import sys, json; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
Q = Path(__file__).resolve().parent; sys.path[:0] = [str(Q), str(Q.parent), "."]; sys.dont_write_bytecode = True
import pandas as pd, pick6 as P
KEY = ["W", "H", "training", "spacing", "yield_x", "rate"]


def part(job):
    path, i, n = job; out = []
    for j, l in enumerate(open(path)):
        if j % n != i: continue
        r = json.loads(l)
        if r["exp"] != "compare" or not r["ok"] or r["body"]: continue
        w = P.of_record(r); k = P.kinds(r["way"])
        out.append((r["i"], *(r[x] for x in KEY), r["way"], r["crate"], r["N"], r["R"], r["depot"], r["kappa"], P.fair_hours(w), w.wait_h, P.people(k[0], w.design, True), P.people("remote", w.design, True) if "remote" in k else 0))
    return out


if __name__ == "__main__":
    c = ["i", *KEY, "way", "crate", "N", "R", "depot", "kappa", "hours", "wait_h", "people", "people_remote"]
    with ProcessPoolExecutor(5) as ex: a, b = (pd.DataFrame([x for o in ex.map(part, [(p, i, 5) for i in range(5)]) for x in o], columns=c) for p in sys.argv[1:3])
    old = a.i.isin(b.i); print("全部", len(a), "替えた本", int(old.sum()), "直した方", len(b), b.way.unique(), "完了時間の違い", (a[old].set_index("i").hours - b.set_index("i").hours).abs().gt(1e-9).sum())
    d = pd.concat([a[~old], b]).reset_index(drop=True); d.to_pickle(sys.argv[3]); print(len(d), d.groupby(KEY).ngroups); print(d.groupby("way").size().to_string())
