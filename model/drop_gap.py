"""数理モデルから、箱の間の距離 g を除いた場合の分析（論文の 6.1 節の本文の値）。検証の結果を得た後に加えた分析である。リポジトリの最上位のフォルダで動かす。シミュレーションは実行しない。

  python model/validate.py score <記録のフォルダ> <採点の出力のフォルダ>     先に動かす（time.csv・need.csv を書く。記録が要る）
  python model/drop_gap.py <採点の出力のフォルダ> [並列の数]

箱の間の距離 g は、1 往復で続けて積む 2 つの箱の間を機械が走る距離（machine.gap）。これを 0 に置き換え、ほかの式・入力・採点の決まりは変えずに、完了時間と必要台数を計算し直す。係数を合わせ直すことはしない。
滞留時間を上限と比べる時の余裕（model.dwell の spread=True）のうち、畝に沿う距離の分（alu）は、machine.gap ではなく model.dwell の中で足すため、残る。
数える物（tab_baseline.csv と同じ）: 完了時間の誤差が 10% 以内の試行の割合、必要台数の水準がシミュレーションと同じ組の割合（評価した台数が 3 水準以上の組）、モデルの台数で制約を満たす組の割合。
「full」は元のモデルで、time.csv・need.csv の値と一致する事を確かめる（違えば止まる）。"""
import ast, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd, machine as K, model as M, validate as V

_GAP = K.gap; WAYS = {"hand": "handed", "mech": "placed"}; RUN = ["speed", "mech_s", "walk", "u"]
COND = V.GROUP + ["R"] + RUN + ["C"]                                       # 完了時間が決まる列（C ＝ 記録の収穫量から求めた箱の数）


def no_gap(g): return tuple(np.zeros_like(np.asarray(x, float)) for x in _GAP(g))


def work(job):
    """(何を, 除くか, 表) → 完了時間 [s] か必要台数。"""
    what, drop, g = job; K.gap = no_gap if drop else _GAP
    return pd.Series(np.asarray(M.model(g) if what == "time" else M.need(g), float), index=g.index)


def main(out, procs):
    t = pd.read_csv(out / "time.csv", low_memory=False); t = t[t.way.isin(list(WAYS))].copy(); q = pd.read_csv(out / "need.csv"); q["Rs"], q["ok"] = q.Rs.map(ast.literal_eval), q.ok.map(ast.literal_eval)
    c = t.groupby(COND, dropna=False).ngroup(); u = t[~c.duplicated()]                                       # 3 回の反復で同じ条件は 1 度だけ計算する
    assert (t[RUN].nunique() == 1).all(); g = M.geo(q[V.GROUP].assign(split="new", body="", R=1, **{k: t[k].iloc[0] for k in RUN}))
    jobs = [(w, d, x.iloc[i::24]) for w, x in (("time", u), ("need", g)) for d in (False, True) for i in range(24)]
    with Pool(procs) as p: res = p.map(work, jobs, chunksize=1)
    get = lambda w, d: pd.concat([r for (a, b, _), r in zip(jobs, res) if (a, b) == (w, d)]); rows = []
    for d in (False, True):
        e = c.map(pd.Series(get("time", d).loc[u.index].to_numpy(), index=c[u.index])) / t.makespan_s - 1; n = get("need", d).loc[q.index].astype(int); assert e.notna().all()
        if not d: assert (e - t.e).abs().max() < 1e-9 and (n == q.model).all(), "元のモデルの値が、採点の出力と合わない"
        z = q.assign(model=n, st=[V.steps(r, int(m), None if s != s else int(s)) for r, m, s in zip(q.Rs, n, q.sim)]); z = z[z.Rs.map(len) >= 3]
        for w, name in WAYS.items():
            y = z[z.way == w]; x = e[t.way == w]
            rows.append(dict(model="without the distance between crates" if d else "full", procedure=name, trials=len(x), time_within_10pct=(x.abs() < .1).mean(), sets=len(y), same=(y.st == 0).mean(), constraints_met=V.machine_error(y)["制約を満たす"]))
    r = pd.DataFrame(rows).round(6); print(r.to_string(index=False)); r.to_csv(out / "drop_gap.csv", index=False)


if __name__ == "__main__": main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4)
