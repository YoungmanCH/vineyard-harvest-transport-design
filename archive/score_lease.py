"""前の版の式（model/fitted.py）の確かめ: 設計の選び方どうしの比べ（A〜F・Q）を、収穫期に借りる費用の形で行う。論文では使っていない。使い方は score.py と同じ（pick・score）。
式・係数・余裕・選び方は score.py と model/fitted.py（fixed.json に記録した時点の物）をそのまま使い、費用の形と値段の点だけを替える。"""
import os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path[:0] = [str(HERE), "."]
import score as S
P, M, A = S.P, S.M, S.A; FEES = (50.0, 100.0, 200.0, 300.0, 500.0, 1000.0)      # ロボット 1 台 1 時間の料金 [円]
S.FIXED = HERE / "fixed_lease.json"; S.MAIN = P.Mode(buy=False); P.SHARE = FEES
S.price = lambda kind, fee, farm: 0.0 if kind in ("self", "handcart", "cart") else fee / P.WAGE


def options(rows, hours, formula=False):
    """score.py の options と同じ。借りる形では b ＝ 台数 × 時間が回ごとに違うので、b も回の平均にする。"""
    out = {}
    for (f, d, k), rs in rows.items():
        late = 1 + S.Z * A.U / np.sqrt(d.N) if formula else 1.0; ok = all(r.hours * late <= S.DUE and r.wait_h <= S.HOLD for r in rs)
        for kind in P.kinds(d.way): a, b = np.mean([P.cost(kind, r, S.MAIN, hours(r)) for r in rs], axis=0); out[f, kind, d, k] = bool(ok), float(a), float(b)
    return out


S.options = options


def main():
    if sys.argv[1] == "score":
        t, _ = S.score(sys.argv[2], sys.argv[3].split(","), int(os.environ.get("NEED", 3))); t["値段"] *= 1e4; t.to_pickle(os.environ["OUT"]) if os.environ.get("OUT") else None
        g = t.groupby(["範囲", "方法"]); z = t[~t.破り].groupby(["範囲", "方法"])
        print(S.pd.DataFrame({"数": g.size(), "無いと言った": g.選んだ.apply(lambda x: int((~x.astype(bool)).sum())), "破り": g.破り.sum(), "破りがある圃場": t[t.破り].groupby(["範囲", "方法"]).圃場.nunique(), "損 平均%": 100 * z.損.mean(), "損 中央%": 100 * z.損.median(), "損 最大%": 100 * z.損.max(), "段階一致": g.段階一致.mean(), "台数差 0": g.台数差.apply(lambda x: (x == 0).mean())}).round(3).to_string())
    elif sys.argv[1] == "pick":
        import dataclasses, json, time, run_final_extra as X
        keys = list(dict.fromkeys((f, d, v.kappa, v.body) for t in (A.check_jam(), X.check_jam_mid()) for f, d, v in t if v.body or d.way in A.CARTS)); farms = sorted({k[0] for k in keys}, key=str); fm = S.formulas(keys); out = []
        for n in fm:
            for f in farms:
                for s in FEES:
                    for g, only in S.GROUPS.items():
                        x = S.best(fm[n][f], f, s, (lambda kind, d, k: True) if only is None else (lambda kind, d, k: kind == only)); out.append(dict(method=n, farm=dataclasses.asdict(f), fee=s, group=g, pick=x and dict(kind=x[0], design=dataclasses.asdict(x[1]), kappa=x[2])))
        Path(sys.argv[2]).write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), coef=M.COEF, picks=out), ensure_ascii=False, indent=0)); print(len(out), "圃場", len(farms), "選べない", sum(x["pick"] is None for x in out))


if __name__ == "__main__": main()
