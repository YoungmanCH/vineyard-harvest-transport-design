"""必要台数 R*（式 (5)）を設計の組ごとに出し、損益分岐料金 φ*（式 (6)）を圃場ごとに出す。式は model.py、費用の定義は pick6.cost（収穫期に借りる形）。
trials は（番号, 圃場 run_final_a.Farm, 設計 run_final_a.Design, 条件 run_final_a.Var）の並び。"""
import dataclasses, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, pandas as pd
import model as M, pick6 as P, run_final_a as A
DUE, HOLD = P.CENTER; Z = 2.0; LEASE = P.Mode(buy=False)         # 完了期限 [h]・滞留時間の上限 [h]、完了時間のばらつきの余裕の倍率、借りる形


def fee_of(ref, a, b, wage):
    """式 (6): φ* [円/h] ＝（運搬ロボットを用いない設計の費用 − 用いる設計の、料金のほかの費用）÷（台数 × 時間）× 賃金。費用は、賃金を 1 と置いた、人の拘束時間の合計。"""
    return (ref - a) / b * wage


def table(keys):
    """（圃場, 設計, 積載量, 機体）の並び → 式に渡す表。"""
    r = [dict(dataclasses.asdict(f), **dataclasses.asdict(d), kappa=k, body=b, speed=A.SPEED, mech_s=A.MECH_S, walk=0.0, u=A.U) for f, d, k, b in keys]
    return M.geo(pd.DataFrame(r))


def rows(keys):
    """（圃場, 設計, 積載量, 機体）の並び → 式の値から作った、費用の計算に要る行。"""
    d = table(keys); o = M.model(d, parts=True); s = M.dwell(d, o)
    return {(f, x, k): [P.Row(f, x, k, b, 0, o[0][i] / 3600, int(round(d.C[i])), s[i] / 3600, True, o[4][i], int(round(o[1][i] * d.C[i])))] for i, (f, x, k, b) in enumerate(keys)}


def options(rows, hours, formula=False):
    """（圃場, 種類, 設計, 積載量）→（制約を満たすか, a, b）。費用 ＝ a × 賃金 ＋ b × 料金。rows は同じ設計の反復の並びで、満たすかは全部の反復、a・b は反復の平均。
    式の値（formula=True）では、収穫速度のばらつきによる完了時間の変動を見込み、完了時間に 1 ＋ Z c_v/√N を乗じた値を完了期限と比べる。"""
    out = {}
    for (f, d, k), rs in rows.items():
        late = 1 + Z * A.U / np.sqrt(d.N) if formula else 1.0; ok = all(r.hours * late <= DUE and r.wait_h <= HOLD for r in rs)
        for kind in P.kinds(d.way): a, b = np.mean([P.cost(kind, r, LEASE, hours(r)) for r in rs], axis=0); out[f, kind, d, k] = bool(ok), float(a), float(b)
    return out


def need_table(trials):
    """式 (5) の R*。機械に箱を渡す手順（hand）と箱を畝に置く手順（mech）の組（圃場・運搬手段・箱・人数・集荷拠点・積載量）のすべて。鍵は（W, H, training, spacing, yield_x, rate, way, crate, N, depot, kappa）。"""
    seen = {}
    for i, f, d, v in trials:
        if d.way in ("hand", "mech"):
            seen.setdefault((*dataclasses.astuple(f)[1:], d.way, d.crate, d.N, d.depot, v.kappa), dict(dataclasses.asdict(f), way=d.way, crate=d.crate, N=d.N, depot=d.depot, kappa=v.kappa, speed=v.speed, mech_s=v.mech_s, walk=v.walk, u=v.u, body=v.body, R=1))
    if not seen: return {}
    n = M.need(M.geo(pd.DataFrame(list(seen.values()))))
    return {k: int(x) for k, x in zip(seen, n)}


def break_even(trials_by_farm, need):
    """式 (6) の φ*。trials_by_farm は 圃場 → trials、need は need_table の返す物。返す物: 圃場 →（運搬ロボットを用いない設計の費用の最小, その設計）と、圃場 →（φ*, その設計）。
    運搬ロボットを用いない設計は、自己運搬・手押しの運搬車・人が運転する運搬車のうち、制約を満たす物。運搬ロボットを用いる設計は、組ごとに必要台数の設計で、複数ある場合は φ* が最大の物。"""
    run = lambda keys: options(rows(keys), lambda r: r.hours, True) if keys else {}
    man = list(dict.fromkeys((f, d, v.kappa, "") for f, ts in trials_by_farm.items() for i, _, d, v in ts if d.way.startswith("self") or d.way == "handcart" or d.way in A.CARTS)); ref = {}; best = {}
    for (f, kind, d, k), (ok, a, b) in run(man).items():
        if ok: ref[f] = min(ref.get(f, (9e9, None)), (a, str(d)))
    farm = {tuple(dataclasses.astuple(f)[1:]): f for f in trials_by_farm}
    ks = [(farm[g[:6]], A.Design(g[6], g[7], g[8], n, g[9]), g[10], "") for g, n in need.items() if n > 0 and g[:6] in farm]
    for (f, kind, d, k), (ok, a, b) in run(ks).items():
        if ok and kind in ("hand", "mech") and f in ref: best[f] = max(best.get(f, (-9e9, None)), (fee_of(ref[f][0], a, b, P.WAGE), str((d.way, d.crate, d.N, d.R, d.depot, k))))
    return ref, best
