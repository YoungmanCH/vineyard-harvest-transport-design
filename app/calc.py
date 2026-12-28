"""数理モデルの値と、費用・許容利用料金。式は model.py、費用の定義は pick6.cost を呼ぶ。"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from . import spec as S
import model as M
import pick6 as P
import run_final_a as A

LEASE = P.Mode(buy=False)                                  # 借りる形: 費用 = a × 賃金 + b × 料金
OTHERS = ("self1", "self2", "handcart", "cart_wait", "cart_near")    # 許容利用料金の相手（人力と、運転する運搬車）


def frame(farm: A.Farm, designs: list[A.Design], v: A.Var) -> pd.DataFrame:
    """式に渡す表（score.table と同じ列）。"""
    return M.geo(pd.DataFrame([dict(dataclasses.asdict(farm), **dataclasses.asdict(d), kappa=v.kappa, body=v.body,
                                    speed=v.speed, mech_s=v.mech_s, walk=v.walk, u=v.u) for d in designs]))


def solve(farm: A.Farm, designs: list[A.Design], v: A.Var) -> list[tuple[P.Row, bool, dict]]:
    """設計ごとの（費用の計算に要る行, 適用範囲の中か, 式の途中の値）。"""
    d = frame(farm, designs, v)
    out = M.model(d, parts=True)
    dwell, ins = M.dwell(d, out), M.inside(d, out)
    t, f, th, tm, w, _ = out
    c, k = d.C.to_numpy(float), d.k.to_numpy(float)
    f = np.where(d.way.astype(str).str.startswith("follow") | (d.way == "mech"), 1.0, f)    # model は hand の割合だけを返す。追従と機構は、全部をロボットが運ぶ
    return [(P.Row(farm, x, v.kappa, v.body, v.rep, t[i] / 3600, int(round(c[i])), dwell[i] / 3600, True, w[i],
                   int(round(f[i] * c[i]))), bool(ins[i]),
             {"share": float(f[i]), "people_h": th[i] / 3600, "machine_h": tm[i] / 3600, "load": float(k[i]),
              "rows": int(d.rows.iloc[i])})
            for i, x in enumerate(designs)]


def money(kind: str, row: P.Row, s, hours: float | None = None) -> dict:
    """費用の 2 つの係数と、円の値。料金が空なら yen は None。"""
    a, b = P.cost(kind, row, LEASE, hours)
    fee = 0.0 if kind == "self" else {"handcart": s.fee_handcart, "cart": s.fee_cart}.get(kind, s.fee_robot)
    return {"person_h": float(a), "machine_h": float(b), "yen": None if fee is None else float(s.wage * a + fee * b)}


def rival(s) -> dict | None:
    """線を守る、人力と運転する運搬車の設計のうち、費用が最小の物（人数 1〜20・容器 2 つ・拠点 2 つ）。"""
    farm, v = S.farm(s), dataclasses.replace(S.var(s), body="", speed=A.SPEED)
    ds = [A.Design(way, crate, n, int(way in A.CARTS), depot) for way in OTHERS for crate in A.KG for n in range(1, 21)
          for depot in ("corner", "move")]
    ds = [d for d in ds if not S.blockers(_as(s, d))]
    best = None
    for row, inside, _ in solve(farm, ds, v):
        if not inside or row.hours > s.due_h or row.wait_h > s.hold_h:
            continue
        m = money(P.kinds(row.design.way)[0], row, s)
        if best is None or m["yen"] < best["yen"]:
            best = {"way": row.design.way, "label": S.WAYS[row.design.way][2], "N": row.design.N, "crate": row.design.crate,
                    "depot": row.design.depot, "hours": row.hours, "yen": m["yen"]}
    return best


def _as(s, d: A.Design):
    return s.model_copy(update={"way": d.way, "N": d.N, "crate": d.crate, "depot": d.depot})


def need(s) -> int:
    """必要台数 R*。無ければ 0。追従は台数が人数と同じなので、線を守れば人数。"""
    farm, d, v = S.farm(s), S.design(s), S.var(s)
    if d.way.startswith("follow"):
        row = solve(farm, [d], v)[0][0]
        return d.N if row.hours <= s.due_h and row.wait_h <= s.hold_h else 0
    return int(M.need(frame(farm, [d], v), tmax=s.due_h, smax=s.hold_h, wmax=s.wait_s)[0])


def allowed_fee(s, r_need: int) -> dict:
    """許容利用料金 =（相手の費用 − この設計の人の費用）÷（必要台数 × 完了時間）。"""
    if r_need == 0:
        return {"yen": None, "why": "守る線を満たす台数が無いので、出せません"}
    other = rival(s)
    if other is None:
        return {"yen": None, "why": "比べる相手（人力・運転する運搬車）に、守る線を満たす設計がありません"}
    row, inside, _ = solve(S.farm(s), [dataclasses.replace(S.design(s), R=r_need)], S.var(s))[0]
    m = money(S.WAYS[s.way][1], row, s)
    return {"yen": (other["yen"] - s.wage * m["person_h"]) / m["machine_h"], "rival": other, "hours": row.hours,
            "inside": inside, "why": ""}


def outside_why(s, row: P.Row, info: dict) -> list[str]:
    """適用範囲（model.inside）の外の時の、当てはまる理由。判定そのものは model.inside が行う。"""
    out, mech, body = [], row.design.way == "mech", bool(S.var(s).body)
    if row.design.N > info["rows"]:
        out.append(f"摘む人が、収穫の単位の数（{info['rows']}）より多い")
    if mech and row.design.depot == "move" and info["machine_h"] > 1.1 * info["people_h"]:
        out.append("拠点を移し機構が積む形で、機械の側の時間が、人の側の 1.1 倍を超える")
    if body and s.training == "vsp" and s.spacing < 2.3 and row.design.way in ("mech", "follow_f1"):
        out.append("混雑ありで、垣根の畝間が 2.3 m 未満の、追従か機構の形")
    if mech and s.u == 0:
        out.append("個人差 0 の、機構が積む形")
    return out


def evaluate(s) -> dict:
    """画面に出す、数理モデルの結果。"""
    out: dict = {"unused": S.unused(s), "blockers": S.blockers(s), "sim_blockers": S.sim_blockers(s), "notes": []}
    if out["blockers"]:
        return out
    farm, d, v, kind = S.farm(s), S.design(s), S.var(s), S.WAYS[s.way][1]
    row, inside, info = solve(farm, [d], v)[0]
    out |= {"hours": row.hours, "dwell_h": row.wait_h, "wait_s": row.call_s if d.way == "hand" else None,
            "share": info["share"] if d.way == "hand" else None, "people_h": info["people_h"], "machine_h": info["machine_h"],
            "crates": row.crates, "load": info["load"], "R": d.N if d.way == "handcart" else d.R, "area_ha": s.W * s.H / 1e4, "cost": money(kind, row, s),
            "inside": inside, "outside_why": [] if inside else outside_why(s, row, info) or ["model.py の適用範囲の外です"],
            "out_of_fit": S.out_of_fit(s), "keeps_line": row.hours <= s.due_h and row.wait_h <= s.hold_h,
            "sim_estimate_s": A.cost_s(farm, d, v)}
    if kind in S.ROBOT_KINDS:
        out["need"] = need(s)
        out["fee"] = allowed_fee(s, out["need"])
    if v.body or d.way in A.CARTS:
        out["notes"].append("数理モデルは、混雑を計算に入れません。シミュレーションは混雑ありで回ります。")
    if d.way == "handcart" and v.body:
        out["notes"].append(f"混雑ありの手押しの運搬車は、選んだ幅でなく、幅 {A.HANDCART_W:g} m で計算します。")
    if A.pick_hours(farm, d) > A.PICK_LIMIT_H:
        out["notes"].append(f"摘むだけで {A.PICK_LIMIT_H:g} 時間を超えます。論文の計算では回していない条件です。")
    if d.way == "mech" and A.haul_hours(farm, d, v) > A.HAUL_LIMIT_H:
        out["notes"].append(f"運ぶだけで {A.HAUL_LIMIT_H:g} 時間を超えます。論文の計算では回していない条件です。")
    return out


def clean(x: object) -> object:
    """JSON に書けない数（無限大・NaN）を None に、numpy の数を Python の数にする。"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x
