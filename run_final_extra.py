"""最終実験の追加（ほかのセッションの点検で足りないと分かった物）。動きは run_final_a.py と同じで、表だけを足す。計画は plan.md §3.6.5。

screen_move   拠点を移す形での選別の確かめ。混雑なしは回 0、混雑ありは回 1・2（実験 6 の選定と同じ回）。
cart_speed    運転する運搬車の速さ 0.5（基準）・0.8・1.4 m/s（14 で出典を調べた値）。
worker_base   worker の比べる相手（歩く速さと個人差は基準）のうち、compare にも fine にも無い設計。
check_mid     確かめ用の、約 1 ha の区画（混雑なし）。check_jam_mid は、その混雑あり。式を固定するまで開かない。
  python run_final_extra.py count
  python run_final_extra.py all <同時に回す本数> <機体の番号> <機体の数>      前の台本の自分の分と、追加（0 番のほかで分ける）を 1 つの列で
  python run_final_extra.py try <同時に回す本数>
"""
from __future__ import annotations

import dataclasses
import logging
import sys

import run_final_a as A

MOVE_FARMS = (A.Farm("fit", 100.0, 100.0, "vsp", 2.5, 1.0, 3.5), A.Farm("fit", 200.0, 100.0, "vsp", 2.5, 1.0, 3.5),
              A.Farm("fit", 200.0, 100.0, "vsp", 2.0, 1.0, 8.5), A.Farm("fit", 100.0, 100.0, "overhead", 4.0, 1.0, 3.5))
MID = (90.0, 120.0)                                  # 確かめ用の、1.08 ha の区画（式を作る区画に無い形。拠点を移す形も入る）
CART_SPEED = (0.5, 0.8, 1.4)                         # 運搬車の速さ [m/s]（14 の計画書の表。0.5 は基準）


def screen_move() -> list:
    return [(f, d, dataclasses.replace(v, rep=k)) for f in MOVE_FARMS for d in A.designs() if d.depot == "move"
            for body, reps in (("", (0,)), ("w060", (1, 2))) if not (body and d.way == "handcart")      # 手押し × 移す形は、混雑ありで使えない
            for v in A.loads(d, A.Var("screen_move", body=body)) for k in reps]


def cart_speed() -> list:
    return [(f, A.Design(w, c, n, 1, "corner"), A.Var("cart_speed", rep=k, speed=s)) for f in A.rep_farms(A.SMALL, A.TWO)
            for w in A.CARTS for c in A.KG for n in (4, 8, 15) for s in CART_SPEED for k in range(3)]


def check_mid() -> list:
    return [(A.Farm("check", *MID, tr, 3.0, y, p), d, dataclasses.replace(v, rep=k)) for tr in A.SPACING["check"]
            for y in A.YIELD["check"] for p in A.RATE["check"] for d in A.designs() for v in A.loads(d, A.Var("check_mid")) for k in range(3)]


def check_jam_mid() -> list:
    farms = (A.Farm("check", *MID, "vsp", 2.2, 0.8, 6.0), A.Farm("check", *MID, "vsp", 2.2, 1.2, 2.5), A.Farm("check", *MID, "overhead", 3.0, 0.8, 6.0))
    return [(f, d, dataclasses.replace(v, rep=k)) for f in farms for d in A.designs() if d.depot == "corner"
            for v in A.loads(d, A.Var("check_jam_mid", body="" if d.way in A.CARTS else "w060")) for k in range(3)]


def worker_base() -> list:
    had = {(f, d, v.kappa) for e in ("compare", "fine") for _, f, d, v in A.table(e)}
    want = dict.fromkeys((f, d, v.kappa) for _, f, d, v in A.table("worker"))
    return [(f, d, A.Var("worker_base", kappa=k)) for f, d, k in want if (f, d, k) not in had]


FIRST = (*A.FIRST, "screen_move", "worker_base")
EXPS = {"screen_move": screen_move, "worker_base": worker_base, "cart_speed": cart_speed, "check_mid": check_mid, "check_jam_mid": check_jam_mid}


def table(exp: str) -> list[A.Trial]:
    return [(i, *x) for i, x in enumerate(t for t in EXPS[exp]() if A.runs(*t))]


def order(todo: list) -> list:
    """先に要る物（FIRST）から、それぞれの中は見込みの重い順。前の台本の queue と同じ並べ方。"""
    return sorted(todo, key=lambda c: (c[1][0][3].exp not in FIRST, -sum(A.cost_s(*t[1:]) for t in c[1]), c[0]))


def queue() -> list[tuple[str, list[A.Trial]]]:
    return order([c for e in EXPS for c in A.chunks(table(e))])


def all_queue(me: int, groups: int) -> list[tuple[str, list[A.Trial]]]:
    """機体 me の列。前の台本の分は同じ配り方。追加は 0 番のほかの groups − 1 台で分ける。"""
    return order(A.queue()[me::groups] + (queue()[me - 1::groups - 1] if me else []))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1]
    if mode == "count":
        for e in EXPS:
            t = table(e)
            logging.info("%s farms %d trials %d cost_h %.0f", e, len({x[1] for x in t}), len(t), sum(A.cost_s(*x[1:]) for x in t) / 3600.0)
    elif mode == "all":
        A.go(int(sys.argv[2]), all_queue(*map(int, sys.argv[3:5])))
    elif mode == "try":                              # 重い物は台で見るので、見込み 200 秒までの物から
        todo = [(f"try_{e}_{t[0]:06d}", [t]) for e in EXPS for t in A.try_trials([x for x in table(e) if A.cost_s(*x[1:]) < 200.0])]
        A.go(int(sys.argv[2]), sorted(todo, key=lambda c: -A.cost_s(*c[1][0][1:])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
