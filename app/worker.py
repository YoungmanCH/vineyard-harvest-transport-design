"""シミュレーション 1 本を回す子プロセス。標準入力で条件（JSON）を受け、進みと結果を 1 行ずつの JSON で返す。"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import time

from . import ROOT
from .text import msg


CORE = (      # この画面の条件で、芯（src/）が返しうる誤りの文 → text.json の番号。芯は変えないので、文の形で見分ける
    ("core.no_fit", r"^幅 (?P<w>[\d.]+) m・長さ (?P<l>[\d.]+) m のロボットは、通路（畝間 (?P<s>[\d.]+) m）に入れないか、枕地 (?P<h>[\d.]+) m"),
    ("core.headland", r"^枕地（幅 (?P<h>[\d.]+) m）で 2 台がすれ違えない"),
    ("core.overhead", r"^棚の下で 2 台がすれ違えない"),
    ("core.crate", r"幅 (?P<w>[\d.]+) m のロボットは地面の箱 1 つの横も通れない"),
    ("core.handcart_fit", r"^幅 (?P<w>[\d.]+) m の手押し運搬車は、畝間 (?P<s>[\d.]+) m に入れない"),
    ("core.stack", r"^棚の下で、箱を積んだ高さ (?P<h>[\d.]+) m が.*房の下の空き (?P<c>[\d.]+) m を超える"),
    ("core.walk", r"^房の間の歩き (?P<a>[\d.]+) s/箱 が 3600/p̂ = (?P<b>-?[\d.]+) s/箱 以上"),
)


class Stop(RuntimeError):
    """最後まで回らなかった。引数は msg。"""


def core_reason(e: Exception) -> dict:
    """例外 → 画面に出す理由。知らない文は、原文のまま。手元の絶対パスは出さない。"""
    if isinstance(e, Stop):
        return e.args[0]
    text = str(e) or type(e).__name__
    for code, form in CORE:
        if m := re.search(form, text):
            return msg(code, **m.groupdict())
    return msg("core.other", text=text.replace(str(ROOT), ".")[:500])


class Progress:
    """engine.run の記録の口に差し、世界を読むだけで進みを出す。"""

    def __init__(self, total_kg: float, say) -> None:
        self.total, self.say, self.next = total_kg, say, 0.0

    def capture(self, w, t: float) -> None:
        now = time.monotonic()
        if now >= self.next:
            self.next = now + 0.5
            self.say({"type": "progress", "share": min(w.delivered_kg / self.total, 1.0), "field_h": t / 3600.0})


def run_world(cond, phys, policy, dt: float, max_time: float, *, u: float, seed: int, say=None):
    """src/sim_rt/runner.run_condition_world と同じ手順（harvest_mode は adjacent）に、進みの読み取りを足した物。

    元の関数には記録の口を渡す引数が無いので、手順をここに書く。同じ値を返す事は、tests/app が守る。
    """
    from src.sim_rt import agents, engine, handcart, haul, helping, remote, runner
    from src.sim_rt.clock import Clock
    from src.sim_rt.events import CrateEventRecorder
    from src.sim_rt.metrics import metrics
    from src.sim_rt.recorder import CompositeRecorder
    w = runner.build_world(cond, phys, u=u, seed=seed, harvest_mode="adjacent", grouped=getattr(policy, "grouped", False))
    runner.check_depot_policy(w, policy)
    helping.check(w, phys, policy)
    runner.check_blocks(cond, w, phys, policy)
    agents.check_carry(w, phys)
    runner.check_traffic_policy(w, policy)
    handcart.check(w, phys, policy)
    haul.check(w, phys, policy)
    remote.check(w, phys, policy)
    clock, erec = Clock(dt=dt), CrateEventRecorder()
    total = sum(b.mass for unit in w.board.units for b in unit.bunches)
    engine.run(w, phys, policy, clock, max_time,
               recorder=CompositeRecorder([erec, Progress(total, say)]) if say else erec)
    erec.finalize(w, clock.t)
    return metrics(w, clock, erec.events, breaks=getattr(phys, "breaks", None)), w


def simulate(s, say=None) -> dict:
    """1 本を回し、画面に出す値を返す。条件の組み立ては run_final_a.run_one と同じ。"""
    from . import calc, spec as S
    import pick6 as P
    import run_final_a as A
    from src.sim_rt import engine
    from src.sim_rt.policy import get_policy
    f, d, v = S.farm(s), S.design(s), S.var(s)
    seed = A.seed_of(f, v)
    phys = A.physics(d.way, d.crate, f.rate, v)
    m, w = run_world(A.condition(f, d, v), phys, get_policy(A.method(d, v)), phys.rt.dt, phys.rt.max_time,
                     u=v.u, seed=seed, say=say)
    total = sum(b.mass for unit in w.board.units for b in unit.bunches)
    if m.stalled:
        raise Stop(msg("error.stalled"))
    if not engine.done(w) or abs(m.delivered_kg - total) >= 1e-6:
        raise Stop(msg("error.undelivered"))
    raw = {**dataclasses.asdict(f), **dataclasses.asdict(d), **dataclasses.asdict(v), "seed": seed, **dataclasses.asdict(m)}
    row = P.of_record(raw)
    if v.u == A.U:
        fair = P.fair_hours(row)
    else:                                                  # fair_hours は個人差 0.10 で割り戻すので、入れた個人差で同じ計算をする
        fair = row.hours * P.speeds(f, v.rep, d.N, v.u)[0] if d.N <= 8 else row.hours
    kind = S.WAYS[s.way][1]
    return {"hours": row.hours, "fair_hours": fair, "dwell_h": row.wait_h if v.u == A.U else None,
            "wait_s": row.call_s if d.way == "hand" else None, "crates": row.crates,
            "share": row.by_robot / row.crates if d.way == "hand" and row.crates else None,
            "cost": calc.money(kind, row, s, fair), "metrics": dataclasses.asdict(m)}


def main() -> None:
    pipe = sys.stdout
    sys.stdout = sys.stderr                                # 芯が何かを書いても、結果の行に混ざらないように

    def say(x: dict) -> None:
        pipe.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n")
        pipe.flush()

    try:
        from . import calc, spec as S
        t0 = time.monotonic()
        got = simulate(S.parse(json.loads(sys.stdin.read())), say)
        say(calc.clean({"type": "done", "result": got, "took_s": time.monotonic() - t0}))
    except BrokenPipeError:                                # 画面のサーバーが終わった
        sys.exit(1)
    except Exception as e:                                 # 理由を画面へ
        say({"type": "error", "why": core_reason(e)})


if __name__ == "__main__":
    main()
