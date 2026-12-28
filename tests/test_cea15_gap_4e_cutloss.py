"""cars.cut_loss の「regime 1 なら 0」（(p5)「台が失う時間 = 選ぶ道の見込みの、人が入る前と後の差」。采配の問い
2026-12-23）。畝間 2.5 m の幅 0.38・0.60 m（regime 1: すれ違える）で、2 台が通路 2 にいて、向かいに人 1（6.05, 15.0）が
長く摘む所へ、人 2 が面 3.95 を 15.2 の房へ歩いて入る。人の側（core.cut_hit）は、並ぶ台の分を数えて「通れなくなる」と
見るので cut_loss を呼ぶ。見込みの側（route.ways）は並ぶ台の分を数えないので、前と後の見込みは同じになり、差は 0
（期待は文から: 近道の値 0 = 近道を外して出した差）。台は止まらず、2 台とも用を済ませて拠点へ帰る。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import cars, route
from src.sim_rt.traffic.base import Job
from tests import _world15 as W


@pytest.mark.parametrize("size, mode", [
    pytest.param((0.38, 0.53), "pass", id="w038_passing"),
    pytest.param((0.38, 0.53), "follow", id="w038_same_way"),
    pytest.param((0.60, 0.89), "pass", id="w060_passing"),
])
def test_cut_loss_shortcut_equals_the_difference_in_regime_1(size, mode, monkeypatch) -> None:
    orig, calls = cars.cut_loss, []

    def spy(w, tr, rid, pid, y, left):
        v = orig(w, tr, rid, pid, y, left)
        ah = tr.path.get(rid)
        job = tr.plan.get(rid, {}).get("job")
        if not isinstance(job, Job):
            job = Job((cars._xc(w, ah.k), ah.y_end))
        b = cars._forecast(tr.rules.speeds[rid], route.ways(w, tr, rid, job))
        a = cars._forecast(tr.rules.speeds[rid], route.ways(w, tr, rid, job, (pid, y, left, ah.k)))
        calls.append((tr.rules.regime, v, max(0.0, a - b)))
        return v
    monkeypatch.setattr(cars, "cut_loss", spy)
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r25", r=2)
    for q in w.pickers:
        q.phase = P.DONE
    y1 = 16.0 if mode == "pass" else 15.0
    W.enter(w, 0, (5.0, 8.0))
    W.enter(w, 1, (5.0, y1), far=mode == "pass")
    W.place(w, 0, (3.95, 38.0))
    W.place(w, 3, (6.05, 2.0 if mode == "pass" else 37.0))
    for pid in (0, 3):
        w.pickers[pid].phase, w.pickers[pid].crate_kg = P.WAITING, w.box_kg
    W.walker(w, 1, 6.05, [15.0], 3000 * W.RATE, 0.0)
    W.walker(w, 2, 3.95, [15.2 + 0.5 * i for i in range(10)], 10 * W.RATE, 0.0)
    w.pickers[2].pos, w.pickers[2].phase = (3.95, 12.0 if mode == "pass" else 13.0), P.MOVING
    for rid, pid in ((0, 0), (1, 3)):
        r = w.robots[rid]
        r.serving, r.phase, r.goal = pid, R.TO_PICKUP, w.pickers[pid].pos
    still = {0: 0, 1: 0}
    for n in range(1, 401):
        traffic.begin_tick(w, 0.5)
        for pid in range(len(w.pickers)):
            agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
        before = [r.pos for r in w.robots]
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
            r = w.robots[rid]
            still[rid] = still[rid] + 1 if (r.pos == before[rid] and r.phase is R.TO_PICKUP) else 0
            assert still[rid] < 200, (n, rid)
    assert w.traffic is not None and w.traffic.rules.regime == 1
    hits = [c for c in calls if c[0] == 1]
    assert hits                                               # 近道の行に来る
    assert all(v == 0.0 and d == pytest.approx(0.0, abs=1e-9) for _r, v, d in hits)
    assert all(r.phase is R.IDLE for r in w.robots)           # 2 台とも用を済ませた
