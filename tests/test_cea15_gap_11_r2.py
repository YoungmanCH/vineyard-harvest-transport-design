"""15-4 の 1 周目の照らしで「文と違う」と出た 5 つ（一覧の 19・32・35・36・37）。値は要件の文（head.md）からの手計算
（書き手 11。2026-12-23）。

台 0.5 m/s・人 0.79 m/s・畝 40 m。幅 0.38 × 0.53 m（横の範囲 b = 0.765）は畝間 2.0 m、幅 1.32 × 2.023 m は 2.5 m。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import cars, decide, early
from src.sim_rt.traffic.base import Job
from src.sim_rt.traffic.core import CarHold
from src.sim_rt.traffic.est.pick import Cand
from tests import _world15 as W

W038 = (0.38, 0.53)
LONG = 6000.0 * W.RATE


def _world(size: tuple[float, float], training: str) -> World:
    """人はみな終わり、台はみな用が無い世界。"""
    w = W.lane_world(W.phys_fix(1, size), training, r=2)
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    for q in w.pickers:
        q.phase = P.DONE
    return w


def _serve(w: World, goal: tuple[float, float] | None) -> None:
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, goal


def _cands(monkeypatch: pytest.MonkeyPatch, w: World) -> tuple[Job, dict[tuple, Cand]]:
    """台 0 の、この tick の行き先と、満杯を待つ場所の選びに出た候補。"""
    seen: dict[tuple, Cand] = {}
    real = decide.decide

    def spy(tr, rid, slot, cands, dry=False):
        if slot == "spot":
            seen.update({c.key: c for c in cands})
        return real(tr, rid, slot, cands, dry)
    monkeypatch.setattr(decide, "decide", spy)
    job = early.job_of(w, w.traffic, 0, w.pickers[1].pos, 2.0)
    monkeypatch.setattr(decide, "decide", real)
    return job, seen


@pytest.mark.parametrize("dest, now_m, crates", [((10.0, 40.0), 36.0, False), ((10.0, 30.0), 46.0, True)])
def test_h15_way_back_counts_the_loss_in_the_aisle_it_crosses(dest: tuple[float, float], now_m: float,
                                                             crates: bool) -> None:
    """(h15) 余分 = (h5) の形の見込み − 今の道。渡る通路は (h8): 通路ごとに 枕地を走る時間 + 失う見込み を比べた最小。
    台 0 は通路 2 の (4, 10) から奥へ。手前へ出て、通路を 1 本渡って、x = 10 の奥の枕地へ: 10 + 6 + 40 = 56 m = 112 s。
    間の通路 3・4・5 の y = 20 に、向かい合う 2 人（1 人は長く摘む）。横の範囲の始まり 19.235 まで、10 + (2・4・6) + 19.235 m
    = 62.47・66.47・70.47 s。もう 1 人が摘み終えるのは、それより 3.0・2.0・2.5 s 後 → 失う最小は通路 4 の 2.0 s。
    今の通路 2 の先（y = 25）にも、長く摘む 2 人。頼むのは、人が 1.53 m 歩いて戻るだけで 3.87 s を超え、外側の通路 1 は
    4 m = 8 s 長いので、どちらも選ばれない。
    - 行き先 (10, 40): 今の道 30 + 6 = 36 m = 72 s → 余分 112 + 2 − 72 = 42 s。
    - 行き先 (10, 30): 通路 5 の y = 5 の両側に箱（手前からは入れない・渡れない）。奥から 10 m 入る 66 m = 132 s、
      今の道 46 m = 92 s → 余分 132 + 2 − 92 = 42 s。"""
    w = _world(W038, "vsp_r20")
    W.enter(w, 0, (4.0, 10.0))
    pid = 1
    for cx, y, pick in ((4.0, 25.0, 6000.0), (6.0, 20.0, 65.47), (8.0, 20.0, 68.47), (10.0, 20.0, 72.97)):
        if crates and cx == 10.0:
            w.ground += [W.crate(1, (9.2, 5.0)), W.crate(2, (10.8, 5.0))]
            continue
        for x, s in ((cx - 0.8, pick), (cx + 0.8, 6000.0)):
            W.walker(w, pid, x, [y], s * W.RATE, 0.0)
            pid = (pid + 1) % 8
    pts = [(4.0, 10.0), (4.0, 40.0), (10.0, 40.0)] + ([dest] if dest[1] < 40.0 else [])
    assert sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:])) == now_m
    assert cars._reverse_extra(w, w.traffic, 0, Job(dest), pts, True) == pytest.approx(42.0, abs=1e-3)


@pytest.mark.parametrize("flags, pick_s, extra", [
    ({}, 6000.0, 96.06), ({"ask": False}, 6000.0, 96.06), ({}, 119.47, 91.0), ({"must_ask": True}, 119.47, 91.0)])
def test_h15_way_back_weighs_waiting_and_asking_whatever_the_present_way_does(flags: dict[str, bool], pick_s: float,
                                                                              extra: float) -> None:
    """(h15) 別の道の見込みは (h5) の形 = 待つ・頼むの小さい方。今の道で「まだ頼まない」「もう頼むと決めた」は、別の道の
    見込みを替えない。満杯を待つ台 0 は (4, 10) から同じ通路の (4, 30) へ。今の道 20 m = 40 s。
    先の (4, 20) に、人 3 の横で止まっている台 1（止まった時の見込み 500 s）。同じ入口から入り直す道は、台 1 を待つので長い。
    手前へ出て、隣の通路を渡り、奥から入る: 10 + 2 + 40 + 2 + 10 = 64 m = 128 s。y = 35 に向かい合う 2 人。範囲の始まり 35.765 まで
    58.235 m = 116.47 s。
    - 2 人とも長く摘む: 頼む = 人が 2.0 歩く + 1.0 余り + 3.06 通る + 2.0 戻る = 8.06 s → 余分 128 + 8.06 − 40 = 96.06 s。
    - 1 人が 119.47 s で終わる: 待つ 3.0 s → 余分 91.0 s。"""
    w = _world(W038, "vsp_r20")
    W.enter(w, 1, (4.0, 20.0))
    W.enter(w, 0, (4.0, 10.0))
    W.walker(w, 3, 3.2, [20.0], LONG, 0.0)
    w.traffic.wait_est[1] = (500.0, w.traffic.tick)
    W.walker(w, 1, 3.2, [35.0], pick_s * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [35.0], LONG, 0.0)
    job = Job((4.0, 30.0), None, True, **flags)
    got = cars._reverse_extra(w, w.traffic, 0, job, [(4.0, 10.0), (4.0, 30.0)], True)
    assert got == pytest.approx(extra, abs=1e-3)


def test_h10_vehicle_that_stays_beyond_the_spot_does_not_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10) ①「そこへの道に、待つ・頼むが要る間は、動かずに今いる所で待つ（頼まない）」。受け渡しの後に残った台 0 は
    (4, 30)。相手 1 は 10 から奥へ、見込んだ場所 12.5（待つ所 13.315）。そこへの道は、y = 25 の向かい合う 2 人でふさがる。
    今いる所の横にも、向かい合う 2 人（30.3・30.4）。① は「待つ」だけで、「頼んで進む」は候補に無い。"""
    w = _world(W038, "vsp_r20")
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 1, 3.2, [10.0 + 0.5 * i for i in range(20)], 60.0 * W.RATE, w.box_kg - 300.0 * W.RATE)
    for i, (x, y) in enumerate(((3.2, 30.3), (4.8, 30.4), (3.2, 25.0), (4.8, 25.0)), 2):
        W.walker(w, i, x, [y], LONG, 0.0)
    _serve(w, (3.2, 12.5))
    _, seen = _cands(monkeypatch, w)
    names = {key[0] for key in seen}
    assert "beyond" in names and "beyond_ask" not in names


@pytest.mark.parametrize("phase", [R.TO_PICKUP, R.TO_DEPOT, R.RETURNING])
def test_h10_vehicle_waiting_to_cross_counts_wherever_it_goes(phase: R) -> None:
    """(h10)「すれ違えないほかの台が、その通路の入口で待っている事」。行く先で分けない: 人へ向かって渡る台も、拠点へ
    帰るために渡る台も、通り抜ける 40 ÷ 0.5 = 80 s を足す。幅 1.32 m。中の台 0 は (5, 20)、見込んだ場所は 8。
    出て戻るのは、短い手前の枕地でも 20 + 8 = 28 m = 56 s なので、56 + 80 = 136 s より短い満杯まで（130 s）では出ない。
    奥の枕地へは、だれもいない 20 + 32 = 52 m = 104 s、104 + 80 = 184 s より長い 900 s なら、出る。"""
    w = _world(W.W132, "vsp_r25")
    W.enter(w, 0, (5.0, 20.0))
    W.walker(w, 1, 3.95, [5.0 + 0.5 * i for i in range(40)], 60.0 * W.RATE, 0.0)
    _serve(w, (3.95, 8.0))
    tr, o = w.traffic, w.robots[1]
    o.pos, o.phase = (5.0, 40.0), phase
    if phase is R.TO_PICKUP:
        o.serving, w.pickers[2].pos = 2, (14.0, 2.0)
    assert early._keeps_waiting(w, tr, 0, 2, 1, 20.0, 900.0, 2.0) is None       # まだ、だれも入口で待っていない
    tr.waits[1] = (2, tr.tick, tr.tick)
    assert early._keeps_waiting(w, tr, 0, 2, 1, 20.0, 130.0, 2.0) is None
    assert early._keeps_waiting(w, tr, 0, 2, 1, 20.0, 900.0, 2.0) is not None


def test_h10_person_beside_the_spot_loses_the_time_to_clear_the_partner_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10) ① の待つ所の横の人が失うのは「台が待つ間（相手が満杯になるまでの見込み − 台が着くまで + 交換）」。相手を
    止めている間の、満杯までの見込みは、どけるまでの秒 + 箱の残り ÷ 摘む速さ（100 s）。
    台 0 は (4, 20.5)。相手 1 は 20.0 から次の房 20.5 へ歩く所。見込んだ場所 21.0 → 待つ所 21.815（1.315 m = 2.63 s）。
    次の房から離れるのは 21.265 = 0.765 m = 1.53 s。待つ所の横（22.3）に、向かい合う 2 人（1 s で摘み終える。範囲の
    始まり 21.535 へ着く 2.07 s より早いので、道で待つ秒は 0）。
    止めていない時との差 = 台の時間 1.53 + 2 人 × 1.53 = 4.59 s。"""
    cost = []
    for halted in (False, True):
        w = _world(W038, "vsp_r20")
        W.enter(w, 0, (4.0, 20.5))
        W.walker(w, 1, 3.2, [20.5 + 0.5 * i for i in range(20)], 60.0 * W.RATE, w.box_kg - 100.0 * W.RATE, P.MOVING)
        w.pickers[1].pos = (3.2, 20.0)
        for i, x in ((2, 3.2), (3, 4.8)):
            W.walker(w, i, x, [22.3], 1.0 * W.RATE, 0.0)
        _serve(w, (3.2, 21.0))
        if halted:
            w.traffic.blocked_by[1] = (w.traffic.tick, (0,))
        _, seen = _cands(monkeypatch, w)
        cost.append(next(c.cost_s for key, c in seen.items() if key[0] == "beyond"))
    assert cost[1] - cost[0] == pytest.approx(4.59, abs=1e-3)


def test_h10_going_on_out_after_the_partner_is_full_may_ask_the_partner(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10)「そのまま出て、入り直して渡す」の見込みでも、相手のいる側へ出る道は ② と同じに、相手に頼める物として見る。
    幅 1.32 m（人 1 人の横も通れない）。台 0 は (5, 20) で、相手 1 (3.95, 10) に空けてもらい手前へ出ると決めてある。相手が
    満杯で待ち始めた。出続ける候補は ∞ でなく、道のりだけで、出る 20 m + 入り直して 2 m 手前まで 8 m = 56 s 以上。
    引き返す方は 8 m 台 = 16 s 台で、こちらを選ぶ（相手へ寄る）。"""
    w = _world(W.W132, "vsp_r25")
    W.enter(w, 0, (5.0, 20.0))
    W.place(w, 1, (3.95, 10.0), 0.0, P.WAITING)
    w.pickers[1].crate_kg = w.box_kg
    _serve(w, None)
    out = ("ask_partner", 0.0, 0.0, 1)
    decide.commit(w.traffic, 0, "spot", out)
    job, seen = _cands(monkeypatch, w)
    assert 56.0 <= seen[out].cost_s < math.inf
    assert 10.0 < job.D[1] < 12.0


@pytest.mark.parametrize("where, pick_s, now_s", [
    (None, 0.0, 68.0), ("行き先の通路", 33.47, 71.0), ("行き先の通路", 6000.0, 76.06), ("今の通路の残り", 6000.0, 68.0)])
def test_h15_present_way_is_measured_to_the_destination(monkeypatch: pytest.MonkeyPatch, where: str | None,
                                                        pick_s: float, now_s: float) -> None:
    """(h15) 余分 = 別の道の見込みの最小 − 今の道の見込み。今の道は、行き先までの全部の道で、先の通路で失う時間も入れる
    （除くのは、今いる通路の残りで失う時間だけ）。入口で人を待つために道が切れていても、同じ。
    台 0 は通路 2 の (4, 30) から奥へ出て、通路 4 の (8, 20) へ: 10 + 4 + 20 = 34 m = 68 s。すぐ先の (4, 31.7) に台 1、その
    横 (3.2, 31) に人 3 がいて、並べない（2.46 > 2.0）ので、30.235 の手前で台のために止まる。
    別の道: 手前へ出て、手前から入る 30 + 4 + 20 = 54 m = 108 s。だれもいない。
    通路 4 の y = 38 に向かい合う 2 人: 範囲の始まり 38.765 まで 10 + 4 + 1.235 = 15.235 m = 30.47 s。
    - 1 人が 33.47 s で終わる: 待つ 3.0 s（入口で待つ）→ 今の道 71.0 s。
    - 2 人とも長く摘む: 頼む 8.06 s（2.0 歩く + 1.0 余り + 3.06 通る + 2.0 戻る）→ 76.06 s。
    - 2 人が今の通路の先（y = 36）にいる時は、入れない → 68 s。"""
    w = _world(W038, "vsp_r20")
    W.enter(w, 1, (4.0, 31.7))
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 3, 3.2, [31.0], LONG, 0.0)
    if where is not None:
        cx, y = (8.0, 38.0) if where == "行き先の通路" else (4.0, 36.0)
        W.walker(w, 1, cx - 0.8, [y], pick_s * W.RATE, 0.0)
        W.walker(w, 2, cx + 0.8, [y], LONG, 0.0)
    tr = w.traffic
    tr.car_hold[0] = CarHold(tr.tick - 1, tr.tick - 1, (1,), True, 2, 30.235, 500.0, -1)
    got: list[float] = []
    monkeypatch.setattr(cars.fleet, "retreat", lambda w_, tr_, rid, up, extra, *a, **k: got.append(extra))
    cars._ring(w, tr, 0, Job((8.0, 20.0)), 0.25)
    assert got == [pytest.approx(108.0 - now_s, abs=1e-3)]


def _stays(w: World, beside: bool) -> None:
    """台 0 は通路 2 の (4, 30)。相手 1 は y = 10 から奥へ摘み、残り 300 s。待つ所（y = 14 の辺り）への道の y = 25 に、長く
    摘む、向かい合う 2 人がいるので、台は動かずに待つ。beside なら、台の横（y = 30.3・30.4）にも、長く摘む 2 人。"""
    W.enter(w, 0, (4.0, 30.0))
    W.walker(w, 1, 3.2, [10.0 + 0.5 * i for i in range(20)], 60 * W.RATE, w.box_kg - 300 * W.RATE)
    at = [(3.2, 25.0), (4.8, 25.0)] + ([(3.2, 30.3), (4.8, 30.4)] if beside else [])
    for pid, (x, y) in enumerate(at, 2):
        W.walker(w, pid, x, [y], LONG, 0.0)
    _serve(w, (3.2, 12.5))


def test_h10_vehicle_that_stays_loses_no_time_on_the_way(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10)① 動かずに今いる所で待つ台は、道で失う秒が 0。見込み = 満杯まで 300 + 横の 2 人が止まる 2 × (300 + 交換 10)
    = 920 s。"""
    w = _world(W038, "vsp_r20")
    _stays(w, True)
    _, c = _cands(monkeypatch, w)
    assert c[("beyond", None, None, 1)].cost_s == pytest.approx(920.0, abs=1e-6)


def test_h10_vehicle_that_stays_does_not_ask_anyone(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10)① 動かずに待つ台は、頼まない。横にだれもいなければ、① = 300 s で、今いる所にいる。"""
    w = _world(W038, "vsp_r20")
    _stays(w, False)
    job, c = _cands(monkeypatch, w)
    assert c[("beyond", None, None, 1)].cost_s == pytest.approx(300.0, abs=1e-6)
    assert job.D == (4.0, 30.0)
    assert not job.ask


@pytest.mark.parametrize("key, asks", [(("go_round_ask", 40.0, 40.0, 1), 3), (("ask_partner", 0.0, 40.0, 1), 4)])
def test_h10_people_beside_the_new_spot_are_the_ones_that_lose(monkeypatch: pytest.MonkeyPatch, key: tuple,
                                                               asks: int) -> None:
    """(h10) 出て入り直す候補で、横の人が失う時間は、入り直して待つ所（y = 14 の辺り。だれもいない）で見る。今の横の 2 人の
    2 × 310 = 620 s は、入らない。道のりは 100 m = 200 s 以下で、満杯まで 300 s に隠れる。頼む組は、奥へ出て奥から入る道で
    今の横・今の横・y = 25 の 3 組、手前へ出て奥から入る道で 相手・y = 25・今の横・y = 25 の 4 組。1 組は多くて 8.06 s。"""
    w = _world(W038, "vsp_r20")
    _stays(w, True)
    _, c = _cands(monkeypatch, w)
    assert 300.0 <= c[key].cost_s <= 300.0 + asks * 8.06 + 0.01


def test_h10_keeps_going_out_when_the_partner_is_full_in_another_aisle(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10) 奥の枕地 40 へ出ると決めた後、相手が通路 4 へ移って満杯になった: 比べずに、決めた枕地へ出続ける（引き返す道は、
    この通路に無い）。"""
    w = _world(W038, "vsp_r20")
    W.enter(w, 0, (4.0, 30.0))
    W.place(w, 1, (7.2, 29.0), 0.0, P.WAITING)
    _serve(w, None)
    decide.commit(w.traffic, 0, "spot", ("held", 40.0, "none", 1))
    job, c = _cands(monkeypatch, w)
    assert job.D == (4.0, 40.0)
    assert not c


def test_h10_spot_on_the_headland_frees_the_partner_on_arrival(monkeypatch: pytest.MonkeyPatch) -> None:
    """(h10) ① の待つ所が枕地になる時は、枕地に着けば、相手を止めなくなる。機体の長さ 1.6 m（横の範囲 0.8 + 0.5 = 1.3）。
    台 37.5、相手 37.0 は次の房 39.2 へ歩けずにいる。範囲から外れるのは 39.2 + 1.3 = 40.5 で、先に枕地 40 に着く:
    2.5 m = 5.0 s。① = 5 + 満杯まで 300 = 305 s。"""
    w = _world((0.38, 1.6), "vsp_r20")
    W.enter(w, 0, (4.0, 37.5))
    W.walker(w, 1, 3.2, [37.0, 39.2], 600 * W.RATE, w.box_kg - 300 * W.RATE)
    _serve(w, (3.2, 39.2))
    w.traffic.blocked_by[1] = (w.traffic.tick, (0,))
    _, c = _cands(monkeypatch, w)
    assert c[("beyond", None, None, 1)].cost_s == pytest.approx(305.0, abs=1e-6)
