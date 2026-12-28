"""一覧 91: 引き返すと決めた後は、同じ通路の中をまっすぐ戻る道だけ。その道が「待つ」も「頼む」も選べない時だけ、出る道から
選び直す。期待は、決めの文からの手計算（66。2026-12-23。直しの差は見ていない）。

畝間 2.0 m・畝 40 m・台 0.5 m/s（1 tick 0.25 m）。幅 0.38 の横の範囲 0.765。相手 0 は (3.2, 20)、受け渡す所は 18.8。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide
from tests import _world15 as W
from tests.test_cea15_gap_66_r9 import W038, _busy_pair, _car, _full, _long_pair, _step


def _leaving(w: World) -> bool:
    assert w.traffic is not None
    return decide.leaving(w.traffic, 0) is not None


def test_91_after_choosing_to_turn_back_the_vehicle_never_moves_out() -> None:
    """(4, 6) で手前へ出る途中に、相手が満杯。戻る道の y = 12 に交換の 2 人（あと 130 s）、出る道の y = 3 に、あと 110 s の
    荷役の台 1（すれ違えない）。
    - 引き返す: 130 + (18.8 − 11.235) ÷ 0.5 = 145.13 s + 頼む分（数 m よけるだけ。50 s 未満）。
    - 出て、奥から: 137.6 s + 台 1 を待つ 108.59 s = 246.19 s。同じ入口から: 143.06 s に 2 人の所へ着くので、13 s 長い。
    期待: 引き返す。その後、台は、受け渡しまで 1 度も手前へ動かず、出るとは決めない。受け渡しは 145 〜 195.2 s。"""
    w, phys = _full(W038, 6.0, 0.0, "none", n=2)
    _busy_pair(w, 12.0, 130.0)
    _car(w, 3.0, 110.0)
    y = 6.0
    for n in range(1, 392):
        traffic.begin_tick(w, 0.5)
        for q in (1, 2, 5):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        if w.pickers[0].phase is P.EXCHANGING:
            assert 145.0 <= n * 0.5 <= 195.5, n
            return
        assert w.robots[0].pos[1] >= y - 1e-9 and not _leaving(w), (n, w.robots[0].pos)
        y = w.robots[0].pos[1]
    raise AssertionError(w.robots[0].pos)


def test_91_way_back_closed_by_crates_changes_once_to_leaving() -> None:
    """(4, 6) で手前へ出る途中に、相手が満杯。戻る道は空いている: 12.8 m = 25.6 s → 引き返す。2 tick 進んだ後で、y = 12 の
    両側に箱が置かれる（箱は頼めない・自分では動かない → 戻る道は「待つ」も「頼む」も選べない）。出る道は空いている。
    期待: 出ると決めるのは、ちょうど 1 度。その後は、枕地 0 まで毎 tick 0.25 m 手前へ動く（6.5 m = 26 tick。止まらず、
    引き返さない）。奥の入口から入って渡す: 6.5 + 4 + 40 + 18.8 = 69.3 m = 138.6 s（+ 渡り終わりの刻み 5 s まで）。"""
    w, phys = _full(W038, 6.0, 0.0, "none")
    out, changes, done = False, 0, None
    for n in range(1, 330):
        if n == 3:
            assert W.at(w.robots[0].pos, 4.0, 6.5) and not out
            w.ground.extend([W.crate(50, (3.2, 12.0)), W.crate(51, (4.8, 12.0))])
        traffic.begin_tick(w, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if w.traffic is not None and w.traffic.at.get(0) is not None and n < 40:
            now = _leaving(w)
            changes += now and not out                     # 出ると決めた回数。枕地 0 に着くと、決めは終わる
            out = now
        if 3 <= n <= 28:
            assert W.at(w.robots[0].pos, 4.0, 6.5 - 0.25 * (n - 2)), (n, w.robots[0].pos)
        if w.pickers[0].phase is P.EXCHANGING:
            done = n
            break
    assert changes == 1
    assert done is not None and 138.6 <= (done - 2) * 0.5 <= 143.6, done


def test_93_leaving_is_compared_with_asking_when_no_one_is_asked_yet() -> None:
    """(4, 3) で手前へ「待つ」で出る途中（だれにも頼んでいない）に、相手が満杯。出る道の y = 1.5 の 2 人は、どちらも、まだ長く
    摘む（待てば何時間も）。戻る道は、台 1（y = 10、あと 150 s の荷役）が空けるまで待つ。
    - 引き返す: 150 + 3.06 + (18.8 − 9.235) ÷ 0.5 = 172.19 s。
    - 出て、奥の入口から: 65.8 m = 131.6 s + 頼む分（数 m よけて戻るだけなので、40 s 未満）= 171.6 s 未満。
    期待: まだ頼んでいないので、「頼む」でも比べる → 出続け、その tick に 1 人へ頼む。枕地へは 6 + 20 s までに出る。"""
    w, phys = _full(W038, 3.0, 0.0, "wait", n=2)
    _car(w, 10.0, 150.0)
    _long_pair(w, 1.5)
    tr = w.traffic
    assert tr is not None
    _step(w, phys)
    assert _leaving(w) and len(tr.asking.get(0, {})) == 1
    for n in range(2, 53):
        _step(w, phys, n)
        if tr.at.get(0) is None:
            return
        assert _leaving(w), n
    raise AssertionError(w.robots[0].pos)


def test_93_after_asking_leaving_is_compared_only_with_asking() -> None:
    """(4, 3) で手前へ「頼む」で出る途中。出る道の y = 1.5 の片方に、もう頼んだ（1 tick 目）。次の tick の前に相手が満杯になり、
    頼んでいない方は、あと 0.5 s で終えて枕地 0 へ離れる（待つなら 0.5 + 1.90 s 以下で通れる）。
    戻る道は、台 1（y = 10）の荷役が、あと 112.5 s: 引き返す = 112.5 + 3.06 + 19.13 = 134.69 s。
    - 出て、奥の入口から: 台は 2.75 か 3.0 にいる。2.75 + 44 + 18.8 = 65.55 m = 131.1 s 以上。頼んだ人が失う 4.0 s 以上を足すと
      135.1 s 以上。待つで比べれば 131.6 + 1.7 = 133.3 s 以下。
    期待: 頼んだ後は、頼む方だけで比べる → 引き返す。"""
    w, phys = _full(W038, 3.0, 0.0, "ask", n=2)
    _car(w, 10.0, 112.5)
    _long_pair(w, 1.5)
    p, tr = w.pickers[0], w.traffic
    assert tr is not None
    W.walker(w, 0, 3.2, [20.0, 20.5], 60000.0 * W.RATE, 0.0)
    _step(w, phys)
    assert len(tr.asking[0]) == 1 and _leaving(w) and w.robots[0].pos[1] >= 2.75 - 1e-9
    other = 7 - next(iter(tr.asking[0]))
    p.phase, p.crate_kg, p.pick_left = P.WAITING, w.box_kg, 0.0
    W.walker(w, other, 3.2 if other == 3 else 4.8, [1.5, 0.0], 0.5 * W.RATE, 0.0)
    _step(w, phys, 2)
    assert not _leaving(w)


@pytest.mark.parametrize("work_s, changes, t0, t1", [
    (300.0, 1, 160.6, 166.0), (30.0, 0, 43.6, 49.2)], ids=["goes_round", "waits"])
def test_101_turning_back_behind_another_vehicle(
        work_s: float, changes: int, t0: float, t1: float) -> None:
    """(4, 6) で手前へ出る途中に、相手 (3.2, 20) が満杯 → 引き返す（戻る道は空いている）。2 tick 進んだ 6.5 の時に、
    台 1 が (4, 13) へ来て荷役を始める（左の面の人 5 の横。2 台は並べない）。台 0 は、人 5 の横の範囲の始まり
    13 − 0.765 = 12.235 の手前で止まる → 刻みで 12.0（22 tick = 11 s）。そこからの比べ (h15):
    - 回る: 12 + 4 + 40 + 18.8 = 74.8 m = 149.6 s。まっすぐ戻る残り 6.8 m = 13.6 s との差 = 余分 136.0 s。
    - 待つ: goes_round はあと 289 s 以上で、余分より長い。waits はあと 19 s + 離れる 3.06 s 以下で、短い。
    期待（秒は、台 1 が来てから渡し始めまで）:
    - goes_round: 「出る」へ替わるのは 1 回だけで、「引き返す」へは戻らない。11 + 149.6 = 160.6 s
      （+ 止まってから比べる刻み・曲がる所の刻みで 5.4 s まで）。
    - waits: 1 度も「出る」と決めず、外へ動かない。30 + 13.6 = 43.6 s 〜 + 3.06 s + 刻み 2.5 s まで。"""
    w, phys = _full(W038, 6.0, 0.0, "none", n=2)
    tr = w.traffic
    assert tr is not None
    w.robots[1].pos = (12.0, 0.0)
    out, count, y = False, 0, 6.0
    for n in range(1, 420):
        if n == 3:
            assert W.at(w.robots[0].pos, 4.0, 6.5) and not _leaving(w)
            _car(w, 13.0, work_s)
        traffic.begin_tick(w, 0.5)
        if w.pickers[5].phase is P.EXCHANGING:
            agents.step_picker(w, 5, phys, (n - 1) * 0.5, 0.5)
        if n >= 3:
            agents.step_robot(w, 1, phys, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if w.pickers[0].phase is P.EXCHANGING:
            assert count == changes and t0 <= (n - 2) * 0.5 <= t1, (n, count)
            return
        now = _leaving(w)
        count += now and not out
        if out and not now:
            assert tr.at.get(0) is None or w.robots[0].pos[1] <= 1e-6, n   # 決めの終わりは枕地
        if not changes:
            assert w.robots[0].pos[1] >= y - 1e-9, n
        out, y = now, w.robots[0].pos[1]
    raise AssertionError((count, w.robots[0].pos, w.robots[1].phase is R.AT_PICKUP))
