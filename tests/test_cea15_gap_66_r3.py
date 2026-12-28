"""照らし 2 周目の決め 2 つ（一覧 62・63。(w5)(h4)(h5)(h6)(p3)(p4)）。値は文からの手計算（66。2026-12-23）。

畝間 2.0 m（面は通路の中心 ± 0.8）・畝 40 m・台 0.5 m/s・人 0.79 m/s。横の範囲 b = 全長 ÷ 2 + 0.5: 幅 0.38 m は 0.765 m、
幅 0.60 m は 0.945 m。(w3) の要る幅: 寄った人 0.90・箱 0.864。0.90 + 0.38 + 0.864 = 2.144 と
0.864 × 2 + 0.38 = 2.108 は、どちらも 2.0 を超えるので、向かい合う人と箱・箱と箱が、同時に台の横に来る（通路に沿って 2b 以内。(w5)）と通れない。
頼まれた人の歩く先は、残る人・箱から 2b + 0.05 m 先（(p4)）: 幅 0.38 m は 1.58 m、幅 0.60 m は 1.94 m。
"""
from __future__ import annotations

from itertools import permutations

import pytest

from src.domain.ports import PhysicsParams
from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import use_ask
from tests import _world15 as W

W038, W060 = (0.38, 0.53), (0.60, 0.89)
Size = tuple[float, float]


def _world(size: Size) -> tuple[World, PhysicsParams]:
    phys = W.phys_fix(1, size)
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    r = w.robots[0]
    r.serving, r.goal, r.phase = None, None, R.TO_DEPOT
    return w, phys


def _asked(w: World, k: int, y0: float, y1: float) -> dict[int, float] | None:
    tr = w.traffic
    assert tr is not None
    items = use_ask.plan(w, tr, 0, k, y0, y1)
    return None if items is None else {i.pid: i.to for i in items}


# 通路の番号・中心の x・左の箱の y・右の箱の y。箱どうしは、(p3) の置き方で、2b のちょうど 1 mm 外
SCENES = [
    pytest.param(W038, 14, 28.0, 17.880, 19.411, 17.506, 10.0, 19.460, 16.300, id="w038_before"),
    pytest.param(W038, 14, 28.0, 17.880, 19.411, 17.901, 10.0, 19.460, 16.300, id="w038_between"),
    pytest.param(W060, 7, 14.0, 0.957, 2.848, 0.957, 0.0, 2.897, 0.0, id="w060_beside"),
    pytest.param(W060, 7, 14.0, 0.957, 2.848, 1.352, 0.0, 2.897, 0.0, id="w060_between")]


@pytest.mark.parametrize("size, k, xc, left, right, y, y0, up, down", SCENES)
def test_62_person_between_two_crates_that_are_not_beside_together_is_asked(
        size: Size, k: int, xc: float, left: float, right: float, y: float, y0: float,
        up: float, down: float) -> None:
    """一覧 62 ①②: 左の箱と右の箱は 1.531 m（> 1.530）・1.891 m（> 1.890）離れ、同時には台の横に来ない。人は右の面。
    通れないのは、人と左の箱が同時に横に来る所だけなので、人がどけば通れる: 頼む。歩く先は、左の箱から
    1.58 m・1.94 m 先: 奥へ行く台なら 17.880 + 1.58 = 19.460・0.957 + 1.94 = 2.897。奥から来る台なら
    17.880 − 1.58 = 16.300・0.957 − 1.94 < 0 なので枕地 0。"""
    w, _ = _world(size)
    traffic.begin_tick(w, 0.5)
    w.ground += [W.crate(1, (xc - 0.8, left)), W.crate(2, (xc + 0.8, right))]
    W.place(w, 1, (xc + 0.8, y))
    assert _asked(w, k, y0, 40.0) == pytest.approx({1: up})
    assert _asked(w, k, 40.0, 0.0) == pytest.approx({1: down})


@pytest.mark.parametrize("size, k, xc, left, right, y, y0", [
    pytest.param(W038, 14, 28.0, 17.880, 19.400, 17.901, 10.0, id="w038"),
    pytest.param(W060, 7, 14.0, 0.957, 2.837, 1.352, 0.0, id="w060")])
def test_62_nobody_is_asked_when_the_crates_alone_shut_the_way(
        size: Size, k: int, xc: float, left: float, right: float, y: float, y0: float) -> None:
    """一覧 62 ③: 箱どうしが 1.520 m（≤ 1.530）・1.880 m（≤ 1.890）で、同時に台の横に来る。人がどいても、箱だけで通れない
    （(h4)）ので、頼まない（頼む道は無い = None）。"""
    w, _ = _world(size)
    traffic.begin_tick(w, 0.5)
    w.ground += [W.crate(1, (xc - 0.8, left)), W.crate(2, (xc + 0.8, right))]
    W.place(w, 1, (xc + 0.8, y))
    assert _asked(w, k, y0, 40.0) is None
    assert _asked(w, k, 40.0, 0.0) is None


@pytest.mark.parametrize("size, xc, left, right, y, y0, y1, to", [
    pytest.param(W038, 28.0, 17.880, 19.411, 17.506, 10.0, 40.0, 19.460, id="w038_before_up"),
    pytest.param(W038, 28.0, 17.880, 19.411, 17.901, 10.0, 40.0, 19.460, id="w038_between_up"),
    pytest.param(W038, 28.0, 17.880, 19.411, 17.506, 30.0, 0.0, 16.300, id="w038_before_down"),
    pytest.param(W038, 28.0, 17.880, 19.411, 17.901, 30.0, 0.0, 16.300, id="w038_between_down"),
    pytest.param(W060, 14.0, 0.957, 2.848, 0.957, 20.0, 0.0, 0.0, id="w060_beside_down"),
    pytest.param(W060, 14.0, 0.957, 2.848, 1.352, 20.0, 0.0, 0.0, id="w060_between_down")])
def test_62_vehicle_goes_through_without_turning_back(
        size: Size, xc: float, left: float, right: float, y: float, y0: float, y1: float,
        to: float) -> None:
    """一覧 62 ④: 台が、通路の中の y0 から、枕地 y1 まで走る（ほかの通路へ回る道は、引き返す分だけ、20 s 以上長い）。
    - 台は 1 度も逆へ戻らない。
    - 人は、頼まれたら、歩く先に着くまで止まらずに歩く（途中で頼みが消えて戻る、が無い）。着いた後は、台が左の箱の
      横を通り過ぎる（中心が箱から b を越える）まで、そこにいる（(p4)）。空けるのは 1 度だけ。
    - 台は y1 に着く。余分にかかるのは、長くても、人が歩く時間（歩く長さ ÷ 0.79）+ 刻み 2 つ（1 s）。"""
    w, phys = _world(size)
    band, d = size[1] / 2.0 + 0.5, 1.0 if y1 > y0 else -1.0
    W.enter(w, 0, (xc, y0), far=d < 0.0)
    w.ground += [W.crate(1, (xc - 0.8, left)), W.crate(2, (xc + 0.8, right))]
    W.place(w, 1, (xc + 0.8, y), kg=1e6)
    r, p, tr = w.robots[0], w.pickers[1], w.traffic
    assert tr is not None
    most_s = abs(y1 - y0) / 0.5 + abs(to - y) / 0.79 + 1.0
    n, asked = 0, False
    while d * (y1 - r.pos[1]) > 1e-6:
        n += 1
        assert n * 0.5 <= most_s + 1e-6, (n, r.pos, p.pos)
        was, stood = r.pos[1], p.pos[1]
        W.tick_with(w, phys, [1], n, target=(xc, y1), stop=0.0)
        assert r.pos[0] == pytest.approx(xc) and d * (r.pos[1] - was) >= -1e-9, n
        if asked and d * (was - left) <= band:             # 頼まれてから、台が左の箱を通り過ぎるまで
            step = max(-0.395, min(0.395, to - stood))
            assert p.pos[1] == pytest.approx(stood + step, abs=1e-6), n
        asked = asked or 1 in tr.asking.get(0, {})
    assert asked and W.stats(w).n_step_back == 1 and W.stats(w).n_forced == 0


def test_63_no_impassable_pair_is_left_among_the_people_not_asked() -> None:
    """一覧 63・(h6): 左右 2 人ずつ（y = 10 と 10.4。どの左右の 2 人も 0.4 m 以内 ≤ 1.53）。通れない組ごとに 1 人に頼むので、
    頼まれない人どうしに、左右の組は残らない（頼まれないのは、片側だけ）。4 人みなに頼むのは、組の残る 1 人までどかす
    事になるので、しない。人の番号の並べ方 24 通りの、どれでも同じ。"""
    spots = [(3.2, 10.0), (4.8, 10.0), (3.2, 10.4), (4.8, 10.4)]
    w, _ = _world(W038)
    traffic.begin_tick(w, 0.5)
    for order in permutations(range(4)):
        for pid, i in enumerate(order, start=1):
            W.place(w, pid, spots[i])
        asked = _asked(w, 2, 5.0, 40.0)
        assert asked is not None, order
        sides = {w.pickers[pid].pos[0] for pid in range(1, 5) if pid not in asked}
        assert len(sides) == 1, (order, asked)
