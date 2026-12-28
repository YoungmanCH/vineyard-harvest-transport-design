"""cea15 F16（15-7: 最後の端数の箱。見込みの穴をふさぎ、その待ちを記録で分ける）の確かめ。

計画は CEA/experiments/projects/15-sim-fixes/F16-last-crate.md。期待値は計画書 §6.5 の手計算。
世界は test_cea15_early と同じ（x = 0 の線の上。単位 A は (0, 10)〜(0, 20) の 2 房。箱 10 kg。平均の収量 1 kg/m）。
"""
from __future__ import annotations

import math

import pytest

from src.sim_rt import predict
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import PredictiveAdaptive
from src.sim_rt.state import P, PickerRT, RobotRT
from tests.test_cea02_milkrun import _run_real
from tests.test_cea15_early import A, _fc, _finish, _phys, _picking, _unit, _world
from tests.test_cea15_records import _line


def _at_end(crate: float, left: float, **kw) -> PickerRT:
    """単位 A の最後の房の場所 (0, 20) にいる 1 人。箱の中身は crate kg、今の房の残りは left kg。"""
    return PickerRT(pos=(0.0, 20.0), seq=A.bunches, i=1, crate_kg=crate, pick_left=left, phase=P.PICKING, **kw)


# ===== 見込み: 単位の最後の房の場所で、空いた単位が無い（計画 §6.5.1） =====
# cea15 F9（15-4）: 見込みが、今の房の残りを数えるようになった。単位の最後の房の場所にいる人の秒は、
# 交換の残り ＋ 今の房の残り ÷ 摘む速さ（15-7 の (c1) は「交換の残りだけ」だった）。ここは 1 kg ÷ 0.5 kg/s = 2 s。
@pytest.mark.parametrize("crate,left,busy,expect", [
    (0.0, 1.0, 0.0, (2.0, 0.0, 20.0, True)),         # 箱は空・房の残りあり: 房の残りを摘み終える 2 s 後に要る（15-7 の前は inf）
    (0.0, 1.0, 10.0, (12.0, 0.0, 20.0, True)),       # 箱を替えている途中（残り 10 s）: 替え終えて、房の残りを摘み終える時
    (3.0, 1.0, 0.0, (2.0, 0.0, 20.0, True)),         # 箱に中身あり: 同じく、房の残りを摘み終える 2 s 後
    (3.0, 0.0, 0.0, (0.0, 0.0, 20.0, True))])        # 箱に中身あり・房も摘み終えた: 今から要る
def test_forecast_at_the_last_bunch(crate, left, busy, expect):
    w = _world([_at_end(crate, left, busy_s=busy)], taken=(True, True))
    assert _fc(predict.forecast(w, _phys(), 0, 0.5)) == pytest.approx(expect)


@pytest.mark.parametrize("i,left", [(1, 0.0), (2, 0.0)])
def test_forecast_stays_inf_when_nothing_is_left(i, left):
    """箱が空で、摘む房も無い: 房の終わりと満杯が重なった時（i は最後の房のまま）と、列を摘み終えた時（i = 房の数）。"""
    p = PickerRT(pos=(0.0, 20.0), seq=A.bunches, i=i, crate_kg=0.0, pick_left=left, phase=P.PICKING)
    f = predict.forecast(_world([p], taken=(True, True)), _phys(), 0, 0.5)
    assert math.isinf(f.dt) and f.last and f.place == (0.0, 20.0)


def test_forecast_away_from_the_end():
    """単位の途中で箱が空の時と、空いた単位がある時。15-7 は、ここを変えなかった（(c5)）。値は、15-4（cea15 F9）の
    「今の房の残りを数える」で変わった: 単位はどれも房 2 個なので、今の単位の中は 平均の収量 × (B − U) ÷ B = 0.5 kg/m。
    単位の途中 (0, 12): 今の房 1 kg + 8 m × 0.5 = 5 kg を 10 s で摘んで、単位の終わりで尽きる（前は 8 kg・16 s）。
    単位の終わり (0, 20) で、次の単位 B が空いている: 今の房 1 kg（2 s）、(0, 60) へ 40 s 歩き、残り 9 kg（18 s）を
    B の入口から 9 m 先の (0, 69) で摘み終える（前は、今の房を数えず、10 kg を B の終わり (0, 70) で）。"""
    w = _world([_picking(12.0, 0.0)], taken=(True, True))
    assert _fc(predict.forecast(w, _phys(), 0, 0.5)) == pytest.approx((10.0, 0.0, 20.0, True))
    v = _world([_at_end(0.0, 1.0)])                                       # 次の単位 B が空いている
    assert _fc(predict.forecast(v, _phys(), 0, 0.5)) == pytest.approx((2.0 + 40.0 + 18.0, 0.0, 69.0, False))


# ===== 足し算: 箱を替えている間に、ロボットが出る（計画 §6.5.2） =====
def _leftover_scene() -> tuple:
    """単位（(0, 40)〜(0, 60)）の最後の房で、箱を替え始めた 1 人（残り 10 s・箱は空・房の残り 1 kg・0.125 kg/s）。
    ロボットは拠点に 1 台（2 m/s・積載 1 箱・交換 10 s）。"""
    a2 = _unit(0, 40.0, 60.0)
    p = PickerRT(pos=(0.0, 60.0), seq=a2.bunches, i=1, crate_kg=0.0, pick_left=1.0, phase=P.EXCHANGING,
                 busy_s=10.0, rate_kg_s=0.125)
    w = _world([p], [RobotRT(pos=(0.0, 0.0))], units=(a2,), taken=(True,))
    return w, p, _phys(1, speed=2.0, exchange=10.0)


def test_robot_leaves_during_the_exchange_and_the_wait_is_recorded():
    w, p, phys = _leftover_scene()
    c = _finish(w, phys, PredictiveAdaptive())
    m = metrics(w, c)
    assert p.waits == pytest.approx([12.0], abs=1e-9)                     # 18 s に摘み終え、ロボットは 30 s に着く
    assert p.end_wait_ids == [0]
    assert (m.wait_end_s, m.n_wait_end) == (pytest.approx(12.0, abs=1e-9), 1)
    assert m.wait_robot_s == pytest.approx(12.0, abs=1e-9) and m.wait_self_s == 0.0
    assert m.handed_kg == pytest.approx(1.0, abs=1e-9)


# ===== 記録: 満杯の箱の待ちは数えない・収穫単位の無い世界は 0・実際の試行での内数（計画 §6.5.3） =====
def test_full_crates_are_not_counted_as_the_last_crate():
    """収穫単位を持たない世界（test_cea15_records の足し算の場面）。満杯の箱 2 つ。最後の端数の箱は無い。"""
    p = PickerRT(pos=(0.0, 40.0), seq=(), crate_kg=0.0, pick_left=20.0, phase=P.PICKING, rate_kg_s=0.15625)
    w = _line([p], [RobotRT(pos=(0.0, 0.0))])
    c = _finish(w, _phys(2, speed=1.0, exchange=10.0), PredictiveAdaptive())
    m = metrics(w, c)
    assert p.end_wait_ids == [] and (m.wait_end_s, m.n_wait_end) == (0.0, 0)


@pytest.mark.parametrize("training,method,exp", [("vsp", "predictive_adaptive_reject", "cea02_milkrun"),
                                                  ("overhead", "predictive_adaptive", "cea02_milkrun"),
                                                  ("overhead", "ground_oldest", "cea07_crate_buffer")])
def test_the_last_crate_record_is_a_part_of_the_waits_in_a_real_run(training, method, exp):
    """30 × 40 m・4 人・1 台・積載 3 箱。最後の端数の箱は、1 人に多くて 1 つ。待ちは、全部の待ちの内数。"""
    w, m = _run_real(training, method, 3, 0.5, exp=exp)
    assert all(len(p.end_wait_ids) <= 1 for p in w.pickers)
    assert 0 <= m.n_wait_end <= sum(len(p.end_wait_ids) for p in w.pickers) <= len(w.pickers)
    assert -1e-9 <= m.wait_end_s <= m.wait_robot_s + m.wait_self_s + 1e-9
    assert m.wait_end_s == pytest.approx(sum(p.waits[i] for p in w.pickers for i in p.end_wait_ids if i < len(p.waits)))
