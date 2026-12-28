"""通らない行（trace/r3/unrun.md、4e の分）のうち、短いテストで通せる物。期待は文から（4e）。"""
from __future__ import annotations

from src.sim_rt import traffic
from src.sim_rt.traffic import core, decide
from src.sim_rt.traffic.est import wait_place
from tests import _world15 as W


def test_unblock_is_zero_when_the_band_does_not_touch_the_partner_walk() -> None:
    """(h9) D2「どけるまで」: 台の横の範囲（10 ± 0.765）が、相手の今の所から次の房まで（20〜21）に届かない
    → もう止めていないので 0 s（枕地へ出る道でも、① の待つ所でも同じ）。"""
    assert wait_place.unblock_s(10.0, 20.0, 21.0, 30.0, 0.765, 0.5, False) == 0.0
    assert wait_place.unblock_s(10.0, 20.0, 21.0, 0.0, 0.765, 0.5, True) == 0.0


def test_forget_without_a_slot_clears_every_memory_of_the_vehicle() -> None:
    """decide.forget（slot を渡さない）: その台の覚えを全部消す。ほかの台の覚えは残す。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    decide.commit(tr, 0, "spot", ("held", 40.0, "wait", 1))
    decide.commit(tr, 0, "gate", ("x",))
    decide.commit(tr, 1, "spot", ("held", 0.0, "wait", 2))
    decide.forget(tr, 0)
    assert decide.committed(tr, 0, "spot") is None and decide.committed(tr, 0, "gate") is None
    assert decide.committed(tr, 1, "spot") == ("held", 0.0, "wait", 2)


def test_leaving_is_false_without_a_record() -> None:
    """core._leaving: 台の前の tick の位置・今の位置・人の止められた所のどれかが控えに無ければ、離れたとは見ない。"""
    w = W.lane_world(W.phys_fix(1, (0.38, 0.53)), "vsp_r20", r=2)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    tr.went_from.pop(0, None)
    tr.jam_at[1] = 10.0
    assert core._leaving(tr, 0, 1) is False
