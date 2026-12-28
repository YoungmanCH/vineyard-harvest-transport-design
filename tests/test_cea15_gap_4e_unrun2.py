"""通らない行（trace/r3/unrun.md、4e の分）の 2 回目。期待は、関数の説明と文から（4e）。"""
from __future__ import annotations

from src.sim_rt import traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide, route, use_ask, use_record
from tests import _world15 as W


def _world(size: tuple[float, float] = (0.38, 0.53)) -> World:
    w = W.lane_world(W.phys_fix(1, size), "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    return w


def test_names_skips_a_leg_that_is_not_in_an_aisle() -> None:
    """route._names: 折れ線の「通路の足」の名前だけを並べる。縦の足でも、中点が枕地の上（y = 40 の線の外の、
    40 → 41 の足など）で通路でない足は、名前に入れない。"""
    w = _world()
    traffic.begin_tick(w, 0.5)
    assert w.traffic is not None
    names = route._names(w.traffic, w, [(4.0, 30.0), (4.0, 40.0), (4.0, 41.0)], None)
    assert names == ((2, 40.0),)


def test_carry_drops_a_memory_that_is_not_a_way_name() -> None:
    """route._carry: 覚えの key が、道の名前（印, 足の並び, 頼む通路）の形でない時は、付け替えずに消す。"""
    w = _world()
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    decide.commit(tr, 0, route.SLOT, "not_a_way")
    route._carry(tr, 0, [])
    assert decide.committed(tr, 0, route.SLOT) is None


def test_lost_ahead_is_crate_right_after_a_crate_stop() -> None:
    """use_record._lost_ahead:「前の tick に人・箱で止まった台か…箱だけで通れない組が有れば "crate"」。この tick に
    箱のために止まった控えがあれば、見込みを作らずに "crate"。"""
    w = _world()
    W.enter(w, 0, (4.0, 10.0))
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    tr.cause[0] = ("crate", tr.tick)
    assert use_record._lost_ahead(w, tr, 0, 2, 10.0, 30.0) == "crate"


def test_solo_plan_is_none_when_the_only_person_cannot_be_asked() -> None:
    """use_ask._plan_solo（幅 1.32 m・畝間 2.0 m: 人 1 人の横も通れない機体）: strict の時、道にいる人のうち頼めない
    人がいれば（向かう相手には頼まない。(h6)）、頼む並びは作れない → None。"""
    w = _world((1.32, 2.023))
    W.enter(w, 0, (4.0, 5.0))
    W.place(w, 1, (3.2, 10.0), kg=50.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, (4.0, 10.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None and tr.rules.regime == 3
    assert use_ask.plan(w, tr, 0, 2, 5.0, 20.0, frozenset(), False, strict=True) is None
