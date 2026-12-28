"""decide（選ぶ所の、世界の側の口）の確かめ: 覚えの持ち方。期待値は、決まりの文から手で出した物。"""
from __future__ import annotations

from types import SimpleNamespace

from src.sim_rt.traffic import decide as D
from src.sim_rt.traffic.est.pick import ASK, WAIT, Cand


def _tr():
    return SimpleNamespace(plan={})


def test_decide_remembers_what_it_chose_and_keeps_it_on_a_tie():
    tr = _tr()
    first = [Cand("w", WAIT, 30.0, 30.0), Cand("a", ASK, 20.0, 20.0)]
    assert D.decide(tr, 0, "way", first).key == "a"          # 20 < 30
    tie = [Cand("w", WAIT, 20.0, 20.0), Cand("a", ASK, 20.0, 20.0)]
    assert D.decide(tr, 0, "way", tie).key == "a"            # 同じ → 今やっている事
    assert D.decide(tr, 1, "way", tie).key == "w"            # 別の台は、覚えが無い → 待つ
    assert D.decide(tr, 0, "spot", tie).key == "w"           # 別の slot も、覚えが別


def test_dry_does_not_touch_the_memory():
    tr = _tr()
    D.decide(tr, 0, "way", [Cand("w", WAIT, 30.0, 30.0), Cand("a", ASK, 20.0, 20.0)])
    tie = [Cand("w", WAIT, 10.0, 10.0), Cand("a", ASK, 15.0, 15.0)]
    assert D.decide(tr, 0, "way", tie, dry=True).key == "w"  # 10 < 15
    assert D.current(tr, 0, "way") == "a"                    # 覚えは「頼む」のまま
    assert D.decide(_tr(), 0, "way", tie, dry=True).key == "w"


def test_commit_holds_until_release_or_forget():
    tr = _tr()
    shorter_wait = [Cand("w", WAIT, 10.0, 10.0), Cand("a", ASK, 15.0, 15.0)]
    D.commit(tr, 0, "way", "a")                              # 頼んだ
    assert D.decide(tr, 0, "way", shorter_wait).key == "a"   # 待つ方が短くても、選び直さない
    assert D.committed(tr, 0, "way") == "a"
    D.release(tr, 0, "way")                                  # 通り終えた
    assert D.committed(tr, 0, "way") is None
    assert D.decide(tr, 0, "way", shorter_wait).key == "w"
    D.commit(tr, 0, "way", "a")
    D.forget(tr, 0)                                          # 行き先が変わった
    assert D.current(tr, 0, "way") is None and D.committed(tr, 0, "way") is None
    D.forget(tr, 5)                                          # 覚えの無い台でも、落ちない
    D.release(tr, 5, "way")


def test_rekey_renames_the_memory_without_choosing_again():
    tr = _tr()
    D.commit(tr, 0, "way", ("leg1", "leg2"))
    D.rekey(tr, 0, "way", lambda key: key[1:])               # 初めの足を通り終えた
    assert D.current(tr, 0, "way") == ("leg2",) and D.committed(tr, 0, "way") == ("leg2",)
    D.rekey(tr, 0, "way", lambda key: None)
    assert D.current(tr, 0, "way") is None and D.committed(tr, 0, "way") is None
    D.rekey(tr, 3, "way", lambda key: key)                   # 覚えの無い台でも、落ちない
