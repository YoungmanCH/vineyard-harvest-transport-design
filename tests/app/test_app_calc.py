"""操作画面: 数理モデル・費用・入力の確かめ。期待値は、model.py と pick6.py を直に呼んで作る。"""
import dataclasses
from itertools import product

import pandas as pd
import pytest

from app import calc, spec as S
from app.text import say
import model as M
import pick6 as P
import run_final_a as A


def _s(**kw):
    return S.parse(kw)


def _ja(reasons):
    return " / ".join(say(m, "ja") for m in reasons)


def _valid(way, training, depot):
    return _s(way=way, training=training, depot=depot, crate="kg10" if way == "self2" else "kg20", W=200, H=100,
              spacing=2.5 if training == "vsp" else 4.0, N=6, R=3, fee_robot=200)


@pytest.mark.parametrize("way,training,depot", product(S.WAYS, ("vsp", "overhead", "overhead_nocross"), ("corner", "move")))
def test_model_values_match_direct_call(way, training, depot):
    s = _valid(way, training, depot)
    got = calc.evaluate(s)
    if way.startswith("cart") and depot == "move":
        assert got["blockers"] and "hours" not in got
        return
    core = S.WAYS[way][0]
    r = 0 if core in ("self1", "self2", "handcart") else 1 if core.startswith("cart") else 6 if core.startswith("follow") else 3
    d = M.geo(pd.DataFrame([dict(W=200., H=100., training=training, spacing=s.spacing, yield_x=1., rate=3.5, way=core, crate=s.crate,
                                 N=6, R=r, depot=depot, kappa=2, body="", speed=.5, mech_s=20., walk=0., u=.1)]))
    o = M.model(d, parts=True)
    assert got["hours"] == o[0][0] / 3600
    assert got["dwell_h"] == M.dwell(d, o)[0] / 3600
    assert got["inside"] == bool(M.inside(d, o)[0])
    if core == "hand":
        assert got["wait_s"] == o[4][0] and got["share"] == o[1][0]
    if core in ("hand", "mech"):
        assert got["need"] == M.need(d)[0]


def test_cost_by_hand():
    """人の時間 × 賃金 + 台数 × 時間 × 料金 を、手で足した値と比べる。"""
    base = dict(N=6, R=2, wage=1000, fee_robot=300, fee_cart=50, fee_handcart=7)
    for way, people, machines, fee, unload in (("self1", 6, 0, 0, False), ("handcart", 6, 6, 7, False), ("cart_near", 7, 1, 50, False),
                                               ("remote", 8, 2, 300, False), ("follow_f1", 6, 6, 300, True), ("follow_f2", 6, 6, 300, False),
                                               ("hand", 6, 2, 300, True), ("mech", 6, 2, 300, False)):
        s = _s(way=way, **base)
        g = calc.evaluate(s)
        boxes = 0 if not unload else round((g["share"] or 1.0) * g["crates"])
        assert g["cost"]["yen"] == pytest.approx(1000 * (people * g["hours"] + boxes * 10 / 3600) + fee * machines * g["hours"])


def test_break_even_fee_makes_costs_equal():
    """損益分岐料金を料金に入れ、必要台数にすると、相手と同じ費用になる。"""
    for way in ("mech", "hand", "follow_f2", "remote"):
        s = _s(way=way)
        g = calc.evaluate(s)
        s2 = s.model_copy(update={"R": g["need"], "fee_robot": g["fee"]["yen"]})
        assert calc.evaluate(s2)["cost"]["yen"] == pytest.approx(g["fee"]["rival"]["yen"])


def test_rival_is_cheapest_that_keeps_the_lines():
    s = _s(way="mech", due_h=30, W=200, H=100)
    r = calc.rival(s)
    yens = []
    for way, crate, n, depot in product(calc.OTHERS, ("kg10", "kg20"), range(1, 21), ("corner", "move")):
        x = s.model_copy(update=dict(way=way, crate=crate, N=n, depot=depot))
        g = calc.evaluate(x)
        if not g["blockers"] and g["inside"] and g["hours"] <= 30 and g["dwell_h"] <= 4:
            yens.append(g["cost"]["yen"])
    assert r["hours"] <= 30
    assert r["yen"] == pytest.approx(min(yens))


def test_no_machine_count_or_rival():
    assert calc.evaluate(_s(way="mech", due_h=1))["fee"]["why"]["code"] == "fee.no_need"
    assert calc.rival(_s(due_h=1)) is None


@pytest.mark.parametrize("kw,word", [
    (dict(way="hand", N=2, R=3), "人の数以下"), (dict(way="self2"), "10 kg"), (dict(depot="move"), "1 ha"),
    (dict(way="cart_near", spacing=2.5), "2.63"), (dict(W=5, spacing=8), "畝を置けません"),
    (dict(way="cart_wait", depot="move", W=200, H=100), "隅に固定")])
def test_blocked_combinations_give_reasons(kw, word):
    g = calc.evaluate(_s(**kw))
    assert word in _ja(g["blockers"]) and "hours" not in g


@pytest.mark.parametrize("kw,word", [
    (dict(W=-1), "区画の幅"), (dict(N=2.5), "整数"), (dict(N=None), "摘む人の数を入れて"), (dict(rate="x"), "収穫速度"), (dict(way="fly"), "運搬手段"),
    (dict(W=float("nan")), "区画の幅"), (dict(H=float("inf")), "畝の長さ"), (dict(foo=1), "foo"), (dict(name="a" * 61), "名前")])
def test_bad_values_give_reasons(kw, word):
    with pytest.raises(S.BadInput) as e:
        _s(**kw)
    assert word in _ja(e.value.reasons)


def test_ranges():
    assert calc.evaluate(_s())["out_of_fit"] == []
    assert len(calc.evaluate(_s(rate=9, H=200))["out_of_fit"]) == 2
    assert calc.evaluate(_s(way="self1", speed=2))["out_of_fit"] == []            # 使わない欄は数えない
    g = calc.evaluate(_s(W=20, N=10))                                             # 畝 5 本に 10 人
    assert not g["inside"] and "単位の数（5）" in _ja(g["outside_why"])


@pytest.mark.parametrize("way", S.WAYS)
def test_yaml_round_trip(way):
    s = _s(way=way, name="試し: '1' # x", W=123.4, fee_robot=None if way == "hand" else 250, walk=0.6)
    assert S.from_yaml(S.to_yaml(s)) == (s, [])


@pytest.mark.parametrize("text,word", [
    ("a: [", "読めません"), ("", "組"), ("- 1", "組"), ("zzz: {W: 1}", "zzz"), ("field: {W: 1000000}", "区画の幅"), ("field: {N: 3}", "N"),
    ("field: {W: 50, W: 60}", "2 回"), ("field: 3", "中身"), ("field: {W: !!python/object:os.system x}", "読めません"), ("field: {? [1] : 2}", "読めません")])
def test_broken_yaml(text, word):
    with pytest.raises(S.BadInput) as e:
        S.from_yaml(text)
    assert word in _ja(e.value.reasons)


def test_yaml_missing_items_are_reported():
    s, missing = S.from_yaml("field: {W: 80}")
    assert s.W == 80 and s.H == 50 and "H" in missing and "W" not in missing


def test_designs_match_the_core_table():
    """台数の決め方が、芯の設計の一覧と同じ。"""
    known = set(A.designs())
    for way in S.WAYS:
        s = _s(way=way, crate="kg10" if way == "self2" else "kg20", N=6, R=2)
        assert S.design(s) in known
    assert dataclasses.asdict(S.farm(_s())) == dict(split="fit", W=100, H=50, training="overhead", spacing=4, yield_x=1, rate=3.5)
    assert P.kinds("hand") == ("hand", "remote")
