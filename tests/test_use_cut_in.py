"""use_cut_in.py（(p5) の、台の側の値）のテスト。期待値は手計算（docstring に式と数字）。

通路の中心 x = 4.0（畝間 2.0 m の通路 2）、畝の長さ 40 m。世界と状態は、読む欄だけの代わりの物を置く。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from src.sim_rt.state import R, World
from src.sim_rt.traffic.core import Ahead, TrafficState
from src.sim_rt.traffic.use_cut_in import ahead_of, span_of

H = 40.0


def test_span_of_in_aisle() -> None:
    """通路の中の台: 道 (4, 10) → (4, 18)（止まる所 18）。今 y = 12 → (4, 18)・枕地の道のり 0。
    下向き: 道 (4, 30) → (4, 0) → (9, 0)。今 y = 25 → (4, 0)（出口の枕地）・0。"""
    assert span_of([(4.0, 10.0), (4.0, 18.0)], (4.0, 12.0), H) == (4.0, 18.0, 0.0)
    assert span_of([(4.0, 30.0), (4.0, 0.0), (9.0, 0.0)], (4.0, 25.0), H) == (4.0, 0.0, 0.0)


def test_span_of_none() -> None:
    """行く手が無い時: 道の終わりに着いた（y = 18 = 終わり）／枕地を走るだけの道（畝に沿った辺が無い）／
    道の上にいない（x = 7 は、道の x = 4 でない）。"""
    assert span_of([(4.0, 10.0), (4.0, 18.0)], (4.0, 18.0), H) is None
    assert span_of([(1.0, 0.0), (9.0, 0.0)], (5.0, 0.0), H) is None
    assert span_of([(4.0, 10.0), (4.0, 18.0)], (7.0, 12.0), H) is None


def test_span_of_headland_entrance_crossing() -> None:
    """枕地を走る台: 道 (1, 0) → (4, 0) → (4, 18)、今 (2.5, 0) → (4, 18)・入口まで 4 − 2.5 = 1.5 m。
    入口に着いた台: 今 (4, 0) → (4, 18)・0 m。
    渡る通路の途中: 道 (6, 20) → (6, 40) → (4, 40) → (4, 25)、今 (6, 30) → 今いる通路 (6, 40)・0 m
    （次の通路 x = 4 は、まだ行く手でない）。その通路を出た後、枕地の (5, 40) → (4, 25)・5 − 4 = 1 m。
    通路を出て、枕地を回って入り直す道: (4, 30) → (4, 0) → (9, 0) → (9, 12)、今 (4, 0)（出た所）→
    (9, 12)・9 − 4 = 5 m。"""
    pts = [(1.0, 0.0), (4.0, 0.0), (4.0, 18.0)]
    assert span_of(pts, (2.5, 0.0), H) == (4.0, 18.0, 1.5)
    assert span_of(pts, (4.0, 0.0), H) == (4.0, 18.0, 0.0)
    cross = [(6.0, 20.0), (6.0, 40.0), (4.0, 40.0), (4.0, 25.0)]
    assert span_of(cross, (6.0, 30.0), H) == (6.0, 40.0, 0.0)
    assert span_of(cross, (5.0, 40.0), H) == (4.0, 25.0, 1.0)
    back = [(4.0, 30.0), (4.0, 0.0), (9.0, 0.0), (9.0, 12.0)]
    assert span_of(back, (4.0, 0.0), H) == (9.0, 12.0, 5.0)


def _world(phase: R, serving: int | None, target: object | None) -> World:
    robot = SimpleNamespace(phase=phase, serving=serving, target=target, second=False)
    return cast(World, SimpleNamespace(lane_pitch=2.0, robots=[robot]))


def _state(at: int | None, asking: dict[int, float] | None = None) -> TrafficState:
    rules = SimpleNamespace(height=H, exchange_time=30.0, load_time=8.0, speeds=(0.5,))
    return cast(TrafficState, SimpleNamespace(rules=rules, at={0: at}, tick=7,
                                              asking={0: asking} if asking else {}))


def test_ahead_of_in_aisle() -> None:
    """通路 2（x = 4 ÷ 2.0 = 2）の中の台。書いた tick は 7。動き出すまでの秒は 0。
    人へ向かう・止まる所 18: Ahead(2, 18, 中で終わる, 交換 30 s)。人に止められていても（cause = person）同じ。
    箱を積みに行く・止まる所 18: 用は、1 箱積む 8 s。
    出口の枕地 0 へ: 中で終わらない・用 0 s。"""
    pts = [(4.0, 10.0), (4.0, 18.0)]
    want = Ahead(2, 18.0, True, 30.0, False, False, 0.0, 7)
    w = _world(R.TO_PICKUP, 3, None)
    assert ahead_of(w, _state(2), 0, pts, (4.0, 12.0), None) == want
    assert ahead_of(w, _state(2), 0, pts, (4.0, 12.0), "person") == want
    w = _world(R.TO_PICKUP, None, object())
    assert ahead_of(w, _state(2), 0, pts, (4.0, 12.0), None) == Ahead(
        2, 18.0, True, 8.0, False, False, 0.0, 7)
    w = _world(R.TO_DEPOT, None, None)
    out = [(4.0, 30.0), (4.0, 0.0), (9.0, 0.0)]
    assert ahead_of(w, _state(2), 0, out, (4.0, 25.0), None) == Ahead(
        2, 0.0, False, 0.0, False, False, 0.0, 7)


def test_ahead_of_none() -> None:
    """行く手を持たない台: 待つ所に着いた台（終わり 18 に y = 18）／入口で、台が離れるのを待つ（aisle）／
    入口で、人が離れるのを待つ（person だが、頼んでいない）／入口で、箱・台に止められた（crate・car）。"""
    w = _world(R.TO_PICKUP, 3, None)
    pts = [(1.0, 0.0), (4.0, 0.0), (4.0, 18.0)]
    assert ahead_of(w, _state(2), 0, [(4.0, 10.0), (4.0, 18.0)], (4.0, 18.0), None) is None
    for cause in ("aisle", "person", "crate", "car"):
        assert ahead_of(w, _state(None), 0, pts, (4.0, 0.0), cause) is None


def test_ahead_of_on_headland() -> None:
    """起点の決め: 枕地を走って入口へ向かっている台も、行く手を持つ。入口まで 4 − 2.5 = 1.5 m・速さ 0.5 →
    動き出すまで 1.5 ÷ 0.5 = 3 s。入る通路 2 の、終わり 18・交換 30 s。入口に着いたばかり（cause なし）は 0 s。"""
    w = _world(R.TO_PICKUP, 3, None)
    pts = [(1.0, 0.0), (4.0, 0.0), (4.0, 18.0)]
    assert ahead_of(w, _state(None), 0, pts, (2.5, 0.0), None) == Ahead(
        2, 18.0, True, 30.0, False, False, 3.0, 7)
    assert ahead_of(w, _state(None), 0, pts, (4.0, 0.0), None) == Ahead(
        2, 18.0, True, 30.0, False, False, 0.0, 7)


def test_ahead_of_asked_at_entrance() -> None:
    """入口で道を空けてもらっている台（cause = person・頼んでいる人 5 がいる）: 入る通路 2 の、これから通る
    範囲（終わり 18・交換 30 s）を、asked = True で持つ。動き出すまでの秒は、渡された 12 s。"""
    w = _world(R.TO_PICKUP, 3, None)
    pts = [(1.0, 0.0), (4.0, 0.0), (4.0, 18.0)]
    got = ahead_of(w, _state(None, {5: 20.0}), 0, pts, (4.0, 0.0), "person", 12.0)
    assert got == Ahead(2, 18.0, True, 30.0, False, True, 12.0, 7)
