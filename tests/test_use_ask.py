"""use_ask.py（(h6)(p4) を、世界と状態から呼ぶ所）の確かめ。期待値は手計算（docstring に式と数字）。

世界は、場面のテストの助け（tests/_world15.py。sh R/fc/install_tests.sh <作業フォルダ> で入る）
で置く。60 × 40 m の垣根。台 0 は拠点 (0, 0)、
人はみな奥の枕地 (40, 40)。走る速さ 0.5、歩く速さ 0.79、重み 1.0、頼む時の 1.0 秒、余分 0.05 m。
台を通路の中に置く時は、tr.at を、このテストが直に書く（use_ask は状態を書かない）。
"""
from __future__ import annotations

import pytest

from tests import _world15_more as M
from tests._world15 import crate, lane_world, phys_real, place
from src.sim_rt.state import P, World
from src.sim_rt.traffic import use_ask
from src.sim_rt.traffic.core import TrafficState


def due(w: World, tr: TrafficState, rid: int, k: int, y0: float, y1: float,
        allow_exit: bool = True) -> dict[int, float]:
    """この tick に頼む人 → 歩く先（use_ask.due_items を、見やすい形に）。"""
    return {i.pid: i.to for i in use_ask.due_items(w, tr, rid, k, y0, y1, allow_exit=allow_exit)}


def solo_world() -> World:
    """幅 1.32 m・畝間 2.5 m（横の範囲 1.5115）。通路 2 の中心 x = 5.0。人 1 を、面 3.95 の y = 10 に置く。"""
    w = lane_world(phys_real("w132", "kg20"), "vsp_r25")
    place(w, 1, (3.95, 10.0))
    return w


def test_solo_outside_exit_is_cheaper() -> None:
    """台は外。通路 2 を 0 → 40 へ通り抜ける道。人 s = 10。
    先の枕地へ: 頼む時刻 (10 − 1.5115) ÷ 0.5 − 1 = 15.977、歩く 30 ÷ 0.79 = 37.9747、台が出る 80。
      失う = 80 − 15.977 + 37.9747 = 101.9977、遅れ 0 → 101.9977。
    入口へ: 歩く 10 ÷ 0.79 = 12.6582（遅れも）、待つ 3.023、戻り終える = max(28.3394,
      12.6582 + 11.5115 ÷ 0.5 = 35.6812)、戻る 20.0。失う 35.6812 → 12.6582 + 35.6812 = 48.3394。
    入口の方が小さい → 歩く先は入口（y = 0）。頼むのは、台が入口 (5, 0) に着いた時。
    allow_exit=False なら、入口へ出る方を比べず、先の枕地へ: (0, 101.9977)。"""
    w = solo_world()
    tr = w.traffic
    assert tr is not None
    delay, lost = M.ask_cost(w, tr, 0, 2, 0.0, 40.0, allow_exit=True)
    assert delay == pytest.approx(12.6582, abs=1e-4)
    assert lost == pytest.approx(35.6812, abs=1e-4)
    assert delay + 1.0 * lost == pytest.approx(48.3394, abs=1e-4)
    assert due(w, tr, 0, 2, 0.0, 40.0, allow_exit=True) == {}    # 台はまだ (0, 0)
    w.robots[0].pos = (5.0, 0.0)
    assert due(w, tr, 0, 2, 0.0, 40.0, allow_exit=True) == {1: 0.0}
    far = M.ask_cost(w, tr, 0, 2, 0.0, 40.0, allow_exit=False)
    assert far == pytest.approx((0.0, 101.9977), abs=1e-4)


def test_solo_inside_forward() -> None:
    """台は通路 2 の中 y = 2。人 s = 8。頼む時刻 (8 − 1.5115) ÷ 0.5 − 1 = 11.977、歩く 37.9747、
    台が出る 38 ÷ 0.5 = 76。失う = 76 − 11.977 + 37.9747 = 101.9977、遅れ 0。
    横の範囲まで 6.4885 m = 12.977 s > 1.0 → まだ頼まない。台が y = 7.99 なら 0.4985 m = 0.997 s → 頼む。"""
    w = solo_world()
    tr = w.traffic
    assert tr is not None
    tr.at[0] = 2
    w.robots[0].pos = (5.0, 2.0)
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == pytest.approx((0.0, 101.9977), abs=1e-4)
    assert due(w, tr, 0, 2, 2.0, 40.0) == {}
    w.robots[0].pos = (5.0, 7.99)
    assert due(w, tr, 0, 2, 7.99, 40.0) == {1: 40.0}


def test_solo_waiting_person_loses_nothing() -> None:
    """ロボットを待って立っている人は、失う時間 0（台の遅れも 0）。台の後ろの人（s < 0）は、頼まない。"""
    w = solo_world()
    tr = w.traffic
    assert tr is not None
    tr.at[0] = 2
    w.robots[0].pos = (5.0, 2.0)
    w.pickers[1].phase = P.WAITING
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == pytest.approx((0.0, 0.0))
    w.pickers[1].phase = P.PICKING
    assert M.ask_cost(w, tr, 0, 2, 12.0, 40.0) == (0.0, 0.0)


def test_pair_picks_the_cheaper_person() -> None:
    """幅 0.60 m・畝間 2.0 m（横の範囲 0.945）。通路 2 の中心 x = 4.0。人 1 = 左の面 y = 10、人 2 = 右の面
    y = 10.5。台は中 y = 2、40 へ通り抜ける。s = 8 と 8.5。組の横の範囲まで 7.055 m = 14.11 s。
    待つのは、乗り物が、残った人の横を通り過ぎるまで（(h6) の決め 2026-12-23）。
    人 1 に頼む: 歩く先 s = 8.5 + 1.94 = 10.44、歩く 2.44 ÷ 0.79 = 3.0886、歩き終える 13.11、
      残った人 2 の横を通り過ぎる (8.5 + 0.945) ÷ 0.5 = 18.89、待つ 5.78、失う 5.78 + 2 × 3.0886 = 11.9572。
    人 2 に頼む: 歩く先 s = 8 + 1.94 = 9.94（y = 11.94）、歩く 1.44 ÷ 0.79 = 1.8228、歩き終える 13.11、
      残った人 1 の横を通り過ぎる (8 + 0.945) ÷ 0.5 = 17.89、待つ 4.78、失う 4.78 + 2 × 1.8228 = 8.4256
      → 人 2。
    頼む時: 14.11 > 1.8228 + 1 → まだ。台が y = 8.5 なら、まで 0.555 m = 1.11 s ≤ 2.8228 → 人 2 を 11.94 へ。"""
    w = lane_world(phys_real("w060", "kg20"), "vsp_r20")
    place(w, 1, (3.2, 10.0))
    place(w, 2, (4.8, 10.5))
    tr = w.traffic
    assert tr is not None
    tr.at[0] = 2
    w.robots[0].pos = (4.0, 2.0)
    assert M.ask_cost(w, tr, 0, 2, 2.0, 40.0) == pytest.approx((0.0, 8.4256), abs=1e-4)
    assert due(w, tr, 0, 2, 2.0, 40.0) == {}
    w.robots[0].pos = (4.0, 8.5)
    got = due(w, tr, 0, 2, 8.5, 40.0)
    assert list(got) == [2] and got[2] == pytest.approx(11.94)


def pair_world() -> tuple[World, TrafficState]:
    """幅 0.60 m・畝間 2.0 m（横の範囲 0.945）。台 0 は、通路 2（中心 x = 4.0。面 3.2 と 4.8）の y = 2。"""
    w = lane_world(phys_real("w060", "kg20"), "vsp_r20")
    tr = w.traffic
    assert tr is not None
    tr.at[0] = 2
    w.robots[0].pos = (4.0, 2.0)
    return w, tr


def asked(w: World, tr: TrafficState, before: int | None = None) -> list[tuple[int, float]] | None:
    """2 → 40 へ通り抜ける道で頼む (人, 歩く先)。before は、もう頼んである人（頼めるなら、その人のまま。(h5)）。"""
    tr.ask.clear()
    tr.asking.clear()
    if before is not None:
        tr.ask[before], tr.asking[0] = (0, tr.tick, 11.94), {before: 11.94}
    items = use_ask.plan(w, tr, 0, 2, 2.0, 40.0)
    return None if items is None else [(i.pid, round(i.to, 6)) for i in items]


def test_plan_facing_pair_either_one_opens_the_way() -> None:
    """(h6) その 1 人が空ければ通れる人に頼む。y = 10 に向かい合う 2 人: 0.9 + 0.6 + 0.9 = 2.40 > 2.0（通れない）。1 人が
    抜けると、残りは片側の寄った人: 0.9 + 0.6 + 0.3 = 1.80 ≤ 2.0。2 人のどちらでもよい: もう頼んだ人がいれば、
    その人のまま。いなければ、秒も位置も同じなので、番号の若い 1。歩く先 = 10 + 2 × 0.945 + 0.05 = 11.94。"""
    w, tr = pair_world()
    place(w, 1, (3.2, 10.0))
    place(w, 2, (4.8, 10.0))
    assert asked(w, tr) == [(1, 11.94)]
    assert asked(w, tr, before=1) == [(1, 11.94)]
    assert asked(w, tr, before=2) == [(2, 11.94)]


def test_plan_facing_pair_and_a_crate_only_the_one_across_the_crate_opens_the_way() -> None:
    """(h6) 向かい合う 2 人（1 = 左、2 = 右）と、左の面の箱（短い辺 0.364）。みな y = 10。
    1 が抜ける: 左の箱 0.864 + 0.6 + 右の人 0.9 = 2.364 > 2.0 → 通れない。
    2 が抜ける: 左 max(0.40, 0.364) + 0.5 = 0.9、0.9 + 0.6 + 0.3 = 1.80 ≤ 2.0 → 通れる。
    頼むのは 2 だけ（2 人の秒は同じなので、番号で選ぶなら 1 になる）。先に 1 に頼んであっても、2。"""
    w, tr = pair_world()
    place(w, 1, (3.2, 10.0))
    place(w, 2, (4.8, 10.0))
    w.ground.append(crate(1, (3.2, 10.0)))
    assert asked(w, tr) == [(2, 11.94)]
    assert asked(w, tr, before=1) == [(2, 11.94)]


def test_plan_person_across_a_crate_opens_the_way_but_not_between_two_crates() -> None:
    """(h6) 人（左）と向かいの箱（右）: 0.9 + 0.6 + 0.864 = 2.364 > 2.0。人が抜けると 0.3 + 0.6 + 0.864 = 1.764 ≤ 2.0
    → その人に頼む。左にも箱がある: 抜けても 0.864 + 0.6 + 0.864 = 2.328 > 2.0 → 頼める人がいない（None）。"""
    w, tr = pair_world()
    place(w, 7, (3.2, 10.0))
    w.ground.append(crate(1, (4.8, 10.0)))
    assert asked(w, tr) == [(7, 11.94)]
    w.ground.append(crate(2, (3.2, 10.0)))
    assert asked(w, tr) is None


def test_pair_one_person_alone_is_no_group() -> None:
    """向かい合う相手のいない 1 人は、寄れば通れる（1.80 ≤ 2.0）ので、頼まない: (0, 0)。"""
    w = lane_world(phys_real("w060", "kg20"), "vsp_r20")
    place(w, 1, (3.2, 10.0))
    tr = w.traffic
    assert tr is not None
    assert M.ask_cost(w, tr, 0, 2, 0.0, 40.0) == (0.0, 0.0)


def test_exchange_left_counts_the_headland_run() -> None:
    """交換の途中の人（残り 40 s）。台は拠点 (0, 0)、通路 2 の入口 (5, 0) まで枕地 5 m。人は y = 10。
    先の枕地へ歩いてもらう（allow_exit=False）: 人（0.79）は台（0.5）より速く、台の遅れは、交換の残りの分だけ。
    通路の中を走って横の範囲に着くまで (10 − 1.5115) ÷ 0.5 = 16.977 s → 遅れ 40 − 16.977 = 23.023 s。
    入口まで枕地を走る 5 m（10 s）も引くと（approach_m=5）、遅れ 13.023 s。人の秒は変わらない。"""
    w = solo_world()
    tr = w.traffic
    assert tr is not None
    w.pickers[1].phase = P.EXCHANGING
    w.pickers[1].busy_s = 40.0
    d0, l0 = M.ask_cost(w, tr, 0, 2, 0.0, 40.0, allow_exit=False)
    d1, l1 = M.ask_cost(w, tr, 0, 2, 0.0, 40.0, allow_exit=False, approach_m=5.0)
    assert d0 == pytest.approx(23.023, abs=1e-6) and d1 == pytest.approx(13.023, abs=1e-6)
    assert l0 == pytest.approx(l1)
