"""歩き始めた人・戻り始めた人の、「道を空けてもらう」の見込み（一覧 99・100。(h5)(h6)(h9)）。書き手 daily-command-list-e2。

99 の文 (h9): 台より先を、台と同じ向きへ歩いて行き、台が追いつかない人は「歩いて行く先の房の所にいる人として数える
（…その後は、今の式）」。着いた後は摘む人なので、(h6) の「元へ戻る人 = 歩く + 待つ + 戻る」で数える。歩く間に追いつく人は、
今のまま（歩いて行く先のある人 = 歩く + 待つ − もともと歩くはずだった分）。
100 の文 (h6): 頼まない相手は「ほかの台に道を空けている人」。頼みが終わって戻り始めた人は、もう空けていないので、頼める。

値は文からの手計算。畝間 2.0 m の通路 2（中心 x = 4.0・面 3.2 と 4.8）・畝 40 m・台 0.5 m/s・人 0.79 m/s（1 tick 0.395 m）。
横の範囲 b: 幅 0.38 は 0.53 ÷ 2 + 0.5 = 0.765 m、幅 1.32 は 2.023 ÷ 2 + 0.5 = 1.5115 m。頼むのは、歩き終えて 1.0 s 後に
着く時（幅 0.38）・横の範囲に着く 1.0 s 前（幅 1.32）。"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import loss
from tests import _world15 as W
from tests import _world15_more as M

LONG = 6000.0 * W.RATE                                      # 6000 s 摘み続ける房 [kg]
B132 = 1.5115


def _world(size: tuple[float, float]) -> World:
    """人はみな終え、台はみな用が無い世界（台 2 台）。"""
    w = W.lane_world(W.phys_fix(1, size), "vsp_r20", r=2)
    for p in w.pickers:
        p.phase = P.DONE
    for r in w.robots:
        r.serving, r.goal, r.phase = None, None, R.IDLE
    return w


@pytest.mark.parametrize("size, next_y, before, after", [
    ((0.38, 0.53), 20.5, 8.06, 6.7942), (W.W132, 21.0, 69.3395, 66.0736)], ids=["w038", "w132"])
def test_99_loss_of_a_person_walking_to_the_next_bunch_does_not_jump(
        size: tuple[float, float], next_y: float, before: float, after: float) -> None:
    """台 0 は入口 (4, 0) にいて、通路 2 を y = 40 へ通り抜ける道の見込みを、毎 tick 出す（台は動かさない）。人 1 は
    (3.2, 20) で 1.0 s（2 tick）摘み、next_y へ歩いて、そこで長く摘む。台は 35 s 以上先に着くので、追いつかない。
    - 幅 0.38: 向かいに人 2 (4.8, 20)。通れない組なので、どちらか 1 人に頼む。
      前（2 人とも 20）: 20 + 2b + 0.05 = 21.58 まで 1.58 ÷ 0.79 = 2.0 s。待つ = 1.0 + 2b ÷ 0.5 = 4.06 s。
      戻る 2.0 s。計 8.06。
      歩く間と着いた後（人 1 は 20.5 の人）: 人 1 は 21.58 まで 1.08 ÷ 0.79 = 1.3671 s。計 1.3671 × 2 + 4.06 = 6.7942
      （人 2 に頼むと、22.08 まで 2.08 m なので、人 1 の方が小さい）。
    - 幅 1.32: 人 1 だけ。奥の枕地 40 へ歩き、台が出て来る 80 s まで待って戻る。房 y の人は、頼む時刻
      t0 = (y − b) ÷ 0.5 − 1、歩く a = (40 − y) ÷ 0.79 で、失う秒 = 80 − t0 + a。
      y = 20: 80 − 35.977 + 25.3165 = 69.3395。
      y = 21: 80 − 37.977 + 24.0506 = 66.0736。
    台の遅れは、どの tick も 0。歩く間の値は、着いた後と同じ（戻る分を抜かない）。"""
    w = _world(size)
    phys = W.phys_fix(1, size)
    W.walker(w, 1, 3.2, [20.0, next_y], LONG, 0.0)
    w.pickers[1].pick_left = 1.0 * W.RATE
    if size[0] < 1.0:
        W.walker(w, 2, 4.8, [20.0], LONG, 0.0)
    w.robots[0].pos = (4.0, 0.0)
    tr = w.traffic
    assert tr is not None
    seen: list[P] = []
    for n in range(1, 9):
        traffic.begin_tick(w, 0.5)
        p = w.pickers[1]
        late, lost = M.ask_cost(w, tr, 0, 2, 0.0, 40.0)
        want = before if p.phase is P.PICKING and p.pos[1] == pytest.approx(20.0) else after
        assert late == pytest.approx(0.0, abs=1e-9), n
        assert lost == pytest.approx(want, abs=1e-3), (n, p.phase, p.pos)
        seen.append(p.phase)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
    walks = [i for i, ph in enumerate(seen) if ph is P.MOVING]
    # 前・中・後を見た
    assert walks and seen[0] is P.PICKING and seen[-1] is P.PICKING and walks[-1] < len(seen) - 1


def test_99_person_the_vehicle_already_overlaps_still_counts_as_walking_on() -> None:
    """今のままの方: 幅 1.32 の台 0 は (4, 19)。人 1 は (3.2, 20) を、30 の房へ歩く途中。差 1.0 ≤ b なので、もう届いている
    （追いつく人）。今の位置で数える: すぐ頼む。奥の枕地まで 20 ÷ 0.79 = 25.3165 s 歩き、台が出て来る 21 ÷ 0.5 = 42 s まで
    待つ。もともと歩くはずだった 10 ÷ 0.79 = 12.6582 s を引いて、42 − 12.6582 = 29.3418 s。"""
    w = _world(W.W132)
    W.enter(w, 0, (4.0, 19.0))
    W.walker(w, 1, 3.2, [30.0], LONG, 0.0, phase=P.MOVING)
    w.pickers[1].pos = (3.2, 20.0)
    traffic.begin_tick(w, 0.5)
    tr = w.traffic
    assert tr is not None
    late, lost = M.ask_cost(w, tr, 0, 2, 19.0, 40.0)
    assert late == pytest.approx(0.0, abs=1e-9)
    assert lost == pytest.approx(29.3418, abs=1e-3)


def test_100_person_who_starts_back_can_be_asked_in_the_same_tick() -> None:
    """幅 1.32。台 1 は (4, 15) から、枕地 0 を通って拠点へ帰る。人 1 (4.8, 10) は頼まれて枕地 0 へ出て、台 1 が出て来たら
    戻り始める。台 0 は奥の入口 (4, 40) にいて、通路 2 を y = 0 へ通り抜ける道の見込みを、毎 tick 出す（動かさない）。
    人 1 が戻り始めた初めの tick（y = 0.395）から、台 0 は人 1 に頼める（∞ にならない）。人 1 は台 0 の方へ歩くので、今の
    位置 y で数える: 頼む時刻 t0 = (40 − y − b) ÷ 0.5 − 1、枕地 0 まで a = y ÷ 0.79 歩き、台が出て来る 80 s まで待って戻る。
    台の遅れ 0、失う秒 = 80 − t0 + a = 4.023 + 2y + y ÷ 0.79（y = 0.395 で 5.313 s）。戻り始めから 5 tick 見る。"""
    w = _world(W.W132)
    phys = W.phys_fix(1, W.W132)
    W.enter(w, 1, (4.0, 15.0), far=True)
    W.walker(w, 1, 4.8, [10.0], LONG, 0.0)
    w.robots[1].phase, w.robots[0].pos = R.TO_DEPOT, (4.0, 40.0)
    tr = w.traffic
    assert tr is not None
    out, back = False, 0
    for n in range(1, 200):
        traffic.begin_tick(w, 0.5)
        agents.step_picker(w, 1, phys, (n - 1) * 0.5, 0.5)
        y = w.pickers[1].pos[1]
        out = out or y <= 1e-9
        if out and y > 1e-9:
            leg = loss.leg(w, tr, 0, 2, 40.0, 0.0)
            assert leg.blocked
            want = 2.0 * B132 + 1.0 + 2.0 * y + y / 0.79
            assert leg.delay_s == pytest.approx(0.0, abs=1e-9), (n, y)
            assert leg.person_s == pytest.approx(want, abs=1e-3), (n, y)
            back += 1
            if back == 5:
                break
        agents.step_robot(w, 1, phys, 0.5)
    assert back == 5
