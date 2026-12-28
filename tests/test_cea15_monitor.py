"""見張り（monitor.py）の単体テスト。世界は、土台の World を直に組む最小の物（sim は回さない）。

回し方: cd R/base && PYTHONPATH=.:R/fc <python> -m pytest R/fc/test_monitor.py
通路は番号 2。畝間 2.5 m: 中心 x = 5.0、面は 3.95（左）・6.05（右）。畝間 2.0 m: 中心 4.0、面 3.2・4.8。H = 40。
機体（全幅・全長）と横の範囲（L ÷ 2 + 0.5）: w132 = (1.32, 2.023) → 1.5115、w060 = (0.60, 0.89) → 0.945、
w038 = (0.38, 0.53) → 0.765。期待値は、docstring の手計算。
"""
from __future__ import annotations

import pytest

from tests.monitor15 import Monitor, Rules, rules_from
from src.domain.geometry import LanePitch
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.sim_rt.state import GroundCrate, P, PickerRT, R, RobotRT, World

W132, W060, W038 = (1.32, 2.023), (0.60, 0.89), (0.38, 0.53)
FAR = (40.0, 40.0)                               # 奥の枕地（どの通路にも入らない）


class Scene:
    """人 n_p 人・台 n_r 台を、奥の枕地に置いた世界と見張り。tick() が 1 tick（0.5 s）進めて見張りを呼ぶ。"""

    def __init__(self, size: tuple[float, float], pitch: float = 2.5, n_p: int = 3, n_r: int = 1,
                 **kw: float) -> None:
        self.w = World(field=Field(W=30.0, H=40.0), box_kg=10.0,
                       pickers=tuple(PickerRT(pos=FAR, seq=(), phase=P.PICKING) for _ in range(n_p)),
                       robots=tuple(RobotRT(pos=FAR) for _ in range(n_r)),
                       lane_pitch=LanePitch(pitch, "aisle", 0.2), pickup_radius=2.0)
        self.mon = Monitor(Rules(pitch=pitch, height=40.0, sizes=tuple(size for _ in range(n_r)),
                                 e_crate=0.345, **kw))
        self.t = 0.0

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self.t += 0.5
            for p in self.w.pickers:             # V7 を保つ: 相の時間の和 = 経過時間
                p.phase_s[P.PICKING] = self.t
            self.mon(self.w, self.t)

    def n(self, kind: str) -> int:
        return self.mon.count.get(kind, 0)


def _robot(s: Scene, rid: int, pos: tuple[float, float], phase: R = R.TO_DEPOT,
           serving: int | None = None, goal: tuple[float, float] | None = None) -> RobotRT:
    r = s.w.robots[rid]
    r.pos, r.phase, r.serving, r.goal = pos, phase, serving, goal
    return r


def test_rules_band_and_one_lane():
    """横の範囲 = 2.023 ÷ 2 + 0.5 = 1.5115。すれ違い 2w + 1.1: w038 は 1.86（2.0 で可）、w060 は 2.30
    （2.0 で不可・2.5 で可）、w132 は 3.74（2.5 で不可）。"""
    assert abs(Rules(2.5, 40.0, (W132,), 0.345).band(0) - 1.5115) < 1e-12
    assert not Rules(2.0, 40.0, (W038, W038), 0.345).one_lane
    assert Rules(2.0, 40.0, (W060, W060), 0.345).one_lane
    assert not Rules(2.5, 40.0, (W060, W060), 0.345).one_lane
    assert Rules(2.5, 40.0, (W132, W132), 0.345).one_lane


def test_v1_person_beside_a_wide_vehicle():
    """w132・畝間 2.5: 寄った人 1 人の横は 0.9 + 1.32 + 0.3 = 2.52 > 2.5。人 1 は y = 20（左の面）。
    台が 17.0 → 18.6 へ動く（差 1.4 ≤ 1.5115）→ V1 が 1 件。18.4 止まり（差 1.6 > 1.5115）なら 0。"""
    for y1, want in ((18.6, 1), (18.4, 0)):
        s = Scene(W132)
        s.w.pickers[1].pos = (3.95, 20.0)
        _robot(s, 0, (5.0, 17.0))
        s.tick()
        s.w.robots[0].pos = (5.0, y1)
        s.tick()
        assert s.n("V1") == want
        assert s.mon.viol == ([("V1", 1.0, 0, 1)] if want else [])


def test_v1_narrow_vehicle_fits_beside_one_person_but_not_between_two():
    """w038・畝間 2.0: 寄った人 1 人 0.9 + 0.38 + 0.3 = 1.58 ≤ 2.0 → 0。両側の寄った人 0.9 + 0.38 + 0.9 = 2.18 > 2.0
    → 組の 2 人で 2 件。向かいの人が横の範囲 0.765 の外（y の差 0.8）なら、同時に横にいないので 0。"""
    for other_y, want in ((None, 0), (20.3, 2), (20.8, 0)):
        s = Scene(W038, pitch=2.0)
        s.w.pickers[1].pos = (3.2, 20.0)
        if other_y is not None:
            s.w.pickers[2].pos = (4.8, other_y)
        _robot(s, 0, (4.0, 19.0))
        s.tick()
        s.w.robots[0].pos = (4.0, 20.0)
        s.tick()
        assert s.n("V1") == want


def test_v1_does_not_count_the_partner_the_vehicle_stops_short_of():
    """(h1)①: 向かう相手（TO_PICKUP・serving）の手前で止まる道は、見ない → 0。見込んだ場所 y = 30 が相手（y = 20）
    の先にある時は、道の終わり 30 − 2 = 28 までの間に相手がいるので、ほかの人と同じに見る → 1 件。
    見込んだ場所と反対の向き（枕地へ出る向き 18.6 → 18.3）に動く時は、通り越さないので 0。"""
    for goal, y0, y1, want in ((None, 17.0, 18.6, 0), ((3.95, 30.0), 17.0, 18.6, 1),
                               ((3.95, 30.0), 18.6, 18.3, 0)):
        s = Scene(W132)
        s.w.pickers[1].pos = (3.95, 20.0)
        _robot(s, 0, (5.0, y0), R.TO_PICKUP, serving=1, goal=goal)
        s.tick()
        s.w.robots[0].pos = (5.0, y1)
        s.tick()
        assert s.n("V1") == want


def test_v1_crates_and_the_crate_being_collected():
    """w060・畝間 2.0: 両側の 10 kg の箱 0.845 + 0.60 + 0.845 = 2.29 > 2.0。箱 0 は左（y = 20）、箱 1 は右（y = 20.3）。
    台が 18.0 → 19.5 へ（差 0.5・0.8 ≤ 0.945）。向かう箱が無ければ 2 件（箱ごと）。(h1)②: 箱 0 を回収しに行く台は、
    箱 0 と、それから横の範囲以内（0.3 ≤ 0.945）の箱 1 を見ない → 0。片側の箱だけなら 0.845 + 0.6 + 0.3 = 1.745 → 0。"""
    for both, target, want in ((True, False, 2), (True, True, 0), (False, False, 0)):
        s = Scene(W060, pitch=2.0)
        c0 = GroundCrate(0, 1, (3.2, 20.0), 10.0, 0.0)
        s.w.ground.append(c0)
        if both:
            s.w.ground.append(GroundCrate(1, 2, (4.8, 20.3), 10.0, 0.0))
        r = _robot(s, 0, (4.0, 18.0), R.TO_PICKUP)
        r.target = c0 if target else None
        s.tick()
        r.pos = (4.0, 19.5)
        s.tick()
        assert s.n("V1") == want
        assert sorted(v[3] for v in s.mon.viol) == (["c0", "c1"] if want else [])
        assert s.mon.info.get("exempted", 0) == (1 if target else 0)


def test_v1_after_a_hand_over_only_moving_away_is_free():
    """(h1)③: 台（y = 18.6）のそばの人 1（y = 20）が WAITING → EXCHANGING → PICKING。その後、離れる向き
    （18.6 → 18.35）は 0。寄る向き（18.6 → 18.85）は V1h が 1 件。通り越す向き（18.6 → 20.2）も V1h が 1 件。"""
    for y1, want in ((18.35, 0), (18.85, 1), (20.2, 1)):
        s = Scene(W132)
        p = s.w.pickers[1]
        p.pos, p.phase = (3.95, 20.0), P.WAITING
        r = _robot(s, 0, (5.0, 18.6), R.TO_PICKUP, serving=1)
        s.tick()
        p.phase, r.phase, r.serving = P.EXCHANGING, R.AT_PICKUP, None
        s.tick()
        p.phase, r.phase = P.PICKING, R.TO_DEPOT
        s.tick()
        r.pos = (5.0, y1)
        s.tick()
        assert (s.n("V1h"), s.n("V1")) == (want, 0)


def test_v1_arriving_for_the_hand_over_is_not_counted_and_the_next_aisle_is_not_confused():
    """(h1)①: 向かう相手（y = 20）へ寄り（17.0 → 18.6）、その tick に受け渡しを始める（相手は EXCHANGING、台は
    AT_PICKUP・serving なし）→ 0。隣の通路（x = 7.5）の同じ y に別の台がいても、受け渡した台を取り違えない:
    その後、離れる向き（18.6 → 18.35）も 0。"""
    s = Scene(W132, n_r=2)
    p = s.w.pickers[1]
    p.pos, p.phase = (3.95, 20.0), P.WAITING
    r = _robot(s, 0, (5.0, 17.0), R.TO_PICKUP, serving=1)
    _robot(s, 1, (7.5, 20.0), R.TO_PICKUP, serving=2)
    s.tick()
    r.pos, r.phase, r.serving, r.busy_s, p.phase = (5.0, 18.6), R.AT_PICKUP, None, 10.0, P.EXCHANGING
    s.tick()
    r.busy_s, r.phase, p.phase = 0.0, R.TO_DEPOT, P.PICKING
    s.tick()
    r.pos = (5.0, 18.35)
    s.tick()
    assert (s.n("V1"), s.n("V1h")) == (0, 0)


def test_v4_does_not_count_a_vehicle_that_is_busy_with_an_exchange():
    """交換の途中（busy_s > 0）で動けない台と、交換を終えた tick、その次の tick（土台の相の移りで、台がまだ
    走らされない tick）は、満杯を待って止まった tick に数えない。busy_s = 0 にしてから 4 tick: 1・2 tick 目は
    数えず、3・4 tick 目を数える（2 tick）。"""
    s = Scene(W132)
    s.w.pickers[1].pos = (3.95, 20.0)
    r = _robot(s, 0, (5.0, 23.0), R.TO_PICKUP, serving=1, goal=(3.95, 26.0))
    r.busy_s = 1.0
    s.tick(2)
    r.busy_s = 0.0
    s.tick(4)
    assert s.mon.v4_ticks == 2


def test_v4_does_not_count_the_ticks_a_vehicle_waits_for_people_it_asked():
    """(h6) 頼んで、どくまで待つ間は、V4 にも V4w にも数えない。台は y = 23（相手 1 は 20、見込んだ場所 26）で止まっている。
    初めの 1 tick（だれも動かない。見張りが前の位置を覚える tick）は数える。その後、人 2（y = 24.0。横の範囲の
    中）が、2 tick の間、YIELD の秒を 0.5 s ずつ増やしながら、0.395 m ずつ奥へ歩く（24.395・24.79。差 1.79 ≤
    1.5115 + 0.5）→ 数えない。続く 2 tick は、人 2 が止まる → 数える。計 1 + 2 = 3 tick。
    歩かずに YIELD の秒だけ増える人（よけて止まった人）は、外さない: 5 tick とも数える。
    人 2 は、待つ所（26 + 1.5115 + 0.05 = 27.5615）への道の先にいて、横を通れない（0.9 + 1.32 + 0.3 = 2.52 > 2.5）ので、
    数える先は V4w で、V4 は 0。"""
    for walks, want in ((True, 3), (False, 5)):
        s = Scene(W132)
        s.w.pickers[1].pos = (3.95, 20.0)
        p = s.w.pickers[2]
        p.pos = (6.05, 24.0)
        _robot(s, 0, (5.0, 23.0), R.TO_PICKUP, serving=1, goal=(3.95, 26.0))
        s.tick()
        for n in range(1, 5):
            if n <= 2:
                p.phase_s[P.YIELD] = p.phase_s.get(P.YIELD, 0.0) + 0.5
                if walks:
                    p.pos = (6.05, 24.0 + 0.395 * n)
            s.tick()
        assert (s.mon.v4_ticks, s.mon.v4w_ticks) == (0, want), walks


def test_v1_two_vehicles_beside_one_person():
    """(w7) w038・畝間 2.5: 寄った人 1 人と 2 台は 1.7 + 2 × 0.38 = 2.46 ≤ 2.5 → 0。w060 は 1.7 + 1.2 = 2.90 > 2.5 →
    後から動いた台 1 に 1 件（台 0 は人の横で止まっている。人 1 は台 0 の向かう相手だが、並ぶ台がいるので外さない）。"""
    for size, want in ((W038, 0), (W060, 1)):
        s = Scene(size, n_r=2)
        s.w.pickers[1].pos = (3.95, 20.0)
        _robot(s, 0, (5.0, 20.0), R.TO_PICKUP, serving=1)
        _robot(s, 1, (5.0, 17.0))
        s.tick()
        s.w.robots[1].pos = (5.0, 19.8)
        s.tick()
        assert s.n("V1") == want
        assert s.mon.viol == ([("V1", 1.0, 1, 1)] if want else [])


def test_v2a_two_vehicles_in_one_aisle_of_a_one_lane_world():
    """w132・畝間 2.5（すれ違えない）: 同じ通路に 2 台で、始まりに V2a が 1 件、続いた 3 tick。別の通路なら 0。"""
    for x1, want in ((5.0, 1), (7.5, 0)):
        s = Scene(W132, n_r=2)
        _robot(s, 0, (5.0, 10.0))
        _robot(s, 1, (x1, 30.0))
        s.tick(3)
        assert s.n("V2a") == want and s.n("V2a_ticks") == 3 * want
        assert s.mon.viol == ([("V2a", 0.5, 0, 1)] if want else [])


def test_v2b_three_vehicles_abreast_do_not_fit():
    """(h14) w038・畝間 2.5: 並ぶ = 中心の差 ≤ 0.53 + 0.5 = 1.03。2 台は 0.6 + 0.76 + 0.5 = 1.86 ≤ 2.5 → 0。
    3 台（y = 20.0・20.5・21.0）は 0.6 + 1.14 + 1.0 = 2.74 > 2.5 → 1 件。3 台めが 1.1 離れていれば（21.6）0。"""
    for ys, want in (((20.0, 20.5), 0), ((20.0, 20.5, 21.0), 1), ((20.0, 20.5, 21.6), 0)):
        s = Scene(W038, n_r=3)
        for rid, y in enumerate(ys):
            _robot(s, rid, (5.0, y))
        s.tick(2)
        assert s.n("V2b") == want and s.n("V2a") == 0
        assert s.n("V2b_ticks") == 2 * want


def test_v2b_counts_only_the_vehicles_that_overlap_at_one_point():
    """(h14) 足すのは、同じ点で同時に重なる台だけ（範囲 = 中心 ± (0.53 ÷ 2 + 0.25) = ± 0.515）。w038・畝間 2.0。
    y = 1.0・2.0・3.0: 範囲 [0.485, 1.515]・[1.485, 2.515]・[2.485, 3.515]。3 台が共に持つ点は無く、どの点も 2 台
    （0.6 + 0.76 + 0.5 = 1.86 ≤ 2.0）→ 0。y = 1.6・2.0・2.4: [1.885, 2.115] で 3 台（2.74 > 2.0）→ 1 件。"""
    for ys, want in (((1.0, 2.0, 3.0), 0), ((1.6, 2.0, 2.4), 1)):
        s = Scene(W038, pitch=2.0, n_r=3)
        for rid, y in enumerate(ys):
            _robot(s, rid, (4.0, y))
        s.tick(2)
        assert s.n("V2b") == want and s.n("V2a") == 0


def test_v3_person_walks_into_the_side_of_a_vehicle():
    """w132・畝間 2.5（寄っても 2.52 > 2.5）。台は y = 20 で止まっている。人 1 が 22.0 → 21.4（差 2.0 → 1.4、
    横の範囲 1.5115 の中へ）→ V3 が 1 件。21.6 止まり（1.6）は 0。w038 なら 1.58 ≤ 2.5 で 0。"""
    for size, y1, want in ((W132, 21.4, 1), (W132, 21.6, 0), (W038, 20.5, 0)):
        s = Scene(size)
        s.w.pickers[1].pos = (3.95, 22.0)
        _robot(s, 0, (5.0, 20.0))
        s.tick()
        s.w.pickers[1].pos = (3.95, y1)
        s.tick()
        assert (s.n("V3"), s.n("V3in")) == (want, 0)


def test_v3_partner_may_approach_only_when_the_goal_is_short_of_the_vehicle():
    """(p1): 向かう相手は、台へ、0.5 m を取らずに近づいてよい。w132・畝間 2.5: 機体の横の空き 1.25 − 0.66 = 0.59 <
    摘む人の端 0.75 なので、機体の真横（20 ± 1.0115）へは入れない。22.0 から歩く。
    - 次の房 20.5（台の手前の側）で、21.4 まで（機体の端 21.0115 の手前）→ 0。21.0 まで入る（真横）→ 1 件。
    - 次の房 18（台の向こう側）は、ほかの人と同じ: 21.4（横の範囲 21.5115 の中）で 1 件。
    - w060・畝間 2.5（1.25 − 0.30 = 0.95 ≥ 0.75。体が入る）は、真横 20.5 まで入っても 0。ただし、w060 は寄った人
      1 人の横を通れる（1.80 ≤ 2.5）ので、もともと破れにならない。体が入らない w060・畝間 2.0（1.0 − 0.30 = 0.70）
      も、1.80 ≤ 2.0 で 0（幅の式が成り立つ所は、見ない）。"""
    for size, pitch, dest, y1, want in ((W132, 2.5, 20.5, 21.4, 0), (W132, 2.5, 20.5, 21.0, 1),
                                        (W132, 2.5, 18.0, 21.4, 1), (W060, 2.5, 20.5, 20.5, 0),
                                        (W060, 2.0, 20.5, 20.5, 0)):
        s = Scene(size, pitch=pitch)
        x, cx = (3.95, 5.0) if pitch == 2.5 else (3.2, 4.0)
        p = s.w.pickers[1]
        p.pos, p.phase, p.seq, p.i = (x, 22.0), P.MOVING, (Bunch(x, dest, 1.0),), 0
        _robot(s, 0, (cx, 20.0), R.TO_PICKUP, serving=1)
        s.tick()
        p.pos = (x, y1)
        s.tick()
        assert s.n("V3") == want, (size, pitch, dest, y1)


def test_v3in_person_inside_walks_toward_the_vehicle():
    """もう横の範囲にいる人（差 1.4）が、台の側へ 21.4 → 21.2 → V3in が 1 件。離れる 21.4 → 21.45 は 0。"""
    for y1, want in ((21.2, 1), (21.45, 0)):
        s = Scene(W132)
        s.w.pickers[1].pos = (3.95, 21.4)
        _robot(s, 0, (5.0, 20.0))
        s.tick()
        s.w.pickers[1].pos = (3.95, y1)
        s.tick()
        assert (s.n("V3in"), s.n("V3")) == (want, 0)


def test_v4_waiting_inside_the_range_the_partner_will_pick():
    """相手 1 は y = 20 で摘んでいて、見込んだ場所は y = 26。範囲は 20 − 1.5115 = 18.4885 〜 26 + 1.5115 = 27.5115。
    台が y = 23 で 4 tick 止まる → 4 tick・最長 2.0 s。相手の摘み終えた側 y = 18.0（差 2.0 > 1.5115）→ 0。
    見込んだ場所の先 y = 27.6（差 1.6 > 1.5115）→ 0。相手が満杯で待っている（WAITING）なら 0。"""
    for y, phase, want in ((23.0, P.PICKING, 4), (18.0, P.PICKING, 0), (27.6, P.PICKING, 0),
                           (23.0, P.WAITING, 0)):
        s = Scene(W132)
        s.w.pickers[1].pos, s.w.pickers[1].phase = (3.95, 20.0), phase
        _robot(s, 0, (5.0, y), R.TO_PICKUP, serving=1, goal=(3.95, 26.0))
        s.tick(4)
        s.mon.finish(s.w)
        assert s.mon.v4_ticks == want
        assert s.mon.v4_longest_s == want * 0.5
        assert s.mon.summary()["first"]["V4"] == ([("V4", 0.0, 0, 1)] if want else [])


def test_v4_range_includes_the_bunch_the_partner_picks_next():
    """(h10)「相手がこれから摘む範囲」= 今の位置・次に摘む房・見込んだ場所を全部含む区間。相手 1 は y = 20、
    見込んだ場所は y = 22、房は y = 20（seq[0]）と y = 30（seq[1]）。次に摘む房は、摘む間は seq[i + 1]、歩く間は seq[i]。
    - 摘む（i = 0）・歩く（i = 1）とも、次は 30。区間は 20 〜 30、± 1.5115 で 18.4885 〜 31.5115。台が y = 27 で 4 tick
      止まる → 4 tick。y = 31.6（差 1.6 > 1.5115）→ 0。
    - 歩く（i = 0。次は 20）・摘む（i = 1。次の房は無い）なら、区間は 20 〜 22 で、23.5115 まで。y = 27 は 0。"""
    for y, phase, i, want in ((27.0, P.PICKING, 0, 4), (27.0, P.MOVING, 1, 4), (31.6, P.PICKING, 0, 0),
                              (27.0, P.MOVING, 0, 0), (27.0, P.PICKING, 1, 0)):
        s = Scene(W132)
        p = s.w.pickers[1]
        p.pos, p.phase, p.i = (3.95, 20.0), phase, i
        p.seq = (Bunch(3.95, 20.0, 1.0), Bunch(3.95, 30.0, 1.0))
        _robot(s, 0, (5.0, y), R.TO_PICKUP, serving=1, goal=(3.95, 22.0))
        s.tick(4)
        s.mon.finish(s.w)
        assert (s.mon.v4_ticks, s.mon.v4w_ticks) == (want, 0), (y, phase, i)


def _v4w_scene(others: tuple[tuple[float, float], ...], y: float = 21.0, crate: float | None = None,
               car: float | None = None) -> tuple[int, int, dict]:
    """w038・畝間 2.0（横の範囲 0.765）。相手 1 は左 y = 20、見込んだ場所 22。範囲は 19.235 〜 22.765、待つ所は
    22 + 0.765 + 0.05 = 22.815。台 0 は y に 4 tick 止まる。others = 相手でない人の (x, y)、crate = 右の箱の y、
    car = 荷役中のほかの台 2 台の y。"""
    s = Scene(W038, pitch=2.0, n_r=1 if car is None else 3)
    s.w.pickers[1].pos = (3.2, 20.0)
    s.w.pickers[1].seq = (Bunch(3.2, 20.5, 1.0),)
    for p, pos in zip((s.w.pickers[0], s.w.pickers[2]), others):
        p.pos = pos
    if crate is not None:
        s.w.ground.append(GroundCrate(0, 0, (4.8, crate), 10.0, 0.0))
    if car is not None:
        for rid in (1, 2):
            _robot(s, rid, (4.0, car))
    _robot(s, 0, (4.0, y), R.TO_PICKUP, serving=1, goal=(3.2, 22.0))
    s.tick(4)
    s.mon.finish(s.w)
    out = s.mon.summary()
    return s.mon.v4_ticks, s.mon.v4w_ticks, out


def test_v4w_when_the_way_to_the_waiting_place_is_shut():
    """(h10) ①: 待つ所への道に通れない組が今在れば、V4 でなく V4w。寄った 2 人の間 0.9 + 0.38 + 0.9 = 2.18 > 2.0。
    - 台 21.0。先の 22.4 に向かい合う 2 人（21.635 から横に入る。待つ所 22.815 の手前）→ V4 0・V4w 4 tick = 2.0 s・初めの 1 件。
    - 先の左 22.4 の人と右 22.4 の箱（0.9 + 0.38 + 0.845 = 2.125 > 2.0）→ 同じ。
    - 並んで止まる 2 台が 22.0（0.6 + 0.38 × 3 + 0.5 × 2 = 2.74 > 2.0）→ 同じ。
    - 台 20.4 の横に、相手（左 20.0、差 0.4）と、先の人（右 20.6、差 0.2）が向かい合う（2.18 > 2.0）→ 同じ。相手も数える
      （道が相手の手前か真横で終わらないので。(h1) ①）。
    初めの 5 件には、ふさいでいた物（人 p・箱 c・台 r）と y も出す。"""
    for kw, shut in (({"others": ((3.2, 22.4), (4.8, 22.4))}, [("p0", 22.4), ("p2", 22.4)]),
                     ({"others": ((3.2, 22.4),), "crate": 22.4}, [("p0", 22.4), ("c0", 22.4)]),
                     ({"others": (), "car": 22.0}, [("r1", 22.0), ("r2", 22.0)]),
                     ({"others": ((4.8, 20.6),), "y": 20.4}, [("p0", 20.6), ("p1", 20.0)])):
        v4, v4w, out = _v4w_scene(**kw)
        assert (v4, v4w) == (0, 4), kw
        assert (out["V4_ticks"], out["V4w_ticks"], out["V4w_longest_s"]) == (0, 4, 2.0)
        assert out["first"]["V4w"] == [("V4w", 0.0, 0, 1, shut)] and out["first"]["V4"] == []


def test_v4_stays_when_the_way_to_the_waiting_place_is_open():
    """道が空いているのに動かない台は、V4 のまま（V4w は 0）。
    - だれもいない。
    - 先に 1 人だけ（1.58 ≤ 2.0 で通れる）。
    - 通れない組が、待つ所より先（23.7 の 2 人。22.935 から横に入る。待つ所 22.815 まで届かない）。
    - 通れない組が、後ろで、もう横にいる（台 21.0、2 人は 20.9 = 離れるだけ）。
    - 台が相手の摘み終えた側（19.5）にいる: ① の台でないので、先に組が在っても V4。"""
    two = lambda q: ((3.2, q), (4.8, q))                                          # noqa: E731
    for others, y in (((), 21.0), (((4.8, 22.4),), 21.0), (two(23.7), 21.0), (two(20.9), 21.0), (two(22.4), 19.5)):
        v4, v4w, out = _v4w_scene(others, y)
        assert (v4, v4w) == (4, 0), (others, y)
        assert out["first"]["V4w"] == [] and out["V4w_longest_s"] == 0.0


def test_v5_holding_someone_who_is_not_the_partner():
    """上と同じ台（y = 23 で満杯を待つ）。相手でない人 2 が y = 24.5（差 1.5 ≤ 1.5115 + 0.5）で、位置・pick_left・
    crate_kg を変えない。41 tick = 20.5 s ≥ 20 → 1 回・最長 20.5 s。39 tick = 19.5 s → 0。摘み進む（pick_left が減る）
    なら 0。横の範囲 + 0.5 の外（y = 25.1、差 2.1 > 2.0115）なら 0。"""
    for n, y, picking, want in ((41, 24.5, False, 1), (39, 24.5, False, 0), (41, 24.5, True, 0),
                                (41, 25.1, False, 0)):
        s = Scene(W132)
        s.w.pickers[1].pos = (3.95, 20.0)
        q = s.w.pickers[2]
        q.pos, q.pick_left = (6.05, y), 100.0
        _robot(s, 0, (5.0, 23.0), R.TO_PICKUP, serving=1, goal=(3.95, 26.0))
        for _ in range(n):
            if picking:
                q.pick_left -= 0.01
            s.tick()
        s.mon.finish(s.w)
        assert s.mon.v5_n == want
        assert s.mon.v5_longest_s == (20.5 if want else 0.0)
        assert [v for v in s.mon.viol if v[0] == "V5"] == ([("V5", 0.0, 0, 2)] if want else [])


def test_v4_v5_skip_the_bodies_that_may_wait_anywhere():
    """(h10) いつでも入って待つ機体: 両側の寄った人 0.9 + w + 0.9 ≤ P。w060・畝間 2.5 の 1 台は 2.40 ≤ 2.5 → 当たる
    （V4 を数えない）。2 台なら 2.40 + 0.6 + 0.5 = 3.50 > 2.5 → 数える。w038・畝間 2.0 は 2.18 > 2.0 → 数える。"""
    for size, pitch, n_r, want in ((W060, 2.5, 1, 0), (W060, 2.5, 2, 3), (W038, 2.0, 1, 3)):
        s = Scene(size, pitch=pitch, n_r=n_r)
        x, cx = (3.95, 5.0) if pitch == 2.5 else (3.2, 4.0)
        s.w.pickers[1].pos = (x, 20.0)
        _robot(s, 0, (cx, 23.0), R.TO_PICKUP, serving=1, goal=(x, 26.0))
        s.tick(3)
        assert s.mon.v4_ticks == want, (size, pitch, n_r)


def test_v5r_lists_the_holds_where_going_out_would_have_been_in_time():
    """V5 の 1 回ごとに、止め始めた時の「相手が満杯になるまで」と「近い枕地へ出て戻る」を並べる。台は y = 23
    （近い枕地は奥 40 − 23 = 17 m。出て戻る 2 × 17 ÷ 0.5 = 68.0 s）。相手は 10 kg の箱・摘む 0.1 kg/s。
    箱の中身 2 kg → 満杯まで 80.0 s > 68.0 → 読む物（V5r）1 件。中身 4 kg → 60.0 s ≤ 68.0 → V5 だけ。"""
    for crate, fill, want in ((2.0, 80.0, 1), (4.0, 60.0, 0)):
        s = Scene(W132)
        p = s.w.pickers[1]
        p.pos, p.crate_kg, p.rate_kg_s = (3.95, 20.0), crate, 0.1
        s.w.pickers[2].pos, s.w.pickers[2].pick_left = (6.05, 24.5), 100.0
        _robot(s, 0, (5.0, 23.0), R.TO_PICKUP, serving=1, goal=(3.95, 26.0))
        s.tick(41)
        s.mon.finish(s.w)
        assert s.mon.v5_eps == [(20.5, 0.0, 0, 2, fill, 68.0)]
        assert (s.n("V5"), s.n("V5r")) == (1, want)


def test_v6_stall():
    """摘んだ量も届いた量も、stall_s（ここでは 1.0 s）を超えて変わらない: t = 0.5 で控え、2.0 で 1.5 > 1.0 → 1 件。
    毎 tick 摘み進めば 0。"""
    for picking, want in ((False, 1), (True, 0)):
        s = Scene(W132, stall_s=1.0)
        for _ in range(6):
            if picking:
                s.w.pickers[0].crate_kg += 0.1
            s.tick()
        assert s.n("V6") == want and s.mon.stalled is bool(want)
        assert s.mon.viol == ([("V6", 2.0, None, None)] if want else [])


def test_v7_phase_seconds_add_up():
    """相の時間の和（+ 持ち越し credit_s）= 経過時間。人 1 の和を 0.5 s 欠かすと、その人に 1 件。"""
    s = Scene(W132)
    s.tick(2)
    assert s.n("V7") == 0
    s.t += 0.5
    for pid, p in enumerate(s.w.pickers):
        p.phase_s[P.PICKING] = s.t - (0.5 if pid == 1 else 0.0)
    s.mon(s.w, s.t)
    assert s.mon.viol == [("V7", 1.5, None, 1)]


def test_v8_one_vehicle_unloads_at_a_time():
    """拠点 (0, 0) で降ろしている台（相 IDLE・busy_s > 0）が 2 台 → 1 件。1 台が待つだけ（busy_s = 0）なら 0。"""
    for busy1, want in ((5.0, 1), (0.0, 0)):
        s = Scene(W132, n_r=2)
        for rid, b in ((0, 10.0), (1, busy1)):
            r = _robot(s, rid, (0.0, 0.0), R.IDLE)
            r.busy_s = b
        s.tick()
        assert s.n("V8") == want


def test_v8_counts_an_unloading_vehicle_that_already_has_its_next_errand():
    """(d1) 降ろし始めてから荷役が終わるまで数える（相を見ない）。台 0 が降ろす途中（残り 9.5 s）で次の相手が付き、
    台 1 も降ろす → 1 件。台 0 の荷役が終われば（残り 0）→ 増えない。拠点の点での受け渡し（降ろし始めを
    通らない荷役）は、降ろしに数えない。"""
    s = Scene(W132, n_r=2)
    r0, r1 = _robot(s, 0, (0.0, 0.0), R.IDLE), _robot(s, 1, (0.0, 0.0), R.TO_DEPOT)
    r0.busy_s = 10.0
    s.tick()
    r0.phase, r0.serving, r0.busy_s, r1.phase, r1.busy_s = R.TO_PICKUP, 1, 9.5, R.IDLE, 10.0
    s.tick()
    assert s.n("V8") == 1
    r0.busy_s, r1.busy_s = 0.0, 9.5
    s.tick()
    r0.phase, r0.busy_s, r1.busy_s = R.AT_PICKUP, 10.0, 9.0
    s.tick()
    assert s.n("V8") == 1


def test_v1_pair_that_is_beside_only_in_the_middle_of_a_tick():
    """w060・畝間 2.0（向かい合う 2 人の間は 0.9 + 0.6 + 0.9 = 2.4 > 2.0）。横の範囲 0.945。左の人 y = 10.0 と右の人
    y = 11.8 が同時に横にいるのは、台の y が 11.8 − 0.945 = 10.855 〜 10.945 の間だけ。10.75 → 11.0 はまたぐ
    → 2 人とも V1（2 件）、通った数も 2。次の tick に先へ進んでも増えない。右の人が 11.9 なら（10.955 > 10.945）、
    同時に横にいる所が無い → 0。"""
    for y, want in ((11.8, 2), (11.9, 0)):
        s = Scene(W060, pitch=2.0)
        s.w.pickers[1].pos, s.w.pickers[2].pos = (3.2, 10.0), (4.8, y)
        r = _robot(s, 0, (4.0, 10.75))
        s.tick()
        for to in (11.0, 11.25):
            r.pos = (4.0, to)
            s.tick()
            assert (s.n("V1"), s.n("V1_pass")) == (want, want)


def test_v9_entries_into_one_aisle_with_one_errand():
    """同じ用事（TO_PICKUP・相手 1）のまま、通路 2 へ 4 回入る → 最大 4、3 を超えた 4 回めを一覧に 1 件。
    用事が替われば数え直す（最大は 4 のまま）。"""
    s = Scene(W132)
    r = _robot(s, 0, (5.0, 40.0), R.TO_PICKUP, serving=1)
    s.tick()
    for _ in range(4):
        r.pos = (5.0, 39.0)
        s.tick()
        r.pos = (5.0, 40.0)
        s.tick()
    assert s.mon.v9_max == 4
    assert s.mon.v9_over == [(0, "('TO_PICKUP', 1, None)", 2, 4)]
    r.serving = 2
    r.pos = (5.0, 39.0)
    s.tick()
    assert s.mon.v9_max == 4 and len(s.mon.v9_over) == 1


def test_summary_shape():
    """summary(): 種類ごとの数・最長・最初の 5 件（種類, 時刻, 台, 人）。"""
    s = Scene(W132, n_r=2)
    _robot(s, 0, (5.0, 10.0))
    _robot(s, 1, (5.0, 30.0))
    s.tick()
    s.mon.finish(s.w)
    out = s.mon.summary()
    assert out["V2a"] == 1 and out["first"]["V2a"] == [("V2a", 0.5, 0, 1)]
    for k in ("V1", "V1h", "V2b", "V3", "V3in", "V5", "V6", "V7", "V8", "V4_ticks", "V4_longest_s",
              "V5_longest_s", "V9_max", "V9_over", "stalled", "info"):
        assert k in out


def _pair(y1: float, y2: float, ys: tuple[float, ...], enter: dict[int, float] | None = None) -> Scene:
    """w038・畝間 2.0 の通路（中心 x = 4.0）。人 1（左）が y1、人 2（右）が y2。台を ys[0] に置いて 1 tick 止め、
    後は 1 tick に 1 つずつ ys へ動かす。enter = {何番目の動き: その tick に人 2 を置き直す y}。寄った 2 人の間は
    0.9 + 0.38 + 0.9 = 2.18 > 2.0 で通れない。1 人なら 0.9 + 0.38 + 0.3 = 1.58 で通れる。横の範囲 0.765。"""
    s = Scene(W038, pitch=2.0)
    s.w.pickers[1].pos, s.w.pickers[2].pos = (3.2, y1), (4.8, y2)
    _robot(s, 0, (4.0, ys[0]))
    s.tick()
    for i, y in enumerate(ys[1:], 1):
        if enter and i in enter:
            s.w.pickers[2].pos = (4.8, enter[i])
        s.w.robots[0].pos = (4.0, y)
        s.tick()
    return s


def _v1(s: Scene) -> tuple[int, int, int, int]:
    return s.n("V1"), s.n("V1b"), s.n("V1_pass"), s.n("V1b_pass")


def test_v1b_vehicle_that_starts_beside_a_pair_and_leaves():
    """除く形: 2 人は 19.9、台は 20.0 に止まっていて（差 0.1）、離れる向きに動き出す。20.25（差 0.35）・20.5（0.6）は
    範囲の中、20.75（0.85）は外 → V1b = 2 tick × 2 人 = 4・V1 0。通る 1 回 × 2 人 = V1b_pass 2。"""
    s = _pair(19.9, 19.9, (20.0, 20.25, 20.5, 20.75))
    assert _v1(s) == (0, 4, 0, 2) and s.n("V1h") == 0


def test_v1_passing_through_a_pair_keeps_every_tick():
    """除かない形 (a): 2 人は 20.0。台は範囲の外 19.0（差 1.0）で止まっていて、0.5 ずつ通り抜ける。19.5（0.5）・20.0・
    20.5（0.5）は中、21.0 は外 → V1 = 3 × 2 = 6。通り過ぎた後の 20.5 も V1。V1_pass 2。"""
    assert _v1(_pair(20.0, 20.0, (19.0, 19.5, 20.0, 20.5, 21.0))) == (6, 0, 2, 0)


def test_v1_starting_inside_the_range_but_passing_over_the_pair():
    """(a) の、動き出した時にもう範囲の中にいる形: 2 人は 20.0、台は 19.6（差 0.4）から先へ。19.9（近づく）・
    20.2（通り越す）・20.5（通り越した後に離れる）は、みな V1 = 3 × 2 = 6。20.8（0.8）は外。"""
    assert _v1(_pair(20.0, 20.0, (19.6, 19.9, 20.2, 20.5, 20.8))) == (6, 0, 2, 0)


def test_v1_one_beside_and_one_ahead():
    """除かない形 (b): 人 1 は 19.9（後ろ）、人 2 は 20.6（先）。台 20.0 → 20.25: 差 0.35・0.35 で 2 人とも中。
    人 2 へ近づくので、組の全部が V1 = 2。V1_pass 2。"""
    assert _v1(_pair(19.9, 20.6, (20.0, 20.25))) == (2, 0, 2, 0)


def test_v1_person_who_comes_beside_after_the_start():
    """除かない形 (c): 人 1 は 19.9。人 2 は初め 25.0（範囲の外）で、2 つめの動きの tick に 20.0 へ入る。台 20.0 → 20.25
    （人 1 だけ = 通れる。0）→ 20.5（人 1 は 0.6・人 2 は 0.5。人 2 は動き出した時にいない）→ V1 = 2。"""
    assert _v1(_pair(19.9, 25.0, (20.0, 20.25, 20.5), {2: 20.0})) == (2, 0, 2, 0)


def test_v1_turning_back_without_a_stop():
    """離れ始めた後、止まらずに戻る: 2 人は 19.9。台 20.0 → 20.25（離れる。V1b 2）→ 20.1（近づく。V1 2）→ 20.3（また
    離れる。新しい動き出しではないので V1 2）。1 回の通りに V1 が有るので、V1_pass 2・V1b_pass 0。"""
    assert _v1(_pair(19.9, 19.9, (20.0, 20.25, 20.1, 20.3))) == (4, 2, 2, 0)


def test_v1b_a_stop_makes_a_new_start():
    """途中で止まり、また動き出す: 2 人は 20.0。台 19.0 → 19.5 → 20.0（近づく。V1 4）→ 20.0（止まる。数えない）→ 20.25・
    20.5（動き出した時に横にいて、離れる。V1b 4）→ 20.8（外）。通りは 1 回なので V1_pass 2・V1b_pass 0。"""
    assert _v1(_pair(20.0, 20.0, (19.0, 19.5, 20.0, 20.0, 20.25, 20.5, 20.8))) == (4, 4, 2, 0)


@pytest.mark.parametrize("ys, yc, want", [
    ((20.0, 20.25, 20.5, 20.75), 19.9, (0, 4, 0, 1)), ((20.0, 21.0), 19.9, (0, 2, 0, 1)),
    ((20.0, 20.25), 20.6, (2, 0, 1, 0)), ((19.0, 19.5, 20.0, 20.5, 21.0), 19.9, (6, 0, 1, 0))])
def test_v1b_leaving_a_crate_is_counted_like_leaving_a_person(ys, yc, want):
    """(m2)「箱から離れる向きも同じ」。人 1（左）は 19.9、箱（右）は yc。人と箱の間は 0.9 + 0.38 + 0.845 = 2.125 > 2.0 で
    通れない。(V1, V1b, V1_pass, V1b_pass)。通る 1 回の数（_pass）は、人だけ。
    - 台 20.0 に止まっていて、離れて動き出す: 20.25・20.5 は横の範囲 0.765 の中 → V1b = 2 tick × 2 = 4。
    - 1 tick で 21.0 まで離れる: 着いた所は外。通った所の組は、離れる分 → V1b 2。
    - 箱が先（20.6）: 箱へ近づくので、組の全部が V1 = 2。
    - 外の 19.0 から通り抜ける: 19.5・20.0・20.5 → V1 = 3 × 2 = 6（通り過ぎた後も V1）。"""
    s = Scene(W038, pitch=2.0)
    s.w.pickers[1].pos = (3.2, 19.9)
    s.w.ground.append(GroundCrate(1, 1, (4.8, yc), 10.0, 0.0))
    for y in ys:
        if y == ys[0]:
            _robot(s, 0, (4.0, y))
        s.w.robots[0].pos = (4.0, y)
        s.tick()
    assert _v1(s) == want


def test_v1_single_partner_ahead_of_a_wide_vehicle():
    """相手が先にいる: w132・畝間 2.5、人は y = 20、台が 17.0 → 18.6（差 1.4 ≤ 1.5115。0.9 + 1.32 + 0.3 = 2.52
    > 2.5）→ V1 1・V1b 0。"""
    s = Scene(W132)
    s.w.pickers[1].pos = (3.95, 20.0)
    _robot(s, 0, (5.0, 17.0))
    s.tick()
    s.w.robots[0].pos = (5.0, 18.6)
    s.tick()
    assert _v1(s) == (1, 0, 1, 0)


def test_the_harness_shows_the_monitor_the_state_before_the_first_move():
    """回す道具（harness/hcommon.py の Watch）は、動かす前（0.0 s）に見張りを 1 度 呼ぶ。run_world が呼ぶ順
    （start → 1 tick 動かす → watch(w, 0.5)）を、手で置いた世界でたどる: w132・畝間 2.5、人は y = 20、台が
    1 tick 目に 17.0 → 18.6 へ動く → V1 が 1（上の test_v1_person_beside_a_wide_vehicle と同じ数）。
    0.0 s に呼ばない道具では、0.5 s の位置が初めの「前」になり、動いていない扱いで 0 になる。"""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, "harness")
    import hcommon as H
    s = Scene(W132)
    s.w.pickers[1].pos = (3.95, 20.0)
    _robot(s, 0, (5.0, 17.0))
    mod = SimpleNamespace(Monitor=lambda rules: s.mon, rules_from=lambda w, phys, half: None)
    watch = H.Watch(mod)
    watch.start(s.w, None, 0.15)                 # run_world の、回す前の呼び出し
    s.w.robots[0].pos = (5.0, 18.6)              # 1 tick 目の動き
    for p in s.w.pickers:
        p.phase_s[P.PICKING] = 0.5
    watch(s.w, 0.5)                              # run_world の、1 回目の step の後の呼び出し
    assert watch.err is None, watch.err
    assert s.n("V1") == 1 and s.mon.viol == [("V1", 0.5, 0, 1)]


def test_v10_width_that_must_stay_beside_a_crate_on_the_headland():
    """枕地の幅 4.0 m（箱 0.345。畝間を 4.0 にして、入口の条件を外して見る）: 2 台の w132 = 0.345 + 0.5 + 1.32 + 0.5 +
    1.32 + 0.3 = 4.285 で不可、w060 = 2.845 で可、1 台の w132 = 0.345 + 0.5 + 1.32 + 0.5 + 0.6 = 3.265 で可。"""
    assert not Rules(4.0, 40.0, (W132, W132), 0.345).crate_on_headland
    assert Rules(4.0, 40.0, (W060, W060), 0.345).crate_on_headland
    assert Rules(4.0, 40.0, (W132,), 0.345, headland=3.265).crate_on_headland
    assert not Rules(4.0, 40.0, (W132,), 0.345, headland=3.264).crate_on_headland


def test_v10_width_that_must_stay_at_the_aisle_mouth():
    """入口の幅 = e + 0.5 + w + 0.90（e = 短い辺の半分。箱 0.345・0.364）: w038 = 1.9525・1.962 ≤ 2.0 で可、w060 =
    2.1725・2.182 は 2.0 で不可・2.5 で可、w132 = 2.8925・2.902 > 2.5 で不可。"""
    for size, e, want in ((W038, 0.345, 1.9525), (W038, 0.364, 1.962), (W060, 0.345, 2.1725), (W060, 0.364, 2.182),
                          (W132, 0.345, 2.8925), (W132, 0.364, 2.902)):
        assert Rules(want, 40.0, (size,), e).crate_on_headland
        assert not Rules(want - 0.0005, 40.0, (size,), e).crate_on_headland


def test_v10_counts_a_crate_put_in_the_way_once():
    """畝間 2.5・通路の中心 5.0。人 1 は (3.95, 1.0) = 畝の真ん中 3.75、右の面 6.05 の人なら 6.25。箱を置いて 3 tick。
    w060 で、畝の真ん中・枕地の線の上（0・40）→ 0。x が面のまま 3.95、線を越えた y = −0.5 → 1。w132 は、入口の幅が
    足りず 1。通路の中（0.5）の箱は見ない → 0。"""
    for size, px, pos, want, seen in (
            (W060, 3.95, (3.75, 0.0), 0, 1), (W060, 6.05, (6.25, 40.0), 0, 1), (W060, 3.95, (3.95, 0.0), 1, 1),
            (W060, 3.95, (3.75, -0.5), 1, 1), (W132, 3.95, (3.75, 0.0), 1, 1), (W132, 3.95, (3.75, 0.5), 0, 0)):
        s = Scene(size)
        s.w.pickers[1].pos = (px, 1.0)
        s.tick()
        s.w.ground.append(GroundCrate(1, 1, pos, 10.0, 0.0))
        s.tick(3)
        assert (s.n("V10"), s.mon.info.get("headland_crates", 0)) == (want, seen), (size, px, pos)


def _count_step(size: str, moves: list[float], people: dict[int, tuple[float, float]], served: tuple[int, float] | None = None
                ) -> tuple[int, int, int, int]:
    """台 (4, 20)（畝間 2.0・1 台）を、1 tick ごとに moves だけ動かす。返すのは (n_forced, V1_pass, V1b_pass, V1 の数)。
    served = 受け渡した人（番号, y）。"""
    import tests._world15 as W
    from src.sim_rt import traffic
    from src.sim_rt.state import R
    from src.sim_rt.traffic import core
    phys = W.phys_real(size, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    tr = w.traffic
    w.robots[0].phase, w.robots[0].serving = R.TO_DEPOT, None
    W.enter(w, 0, (4.0, 20.0))
    for pid, pos in people.items():
        W.place(w, pid, pos)
    mon = Monitor(rules_from(w, phys))
    mon(w, 0.0)
    if served is not None:
        tr.served[0], mon._last[0] = {served[0]}, {("p", served[0]): served[1]}
    tr.n_forced, y = 0, 20.0
    for i, step in enumerate(moves, 1):
        traffic.begin_tick(w, 0.5)
        was, y = w.robots[0].pos, y + step
        w.robots[0].pos = (4.0, y)
        core._forced(w, tr, 0, was, (4.0, y), None, None)
        mon(w, 0.5 * i)
    return tr.n_forced, mon.count.get("V1_pass", 0), mon.count.get("V1b_pass", 0), mon.count.get("V1", 0)


def test_v1_and_n_forced_agree_when_a_person_leaves_the_band_within_one_tick():
    """(m2)・§6.3「試行ごとの差 n_forced − V1_pass − V1b_pass = 0」。畝間 2.0 m。
    - w132（横の範囲 1.5115。1 人の横も通れない）。止まった台の 1.4115 m 後ろの人が、1 tick（0.25 m）で範囲を出る:
      動き出した時に横にいた人から離れる分 → n_forced 1・V1b_pass 1・V1 0。
    - w060（横の範囲 0.945）。左の 1 と 2・右の 3（1 は途中で範囲を出る。2 と 3 は着いた所でも向かい合う）→ 3 人とも
      V1 の側: n_forced 3・V1_pass 3・V1b_pass 0。"""
    assert _count_step("w132", [0.25], {1: (3.2, 20.0 - 1.4115)}) == (1, 0, 1, 0)
    got = _count_step("w060", [0.25], {1: (3.2, 20.2 - 0.945), 2: (3.2, 20.0), 3: (4.8, 20.1 + 0.945)})
    assert got[:3] == (3, 3, 0) and got[3] >= 3


def test_v1_does_not_count_the_served_person_who_leaves_the_band_within_the_tick():
    """(h1)③「受け渡した相手から離れる向きは見ない」。w060（横の範囲 0.945）。台 20.0 → 20.25。受け渡した人 0 は 20.15 で
    範囲を出て、向かいの人 1 は 20.05 で入る。見るのは人 1 だけ: 0.3 + 0.6 + 0.9 = 1.8 ≤ 2.0 → 破れ 0。"""
    people = {0: (3.2, 20.15 - 0.945), 1: (4.8, 20.05 + 0.945)}
    assert _count_step("w060", [0.25], people, served=(0, 20.15 - 0.945)) == (0, 0, 0, 0)


@pytest.mark.parametrize("form,y1,want", [("partner", 16.97, 0), ("other", 16.97, 1), ("body", 16.70, 1)])
def test_v3_partner_stepping_back_while_the_handover_starts(form: str, y1: float, want: int) -> None:
    """試行 107 の 5522.5 s（11044〜11046）を通路 2 に移した形。w132・畝間 2.5（横の範囲 1.5115・機体の真横 ± 1.0115）。
    台 0 は (5, 15.80) で、満杯で待つ人 1（よけて 17.37。元 16.75）へ向かう。人 0 は向かいの面で 16.75 → 17.15 → 17.54
    と、台から離れる向きに歩く（中にいて離れる人は V3 でない）。3 tick 目に、人 1 が y1 へ戻り、台は 16.02 で
    受け渡しを始める（tick の終わりの台は AT_PICKUP・相手なし）。
    - [partner]: 人 1 は tick の初めの台の相手。16.97 − 15.80 = 1.17 ≥ 1.0115（真横の外）・次の房なし → 0。
    - [other]: 台の相手は人 2（遠くの人）で、人 1 は相手でない → 横の範囲 1.5115 の中へ新しく入る → 1。
    - [body]: 相手だが、16.70 − 15.80 = 0.90 < 1.0115（機体の真横）→ 1。"""
    s = Scene(W132)
    a, b = s.w.pickers[0], s.w.pickers[1]
    a.pos, b.pos, b.phase = (3.95, 16.75), (6.05, 17.37), P.WAITING
    r = _robot(s, 0, (5.0, 15.80), R.TO_PICKUP, serving=2 if form == "other" else 1)
    s.tick()
    a.pos = (3.95, 17.15)
    s.tick()
    a.pos, b.pos, b.phase = (3.95, 17.54), (6.05, y1), P.EXCHANGING
    r.pos, r.phase, r.serving = (5.0, 16.02), R.AT_PICKUP, None
    s.tick()
    assert (s.n("V3"), s.n("V3in")) == (want, 0)


def test_v3_person_who_becomes_the_partner_after_walking_in_is_counted() -> None:
    """(p1) の向かう相手は、その tick の初めの相手（engine.step は、人の歩き → 配車 → 台の順）。相手でない人 1 が、台
    (5, 15.80) の横の範囲 1.5115 の中へ 17.37 → 16.97 と入り、その後の配車で相手になっても、歩いた時は相手でない → V3 1。"""
    s = Scene(W132)
    b = s.w.pickers[1]
    b.pos, b.phase = (6.05, 17.37), P.WAITING
    r = _robot(s, 0, (5.0, 15.80), R.TO_PICKUP, serving=2)
    s.tick()
    b.pos, r.serving = (6.05, 16.97), 1
    s.tick()
    assert (s.n("V3"), s.n("V3in")) == (1, 0)
